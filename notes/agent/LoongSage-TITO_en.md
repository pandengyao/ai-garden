# Token-In, Token-Out in Multi-Turn RL: When to Reuse a Prefix

[中文](./LoongSage-TITO.md) | English

- **Source**: [LoongSage paper, Section 4.1](https://arxiv.org/html/2610.16352v3) · [AgentFlow parser](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py)
- **Research date**: 2026-12-13

In a [LoongSage regression test](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1455-L1497), a tool call comes back with one space missing.

```text
stored    {"filePath": "/a.go"}
echoed    {"filePath":"/a.go"}
```

The server stored the first line. The client returned the second along with the tool result. The path is identical, yet a string comparison would flag a history rewrite. A client that serializes arguments this way could split the trajectory into a new training segment after every tool call.

LoongSage’s Token-In, Token-Out (TITO) implementation recognizes both strings as the same call. The server’s sampling record determines which tokens the model sees on the next turn.

## Two representations of one message

AgentFlow [normalizes tool arguments into mappings](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1137-L1188) and checks whether the incoming request begins with the active Segment’s entire history. The space disappears in this comparison. By default, changing an argument’s value still matters. For specific clients that rewrite past arguments, the comparison can ignore those arguments. [Two adjacent tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1532-L1567) cover the distinction.

On the main text trajectory, the [continuation path](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L812-L848) tokenizes only the new messages. The reformatted JSON never goes back through the tokenizer. Even on a match, though, the parser can deliberately discard some tokens from the last turn.

This is why comparing token counts alone misses a class of errors. In [PPO](https://arxiv.org/abs/1707.06347), let $`s_t`$ be the prefix at sampling time and $`a_t`$ the next token. Both terms of the policy ratio must refer to that same action and history.

```math
r_t=\frac{\pi_\theta(a_t\mid s_t)}
              {\pi_{\mathrm{old}}(a_t\mid s_t)}
```

Even if the action ID survives, rendering the history again may give the numerator a different prefix $`\tilde s_t`$. Suppose the same policy assigns the token probability 0.2 under the original prefix and 0.3 under the reconstructed one. The apparent ratio is already 1.5 before any weight update. These illustrative probabilities describe the conditioning error. The JSON test checks segmentation.

## Writing a summary and using it happen a turn apart

[Two more tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1402-L1454) exercise opposite sides of the boundary. One explicitly sets `request_kind="compaction"` and stays in the current Segment. The other supplies no such label and opens a new one.

```text
Segment 0
  [history] [summarize] -> [summary]
                              |
                       client rewrites history
                              v
Segment 1
  [summary as prompt] [continue] -> [answer]
```

To write the summary the model reads the original text. Appending a summarization instruction keeps the prefix intact. On the next turn the client replaces the conversation with its summary, so the model sees only the compacted context. The [parser](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L649-L744) opens a Segment, records its parent and encodes the new request afresh. The parent link records where the summary came from. Feeding the parent’s full text back to the model would undo the compaction.

## Indexing the second copy of the summary

Shrink the diagram to a case we can check by hand. The first prompt takes 3 tokens and the summary takes 2. The rebuilt prompt takes 4 tokens and the final answer takes 1. Set aside additional training filters.

| Content | Full sequence | Response space | Mask on write |
| --- | --- | --- | --- |
| Initial prompt | [0, 3) | — | — |
| Generated summary | [3, 5) | [0, 2) | 1 1 |
| New prompt containing the summary | [5, 9) | [2, 6) | 0 0 0 0 |
| Answer | [9, 10) | [6, 7) | 1 |

Why does the last row start at response index 6? [When the trajectory is written](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1440-L1500), only the initial prompt sits outside response space. Later tool results and rebuilt prompts occupy slots with mask 0, placeholder log probability 0 and weight version −1. Dropping those four slots prematurely shifts the answer from response index 6 to 2.

At [training batch assembly](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/data_factory/data_processor.py#L156-L185), each trainable Segment gets its own row. Row two takes `[5:10]` from the full token array and only `[6:7]` from the response masks and rollout log probabilities. The model uses four prompt tokens to predict the answer. The summary incurs no second generation loss.

## Preserving a mask when reasoning tokens disappear

The server can also edit history. With `enable_thinking=True` and `accumulate_reasoning=False`, the [continuation routine](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L812-L832) tries to [strip the previous turn’s reasoning](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1301-L1371) before appending new messages. In this [regression test](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1330-L1360), 99 marks the end of reasoning and 10 and 11 form the prompt.

| Field | Before | After |
| --- | --- | --- |
| `tokens` | 10, 11, 1, 2, 99, 3, 4 | 10, 11, 3, 4 |
| `rollout_log_probs` | −0.1, −0.2, −0.3, −0.4, −0.5 | −0.4, −0.5 |
| `rollout_weight_versions` | 1, 1, 1, 2, 2 | 2, 2 |
| `loss_masks` | 0, 0, 0, 0, 1 | 0, 1 |

Version 2 produced both 3 and 4, but only 4 contributes to the loss. Rebuilding the mask as two ones would pass checks on lengths, action IDs and policy versions while silently reinstating [an action masked during partial rollout](./LoongSage-Partial-Rollout_en.md).

In [Figure 16 of LoongSage](https://arxiv.org/html/2610.16352v3#S5.F16), the K3 gap between training and rollout stays near $`4\times10^{-4}`$ while training Qwen3-Coder-30B-A3B with OpenCode. A run-wide metric can hide errors confined to the first action after compaction. The figure gives no separate ablation of TITO.

To investigate, I’d hold weights, temperature and sampling cutoffs fixed and isolate the first action after each compaction. I’d compare prefix IDs, masks and log probabilities on the rollout and training sides. For a token like 3 in the pruning test, I’d check whether it still has a zero mask before chasing a probability discrepancy.
