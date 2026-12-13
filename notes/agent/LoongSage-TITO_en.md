# Token-In, Token-Out in Multi-Turn RL: When to Reuse a Prefix

[中文](./LoongSage-TITO.md) | English

- **Source**: [LoongSage paper, Section 4.1](https://arxiv.org/html/2610.16352v3) · [AgentFlow parser](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py)
- **Research date**: 2026-12-13

A [LoongSage regression test](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1455-L1497) turns on a single space in the arguments of a tool call.

```text
stored    {"filePath": "/a.go"}
echoed    {"filePath":"/a.go"}
```

The server saved the first line. The client sent the second back along with the tool result. The path and the call are identical. A string comparison would report a history rewrite, potentially opening a new Segment after every tool call and turning one continuous chain of reasoning into several training examples.

When working on Token-In, Token-Out (TITO) in LoongSage, I cared most about which tokens the next inference call would actually extend. Here both strings identify the same call. Only the sampling record tells us which tokens the model generated.

## Two representations of one message

AgentFlow [normalizes tool arguments into mappings](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1137-L1188) and checks whether the incoming request begins with the active Segment’s entire history. The space disappears in this comparison. By default, changing an argument’s value still matters. For specific clients that rewrite past arguments, the comparison can ignore those arguments. [Two adjacent tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1532-L1567) cover the distinction.

On a match, the [continuation path](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L812-L848) takes the stored IDs of the active Segment and encodes only the new messages. The client’s reserialized JSON never needs to go back through the tokenizer. Normalization identifies the old message. The stored IDs determine the prefix the model sees. I’ll stick to the main text trajectory here.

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

## Why count the summary in the loss only when it is generated?

Shrink the diagram to a case we can check by hand. The first prompt takes 3 tokens and the summary takes 2. The rebuilt prompt takes 4 tokens and the final answer takes 1. Set aside additional training filters.

| Content | Full sequence | Response space | Mask on write |
| --- | --- | --- | --- |
| Initial prompt | [0, 3) | — | — |
| Generated summary | [3, 5) | [0, 2) | 1 1 |
| New prompt containing the summary | [5, 9) | [2, 6) | 0 0 0 0 |
| Answer | [9, 10) | [6, 7) | 1 |

Why does the last row start at response index 6? [When the trajectory is written](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L1440-L1500), only the initial prompt sits outside response space. Later tool results and rebuilt prompts occupy slots with mask 0, placeholder log probability 0 and weight version −1. Dropping those four slots prematurely shifts the answer from response index 6 to 2.

At [training batch assembly](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/data_factory/data_processor.py#L156-L185), each trainable Segment gets its own row. Row two takes `[5:10]` from the full token array and only `[6:7]` from the response masks and rollout log probabilities. The model uses four prompt tokens to predict the answer. The summary incurs no second generation loss.

If log probabilities diverge on the first turn after compaction, I start at that last slice and work backwards. Matching answer IDs and array lengths still cannot establish that training and sampling used the same history.
