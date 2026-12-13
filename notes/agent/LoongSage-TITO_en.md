# Token-In, Token-Out in Multi-Turn RL: When to Reuse a Prefix

[中文](./LoongSage-TITO.md) | English

- **Source**: [LoongSage paper, Section 4.1](https://arxiv.org/html/2610.16352v3)
- **Research date**: 2026-12-13
- **Scope**: Text trajectories, tool calls and context compaction in AgentFlow.

Imagine an agent making a tool call. The harness parses the arguments and changes some whitespace when it serializes the JSON back into the conversation. The tool behaves identically. Rendering and tokenizing the entire transcript again for training can still change the sequence. Even if the lengths happen to match, a recorded log probability may now refer to a different token.

Token-In, Token-Out (TITO) preserves the IDs consumed and produced by inference. For each sampled action, training needs to check both the token at that position and the visible prefix preceding it. A different prefix changes the conditioning of the probability even when the action stays the same.

## A subtle branch in the parser

The [input parser](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/router/parser.py#L649-L744) compares normalized message histories. Consider the main trajectory and leave subagent forks aside.

| Incoming request | History prefix | Action |
| --- | --- | --- |
| Tool result appended to history | Matches | Keep existing IDs and encode the delta |
| A request to summarize is appended | Matches | Generate the summary in the current segment |
| The next turn replaces history with the summary | Mismatch | Open a segment and encode the replacement context |

When generating a summary, the model can still see the old conversation. When using it, the old conversation may be gone. Concatenating both segments for training could expose later answers to information absent at sampling time. [Two adjacent tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_parser.py#L1402-L1454) show that even a request marked `compaction` continues the current segment if the history still matches.

## Why lengths alone are insufficient

The [trajectory store](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/trajectory_store.py#L240-L299) uses separate coordinates for the full sequence and the response region. In a toy example, the prompt takes 3 tokens, the first reply 2, the tool result 2 and the next reply 1. The last token has zero-based index 7 in the full sequence and 4 in response space. Dropping the tool positions before counting shifts the index.

I would locate the first divergent action and inspect its segment, visible prefix, token ID and loss mask. Tool output remains in context and normally carries no policy loss. Once these checks pass, compare log probabilities under identical weights. TITO addresses sequence alignment. Quantization, kernels and expert routing can still introduce numerical differences.
