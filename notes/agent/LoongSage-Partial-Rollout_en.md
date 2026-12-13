# Which Tokens Should Train the Model After a Partial Rollout?

[中文](./LoongSage-Partial-Rollout.md) | English

- **Source**: [LoongSage paper, Section 4](https://arxiv.org/html/2610.16352v3)
- **Research date**: 2026-12-13
- **Scope**: Partial rollout and group scoring in the public LoongSage implementation. The example illustrates state transitions in the code.

Two coding agents are solving the same task. One has passed its tests. The other has just received a compiler error when the trainer is ready to update the weights. Waiting delays the update. Discarding the run wastes the tool calls. Partial rollout lets unfinished work continue later. Should tokens sampled before the update still contribute to the gradient?

## Three decisions at a pause

Suppose the old policy produces two tokens, a tool returns one observation token, and the new policy produces two more. The table omits the initial prompt and assumes both model responses would otherwise be trainable.

| Response positions | Earlier reply | Tool observation | New reply |
| --- | --- | --- | --- |
| Source | Policy A | Environment | Policy B |
| Available as context | Yes | Yes | Yes |
| Loss mask when masking the resumed prefix | 1 1 → 0 0 | 0 | 1 1 |

**Continue execution.** The model needs the code and the error message. If the previous call changed a file, the sandbox matters too. Restoring only the conversation can leave the workspace inconsistent with the transcript. The [AgentFlow cancellation path](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L642-L654) requests sandbox retention when partial rollout is enabled.

**Choose loss positions.** With `mask_offpolicy_in_partial_rollout` enabled, the [resume logic](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L518-L550) zeros the entire existing response mask on a copy. It checks that the mask and weight-version arrays both match the length of the rollout log-probability array. The boundary is the response length at resume time. There is no per-token version comparison in this step. Disabling the option preserves the original mask.

**Decide when to score.** For a group reward, treating an interrupted member as a failure can change the relative assessment of the short trajectory too. A [queue test](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_trajectory_queue.py#L963-L989) defers scoring while a member is interrupted and waits for the complete group after resumption.

## How to judge the trade-off

I would track valid groups completed per GPU-hour, tokens contributing to the loss, and the distribution of policy-version gaps between sampling and training. Masking preserves tool progress but can repeatedly exclude the most expensive reasoning steps from direct supervision. If group throughput rises while trainable token throughput falls, break down both by trajectory length and compare task success at equal compute. This is a proposed evaluation.

[Resume-mask tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_agent_flow.py#L381-L439) cover the switch, length mismatches and preservation of the original trajectory. For token alignment, see [TITO and context compaction](./LoongSage-TITO_en.md).
