# Which Tokens Count Toward the Loss After a Partial Rollout?

[中文](./LoongSage-Partial-Rollout.md) | English

- **Source**: [LoongSage paper, Section 4](https://arxiv.org/html/2610.16352v3) · [AgentFlow](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py)
- **Research date**: 2026-12-13

Two trajectories start from the same prompt. A has finished. B is waiting for a compiler when the trainer is ready to update weights. The same policy produced both answers so far. On resumption, A can keep its loss terms while B loses every term from its earlier answer.

I led the work on partial rollout and trajectory recovery in LoongSage. The sampler recovers the whole group, even though only B needs another generation call.

## Recovering a scoring group

Take a data source with group scoring, enable `rollout.partial` and `mask_offpolicy_in_partial_rollout`, and set the group size to two.

Generation has finished for A, but its scoring group still lacks a completed partner. Counting B as a failure would change the scorer’s input. Training on A alone would lose the comparison. A [queue test](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_trajectory_queue.py#L963-L990) follows this pair from interruption through score commit.

```text
          pause                  resume                  group
A     COMPLETED  ---------->  re-emit A  -------------+
                                                       +--> score(A, B)
B     ABORTED    ---------->  resume B  --> COMPLETED -+
```

At [queue cleanup](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/controller/rollout_sampler.py#L625-L660) the sampler groups trajectories by prompt. There are two meanings of “complete” here. With A finished and B interrupted, the group has enough members to go back into the buffer. It can be scored only after B finishes too. If cleanup recovers A alone, this path drops the undersized group and counts the discarded trajectories.

B may also have edited a file. The next turn should see those edits. The [multi-turn cancellation path](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L642-L658) skips normal sandbox release when partial rollout is on. Keeping the working directory alive and choosing loss positions happen in separate parts of the implementation.

## Which path rewrites the loss mask

Back in [generate](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L317-L336), A is terminal and gets re-emitted. B enters the [execution path](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L458-L470), which prepares a copy for the new attempt. Only B reaches the [mask rewrite](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L518-L550).

Give A two answer tokens and B three before the pause and two afterwards. The diagram shows only model actions, omitting prompts and tool observations. The bar marks B’s interruption.

```text
                  policy v    v+1
A  replay            1 1
B  mask on           0 0 0  | 1 1
B  mask off          1 1 1  | 1 1
```

The function takes the existing length of `rollout_log_probs`, checks that `loss_masks` and `rollout_weight_versions` match it, then zeros that whole span on the copy. It inspects only the length of the version array. Tool observations fall inside the span too, with masks already zero. Turning masking off preserves every original zero and one. The [unit tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_agent_flow.py#L381-L439) also check that the original survives unchanged.

A histogram puts all five earlier actions under version v. To identify the three masked positions, you also need to know which trajectory resumed generation. The trainer can still apply importance sampling corrections and filters after it receives this mask.

## Removing three terms changes the weights of the rest

Consider this pair in isolation under a mean over valid tokens. Let $`m_t`$ denote the mask and $`\ell_t`$ the loss for each action, with at least one active position.

```math
L=\frac{\sum_t m_t\ell_t}{\sum_t m_t}
```

Both of A’s actions always contribute. Masking B’s first three actions raises A’s share of the mean from 2/7 to 1/2. If we [average within each sequence and then weight sequences equally](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/loss.py#L36-L59), A gets half either way. These fractions describe normalization. Gradient magnitudes also depend on advantages and derivatives.

Here A and B each have one Segment with active actions. Compaction can split B into [two training rows](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/data_factory/data_processor.py#L168-L185) that [share a trajectory ID](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/data.py#L364-L378). In this revision, the [Megatron loss function](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/loss.py#L83-L97) counts mask rows with at least one active position to obtain `num_sequences`. If A still occupies one row and both of B’s rows have active actions, A’s share under sequence averaging falls to 1/3.

B’s three masked actions can still affect later predictions. As long as those actions remain visible, the last two probabilities condition on them. Three direct loss terms disappear while attention can still read the prefix. Replacing the history with a summary changes visibility, as described in [TITO segmentation](./LoongSage-TITO_en.md).

## Where the 92 seconds per step come from

The first two rows of [Table 4 in LoongSage](https://arxiv.org/html/2610.16352v3#S5.T4) keep training and rollout on the same 16 H20 GPUs, alternating access to them. Each step samples eight trajectories per prompt from 64 DAPO-Math-17k prompts using Qwen3-30B-A3B in BF16, with a 20K-token response cap.

| Colocated configuration | Mean over 100 steps | Mean excluding step 0 |
| --- | ---: | ---: |
| Baseline | 580.79 s | 578.63 s |
| With partial rollout | 489.63 s | 486.34 s |

Excluding cold start, partial rollout saves 92.29 seconds per step. The table has no comparison that varies only the prefix mask, so it leaves open whether dropping B’s three actions helps learning.

I’d group trajectories by length and interruption count, then measure the fraction of each trajectory’s original model actions that survive in the loss. Tool outputs and rebuilt prompts stay out of the denominator. A retains 100% and B just 40%. The logged [partial_ratio](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/controller/rollout_sampler.py#L401-L426) compares the first and last policy versions. It stays at 1/2 even as the number of contributing actions falls from seven to four.
