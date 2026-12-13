# Which Tokens Count Toward the Loss After a Partial Rollout?

[中文](./LoongSage-Partial-Rollout.md) | English

- **Source**: [LoongSage paper, Section 4](https://arxiv.org/html/2610.16352v3) · [AgentFlow](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py)
- **Research date**: 2026-12-13

Two trajectories start from the same prompt. A has finished. B is waiting for a compiler when the trainer is ready to update weights. The same policy produced both answers so far. On resumption, A can keep its loss terms while B loses every term from its earlier answer.

I led the work on partial rollout and trajectory recovery in LoongSage. To see why these answers get different treatment, cover up the weight versions for a moment and trace the two paths through the resume code.

## Why does A come back at all?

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

## Where the mask stops

Back in [generate](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L317-L336), A is terminal and gets re-emitted. B enters the [execution path](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L458-L470), which prepares a copy for the new attempt. Only B reaches the [mask rewrite](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/agentflow/agent_flow.py#L518-L550).

Give A two answer tokens and B three before the pause and two afterwards. The diagram shows only model actions, omitting prompts and tool observations. The bar marks B’s interruption.

```text
                  policy v    v+1
A  replay            1 1
B  mask on           0 0 0  | 1 1
B  mask off          1 1 1  | 1 1
```

The function takes the existing length of `rollout_log_probs`, checks that `loss_masks` and `rollout_weight_versions` match it, then zeros that whole span on the copy. It inspects only the length of the version array. Tool observations fall inside the span too, with masks already zero. Turning masking off preserves every original zero and one. The [unit tests](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/tests/ut/agentflow/test_agent_flow.py#L381-L439) also check that the original survives unchanged.

A histogram of policy versions cannot reconstruct which positions this step masked. The old answers in A and B can have identical versions and still part ways at resume. The trainer can apply further importance corrections and filters. This trace ends at the mask handed to training.

## Removing three terms changes the weights of the rest

Consider this pair in isolation under a mean over valid tokens. Let $`m_t`$ denote the mask and $`\ell_t`$ the loss for each action, with at least one active position.

```math
L=\frac{\sum_t m_t\ell_t}{\sum_t m_t}
```

With masking off, A accounts for 2 of 7 terms. With masking on, it accounts for 2 of 4. Its share of the mean has gone from 2/7 to 1/2 without a single change to A’s mask. Average within each sequence first and give the two sequences equal weight, and A gets half both times. The [training reduction](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/backends/megatron/loss.py#L36-L59) distinguishes these cases. These fractions are normalization weights. Gradient magnitudes also depend on advantages and derivatives.

B’s three masked actions can still affect later predictions. As long as those actions remain visible, the last two probabilities condition on them. Three direct loss terms disappear while attention can still read the prefix. Replacing the history with a summary changes visibility, as described in [TITO segmentation](./LoongSage-TITO_en.md).

This gives us a useful way to read the logs. [partial_ratio](https://github.com/baidu-baige/LoongSage/blob/f9c10dbb0ddf0ba25d54dcd09d848d9d1f97251e/coda/controller/rollout_sampler.py#L401-L426) compares the first and last policy versions of each trajectory. In this example it can be 1/2 in both runs, with either 7 or 4 actions in the mean. With masking enabled, A retains 2 of 2 actions and B retains just 2 of 5. To check how much supervision survives on long tasks, bucket trajectories by length and interruption count and compare the fraction of actions contributing to the loss in each bucket.
