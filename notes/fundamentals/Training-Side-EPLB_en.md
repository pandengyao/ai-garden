# Training-Side EPLB: Who Owns the Gradient?

[中文](./Training-Side-EPLB.md) | English

- **Source**: [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) · [Megatron-LM PR #8500](https://github.com/NVIDIA/Megatron-LM/pull/8500)
- **Research date**: 2026-12-13
- **Scope**: Training-side expert parallel load balancing (EPLB) using public designs. All numbers are illustrative. The Megatron-LM proposal serves as a comparison.

Consider an MoE layer with experts A and B on separate devices. The router sends 12 tokens to A and 4 to B. At equal compute cost per token, the device processing 12 sets the synchronization time. Swapping A and B merely moves the wait to the other device.

## Keep routing decisions and change placement

Suppose the second device has room for a temporary copy of A. Send 4 of A’s tokens to that copy while keeping the selected expert and gate weight for every token unchanged.

| Plan | Device 0 | Device 1 | Peak load |
| --- | --- | --- | --- |
| Original | A × 12 | B × 4 | 12 |
| Temporary replica | A × 8 | A × 4 + B × 4 | 8 |

In a linear model of expert compute alone, execution falls from 12 time units to 8. If weight copies, gradient transfers and extra scheduling add 4 exposed units to the critical path, the gain vanishes. Measure communication time that actually delays completion.

## Two copies, one update

A forward-only check can miss a bug. Both copies of A may compute correct outputs with the same weight version. If the optimizer receives gradients only from device 0, the 4 offloaded tokens never contribute to A’s update.

With the same global loss normalization, A’s gradient is the sum of its local contributions. Averaging local token means with equal weights would overrepresent the smaller shard. For a mean over A’s tokens, the weights here are 8/12 and 4/12. Real training must preserve the original loss weighting over examples, sequences or tokens.

[DeepSeek’s implementation](https://github.com/deepseek-ai/EPLB/blob/main/eplb.py) illustrates replica planning and placement from load estimates. [The Megatron-LM proposal](https://github.com/NVIDIA/Megatron-LM/pull/8500) also addresses gradient reduction and optimizer state in training. These concerns can be tested separately.

## A minimal comparison

Fix the inputs, initial weights, routing decisions and randomness. Compare outputs in original token order, then compare gradients and weights after one update for each logical expert. Change placement during gradient accumulation to catch lost or double-counted contributions. Once correctness holds, report peak rank load, extra memory and end-to-end step time together.
