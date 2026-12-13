# Training-Side MoE Load Balancing: Expert Replication, Gradient Reduction and Optimizer State

[中文](./Training-Side-EPLB.md) | English

- **Source**: [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) · [Megatron-LM PR #8500](https://github.com/NVIDIA/Megatron-LM/pull/8500)
- **Research date**: 2026-12-13

Move four of expert A’s tokens to a temporary replica. Both GPUs now process eight tokens and the forward outputs match token for token. Yet two ways of reducing A’s gradients yield 1.5 and 2.5 on the very same batch.

The discrepancy appears during gradient reduction, before the optimizer runs. Only four of GPU 1’s eight tokens went through A’s replica. When computing the local mean for A on that GPU, should we divide by four or eight?

## Three means for one parameter

Consider one layer with top-1 routing. Of 16 valid tokens, 12 go to A and 4 to B. Each GPU has one resident expert and a spare slot. Only GPU 1 uses its spare slot, for a copy of A. Hold routing and gate weights fixed and choose the dispatch by hand so we can check the gradients.

```text
                   GPU 0             GPU 1
before             A × 12            B × 4
after              A × 8             A' × 4  +  B × 4
                     ^                 |
                     +---- grad A' ----+
```

Take a single scalar parameter of A. Each of the first eight tokens contributes 1 to its derivative, each of the last four contributes 4, and these contributions already include the gate factor. B’s four tokens have zero derivative with respect to this parameter. A few lines of Python expose the discrepancy.

```python
from statistics import mean

a = [1] * 8 + [4] * 4
home, replica = a[:8], a[8:]
assert mean(a) == 2
assert mean([mean(home), mean(replica)]) == 2.5
assert mean([mean(home), mean(replica + [0] * 4)]) == 1.5

global_tokens = len(a) + 4
g = (sum(home) + sum(replica)) / global_tokens
assert g == mean(a + [0] * 4) == 1.5
```

Assume the objective is mean loss over all valid tokens in the batch. The coefficients show exactly where the reductions diverge.

| Reduction | Per token at home | Per token on replica | Result |
| --- | --- | --- | --- |
| Mean over A’s 12 tokens | 1/12 | 1/12 | 2 |
| Equal mean of A’s local means | 1/16 | 1/8 | 2.5 |
| Mean over all 16 tokens | 1/16 | 1/16 | 1.5 |

The second row averages over just the tokens routed to A on each GPU. Each replica token gets twice its intended weight. Weighting those local means by 8/12 and 4/12 recovers the first row, still missing a factor of 12/16.

Padding with four zeros also gives 1.5. GPU 1’s local mean becomes 16/8, and equal weighting works because both GPUs happen to have eight valid tokens. In practice, keep the loss normalization and sum the contributions to each logical parameter without materializing zeros. If the upstream gradients already include 1/16, a second division would scale them down again.

With top-k routing a token can generate multiple expert assignments. If the loss averages over valid input tokens, extra assignments do not enlarge the denominator. The same reasoning applies to sequence weighting. Local row counts give the scheduler too little information to reconstruct the weight of each sequence.

## State across microbatches and optimizer steps

[DeepSeek’s placement algorithm](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L44-L119) allocates replicas from estimated load and packs physical experts onto GPUs. I chose the 8/4 split to equalize total work. The planner may choose a different layout. Training adds two questions about each logical expert. Who applies the update, and who holds the state needed for the next step?

**Temporary replica.** Suppose one update accumulates two microbatches. GPU 0 processes all of A’s first microbatch and stores $`g_1`$ in its gradient buffer. GPU 1 joins only for the second. Before the update A needs

```math
g_A=g_1+g_{2,\mathrm{home}}+g_{2,\mathrm{replica}}.
```

Overwriting the buffer with the second reduction loses the first microbatch. Copying the accumulated $`g_1`$ to the replica and then summing both full buffers counts it twice. The [Megatron-LM proposal](https://github.com/NVIDIA/Megatron-LM/pull/8500) accumulates replica contributions into the owner’s `main_grad`. That separates the work just delegated from earlier gradients. A good test gives the first microbatch a nonzero gradient and changes the replica layout only for the second.

**Migrating the resident expert.** If GPU 1 takes ownership of A, copying parameters suffices for the immediate forward pass. With Adam, even identical incoming gradients may lead to different updates if the new owner lacks the running first and second moments. Restoring a checkpoint also has to reunite A with its state. Treat a physical slot as a permanent identity and A’s weights can end up paired with B’s momentum.

This explains why [the proposal’s configuration](https://github.com/VVsssssk/Megatron-LM/blob/20ab9021966633ed58adad867a9dd0891ba374bd/docs/moe_load_balance.md#L72-L86) measures migration intervals in successful optimizer updates. It even permits zero replica slots with migration alone. With just A and B, swapping them merely moves the 12-token workload to the other GPU. Placement alone needs more experts whose loads can be combined differently.

## How many rows should the replica take?

Let GPU 0 send $`x`$ rows to GPU 1. Suppose a row takes one unit of time and the GPUs synchronize at the end of the layer. Let $`c(x)`$ count only the extra time for copying, scheduling and gradient reduction that remains after overlap, with $`c(0)=0`$. In this simple model the layer takes

```math
T(x)=\max(12-x,\,4+x)+c(x),\qquad 0\le x\le12.
```

Moving four rows leaves eight on each GPU. Splitting A evenly moves six, leaving GPU 1 with ten once we count B. Even the four-row split breaks even at four units of exposed overhead.

GPU 0 has one eight-row GEMM while GPU 1 has two four-row GEMMs. If eight rows fit in a single tile but the two smaller problems each need their own tile, counting rows underestimates the work on GPU 1.

Even the trigger for reconsidering placement matters. Take four GPUs with loads `[14, 6, 6, 6]` and `[12, 12, 4, 4]`. Both average eight. The second has higher population variance (16 versus 12), yet the first takes longer under the linear model.

[FlexMoE, Section 5.3, Figure 6(a)](https://arxiv.org/pdf/2304.03946#page=15) compares two triggers for dynamic scheduling. The maximum-based trigger gave a 1.03× average speedup over the variance trigger, reaching 1.13× on Swin-MoE-L. The authors report that variance triggered more frequent decisions, many of which left the placement unchanged.
