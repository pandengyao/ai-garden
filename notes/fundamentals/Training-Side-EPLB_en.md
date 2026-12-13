# Training-Side MoE Load Balancing: Expert Replication, Gradient Reduction and Optimizer State

[中文](./Training-Side-EPLB.md) | English

- **Source**: [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) · [Megatron-LM PR #8500](https://github.com/NVIDIA/Megatron-LM/pull/8500)
- **Research date**: 2026-12-13

Copy a busy expert to a second GPU and send it four tokens. Every forward output matches and the load is balanced. At the next optimizer step those four tokens can still receive twice their intended weight.

The denominator is the trap. It seems natural to average gradients locally and then average the two results. But the second GPU hosts another expert alongside the replica. **The two GPUs have equal token counts while the two copies of the same expert do not.**

## Work through one backward pass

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

global_tokens = len(a) + 4
g = (sum(home) + sum(replica)) / global_tokens
assert g == mean(a + [0] * 4) == 1.5
```

Each of the three numbers answers a different question.

| Reduction | Per token at home | Per token on replica | Result |
| --- | --- | --- | --- |
| Mean over A’s 12 tokens | 1/12 | 1/12 | 2 |
| Equal mean of A’s local means | 1/16 | 1/8 | 2.5 |
| Mean over all 16 tokens | 1/16 | 1/16 | 1.5 |

For a global token mean, the second row doubles each replica token’s weight. Weighting the two local means by 8/12 and 4/12 gets us only to the first row. A factor of 12/16 is still missing. In an implementation I’d keep the original loss normalization and sum the contributions to each logical parameter. If upstream gradients already include 1/16, dividing again after reduction introduces another error.

With top-k routing a token can generate multiple expert assignments. If the loss averages over valid input tokens, extra assignments do not enlarge the denominator. The same reasoning applies to sequence weighting. Local row counts give the scheduler too little information to reconstruct the weight of each sequence.

## Borrowing compute or changing the owner?

[DeepSeek’s placement algorithm](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L44-L119) allocates replicas from estimated load and packs physical experts onto GPUs. I chose the 8/4 split to equalize total work. The planner may choose a different layout. Training adds two questions about each logical expert. Who applies the update, and who holds the state needed for the next step?

**Temporary replica.** Suppose one update accumulates two microbatches. GPU 0 processes all of A’s first microbatch and stores $`g_1`$ in its gradient buffer. GPU 1 joins only for the second. Before the update A needs

```math
g_A=g_1+g_{2,\mathrm{home}}+g_{2,\mathrm{replica}}.
```

Overwriting the buffer with the second reduction loses the first microbatch. Copying the accumulated $`g_1`$ to the replica and then summing both full buffers counts it twice. The [Megatron-LM proposal](https://github.com/NVIDIA/Megatron-LM/pull/8500) accumulates replica contributions into the owner’s `main_grad`. That separates the work just delegated from earlier gradients. A good test gives the first microbatch a nonzero gradient and changes the replica layout only for the second.

**Migrating the resident expert.** If GPU 1 takes ownership of A, copying parameters suffices for the immediate forward pass. With Adam, even identical incoming gradients may lead to different updates if the new owner lacks the running first and second moments. Restoring a checkpoint also has to reunite A with its state. Treat a physical slot as a permanent identity and A’s weights can end up paired with B’s momentum.

This explains why [the proposal’s configuration](https://github.com/VVsssssk/Megatron-LM/blob/20ab9021966633ed58adad867a9dd0891ba374bd/docs/moe_load_balance.md#L72-L86) measures migration intervals in successful optimizer updates. It even permits zero replica slots with migration alone. With just A and B, swapping them merely moves the 12-token workload to the other GPU. Placement alone needs more experts whose loads can be combined differently.

## Peak load falls from 12 to 8. How much time does that buy?

Assume expert compute scales linearly with rows and both GPUs synchronize at the end of the layer. The wait falls from 12 time units to 8. That leaves a budget of 4 for replication, reduction and scheduling. Counting exposed costs on the critical path, with overlaps counted once, a gain requires

```math
\Delta T_{\mathrm{compute}}>
T_{\mathrm{copy}}^{\mathrm{exposed}}+
T_{\mathrm{reduce}}^{\mathrm{exposed}}+
T_{\mathrm{schedule}}^{\mathrm{exposed}}.
```

GPU 1 is the reason I’d be wary of that ideal 1.5× speedup. GPU 0 has one eight-row matrix. GPU 1 has two four-row matrices. With a sufficiently large row tile, each four-row problem takes a partially filled tile while the eight-row problem may fit in one. Equal token counts can produce different tile counts. Shrink the microbatch further and fewer rows are available to save, while the bytes in an expert copy stay the same.

For this experiment I’d put two times side by side, both measured from the same layer boundary. When does the slowest GPU finish expert computation? When does the last replica gradient reach its owner? If computation finishes earlier but that last gradient arrives past the original synchronization point, the load chart will look much better than the step time.
