# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

[中文](./FlashAttention.md) | English

- **Source**: [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- **Paper**: [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- **Official resources**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- **Published**: 2022-05-27
- **Scope**: A plain-language explainer written against arXiv v2 (2022-06-23), not a full translation. The paper is released under arXiv's default non-exclusive distribution license, not a Creative Commons one, so this note offers only explanation, derivations and recomputation, no full text. The authors are Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré (Stanford University, University at Buffalo, SUNY). Every number from the paper is cited by section or table; numbers I worked out myself are marked as estimates or recomputations. I recomputed the backward derivation in Appendix B, the IO counts in Appendix C and the block-sparse results in Appendix D with NumPy; the script is in Section 8. FlashAttention-2, 3 and 4 have notes of their own.

## The one-sentence version

Attention is slow not because it does many floating-point operations, but because that $`N \times N`$ intermediate matrix is read and written to memory over and over. FlashAttention combines tiling, online softmax and recomputation in a single CUDA kernel so the matrix never goes back to memory: it does more arithmetic, yet memory traffic drops to roughly 1/9 and the measured time to 1/5.7 — and the result is identical to the standard implementation, not an approximation.

## 1. A few terms first

| Term | What it means |
| --- | --- |
| HBM | GPU memory. An A100 has 40–80GB at 1.5–2.0TB/s (paper, Section 2.1). |
| SRAM | On-chip shared memory. 192KB per streaming multiprocessor on an A100, 108 of them, bandwidth estimated at about 19TB/s (paper, Section 2.1). An order of magnitude faster than HBM, several orders of magnitude smaller. |
| Arithmetic intensity | Operations performed per byte moved. Below a certain threshold, an operator is limited by memory bandwidth rather than by compute. |
| Compute-bound / memory-bound | The former's time is set by the operation count, as in a matrix multiply with a large inner dimension; the latter's by bytes moved, as in softmax, dropout and LayerNorm — elementwise and reduction operations. |
| kernel | One GPU invocation. Each kernel reads from HBM, computes, and writes back to HBM, so kernel boundaries are where memory traffic comes from. |
| Tiling | Cutting a large matrix into blocks small enough for SRAM, finishing one block on-chip before moving to the next. |
| Online softmax | Looking at one block at a time, maintaining the row max $`m`$ and the exponential sum $`\ell`$, and accumulating an exact softmax block by block. |
| Recomputation | Not saving the intermediate matrix in the forward pass, and recomputing it in the backward pass from the little that was kept. |
| IO complexity | How much data an algorithm moves between a fast and a slow level of memory, from Aggarwal and Vitter's 1988 external-memory model (paper, reference [1]). |

## 2. The problem it solves

### 2.1 The standard implementation moves the $`N \times N`$ matrix three times

Given $`Q, K, V \in \mathbb{R}^{N \times d}`$, attention is

```math
S = QK^\top, \qquad P = \mathrm{softmax}(S), \qquad O = PV
```

The standard implementation takes three steps, each going through memory (the paper's "Algorithm 0"): compute $`S`$ and write it back; read $`S`$, apply softmax to get $`P`$, write that back; read $`P`$ and compute $`O`$. Counted in elements, the three steps together make $`\Theta(Nd + N^2)`$ memory accesses, with the $`N^2`$ term appearing three times.

GPT-2 uses $`N = 1024`$ and $`d = 64`$, so $`N^2`$ is about 1.05 million while $`Nd`$ is only 65 thousand. In other words, **traffic is dominated entirely by that square matrix** — and the masking and dropout applied on top of it each add another pass.

### 2.2 Why earlier approaches did not fix this

Before this paper, the mainstream approach to long-sequence attention was approximation: sparsity (Reformer, Smyrf), low rank (Linformer, Performer), or a combination (Longformer, BigBird). These cut the operation count to linear or near-linear, but Section 1 of the paper points out that **many of them are not actually faster than the standard implementation** in wall-clock time, and so were not widely adopted. The reason is that they optimize the operation count, while what really decides the time is memory access.

## 3. Three key techniques

### 3.1 Online softmax: why tiling preserves exactness

The trouble with softmax is that it couples along a row: normalizing one row means seeing every element of it, and a row spans all positions of $`K`$.

Section 3.1 of the paper breaks softmax into parts that can be merged. For a vector $`x`$, let $`m(x)`$ be the max, $`f(x) = e^{x - m(x)}`$, and $`\ell(x)`$ the sum of $`f(x)`$. Subtracting the max guards against overflow, which is standard; the key is that after subtracting it, the statistics of two segments can be merged. Split $`x`$ into $`x^{(1)}`$ and $`x^{(2)}`$, and

```math
m(x) = \max\big(m(x^{(1)}),\ m(x^{(2)})\big)
```

```math
\ell(x) = e^{m(x^{(1)}) - m(x)}\,\ell(x^{(1)}) + e^{m(x^{(2)}) - m(x)}\,\ell(x^{(2)})
```

The second identity is clear once you work it through: every term in $`\ell(x^{(1)})`$ is measured against $`m(x^{(1)})`$, and multiplying by $`e^{m(x^{(1)}) - m(x)}`$ rebases it on the new $`m(x)`$. Since the new max is no smaller than the old one, that factor is at most 1 and cannot overflow.

**So carrying just the two numbers $`m`$ and $`\ell`$ is enough to consume the data block by block, rescaling the old result each time a new block arrives.** How the blocks are cut and in what order they are processed does not affect the final result — it is exactly what computing the whole thing at once would give, with no approximation. Footnote 2 of the paper calls this style of aggregation algebraic aggregation.

The output update works the same way. Line 12 of Algorithm 1 is

```math
O_i \leftarrow \mathrm{diag}(\ell_i^{\mathrm{new}})^{-1}\Big(\mathrm{diag}(\ell_i)\,e^{m_i - m_i^{\mathrm{new}}} O_i + e^{\tilde{m}_{ij} - m_i^{\mathrm{new}}}\,\tilde{P}_{ij} V_j\Big)
```

The $`\mathrm{diag}(\ell_i)`$ here is easy to miss: $`O_i`$ holds an already-normalized result, so it has to be multiplied back by the old denominator to recover the numerator before the new block can be added.

### 3.2 Tiling: KV outside, Q inside

Algorithm 1 is structured like this: the outer loop walks the blocks of $`K`$ and $`V`$, bringing them into SRAM where they stay for the whole inner loop; the inner loop walks the blocks of $`Q`$, computes a $`B_r \times B_c`$ tile of the score matrix, finishes the softmax update in place, and writes the output back to memory. The $`N \times N`$ matrix exists only briefly in SRAM as small tiles, and never goes back to memory.

The block sizes are $`B_c = \lceil M / 4d \rceil`$ and $`B_r = \min(\lceil M / 4d \rceil, d)`$, where $`M`$ is the SRAM capacity. That 4 comes from what has to fit in SRAM at once: a $`K`$ block, a $`V`$ block, a $`Q`$ block and the output accumulator, each $`B \times d`$, so $`4Bd`$ in total; set that equal to $`M`$ and solve. $`B_r`$ is also capped at $`d`$ because the score tile is $`B_r B_c`$, a term that grows quadratically.

### 3.3 Recomputation: trading compute for bandwidth

The backward pass needs $`S`$ and $`P`$ to compute gradients. Saving them costs $`O(N^2)`$ memory plus a write and a read. FlashAttention instead keeps only the output $`O`$, the statistics $`m`$ and $`\ell`$, and the dropout random-number state; in the backward pass it reads the blocks of $`Q`$ and $`K`$ into SRAM again and recomputes the tiles it needs.

This amounts to a form of selective gradient checkpointing, but with one difference worth noting: **ordinary gradient checkpointing trades time for memory and gets slower, whereas here the extra arithmetic is more than paid for by the memory traffic saved, so the net effect is faster.** On hardware where bandwidth is scarcer than compute, that trade pays.

### 3.4 Fusing it into one kernel

With tiling, the whole chain (matrix multiply, softmax, optional masking and dropout, another matrix multiply) fits in a single CUDA kernel, with no intermediate results going back to memory. This shows up clearly in the measurements: the speedup is larger with masking and dropout, because the standard implementation needs several extra kernels for them (see Section 6).

## 4. How much memory traffic it saves

### 4.1 The core result

Theorem 2 of the paper: with $`d \le M \le Nd`$, standard attention needs $`\Theta(Nd + N^2)`$ memory accesses and FlashAttention needs $`\Theta(N^2 d^2 M^{-1})`$.

The derivation takes three steps. $`K`$ and $`V`$ are in the outer loop and each read once, which is $`\Theta(Nd)`$; $`Q`$ and $`O`$ are in the inner loop and have to be reread for every KV block, so they are swept $`T_c = N / B_c`$ times, which is $`\Theta(Nd\,T_c)`$. Solving the SRAM capacity constraint gives $`B_c = \Theta(M/d)`$, hence $`T_c = \Theta(Nd/M)`$, and substituting gives the result.

Section 3.2 also gives a lower bound (Proposition 3): no algorithm computes exact attention in $`o(N^2 d^2 M^{-1})`$ accesses for all $`M \in [d, Nd]`$. The proof only needs the single point $`M = \Theta(Nd)`$ — substituting there gives $`o(Nd)`$, but the inputs and output alone are $`\Theta(Nd)`$ elements and all start in memory, so any algorithm needs at least $`\Omega(Nd)`$ accesses, a contradiction.

That lower bound covers only part of the range of $`M`$, and the paper lists a parameterized lower bound in terms of $`M`$ as future work; the abstract's wording is "optimal for a range of SRAM sizes". The complete answer came from later work, see Section 7.

### 4.2 That table in Section 2 of the paper

Figure 2 (left) reports measurements for GPT-2 medium (sequence length 1024, head dimension 64, 16 heads, batch size 64) on an A100, forward plus backward:

| | Standard attention | FlashAttention |
| --- | --- | --- |
| GFLOPs | 66.6 | 75.2 |
| Memory traffic (GB) | 40.3 | 4.4 |
| Time (ms) | 41.7 | 7.3 |

**This table is the key to the whole paper**: 13% more arithmetic, memory traffic down to about 1/9, time down to about 1/5.7. If time were set by the operation count, FlashAttention should be slower; it is the opposite, which means bandwidth is what dominates.

### 4.3 Constants can flip the conclusion

Theorem 2 is asymptotic, so the constants are hidden. I counted memory accesses line by line following the derivation in Section 3.2 (script in Section 8) and compared against the standard implementation:

| $`N`$ | $`d`$ | $`M`$ (elements) | FlashAttention | Standard attention | Ratio |
| --- | --- | --- | --- | --- | --- |
| 2048 | 64 | 16384 | 13,242,368 | 17,301,504 | 1.31 |
| 2048 | 64 | 65536 | 3,608,576 | 17,301,504 | 4.79 |
| 2048 | 32 | 32768 | 1,839,104 | 17,039,360 | 9.27 |
| 2048 | 128 | 32768 | 26,218,496 | 17,825,792 | 0.68 |

The last row is my own calculation and is worth noting: with head dimension 128 and a smallish SRAM, **this model says memory accesses are about 47% higher than the standard implementation**. The advantage comes from the $`d^2 / M`$ term, which degrades quickly as $`d`$ grows. That explains an observation in Appendix E.5: with head dimension 128 and no masking, the measured speedup falls to about 1x.

Also, the 9x in Section 4.2 is a measurement. Using the counts above on the same parameters, the model only gives about 3x — the measured figure is higher, and also includes things like the extra intermediates PyTorch saves. So the 9x should not be read as a direct consequence of the theorem.

## 5. One key simplification in the backward pass

The backward derivation is in Appendix B.2. Start with the chain rule: $`O = PV`$ gives $`dV = P^\top dO`$ and $`dP = dO\,V^\top`$; the Jacobian of softmax is $`\mathrm{diag}(y) - yy^\top`$, so

```math
dS_{ij} = P_{ij}\big(dP_{ij} - D_i\big), \qquad D_i := \sum_j P_{ij}\,dP_{ij}
```

The problem is $`D_i`$: by definition it is the inner product of two rows of length $`N`$, and a tiled algorithm only has tiles, never a whole row. The paper's simplification is (Appendix B.2, Equation 4)

```math
D_i = \sum_j P_{ij}\,\big(do_i^\top v_j\big) = do_i^\top \Big(\sum_j P_{ij} v_j\Big) = do_i^\top o_i
```

Pull $`do_i`$ out of the sum, and what is left in the parentheses is the output $`o_i`$ the forward pass already computed. **A reduction over length $`N`$ has become an inner product of two vectors of length $`d`$**, and one that can be computed once before the backward loop starts. This is also why the forward pass must save the output: $`O`$ is not just the result, it is raw material for the backward pass.

Two more points:

- **The dropout mask is not saved.** Storing an $`N \times N`$ mask costs $`O(N^2)`$ memory. The forward pass saves only the random-number state, and the backward pass replays it in the same order to get the identical mask.
- **$`dQ`$ is the read-write hot spot.** $`dK_j`$ and $`dV_j`$ sum over the inner index, so they accumulate in SRAM and are written once; $`dQ_i`$ sums over the outer index, and SRAM cannot hold all of $`dQ`$, so each pass has to read, accumulate and write it back, $`T_c`$ times in all. This asymmetry is the main constraint on backward implementations and the focus of optimization in later versions.

Theorem 5 gives the backward IO complexity as $`\Theta(N^2 d^2 M^{-1})`$ too, the same order as the forward. But the backward does about 2.5x the matrix multiplies of the forward (5 per tile against 2), and the measured backward-to-forward time ratio also settles at about 2.5 for long sequences (my calculation from Tables 9 and 10 in Appendix E) — which says both are compute-bound at long sequence lengths.

## 6. Experimental results

### 6.1 Faster training

- **BERT-large** (sequence length 512, 8 A100s): 17.4 ± 1.4 minutes to reach the MLPerf target accuracy, against Nvidia's MLPerf 1.1 record of 20.0 ± 1.5 minutes, about 15% faster (Table 1). The two intervals overlap, so what matters here is the gap between the means and the consistency across 10 runs.
- **GPT-2** (OpenWebText, 8 A100s): small drops from HuggingFace's 9.5 days to 2.7 days, medium from 21.0 days to 6.9 days, about 1.7x faster than Megatron-LM (Table 2). **Perplexity is identical**, because the model definition does not change.
- **Long-Range Arena** (sequence length 1K–4K): accuracy on par with a standard Transformer at 2.4x the speed; the block-sparse version reaches 2.8x (Table 3). Footnote 3 admits that LRA accuracy depends heavily on tuning, so the only conclusion available here is "no loss of accuracy".

### 6.2 Longer context makes better models

This is the most interesting part of the paper: saving memory lets the context grow, and a longer context improves quality, so an efficiency optimization turns into a quality gain.

Table 4: going from 1K to 4K context drops GPT-2 small's perplexity from 18.2 to 17.5, while training time rises only from 2.7 to 3.6 days — **still 30% faster than Megatron at 1K context**. Put another way: 4x the sequence length for about 33% more time, where in a standard implementation the attention part alone would get 16x more expensive.

Long-document classification (Table 5, micro-F1): MIMIC-III rises from 52.8 at length 512 to 57.1 at 16K, ECtHR from 72.2 to 80.7 at 8K. The "6.4 points of lift" in the abstract is the average of those two gains (+4.3 and +8.5). Note that ECtHR falls back to 79.2 at 16K, **so the gain is not monotonic**.

Path-X and Path-256 (Table 6): every previous Transformer either ran out of memory or stayed at chance level on these tasks. FlashAttention reaches 61.4% on Path-X (sequence length 16K) and the block-sparse version 63.1% on Path-256 (64K). This is not "a bit faster" but infeasible becoming feasible.

### 6.3 Benchmarking attention itself

Appendix E gives 13 tables, 9 through 21. A few derived conclusions computed from the original numbers:

**The speedup grows with the extras.** Dividing Table 11 by Table 20 (both forward plus backward, one with dropout and masking and one without) shows what each implementation pays for those elementwise operations: at long sequences PyTorch is 2.3–2.5x slower, FlashAttention only about 1.25x. This is the most direct evidence for kernel fusion — PyTorch's extra cost is additional $`N \times N`$ traffic, which grows as $`N^2`$, while FlashAttention just does a few more elementwise operations in SRAM.

**How time grows.** In Table 20, each doubling of the sequence length multiplies FlashAttention's time by close to 4 (that is $`O(N^2)`$: it did not change the computational complexity, only the constant), and the block-sparse version by close to 2 (that is $`O(N)`$).

**Memory.** In Table 21, FlashAttention's memory multiplies by exactly 2 per doubling from length 512 on, while PyTorch's goes from 2.9x to 3.9x, approaching 4x. The paper's "up to 20x more memory efficient" comes from length 4096 (17024 ÷ 836 ≈ 20.4), and "still 2x better than Linformer" from 64K (26252 ÷ 13376 ≈ 1.96).

**The comparison against Apex FMHA deserves its own look** (Table 7). FMHA was the fastest short-sequence implementation at the time, tuned for BERT. FlashAttention's forward pass is faster (0.81ms against 1.14ms at length 512) and its **backward slightly slower** (2.00ms against 1.81ms, because it recomputes), for a combined 4% slower at length 128, 8% faster at 256 and 5% faster at 512. So in the range FMHA was built for, it is not a clean sweep; the real advantages are long sequences (which FMHA cannot run) and memory (which FMHA cannot save).

### 6.4 Validation across hardware

Appendix E.5 measures speedups in four configurations, which can be used to check the three predictions of $`\Theta(N^2 d^2 / M)`$:

| Hardware / configuration | Speedup | Prediction it matches |
| --- | --- | --- |
| A100, head dimension 64 | about 2x plain, about 4x with extras | Baseline |
| A100, head dimension 128 | down to about 1.05x plain; about 3.25x with a causal mask | Larger $`d`$ means larger $`d^2/M`$ and less advantage |
| RTX 3090 | 2.9–4.7x with extras, above the A100 | Lower bandwidth (about 900GB/s against 1.5TB/s) makes saved IO worth more |
| T4 | about 1.5x plain at long sequences | Smaller SRAM means smaller $`M`$ and less saving |

The first two predictions match cleanly. The third holds only without the extras: with dropout and masking, the T4's speedup at lengths 128–256 (3.75x and 3.2x) is actually above the A100's (both about 2.2x), because PyTorch's elementwise overhead is larger on a T4 to begin with and masks the effect of the smaller SRAM. So "less speedup on T4" should be read as "less at long sequences without the extras".

Why a causal mask rescues the head-dimension-128 case: it is itself a form of block sparsity — the upper-triangular tiles are masked out entirely and can be skipped, and the longer the sequence, the closer the skipped fraction gets to half.

## 7. Block sparsity, and what came later

### 7.1 Block sparsity is just one extra check

The block-sparse variant in Section 3.3 differs from the full algorithm only by a line at the top of the inner loop saying "skip this tile if it is all zeros". Because the check sits **before** the $`Q`$ block is read, skipping a tile saves not just arithmetic but that round of memory traffic. Proposition 4 gives $`\Theta(Nd + N^2 d^2 M^{-1} s)`$, where $`s`$ is the fraction of nonzero tiles.

The $`\Theta(Nd)`$ term cannot be multiplied by $`s`$, because the output is always a dense $`N \times d`$ matrix and has to be written out however sparse the mask is.

Two details the paper does not spell out, but which come up in practice. First, **skipping is not an optional optimization**: actually processing a fully masked tile computes $`\exp(-\infty - (-\infty))`$, which is NaN. Second, **every tile row needs at least one nonzero tile**, or the softmax for those rows is undefined; a butterfly mask always includes the diagonal tile and satisfies this automatically.

The sparsity pattern is a fixed butterfly structure (reference [17]), not learned during training. The theoretical justification for butterfly structures is that they can approximate any sparsity pattern ([16]). I checked a structure of the same family following the description in [17]: each tile row has $`\log_2 T + 1`$ nonzero tiles ($`T`$ being the number of tiles), and treating those connections as a graph, its diameter is exactly $`\log_2 T`$ — meaning that with enough layers stacked, information can travel between any two positions. That can explain why a fixed pattern loses little accuracy, though the paper does not make this argument.

On measurements, I computed the block-sparse speedup over the dense version from Table 11: 2.1x at length 512, 4.9x at 2K, 146x at 64K. The "2–4x faster than FlashAttention" in the introduction corresponds to the 1K–2K range, which is the sequence length range of LRA. But block sparsity can be slower at short lengths — in Table 18 it is 3–7x slower at lengths 128–512, because there are too few tiles, the butterfly mask is nearly dense, and the implementation has a fixed overhead.

### 7.2 The three directions the paper suggests

Appendix D.2 suggests three extensions, each a single paragraph with no algorithm or experiment.

**Multi-GPU attention.** When a sequence is too long for one card, the $`K`$ and $`V`$ of a single head have to be spread across several cards, and then no card can finish the softmax on its own. Fortunately the cross-card merge uses exactly the formula from Section 3.1 — treat "one card" as "one block" and the result stays exact (I checked: error about $`2 \times 10^{-14}`$). Estimating roughly from A100 compute and NVLink bandwidth, once each card holds about 1K tokens or more, the transfers can hide behind the computation. Ring Attention ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889)) and DeepSpeed Ulysses ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509)) later did this along two different routes.

**Sparse MLPs.** A dense MLP is compute-bound, but the paper notes that sparsifying it often makes it memory-bound, so the speedup is not proportional to the sparsity. I estimated this with a roofline model ($`B = n = 4096`$, A100): once the weight density drops to around 10%, arithmetic intensity falls below the ridge point, and sparsifying further pins the time to moving activations, with the ideal speedup saturating around 10x. MegaBlocks ([arXiv:2211.15841](https://arxiv.org/abs/2211.15841)) later rewrote MoE as block-sparse matrix multiplication, consistent with this judgment: sparsity has to land at tile granularity to actually be fast.

**Kernel methods.** The paper's analogy is that the attention matrix is generated from $`Q`$ and $`K`$ and a kernel matrix from data points, so both can keep only the small data and recompute by tiles. The analogy can be made sharper — Nadaraya-Watson regression with a Gaussian kernel **is** softmax attention in $`d+1`$ dimensions: expand $`-\|x_i - x_j\|^2 / 2\sigma^2`$, the term depending only on $`i`$ cancels between numerator and denominator, and the remaining two terms are exactly an inner product. I checked it: the two agree to about $`10^{-15}`$. This matters more for kernel methods: at $`N = 10^6`$ a single-precision kernel matrix would take 4TB, so not materializing it is not an optimization but the only option.

### 7.3 The gap in the lower bound was closed later

Proposition 3 holds only at the single point $`M = \Theta(Nd)`$, and the true bound in between was left open. Later work answered it completely:

- Saha and Ye ([arXiv:2402.07443](https://arxiv.org/abs/2402.07443)) proved that for $`M \ge d^2`$ the tight bound is exactly $`N^2 d^2 / M`$, so **FlashAttention is IO-optimal in that range**, while for $`M < d^2`$ a better algorithm exists. These lower bounds do not depend on using naive matrix multiplication.
- Li et al. ([arXiv:2410.09397](https://arxiv.org/abs/2410.09397)) used the red-blue pebble game to give tight bounds for the backward pass at all cache sizes, confirming optimality for both passes with a large cache and a better algorithm with a small one.

So "FlashAttention is IO-optimal" needs its conditions attached, and the complete result comes from 2024 work, not from this paper.

### 7.4 How the versions evolved

| Version | Main change | Gain |
| --- | --- | --- |
| v1 (this paper) | Tiling, recomputation, IO analysis | 2–4x over the standard implementation |
| v2 | Fewer non-matmul operations, parallelism along the sequence, different warp partitioning | About 2x over v1, 50–73% of A100 peak |
| v3 | Hopper asynchrony and warp specialization, FP8 | Up to 740 TFLOPs/s in FP16 on an H100 |
| v4 | Software-emulated exponentials and conditional rescaling on Blackwell | Up to 1613 TFLOPs/s on a B200 |

All of them share the same mathematical core: online softmax plus tiled matrix multiplies plus recomputation. What changes is how the work is divided among threads.

One point worth mentioning: Algorithm 1 puts KV in the outer loop and Q in the inner one, while many implementations (including the FlashAttention-2 forward pass) swap them. The two orders have the same IO order of growth, and **the swapped one has a smaller constant** (one fewer move of the output accumulator per pass), provided the blocks are sized for whichever operand stays resident. Swapping also brings two benefits: each Q block finishes and writes back independently, with no cross-tile reduction, and a causal mask lets the loop exit early.

## 8. Recomputation script

That simplification in Appendix B.2 ($`D_i = do_i^\top o_i`$) is what makes the whole backward pass tileable, and it is also the easiest thing to get wrong. The NumPy code below puts the standard backward pass and the tiled one side by side; the tiled path uses only the $`O`$, $`m`$ and $`\ell`$ left by the forward pass and stores no $`N \times N`$ matrix:

```python
import numpy as np

rng = np.random.default_rng(0)
N, d, Br, Bc = 256, 32, 32, 32
Q, K, V, dO = (rng.standard_normal((N, d)) for _ in range(4))
tau = d ** -0.5

# Standard: keep the N×N P, then apply the backward formulas
S = tau * Q @ K.T
P = np.exp(S - S.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
O = P @ V
dP = dO @ V.T
dS = P * (dP - (P * dP).sum(1, keepdims=True))
ref = (tau * dS @ K, tau * dS.T @ Q, P.T @ dO)

# Tiled backward: only O, m, l from the forward pass, no N×N matrix stored
m, l = (tau * Q @ K.T).max(1), np.exp(S - S.max(1, keepdims=True)).sum(1)
D = (dO * O).sum(1)                                  # the key step: D_i = do_i · o_i
dQ, dK, dV = (np.zeros_like(x) for x in (Q, K, V))
for j in range(0, N, Bc):
    for i in range(0, N, Br):
        Sij = tau * Q[i:i+Br] @ K[j:j+Bc].T          # recomputed, not read back
        Pij = np.exp(Sij - m[i:i+Br, None]) / l[i:i+Br, None]
        dV[j:j+Bc] += Pij.T @ dO[i:i+Br]
        dSij = Pij * (dO[i:i+Br] @ V[j:j+Bc].T - D[i:i+Br, None])
        dQ[i:i+Br] += tau * dSij @ K[j:j+Bc]         # read-modify-write in HBM
        dK[j:j+Bc] += tau * dSij.T @ Q[i:i+Br]       # accumulated in SRAM

for name, a, b in zip(("dQ", "dK", "dV"), (dQ, dK, dV), ref):
    print(f"{name} max abs err {np.abs(a - b).max():.1e}")
print("dS rows sum to 0:", np.allclose(dS.sum(1), 0))
```

Output:

```text
dQ max abs err 6.1e-16
dK max abs err 5.6e-16
dV max abs err 5.0e-16
dS rows sum to 0: True
```

All three gradients agree to within double-precision rounding error. That last line checks a property you can use to sanity-check an implementation: softmax is unchanged by adding a constant to a whole row, so the gradient along the all-ones direction must vanish, and every row of $`dS`$ sums to exactly 0.

I recomputed the memory-access counts in Section 4.3, the block-sparse results in Section 7.1 and the three extensions in Section 7.2 the same way, with the conclusions written into those sections.

## 9. What to take away from this paper

**Count memory traffic before counting floating-point operations.** On hardware where bandwidth is scarcer than compute, an algorithm that computes more and moves less often beats one that computes less and moves more. This principle reappears throughout FlashAttention-2, 3 and 4 and in nearly all high-performance kernel work since.

Three more things are easy to misread and worth keeping straight:

- **It is exact**, not an approximation. The output matches the standard implementation to within floating-point error, so it can replace an existing implementation directly, with no retuning or quality revalidation. That is the fundamental difference from methods like Reformer and Linformer, and the reason it became infrastructure.
- **It did not reduce the computational complexity.** The time still grows as $`N^2`$; what it saves is the constant, the memory traffic. Only the block-sparse version brings the growth down to linear.
- **The advantage depends on the parameters.** With a large head dimension and a small SRAM the gain shrinks sharply, and in the extreme the IO model even turns negative (see Section 4.3).
