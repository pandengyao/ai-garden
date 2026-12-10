# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

[中文](./FlashAttention.md) | English

- **Source**: [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- **Paper**: [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- **Official resources**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- **Published**: 2022-05-27
- **Scope**: An in-depth explainer written against arXiv v2 (2022-06-23), not a full translation. The paper is released under arXiv's default non-exclusive distribution license, not a Creative Commons one, and it grants no third-party right to translate or adapt, so this note offers only explanation, derivation and recomputation. The authors are Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré (Stanford University, University at Buffalo, SUNY). Every number from the paper is cited by section, theorem or table; numbers I worked out myself are marked as estimates or recomputations, and all three scripts were run locally with their output copied verbatim. I verified the backward derivation in Appendix B, the four proofs in Appendix C and the block-sparse results in Appendix D. FlashAttention-2, 3 and 4 have notes of their own.

## The one-sentence version

Attention is slow not because it does many floating-point operations, but because that $`N \times N`$ intermediate matrix is read and written to memory over and over. FlashAttention folds tiling, online softmax and recomputation into a single CUDA kernel so the matrix never goes back to memory: it does 13% more arithmetic, yet memory traffic drops to roughly 1/9 and the measured time to 1/5.7, and the result matches the standard implementation to within floating-point error, not an approximation.

## 1. A few terms first

| Term | What it means |
| --- | --- |
| HBM | GPU memory. An A100 has 40–80GB at 1.5–2.0TB/s (paper, Section 2.1). |
| SRAM | On-chip shared memory. 192KB per streaming multiprocessor on an A100, 108 of them, bandwidth estimated at about 19TB/s (paper, Section 2.1). An order of magnitude faster than HBM, several orders of magnitude smaller. |
| Arithmetic intensity | Operations performed per byte moved. Below a certain threshold an operator is limited by memory bandwidth rather than by compute. |
| Compute-bound / memory-bound | The former's time is set by the operation count, as in a matrix multiply with a large inner dimension; the latter's by bytes moved, as in softmax, dropout and LayerNorm — elementwise and reduction operations. |
| kernel | One GPU invocation. Each kernel reads from HBM, computes, and writes back to HBM, so kernel boundaries are where memory traffic comes from. |
| Tiling | Cutting a large matrix into blocks small enough for SRAM, finishing one block on-chip before moving to the next. |
| Online softmax | Looking at one block at a time, maintaining the row max $`m`$ and the exponential sum $`\ell`$, and accumulating an exact softmax block by block. |
| Recomputation | Not saving the intermediate matrix in the forward pass, and recomputing it in the backward pass from the little that was kept. |
| IO complexity | How much data an algorithm moves between a fast and a slow level of memory, from Aggarwal and Vitter's 1988 external-memory model (paper, reference [1]). |
| Algebraic aggregation | An aggregation whose global result can be merged from finitely many per-block statistics (paper, footnote 2, citing [33]). Sums and means qualify; medians do not. |

## 2. The problem it solves

### 2.1 The standard implementation moves the $`N \times N`$ matrix three times

Given $`Q, K, V \in \mathbb{R}^{N \times d}`$, attention is

```math
S = QK^\top, \qquad P = \mathrm{softmax}(S), \qquad O = PV
```

The standard implementation takes three steps, each going through memory (the paper's "Algorithm 0"). Counting the traffic of each step in elements:

| Step | Reads | Writes | Accesses |
| --- | --- | --- | --- |
| Compute $`S = QK^\top`$ | $`Q, K`$: $`2Nd`$ | $`S`$: $`N^2`$ | $`\Theta(Nd + N^2)`$ |
| Compute $`P = \mathrm{softmax}(S)`$ | $`S`$: $`N^2`$ | $`P`$: $`N^2`$ | $`\Theta(N^2)`$ |
| Compute $`O = PV`$ | $`P, V`$: $`N^2 + Nd`$ | $`O`$: $`Nd`$ | $`\Theta(Nd + N^2)`$ |

The three steps together make $`\Theta(Nd + N^2)`$ accesses, with the $`N^2`$ term appearing three times.

GPT-2 uses $`N = 1024`$ and $`d = 64`$, so $`N^2`$ is about 1.05 million while $`Nd`$ is only 65 thousand. In other words, **traffic is dominated entirely by that square matrix**. And masking applies to $`S`$ while dropout applies to $`P`$, so those elementwise operations each add another pass. Section 2.2 notes that earlier work tried fusing masking with softmax (which is what Megatron does), but that only helps locally and leaves the square matrix going to memory.

### 2.2 Why earlier approaches did not fix this

Before this paper, the mainstream approach to long-sequence attention was approximation: sparsity (Reformer, Smyrf), low rank (Linformer, Linear Attention, Performer), or a combination (Longformer, BigBird, Scatterbrain). These cut the operation count to linear or near-linear, but Section 1 points out that **many of them are not actually faster than the standard implementation** in wall-clock time, and so were not widely adopted. The reason is that they optimize the floating-point operation count, while what really decides the time is memory access.

The hardware context the paper gives is this: GPU compute has long grown faster than memory bandwidth, so every operator with low arithmetic intensity becomes memory-bound. In a Transformer that covers softmax, LayerNorm, dropout and residual addition. IO-awareness has long been a first-class concern in database joins, image processing and numerical linear algebra; deep learning lacks the perspective partly because frameworks like PyTorch and TensorFlow give no fine-grained control over memory.

## 3. Three key techniques

### 3.1 Online softmax: why tiling preserves exactness

The trouble with softmax is that it couples along a row: normalizing one row means seeing every element of it, and a row spans all positions of $`K`$. That is where "attention cannot be tiled" comes from.

Section 3.1 breaks softmax into parts that can be merged. For a vector $`x`$, let $`m(x)`$ be the max, $`f(x) = e^{x - m(x)}`$, and $`\ell(x)`$ the sum of $`f(x)`$, so that $`\mathrm{softmax}(x) = f(x) / \ell(x)`$. Subtracting the max guards against overflow, which is standard; the key is that after subtracting it, the statistics of two segments can be merged. Split $`x`$ into $`x^{(1)}`$ and $`x^{(2)}`$, and

```math
m(x) = \max\big(m(x^{(1)}),\ m(x^{(2)})\big)
```

```math
\ell(x) = e^{m(x^{(1)}) - m(x)}\,\ell(x^{(1)}) + e^{m(x^{(2)}) - m(x)}\,\ell(x^{(2)})
```

The second identity is clear once you work it through. Suppose $`x_i`$ falls in the first segment, then

```math
f(x)_i = e^{x_i - m(x)} = e^{x_i - m(x^{(1)})} \cdot e^{m(x^{(1)}) - m(x)} = f(x^{(1)})_i \cdot e^{m(x^{(1)}) - m(x)}
```

That is, every term in $`\ell(x^{(1)})`$ is measured against the old baseline $`m(x^{(1)})`$, and multiplying the whole thing by $`e^{m(x^{(1)}) - m(x)}`$ rebases it on the new $`m(x)`$. Summing over $`f`$ gives the merge formula for $`\ell`$ above. Since the new max is no smaller than the old one, that factor is at most 1 and cannot overflow.

**So carrying just the two numbers $`m`$ and $`\ell`$ is enough to consume the data block by block, rescaling the old result each time a new block arrives.** How the blocks are cut and in what order they are processed does not affect the final result — it is exactly what computing the whole thing at once would give, with no approximation. Footnote 2 calls this algebraic aggregation.

The output update works the same way. Suppose the accumulation has reached block $`j`$, a new block arrives with statistics $`\tilde{m}`$ and $`\tilde{\ell}`$, and the new max is $`m^{\mathrm{new}} = \max(m, \tilde{m})`$. The old numerator is multiplied by $`e^{m - m^{\mathrm{new}}}`$, the new one by $`e^{\tilde{m} - m^{\mathrm{new}}}`$, and the sum divided by the new $`\ell^{\mathrm{new}}`$. That is line 12 of Algorithm 1:

```math
O_i \leftarrow \mathrm{diag}(\ell_i^{\mathrm{new}})^{-1}\Big(\mathrm{diag}(\ell_i)\,e^{m_i - m_i^{\mathrm{new}}} O_i + e^{\tilde{m}_{ij} - m_i^{\mathrm{new}}}\,\tilde{P}_{ij} V_j\Big)
```

The $`\mathrm{diag}(\ell_i)`$ here is easy to miss: $`O_i`$ holds an already-normalized result, so it has to be multiplied back by the old denominator to recover the numerator before the new block can be added. This is one of the most common implementation mistakes.

### 3.2 Tiling: KV outside, Q inside

Algorithm 1 is structured like this: the outer loop walks the blocks of $`K`$ and $`V`$, bringing them into SRAM where they stay for the whole inner loop; the inner loop walks the blocks of $`Q`$, computes a $`B_r \times B_c`$ tile of the score matrix, finishes the softmax update in place, and writes the output back to memory. The $`N \times N`$ matrix exists only briefly in SRAM as small tiles, and never goes back to memory.

Line by line:

| Line | What it does | Why |
| --- | --- | --- |
| 1 | Set block sizes $`B_c = \lceil M/4d \rceil`$, $`B_r = \min(\lceil M/4d \rceil, d)`$ | So several kinds of block fit in SRAM at once, see below |
| 2 | Initialize $`O = 0`$, $`\ell = 0`$, $`m = -\infty`$ in memory | These three odd values are exactly the right answer for empty input, see Section 4.1 |
| 5 | Outer loop over KV blocks | Each KV block is read from memory only once |
| 6 | Load $`K_j`$, $`V_j`$ into SRAM | Resident for the whole inner loop, reused by every Q block |
| 7–8 | Inner loop over Q blocks, load $`Q_i`$, $`O_i`$, $`\ell_i`$, $`m_i`$ | Reread once per KV block |
| 9–11 | Compute $`S_{ij}`$, get the tile's $`\tilde{m}`$, $`\tilde{\ell}`$, merge into new statistics | All in SRAM |
| 12–13 | Rescale, accumulate $`O_i`$, write back to memory | The formula from Section 3.1 |

The choice of block size deserves its own note. That 4 comes from what has to fit in SRAM at once: a $`K`$ block, a $`V`$ block, a $`Q`$ block and the output accumulator, each $`B \times d`$, so $`4Bd`$ in total; set that equal to $`M`$ and get $`B \approx M/4d`$. $`B_r`$ is also capped at $`d`$, because the score tile is $`B_r B_c`$, a term that grows quadratically — **that $`\min`$ is not there to prevent an array overrun, it is the score tile's capacity constraint doing its work**.

Also, $`m`$ has to be initialized to true negative infinity rather than some large negative number: only true $`-\infty`$ makes $`e^{m_i - m^{\mathrm{new}}} = 0`$ zero out the old term exactly when the first block arrives.

### 3.3 Recomputation: trading compute for bandwidth

The backward pass needs $`S`$ and $`P`$ to compute gradients. Saving them costs $`O(N^2)`$ memory plus a write and a read. FlashAttention instead keeps only the output $`O`$, the statistics $`m`$ and $`\ell`$, and the dropout random-number state; in the backward pass it reads the blocks of $`Q`$ and $`K`$ into SRAM again and recomputes the tiles it needs.

This amounts to a form of selective gradient checkpointing, but with one difference worth noting: **ordinary gradient checkpointing trades time for memory and gets slower, whereas here the extra arithmetic is more than paid for by the memory traffic saved, so the net effect is faster.** On hardware where bandwidth is scarcer than compute, that trade pays.

### 3.4 Fusing it into one kernel

With tiling, the whole chain (matrix multiply, softmax, optional masking and dropout, another matrix multiply) fits in a single CUDA kernel, with no intermediate results going back to memory and no repeated launch overhead. This shows up clearly in the measurements: the speedup is larger with masking and dropout, because the standard implementation needs several extra kernels for them (see the derived figures in Section 6.3).

## 4. What the four proofs say

Appendix C has four proofs. They share something worth stating first: **none of them uses any special structure of attention**, only two facts — the input and output sizes of a matrix multiply, and that a block, once in SRAM, can be reused arbitrarily many times. So the conclusions carry over to other operators where a large matrix is generated by low-rank factors, which is what the kernel-methods paragraph in Appendix D.2 is setting up.

### 4.1 Theorem 1: why the result is exact

Theorem 1 says Algorithm 1 returns exactly $`\mathrm{softmax}(QK^\top)V`$, with $`O(N^2 d)`$ arithmetic and $`O(N)`$ extra memory beyond inputs and output.

Correctness is proved by induction on $`j`$, the number of outer blocks processed. The invariant is: after outer iteration $`j`$, the $`(m, \ell, O)`$ in memory are exactly what exact attention over the first $`j`$ blocks would give.

**The base case $`j = 0`$ is easy to gloss over, but it has to hold.** With no columns yet, the conventions are that a row max is $`-\infty`$, an empty exponential sum is 0, and an empty product is the zero matrix — and line 2 initializes to exactly those three values. So those three odd values in Section 3.2 are not arbitrary; they are the exact answer for empty input.

The inductive step has three parts. The max is immediate: a whole row's max is the max of the two halves' maxima. The $`\ell`$ part is the merge formula from Section 3.1. The output part is the most informative step, and the paper gives a chain of simplifications; unpacked, it goes: expand $`O^{(j)}`$ via the inductive hypothesis into $`P_{:,:j} V_{:j}`$, at which point $`\mathrm{diag}(\ell^{(j)})`$ and the $`\mathrm{diag}(\ell^{(j)})^{-1}`$ inside the normalization **cancel exactly** (this is the "denormalization": multiply the already-normalized output back by the old denominator to recover the numerator); then rebase both exponential segments on $`m^{(j+1)}`$; and finally notice the two terms are one matrix product split by columns, which reassembles into the definition of $`\mathrm{softmax}`$.

The proof incidentally establishes two things: **block size is arbitrary** (it never uses the value of $`B_c`$, and works when $`N`$ is not a multiple of it), and **block order is arbitrary** (each step depends only on the set already processed). The script below checks $`(m, \ell, O)`$ against a freshly computed exact value for that prefix after every outer iteration, and then reruns with the block order shuffled:

```python
import numpy as np

rng = np.random.default_rng(0)
N, d, Br, Bc = 192, 16, 16, 24          # deliberately make N not a multiple of Bc
Q, K, V = (rng.standard_normal((N, d)) for _ in range(3))

def flash_forward(order):
    O = np.zeros((N, d)); l = np.zeros(N); m = np.full(N, -np.inf)
    seen = np.zeros(N, bool)
    for c0 in order:                    # outer loop: blocks of K and V
        c1 = min(c0 + Bc, N)
        for r0 in range(0, N, Br):      # inner loop: blocks of Q
            r1 = min(r0 + Br, N)
            S = Q[r0:r1] @ K[c0:c1].T
            mt = S.max(1); Pt = np.exp(S - mt[:, None]); lt = Pt.sum(1)
            mi, li = m[r0:r1], l[r0:r1]
            mn = np.maximum(mi, mt)     # merged row max
            ln = np.exp(mi - mn) * li + np.exp(mt - mn) * lt
            O[r0:r1] = ((li * np.exp(mi - mn))[:, None] * O[r0:r1]
                        + np.exp(mt - mn)[:, None] * (Pt @ V[c0:c1])) / ln[:, None]
            l[r0:r1], m[r0:r1] = ln, mn
        seen[c0:c1] = True
        S_seen = Q @ K[seen].T          # recompute the exact result over the columns seen so far
        E = np.exp(S_seen - S_seen.max(1, keepdims=True))
        assert np.allclose(m, S_seen.max(1))
        assert np.allclose(l, E.sum(1))
        assert np.allclose(O, (E / E.sum(1, keepdims=True)) @ V[seen])
    return O

blocks = list(range(0, N, Bc))
O1 = flash_forward(blocks)
O2 = flash_forward(list(rng.permutation(blocks)))   # shuffle the block order
S = Q @ K.T; P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
print("blocks:", len(blocks))
print("err vs standard attention:", f"{np.abs(O1 - P @ V).max():.1e}")
print("err after shuffling block order:", f"{np.abs(O1 - O2).max():.1e}")
```

Output:

```text
blocks: 8
err vs standard attention: 4.0e-15
err after shuffling block order: 1.3e-15
```

Both errors are at double-precision rounding level. On arithmetic, incidentally: each inner iteration does two $`B_r \times B_c \times d`$ matrix multiplies and the loop runs $`T_c T_r`$ times, totalling $`O(N^2 d)`$ — the **same order** as standard attention. Theorem 1 guarantees that saving IO costs nothing asymptotically in arithmetic; it does not say the arithmetic is less.

### 4.2 Theorem 2 and Proposition 3: how much is saved, and whether more is possible

Theorem 2: with $`d \le M \le Nd`$, standard attention needs $`\Theta(Nd + N^2)`$ memory accesses and FlashAttention needs $`\Theta(N^2 d^2 M^{-1})`$.

Three steps. $`K`$ and $`V`$ are in the outer loop and each read once, which is $`\Theta(Nd)`$; $`Q`$ and $`O`$ are in the inner loop and have to be reread for every KV block, so they are swept $`T_c = N/B_c`$ times, which is $`\Theta(Nd\,T_c)`$; the sum is dominated by the latter.

$`T_c`$ comes from the SRAM capacity constraint. SRAM has to hold $`K_j, V_j`$ ($`2B_c d`$), $`Q_i, O_i`$ ($`2B_r d`$) and $`S_{ij}`$ ($`B_r B_c`$) at once, giving three inequalities: $`B_c d = O(M)`$, $`B_r d = O(M)`$, $`B_r B_c = O(M)`$. Take $`B_c = \Theta(M/d)`$ (as large as possible, since smaller $`T_c`$ is better), substitute into the third to get $`B_r = O(d)`$, and take whichever of that and the second is tighter to get $`B_r = \Theta(\min(M/d, d))`$. Then $`T_c = \Theta(Nd/M)`$, and substituting back gives $`\Theta(N^2 d^2 / M)`$.

Proposition 3 gives a lower bound: no algorithm computes exact attention in $`o(N^2 d^2 M^{-1})`$ accesses for all $`M \in [d, Nd]`$. The proof only needs the single point $`M = \Theta(Nd)`$ — substituting there gives $`o(Nd)`$, but the inputs and output alone are $`\Theta(Nd)`$ elements and all start in memory, so any algorithm needs at least $`\Omega(Nd)`$ accesses, a contradiction.

The shape of that argument is worth remembering: it does not analyze the algorithm's internals but finds a point where the information-theoretic bound is already fixed, where upper and lower bounds must meet, and uses that to rule out "better everywhere". But note **what it does and does not prove**:

| Proved | Not proved |
| --- | --- |
| No algorithm is uniformly better for all $`M`$ | That $`\Theta(N^2d^2/M)`$ is tight at every $`M`$ |
| $`\Omega(Nd)`$ is tight at $`M = \Theta(Nd)`$ | The true bound for intermediate $`M`$ |
| A lower bound for exact attention | Lower bounds for approximate or sparse attention |

The paper itself lists a parameterized lower bound in terms of $`M`$ as future work, and the abstract's wording is "optimal for a range of SRAM sizes". The complete answer came from later work, see Section 7.3.

### 4.3 Theorem 5: the backward pass is the same order

Theorem 5 says the backward IO complexity is also $`\Theta(N^2 d^2 M^{-1})`$. The paper gives only a sketch; counting line by line the same way: $`K`$ and $`V`$ are each read once, $`dK`$ and $`dV`$ each written once (after accumulating in SRAM), $`Q`$, $`O`$ and $`dO`$ are swept $`T_c`$ times, and $`dQ`$ is read and written $`T_c`$ times.

**That the forward and backward passes are the same order is often overlooked but matters**: training time is forward plus backward, so if only the forward were fast the end-to-end gain would be diluted.

### 4.4 Constants can flip the conclusion

Theorem 2 is asymptotic, so the constants are hidden. I turned the derivation above into exact formulas and counted the accesses line by line:

```python
import math

def flash_fwd(N, d, M):
    """HBM accesses for Algorithm 1, counted in elements."""
    Bc = math.ceil(M / (4 * d))
    Tc = math.ceil(N / Bc)
    init = N * d + 2 * N              # line 2: initialize O, l, m
    kv = 2 * N * d                    # line 6: K and V each read once
    qo = Tc * (3 * N * d + 4 * N)     # lines 8, 12, 13: Q and O swept Tc times
    return init + kv + qo, Tc

def flash_bwd(N, d, M):
    """HBM accesses for Algorithm 4."""
    Bc = math.ceil(M / (4 * d))
    Tc = math.ceil(N / Bc)
    return 7 * N * d + Tc * (5 * N * d + 2 * N), Tc

def standard_fwd(N, d):
    """Algorithm 0: each of the three steps reads or writes the N×N matrix."""
    return 4 * N * d + 4 * N * N

print(f"{'N':>5} {'d':>4} {'M':>7} {'Tc':>4} {'flash':>12} {'standard':>12} {'ratio':>6}")
for N, d, M in [(1024, 64, 2**14), (2048, 64, 2**14), (2048, 64, 2**15),
                (2048, 64, 2**16), (2048, 32, 2**15), (2048, 128, 2**15)]:
    io, Tc = flash_fwd(N, d, M)
    std = standard_fwd(N, d)
    print(f"{N:>5} {d:>4} {M:>7} {Tc:>4} {io:>12,} {std:>12,} {std / io:>6.2f}")

print()
for N, d, M in [(2048, 64, 2**15), (4096, 64, 2**15)]:
    f, _ = flash_fwd(N, d, M)
    b, _ = flash_bwd(N, d, M)
    print(f"N={N}: fwd {f:,}, bwd {b:,}, bwd/fwd {b / f:.2f}")
```

Output:

```text
    N    d       M   Tc        flash     standard  ratio
 1024   64   16384   16    3,409,920    4,456,448   1.31
 2048   64   16384   32   13,242,368   17,301,504   1.31
 2048   64   32768   16    6,819,840   17,301,504   2.54
 2048   64   65536    8    3,608,576   17,301,504   4.79
 2048   32   32768    8    1,839,104   17,039,360   9.27
 2048  128   32768   32   26,218,496   17,825,792   0.68

N=2048: fwd 6,819,840, bwd 11,468,800, bwd/fwd 1.68
N=4096: fwd 26,484,736, bwd 44,040,192, bwd/fwd 1.66
```

That last ratio of 0.68 is worth noting: **with head dimension 128 and a smallish SRAM, this model says memory accesses are about 47% higher than the standard implementation**. The advantage comes from the $`d^2/M`$ term, which degrades quickly as $`d`$ grows. That explains an observation in Appendix E.5 — with head dimension 128 and no masking the measured speedup falls to about 1x — and why the paper stresses "for typical values of $`d`$ (64–128) and $`M`$ (around 100KB)": change the conditions and the conclusion can reverse.

The backward-to-forward IO ratio of about 1.66–1.68 is not the same thing as the time ratio of about 2.5 in the next section, which is set by the operation count.

**The counting model needs stating plainly, or the conclusion gets overused.** It counts the reads and writes written explicitly in the two pieces of pseudocode, in elements; for the standard implementation I assumed each input matrix is read once. But when a matrix does not fit in SRAM, a matrix multiply internally reloads input tiles, so the standard implementation's real traffic exceeds $`4Nd + 4N^2`$, while I counted FlashAttention's tiled accesses in fine detail. The two sides are not measured the same way, so the 0.68 above **is not enough to prove a reversal in real HBM traffic**; the safe statement is that the paper's asymptotic IO advantage does not guarantee a constant-factor advantage at every parameter setting. Real kernels also have cache hits, fused initialization and coalesced transactions, none of which this model captures.

## 5. The backward pass: that key simplification

The backward derivation is in Appendix B.2. It is the most technical part of the paper and the easiest to get wrong.

First a notational trap: the original says "$`q_i`$ and $`k_j`$ are the $`i`$-th and $`j`$-th columns of $`Q`$ and $`K`$", but the columns of $`Q \in \mathbb{R}^{N \times d}`$ are $`N`$-dimensional while $`q_i^\top k_j`$ needs $`d`$-dimensional ones. Read them as **rows** and every formula is consistent.

### 5.1 Deriving it term by term

The next three steps all use one rule, so derive it once: if $`C = AB`$ then $`dA = dC\,B^\top`$ and $`dB = A^\top dC`$. Which one gets transposed is fixed by the shapes.

**$`dV`$ is the simplest**, because $`V`$ appears only in the last linear operation and never passes through softmax. From $`O = PV`$, directly $`dV = P^\top dO`$.

**$`dP`$** likewise: $`dP = dO\,V^\top`$, that is $`dP_{ij} = do_i^\top v_j`$. The intuition is that nudging $`P_{ij}`$ up moves $`o_i`$ toward $`v_j`$, and the effect of that move on the loss is the inner product of the two.

**$`dS`$ has to pass through softmax**, which is the twistiest step. Softmax acts per row and the rows are independent, so consider one row. Write $`y = \mathrm{softmax}(x)`$ and differentiate in two cases: for $`j = k`$ the quotient rule gives $`y_j(1 - y_j)`$, and for $`j \ne k`$ it gives $`-y_j y_k`$, which combine into

```math
\frac{\partial y_j}{\partial x_k} = y_j(\delta_{jk} - y_k) \qquad \Longleftrightarrow \qquad J = \mathrm{diag}(y) - yy^\top
```

$`J`$ is symmetric, so it can be applied directly to the upstream gradient. Rearranging gives a very compact elementwise form:

```math
dS_{ij} = P_{ij}\big(dP_{ij} - D_i\big), \qquad D_i := \sum_j P_{ij}\,dP_{ij}
```

$`D_i`$ is the average of $`dP_{i:}`$ weighted by the distribution $`P_{i:}`$, so $`dS_{ij}`$ means "how far above average this position's gradient is, times its own probability". That is exactly softmax's character: it only cares about relative magnitudes, and its gradient only carries the part relative to the average.

This also yields a property **you can use to sanity-check an implementation**: $`\sum_j dS_{ij} = D_i - D_i \cdot 1 = 0`$, so every row of $`dS`$ sums to exactly 0. The reason is that softmax is unchanged by adding a constant to a whole row, so the gradient along the all-ones direction must vanish.

**$`dQ`$ and $`dK`$** follow from $`S_{ij} = q_i^\top k_j`$: $`dQ = dS\,K`$ and $`dK = dS^\top Q`$. Note the symmetry: $`dq_i`$ fixes $`i`$ and sums over $`j`$ (a row reduction), while $`dk_j`$ fixes $`j`$ and sums over $`i`$ (a column reduction). That row-versus-column difference decides directly which one can stay in SRAM and which must be written back to memory.

### 5.2 Why that simplification is decisive

The problem is $`D_i`$: by definition it is the inner product of two rows of length $`N`$, and a tiled algorithm only has tiles, cannot assemble a whole row, and would have to wait for every tile in a row to finish. The paper's simplification is (Appendix B.2, Equation 4)

```math
D_i = \sum_j P_{ij}\,\big(do_i^\top v_j\big) = do_i^\top \Big(\sum_j P_{ij} v_j\Big) = do_i^\top o_i
```

Pull $`do_i`$ out of the sum (it does not depend on $`j`$), and what is left in the parentheses is the output $`o_i`$ the forward pass already computed. Comparing the two:

| | By definition | By Equation 4 |
| --- | --- | --- |
| Vector length | $`N`$, grows with the sequence | $`d`$, fixed (64, say) |
| Data needed | Whole rows of $`P`$ and $`dP`$ | One row each of $`dO`$ and $`O`$, already saved |
| When it can be computed | After every tile in the row | Before the backward loop even starts |

**So this step is the entire reason the backward pass can be tiled**, and also why the forward pass must save the output: $`O`$ is not just the result, it is raw material for the backward pass. In matrix form it is $`D = \mathrm{rowsum}(dO \circ O)`$.

One thing worth probing: **does the identity still hold with dropout?** It does. The upstream gradient is then $`dP = (dO\,V^\top) \circ Z`$, and expanding by definition, $`D_i = \sum_j P_{ij} Z_{ij} (do_i^\top v_j) = do_i^\top \sum_j P_{ij}^{\mathrm{dropped}} v_j = do_i^\top o_i`$, where the last step uses the forward definition **with** dropout. The premise is that $`O`$ is the output the forward pass actually produced.

### 5.3 Two more points

**The dropout mask is not saved.** Storing an $`N \times N`$ mask costs $`O(N^2)`$ memory. The forward pass saves only the random-number state, and the backward pass replays it in the same order to get a bit-identical mask. Real implementations usually use a counter-based generator and derive a tile's random numbers from its indices, so the two passes need not even traverse in the same order.

**$`dQ`$ is the read-write hot spot.** $`dK_j`$ and $`dV_j`$ sum over the inner index, and with $`j`$ fixed in the outer loop the inner loop covers it exactly, so they accumulate in SRAM and are written once; $`dQ_i`$ sums over the outer index, and SRAM cannot hold all of $`dQ`$, so each pass has to read, accumulate and write it back, $`T_c`$ times in all. This asymmetry is the main constraint on backward implementations — parallelize over KV and $`dQ`$ needs atomic adds, parallelize over Q and $`dK`$, $`dV`$ need a reduction, and one side always crosses tiles. Later versions have kept working on it.

There is also an implementation-level optimization: Algorithm 4 computes $`D_i`$ inside the inner loop, but it depends only on $`i`$ and is recomputed for every $`j`$. Computing it in one separate sweep before the main loop (what FlashAttention-2 does) saves about 18% of the accesses by my count. **This shows that the bound in Theorem 5 is not a cost every implementation must pay, but the cost of this algorithmic structure.**

### 5.4 Recomputation script

The script below puts the standard backward pass and the tiled one side by side; the tiled path uses only the $`O`$, $`m`$ and $`\ell`$ left by the forward pass and stores no $`N \times N`$ matrix:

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

All three gradients agree to within double-precision rounding error, and the self-check property from Section 5.1 holds.

## 6. Experimental results

### 6.1 Faster training

- **BERT-large** (sequence length 512, 8 A100s): 17.4 ± 1.4 minutes to reach the MLPerf target accuracy (72.0% on masked language modeling), against Nvidia's MLPerf 1.1 record of 20.0 ± 1.5 minutes, about 15% faster (Table 1). The two intervals overlap, so what matters here is the gap between the means and the consistency across 10 runs. Worth noting: that 15% is won over an FMHA implementation that **already fuses masking with softmax and is tuned for BERT**.
- **GPT-2** (OpenWebText, 8 A100s): small drops from HuggingFace's 9.5 days to 2.7 days, medium from 21.0 days to 6.9 days, about 1.7x faster than Megatron-LM (Table 2). **Perplexity is identical** (18.2 for both on small), because the model definition does not change — which is also the fundamental advantage over approximate attention: no retuning or quality revalidation.
- **Long-Range Arena** (sequence length 1K–4K): accuracy on par with a standard Transformer (59.8 average against 59.3) at 2.4x the speed; the block-sparse version reaches 2.8x (Table 3). Footnote 3 admits that LRA accuracy depends heavily on tuning and that the authors' reproduced baselines beat the originally published ones, so the only conclusion available here is "no loss of accuracy", not an improvement.

### 6.2 Longer context makes better models

This is the most interesting part of the paper: saving memory lets the context grow, and a longer context improves quality, so an efficiency optimization turns into a quality gain.

Table 4: going from 1K to 4K context drops GPT-2 small's perplexity from 18.2 to 17.5, while training time rises only from 2.7 to 3.6 days — **still 30% faster than Megatron at 1K context**. Put another way: 4x the sequence length for about 33% more time, where in a standard implementation the attention part alone would get 16x more expensive.

Long-document classification (Table 5, micro-F1): MIMIC-III rises from 52.8 at length 512 to 57.1 at 16K, ECtHR from 72.2 to 80.7 at 8K. The "6.4 points of lift" in the abstract is the average of those two gains (+4.3 and +8.5). The paper offers an honest explanation of the difference: MIMIC is specialized medical text and more exposed to a distribution shift in document length, while ECtHR is general language. Note too that ECtHR falls back to 79.2 at 16K, **so the gain is not monotonic**.

Path-X and Path-256 (Table 6): the task is to decide whether two points in a 128×128 or 256×256 black-and-white image are connected by a path, fed to the model one pixel at a time, so the sequence is 16K or 64K long. Every previous Transformer either ran out of memory or stayed at chance level, and that barrier even motivated research into alternative architectures such as S4. FlashAttention reaches 61.4% on Path-X and the block-sparse version 63.1% on Path-256. **This is not "a bit faster" but infeasible becoming feasible.** The recipe is to pretrain on Path-64 and transfer by spatially interpolating the positional embeddings.

Footnote 4 explains an apparently odd result: the block-sparse version scores higher on the harder Path-256 (63.1) than on Path-X (56.0), because Path-256 has longer sequences but comparatively shorter paths.

### 6.3 Benchmarking attention itself

Appendix E's Tables 9 through 21 are 13 tables, organized by with/without dropout, with/without masking, and forward/backward/combined. The raw numbers make patterns hard to see, so below are several derived figures I computed from them.

**The speedup grows with the extras.** Dividing Table 11 by Table 20 (both forward plus backward, one with dropout and masking and one without) shows what each implementation pays for those elementwise operations:

| Implementation | 128 | 512 | 1024 | 2048 | 4096 |
| --- | --- | --- | --- | --- | --- |
| FlashAttention | 1.39 | 1.30 | 1.11 | 1.25 | 1.25 |
| PyTorch | 1.25 | 1.99 | 2.26 | 2.40 | 2.46 |

At long sequences PyTorch is 2.3–2.5x slower, FlashAttention only about 1.25x. This is the most direct evidence for kernel fusion — PyTorch's extra cost is additional $`N \times N`$ traffic growing as $`N^2`$, while FlashAttention just does a few more elementwise operations in SRAM at a fixed ratio.

**The backward-to-forward time ratio.** All four configurations converge to about 2.5 at long sequences. That matches the operation count exactly: 2 matrix multiplies per tile in the forward pass against 5 in the backward one (recomputing $`S`$, then $`P^\top dO`$, $`dO\,V^\top`$, $`dS\,K`$, $`dS^\top Q`$), and $`5/2 = 2.5`$. **Note that it is not the IO ratio of about 1.67 computed in Section 4.4** — which says both kernels are already compute-bound at long sequences, the bottleneck having moved to the matrix multiplies once IO was cut. That in turn is what makes Theorems 2 and 5 worth having.

**How time grows.** In Table 20, each doubling of the sequence length multiplies FlashAttention's time by close to 4 (that is $`O(N^2)`$: it did not change the computational complexity, only the constant), and the block-sparse version by close to 2 (that is $`O(N)`$). At short sequences both are near 1x, meaning fixed overhead dominates and the GPU is far from saturated.

**Memory.** In Table 21, FlashAttention's memory multiplies by exactly 2 per doubling from length 512 on, while PyTorch's goes from 2.9x to 3.9x, approaching 4x. The paper's "up to 20x more memory efficient" comes from length 4096 (17024 ÷ 836 ≈ 20.4), and "still 2x better than Linformer" from 64K (26252 ÷ 13376 ≈ 1.96). The memory measured here is mostly $`O(Nd)`$ tensors such as inputs and outputs, so the linear growth is not "what attention costs" but what is unavoidable — the $`O(N^2)`$ part is gone entirely.

**Who is fastest.** Finding the fastest method at each length gives only three answers across all 156 table-by-length cells: FlashAttention (short sequences), block-sparse FlashAttention (long ones), and Linformer at length 1024 in Tables 15 and 18. And for dense FlashAttention, the first method to beat it in every table appears at 1024 — which is where the main text's "crossover between 512 and 1024" comes from.

**The comparison against Apex FMHA deserves its own look** (Table 7). FMHA was the fastest short-sequence implementation at the time, tuned for BERT, supporting only head dimension 64 and the A100, and its forward pass **writes the attention matrix back to memory**, so it saves no memory. FlashAttention started from it and added tiling and recomputation:

| | 128 | 256 | 512 |
| --- | --- | --- | --- |
| FMHA forward | 0.10 | 0.29 | 1.14 |
| FlashAttention forward | 0.08 | 0.22 | 0.81 |
| FMHA backward | 0.17 | 0.52 | 1.81 |
| FlashAttention backward | 0.20 | 0.53 | 2.00 |
| Combined | 4% slower | 8% faster | 5% faster |

**The value of this table is its honesty**: the forward pass is faster (no matrix stored), the backward slightly slower (it recomputes), and combined it is only a narrow win. In the range FMHA was built for it is no rout; the real advantages are long sequences (FMHA caps at 512), more head dimensions (16/32/64/128) and broader GPU support.

### 6.4 Validation across hardware

Appendix E.5 measures speedups in four configurations, which can be used to check the three predictions of $`\Theta(N^2 d^2 / M)`$. The bar heights below are my readings off the original figures, accurate to about ±0.1:

| Hardware / configuration | Speedup | Prediction it matches |
| --- | --- | --- |
| A100, head dimension 64 | about 2x plain, about 4x with extras | Baseline |
| A100, head dimension 128 | down to about 1.05x plain; about 3.25x with a causal mask | Larger $`d`$ means larger $`d^2/M`$ and less advantage |
| RTX 3090 | 2.9–4.7x with extras, above the A100 | Lower bandwidth (about 900GB/s against 1.5TB/s) makes saved IO worth more |
| T4 | about 1.5x plain at long sequences | Smaller SRAM means smaller $`M`$ and less saving |

The first two predictions match cleanly, especially head dimension 128 falling to about 1x without extras, in the same direction as the 0.68 computed in Section 4.4. The third holds only without the extras: with dropout and masking, the T4's speedup at lengths 128–256 (3.75x and 3.2x) is actually **above** the A100's (both about 2.2x), because PyTorch's elementwise overhead is larger on a T4 to begin with and masks the effect of the smaller SRAM. So "less speedup on T4" should be read as "less at long sequences without the extras".

Why a causal mask rescues the head-dimension-128 case: it is itself a form of block sparsity — the upper-triangular tiles are masked out entirely and can be skipped, and the longer the sequence, the closer the skipped fraction gets to half.

One more thing when reading the two A100 figures: **their legends differ**. The head-dimension-64 figure has three groups (dropout plus masking, masking only, neither), while the head-dimension-128 one adds a "causal mask" group and labels the masking explicitly as padding masking.

## 7. Block sparsity, and what came later

### 7.1 Block sparsity is just one extra check

The block-sparse variant in Section 3.3 differs from the full algorithm only by a line at the top of the inner loop saying "skip this tile if it is all zeros".

Two masks are easy to confuse here: the elementwise $`\tilde{M} \in \{0,1\}^{N \times N}`$ decides whether query $`k`$ may see key $`l`$, the tile-level $`M`$ decides whether Q tile $`i`$ and KV tile $`j`$ are connected at all, and the relation between them is expanding the tile-level mask blockwise. **The mask's tile size must align with the algorithm's**, because the algorithm can only decide whether to read at whole-tile granularity; if the mask's tiles were smaller, one algorithmic tile would mix 0s and 1s, so it could neither be skipped nor save IO.

Where the check sits matters: it is **before** the $`Q`$ block is read, so skipping a tile saves not just arithmetic but that round of memory traffic — which is where the factor $`s`$ in Proposition 4 comes from. The paper gives $`\Theta(Nd + N^2 d^2 M^{-1} s)`$, with $`s`$ the fraction of nonzero tiles. The $`\Theta(Nd)`$ term **cannot** be multiplied by $`s`$, because the output is always a dense $`N \times d`$ matrix and has to be written out however sparse the mask is; that is Proposition 3's $`\Omega(Nd)`$ showing up here.

Correctness is not proved separately, but follows from Theorem 1: inside a masked tile $`e^{-\infty} = 0`$, contributing nothing to $`\ell`$ or to the output numerator, and Theorem 1 holds for any subset of columns (Section 4.1). Two details the paper omits do come up in practice:

- **Skipping is not an optional optimization.** Actually processing a fully masked tile gives a tile max of $`-\infty`$, so it computes $`\exp(-\infty - (-\infty))`$, which is NaN. A floating-point implementation must take the skip branch.
- **Every tile row needs at least one nonzero tile**, or the softmax for those rows is undefined on an empty set. A butterfly mask always includes the diagonal tile and satisfies this automatically.

The sparsity pattern is a fixed butterfly structure (reference [17]), not learned during training — Appendix A likens this to fixing a lottery ticket in attention. The justification for butterfly is that it can approximate any sparsity pattern ([16]). The paper gives no parameters, so I wrote a structure of the same family following the description in [17] and checked it:

```python
import numpy as np

def butterfly_mask(T):
    """Tile-level butterfly mask: the diagonal tile, plus tiles whose index XOR is a power of two."""
    M = np.zeros((T, T), bool)
    for i in range(T):
        M[i, i] = True
        k = 1
        while k < T:
            M[i, i ^ k] = True
            k <<= 1
    return M

def graph_diameter(M):
    """Treat the nonzero tiles as a graph and find its diameter by breadth-first search."""
    T = len(M); worst = 0
    for src in range(T):
        dist = np.full(T, -1); dist[src] = 0; frontier = [src]
        while frontier:
            nxt = []
            for u in frontier:
                for v in np.flatnonzero(M[u]):
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1; nxt.append(v)
            frontier = nxt
        worst = max(worst, dist.max())
    return worst

rng = np.random.default_rng(0)
d, B = 32, 32
print(f"{'N':>6} {'tiles':>6} {'nnz/row':>8} {'s':>8} {'diameter':>9} {'log2T':>6} {'err':>8}")
for N in (512, 1024, 2048, 4096):
    T = N // B
    Bm = butterfly_mask(T)
    Q, K, V = (rng.standard_normal((N, d)) for _ in range(3))
    O = np.zeros((N, d)); l = np.zeros(N); m = np.full(N, -np.inf)
    for j in range(T):
        c = slice(j * B, (j + 1) * B)
        for i in range(T):
            if not Bm[i, j]:
                continue            # skip the zero tile, which also saves this round of memory traffic
            r = slice(i * B, (i + 1) * B)
            S = Q[r] @ K[c].T
            mt = S.max(1); Pt = np.exp(S - mt[:, None])
            mi, li = m[r], l[r]
            mn = np.maximum(mi, mt)
            ln = np.exp(mi - mn) * li + np.exp(mt - mn) * Pt.sum(1)
            O[r] = ((li * np.exp(mi - mn))[:, None] * O[r]
                    + np.exp(mt - mn)[:, None] * (Pt @ V[c])) / ln[:, None]
            l[r], m[r] = ln, mn
    elem = np.kron(Bm, np.ones((B, B), bool))   # reference: dense plus an elementwise mask
    S = np.where(elem, Q @ K.T, -np.inf)
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    print(f"{N:>6} {T:>6} {Bm.sum(1)[0]:>8} {Bm.mean():>8.4f} "
          f"{graph_diameter(Bm):>9} {int(np.log2(T)):>6} {np.abs(O - P @ V).max():>8.1e}")
```

Output:

```text
     N  tiles  nnz/row        s  diameter  log2T      err
   512     16        5   0.3125         4      4  4.4e-15
  1024     32        6   0.1875         5      5  7.1e-15
  2048     64        7   0.1094         6      6  5.8e-15
  4096    128        8   0.0625         7      7  6.0e-15
```

Two observations. First, the block-sparse forward pass agrees with "dense plus an elementwise mask" to within rounding error. Second, each tile row has $`\log_2 T + 1`$ nonzero tiles, and treating those connections as a graph, **its diameter is exactly $`\log_2 T`$** — meaning that with enough layers stacked, information can travel between any two positions. That can explain why a fixed pattern loses little accuracy (59.6 against 59.8 on LRA), though the paper does not make this argument.

Two qualifications belong here. First, **the pattern above requires $`T`$ to be a power of two**: XOR with a power of two then flips one bit, and dropping the diagonal self-loops the graph is exactly a $`k = \log_2 T`$ dimensional hypercube — $`k`$ neighbours per vertex, distance equal to the Hamming distance between indices, diameter exactly $`k`$. When $`T`$ is not a power of two, truncation leaves the degrees uneven and the diameter is no longer $`\log_2 T`$ (I checked: $`T = 3`$ gives diameter 2, and $`T = 100`$ gives 7 where $`\log_2 100 \approx 6.64`$). Second, this structure is strictly a hypercube and should not be conflated with the classic butterfly network of signal processing, which has layered vertices — same name, different graph.

The backward pass is not written out separately, and the recipe is perfectly symmetric: add the same check, and inside a skipped tile $`P_{ij} = 0`$, so $`dS_{ij} = 0`$ and it contributes nothing to any of the three gradients.

On measurements, I computed the block-sparse speedup over the dense version from Table 11: 2.1x at length 512, 2.9x at 1K, 4.9x at 2K and 146x at 64K — the ratio roughly doubles per doubling of length, consistent with $`1/s`$. The "2–4x faster than FlashAttention" in the introduction corresponds to the 1K–2K range, which is the sequence length range of LRA; the end-to-end gain is much smaller (2.8x against 2.4x on LRA) because of the MLP and other unaffected parts. Also **block sparsity can be slower at short lengths** — in Table 18 it is 3–7x slower at lengths 128–512, because there are too few tiles, the butterfly mask is nearly dense, and the implementation has a fixed overhead.

### 7.2 The three directions the paper suggests

Appendix D.2 suggests three extensions, each a single paragraph with no algorithm or experiment.

**Multi-GPU attention.** When a sequence is too long for one card, the $`K`$ and $`V`$ of a single head have to be spread across several cards, and then no card can finish the softmax on its own. Fortunately the cross-card merge uses exactly the formula from Section 3.1 — treat "one card" as "one block" and the result stays exact (I checked: error about $`2 \times 10^{-14}`$ for $`P = 2, 4, 8`$). Estimating roughly from A100 compute and NVLink bandwidth, once each card holds about 1K tokens or more the transfers can hide behind the computation: per step the compute grows with the square of the tile edge and the traffic only linearly, so a large enough tile makes traffic a non-issue, just as on a single card. The difficulties are load imbalance under a causal mask, and the backward pass having to ship $`dK`$ and $`dV`$ back too, doubling the communication. Ring Attention ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889)) and DeepSpeed Ulysses ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509)) later did this along two different routes.

**Sparse MLPs.** A dense MLP is compute-bound, but the paper notes that sparsifying it often makes it memory-bound, so the speedup is not proportional to the sparsity. I estimated this with a roofline model ($`B = n = 4096`$, A100, ridge point about 208 FLOP/byte), **assuming unstructured sparsity where each nonzero weight carries a 2-byte value plus a 4-byte column index**: at 50% weight density the arithmetic intensity is 585, still compute-bound, for an ideal 2x; at 10% it is 178, below the ridge point, giving 8.6x rather than 10x; at 1% it is 20 and the speedup saturates around 9.7x rather than 100x. **The time is pinned by moving inputs in and outputs out.** That index assumption matters: counting only the fp16 values and no indices, the three intensities become 819, 195 and 20, for 2.0x, 9.4x and 9.8x — saturation sets in at much the same place, but the 10% case recovers from 8.6x to 9.4x. Block sparsity amortizes indices within a tile, far below 4 bytes per element. And 312 TFLOPS is a Tensor Core peak that a general sparse kernel will not reach, so these are ideal upper bounds; the accurate phrasing is "saturates asymptotically at high sparsity", not "fully decoupled from sparsity". MegaBlocks ([arXiv:2211.15841](https://arxiv.org/abs/2211.15841)) later rewrote MoE as block-sparse matrix multiplication, consistent with this judgment: sparsity has to land at tile granularity to actually be fast.

**Kernel methods.** The paper's analogy is that the attention matrix is generated from $`Q`$ and $`K`$ while each element of a kernel matrix is generated from two data points, so both can keep only the small data and recompute by tiles. The analogy can be made sharper than the original — **Nadaraya-Watson regression with a Gaussian kernel is softmax attention**. Expand $`-\|x_i - x_j\|^2 / 2\sigma^2`$ into three terms; the one depending only on $`i`$ cancels between numerator and denominator (softmax is unchanged by adding a constant to a row), and the remaining two are exactly an inner product: set $`q_i = [x_i/\sigma^2,\ 1]`$ and $`k_j = [x_j,\ -\|x_j\|^2/2\sigma^2]`$, and the prediction is softmax attention in $`d+1`$ dimensions with the labels as $`V`$. Feeding the augmented $`Q`$ and $`K`$ straight into the block-sparse forward function agrees with computing the kernel regression directly to about $`10^{-15}`$. An unnormalized kernel matrix-vector product is simpler still, needing neither $`m`$ nor $`\ell`$, just recompute tiles and accumulate (error about $`4 \times 10^{-15}`$). This matters more for kernel methods: at $`N = 10^6`$ a single-precision kernel matrix would take 4TB, so **not materializing it is not an optimization but the only option**. KeOps (references [26] and [8]) is the precedent for this approach, and the title of one of its papers, "Fast geometric learning with symbolic matrices", makes the point — the matrix exists only as a formula.

Putting the three extensions together with the main text, the conditions for this technique are: **a large matrix generated from small data by a formula**, and **a downstream reduction that merges across blocks**. Satisfy both and you can tile, recompute and never materialize. A counterexample marks the boundary: if the downstream needs each row's median, the second condition fails — a median is a holistic aggregation and cannot be merged from finitely many per-block statistics. Sparse MLPs satisfy only the second, borrowing the "count IO first, then choose the data layout" half of the idea rather than recomputation.

### 7.3 The gap in the lower bound was closed later

Proposition 3 holds only at the single point $`M = \Theta(Nd)`$, and the true bound in between was left open. Later work answered it completely:

- Saha and Ye ([arXiv:2402.07443](https://arxiv.org/abs/2402.07443)) proved the tight bound is $`\Theta(\min(N^2 d / \sqrt{M},\ N^2 d^2 / M))`$. For $`M \ge d^2`$ (large cache) the latter is smaller, so **FlashAttention is IO-optimal in that range**; for $`M < d^2`$ (small cache) the former is, and they give an algorithm achieving it. These lower bounds do not depend on using naive matrix multiplication and hold even with fast matrix multiplication. The technique is to introduce a communication-complexity protocol for matrix compression and connect communication complexity to IO complexity.
- Li et al. ([arXiv:2410.09397](https://arxiv.org/abs/2410.09397)) used the red-blue pebble game to give tight bounds for the backward pass at all cache sizes, confirming optimality for both passes with a large cache, a better algorithm with a small one, and extending the results to sparse attention.

Note that the $`M \ge d^2`$ threshold already appears in the block-size discussion in Section 4.2: which branch $`B_r = \min(M/d, d)`$ takes depends precisely on how $`M`$ compares to $`d^2`$. So "FlashAttention is IO-optimal" needs its conditions attached, and the complete result comes from 2024 work, not from this paper.

### 7.4 How the versions evolved

| Version | Main change | Gain |
| --- | --- | --- |
| v1 (this paper) | Tiling, recomputation, IO analysis | 2–4x over the standard implementation |
| v2 | Fewer non-matmul operations, parallelism along the sequence, different warp partitioning | About 2x over v1, 50–73% of A100 peak |
| v3 | Hopper asynchrony and warp specialization, FP8 | Up to 740 TFLOPs/s in FP16 on an H100 |
| v4 | Software-emulated exponentials and conditional rescaling on Blackwell | Up to 1613 TFLOPs/s on a B200 |

All four share the same mathematical core: online softmax plus tiled matrix multiplies plus recomputation. What changes is how the work is divided among threads.

One point deserves its own mention: Algorithm 1 puts KV in the outer loop and Q in the inner one, while many implementations (including the FlashAttention-2 forward pass) swap them. **The two orders have the same IO order of growth, and the swapped one has a smaller constant** — provided the blocks are sized for whichever operand stays resident. In the paper's order $`Q`$ and $`O`$ are swept $`T_c`$ times, each pass both reading $`Q_i`$ and reading and writing $`O_i`$; swapped, $`Q_i`$ and the output accumulator stay resident, $`K`$ and $`V`$ are swept $`T_r`$ times reading only, and the output is written once at the end. By the same counting method, at $`N = 2048`$, $`d = 64`$ and $`M = 2^{15}`$ the paper's order gives 6,819,840 and the swapped one 4,460,544. Swapping also brings two benefits: each Q block finishes and writes back independently with no cross-tile reduction, and a causal mask lets the loop exit early. The paper chose KV outside mainly to keep the same structure as the backward pass, which has to accumulate $`dK_j`$ and $`dV_j`$ on-chip, making it easier to present and prove.

## 8. Typos in the original

Reading the original line by line, the places below cause confusion. None affects the conclusions, but knowing them saves time.

| Where | Original | Read as |
| --- | --- | --- |
| Algorithm 1 line 4 and elsewhere | $`O_i, \dots, O_{T_r}`$; $`\ell_i, \dots, \ell_{T_r}`$ | The subscript should start at 1; the $`m`$ case on the same line is correct |
| Section 3.3, mask definition | "$`-\infty`$ if $`M_{kl} = 0`$" | Should be $`\tilde{M}_{kl}`$, the tilde is missing |
| End of Section 3.3 | Says Algorithm 5 is in Appendix B | It is in Appendix D.1 |
| Algorithm 5 input line | The block-sparse mask is written $`M`$ | Same name as the SRAM size $`M`$; tell them apart by context |
| Section 1 | Says the extensions are discussed in Section 5 | The detailed discussion is in Appendix D.2 |
| Start of Section 4 | Says $`1.8\times`$ over Megatron | Table 2 works out to about 1.7x; 1.8 happens to be Megatron medium's figure against HuggingFace |
| Section 4.2 | Says the long-document results are in Table 6 | They are in Table 5; Table 6 is Path-X |
| Section 4.2 | "allegedly violaged" | violated |
| Appendix B.1, B.2 | Calls $`q_i`$, $`k_j`$ the "$`i`$-th and $`j`$-th columns" | They are **rows**, see the start of Section 5 |
| Appendix B.1, B.2 | Uses lowercase $`n`$ | The $`N`$ of the main text; the notation is inconsistent |
| Appendix C, Theorem 1 proof | "$`m^j`$" | Should be $`m^{(j)}`$ |
| Appendix C, Theorem 1 proof | Says $`V_{j:j+1}`$ runs "from column $`jB_c`$ to..." | $`V`$ is tiled by **rows** |
| End of Appendix C, Theorem 1 proof | $`\mathrm{softmax}(S_{:j+1})`$ | Should be $`S_{:,:j+1}`$, with two subscripts |
| Appendix C, Theorem 2 proof | Says each pass loads $`Q`$, $`O`$ "**to** HBM" | Should be "read **from** HBM" |
| Appendix C, Theorem 2 proof | "streaming attention" | A leftover name from an early draft, meaning FlashAttention |
| Appendix D.2 | "wall-block runtime" | wall-clock |
| Appendix E.6 | Says Longformer and BigBird do not support more than 8092 | Should be 8192; their last valid column in Tables 9–21 is indeed 8192 |
| Appendix E.6 | "Block-Sparse Attention **form** OpenAI" | from |

## 9. What to take away from this paper

**Count memory traffic before counting floating-point operations.** On hardware where bandwidth is scarcer than compute, an algorithm that computes more and moves less often beats one that computes less and moves more. This principle reappears throughout FlashAttention-2, 3 and 4 and in nearly all high-performance kernel work since.

Three more things are easy to misread and worth keeping straight:

- **It is exact**, not an approximation. The output matches the standard implementation to within floating-point error (tiled accumulation changes the summation order, so it is not bit-identical), and it can replace an existing implementation directly, with no retuning or quality revalidation. That is the fundamental difference from methods like Reformer and Linformer, and the reason it became infrastructure rather than one more attention variant.
- **It did not reduce the computational complexity.** The time still grows as $`N^2`$; what it saves is the constant, the memory traffic. Only the block-sparse version brings the growth down to linear.
- **The advantage depends on the parameters.** With a large head dimension and a small SRAM the gain shrinks sharply, and in the extreme the IO model even turns negative (the 0.68 in Section 4.4).
