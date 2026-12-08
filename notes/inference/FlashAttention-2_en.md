# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning

[中文](./FlashAttention-2.md) | English

- **Source**: [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691v1)
- **Paper**: [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- **Official resources**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- **Published**: 2023-07-17
- **Scope**: A plain-language explainer based on arXiv v1, not a full translation. The author is Tri Dao (Princeton University, Stanford University). The numbers in Sections 1–5 come from the paper; Section 5 was also checked against the official kernel code, and each later development in Section 6 cites its own source. The three figures are schematics redrawn from the paper's content.

## One-sentence version

FlashAttention had already cut attention's memory reads and writes, yet it used only 25–40% of the A100's theoretical compute. FlashAttention-2 traced the problem to how work is divided on the GPU, so it does fewer non-matmul operations, parallelizes over sequence length and splits work across warps differently; the result is about 2× faster than FlashAttention, with the forward pass reaching up to 73% of theoretical peak and end-to-end training of GPT-style models reaching up to 225 TFLOPs/s.

## 1. A few terms first

| Term | Meaning |
| --- | --- |
| HBM and SRAM | The GPU's two memory levels. HBM is the GPU memory: large (40–80GB on the A100) but with limited bandwidth (1.5–2.0TB/s). SRAM, also called shared memory, sits on the chip: each SM has only 192KB, with bandwidth estimated at about 19TB/s. |
| SM | Streaming multiprocessor, the unit that actually runs computation on the GPU; the A100 has 108 of them. |
| Thread block | A kernel's work is cut into many thread blocks, and each thread block is scheduled onto one SM. |
| Warp | A group of 32 threads inside a thread block. Threads in the same warp can exchange data directly with shuffle instructions; different warps can only exchange data through shared memory. |
| Occupancy | The share of GPU resources in use. When there are too few thread blocks to fill every SM, occupancy is low. |
| Non-matmul FLOPs | Elementwise operations such as exponentials, maxima, sums and scaling. Tensor Cores only accelerate matrix multiplication, so these operations are much slower. |
| logsumexp | A statistic of one softmax row, $`L = m + \log \ell`$, where $`m`$ is the row maximum and $`\ell`$ the sum of exponentials. With it, the backward pass can compute $`P = \exp(S - L)`$ directly. |
| split-K | Splitting the accumulation dimension of a matrix multiplication across several warps, each computing a partial sum that is added up at the end. |

## 2. What problem does it solve

### 2.1 What FlashAttention already got right

Standard attention first computes $`S = QK^\top`$ and writes it back to GPU memory, then reads it out to apply softmax, producing $`P`$, which is also written back, and finally computes $`O = PV`$. Both $`S`$ and $`P`$ are $`N \times N`$ matrices, so as sequences grow, memory use and memory traffic grow with $`N^2`$, and most of these steps are bound by memory bandwidth.

FlashAttention's approach is tiling: it moves small blocks of Q, K and V into SRAM, and once a block's attention is computed on chip it updates the output right away, so $`S`$ and $`P`$ are never written back to GPU memory. Softmax needs the whole row's maximum and sum of exponentials, and FlashAttention handles this with online softmax: after each block it updates these two statistics and rescales the earlier results by the new maximum, so the final result is exactly the same as computing it all at once, with no approximation. The backward pass recomputes $`S`$ and $`P`$ on chip instead of storing them.

This bought a 2–4× wall-clock speedup and up to 10–20× memory savings, with memory use dropping from proportional to $`N^2`$ to linear in $`N`$.

### 2.2 What was left: the GPU was barely half used

FlashAttention is faster than the standard implementation, but still far from the hardware limit: on the A100 the forward pass reaches only 30–50% of theoretical maximum FLOPs/s and the backward pass only 25–35%, while an optimized matrix multiplication (GEMM) reaches 80–90%.

Through profiling, the author found that the problem lies in how work is divided on the GPU: first, there are not enough thread blocks to fill the SMs, so occupancy is low; second, warps in the same thread block exchange intermediate results through shared memory, causing unnecessary reads and writes. FlashAttention-2 targets these two points and, together with reducing non-matmul operations, makes three changes in all.

## 3. Three changes

### 3.1 Fewer non-matmul operations

On the A100, FP16/BF16 matrix multiplication has a theoretical throughput of 312 TFLOPs/s, while FP32 non-matmul operations get only 19.5 TFLOPs/s, so each non-matmul FLOP costs as much as 16 matmul FLOPs. These operations are a small share of the total but can take up a lot of the time, so they should be kept to a minimum.

FlashAttention-2 makes two adjustments to online softmax, with the output unchanged:

1. **Delay the normalization**. FlashAttention renormalizes the output by the current sum of exponentials $`\ell`$ after every K, V block. FlashAttention-2 instead keeps an unnormalized output $`\tilde{O}`$; when the row maximum grows it only multiplies by a correction factor, and it divides by $`\ell`$ once, after all blocks are done.
2. **Store only the logsumexp**. FlashAttention saves both the per-row maximum $`m`$ and the sum of exponentials $`\ell`$ for the backward pass; FlashAttention-2 stores the single quantity $`L = m + \log \ell`$.

When the $`j`$-th K, V block arrives, one Q row block is updated as follows (exponentials are elementwise, vectors broadcast by row):

```math
\begin{aligned}
m^{(j)} &= \max\big(m^{(j-1)},\ \mathrm{rowmax}(S^{(j)})\big) \\
\tilde{P}^{(j)} &= \exp\big(S^{(j)} - m^{(j)}\big) \\
\ell^{(j)} &= e^{m^{(j-1)} - m^{(j)}}\,\ell^{(j-1)} + \mathrm{rowsum}\big(\tilde{P}^{(j)}\big) \\
\tilde{O}^{(j)} &= \mathrm{diag}\big(e^{m^{(j-1)} - m^{(j)}}\big)\,\tilde{O}^{(j-1)} + \tilde{P}^{(j)} V_j
\end{aligned}
```

After all blocks are processed, the output is $`O = \mathrm{diag}(\ell)^{-1}\,\tilde{O}`$, and $`L = m + \log \ell`$ is written out for the backward pass.

With a causal mask (autoregressive language models) two more savings are possible: blocks whose column indices are all greater than their row indices can be skipped entirely, and for long sequences these are about half the blocks, giving about a 1.7–1.8× speedup over attention without the mask; blocks whose row indices are all greater than their column indices need no mask at all, so with square blocks only 1 block per row needs masking.

### 3.2 Parallelizing over sequence length

The first version of FlashAttention parallelized over just two dimensions, batch size and number of heads: one thread block per attention head, for "batch size × number of heads" thread blocks in total. The A100 has 108 SMs, and when that count is above roughly 80 the GPU is mostly full. With long sequences, though, batch size and head count tend to be small, there are not enough thread blocks, and many SMs sit idle.

FlashAttention-2 swaps the loop order: the outer loop goes over the row blocks of Q and the inner loop over the column blocks of K and V. Different row blocks are computed independently of one another, so each row block goes to its own thread block, sequence length becomes a dimension of parallelism too, and thread blocks need no communication. The paper notes that both ideas, swapping the loop order and parallelizing over sequence length, were first suggested and implemented by Phil Tillet in Triton's attention implementation.

The backward pass is the other way round: each thread block owns one K, V column block, loops over all row blocks inside, and computes the $`dK`$ and $`dV`$ for its block. The only thing different column blocks share is $`dQ`$, because every column block adds a contribution into the $`dQ`$ of every row, so it is accumulated in HBM with atomic adds.

![How FlashAttention-2 parallelizes across thread blocks](./img/FlashAttention-2-parallelism.png)

*Figure 1: In the forward pass (a) each thread block owns one row block of the attention matrix, independently of the others; in the backward pass (b) each thread block owns one column block, and all of them add into the same dQ. Redrawn from Figure 2 of the paper.*

### 3.3 A different way to split work across warps

A thread block usually has 4 or 8 warps, and the work inside the block has to be divided among them too.

FlashAttention uses split-K: all warps share the Q block, and K and V are split across 4 warps. Each warp computes some columns of $`QK^\top`$ and multiplies them by its slice of V, which gives only a partial sum of the output; the 4 warps must write their partial sums to shared memory, synchronize, and add them up. These shared-memory reads and writes slow down the forward pass.

FlashAttention-2 instead splits Q across 4 warps, with K and V shared by all warps. Each warp computes some rows of $`QK^\top`$, multiplies them by the shared V, and directly gets the matching rows of the output, with no communication between warps at all. Softmax is computed row by row anyway, so with a row split each warp can also finish the maximum and sum of exponentials for its own rows on its own.

The backward pass avoids split-K as well where it can, but the dependencies among $`Q, K, V, O, dO, dQ, dK, dV`$ are more involved, so some synchronization is still needed.

![Work partitioning across warps in the forward pass](./img/FlashAttention-2-warp-partitioning.png)

*Figure 2: (a) FlashAttention splits by K and V, so the 4 warps each get a partial sum and must synchronize through shared memory before adding them; (b) FlashAttention-2 splits by Q, so each warp writes out its own output rows directly. Redrawn from Figure 3 of the paper.*

### 3.4 Block sizes and MQA/GQA

Larger blocks mean fewer shared-memory reads and writes, but need more registers and more shared memory; past a certain size, register spilling causes a marked slowdown, or shared memory runs out and the kernel cannot run at all. The paper hand-picks among 4 block sizes, $`\{64, 128\} \times \{64, 128\}`$, according to the head dimension $`d`$ and the device's shared memory size, and leaves auto-tuning to future work.

Multi-query attention (MQA) and grouped-query attention (GQA) let several query heads share one set of key and value heads, to shrink the KV cache at inference. FlashAttention-2 does not actually duplicate the key and value heads; it rewrites the head index during computation, and in the backward pass it adds back the $`dK`$ and $`dV`$ from the heads that were implicitly duplicated.

## 4. How well does it work

### 4.1 The attention operator itself

The tests run on an A100 80GB SXM4: sequence length goes from 512 to 16k, with batch size adjusted so the total number of tokens stays at 16k; hidden dimension is 2048, head dimension 64 or 128 (that is, 32 or 16 heads), each measured with and without a causal mask. Forward FLOPs are computed as $`4 \cdot \mathrm{seqlen}^2 \cdot \mathrm{headdim} \cdot \mathrm{heads}`$, divided by 2 with a causal mask; backward FLOPs are taken as 2.5 times the forward, because the forward pass has 2 matrix multiplications and the backward pass, with recomputation, has 5.

Main results:

- 1.7–3.0× faster than FlashAttention, 1.3–2.5× faster than FlashAttention in Triton, and 3–10× faster than the standard PyTorch implementation.
- About 2× faster than FlashAttention and the cutlass implementation in xformers; against the Triton version, 1.3–1.5× faster in the forward pass and about 2× faster in the backward pass.
- The forward pass reaches up to 73% of theoretical peak, i.e. 230 TFLOPs/s; the backward pass reaches up to 63% of theoretical peak.
- The same implementation run as is on an H100, without new features such as TMA or 4th-gen Tensor Cores, reaches up to 335 TFLOPs/s; the author expects another 1.5–2× from using the new instructions.

### 4.2 End-to-end training

Training GPT-style models with 1.3B and 2.7B parameters on 8 A100 80GB SXM GPUs, with 2k or 8k context, gives the per-GPU training throughput (TFLOPs/s) in Table 1 of the paper:

| Model | Without FlashAttention | FlashAttention | FlashAttention-2 |
| --- | --- | --- | --- |
| GPT3-1.3B, 2k context | 142 | 189 | 196 |
| GPT3-1.3B, 8k context | 72 | 170 | 220 |
| GPT3-2.7B, 2k context | 149 | 189 | 205 |
| GPT3-2.7B, 8k context | 80 | 175 | 225 |

![End-to-end training throughput of GPT-style models](./img/FlashAttention-2-training-throughput.png)

*Figure 3: Training throughput on 8×A100; the dashed line is the A100's theoretical FP16/BF16 matmul peak of 312 TFLOPs/s. Data from Table 1 of the paper.*

How to read it:

- The best result is 225 TFLOPs/s, i.e. 72% model FLOPs utilization (MFU).
- The gains concentrate on long context: at 8k context it is 1.29× faster than FlashAttention and 2.8–3.1× faster than training without FlashAttention; at 2k context it is only 4–8% faster than FlashAttention. The "1.3× faster" in the paper's text refers to the 8k case.
- FLOPs follow the Megatron-LM formula $`6 \cdot \mathrm{seqlen} \cdot \mathrm{params} + 12 \cdot \mathrm{layers} \cdot \mathrm{hidden} \cdot \mathrm{seqlen}^2`$, where the second term is attention. With a causal mask only about half of the attention is actually computed, but the author kept the term unhalved for consistency with the literature, and utilization is computed on that basis.

## 5. Things to watch for when reading the paper

The items below are typos in v1 of the paper; they don't change the conclusions, but they are easy to trip over when writing code from the formulas:

- **The rescaling factor in line 10 of Algorithm 1 has an extra inverse**. The paper writes $`\mathrm{diag}(e^{m^{(j-1)} - m^{(j)}})^{-1}\,O^{(j-1)}`$. The new row maximum satisfies $`m^{(j)} \ge m^{(j-1)}`$, so the old output should be multiplied by $`e^{m^{(j-1)} - m^{(j)}} \le 1`$, not divided by it. The official kernel does exactly this: [`softmax.h`](https://github.com/Dao-AILab/flash-attention/blob/d4b584161c398b2c7076829bb8753505b274f9f9/csrc/flash_attn/src/softmax.h#L157-L160) first computes `scores_scale = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2)`, then multiplies both the sum of exponentials and the accumulated output by it.
- **The two-block derivations have the same problem**. In Section 3.1.1 the factor on $`\tilde{O}^{(2)}`$ should be $`\mathrm{diag}(e^{m^{(1)} - m^{(2)}})`$, without the inverse; in the FlashAttention derivation of Section 2.3, the factor $`\mathrm{diag}(\ell^{(1)}/\ell^{(2)})^{-1}`$ in front of $`O^{(2)}`$ should be $`\mathrm{diag}(\ell^{(1)}/\ell^{(2)})\,\mathrm{diag}(e^{m^{(1)} - m^{(2)}})`$. The formulas in Section 3.1 of this note are given in the correct form.
- **Section 4.2 has a typo**. The paper says "1.3× speedup compared to FlashAttention-2"; going by Table 1, it means compared to FlashAttention.
- **The dimension in line 4 of Algorithm 2 is wrong**. The paper writes $`D \in \mathbb{R}^d`$, but $`D`$ is the row sum of $`dO \circ O`$, one number per row, so it should be $`D \in \mathbb{R}^N`$.
- **The causal-mask sentence swaps rows and columns**. Section 3.1.1 says blocks whose row indices are guaranteed to be strictly less than the column indices need no mask. By the paper's own definition, entries with $`j > i`$ are set to $`-\infty`$, so such blocks are in fact fully masked, the very half that the first point skips; the blocks that need no mask are those whose row indices are all greater than their column indices. Section 3.1 of this note uses the latter wording.
- **The scaling factor is written as $`1/d`$**. Footnote 2 says $`QK^\top`$ is typically scaled by $`1/d`$, and both the PDF and the arXiv HTML version read this way; the convention is $`1/\sqrt{d}`$.

## 6. What happened next

- **Into PyTorch**: PyTorch 2.2 (released 2024-01-30) integrated FlashAttention-2 into `torch.nn.functional.scaled_dot_product_attention`, and the release says SDPA became about 2× faster as a result ([PyTorch 2.2 release blog](https://pytorch.org/blog/pytorch2-2/)).
- **Hardware and data types**: According to the official repo's README, the CUDA version of FlashAttention-2 supports GPUs of the Ampere, Ada and Hopper architectures (such as the A100, RTX 3090, RTX 4090 and H100), with fp16 and bf16 data types and head dimensions up to 256 ([README](https://github.com/Dao-AILab/flash-attention/blob/d4b584161c398b2c7076829bb8753505b274f9f9/README.md)).
- **FlashAttention-3**: The H100 optimizations the paper planned at the end (TMA, 4th-gen Tensor Cores, FP8) later became FlashAttention-3 ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608), 2024-07-11; this repo has a [full translation](./FlashAttention-3-Fast-and-Accurate-Attention_en.md)). It notes that FlashAttention-2 reaches only 35% utilization on the H100; FlashAttention-3's FP16 forward pass is 1.5–2.0× faster than FlashAttention-2, up to 740 TFLOPs/s (75% utilization), and FP8 gets close to 1.2 PFLOPs/s.
- **FlashAttention-4**: The official repo's README says FlashAttention-4 is written in CuTeDSL and optimized for Hopper and Blackwell GPUs (such as the H100 and B200) ([arXiv:2603.05451](https://arxiv.org/abs/2603.05451), 2026-03-05; this repo has a [full translation](./FlashAttention-4_en.md)).
- **On the inference side**: The idea of parallelizing over sequence length was later carried over to decoding. When the query length is only 1, [Flash-Decoding](./Flash-Decoding_en.md) splits along the length of the KV cache instead and then merges the results of each chunk.
