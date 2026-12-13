# Implementing W4AFP8 Inference for DeepSeek-R1 in SGLang

[中文](./DeepSeek-R1-W4AFP8.md) | English

- **Source**: [SGLang #9598](https://github.com/sgl-project/sglang/pull/9598) · [Code changes](https://github.com/sgl-project/sglang/pull/9598/files) · [AWQ](https://arxiv.org/abs/2306.00978)
- **Research date**: 2026-12-13

While adding DeepEP low_latency support for DeepSeek-R1 in SGLang, I had to revisit a seemingly obvious calculation. If one expert processes three rows of activations, where does the next expert start reading?

In a packed buffer the answer is row 3, counting from zero. Reserve four rows per expert in the receive buffer and the answer becomes row 4. The first expert’s matrix multiplication still has only three rows of work. Use a single number for both and 3 gives the wrong address while 4 includes padding in the multiplication.

In [#9598](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L280-L396) I brought standard expert parallelism, DeepEP normal and low_latency together in `W4AFp8MoEMethod.apply`. I’ll follow that revision from the bytes stored for one expert to the pointer the GPU prepares for the next.

## Counting bytes for one routed expert

The [public DeepSeek-R1 configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json) gives hidden width $`K=7168`$ and expert intermediate width $`N=2048`$. Each token selects 8 of 256 routed experts in an MoE layer. Eight describes a single token. Across a batch, selections overlap. Weight traffic depends on the union of selected experts and on cache behavior.

For one complete routed expert, Gate and Up each contain $`NK`$ weights and Down contains $`KN`$. That gives 44,040,192 weights before sharding. This count excludes shared experts, communication buffers, activations and allocator overhead.

| Component | Byte count | Per expert |
| --- | --- | --- |
| FP8 weight payload | $`3KN`$ | 42 MiB |
| INT4 weight payload | $`3KN/2`$ | 21 MiB |
| One BF16 scale per 128 weights | $`2(3KN/128)`$ | 0.65625 MiB |

The last row uses this revision’s [group size and weight format](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L35-L100). INT4 plus these scales occupies 21.65625 MiB. The exact halving applies to the two raw payloads. A byte-for-byte checkpoint comparison would also include FP8 scales and the remaining metadata on both sides.

## Choosing scales at calibration and laying them out at load time

I used AWQ for post-training quantization of the MoE expert weights to INT4, with FP8 activation inputs to the expert GEMMs. Ordinary linear layers follow a separate branch and explicitly skipped layers can remain unquantized. Estimating total model memory from the W4AFP8 label alone can seriously undercount it.

Let $`X`$ be the input and let each row of $`W`$ represent an output channel. A positive diagonal matrix $`D`$ lets us move a scale from input channels into the weights. In exact arithmetic,

```math
XW^\top=(XD^{-1})(WD)^\top.
```

Replace $`WD`$ with its group-quantized and reconstructed approximation and the equality acquires an error. An input channel’s activation amplifies the corresponding weight error. This motivates [AWQ’s](https://arxiv.org/abs/2306.00978) use of calibration activations to select channel scales. Enlarging a column can also coarsen the quantization step for its group, hurting neighboring weights. Weight magnitudes alone reveal little about that trade-off.

At inference two more kinds of scale appear. The $`D`$ above describes the channel transformation at calibration. The kernel also needs a reconstruction scale for each group of INT4 weights and an FP8 activation scale for each GEMM. The distinction is visible in the [loader](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L124-L190).

Write E for the local expert count and O and I for a projection’s output and input widths. Two INT4 values fit in one byte, so the `torch.int8` container has shape `[E, O, I/2]`. The fused Gate and Up projection has O equal to 2N and I equal to K. Down has O equal to K and I equal to N.

[Post-load processing](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L236-L278) converts weight scales to BF16 and interleaves adjacent groups in fours. One Gate/Up output channel has 56 scales for its 7,168 inputs, arranged into 14 groups of four.

```text
[E, O, I/128]
     reshape -> [E, O, I/512, 4]
     permute -> [E, I/512, O, 4]
     flatten -> [E, I/512, 4O]
```

The 512 in the CUDA layout still represents one scale per 128 weights. The transformation preserves the number of elements and changes which ones are contiguous. For activations, the loader takes the maximum of the loaded input scales separately for Gate/Up and Down, leaving one scalar per projection.

## Where the three execution paths diverge

Expert parallelism sends tokens to the devices that hold their selected experts. Once activations arrive, grouped GEMM needs a read address, a row count and a write address per expert. [This branch](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L123-L228) shows three ways of preparing them.

| Path | GEMM activations | How to locate an expert |
| --- | --- | --- |
| EP MoE | 2D | Reorder by local routing and read expert offsets |
| DeepEP normal | 2D | Permute received rows into contiguous expert runs |
| DeepEP low_latency | 3D | Address fixed expert slots and pass valid counts separately |

Return to the two experts from the opening. Dots mark padding. Apply the packed address calculation to the second row and B’s first read lands on the first dot.

```text
row       0   1   2   3   4   5   6   7
packed   A0  A1  A2  B0
slotted  A0  A1  A2   .  B0   .   .   .
```

Let $`m_i`$ be the valid row count for expert $`i`$ and $`M`$ the capacity of each expert slot. For contiguous inputs of row width $`K`$, the following offsets count elements from expert zero.

```math
\begin{aligned}
\mathrm{packed}(i)&=K\sum_{j< i}m_j,\\
\mathrm{slotted}(i)&=K\,iM.
\end{aligned}
```

The [CUDA group-address helper](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/sgl-kernel/csrc/moe/cutlass_moe/w4a8/w4a8_get_group_starts.cuh#L10-L68) reads `expert_offsets` for 2D input and computes the 3D address directly from the expert index and tensor dimensions. The output uses its own row width. Weight addressing stays the same because each expert owns a full packed weight matrix regardless of its token count this time.

## Which dimension changes with routing?

One argument is particularly easy to lose track of. The low_latency caller [passes masked_m](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L365-L396) into a shared function whose parameter in that slot is named `local_topk_ids`. Follow it one more call and the [Triton helper](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/ep_moe/kernels.py#L1368-L1402) reads one valid row count per expert and writes it into the second column of both `problem_sizes` arrays.

| Projection | Multiplication viewed from the activations | Kernel tuple |
| --- | --- | --- |
| Gate / Up | $`(m_i,K)(K,2N)`$ | $`(2N,m_i,K)`$ |
| Down | $`(m_i,N)(N,K)`$ | $`(K,m_i,N)`$ |

Output width comes first because [this CUTLASS interface](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/sgl-kernel/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L181-L200) accepts problem sizes in N, M, K order. [Between the multiplications](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L230-L267), `silu_and_mul` combines the 2N-wide result into N columns. The second activation scale quantizes it to FP8 for Down. The valid row count carries through while input width and weight layout change.

That makes zero rows for the first expert and one row for the second a useful test. The second starts at row zero in the packed layout and still starts at row M with fixed slots. Fill every slot to capacity in every test and the two address formulas agree exactly. A bug can pass unnoticed.

## Interpreting the 40% on one H20 node

In my single-node H20 comparison with DeepSeek-R1, W4AFP8 improved decode throughput by about 40% over FP8 and reduced expert weight memory by about 50%. The [three launch commands in the PR](https://github.com/sgl-project/sglang/pull/9598) exercise different execution paths with different serving settings.

| PR example | TP | Context limit | Maximum running requests | CUDA Graph |
| --- | --- | --- | --- | --- |
| EP MoE | 8 | 8192 | 256 | Maximum batch 256 |
| DeepEP normal | 8 | 4096 | 1024 | Disabled |
| DeepEP low_latency | 8 | 8192 | 256 | Maximum batch 256 |

A request cap tells us little about how many sequences actually share a decode step. A context limit says little about input and output lengths. The PR’s accuracy regression check used the earlier [W4AFP8 EP implementation](https://github.com/sgl-project/sglang/pull/7762) as its baseline. These commands alone cannot reproduce the throughput comparison against FP8.

A back-of-the-envelope budget helps interpret the result. Hold output tokens per step fixed. Let $`f`$ be the fraction of baseline step time that halves with expert weight bytes and keep all other costs fixed. Reaching 1.4× throughput would require

```math
\frac{1}{1-f+f/2}=1.4
\quad\Longrightarrow\quad f=\frac{4}{7}.
```

Four sevenths comes from the assumptions. A hardware profile would be needed to establish the actual time breakdown on H20. In a serving system, freed memory may admit more requests, and activation quantization, weight unpacking and communication all take time. To separate the effects I’d first hold sequence count, lengths and routing fixed and time both GEMMs together with quantization and reordering. Then I’d lift the concurrency cap and measure node throughput. The first experiment measures time saved on identical work. The second captures the value of admitting more requests.

For reference, #9598 was closed. Other developers submitted the merged [normal](https://github.com/sgl-project/sglang/pull/8247#issuecomment-3258884128) and [low_latency](https://github.com/sgl-project/sglang/pull/8464#issuecomment-3258885234) paths. Both discussions acknowledge using some of my changes. The source links here point to my submitted revision so the calculations can be checked against that code.
