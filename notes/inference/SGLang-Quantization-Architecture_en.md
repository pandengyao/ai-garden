# Inside SGLang Quantization: Weight Loading and FP8 Requantization in W4AFP8 MoE

[中文](./SGLang-Quantization-Architecture.md) | English

- **Source**: [Awesome-ML-SYS-Tutorial in Chinese](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture.md) · [English edition](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture_en.md) · [Original submission](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/217)
- **Research date**: 2026-12-13

On SGLang’s low-latency W4AFP8 path, DeepEP delivers an FP8 tensor and the receiver immediately [allocates another one](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L554-L571). The shapes and dtypes match. A row of 7168 activations arrives with 56 scales. In the second buffer, that row shares a single scale with every other row.

In 2025 I wrote about the sequence of calls that builds and runs a quantized layer, `create_weights → process_weights_after_loading → apply`. Reading [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) again, I had a more specific question. Both weights and incoming activations use groups of 128. Why can this CUTLASS kernel use the weight scales directly while the activations need another round of quantization?

The code below follows the CUDA implementation in that release. My [implementation notes](./DeepSeek-R1-W4AFP8_en.md) cover the earlier DeepEP layouts and addressing in [#9598](https://github.com/sgl-project/sglang/pull/9598), which was closed.

## Two weight formats in one checkpoint

In the original article I mapped ModelOpt’s `MIXED_PRECISION` directly to W4AFP8. In this release the [parser](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/configs/model_config.py#L2036-L2051) also inspects `quantized_layers`. If any layer specifies `NVFP4` or `W4A16_NVFP4`, this branch returns `modelopt_mixed`. Otherwise it returns `w4afp8`.

The [registry](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/__init__.py#L65-L86) maps `w4afp8` to `W4AFp8Config`. Once the [loader](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/weight_utils.py#L431-L475) builds the configuration object, each layer calls [`get_quant_method`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L78-L105) to select its implementation.

| Layer | Method | Weight storage |
| --- | --- | --- |
| `LinearBase` matching a skip rule | `UnquantizedLinearMethod` | Unquantized |
| Other `LinearBase` layers | `Fp8LinearMethod` | FP8, one scale per 128 × 128 block |
| `FusedMoE` | `W4AFp8MoEMethod` | INT4, one scale per 128 input weights in each output channel |

An aligned 128 × 128 block of weights needs one scale in the [FP8 linear layer](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/fp8.py#L691-L752) and 128 in the expert. The linear layer quantizes its activations dynamically, so it registers `input_scale` as `None`. There’s no corresponding value to look for in the checkpoint.

## Three offsets for one tensor-parallel slice

The [`FusedMoE` constructor](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L607-L623) passes the local expert count, partitioned intermediate width and `weight_loader` to `create_weights`. The [W4AFP8 implementation](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L143-L211) registers parameters, attaches the loader to them and marks the weight scales as `GROUP`. That tag sends [group scales](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1534-L1559) through the same slicing routine as the [weights](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1586-L1595).

Start with a weight-loading test with DeepEP disabled and two-way tensor parallelism within each expert (MoE TP). The Down projection `w2` has 2048 input channels. The checkpoint is unsharded and needs no padding. Along the [shard axis for `w2`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1431-L1444), MoE TP rank 1 takes the second half. These zero-based slices cover one output channel.

| Object | Full row length | Slice for rank 1 |
| --- | ---: | --- |
| Logical weights | 2048 | `[1024:2048]` |
| INT4 weights packed in `torch.int8` | 1024 | `[512:1024]` |
| Weight scales | 16 | `[8:16]` |

[`_load_w2`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1006-L1015) derives the slice width separately for each tensor it receives. The first byte on rank 1 holds columns 1024 and 1025, both covered by scale 8 in the original row. A rank-0 test can miss a unit conversion bug because all three offsets start at zero.

Gate and Up split along the output dimension. With 2048 rows each and the default ordering, rank 1’s `w13` holds the last 1024 rows of Gate followed by the last 1024 of Up. The loader [slices each projection separately](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L879-L923). Stack the full matrices first and split the stack in half, and rank 1 gets nothing but Up. The shape still looks perfect.

## Same parameter name, different indices

On the initial load, the [default loader](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/loader.py#L1066-L1068) fills the model weights before [calling](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/loader.py#L1117-L1128) `process_weights_after_loading` on individual modules. Inspect `w2_weight_scale_inv` before that call and the last index selects a group. Afterwards the same name refers to [a new interleaved BF16 tensor](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L257-L270).

Stay with the eight local groups on rank 1. Take two output channels and label the scales 1 through 16. This PyTorch example reproduces the four-group branch of [`interleave_scales`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L111-L125).

```python
import torch

s = torch.arange(1, 17, dtype=torch.bfloat16).reshape(1, 2, 8)
p = s.reshape(1, 2, 2, 4).permute(0, 2, 1, 3).reshape(1, 2, 8).contiguous()
assert s.shape == p.shape and s.stride() == p.stride()
assert p[0, 0].tolist() == [1, 2, 3, 4, 9, 10, 11, 12]
assert s[0, 0, 4] == p[0, 1, 0] == 5
```

I chose two channels so both shape and strides survive the permutation. The location that held 5 now holds 9. For a fixed expert, output channel `o` and local group `g` move to `[g // 4, 4 * o + g % 4]`.

Why four at a time? The [CUTLASS type definition](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L73-L102) gives the count. A tile spanning 512 columns along the reduction dimension K consumes 512 / 128 = 4 scales per output channel. Interleaving places those four BF16 values side by side for the kernel’s `ElementScalePacked` array. Each scale still covers 128 weights. [Other shapes](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cu#L214-L245) use a K tile of 128 and consume one scale per channel. The Python helper uses an alignment of one when the group count isn’t divisible by four.

The loader takes separate maxima over the local [activation scales](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L271-L295), `w13_input_scale` and `w2_input_scale`. Each GEMM gets one FP32 scalar before the first request arrives.

## Why a single scale after accumulation falls short

Switch now to DeepEP. SGLang [sets the EP size equal to the TP size](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/arg_groups/overrides.py#L1843-L1887). With MoE DP set to one, [tensor parallelism within an expert](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/runtime_context.py#L147-L155) drops to one. EP rank 1 owns whole experts here. In the earlier table, MoE TP rank 1 held half of each expert.

The standard [`FusedMoE` path](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1826-L1840) calls `quant_method.apply` between dispatch and combine. The [specialized `DeepEPMoE` branch](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L267-L295) selects [one of two entry points](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L317-L337) based on the dispatch format. This assumes `deprecate_flag=False`, excludes [DeepEP V2](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L101-L110) and leaves the [dispatch dtype on automatic selection](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/utils.py#L436-L465).

- [`apply_deepep_normal`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L386-L405) expects BF16. It [reorders by expert and quantizes](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L354-L376) using the first scalar from loading.
- [`apply_deepep_ll`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L340-L367) takes FP8 with a scale for every 128 elements of each row. For a row of width 7168 the transport supplies 56 scales, while the first GEMM takes just one activation scale.

The two sets of scales enter the calculation at different times. [Weight scales enter the main loop alongside the INT4 weights](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L95-L108). The [activation scale enters the epilogue through `alpha_ptr`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L212-L222), after the reduction over K.

For one output channel, let $`q_k`$ denote the received FP8 values and $`w_k`$ the weights with their weight scales applied. Write $`p_g`$ for the dot product within group $`g`$. Ignoring rounding, the first calculation scales each group by its own $`s_g`$ before summing. The second sums first and multiplies once by $`s_a`$.

```math
\begin{aligned}
p_g &= \sum_{k\in G_g} q_k w_k,\\
y &= \sum_g s_g p_g,\\
y_{\mathrm{direct}} &= s_a\sum_g p_g.
\end{aligned}
```

Take two groups with partial sums of 1 and −1 and scales of 0.5 and 2. Scaling each group first gives −1.5. Adding first gives zero, which stays zero for any finite $`s_a`$. By the time the epilogue runs, the two contributions have cancelled.

This is where the second buffer comes in. A [Triton kernel](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2149-L2168) converts each group to the same static scale in FP32 and writes the result back to FP8.

```math
q' = \mathrm{cast}_{\mathrm{FP8}}\!\left(q\,s_g / s_a\right).
```

## How a neighbor changes the rounding decision

Here’s a CPU example based on the [DeepEP v1.2.1 sender](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu#L117-L143). With [`round_scale=False`](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/utils.cuh#L450-L476), the sender divides 448 by the group’s maximum absolute value, floored at 0.0001, to get the quantization multiplier. It transmits the inverse scale $`s_g`$ for reconstruction. Rounding the inverse scale up to a power of two would change 0.75 to 1 in this example.

Hold the first element at 137/128 and change only the last element in its group from 448 to 336. Keep the GEMM scale at 1.

```python
import torch


def fp8(t):
    return t.to(torch.float8_e4m3fn).float()


def convert(last):
    x = torch.zeros(128, dtype=torch.bfloat16)
    x[0], x[-1] = 137 / 128, last
    amax = x.float().abs().max().clamp_min(1e-4)
    sg, sa = amax * (1.0 / 448), 1.0
    q = fp8(x.float() * (448 / amax))
    out = fp8(q * sg / sa)
    direct = fp8(x.float() / sa)
    return q[0].item(), out[0].item(), direct[0].item()

assert convert(448) == (1.125, 1.125, 1.125)
assert convert(336) == (1.375, 1.0, 1.125)
```

In the second call, $`s_g=336/448=0.75`$. The first element started at 1.0703125. After the first FP8 cast and reconstruction it becomes 1.375 × 0.75 = 1.03125. The values straddle the rounding midpoint of 1.0625, so one rounds to 1.125 and the other to 1. The two paths already differ before the first matrix multiply. The effect on model quality depends on the activation distribution and calibration.

## The cost of the second buffer

For one valid row, the [requantization kernel](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2133-L2168) reads 7168 bytes of FP8 input and 56 × 4 bytes of FP32 group scales, then writes 7168 bytes of FP8 output. That adds up to **14,560 bytes, or 14.22 KiB**, in logical tensor accesses, excluding shared scalars and row counts. Cache behavior and memory transactions determine the actual traffic to device memory.

On the wire, a BF16 row carries 14,336 bytes of activations. FP8 plus group scales carries 7392 bytes, saving 6944 bytes of payload. Comparing those savings with local buffer traffic mixes two different bandwidths. The normal path also pays for reordering and quantization.

Fusing the conversion into GEMM input loading could save a write and a read of the intermediate buffer. It would still round twice. To avoid the second cast as well, the main loop could scale each group’s partial sum before accumulating across groups. Both designs need measurements of register use and throughput, particularly how much extra arithmetic overlaps with data movement.

## Three cases that expose indexing errors

[SGLang’s CUDA test](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/test/registered/kernels/ops/moe/test_fp8_per_token_to_per_tensor_quant.py#L29-L94) uses small integer inputs and power-of-two group scales so the intermediates are exactly representable in FP8. That allows exact comparisons without a tolerance that could hide an indexing bug.

- **Empty experts and padding.** Each expert has room for 48 rows. The valid counts are `[0, 1, 17, 48]`. The test fills the output with 0.375. Every valid result is a multiple of 0.25, so writing one into padding leaves a detectable change.
- **Noncontiguous scales.** Storing the last two dimensions in column-major order preserves the shape. The [kernel uses the actual strides](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2149-L2155). Assuming a contiguous last dimension picks up the wrong group. This path expects [FP32 scales](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2343-L2355) and cannot interpret packed UE8M0 as FP32.
- **The last tile.** A width of 1152 gives exactly nine full quantization groups. With eight groups per tile, the last tile has just one valid group. The mask must skip the excess groups while keeping the ninth.

Back in the group with a maximum of 336, both 1.0 and 1.125 are useful reference values. The kernel should return 1.0 given the FP8 data it received. Quantizing the original BF16 input directly gives 1.125 instead. Using that as the kernel’s expected output would flag rounding in transit as a kernel bug.
