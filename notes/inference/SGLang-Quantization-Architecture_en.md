# Inside SGLang Quantization: From Weight Loading to Kernel Execution

[中文](./SGLang-Quantization-Architecture.md) | English

- **Source**: [Awesome-ML-SYS-Tutorial in Chinese](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture.md) · [English edition](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture_en.md) · [Original submission](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/217)
- **Research date**: 2026-12-13

DeepEP has already sent the activations in FP8. Why does SGLang allocate a second FP8 buffer of exactly the same shape just before the first expert matrix multiply?

When I wrote the original tutorial in 2025, I summarized the quantization lifecycle as `create_weights → process_weights_after_loading → apply`. Revisiting [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0), I started at that [second buffer](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L554-L571) and worked backwards. Even the element types match. The two scale arguments explain why the kernel still has work to do.

I’ll follow the CUDA W4AFP8 path that uses CUTLASS. My [implementation notes](./DeepSeek-R1-W4AFP8_en.md) cover address calculations for the two DeepEP layouts in [#9598](https://github.com/sgl-project/sglang/pull/9598). That PR was closed. The code links here point to the release.

## How a layer gets its quantization method

My original shortcut for reading ModelOpt checkpoints no longer holds. Seeing `MIXED_PRECISION` alone won’t tell you that the model uses W4AFP8. The [parser](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/configs/model_config.py#L2036-L2051) inspects `quantized_layers`. A single entry marked `NVFP4` or `W4A16_NVFP4` sends this branch to `modelopt_mixed`. Otherwise it returns `w4afp8`.

Even when `w4afp8` wins, the [registry](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/__init__.py#L65-L86) gives the [loader](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/weight_utils.py#L431-L475) a configuration class. Once the loader has built the config, each layer can ask [`get_quant_method`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L78-L105) for an implementation based on its type and name.

| Layer | Method | Weight storage |
| --- | --- | --- |
| `LinearBase` matching a skip rule | `UnquantizedLinearMethod` | Unquantized |
| Other `LinearBase` layers | `Fp8LinearMethod` | FP8, one scale per 128 × 128 block |
| `FusedMoE` | `W4AFp8MoEMethod` | INT4, one scale per 128 input weights in each output channel |

Consider a 128 × 128 patch of weights. The [FP8 linear layer](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/fp8.py#L691-L752) needs one weight scale for it. An expert needs 128. The linear path also quantizes activations dynamically and registers `input_scale` as `None`. Before reporting a missing activation scale in a checkpoint, check which layer you’re looking at.

## Three offsets for one tensor-parallel slice

The [`FusedMoE` constructor](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L607-L623) passes the local expert count, partitioned intermediate width and `weight_loader` to `create_weights`. The [W4AFP8 implementation](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L143-L211) registers parameters, attaches the loader to them and marks the weight scales as `GROUP`. That tag sends [group scales](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1534-L1559) through the same slicing routine as the [weights](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1586-L1595).

Take the Down projection `w2` of one expert with input width 2048 and two-way expert tensor parallelism. Assume an unsharded checkpoint and no padding. The [shard axis for `w2`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1431-L1444) gives rank 1 the second half of the input dimension. The slices below use zero-based indices and exclude the right endpoint.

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

I chose two channels so both shape and strides survive the permutation. The location that held 5 now holds 9. For a fixed expert, output channel `o` and local group `g` move to `[g // 4, 4 * o + g % 4]`. When the group count isn’t divisible by four, this version of the helper switches to an alignment of one and the formula changes.

The same function handles [activation scales](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L271-L295) differently. It takes separate maxima over the local `w13_input_scale` and `w2_input_scale` tensors, leaving one FP32 scalar for each GEMM. The first GEMM’s input scale is already fixed before a single request arrives.

## Why quantize FP8 again?

The last few lines of the same postprocessing function tell the dispatcher which dtype to return in each mode. An explicit [server setting takes precedence](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/utils.py#L436-L465). When investigating a dtype mismatch, I’d check the tensor leaving the dispatcher before digging into the quantization config.

The standard [`FusedMoE` path](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1826-L1840) calls `quant_method.apply` between dispatch and combine. Here I’m following the [specialized `DeepEPMoE` branch](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L267-L295) with `deprecate_flag=False`, which excludes [DeepEP V2](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L101-L110). The dispatch format selects [one of two entry points](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L317-L337).

- [`apply_deepep_normal`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L386-L405) expects BF16. It [reorders by expert and quantizes](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L354-L376) using the first scalar from loading.
- [`apply_deepep_ll`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L340-L367) takes FP8 with a scale for every 128 elements of each row. For a row of width 7168 the transport supplies 56 scales, while the first GEMM takes just one activation scale.

Let $`q`$ be a received FP8 value, $`s_g`$ its group scale and $`s_a`$ the static scale for the GEMM. The [Triton kernel](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2149-L2168) restores the magnitude in FP32, multiplies by the reciprocal of the static scale and casts the result back to FP8.

```math
q' = \mathrm{cast}_{\mathrm{FP8}}\!\left(q\,s_g / s_a\right).
```

Passing the original buffer straight to the GEMM would give the value $`q s_a`$. Even with the conversion, rounding during transport can change the result. Here’s a CPU example using an exactly representable BF16 input and two hand-picked scales.

```python
import torch

def fp8(t):
    return t.to(torch.float8_e4m3fn).float()

x = torch.tensor(137 / 128, dtype=torch.bfloat16).float()
sg, sa = 0.75, 1.0
q = fp8(x / sg)
assert q.item() == 1.375
assert fp8(q * sg / sa).item() == 1.0
assert fp8(x / sa).item() == 1.125
```

The first rounding leaves a reconstructed value of 1.03125, down from 1.0703125. That crosses 1.0625, the midpoint between 1 and 1.125. The example establishes that the two rounding paths can diverge. Estimating the effect on model quality requires actual activation distributions and calibrated scales.

## The first row I’d test in a new implementation

A registry lookup and a test of the standard `apply` method leave both DeepEP entry points untested. For a new low-latency kernel I’d keep rank 1 in the test, send zero rows to the first local expert and one to the second. I’d fill two adjacent groups of 128 with FP8 ones, set their group scales to 0.5 and 2, and use a static scale of 1. After conversion the two groups should contain 0.5 and 2 respectively. With weights and routing fixed, I’d capture the input to the first GEMM and compare each group against the formula above, checking only valid rows.

If the second group picks up the first group’s scale, I’d inspect the [received scale dtype and strides](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2333-L2355). This kernel expects FP32 scales and won’t accept UE8M0 packed into INT32. If every input agrees but a few output channels drift, I’d check the interleaved weight scales in both halves of `w13`. That separates a transport format issue from a weight loading issue before the second GEMM runs.
