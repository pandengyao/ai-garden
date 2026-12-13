# W4AFP8 Inference for DeepSeek-R1: From Expert Quantization to DeepEP

[中文](./DeepSeek-R1-W4AFP8.md) | English

- **Source**: [SGLang PR #9598](https://github.com/sgl-project/sglang/pull/9598) · [AWQ paper](https://arxiv.org/abs/2306.00978)
- **Research date**: 2026-12-13
- **Scope**: The MoE expert inference path for DeepSeek-R1 at the revision in this PR.

Moving expert weights from FP8 to INT4 halves the raw weight payload. Faster decoding also requires the inference engine to deliver routed activations in a layout the kernel can consume efficiently. Two quantities are easy to confuse here. How many rows did this expert receive? Where does the next expert start?

## From weights to execution

I used AWQ for post-training quantization of expert weights to INT4 and kept activations in FP8. AWQ uses calibration activation statistics to select scales that reduce low-bit weight quantization error. W4AFP8 describes the formats on this path. Other model weights can use different precisions.

In [the changes in #9598](https://github.com/sgl-project/sglang/pull/9598/files), I brought standard expert parallelism and the normal and low_latency modes of DeepEP under a common W4AFP8 entry point. I extended the CUTLASS grouped matrix multiplication path to handle three-dimensional inputs, preparing matrix sizes and starting addresses for individual experts.

## How a padding row can change the result

Consider two experts receiving 3 and 1 activation rows respectively. Assume contiguous rows of equal width and zero-based row indices.

| Layout | Valid rows for A | First row of B |
| --- | --- | --- |
| Packed | 0, 1, 2 | 3 |
| 4 rows reserved per expert | 0, 1, 2 | 4 |

Using a prefix sum of valid counts in the second layout makes B read padding from A. Using reserved capacity for the calculation instead gives B 3 extra rows of work. Keep valid dimensions separate from physical layout. [Triton helpers](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/ep_moe/kernels.py) prepare problem sizes, while [CUDA group addressing](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/sgl-kernel/csrc/moe/cutlass_moe/w4a8/w4a8_get_group_starts.cuh) locates the start of each group.

## Interpreting the performance result

In my [published single-node H20 results](https://pandengyao.github.io/about/), expert weight memory fell by about 50% and decode throughput rose by about 40% relative to FP8. The first metric covers expert weights alone. The second includes the effects of routing, communication and other kernels. To isolate the gains, I would hold workload and parallelism fixed, verify each expert’s output, then measure the kernel, the layer and end-to-end decoding separately.

My PR was closed. Other developers submitted the merged [normal path](https://github.com/sgl-project/sglang/pull/8247#issuecomment-3258884128) and [low_latency path](https://github.com/sgl-project/sglang/pull/8464#issuecomment-3258885234). Both discussions credit some changes from my PR.
