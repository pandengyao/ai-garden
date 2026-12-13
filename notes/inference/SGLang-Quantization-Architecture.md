# 深入 SGLang 量化架构：以 W4AFP8 的权重加载与激活再量化为例

中文 | [English](./SGLang-Quantization-Architecture_en.md)

- **原文链接**: [Awesome-ML-SYS-Tutorial 中文版](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture.md) · [英文版](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture_en.md) · [首次投稿](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/217)
- **调研日期**: 2026-12-13

在 SGLang 的 W4AFP8 低延迟路径里，DeepEP 刚送来一块 FP8 张量，接收端就[又申请了一块](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L554-L571)。两块缓冲区形状相同，元素类型也相同。拿一行 7168 维的激活来说，第一块配了 56 个缩放因子（scale），第二块和其他所有行共用一个。

我在 2025 年写这篇教程时，按 `create_weights → process_weights_after_loading → apply` 介绍了量化层的调用顺序。这次重读 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，我想弄清楚一个更具体的问题。既然权重和激活都按 128 个元素分组，为什么 CUTLASS 能直接用分组权重 scale，激活却还要再量化一次？

下文追踪发布版的 CUDA 实现。我提交的 [#9598](https://github.com/sgl-project/sglang/pull/9598) 已关闭，那一版的 DeepEP 布局和寻址见[实现笔记](./DeepSeek-R1-W4AFP8.md)。

## 一个 checkpoint 里的两种权重格式

旧稿把 ModelOpt 的 `MIXED_PRECISION` 直接对应到了 W4AFP8。在这个版本里，[解析函数](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/configs/model_config.py#L2036-L2051)还会检查 `quantized_layers`。只要其中有一层标了 `NVFP4` 或 `W4A16_NVFP4`，这个分支就返回 `modelopt_mixed`，其余情况才返回 `w4afp8`。

[注册表](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/__init__.py#L65-L86)把 `w4afp8` 映射到 `W4AFp8Config`。[加载器](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/weight_utils.py#L431-L475)构造配置对象后，各层调用 [`get_quant_method`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L78-L105) 选择实现。

| 层 | 返回的方法 | 权重怎么存 |
| --- | --- | --- |
| 命中跳过规则的 `LinearBase` | `UnquantizedLinearMethod` | 沿用未量化实现 |
| 其余 `LinearBase` | `Fp8LinearMethod` | FP8，每 128 × 128 块一个 scale |
| `FusedMoE` | `W4AFp8MoEMethod` | INT4，每个输出通道沿输入维每 128 个权重一个 scale |

取一个对齐的 128 × 128 权重块，[FP8 线性层](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/fp8.py#L691-L752)只需一个权重 scale，专家层要用 128 个。线性层还会动态量化激活，所以它的 `input_scale` 注册为 `None`，检查 checkpoint 时不必去找这个值。

## 同一处分片边界，三个偏移量

[`FusedMoE` 构造函数](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L607-L623)把本地专家数、分片后的中间维度和 `weight_loader` 传给 `create_weights`。[W4AFP8 的实现](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L143-L211)注册参数，把加载函数挂到参数上，还给权重 scale 标上 `GROUP`。稍后加载器据此让[分组 scale](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1534-L1559)和[权重](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1586-L1595)走同一套切片逻辑。

先单独看一组权重加载测试，关闭 DeepEP，设专家内部张量并行度（MoE TP）为 2。一个专家的 Down 投影 `w2` 有 2048 个输入通道，checkpoint 未预分片，无需填充。按 [`w2` 的分片方向](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1431-L1444)，MoE TP rank 1 取后半段。固定一个输出通道，下标从 0 开始。

| 读的对象 | 整行长度 | rank 1 的切片 |
| --- | ---: | --- |
| 逻辑权重 | 2048 | `[1024:2048]` |
| 装在 `torch.int8` 里的 INT4 权重 | 1024 | `[512:1024]` |
| 权重 scale | 16 | `[8:16]` |

[`_load_w2`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1006-L1015)对每个传进来的张量分别算分片宽度。因此 rank 1 上第一个字节里的两个权重对应原来的第 1024、1025 列，共用原来的第 8 号 scale。只测 rank 0，三个起点全是零，用错单位也可能过关。

Gate 和 Up 则沿输出维切。假如两者各有 2048 行，默认顺序下 rank 1 的 `w13` 先放 Gate 的后 1024 行，再放 Up 的后 1024 行。[分别切完再拼](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L879-L923)很重要。先把两份完整矩阵上下拼好再对半切，rank 1 拿到的就全是 Up，形状还完全正确。

## 同一个参数名，加载前后下标不同

首次加载时，[默认加载器](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/loader.py#L1066-L1068)先让模型写入权重，再[逐层调用](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/loader.py#L1117-L1128) `process_weights_after_loading`。在这个时间点之前检查 `w2_weight_scale_inv`，最后一维是组号。之后再查同名参数，[它已经换成了交错排列的 BF16 张量](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L257-L270)。

接着看 rank 1 上的 8 组 scale。只截取两个输出通道，用 1 到 16 给元素编号。下面这段 PyTorch 复现了 [`interleave_scales`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L111-L125) 中每四组交错的分支。

```python
import torch

s = torch.arange(1, 17, dtype=torch.bfloat16).reshape(1, 2, 8)
p = s.reshape(1, 2, 2, 4).permute(0, 2, 1, 3).reshape(1, 2, 8).contiguous()
assert s.shape == p.shape and s.stride() == p.stride()
assert p[0, 0].tolist() == [1, 2, 3, 4, 9, 10, 11, 12]
assert s[0, 0, 4] == p[0, 1, 0] == 5
```

特意只取两个通道，是为了让重排前后的形状、步长都相同。原先读到 5 的位置现在读到 9。固定专家编号，输出通道 `o` 和本地组号 `g` 对应的新下标是 `[g // 4, 4 * o + g % 4]`。

为什么是四个一组？看 [CUTLASS 的类型定义](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L73-L102)。当一个计算块沿归约维 K 覆盖 512 列时，每个输出通道正好用到 512 / 128 = 4 个 scale。重排后，这四个 BF16 值相邻，内核用一个 `ElementScalePacked` 数组接收它们。分组大小仍是 128。[另一些形状](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cu#L214-L245)选用 K 为 128 的计算块，只需一个 scale。组数不能被 4 整除时，Python 辅助函数也会把对齐单位降到 1。

[激活 scale](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L271-L295) 的处理简单得多。加载结束时，代码分别对本地 `w13_input_scale` 和 `w2_input_scale` 取最大值。两次 GEMM 各拿到一个 FP32 标量，第一条请求到来之前就定下来了。

## 为什么不能在累加结束后再乘 scale

现在切到 DeepEP。SGLang 会[把 EP 的大小设成 TP 的大小](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/arg_groups/overrides.py#L1843-L1887)。当 MoE DP 为 1 时，[专家内部 TP](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/runtime_context.py#L147-L155) 就是 1。这里的 EP rank 1 持有分给它的完整专家，前面那张表里的 MoE TP rank 1 只持有专家的一半。

普通 [`FusedMoE`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1826-L1840) 在分发和合并之间调用 `quant_method.apply`。[`DeepEPMoE` 的专用分支](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L267-L295)按分发格式选用[两个入口](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L317-L337)。下面限定 `deprecate_flag=False`，不包括 [DeepEP V2](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L101-L110)，也没有[手动覆盖分发类型](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/utils.py#L436-L465)。

- [`apply_deepep_normal`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L386-L405) 要求收到 BF16，按专家[重排后再量化](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L354-L376)，直接用刚才定下的第一个标量。
- [`apply_deepep_ll`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L340-L367) 收到 FP8，还要收到每行每 128 个元素的 scale。对一行 7168 维的激活，通信端给了 56 个 scale，第一次 GEMM 却只收一个。

区别在于 scale 什么时候参与计算。[权重 scale 随 INT4 权重进入主循环](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L95-L108)，[激活 scale 则由 `alpha_ptr` 传给最后的输出阶段](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/aot/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L212-L222)。此时 K 维已经归约完了。

只看一个输出通道。$`q_k`$ 是收到的 FP8 值，$`w_k`$ 是计入权重 scale 后的权重。把第 $`g`$ 组的点积记为 $`p_g`$。暂时忽略舍入，比较两种算法。第一种给每组乘上各自的 $`s_g`$ 再求和，第二种先求和，最后统一乘 $`s_a`$。

```math
\begin{aligned}
p_g &= \sum_{k\in G_g} q_k w_k,\\
y &= \sum_g s_g p_g,\\
y_{\mathrm{direct}} &= s_a\sum_g p_g.
\end{aligned}
```

只取两组，部分和分别为 1 和 −1，组 scale 分别为 0.5 和 2。逐组缩放后相加得到 −1.5。先累加得到 0，之后乘任何有限的 $`s_a`$ 都是 0。到这一步，已经分不清两组各贡献了多少。

这就是开头第二块缓冲区的用途。[Triton 内核](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2149-L2168)在 FP32 里把每组的值换算到同一个静态 scale 下，再写回 FP8。

```math
q' = \mathrm{cast}_{\mathrm{FP8}}\!\left(q\,s_g / s_a\right).
```

## 同组的另一个值怎样改变舍入结果

取 [DeepEP v1.2.1 的发送端](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/internode_ll.cu#L117-L143)做一个 CPU 算例。在 [`round_scale=False` 分支](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/utils.cuh#L450-L476)，发送端用 448 除以组内绝对值最大值（下限为 0.0001），把得到的乘数用于量化。随数据发送的是还原用的 $`s_g`$。若把 scale 向上取整到 2 的幂，下面的 0.75 就会变成 1。

让第一个元素保持在 137/128，只把同组最后一个元素从 448 改成 336。GEMM 的静态 scale 固定为 1。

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

第二次调用中，$`s_g=336/448=0.75`$。第一个元素原本是 1.0703125，经过通信量化再还原，变成 1.375 × 0.75 = 1.03125。两个值恰好落在舍入中点 1.0625 的两侧，所以一个舍入到 1.125，另一个舍入到 1。这个差异在第一次矩阵乘法之前就出现了。它能解释两条路径的输入为什么会不同，至于对模型精度影响多大，还要看实际激活和校准结果。

## 第二块缓冲区的代价

按一行有效激活算，[再量化内核](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2133-L2168)要读 7168 字节 FP8 输入和 56 × 4 字节 FP32 组 scale，再写 7168 字节 FP8 输出。三项合计 **14,560 字节，约 14.22 KiB**。这是按张量元素算的逻辑读写量，省略了共享标量和行数等元数据。缓存和访存事务会影响实际显存流量。

单看通信载荷，BF16 的一行是 14,336 字节，FP8 连同组 scale 是 7392 字节。省下的 6944 字节走的是跨卡链路，额外的读写发生在本地。两边带宽不同，normal 路径也要重排和量化，光靠字节数还判断不了哪条路径更快。

要省掉中间结果的一写一读，可以尝试把再量化融合进 GEMM 的加载阶段。这样仍有第二次舍入。若连这次舍入也想省掉，就得让主循环按组缩放再累加。两种改法都要测寄存器占用和吞吐，尤其要看额外计算能否与数据搬运重叠。

## 三个能暴露错误的边界条件

[SGLang 的 CUDA 测试](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/test/registered/kernels/ops/moe/test_fp8_per_token_to_per_tensor_quant.py#L29-L94)刻意选用小整数和 2 的幂作为组 scale，让中间值能被 FP8 精确表示。这样一来，测试可以逐值比较，不必用容差掩盖下标错误。

- **空专家和填充行。** 每个专家预留 48 行，有效行数设为 `[0, 1, 17, 48]`。输出预填 0.375。合法结果都是 0.25 的整数倍，填充区若被写入这样的结果，检查时就能发现。
- **非连续的 scale。** 把最后两维改为列优先，逻辑形状不变。[内核按实际步长取数](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2149-L2155)，假设最后一维总是连续的实现会读错组。这里要求 [FP32 scale](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2343-L2355)，不能把打包的 UE8M0 当成 FP32 读。
- **最后一个计算块。** 1152 列恰好是 9 个完整的量化组。若每块处理 8 组，最后一块就只剩 1 组。这里需要屏蔽的是多出来的组，不能把第 9 组也跳过去。

回到最大值为 336 的那组数据。验收再量化内核时，给它收到的 FP8 值和组 scale，第一个元素就应该得到 1.0。换成发送前的 BF16 输入直接量化，参考值才是 1.125。用后一个值去验收内核，会把通信引入的舍入差异误报成实现错误。
