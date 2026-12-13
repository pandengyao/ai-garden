# 深入 SGLang 量化架构：从权重加载到算子执行

中文 | [English](./SGLang-Quantization-Architecture_en.md)

- **原文链接**: [Awesome-ML-SYS-Tutorial 中文版](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture.md) · [英文版](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/quantization/quantization_architecture_en.md) · [首次投稿](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/217)
- **调研日期**: 2026-12-13

DeepEP 已经把激活按 FP8 发过来了。为什么 SGLang 在第一次专家矩阵乘法之前，又申请了一块同样形状的 FP8 缓冲区？

我在 2025 年写这篇教程时，把量化方法的执行过程概括成 `create_weights → process_weights_after_loading → apply`。这次重读 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，我想从这块[额外的缓冲区](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L554-L571)往回查。再量化前后连元素类型都一样，差别藏在两个 scale 参数里。

本文沿着 CUDA 上 W4AFP8 的 CUTLASS 路径读代码。我在另一篇[实现笔记](./DeepSeek-R1-W4AFP8.md)里用自己提交的 [#9598](https://github.com/sgl-project/sglang/pull/9598) 解释了两种 DeepEP 布局的地址计算。那份 PR 已关闭，本文的源码链接都指向发布版。

## 谁给这一层选了量化方法

旧稿里我把 ModelOpt 的 `MIXED_PRECISION` 直接对应到了 W4AFP8。现在不能只看这个字段。[解析函数](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/configs/model_config.py#L2036-L2051)还要查 `quantized_layers`。其中只要有一层标了 `NVFP4` 或 `W4A16_NVFP4`，这个分支就返回 `modelopt_mixed`，其余情况才返回 `w4afp8`。

选中 `w4afp8` 后，[注册表](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/__init__.py#L65-L86)查到的也只是配置类。[加载器](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/model_loader/weight_utils.py#L431-L475)用它构造配置对象。建层时，[`get_quant_method`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L78-L105)才根据层类型和名字决定用什么方法。

| 层 | 返回的方法 | 权重怎么存 |
| --- | --- | --- |
| 命中跳过规则的 `LinearBase` | `UnquantizedLinearMethod` | 沿用未量化实现 |
| 其余 `LinearBase` | `Fp8LinearMethod` | FP8，每 128 × 128 块一个 scale |
| `FusedMoE` | `W4AFp8MoEMethod` | INT4，每个输出通道沿输入维每 128 个权重一个 scale |

取一个 128 × 128 的权重块，[FP8 线性层](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/fp8.py#L691-L752)只读一个权重 scale，同样大小的专家权重却要读 128 个。前者用动态激活量化，`input_scale` 注册为 `None`。如果你在查 checkpoint 里是不是漏存了激活 scale，先确认缺的是哪一层。

## 同一处分片边界，三个偏移量

[`FusedMoE` 构造函数](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L607-L623)把本地专家数、分片后的中间维度和 `weight_loader` 传给 `create_weights`。[W4AFP8 的实现](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L143-L211)注册参数，把加载函数挂到参数上，还给权重 scale 标上 `GROUP`。稍后加载器据此让[分组 scale](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1534-L1559)和[权重](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1586-L1595)走同一套切片逻辑。

以一个专家的 Down 投影 `w2` 为例。设输入宽度为 2048，专家张量并行度为 2，checkpoint 未预分片，无需填充。按 [`w2` 的分片方向](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1431-L1444)，rank 1 取输入维度的后半段。下面只看一个输出通道，下标从 0 开始，区间左闭右开。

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

这里特意选了两个通道。重排前后形状、步长都没变，原来读到 5 的位置现在读到 9。更一般地，固定专家编号，输出通道 `o` 和本地组号 `g` 对应的新下标是 `[g // 4, 4 * o + g % 4]`。组数不能被 4 整除时，这个版本的辅助函数退回到每次一组，不能套用这个公式。

处理[激活 scale](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L271-L295) 时，代码分别取本地 `w13_input_scale` 和 `w2_input_scale` 的最大值，留下两个 FP32 标量，给两次 GEMM 各用一个。到这里，第一次 GEMM 的激活 scale 已经定了，推理请求还没来。

## 已经是 FP8，为什么还要再量化

上面的后处理函数还有几行容易漏掉。它把两种模式需要的输出类型写给 dispatcher。若启动时显式指定了分发类型，[这个设置优先](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/utils.py#L436-L465)。所以排查类型错误时，我会先看分发出来的张量，再回头看量化配置。

普通 [`FusedMoE`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L1826-L1840) 在分发和合并之间调用 `quant_method.apply`。这里看 [`DeepEPMoE` 的专用分支](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L267-L295)，限定 `deprecate_flag=False`，不包括 [DeepEP V2](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L101-L110)。它按分发结果的格式选用[两个不同的入口](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/ep_moe/layer.py#L317-L337)。

- [`apply_deepep_normal`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L386-L405) 要求收到 BF16，按专家[重排后再量化](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L354-L376)，直接用刚才定下的第一个标量。
- [`apply_deepep_ll`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/w4afp8.py#L340-L367) 收到 FP8，还要收到每行每 128 个元素的 scale。对一行 7168 维的激活，通信端给了 56 个 scale，第一次 GEMM 却只收一个。

设收到的某个 FP8 值为 $`q`$，它所在组的 scale 为 $`s_g`$，GEMM 要用的静态 scale 为 $`s_a`$。[Triton 内核](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2149-L2168)先在 FP32 里恢复这个值的量级，再乘以静态 scale 的倒数，最后写回 FP8。

```math
q' = \mathrm{cast}_{\mathrm{FP8}}\!\left(q\,s_g / s_a\right).
```

直接把原缓冲区交给 GEMM，它会把这个数解释成 $`q s_a`$。即使换算正确，通信时的第一次舍入也可能改变最终结果。取一个能用 BF16 精确表示的数，手动指定两个 scale，用 PyTorch 在 CPU 上就能看到差异。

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

第一次舍入把 1.0703125 变成了还原后的 1.03125，刚好跨过 1 和 1.125 之间的中点 1.0625。这个算例只说明两次舍入可能走向不同的值。要估计模型精度损失，还得测真实激活分布和校准得到的 scale。

## 接新量化方法时，我会先测哪一行

接入新的量化方法时，光测注册表能否查到配置类，再跑一次普通 `apply`，还没有覆盖 DeepEP 的两个入口。假如要替换低延迟路径的算子，我会在测试里保留 rank 1，让第一个本地专家收到 0 行，第二个收到 1 行。在这一行里取相邻的两组，每组填 128 个 FP8 的 1，组 scale 分别设成 0.5 和 2，静态 scale 设成 1。换算后两组应该分别读到 0.5 和 2。固定权重和路由，先截取第一轮 GEMM 前的输入，按上式逐组对照，只看有效行。

如果第二组跟着第一组一起缩放，先查[接收端 scale 的类型和步长](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/kernels/ops/moe/ep_moe_kernels.py#L2333-L2355)。这里要求 FP32，打包进 INT32 的 UE8M0 不能直接传进来。如果输入逐项吻合，只有某几个输出通道偏了，再回到 `w13` 两个半区，按重排后的下标查权重 scale。这样，第二次 GEMM 还没跑，就能把通信格式和权重加载分开查。
