# DeepSeek-R1 的 W4AFP8 推理：从专家量化到 DeepEP

中文 | [English](./DeepSeek-R1-W4AFP8_en.md)

- **原文链接**: [SGLang PR #9598](https://github.com/sgl-project/sglang/pull/9598) · [AWQ 论文](https://arxiv.org/abs/2306.00978)
- **调研日期**: 2026-12-13
- **范围**: DeepSeek-R1 的 MoE 专家推理路径，代码讨论以该 PR 的版本为准。

把专家权重从 FP8 压到 INT4，原始权重占用可以减半。但要让解码更快，推理引擎还得把路由后的激活以算子能直接消费的布局交给每个专家。这里最容易混淆的是两个数：一个专家实际收到多少行，以及下一位专家的数据从哪里开始。

## 从权重到执行路径

我用 AWQ 做训练后量化，把专家权重压到 INT4，激活保留 FP8。AWQ 利用校准数据中的激活统计来选择缩放，减少低比特权重量化引入的误差。W4AFP8 描述的是这条计算路径的数据格式，不能据此推断整个模型都以 4 bit 存储。

在 [#9598 的改动](https://github.com/sgl-project/sglang/pull/9598/files)中，我把普通专家并行、DeepEP normal 和 low_latency 接到同一套 W4AFP8 入口。算子侧的一个关键改动是让 CUTLASS 分组矩阵乘法支持三维输入，并为每个专家准备矩阵尺寸和起始地址。

## 一行填充如何改变结果

示意两个专家，分别收到 3 行和 1 行激活。为简化讨论，假设每行连续且等宽，行号从 0 开始。

| 布局 | 专家 A 的有效行 | 专家 B 的起始行 |
| --- | --- | --- |
| 紧密拼接 | 0, 1, 2 | 3 |
| 每个专家预留 4 行 | 0, 1, 2 | 4 |

在第二种布局里继续按有效行数求前缀和，B 就会读到 A 的填充区。反过来，如果按预留容量确定计算量，B 会多算 3 行。解决办法是分别传递有效尺寸和物理布局。[Triton 辅助算子](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/ep_moe/kernels.py)负责准备问题尺寸，[CUDA 侧的分组地址计算](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/sgl-kernel/csrc/moe/cutlass_moe/w4a8/w4a8_get_group_starts.cuh)处理各组起点。

## 如何解读性能收益

在我[已公开的单机 H20 结果](https://pandengyao.github.io/about/)中，相比 FP8，专家权重显存约减半，解码吞吐提高约 40%。这两个指标的分母不同。前者只统计专家权重，后者还受路由、通信和其他算子影响。要定位收益来自哪里，我会固定请求负载和并行配置，先验证各专家输出，再分别测算子、整层和端到端解码。

我的 PR 已关闭。合入主线的 [normal 路径](https://github.com/sgl-project/sglang/pull/8247#issuecomment-3258884128)和 [low_latency 路径](https://github.com/sgl-project/sglang/pull/8464#issuecomment-3258885234)由其他开发者提交，两处讨论均说明借鉴了其中的部分改动。
