# 在 SGLang 中实现 DeepSeek-R1 W4AFP8 推理：量化、Grouped GEMM 与 DeepEP

中文 | [English](./DeepSeek-R1-W4AFP8_en.md)

- **原文链接**: [SGLang #9598](https://github.com/sgl-project/sglang/pull/9598) · [代码改动](https://github.com/sgl-project/sglang/pull/9598/files) · [AWQ](https://arxiv.org/abs/2306.00978)
- **调研日期**: 2026-12-13

在 SGLang 里给 DeepSeek-R1 接入 DeepEP 的 low_latency 路径时，我需要改一个看似理所当然的计算。前一个专家处理了 3 行激活，下一个专家从第几行开始读？

按专家紧密排好，一行接一行，从 0 数起，答案是 3。换成每个专家预留 4 行的接收缓冲区，答案就变成 4。第一个专家的矩阵乘法仍然只做 3 行。若把这两个数合成一个参数，选 3 会读错地址，选 4 又把填充算进了矩阵乘法。

我在 [#9598](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L280-L396) 把普通专家并行、DeepEP normal 和 low_latency 三条路径接到 `W4AFp8MoEMethod.apply`。下面用这次提交的代码，从一个专家占多少字节，一直追到 GPU 为第二个专家准备的指针。

## 一个路由专家有多大

[DeepSeek-R1 的公开配置](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json)里，隐藏维度 $`K=7168`$，专家中间维度 $`N=2048`$。每个 MoE 层有 256 个路由专家，每个 token 选 8 个。这 8 个只描述单个 token 的选择。一个 batch 中不同 token 选中的专家有重叠，整批要读多少权重，还取决于它们合起来覆盖了多少专家和硬件缓存行为。

单看一个完整的路由专家，Gate 和 Up 各有 $`NK`$ 个权重，Down 有 $`KN`$ 个。合计 44,040,192 个权重。先排除共享专家、通信缓冲区、激活和分配器开销，也先不按卡切分。

| 计算项 | 字节数的算法 | 每个专家 |
| --- | --- | --- |
| FP8 权重本体 | $`3KN`$ | 42 MiB |
| INT4 权重本体 | $`3KN/2`$ | 21 MiB |
| 每 128 个权重一个 BF16 scale | $`2(3KN/128)`$ | 0.65625 MiB |

最后一行按这个版本[分组大小和权重布局](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L35-L100)计算。INT4 加上这部分 scale 是 21.65625 MiB。说“减半”时，精确减半的是表里前两行的裸数据。若要逐字节比较两个 checkpoint，还得把 FP8 一侧的 scale 和两边的其他元数据都算上。

## 校准时选缩放，加载时排布缩放因子

这次我用 AWQ 做训练后量化，将 MoE 专家权重压到 INT4，专家 GEMM 的激活输入用 FP8。普通线性层走单独的分支，配置里跳过的层可以保留未量化实现。单凭 W4AFP8 这个名字算全模型大小，很容易低估显存。

以输入 $`X`$、按输出通道逐行存储的权重 $`W`$ 为例。取正对角矩阵 $`D`$，把输入通道上的缩放挪到权重里。忽略舍入误差时有

```math
XW^\top=(XD^{-1})(WD)^\top.
```

一旦把 $`WD`$ 换成分组量化后再还原的近似值，等式就有了误差。某一输入通道的权重误差会被该通道的激活放大，这正是 [AWQ](https://arxiv.org/abs/2306.00978) 利用校准激活统计寻找缩放的原因。放大某一列也可能拉大它所在组的量化步长，牺牲同组其他权重的精度。只看权重幅度，很难判断这个交换是否值得。

到推理端，代码里还会遇到两种 scale。上式的 $`D`$ 用来解释校准时的通道变换。内核另外要知道每组 INT4 权重的还原比例，以及每次 GEMM 的 FP8 激活缩放。沿着 [加载代码](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L124-L190) 看最清楚。

令本地专家数为 E，暂用 O、I 表示一层投影的输出和输入宽度。两个 INT4 值装进一个字节，所以 `torch.int8` 容器的形状是 `[E, O, I/2]`。Gate 和 Up 合在一起，O 为 2N，I 为 K。换到 Down，O 为 K，I 为 N。

[加载后的处理](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L236-L278)把权重 scale 转成 BF16，再把相邻四组交错排列。以 Gate/Up 的一个输出通道为例，7168 个输入对应 56 个 scale，排成 14 组，每组 4 个。

```text
[E, O, I/128]
     reshape -> [E, O, I/512, 4]
     permute -> [E, I/512, O, 4]
     flatten -> [E, I/512, 4O]
```

所以在 CUDA 代码里看到 512，仍然是每 128 个权重一个 scale。这次变换保留了元素总数，改变了连续访问的顺序。激活这边则分别对 Gate/Up 和 Down 已加载的输入 scale 取最大值，每次投影各用一个标量。

## 三条执行路径在哪里分开

专家并行把 token 发到持有相应专家的设备。设备收到激活后，分组 GEMM 要知道每个专家从哪里读、算多少行、输出往哪里写。[这段分支](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L123-L228)能看到三种准备方式。

| 路径 | 送入 GEMM 的激活 | 如何定位专家 |
| --- | --- | --- |
| EP MoE | 二维 | 按本地路由重排，读取专家偏移量 |
| DeepEP normal | 二维 | 重排接收结果，按专家连续放置 |
| DeepEP low_latency | 三维 | 按专家槽位寻址，另传有效行数 |

回到开头那两个专家。下面的点表示填充。把紧密布局的地址算法直接搬到第二行，B 读到的第一个值就是那个点。

```text
row       0   1   2   3   4   5   6   7
packed   A0  A1  A2  B0
slotted  A0  A1  A2   .  B0   .   .   .
```

记专家 $`i`$ 的有效行数为 $`m_i`$，三维张量里每位专家的容量为 $`M`$。对行宽为 $`K`$ 的连续输入，以下偏移以元素计，从第 0 个专家开始。

```math
\begin{aligned}
\mathrm{packed}(i)&=K\sum_{j< i}m_j,\\
\mathrm{slotted}(i)&=K\,iM.
\end{aligned}
```

[CUDA 分组地址计算](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/sgl-kernel/csrc/moe/cutlass_moe/w4a8/w4a8_get_group_starts.cuh#L10-L68)在二维路径读 `expert_offsets`，三维路径直接用专家编号和张量尺寸算地址。输出也要换成对应的行宽。权重地址倒是一样，每个专家都占一整块压好的权重，和这次收到多少 token 无关。

## 两次 GEMM，哪个维度跟着路由走？

有个读代码时容易跟丢的变量。low_latency 调用方把 [masked_m 传进来](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/quantization/w4afp8.py#L365-L396)，到了公共函数，这个位置的形参却叫 `local_topk_ids`。顺着它再往下走，[Triton 辅助算子](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/ep_moe/kernels.py#L1368-L1402)按专家编号取出一个有效行数，写进两份 `problem_sizes` 的第二列。

| 投影 | 从激活一侧看的矩阵乘法 | 内核收到的三元组 |
| --- | --- | --- |
| Gate / Up | $`(m_i,K)(K,2N)`$ | $`(2N,m_i,K)`$ |
| Down | $`(m_i,N)(N,K)`$ | $`(K,m_i,N)`$ |

第一列放输出宽度，是因为[这里的 CUTLASS 接口](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/sgl-kernel/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cuh#L181-L200)按 N、M、K 的顺序接收问题尺寸。[两次矩阵乘法之间](https://github.com/sgl-project/sglang/blob/2da3b2ada0f002dc4f940c233aea560c4b29a21d/python/sglang/srt/layers/moe/cutlass_w4a8_moe.py#L230-L267)，`silu_and_mul` 把 2N 宽的结果合成 N 宽，再用第二个激活 scale 量化到 FP8，交给 Down。有效行数沿用，输入宽度和权重布局都变了。

这也是为什么我会专门检查第一位专家恰好收到 0 行、第二位收到 1 行的情形。紧密布局里第二位从第 0 行开始，固定槽位里仍然从第 M 行开始。若测试总让每位专家填满槽位，两套地址公式完全相等，写错了也测不出来。

## 单机 H20 上的 40%

在我做的 DeepSeek-R1 单机 H20 对比中，W4AFP8 相对 FP8 的解码吞吐提高约 40%，专家权重显存占用降低约 50%。[PR 里的三套启动命令](https://github.com/sgl-project/sglang/pull/9598)提供了复查各条代码路径的入口。它们的服务参数并不相同。

| PR 示例 | TP | 上下文上限 | 最大运行请求数 | CUDA Graph |
| --- | --- | --- | --- | --- |
| EP MoE | 8 | 8192 | 256 | 最大 batch 256 |
| DeepEP normal | 8 | 4096 | 1024 | 禁用 |
| DeepEP low_latency | 8 | 8192 | 256 | 最大 batch 256 |

请求上限无法告诉我们每步实际合批了多少条序列，上下文上限也给不出输入输出长度分布。PR 中精度回归检查的基线是已有的 [W4AFP8 EP 实现](https://github.com/sgl-project/sglang/pull/7762)。这几条命令不足以复现前面那组相对 FP8 的吞吐数据。

可以反过来算一笔预算。在每步输出 token 数固定的理想模型里，令 $`f`$ 表示原步时中可随专家权重字节数减半的部分，其他时间保持不变。吞吐达到 1.4 倍要求

```math
\frac{1}{1-f+f/2}=1.4
\quad\Longrightarrow\quad f=\frac{4}{7}.
```

4/7 是由假设反推的比例，不能当成 H20 上的性能剖析结果。实际系统里，省下的显存可能让更多请求同时驻留，激活量化、权重解包和跨卡通信也都占时间。若要判断收益究竟来自哪里，我会先固定每步的序列数、长度和路由，比较两次 GEMM 连同量化与重排的耗时，再放开并发上限看整机吞吐。前一个实验能看出同一批工作省了多少时间，后一个才能看到多装进来的请求值多少。

本文讨论的 #9598 已关闭，其他开发者提交的 [normal 路径](https://github.com/sgl-project/sglang/pull/8247#issuecomment-3258884128)和 [low_latency 路径](https://github.com/sgl-project/sglang/pull/8464#issuecomment-3258885234)合入了主线，两处讨论都记录了对部分改动的借鉴。本文源码链接固定在我提交的版本，方便逐行核对。
