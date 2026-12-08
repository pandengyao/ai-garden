# FlashAttention-3：借助异步与低精度实现快速且精确的注意力

中文 | [English](./FlashAttention-3-Fast-and-Accurate-Attention_en.md)

- **原文链接**: [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608v2)
- **论文**: [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)
- **发布日期**: 2024-07-11
- **译注**: “主要结论”是为本笔记写的摘要，不属于原文，数字均取自论文；“全文翻译”是 arXiv v2 版的非官方全文中译，含正文、附录、全部图表、算法和参考文献。原文以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可发布，本译文沿用同一许可，格式上的改动列在“全文翻译”一节的开头。英文版的“主要结论”译自中文摘要，其余是原文转成的 Markdown。

## 主要结论

- **问题**：FlashAttention-2 在 H100 上只用到约 35% 的算力，而优化过的 GEMM kernel 能到 80–90%。原因之一是它按同步模型设计，没有利用 Hopper 上异步的 Tensor Core 和 TMA，也没有用 FP8。
- **生产者–消费者 warp 特化**：CTA 里的 warp 分成两类，生产者 warpgroup 只发 TMA 加载，消费者 warpgroup 只做 WGMMA 和 softmax，中间用环形 SMEM 缓冲区同步，并用 `setmaxnreg` 把寄存器让给消费者。
- **乒乓调度**：H100 SXM5 的 FP16 矩阵乘法算力是 989 TFLOPS，指数等特殊函数只有 3.9 TFLOPS。头维度 128 时指数运算的耗时可达矩阵乘法的 50%，所以让两个 warpgroup 轮流做 GEMM 和 softmax，用 `bar.sync` 控制先后。头维度 128、序列长度 8192 的 FP16 前向从 570 TFLOPS 升到 620–640 TFLOPS。
- **warpgroup 内的两级流水线**：在寄存器里多存一份 $`\mathbf S_{\mathrm{next}`$，让第 $`j`$ 次迭代的 $`\tilde{\mathbf P}\mathbf V`$ 与第 $`j+1`$ 次迭代的 softmax 重叠，代价是每个线程块多用 $`B_r\times B_c\times 4`$ 字节寄存器。SASS 显示编译器确实把第一个 WGMMA 与 softmax 交错执行了。
- **FP8 的布局问题**：FP8 WGMMA 只接受 k-major 的 SMEM 操作数，而 $`\mathbf V`$ 通常在头维度上连续，所以在 kernel 内用 LDSM/STSM 转置 $`\mathbf V`$ 的分块；FP32 累加器和 FP8 操作数 A 的寄存器布局不同，用字节置换把顺序改成 `{d0 d1 d4 d5 d2 d3 d6 d7}`，并让转置写出相应的行置换。
- **FP8 的精度**：用分块量化（每个 $`B_r\times d`$ 或 $`B_c\times d`$ 分块一个缩放因子）和非相干处理（$`\mathbf Q`$、$`\mathbf K`$ 乘随机 ±1 对角矩阵与 Hadamard 矩阵之积）。在含 0.1% 离群值的模拟数据上，FP8 RMSE 为 9.1e-3，逐张量缩放的基线为 2.4e-2，低 2.6 倍；去掉非相干处理后升回 2.4e-2，去掉分块量化是 9.3e-3。
- **速度**：H100 SXM5 上，FP16 前向比 FlashAttention-2 快 1.5–2.0 倍，最高 740 TFLOPs/s（75% 利用率），反向快 1.5–1.75 倍；比标准注意力快 3–16 倍，序列长度 1k 及以上超过 cuDNN。FP8 前向接近 1.2 PFLOPs/s。
- **消融**：batch 4、seqlen 8448、16 头、头维度 128 的非因果 FP16 前向，完整版 661 TFLOPs/s；去掉 GEMM-softmax 流水线为 582，去掉 warp 特化为 570。三级流水线反而更差：编译器没有让第二个 WGMMA 与 softmax 重叠，寄存器压力也迫使分块变小。
- **局限**：长序列下，FP8 版在头维度 64 时领先 cuDNN，头维度 128 和 256 不带因果掩码时持平、带因果掩码时落后；短序列和带因果掩码时不如 cuDNN 的 FP8 kernel，论文把部分原因归于 FP8 版没有持久化 kernel 和负载均衡。论文还没针对 LLM 推理优化，也没研究低精度注意力对大规模训练的影响。FP16 版的数值误差与 FlashAttention-2 相同（RMSE 1.9e-4，标准实现为 3.2e-4）。

## 全文翻译

**格式改动**：原文的各级标题都降了一级，放在本节之下，原文无编号的段落小标题放在上一级标题之下；图 1、2、8 和性能曲线图取自 arXiv HTML 版，曲线图的图例与坐标轴保留英文；图 3、图 4 原为 TikZ 绘制，GitHub 无法显示，这里按原图的格子文字和配色重画为 SVG，并加了“row 0 / row 8”行标签；多子图的图改为两列表格，子图标题放在图片下一行；算法改为“行号 | 操作”两列表格，缩进用空格表示；参考文献按原文保留英文；公式改为 GitHub 支持的写法，省略了单字符的花括号；附录 B.2 的 SASS 代码放进代码块，中文版把其中的注释译成中文；交叉引用改为纯文本，标题末尾的冒号和句号已删去。

**Jay Shah**\*¹，**Ganesh Bikshandi**\*¹，**Ying Zhang**²，**Vijay Thakkar**³ ⁴，**Pradeep Ramani**³，**Tri Dao**⁵ ⁶

¹Colfax Research，²Meta，³NVIDIA，⁴Georgia Tech，⁵Princeton University，⁶Together AI；\*同等贡献。

`{jayhshah,ganesh}@colfax-intl.com, yingz@meta.com, {vithakkar,prraman}@nvidia.com, tri@tridao.me`

### 摘要

注意力是无处不在的 Transformer 架构的核心层，也是大语言模型和长上下文应用的瓶颈。FlashAttention 提出了一种通过尽量减少内存读写来加速 GPU 上注意力计算的方法。然而，它尚未利用新硬件提供的新能力：FlashAttention-2 在 H100 GPU 上的利用率只有 35%。我们提出了三项主要技术来加速 Hopper GPU 上的注意力。前两项利用 Tensor Core 和 TMA 的异步性：(1) 通过 warp 特化（warp-specialization）使整体计算与数据搬运相互重叠；(2) 交错执行分块的矩阵乘法与 softmax 运算。第三项是 (3) 利用硬件对 FP8 低精度的支持，采用分块量化（block quantization）与非相干处理（incoherent processing）。我们证明，我们的方法 FlashAttention-3 在 H100 GPU 上实现了 1.5–2.0× 的加速：FP16 最高可达 740 TFLOPs/s（75% 利用率），FP8 接近 1.2 PFLOPs/s。我们还验证了 FP8 FlashAttention-3 的数值误差比基线 FP8 注意力低 2.6×。

### 1 引言

在 Transformer 架构 [59] 中，注意力机制是主要的计算瓶颈，因为计算查询与键之间自注意力分数的开销随序列长度呈二次方增长。将注意力扩展到更长的上下文，将解锁新的能力（对多份长文档 [24, 50, 43] 以及大型代码库中的文件 [48, 30] 进行建模与推理）、新的模态（高分辨率图像 [11]、音频 [23]、视频 [25]）以及新的应用（带有长历史的用户交互 [53]、长时程的智能体工作流 [62]）。这引发了人们对于在长上下文场景下加速注意力的浓厚兴趣，途径包括近似方法 [27, 14, 56]、软件优化（[45, 17, 29]），乃至替代架构 [42, 55, 22]。

本工作建立在 Dao 等人 [17] 的工作之上：他们开发的精确注意力算法将 GPU 执行模型与硬件特性的知识融入高层设计之中。在 [17] 中，Dao 等人提出了 FlashAttention，这是一种用于并行化注意力的新型分块（tiling）策略，通过把所有注意力运算融合进单个 GPU kernel，消除了对慢速全局内存的中间读写。Dao [15] 将该算法重构为 FlashAttention-2：它还在序列长度维度上进行并行，并在前向传播的内层循环中遍历键矩阵与值矩阵的分块，从而改善了 GPU 上的占用率（occupancy）与工作分配。然而我们观察到，相对于经过优化的矩阵乘法（GEMM）kernel，FlashAttention-2 在较新的 GPU 上利用率依然很低，例如在 Hopper H100 GPU 上仅为 35%，而后者可达 80–90%。部分原因可归结为实现层面的差异，例如在使用 Tensor Core 时没有用 Hopper 专属指令替代 Ampere 指令。ThunderKittens [52] 和 cuDNN 9 [39] 等工作已表明，借助 Hopper 专属指令和基于分块（tile）的抽象，可以加速注意力计算并简化实现。

更根本的原因在于，FlashAttention-2 的算法遵循一种简化的同步模型，在设计中没有显式利用异步与低精度。异步性源于硬件特化，其目的是加速机器学习负载中最重要的运算：执行矩阵乘法的专用硬件单元（Tensor Core）或执行内存加载的专用硬件单元（Tensor Memory Accelerator，即 TMA），与执行逻辑、整数和浮点运算的其余 CUDA core 相互独立。低精度（例如 Hopper 中的 FP8 和 Blackwell 中的 FP4）延续了 FP16（2017 年的 Pascal）与 BF16（2020 年的 Ampere）的趋势，是一种在相同功耗和芯片面积下获得两倍乃至四倍吞吐量的成熟技术。我们在 § 2.2 中回顾 Hopper 在这些方向上提供的能力。技术上的挑战在于重新设计 FlashAttention-2，使其能够利用这些硬件特性：异步要求让矩阵乘法与 softmax 的计算相互重叠，尽管二者之一依赖于另一者的输出；低精度则需要谨慎地减小量化误差，尤其是在 LLM 中存在离群特征（outlier features）[20, 54] 的情况下。

为此，我们提出 FlashAttention-3，它贡献并综合了三个新思想，以进一步提升在较新 GPU 架构上的性能[^1]：

1. **生产者–消费者异步：** 我们定义了一种 warp 特化的软件流水线方案。它把数据的生产者与消费者拆分到不同的 warp 中，从而利用数据搬运与 Tensor Core 的异步执行，增强算法隐藏内存延迟与指令发射延迟的能力。

2. **将 softmax 隐藏在异步分块 GEMM 之下：** 我们将 softmax 中吞吐量相对较低的非 GEMM 运算（如浮点乘加与指数运算）与用于 GEMM 的异步 WGMMA 指令相互重叠。为此，我们改写了 FlashAttention-2 算法，以绕开 softmax 与 GEMM 之间的某些顺序依赖。例如，在我们算法的两级（2-stage）版本中，当 softmax 在分数矩阵的某个分块上执行时，WGMMA 在异步代理（asynchronous proxy）中执行，以计算下一个分块。

3. **硬件加速的低精度 GEMM：** 我们改造了前向传播算法，使 GEMM 能够使用 FP8 Tensor Core，实测 TFLOPs/s 几乎翻倍。这需要弥合 WGMMA 在布局一致性（layout conformance）上的不同要求，即 FP32 累加器分块与 FP8 操作数矩阵分块在内存中的布局假设不同。我们采用分块量化与非相干处理技术，减轻改用 FP8 精度带来的精度损失。

为了从实证上验证我们的方法，我们在 H100 SXM5 GPU 上针对一系列参数对 FlashAttention-3 进行了基准测试，结果表明：(1) FP16 在前向传播中相比 FlashAttention-2 实现了 1.5–2.0× 的加速（最高达 740 TFLOPs/s），在反向传播中实现了 1.5–1.75× 的加速；(2) FP8 接近 1.2 PFLOPs/s；(3) 在长序列下，与 NVIDIA cuDNN 库中最先进的注意力实现相比，FP16 性能更优，FP8 则与之相当[^2]。我们还验证了 FP16 FlashAttention-3 的数值误差与 FlashAttention-2 相同，且优于标准注意力实现，因为中间结果（例如 softmax 的重缩放）保持在 FP32 中。此外，在存在离群特征的情况下，采用分块量化与非相干处理的 FP8 FlashAttention-3 比采用逐张量（per-tensor）量化的标准注意力精确 2.6×。

我们以宽松的许可证开源了 FlashAttention-3[^3]，并计划将其集成到 PyTorch 和 Hugging Face 库中，以惠及尽可能多的研究者与开发者。

### 2 背景：多头注意力与 GPU 特性

#### 2.1 多头注意力

设 $`\mathbf Q,\mathbf K,\mathbf V\in\mathbb R^{N\times d}`$ 为单个注意力头对应的查询、键和值输入序列，其中 $`N`$ 为序列长度，$`d`$ 为头维度（head dimension）。注意力输出 $`\mathbf O`$ 的计算方式为：

```math
\mathbf S=\alpha\mathbf Q\mathbf K^{\top}\in\mathbb R^{N\times N},\quad\mathbf P=\mathrm{softmax}(\mathbf S)\in\mathbb R^{N\times N},\quad\mathbf O=\mathbf P\mathbf V\in\mathbb R^{N\times d},
```

其中 $`\mathrm{softmax}`$ 按行应用，缩放因子通常取 $`\alpha=1/\sqrt{d}`$。实践中，我们会从 $`\mathbf S`$ 中减去 $`\mathrm{rowmax}(\mathbf S)`$，以防止指数函数造成数值不稳定。对于多头注意力（MHA），每个头都有各自的查询、键和值投影，这一计算在多个头和多个批次上并行，以得到完整的输出张量。

现在设 $`\phi`$ 为一个标量损失函数，并用 $`\mathbf d(-)=\partial\phi/\partial(-)`$ 表示梯度。给定输出梯度 $`\mathbf{dO}\in\mathbb R^{N\times d}`$，我们按链式法则计算 $`\mathbf{dQ}`$、$`\mathbf{dK}`$ 和 $`\mathbf{dV}`$：

```math
\begin{aligned}
\mathbf{dV}&=\mathbf P^{\top}\mathbf{dO}\in\mathbb R^{N\times d}\\
\mathbf{dP}&=\mathbf{dO}\mathbf V^{\top}\in\mathbb R^{N\times N}\\
\mathbf{dS}&=\mathrm{dsoftmax}(\mathbf{dP})\in\mathbb R^{N\times N}\\
\mathbf{dQ}&=\alpha\mathbf{dS}\mathbf K\in\mathbb R^{N\times d}\\
\mathbf{dK}&=\alpha\mathbf{dS}^{\top}\mathbf Q\in\mathbb R^{N\times d},
\end{aligned}
```

这里，对于向量 $`s`$ 的函数 $`p=\mathrm{softmax}(s)`$，有 $`\mathbf ds=(\mathrm{diag}(p)-pp^{\top})\mathbf dp`$；我们用 $`\mathrm{dsoftmax}(\mathbf{dP})`$ 表示按行应用该公式。最后，MHA 的反向传播同样在头数和批次上并行。

#### 2.2 GPU 硬件特性与执行模型

我们介绍 GPU 执行模型中与 FlashAttention-3 相关的方面，并以 NVIDIA Hopper 架构作为该模型的具体实例。

##### 内存层次结构

GPU 的内存组织为一个由多个数据存放位置（data locale）构成的层次结构，容量与带宽成反比（表 1）[^4]。全局内存（GMEM），也称 HBM，是所有流式多处理器（SM）都能访问的片外 DRAM。来自 GMEM 的数据会被透明地缓存到片上 L2 缓存中。其次，每个 SM 包含一块小型的片上、由程序员管理、高度分 bank 的缓存，称为共享内存（SMEM）。最后，每个 SM 内还有寄存器文件。

##### 线程层次结构

GPU 的编程模型围绕称为线程（thread）的执行单元的逻辑分组来组织。从最细到最粗，线程层次结构依次包括：线程、warp（32 个线程）、warpgroup（4 个连续的 warp）、线程块（即协作线程阵列，cooperative thread array，CTA）、线程块簇（threadblock cluster，Hopper 中引入）以及网格（grid）。

这两个层次结构紧密关联。同一 CTA 中的线程被协同调度到同一个 SM 上，同一簇中的 CTA 被协同调度到同一个 GPC 上。SMEM 可被一个 CTA 内的所有线程直接寻址，而每个线程至多拥有 256 个私有寄存器（RMEM）。

表 1：NVIDIA Hopper H100 SXM5 GPU 的线程–内存层次结构。

| **硬件层级** | **并行主体** | **数据存放位置** | **容量 @ 带宽** |
| --- | --- | --- | --- |
| 芯片（Chip） | 网格（Grid） | GMEM | 80 GiB @ 3.35 TB/s |
| GPC | 线程块簇（Threadblock Clusters） | L2 | 50 MiB @ 12 TB/s |
| SM | 线程块（CTA） | SMEM | 每 SM 228 KiB，每 GPU 31 TB/s |
| 线程（Thread） | 线程（Thread） | RMEM | 每 SM 256 KiB |

##### 异步与 warp 特化

GPU 是吞吐型处理器，依靠并发与异步来隐藏内存延迟和执行延迟。对于 GMEM 与 SMEM 之间的异步内存拷贝，Hopper 提供了 Tensor Memory Accelerator（TMA）这一专用硬件单元 [38, §7.29]。此外，与 Ampere 等先前架构不同，Hopper 的 Tensor Core 通过 warpgroup 范围的 WGMMA 指令 [40, §9.7.14] 暴露出来，同样是异步的，并且可以直接从共享内存读取输入。

硬件对异步的支持使 warp 特化 kernel 成为可能：CTA 中的 warp 被划分为生产者或消费者角色，各自只发射数据搬运指令或只发射计算指令。一般而言，这能提升编译器生成最优指令调度的能力 [4]。此外，Hopper 支持通过 `setmaxnreg` [40, §9.7.17.1] 在 warpgroup 之间动态重新分配寄存器，从而让执行 MMA 的 warp 获得比只发射 TMA 的 warp（后者只需要一个线程）更大份额的 RMEM。

##### 低精度数值格式

现代 GPU 配备了用于加速低精度计算的专用硬件单元。例如，WGMMA 指令可以使用 Hopper 上的 FP8 Tensor Core，每个 SM 的吞吐量是 FP16 或 BF16 的 2 倍。

然而，要正确调用 FP8 WGMMA，需要理解其操作数的布局约束。给定一个计算 $`A\times B^{\top}`$ 的 GEMM 调用，其中 $`A`$ 为 $`M\times K`$ 矩阵，$`B`$ 为 $`N\times K`$ 矩阵：若操作数 $`A`$ 或 $`B`$ 在外侧的 $`M`$ 或 $`N`$ 维上连续，我们称其为 *mn-major*；若在内侧的 $`K`$ 维上连续，则称为 *k-major*。对于 FP16 WGMMA，位于 SMEM 中的操作数既可以是 mn-major，也可以是 k-major；但对于 FP8 WGMMA，只支持 k-major 格式。此外，在注意力这类需要把背靠背（back-to-back）的 GEMM 融合进单个 kernel 的场景中，FP32 累加器与 FP8 操作数的布局互相冲突，这给调用存在依赖关系的 FP8 WGMMA 造成了障碍。

在注意力的语境下，这些布局限制要求对 FP8 算法的设计做出一定修改，我们将在 § 3.3 中加以描述。

#### 2.3 标准注意力与 Flash Attention

沿用 Dao 等人 [17] 的说法，我们用**标准注意力**（standard attention）指代一种在 GPU 上把中间矩阵 $`\mathbf S`$ 和 $`\mathbf P`$ 物化（materialize）到 HBM 的注意力实现。FlashAttention 的核心思想是利用 softmax 归约的局部版本，避免这些代价高昂的中间读写，并将注意力融合进单个 kernel。局部 softmax 对应算法 1 中消费者主循环的第 18–19 行，以及对 $`\mathbf O`$ 各分块的重缩放。关于这一过程确实能计算出 $`\mathbf O`$ 的简单推导，可参见 [15, §2.3.1]。

### 3 FlashAttention-3：算法

本节介绍 FlashAttention-3 算法。为简单起见，我们聚焦于前向传播，反向传播算法见 § B.1。我们首先说明如何把 warp 特化与环形 SMEM 缓冲区集成到 FlashAttention-2 的基础算法中。接着解释如何利用 WGMMA 的异步性来定义一个相互重叠的 GEMM-softmax 两级流水线。最后描述 FP8 所需的修改，包括布局一致性方面的修改，以及通过分块量化和非相干处理来保证精度的修改。

#### 3.1 通过 warp 特化与乒乓调度实现生产者–消费者异步

##### Warp 特化

与 FlashAttention-2 一样，FlashAttention-3 的前向传播在批大小、头数和查询序列长度上是易并行（embarrassingly parallel）的。因此，只需给出该算法在 CTA 层面的视图即可：它作用于查询矩阵的一个分块 $`\mathbf Q_i`$，计算输出中对应的分块 $`\mathbf O_i`$。为简化描述，我们先给出带有环形 SMEM 缓冲区、但*不*额外包含 GEMM-softmax 重叠的 warp 特化方案。设 $`d`$ 为头维度，$`N`$ 为序列长度，固定查询分块大小 $`B_r`$，将 $`\mathbf Q`$ 划分为 $`T_r=\lceil\frac{N}{B_r}\rceil`$ 个分块 $`\mathbf Q_1,..,\mathbf Q_{T_r}`$。

**算法 1** FlashAttention-3 前向传播（**不含**消费者内部重叠）—— CTA 视图

| 行 | 操作 |
| --- | --- |
| 0 | **要求：** HBM 中的矩阵 $`\mathbf Q_i\in\mathbb R^{B_r\times d}`$ 与 $`\mathbf K,\mathbf V\in\mathbb R^{N\times d}`$；键分块大小 $`B_c`$，$`T_c=\lceil\frac{N}{B_c}\rceil`$。 |
| 1 | 初始化流水线对象，用 $`s`$ 级环形 SMEM 缓冲区管理屏障同步。 |
| 2 | **if** 位于生产者 warpgroup **then** |
| 3 | &emsp;&emsp;释放预先确定数量的寄存器。 |
| 4 | &emsp;&emsp;发射将 $`\mathbf Q_i`$ 从 HBM 加载到共享内存的指令。 |
| 5 | &emsp;&emsp;加载完成后提交（commit），通知消费者 $`\mathbf Q_i`$ 已加载。 |
| 6 | &emsp;&emsp;**for** $`0\leq j<T_c`$ **do** |
| 7 | &emsp;&emsp;&emsp;&emsp;等待缓冲区第 $`(j\,\%\,s)`$ 级被消费完毕。 |
| 8 | &emsp;&emsp;&emsp;&emsp;发射将 $`\mathbf K_j,\mathbf V_j`$ 从 HBM 加载到共享内存中缓冲区第 $`(j\,\%\,s)`$ 级的指令。 |
| 9 | &emsp;&emsp;&emsp;&emsp;加载完成后提交，通知消费者 $`\mathbf K_j,\mathbf V_j`$ 已加载。 |
| 10 | &emsp;&emsp;**end for** |
| 11 | **else** |
| 12 | &emsp;&emsp;根据消费者 warp 的数量，重新分配预先确定数量的寄存器。 |
| 13 | &emsp;&emsp;在片上初始化 $`\mathbf O_i=(0)\in\mathbb R^{B_r\times d}`$ 以及 $`\ell_i,m_i=(0),(-\infty)\in\mathbb R^{B_r}`$。 |
| 14 | &emsp;&emsp;等待 $`\mathbf Q_i`$ 加载到共享内存。 |
| 15 | &emsp;&emsp;**for** $`0\leq j<T_c`$ **do** |
| 16 | &emsp;&emsp;&emsp;&emsp;等待 $`\mathbf K_j`$ 加载到共享内存。 |
| 17 | &emsp;&emsp;&emsp;&emsp;计算 $`\mathbf S_i^{(j)}=\mathbf Q_i\mathbf K_j^T`$（SS-GEMM）。提交并等待。 |
| 18 | &emsp;&emsp;&emsp;&emsp;保存 $`m_i^{\mathrm{old}}=m_i`$，并计算 $`m_i=\mathrm{max}(m_i^{\mathrm{old}},\mathrm{rowmax}(\mathbf S_i^{(j)}))`$。 |
| 19 | &emsp;&emsp;&emsp;&emsp;计算 $`\widetilde{\mathbf P}_i^{(j)}=\mathrm{exp}(\mathbf S_i^{(j)}-m_i)`$ 与 $`\ell_i=\mathrm{exp}(m_i^{\mathrm{old}}-m_i)\ell_i+\mathrm{rowsum}(\widetilde{\mathbf P}_i^{(j)})`$。 |
| 20 | &emsp;&emsp;&emsp;&emsp;等待 $`\mathbf V_j`$ 加载到共享内存。 |
| 21 | &emsp;&emsp;&emsp;&emsp;计算 $`\mathbf O_i=\mathrm{diag}(\mathrm{exp}(m_i^{\mathrm{old}}-m_i))^{-1}\mathbf O_i+\widetilde{\mathbf P}_i^{(j)}\mathbf V_j`$（RS-GEMM）。提交并等待。 |
| 22 | &emsp;&emsp;&emsp;&emsp;将缓冲区第 $`(j\,\%\,s)`$ 级释放给生产者。 |
| 23 | &emsp;&emsp;**end for** |
| 24 | &emsp;&emsp;计算 $`\mathbf O_i=\mathrm{diag}(\ell_i)^{-1}\mathbf O_i`$ 与 $`L_i=m_i+\log(\ell_i)`$。 |
| 25 | &emsp;&emsp;将 $`\mathbf O_i`$ 和 $`L_i`$ 作为 $`\mathbf O`$ 和 $`L`$ 的第 $`i`$ 个分块写回 HBM。 |
| 26 | **end if** |

在 Hopper 上实现算法 1 时，我们使用 `setmaxnreg` 进行寄存器的（释放/重新）分配，使用 TMA 加载 $`\mathbf Q_i`$ 和 $`\{\mathbf K_j,\mathbf V_j\}_{0\leq j<T_c}`$，并使用 WGMMA 执行消费者主循环中的 GEMM，其中前缀 SS 或 RS 表示第一个操作数来自共享内存还是寄存器文件。在理解算法 1 的执行流程时请注意：由于异步性，发射 TMA 加载不会因等待其他加载完成而停顿。此外，在生产者主循环中，前 $`s`$ 次迭代在填充缓冲区，因此不会发出任何等待。

##### 乒乓调度

WGMMA 与 TMA 的异步特性，加上 warp 特化，使我们有机会把一个 warpgroup 的 softmax 计算与另一个 warpgroup 的 GEMM 相互重叠。动机如下：在现代硬件加速器上，非矩阵乘法运算的吞吐量远低于矩阵乘法运算。例如，H100 SXM5 GPU 的 FP16 矩阵乘法算力为 989 TFLOPS，而指数等特殊函数（softmax 所必需）的算力只有 3.9 TFLOPS[^5]。对于头维度为 128 的 FP16 注意力前向传播，矩阵乘法的 FLOPS 是指数运算的 512 倍，但指数运算的吞吐量低 256 倍，因此指数运算可能占用相当于矩阵乘法 50% 的周期。FP8 的情况更糟：矩阵乘法吞吐量翻倍，而指数运算吞吐量保持不变。

由于指数运算由单独的硬件单元（多功能单元，multi-function unit）执行，理想情况下我们希望在 Tensor Core 执行矩阵乘法的同时调度指数计算。为此，我们使用同步屏障（`bar.sync` 指令），强制 warpgroup 1 的 GEMM（本次迭代的 GEMM1 —— $`\mathbf P\mathbf V`$，以及下一次迭代的 GEMM0 —— $`\mathbf Q\mathbf K^{\top}`$）先于 warpgroup 2 的 GEMM 被调度。这样，warpgroup 1 的 softmax 将在 warpgroup 2 执行其 GEMM 时被调度。随后两者角色互换，由 warpgroup 2 执行 softmax，warpgroup 1 执行 GEMM（因此称为“乒乓”调度）。图 1 展示了这一过程。尽管实践中的乒乓调度并不像图中描绘的那样整齐，但我们普遍发现它能提升性能（例如，对于头维度 128、序列长度 8192 的 FP16 前向传播，性能从 570 TFLOPS 提升到 620–640 TFLOPS）。

![图 1](./img/FlashAttention-3-fig01-pingpong-scheduling.png)

*图 1：两个 warpgroup 的乒乓调度，用于重叠 softmax 与 GEMM：一个 warpgroup 的 softmax 应当在另一个 warpgroup 的 GEMM 运行时被调度。相同颜色表示同一次迭代。*

##### 注意力变体

对于多查询注意力（multi-query attention）[51] 和分组查询注意力（grouped query attention）[3]，我们沿用 FlashAttention-2 的做法，调整张量索引，以避免在 HBM 中复制 $`\mathbf K`$ 和 $`\mathbf V`$。

#### 3.2 warpgroup 内部 GEMM 与 softmax 的重叠

即使在同一个 warpgroup 内部，我们也可以让 softmax 中的部分指令与 GEMM 中的部分指令相互重叠。我们介绍一种实现这一点的技术。

在注意力算法中，内层循环（主循环）中的运算存在顺序依赖，阻碍了单次迭代内的并行。例如，（局部）softmax（第 18 至 19 行）依赖于第一个 GEMM 的输出 $`\mathbf S_i^{(j)}`$，而第二个 GEMM 又以 softmax 的结果 $`\widetilde{\mathbf P}_i^{(j)}`$ 作为操作数。事实上，算法 1 第 17 行和第 21 行的等待语句使 softmax 与 GEMM 的执行串行化。不过，我们可以借助寄存器中的额外缓冲区跨迭代进行流水线化，从而打破这些依赖。沿着这一思路，我们提出如下两级[^6] GEMM-softmax 流水线算法：

![图 2](./img/FlashAttention-3-fig02-2-stage-pipelining.png)

*图 2：两级 WGMMA-softmax 流水线。*

**算法 2** FlashAttention-3 消费者 warpgroup 前向传播

| 行 | 操作 |
| --- | --- |
| 0 | **要求：** HBM 中的矩阵 $`\mathbf Q_i\in\mathbb R^{B_r\times d}`$ 与 $`\mathbf K,\mathbf V\in\mathbb R^{N\times d}`$；键分块大小 $`B_c`$，$`T_c=\lceil\frac{N}{B_c}\rceil`$。 |
| 1 | 根据消费者 warp 的数量，重新分配预先确定数量的寄存器。 |
| 2 | 在片上初始化 $`\mathbf O_i=(0)\in\mathbb R^{B_r\times d}`$ 以及 $`\ell_i,m_i=(0),(-\infty)\in\mathbb R^{B_r}`$。 |
| 3 | 等待 $`\mathbf Q_i`$ 和 $`\mathbf K_0`$ 加载到共享内存。 |
| 4 | 使用 WGMMA 计算 $`\mathbf S_{\mathrm{cur}}=\mathbf Q_i\mathbf K_0^T`$。提交并等待。 |
| 5 | 释放 $`\mathbf K`$ 缓冲区的第 $`0`$ 级。 |
| 6 | 基于 $`\mathbf S_{\mathrm{cur}}`$ 计算 $`m_i`$、$`\tilde{\mathbf P}_{\mathrm{cur}}`$ 和 $`\ell_i`$，并对 $`\mathbf O_i`$ 重缩放。 |
| 7 | **for** $`1\leq j<T_c-1`$ **do** |
| 8 | &emsp;&emsp;等待 $`\mathbf K_j`$ 加载到共享内存。 |
| 9 | &emsp;&emsp;使用 WGMMA 计算 $`\mathbf S_{\mathrm{next}}=\mathbf Q_i\mathbf K_j^T`$。提交但不等待。 |
| 10 | &emsp;&emsp;等待 $`\mathbf V_{j-1}`$ 加载到共享内存。 |
| 11 | &emsp;&emsp;使用 WGMMA 计算 $`\mathbf O_i=\mathbf O_i+\tilde{\mathbf P}_{\mathrm{cur}}\mathbf V_{j-1}`$。提交但不等待。 |
| 12 | &emsp;&emsp;等待 WGMMA $`\mathbf Q_i\mathbf K_j^T`$ 完成。 |
| 13 | &emsp;&emsp;基于 $`\mathbf S_{\mathrm{next}}`$ 计算 $`m_i`$、$`\tilde{\mathbf P}_{\mathrm{next}}`$ 和 $`\ell_i`$。 |
| 14 | &emsp;&emsp;等待 WGMMA $`\tilde{\mathbf P}_{\mathrm{cur}}\mathbf V_{j-1}`$ 完成，然后对 $`\mathbf O_i`$ 重缩放。 |
| 15 | &emsp;&emsp;分别释放 $`\mathbf K`$ 缓冲区的第 $`(j\,\%\,s)`$ 级与 $`\mathbf V`$ 缓冲区的第 $`(j-1\,\%\,s)`$ 级。 |
| 16 | &emsp;&emsp;将 $`\mathbf S_{\mathrm{next}}`$ 复制到 $`\mathbf S_{\mathrm{cur}}`$。 |
| 17 | **end for** |
| 18 | 等待 $`\mathbf V_{T_c-1}`$ 加载到共享内存。 |
| 19 | 使用 WGMMA 计算 $`\mathbf O_i=\mathbf O_i+\tilde{\mathbf P}_{\mathrm{last}}\mathbf V_{T_c-1}`$。提交并等待。 |
| 20 | 收尾（Epilogue）：基于 $`m_i`$ 对 $`\mathbf O_i`$ 重缩放。基于 $`m_i`$ 和 $`\ell_i`$ 计算 $`L_i`$。将 $`\mathbf O_i`$ 和 $`L_i`$ 作为 $`\mathbf O`$ 和 $`L`$ 的第 $`i`$ 个分块写回 HBM。 |

算法 2 用于替换算法 1 中的消费者路径，二者共同构成 FP16 精度下完整的 FlashAttention-3 算法。在高层次上，我们用 WGMMA 作为异步 GEMM 的代称。在主循环（第 8 至 16 行）中，第 $`j`$ 次迭代的第二个 WGMMA 运算（第 11 行）与第 $`j+1`$ 次迭代的 softmax 运算（第 13 行）相互重叠。

尽管上述流水线结构在理论上能带来性能提升，但仍有若干实际问题需要考虑：

##### 编译器重排

伪代码表示的是理想化的执行顺序，但编译器（NVCC）常常会为了优化而重排指令。这可能打乱精心设计的 WGMMA 与非 WGMMA 运算的流水线次序，从而可能导致意外行为或削弱性能收益。对 SASS 代码的分析表明，编译器确实如预期那样生成了相互重叠的代码（B.2 节）。

##### 寄存器压力

为保持最佳性能，应尽量减少寄存器溢出（register spilling）。然而，两级流水线需要额外的寄存器来存放中间结果并维护各级之间的上下文。具体而言，寄存器中必须额外保存一个 $`\mathbf S_{\mathrm{next}}`$，导致每个线程块额外使用 $`B_r\times B_c\times\text{sizeof}(\text{float})`$ 大小的寄存器。这种增加的寄存器需求可能与使用更大的分块大小（另一种常见优化，同样消耗大量寄存器）相冲突。实践中，应根据性能剖析（profiling）结果进行权衡。

##### 三级流水线

在上述两级算法的基础上，我们提出一种三级变体，进一步让第二个 WGMMA 与 softmax 相互重叠。尽管这种方法有望带来更高的 Tensor Core 利用率，但由于流水线多了一级，它需要更多寄存器，使得分块大小与流水线深度之间的权衡更难把握。三级算法的详细描述及其评估结果见 § B.3。

#### 3.3 FP8 低精度

![图 3](./img/FlashAttention-3-fig03-fp32-accumulator-layout.svg)

*图 3：FP32 累加器寄存器的 WGMMA 布局 —— 第 0 行与第 8 行，线程 0–3，元素 0–7。*

![图 4](./img/FlashAttention-3-fig04-fp8-operand-a-layout.svg)

*图 4：FP8 操作数 A 寄存器的 WGMMA 布局 —— 第 0 行与第 8 行，线程 0–3，元素 0–7。*

**效率：布局变换。** 以 FP8 精度计算 FlashAttention-3 的前向传播，在布局一致性方面会带来 FP16 中不曾遇到的额外挑战。

首先，我们注意到输入张量 $`\mathbf Q`$、$`\mathbf K`$ 和 $`\mathbf V`$ 通常在头维度上连续；而为了满足 FP8 WGMMA 对第二个 GEMM 的 k-major 约束，我们需要 $`\mathbf V`$（更准确地说，是加载到 SMEM 中的 $`\mathbf V`$ 分块）在序列长度维度上连续。由于 TMA 加载本身无法改变连续维度，我们只能 (1) 作为预处理步骤，在 GMEM 中对 $`\mathbf V`$ 转置；或者 (2) 在将 $`\mathbf V`$ 的分块加载到 SMEM 之后，在 kernel 内对其转置。要实现选项 (1)，可以 (1a) 将转置融合到前一步骤（例如旋转位置编码，rotary embedding）的收尾阶段，或者 (1b) 调用一个独立的预处理转置 kernel[^7] 来交换序列长度维与头维度的步长（stride）。然而，(1a) 难以集成进标准库，而 (1b) 在推理这类受内存带宽限制的场景下过于浪费。

因此，对于 FP8 FlashAttention-3，我们选择选项 (2)。对于 kernel 内转置，我们利用 LDSM（`ldmatrix`）和 STSM（`stmatrix`）指令：它们由一个 warp 的线程协同完成，以 128 字节为粒度将 SMEM 加载到 RMEM，或将 RMEM 存储到 SMEM[^8]。LDSM/STSM 指令既节省寄存器，使我们可以在生产者 warpgroup 中执行它们，又能在内存拷贝时完成布局转置。此外，从第一次迭代之后开始，我们可以安排下一个 $`\mathbf V`$ 分块的转置在涉及前一个 $`\mathbf V`$ 分块和当前 $`\mathbf K`$ 分块的两个 WGMMA 执行期间进行，从而将其隐藏。

其次，我们观察到，与 FP16 不同，FP8 WGMMA 的 FP32 累加器的内存布局，与其操作数 A 放在寄存器中时所要求的布局不同。我们在图 3 和图 4 中描绘了这两种布局的片段，其中各元素按所列顺序存放在每个线程的寄存器中。借助字节置换（byte permute）指令，我们可以把第一个 WGMMA 的累加器变换为适合第二个 WGMMA 的格式，并与 kernel 内转置产生的 $`\mathbf V`$ 分块布局相兼容。具体来说，参照图 3，我们将顺序改为

`{d0 d1 d4 d5 d2 d3 d6 d7}`,

并且这一寄存器置换会在每 8 个字节上重复。就 $`\mathbf P`$ 分块的逻辑形状而言，这一操作会置换其列（例如，列 $`0189`$ 现在成为前四列）。为了让 WGMMA 计算出正确的输出分块，我们可以相应地安排 kernel 内转置写出 $`\mathbf V`$ 分块的一个匹配的行置换[^9]。

**精度：分块量化与非相干处理。** FP8（e4m3）格式只用 3 位存储尾数、4 位存储指数，因此数值误差高于 FP16/BF16。此外，大模型中通常存在离群值 [20, 54]，其幅值远大于其他大多数数值，使量化变得困难。通常的做法是逐张量缩放（per-tensor scaling）[37]，即每个张量只保存一个标量（例如 $`\mathbf Q`$、$`\mathbf K`$、$`\mathbf V`$ 各一个）。为了降低 FP8 注意力的数值误差，我们采用了两项技术：

1. **分块量化**：我们为每个分块保存一个标量，即把 $`\mathbf Q`$、$`\mathbf K`$、$`\mathbf V`$ 各自划分为大小为 $`B_r\times d`$ 或 $`B_c\times d`$ 的分块并分别量化。这种量化可以融合到注意力之前紧邻的某个运算（例如旋转位置编码）中，不会带来额外的减速（因为旋转位置编码受内存带宽限制）。由于 FlashAttention-3 算法天然以分块为单位运算，我们可以对 $`\mathbf S`$ 的每个分块进行缩放来抵消这种分块量化的影响，且不增加计算开销。

2. **非相干处理**：为了抹平离群值，我们在量化为 FP8 之前，先将 $`\mathbf Q`$ 和 $`\mathbf K`$ 乘以一个随机正交矩阵 $`\mathbf M`$。由于 $`\mathbf M`$ 是正交矩阵，$`\mathbf M\mathbf M^{\top}=I`$，因此 $`(\mathbf Q\mathbf M)(\mathbf K\mathbf M)^{\top}=\mathbf Q\mathbf K^{\top}`$，即把 $`\mathbf Q`$ 和 $`\mathbf K`$ 同时乘以 $`\mathbf M`$ 不会改变注意力输出。由于 $`\mathbf Q\mathbf M`$ 或 $`\mathbf K\mathbf M`$ 的每个元素都是 $`\mathbf Q`$ 或 $`\mathbf K`$ 中元素的随机加和，这起到了“摊开”离群值的作用，从而降低量化误差。实践中，我们沿用 Chee 等人 [9] 和 Tseng 等人 [58] 的做法，将 $`\mathbf M`$ 取为若干由 $`\pm 1`$ 构成的随机对角矩阵与一个 Hadamard 矩阵的乘积，其乘法可以在 $`O(d\log d)`$ 而非 $`O(d^2)`$ 时间内完成，并且同样可以融合到旋转位置编码中，不带来额外的计算开销。

我们在 § 4.3 中验证了这两项技术可将数值误差最多降低 2.6×。

### 4 实证验证

我们使用 CUTLASS [57] 提供的原语（例如 WGMMA 和 TMA 抽象）实现 FlashAttention-3，并评估其效率与精度。

- **注意力基准测试。** 我们测量 FlashAttention-3 在不同序列长度下的运行时间，并与 PyTorch 中的标准实现、FlashAttention-2、Triton 版 FlashAttention-2（使用了 H100 专属指令），以及 cuDNN 中针对 H100 GPU 优化的厂商版 FlashAttention-2 实现进行比较。我们确认，FlashAttention-3 比 FlashAttention-2 最多快 2.0×，比 Triton 版 FlashAttention-2 快 1.5×。FlashAttention-3 最高达到 740 TFLOPs/s，即 H100 GPU 理论最大 TFLOPs/s 的 75%。

- **消融研究。** 我们确认，warp 特化与 GEMM-softmax 流水线这两项算法改进都对 FlashAttention-3 的加速有所贡献。

- **FP8 注意力的精度。** 我们验证了分块量化与非相干处理可将 FP8 FlashAttention-3 的数值误差降低 2.6×。

#### 4.1 注意力基准测试

我们在 H100 80GB SXM5 GPU 上，针对 FP16 输入、不同设置（不带/带因果掩码，头维度 64 或 128）测量了不同注意力方法的运行时间。结果见图 5 与图 6：FlashAttention-3 在前向传播中比 FlashAttention-2 快约 1.5–2.0×，在反向传播中快 1.5–1.75×。与标准注意力实现相比，FlashAttention-3 最多可快 3–16×。对于中等及长序列（1k 及以上），FlashAttention-3 甚至超过了针对 H100 GPU 优化的厂商库（cuDNN，闭源）的速度。

##### 基准测试设置

我们将序列长度依次设为 512、1k、…、16k，并设置批大小使 token 总数为 16k。隐藏维度设为 2048，头维度设为 64、128 或 256（即分别为 32 个头、16 个头或 8 个头）。前向传播的 FLOPs 按下式计算：

```math
4\cdot\text{seqlen}^2\cdot\text{head dimension}\cdot\text{number of heads}.
```

对于因果掩码，我们将该数值除以 2，因为大约只有一半的元素需要计算。反向传播的 FLOPs 取前向传播 FLOPs 的 2.5 倍（由于重计算，前向传播中有 2 次矩阵乘法，反向传播中有 5 次）。

| ![(a) 前向，不带因果掩码，头维度 64](./img/FlashAttention-3-fp16-fwd-hdim64.svg) | ![(b) 前向，带因果掩码，头维度 64](./img/FlashAttention-3-fp16-fwd-causal-hdim64.svg) |
| --- | --- |
| (a) 前向，不带因果掩码，头维度 64 | (b) 前向，带因果掩码，头维度 64 |
| ![(c) 前向，不带因果掩码，头维度 128](./img/FlashAttention-3-fp16-fwd-hdim128.svg) | ![(d) 前向，带因果掩码，头维度 128](./img/FlashAttention-3-fp16-fwd-causal-hdim128.svg) |
| (c) 前向，不带因果掩码，头维度 128 | (d) 前向，带因果掩码，头维度 128 |
| ![(e) 前向，不带因果掩码，头维度 256](./img/FlashAttention-3-fp16-fwd-hdim256.svg) | ![(f) 前向，带因果掩码，头维度 256](./img/FlashAttention-3-fp16-fwd-causal-hdim256.svg) |
| (e) 前向，不带因果掩码，头维度 256 | (f) 前向，带因果掩码，头维度 256 |

*图 5：H100 GPU 上的注意力前向速度（FP16/BF16）。*

| ![(a) 反向，不带因果掩码，头维度 64](./img/FlashAttention-3-fp16-bwd-hdim64.svg) | ![(b) 反向，不带因果掩码，头维度 128](./img/FlashAttention-3-fp16-bwd-hdim128.svg) |
| --- | --- |
| (a) 反向，不带因果掩码，头维度 64 | (b) 反向，不带因果掩码，头维度 128 |

*图 6：H100 GPU 上的注意力反向速度（FP16/BF16）。*

我们还在类似设置下测量了 FP8 前向传播的运行时间。头维度 256 的结果见图 7，完整结果见 § C.2。

| ![(a) 前向，不带因果掩码，头维度 256](./img/FlashAttention-3-fp8-fwd-hdim256.svg) | ![(b) 前向，带因果掩码，头维度 256](./img/FlashAttention-3-fp8-fwd-causal-hdim256.svg) |
| --- | --- |
| (a) 前向，不带因果掩码，头维度 256 | (b) 前向，带因果掩码，头维度 256 |

*图 7：H100 GPU 上的注意力前向速度（FP8）。*

#### 4.2 消融研究：两级流水线实验

我们针对非因果的 FP16 FlashAttention-3，在固定参数 $`\{\text{batch},\text{seqlen},\text{nheads},\text{hdim}\}=\{4,8448,16,128\}`$ 下，对两级 WGMMA-softmax 流水线和 warp 特化分别进行了消融。表 2 的结果证实，我们的算法改进（借助 warp 特化实现的异步，以及 GEMM 与 softmax 之间的重叠）带来了显著加速，从 570 TFLOPs 提升到 661 TFLOPs。

表 2：流水线消融测量结果。

| **配置** | **时间** | **TFLOPs/s** |
| --- | --- | --- |
| FlashAttention-3 | 3.538 ms | 661 |
| 无 GEMM-Softmax 流水线，有 warp 特化 | 4.021 ms | 582 |
| 有 GEMM-Softmax 流水线，无 warp 特化 | 4.105 ms | 570 |

#### 4.3 数值误差验证

由于人们一直关注 FlashAttention 的数值误差 [21]，我们以 FP64 参考实现为基准，比较了 FlashAttention-2、FlashAttention-3 和标准注意力实现。为了模拟 LLM 中的离群特征和激活 [20, 54]，我们按如下分布生成 $`\mathbf Q,\mathbf K,\mathbf V`$ 的元素：

```math
\mathcal N(0,1)+\mathcal N(0,100)\cdot\mathrm{Bernoulli}(0.001).
```

也就是说，每个元素都服从均值为 0、标准差为 1 的正态分布，但对于 0.1% 的元素，我们再加上一个独立的、标准差为 10 的正态分布项。随后我们在表 3 中给出均方根误差（RMSE）。在 FP16 下，由于中间结果（softmax）保持在 FP32 中，FlashAttention-2 和 FlashAttention-3 的 RMSE 都比标准实现低 1.7×。FP8 基线注意力采用逐张量缩放，矩阵乘法累加器为 FP32，softmax 中间结果保持在 FP16 中。得益于分块量化和非相干处理，FP8 下的 FlashAttention-3 比该基线精确 2.6×。

表 3：FP16 与 FP8（e4m3）下的数值误差比较。

| 方法 | 基线 FP16 | FlashAttention-2 FP16 | FlashAttention-3 FP16 |
| --- | --- | --- | --- |
| RMSE | 3.2e-4 | **1.9e-4** | **1.9e-4** |

| 方法 | 基线 FP8 | FlashAttention-3 FP8 | 无分块量化 | 无非相干处理 |
| --- | --- | --- | --- | --- |
| RMSE | 2.4e-2 | **9.1e-3** | 9.3e-3 | 2.4e-2 |

### 5 讨论、局限与结论

通过 FlashAttention-3，我们证明了新的编程技术与硬件特性（如异步与低精度）能够对注意力的效率与精度产生巨大影响。与 FlashAttention-2 相比，我们能将注意力加速 1.5–2.0×；与标准的逐张量量化相比，我们能将 FP8 数值误差降低 2.6×。我们希望在未来解决本工作的若干局限，包括：针对 LLM 推理进行优化；将持久化 kernel（persistent kernel）设计集成到 FP8 kernel 中[^10]；以及理解低精度注意力在大规模训练中的影响。尽管本工作聚焦于 Hopper GPU，我们预计这里发展的技术同样适用于其他硬件加速器。我们希望，像注意力这样更快、更精确的原语，能够为长上下文任务解锁新的应用。

### 致谢

我们感谢 NVIDIA CUTLASS 团队（尤其是 Haicheng Wu、Aniket Shivam 和 Cris Cecka）帮助我们理解 Hopper 的编程模型，也感谢他们的库为 FlashAttention-3 的实现提供了简洁而强大的构建模块。我们感谢 cuDNN 团队提出了 FP8 kernel 内转置的思路。重叠 GEMM 与 softmax 的想法源于与 Christopher Ré、Benjamin Spector、Aniket Shivam 和 Markus Hoehnerbach 富有洞见的交流。乒乓调度改编自 CUTLASS 中 warp 特化的乒乓 GEMM 实现。我们感谢 Driss Guessous 将 FlashAttention 集成到 PyTorch 中。FlashAttention-3 受益于与 Horace He 关于不同注意力变体、与 Hao Liu 和 Phil Wang 关于分布式注意力、以及与 Daniel Haziza 和 Chris De Sa 关于量化的有益讨论。我们感谢 Meta、Together AI 以及 Princeton Language and Intelligence（PLI）提供的算力支持。

### 参考文献

- [1] Ahmad Abdelfattah, Azzam Haidar, Stanimire Tomov, and Jack Dongarra. Performance, design, and autotuning of batched gemm for gpus. pages 21–38, 06 2016. ISBN 978-3-319-41320-4. doi: 10.1007/978-3-319-41321-1_2.
- [2] AI21. Introducing jamba: Ai21’s groundbreaking ssm-transformer model. *AI21 blog*, 2024.
- [3] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. *arXiv preprint arXiv:2305.13245*, 2023.
- [4] Michael Bauer, Henry Cook, and Brucek Khailany. CudaDMA: Optimizing GPU Memory Bandwidth via Warp Specialization. In *Proceedings of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis*, SC ’11, New York, NY, USA, 2011. Association for Computing Machinery. ISBN 9781450307710. doi: 10.1145/2063384.2063400. URL <https://doi.org/10.1145/2063384.2063400>.
- [5] Maximilian Beck, Korbinian Pöppel, Markus Spanring, Andreas Auer, Oleksandra Prudnikova, Michael Kopp, Günter Klambauer, Johannes Brandstetter, and Sepp Hochreiter. xlstm: Extended long short-term memory. *arXiv preprint arXiv:2405.04517*, 2024.
- [6] Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer. *arXiv preprint arXiv:2004.05150*, 2020.
- [7] Ganesh Bikshandi and Jay Shah. Delivering 1 PFLOP/s of Performance with FP8 FlashAttention-2, 2024. URL <https://research.colfax-intl.com/adding-fp8-to-flashattention/>.
- [8] William Brandon, Aniruddha Nrusimha, Kevin Qian, Zachary Ankner, Tian Jin, Zhiye Song, and Jonathan Ragan-Kelley. Striped attention: Faster ring attention for causal transformers. *arXiv preprint arXiv:2311.09431*, 2023.
- [9] Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, and Christopher M De Sa. Quip: 2-bit quantization of large language models with guarantees. *Advances in Neural Information Processing Systems*, 36, 2024.
- [10] Beidi Chen, Tri Dao, Eric Winsor, Zhao Song, Atri Rudra, and Christopher Ré. Scatterbrain: Unifying sparse and low-rank attention. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2021.
- [11] Richard J Chen, Chengkuan Chen, Yicong Li, Tiffany Y Chen, Andrew D Trister, Rahul G Krishnan, and Faisal Mahmood. Scaling vision transformers to gigapixel images via hierarchical self-supervised learning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 16144–16155, 2022.
- [12] Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences with sparse transformers. *arXiv preprint arXiv:1904.10509*, 2019.
- [13] Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, et al. Rethinking attention with performers. In *The International Conference on Learning Representations (ICLR)*, 2021.
- [14] Krzysztof Marcin Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Quincy Davis, Afroz Mohiuddin, Lukasz Kaiser, et al. Rethinking attention with performers. In *International Conference on Learning Representations (ICLR)*, 2020.
- [15] Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning, 2023. URL <https://arxiv.org/abs/2307.08691>.
- [16] Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms with structured state space duality. In *International Conference on Machine Learning (ICML)*, 2024.
- [17] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems*, 2022.
- [18] Tri Dao, Daniel Y Fu, Khaled K Saab, Armin W Thomas, Atri Rudra, and Christopher Ré. Hungry hungry hippos: Towards language modeling with state space models. In *The International Conference on Learning Representations (ICLR)*, 2023.
- [19] DeepSeek-AI. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. *arXiv preprint arXiv:2405.04434*, 2024.
- [20] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. Llm. int8 (): 8-bit matrix multiplication for transformers at scale. *CoRR abs/2208.07339*, 2022.
- [21] Alicia Golden, Samuel Hsia, Fei Sun, Bilge Acun, Basil Hosmer, Yejin Lee, Zachary DeVito, Jeff Johnson, Gu-Yeon Wei, David Brooks, et al. Is flash attention stable? *arXiv preprint arXiv:2405.02803*, 2024.
- [22] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. 2023.
- [23] Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, Jiahui Yu, Wei Han, Shibo Wang, Zhengdong Zhang, Yonghui Wu, et al. Conformer: Convolution-augmented transformer for speech recognition. *arXiv preprint arXiv:2005.08100*, 2020.
- [24] Mandy Guo, Joshua Ainslie, David Uthus, Santiago Ontanon, Jianmo Ni, Yun-Hsuan Sung, and Yinfei Yang. Longt5: Efficient text-to-text transformer for long sequences. *arXiv preprint arXiv:2112.07916*, 2021.
- [25] Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David J Fleet. Video diffusion models. *Advances in Neural Information Processing Systems*, 35:8633–8646, 2022.
- [26] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. Kvquant: Towards 10 million context length llm inference with kv cache quantization. *arXiv preprint arXiv:2401.18079*, 2024.
- [27] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In *International Conference on Machine Learning*, pages 5156–5165. PMLR, 2020.
- [28] Nikita Kitaev, Łukasz Kaiser, and Anselm Levskaya. Reformer: The efficient transformer. In *The International Conference on Machine Learning (ICML)*, 2020.
- [29] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th Symposium on Operating Systems Principles*, pages 611–626, 2023.
- [30] Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, et al. Starcoder: may the source be with you! *arXiv preprint arXiv:2305.06161*, 2023.
- [31] Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. *arXiv preprint arXiv:2310.01889*, 2023.
- [32] Hao Liu, Wilson Yan, Matei Zaharia, and Pieter Abbeel. World model on million-length video and language with ringattention. *arXiv preprint arXiv:2402.08268*, 2024a.
- [33] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. Kivi: A tuning-free asymmetric 2bit quantization for kv cache. *arXiv preprint arXiv:2402.02750*, 2024b.
- [34] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, and Xiaowen Chu. Benchmarking and Dissecting the Nvidia Hopper GPU Architecture, 2024. URL <https://arxiv.org/abs/2402.13499>.
- [35] Xuezhe Ma, Chunting Zhou, Xiang Kong, Junxian He, Liangke Gui, Graham Neubig, Jonathan May, and Luke Zettlemoyer. Mega: Moving average equipped gated attention. In *The International Conference on Learning Representations (ICLR)*, 2023.
- [36] Xuezhe Ma, Xiaomeng Yang, Wenhan Xiong, Beidi Chen, Lili Yu, Hao Zhang, Jonathan May, Luke Zettlemoyer, Omer Levy, and Chunting Zhou. Megalodon: Efficient llm pretraining and inference with unlimited context length. *arXiv preprint arXiv:2404.08801*, 2024.
- [37] Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, et al. Fp8 formats for deep learning. *arXiv preprint arXiv:2209.05433*, 2022.
- [38] NVIDIA. CUDA Programming Guide Version 12.4, 2024. URL <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>.
- [39] Nvidia. Accelerating transformers with nvidia cudnn 9. *Nvidia blog*, 2024. URL <https://developer.nvidia.com/blog/accelerating-transformers-with-nvidia-cudnn-9/>.
- [40] NVIDIA. Parallel Thread Execution ISA Version 8.4, 2024. URL <https://docs.nvidia.com/cuda/pdf/ptx_isa_8.4.pdf>.
- [41] Muhammad Osama, Duane Merrill, Cris Cecka, Michael Garland, and John D. Owens. Stream-k: Work-centric parallel decomposition for dense matrix-matrix multiplication on the gpu. In *Proceedings of the 28th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming*, PPoPP ’23, pages 429–431, New York, NY, USA, 2023. Association for Computing Machinery. ISBN 9798400700156. doi: 10.1145/3572848.3577479. URL <https://doi.org/10.1145/3572848.3577479>.
- [42] Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Huanqi Cao, Xin Cheng, Michael Chung, Matteo Grella, Kranthi Kiran GV, et al. RWKV: Reinventing RNNs for the Transformer era. *arXiv preprint arXiv:2305.13048*, 2023a.
- [43] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. Yarn: Efficient context window extension of large language models. *arXiv preprint arXiv:2309.00071*, 2023b.
- [44] Hao Peng, Nikolaos Pappas, Dani Yogatama, Roy Schwartz, Noah A Smith, and Lingpeng Kong. Random feature attention. In *The International Conference on Learning Representations (ICLR)*, 2021.
- [45] Markus N Rabe and Charles Staats. Self-attention does not need $`O(n^2)`$ memory. *arXiv preprint arXiv:2112.05682*, 2021.
- [46] Colfax Research. Tutorial: Matrix Transpose in CUTLASS, 2024. URL <https://research.colfax-intl.com/tutorial-matrix-transpose-in-cutlass/>.
- [47] Aurko Roy, Mohammad Saffar, Ashish Vaswani, and David Grangier. Efficient content-based sparse attention with routing Transformers. *arXiv preprint arXiv:2003.05997*, 2020.
- [48] Baptiste Roziere, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Tal Remez, Jérémy Rapin, et al. Code llama: Open foundation models for code. *arXiv preprint arXiv:2308.12950*, 2023.
- [49] Rya Sanovar, Srikant Bharadwaj, Renee St. Amant, Victor Rühle, and Saravan Rajmohan. Lean attention: Hardware-aware scalable attention mechanism for the decode-phase of transformers. 2024.
- [50] Uri Shaham, Elad Segal, Maor Ivgi, Avia Efrat, Ori Yoran, Adi Haviv, Ankit Gupta, Wenhan Xiong, Mor Geva, Jonathan Berant, et al. Scrolls: Standardized comparison over long language sequences. *arXiv preprint arXiv:2201.03533*, 2022.
- [51] Noam Shazeer. Fast transformer decoding: One write-head is all you need. *arXiv preprint arXiv:1911.02150*, 2019.
- [52] Benjamin Spector, Aaryan Singhal, Simran Arora, and Christopher Ré, 2024. URL <https://github.com/HazyResearch/ThunderKittens>.
- [53] Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, and Peng Jiang. Bert4rec: Sequential recommendation with bidirectional encoder representations from transformer. In *Proceedings of the 28th ACM international conference on information and knowledge management*, pages 1441–1450, 2019.
- [54] Mingjie Sun, Xinlei Chen, J Zico Kolter, and Zhuang Liu. Massive activations in large language models. *arXiv preprint arXiv:2402.17762*, 2024.
- [55] Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei. Retentive network: A successor to transformer for large language models. *arXiv preprint arXiv:2307.08621*, 2023.
- [56] Yi Tay, Mostafa Dehghani, Dara Bahri, and Donald Metzler. Efficient transformers: A survey. *arXiv preprint arXiv:2009.06732*, 2020.
- [57] Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Jack Kosaian, Mark Hoemmen, Haicheng Wu, Andrew Kerr, Matt Nicely, Duane Merrill, Dustyn Blasig, Fengqi Qiao, Piotr Majcher, Paul Springer, Markus Hohnerbach, Jin Wang, and Manish Gupta. CUTLASS, January 2023. URL <https://github.com/NVIDIA/cutlass>.
- [58] Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa. Quip#: Even better llm quantization with hadamard incoherence and lattice codebooks. *arXiv preprint arXiv:2402.04396*, 2024.
- [59] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. *Advances in neural information processing systems*, 30, 2017.
- [60] Roger Waleffe, Wonmin Byeon, Duncan Riach, Brandon Norick, Vijay Korthikanti, Tri Dao, Albert Gu, Ali Hatamizadeh, Sudhakar Singh, Deepak Narayanan, et al. An empirical study of mamba-based language models. *arXiv preprint arXiv:2406.07887*, 2024.
- [61] Yunyang Xiong, Zhanpeng Zeng, Rudrasis Chakraborty, Mingxing Tan, Glenn Fung, Yin Li, and Vikas Singh. Nyströmformer: A nystöm-based algorithm for approximating self-attention. In *Proceedings of the AAAI Conference on Artificial Intelligence. AAAI Conference on Artificial Intelligence*, volume 35, page 14138, 2021.
- [62] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. React: Synergizing reasoning and acting in language models. *arXiv preprint arXiv:2210.03629*, 2022.
- [63] Manzil Zaheer, Guru Guruganesh, Kumar Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, et al. Big bird: Transformers for longer sequences. *Advances in Neural Information Processing Systems*, 33, 2020.
- [64] Zyphra. Zyphra unveils zamba: A compact 7b ssm hybrid model. *Zyphra blog*, 2024.

### 附录 A 相关工作

#### 注意力变体与分布式注意力

自从注意力随着 Transformer 架构 [59] 流行起来，已有大量工作致力于近似注意力，以将其扩展到更长的序列。这些近似方法大体可分为两类：稀疏方法与低秩方法。稀疏注意力只计算注意力矩阵（$`\mathrm{softmax}(\mathbf Q\mathbf K^T)`$）中的部分元素，并假设其余元素为零。不同方法选择零元素的方式各不相同：有的使用固定模式 [12]，有的使用滑动窗口 [6]，有的则通过哈希 [28] 或路由 [47] 得到动态模式。低秩方法则假设注意力矩阵具有低秩结构，并对查询和键施加逐点非线性 [27]，配合随机投影 [13, 44, 61]。也可以将稀疏近似与低秩近似结合以获得更好的质量 [63, 10]。然而，这些近似方法通常无法提供与标准注意力相同的模型质量 [56]，因此大多数大规模模型并不采用这些技术。

还有一些注意力变体旨在减小 KV 缓存的大小，以提升推理效率。多查询注意力 [51] 与分组查询注意力 [3] 让 $`\mathbf K`$ 和 $`\mathbf V`$ 的不同头共享参数，多个查询头与同一个键头和值头交互。多头潜在注意力（multi-head latent attention）[19] 将 $`\mathbf K`$ 和 $`\mathbf V`$ 参数化为某个共享矩阵的低秩投影，以进一步减小 KV 缓存。然而，这些方法在训练时都没有改变核心计算 $`\mathrm{softmax}(\mathbf Q\mathbf K^T)\mathbf V`$，只是改变了 $`\mathbf Q,\mathbf K,\mathbf V`$ 的获取方式。因此，对标准注意力计算在效率或精度上的任何改进，都会惠及这些方法。

为了扩展到更长的上下文，注意力计算可以分布到多个 GPU 上。Ring attention [31, 32] 及其变体 [8] 等方法可以达到最长 100 万的上下文长度。它们以 FlashAttention（或 FlashAttention-2）作为原语，因此 FlashAttention-3 带来的改进同样会惠及这些分布式注意力方法。

#### 替代架构

受注意力局限性的驱动，人们提出了多种替代架构。它们建立在线性注意力 [27] 与循环神经网络（RNN）之间的联系之上。RWKV [42]、H3 [18]、MEGA [35]、Retnet [55] 用更复杂的递推增强了线性注意力中简单累加和的表达能力。Mamba [22] 与 xLSTM [5] 为递推引入了可学习的加权，在中小规模的语言建模上可以达到与 Transformer 相当的质量。从 token 混合矩阵结构的视角看，这些方法可以与线性注意力的推广联系起来 [16]。这些模型已开始获得关注，并被用于一些中到大规模的模型，例如 Jamba [2]、Zamba [64]、Megalodon [36] 和 Mamba2-hybrid [60]。为了获得最高质量，这些基于 SSM 和 RNN 的模型仍然使用了许多注意力层。我们预计本文提出的注意力加速技术也将有助于加速这些替代架构。

#### 低精度注意力

量化是加速注意力的一种有前景的方法，但现有工作大多聚焦于减小 KV 缓存的空间占用以提升推理效率。QuIP [9] 与 QuIP# [58] 使用非相干处理来降低量化误差，我们将这一技术改编用于 FP8 FlashAttention-3。近期工作表明，在推理中 KV 缓存可以被高度压缩至 4 位、3 位甚至 2 位 [26, 33]。然而，训练期间的量化仍然具有挑战性，因为稳定训练通常需要更高的精度。

#### 硬件感知算法

本文的工作聚焦于针对特定微架构的调优，以利用新的指令集，并采用原生异步的编程模型。硬件感知的算法协同设计还存在其他正交的探索方向。近期的一个例子是 LeanAttention [49]：它认识到，逐 token 生成阶段较低的 GPU 占用率和较高的内存带宽需求是推理的主要瓶颈，并采用一种类似于 Stream-K 负载均衡 [41] 的更智能的负载均衡策略对其进行优化，从而达到接近峰值的占用率。关于针对特定硬件优化 GEMM 的文献众多，其中使用了许多相同的技术。例如，Abdelfattah 等人 [1] 在 K40c 图形处理器（GPU）上提出了一种同时支持固定尺寸和可变尺寸的高性能批量 GEMM kernel，给出了专门化的 GEMM 设计和完整的自动调优流程，实现了当时最先进的性能。

### 附录 B 算法的补充细节

#### B.1 反向传播中通过 warp 特化实现的异步

与前向传播（§ 3.1）类似，我们使用 warp 特化来处理异步。与前向传播中单纯的生产者–消费者模式不同，我们额外增加了一个 $`\mathbf{dQ}`$ 写入者（writer）角色，因为我们需要把每个线程块产生的 $`\mathbf{dQ}`$ 值累加到全局的 $`\mathbf{dQ}`$ 中。这种 $`\mathbf{dQ}`$ 累加会引入内存争用（许多线程块写入同一位置），因此用一个单独的 warp 来处理它（并结合异步），可以避免阻塞线程块中其余 warp 执行下一步计算（矩阵乘法）。

带 warp 特化的反向传播见算法 3。

**算法 3** 带 warp 特化的 FlashAttention-3 反向传播

| 行 | 操作 |
| --- | --- |
| 0 | **要求：** HBM 中的矩阵 $`\mathbf Q,\mathbf K,\mathbf V,\mathbf O,\mathbf{dO}\in\mathbb R^{N\times d}`$，HBM 中的 logsumexp 向量 $`L\in\mathbb R^N`$，分块大小 $`B_c`$、$`B_r`$。 |
| 1 | 在一个预处理 kernel 中计算 $`D=\mathrm{rowsum}(\mathbf{dO}\circ\mathbf O)\in\mathbb R^d`$（逐点相乘），将 $`D`$ 写入 HBM，并将其划分为 $`T_r`$ 个大小均为 $`B_r`$ 的分块 $`D_1,\dots,D_{T_r}`$。 |
| 2 | 将 $`\mathbf Q`$ 划分为 $`T_r=\left\lceil\frac{N}{B_r}\right\rceil`$ 个大小均为 $`B_r\times d`$ 的分块 $`\mathbf Q_1,\dots,\mathbf Q_{T_r}`$；将 $`\mathbf K,\mathbf V`$ 划分为 $`T_c=\left\lceil\frac{N}{B_c}\right\rceil`$ 个大小均为 $`B_c\times d`$ 的分块 $`\mathbf K_1,\dots,\mathbf K_{T_c}`$ 与 $`\mathbf V_1,\dots,\mathbf V_{T_c}`$。 |
| 3 | 将 $`\mathbf{dO}`$ 划分为 $`T_r`$ 个大小均为 $`B_r\times d`$ 的分块 $`\mathbf{dO}_i,\dots,\mathbf{dO}_{T_r}`$，将 $`L`$ 划分为 $`T_r`$ 个大小均为 $`B_r`$ 的分块 $`L_i,\dots,L_{T_r}`$。 |
| 4 | 初始化流水线对象，用 $`s`$ 级环形 SMEM 缓冲区管理屏障同步。 |
| 5 | **if** 位于生产者 warpgroup **then** |
| 6 | &emsp;&emsp;释放预先确定数量的寄存器。 |
| 7 | &emsp;&emsp;发射将 $`\mathbf K_j`$ 和 $`\mathbf V_j`$ 从 HBM 加载到共享内存的指令。 |
| 8 | &emsp;&emsp;加载完成后提交，通知消费者 $`\mathbf K_j`$ 和 $`\mathbf V_j`$ 已加载。 |
| 9 | &emsp;&emsp;**for** $`1\leq i\leq T_r`$ **do** |
| 10 | &emsp;&emsp;&emsp;&emsp;等待缓冲区第 $`(i\,\%\,s)`$ 级被消费完毕。 |
| 11 | &emsp;&emsp;&emsp;&emsp;发射将 $`\mathbf Q_i,\mathbf{dO}_i`$ 从 HBM 加载到共享内存中缓冲区第 $`(i\,\%\,s)`$ 级的指令。 |
| 12 | &emsp;&emsp;&emsp;&emsp;加载完成后提交，通知消费者 $`\mathbf Q_i,\mathbf{dO}_i`$ 已加载。 |
| 13 | &emsp;&emsp;**end for** |
| 14 | **else if** 位于消费者 warpgroup **then** |
| 15 | &emsp;&emsp;根据消费者 warp 的数量，重新分配预先确定数量的寄存器。 |
| 16 | &emsp;&emsp;在片上初始化 $`\mathbf{dK}_j=(0)_{B_c\times d},\mathbf{dV}_j=(0)_{B_c\times d}`$。 |
| 17 | &emsp;&emsp;等待 $`\mathbf K_j`$ 和 $`\mathbf V_j`$ 加载到共享内存。 |
| 18 | &emsp;&emsp;**for** $`1\leq i\leq T_r`$ **do** |
| 19 | &emsp;&emsp;&emsp;&emsp;等待 $`\mathbf Q_i`$ 加载到共享内存。 |
| 20 | &emsp;&emsp;&emsp;&emsp;将 $`L_i,D_i`$ 从 HBM 加载到片上 SRAM。 |
| 21 | &emsp;&emsp;&emsp;&emsp;在片上计算 $`\mathbf S_i^{(j)}=\mathbf Q_i\mathbf K_j^T\in\mathbb R^{B_r\times B_c}`$（SS-GEMM）。提交。 |
| 22 | &emsp;&emsp;&emsp;&emsp;等待 $`\mathbf{dO}_i`$ 加载到共享内存。 |
| 23 | &emsp;&emsp;&emsp;&emsp;在片上计算 $`\mathbf{dP}_i^{(j)}=\mathbf{dO}_i\mathbf V_j^{\top}\in\mathbb R^{B_r\times B_c}`$（SS-GEMM）。提交。 |
| 24 | &emsp;&emsp;&emsp;&emsp;在片上等待 $`\mathbf S_i^{(j)}`$，然后计算 $`\mathbf P_i^{(j)}=\mathrm{exp}(\mathbf S_{ij}-L_i)\in\mathbb R^{B_r\times B_c}`$。 |
| 25 | &emsp;&emsp;&emsp;&emsp;在片上等待 $`\mathbf{dP}_i^{(j)}`$，然后计算 $`\mathbf{dS}_i^{(j)}=\mathbf P_i^{(j)}\circ(\mathbf{dP}_i^{(j)}-D_i)\in\mathbb R^{B_r\times B_c}`$。 |
| 26 | &emsp;&emsp;&emsp;&emsp;在片上计算 $`\mathbf{dV}_j\leftarrow\mathbf{dV}_j+(\mathbf P_i^{(j)})^{\top}\mathbf{dO}_i\in\mathbb R^{B_c\times d}`$（RS-GEMM）。提交。 |
| 27 | &emsp;&emsp;&emsp;&emsp;在片上计算 $`\mathbf{dK}_j\leftarrow\mathbf{dK}_j+{\mathbf{dS}_i^{(j)}}^{\top}\mathbf Q_i\in\mathbb R^{B_c\times d}`$（RS-GEMM）。提交并等待 $`\mathbf{dV}_j`$ 与 $`\mathbf{dK}_j`$ 均完成。 |
| 28 | &emsp;&emsp;&emsp;&emsp;在片上计算 $`\mathbf{dQ}_i^{(\mathrm{local})}=\mathbf{dS}_i^{(j)}\mathbf K_j\in\mathbb R^{B_r\times d}`$（SS-GEMM），并将 $`\mathbf{dQ}_i^{(\mathrm{local})}`$ 写入 smem。通知 $`\mathbf{dQ}`$ 写入者。 |
| 29 | &emsp;&emsp;**end for** |
| 30 | **else if** 位于 $`\mathbf{dQ}`$ 写入者 warp **then** |
| 31 | &emsp;&emsp;**for** $`1\leq i\leq T_r`$ **do** |
| 32 | &emsp;&emsp;&emsp;&emsp;等待 $`\mathbf{dQ}_i^{(\mathrm{local})}`$ 在 smem 中就绪。 |
| 33 | &emsp;&emsp;&emsp;&emsp;使用信号量（semaphore），将 $`\mathbf{dQ}_i^{(\mathrm{local})}`$ 原子地加到全局内存中的 $`\mathbf{dQ}_i`$ 上。 |
| 34 | &emsp;&emsp;**end for** |
| 35 | **end if** |

#### B.2 两级流水线的 SASS 分析

下面给出消费者 warpgroup 主循环内部的简化 SASS 代码。

```text
// 计算 row_max
FMNMX.FTZ R0, R24, R6, !PT ;
SHFL.BFLY PT, R185, R2, 0x2, 0x1f ;
… FMNMX and SHFL.BFLY …

// 应用 exp2 与 row_sum。对 O 重缩放。
FMUL.FTZ R2, R4, UR9 ;
MUFU.EX2 R185, R184 ;
FFMA.FTZ R24, R24, UR9, -R6.reuse ;
FADD.FTZ R24, R211, R24 ;
… FMUL, FFMA, FMUL, MUFU.EX2, FADD …

// FP32 -> FP16 转换与 exp2、row_sum 以及 O 重缩放交错执行。
F2FP.F16.F32.PACK_AB R231, R25, R231 ;
… F2FP, FMUL, MUFU, FFMA, FADD ...

// 开始第一个 WGMMA。拆分为 8 条 HGMMA。
// 前 7 条 HGMMA 被打包在一起。
WARPGROUP.ARRIVE ;
HGMMA.64x192x16.F32 R24, gdesc[UR44], RZ, !UPT ;
... HGMMA x 6 ...

// FP32->FP16、exp2、row_sum、O 重缩放与 HGMMA 交错执行。
F2FP.F16.F32.PACK_AB R214, R214, R187 ;
MUFU.EX2 R234, R5 ;
FADD.FTZ R237, R187, R2 ;
… F2FP, MUFU, FADD …

// 最后一条 HGMMA 在此发射。无需等待。
HGMMA.64x192x16.F32 R24, gdesc[UR44], R24, gsb0 ;

// 开始第二个 WGMMA。拆分为 12 条 HGMMA。
// 全部 12 条 HGMMA 被打包在一起，没有与其他指令交错。
WARPGROUP.ARRIVE ;
HGMMA.64x128x16.F32 R120, R228, gdesc[UR8].tnspB, R120 ;
... HGMMA x 10 ...
HGMMA.64x128x16.F32 R120, R184, gdesc[UR8].tnspB, R120, gsb0 ;

// 末尾的 wgmma.wait_group。
WARPGROUP.DEPBAR.LE gsb0, 0x0 ;
```

我们有如下观察：

1. softmax 被重排到最开始，甚至在第一个 WGMMA 之前。

2. 第一个 WGMMA 与 softmax 以及 $`\mathbf S`$ 的 FP32 $`\rightarrow`$ FP16 数据类型转换交错执行。这表明 WGMMA 与非 WGMMA 指令是并行执行的。

3. `exp2`、`row_sum`、O 重缩放以及 FP32 $`\rightarrow`$ FP16 转换交错在一起。

4. 正如预期，第二个 WGMMA 没有与其他指令重叠。

总体而言，SASS 表明两级流水线的思路如预期那样生效。

#### B.3 三级流水线算法

我们尝试了一种三级流水线算法，以并行执行第 $`j+2`$ 次迭代的第一个 WGMMA、第 $`j+1`$ 次迭代的 softmax 以及第 $`j`$ 次迭代的第二个 WGMMA。该算法见算法 4。由于以下原因，该算法的表现比两级流水线算法更差：

![图 8](./img/FlashAttention-3-fig08-3-stage-pipelining.png)

*图 8：三级流水线。*

**算法 4** FlashAttention 三级流水线消费者 warpgroup 前向传播

| 行 | 操作 |
| --- | --- |
| 0 | **要求：** HBM 中的矩阵 $`\mathbf Q,\mathbf K,\mathbf V\in\mathbb R^{N\times d}`$，分块大小 $`B_c`$、$`B_r`$。每个 warpgroup 读取 1 个大小为 $`B_r\times d`$ 的分块 Qi，以及 $`T_c=\left\lceil\frac{N}{B_c}\right\rceil`$ 个大小为 $`B_c\times d`$ 的分块 $`\mathbf K_1,\dots,\mathbf K_{T_c}`$ 与 $`\mathbf V_1,\dots,\mathbf V_{T_c}`$。每个 warpgroup 写出 1 个大小为 $`B_r\times d`$ 的输出分块 $`\mathbf O_i`$，以及 1 个大小为 $`B_r`$ 的 logsumexp 分块 $`L_i`$。 |
| 1 | 初始化。将 $`\mathbf Q_i`$ 从 HBM 加载到片上 SRAM。初始化 $`\mathbf O_i,\ell_i,m_i,scale\_o`$。 |
| 2 | 等待生产者 warpgroup 将 $`\mathbf K_0`$ 从 HBM 加载到片上 SRAM。 |
| 3 | 使用 WGMMA 计算 $`\mathbf S=\mathbf Q_i\mathbf K_0^T`$。提交并等待。 |
| 4 | 基于 $`\mathbf S`$ 计算 $`m_i`$、$`\tilde{\mathbf P}_i`$、$`\ell_i`$、$`scale\_o`$。 |
| 5 | 等待生产者 warpgroup 将 $`\mathbf K_1`$ 从 HBM 加载到片上 SRAM。 |
| 6 | 使用 WGMMA 计算 $`\mathbf S=\mathbf Q_i\mathbf K_1^T`$。提交并等待。 |
| 7 | **for** $`2\leq j<T_c-2`$ **do** |
| 8 | &emsp;&emsp;等待生产者 warpgroup 将 $`\mathbf K_j`$ 从 HBM 加载到片上 SRAM。 |
| 9 | &emsp;&emsp;使用 WGMMA 计算 $`\mathbf S\_next=\mathbf Q_i\mathbf K_j^T`$。提交但不等待。 |
| 10 | &emsp;&emsp;等待生产者 warpgroup 将 $`\mathbf V_{j-2}`$ 从 HBM 加载到片上 SRAM。 |
| 11 | &emsp;&emsp;基于 $`scale\_o`$ 对 $`\mathbf O_i`$ 重缩放。 |
| 12 | &emsp;&emsp;使用 WGMMA 计算 $`\mathbf O_i=\mathbf O_i+\tilde{\mathbf P}_i\mathbf V_{j-2}`$。提交但不等待。 |
| 13 | &emsp;&emsp;基于 $`\mathbf S`$ 计算 $`m_i`$、$`\tilde{\mathbf P}_i\_next`$、$`\ell_i`$、$`scale\_o`$。 |
| 14 | &emsp;&emsp;等待之前所有的 WGMMA 完成。 |
| 15 | &emsp;&emsp;将 $`\mathbf S\_next`$ 复制到 $`\mathbf S`$。 |
| 16 | &emsp;&emsp;将 $`\tilde{\mathbf P}_i\_next`$ 复制到 $`\tilde{\mathbf P}_i`$。 |
| 17 | **end for** |
| 18 | 等待生产者 warpgroup 将 $`\mathbf V_{T_c-2}`$ 从 HBM 加载到片上 SRAM。 |
| 19 | 基于 $`scale\_o`$ 对 $`\mathbf O_i`$ 重缩放。 |
| 20 | 使用 WGMMA 计算 $`\mathbf O_i=\mathbf O_i+\tilde{\mathbf P}_i\mathbf V_{T_c-2}`$。提交并等待。 |
| 21 | 基于 $`\mathbf S`$ 计算 $`m_i`$、$`\tilde{\mathbf P}_i`$、$`\ell_i`$、$`scale\_o`$。 |
| 22 | 等待生产者 warpgroup 将 $`\mathbf V_{T_c-1}`$ 从 HBM 加载到片上 SRAM。 |
| 23 | 基于 $`scale\_o`$ 对 $`\mathbf O_i`$ 重缩放。 |
| 24 | 使用 WGMMA 计算 $`\mathbf O_i=\mathbf O_i+\tilde{\mathbf P}_i\mathbf V_{T_c-1}`$。提交并等待。 |
| 25 | 收尾。基于 $`\ell_i`$ 对 $`\mathbf O_i`$ 重缩放。基于 $`\ell_i`$ 和 $`m_i`$ 计算 $`L_i`$。将 $`\mathbf O_i`$ 和 $`L_i`$ 作为 $`\mathbf O`$ 和 $`L`$ 的第 $`i`$ 个分块写回 HBM。 |

##### 重叠

我们原本期望 softmax 能够与（第一个 WGMMA + 第二个 WGMMA）相互重叠。然而，编译器并没有按这种方式配合。SASS 代码显示，只有第一个 WGMMA 与 softmax 重叠，第二个 WGMMA 则没有。目前尚不清楚编译器为何选择以这种方式重排指令。

##### 寄存器压力

与两级流水线算法相比，该算法需要更多寄存器。理论上，它需要额外存储一个 $`\tilde{\mathbf P}_i`$ 和 $`scale\_o`$，其大小为 $`B_r\times B_c\times\text{sizeof}(\text{input\_data\_type})+B_r\times\text{sizeof}(\text{float})`$。因此需要选择更小的分块大小。

### 附录 C 实验与基准测试的补充细节

#### C.1 系统与库

我们在 H100 80GB SXM5（700W）上进行速度基准测试。我们通常使用撰写本文时（2024 年 5 月）各库的最新版本。具体而言，我们使用：

- CUDA 12.3
- cuDNN 9.1.1.17
- CUTLASS 3.5
- FlashAttention 2.5.8
- Triton nightly 3.0.0.post20240424212437
- PyTorch 2.3.0

为减小波动，我们将 GPU 时钟频率固定为 1830 MHz（即计算 989 TFLOPS FP16 理论最大吞吐量时所用的时钟频率）。每项基准测试重复 100 次并取平均耗时。

#### C.2 FP8 注意力完整结果

我们使用以下序列长度：512、1024、2048、4224、8448、16896。当序列长度 $`\geq`$ 4k 时，我们还使其能被 132（H100 SXM5 的 SM 数量）整除，以避免波次量化（wave quantization）。

| ![(a) 前向，不带因果掩码，头维度 64](./img/FlashAttention-3-fp8-fwd-hdim64.svg) | ![(b) 前向，带因果掩码，头维度 64](./img/FlashAttention-3-fp8-fwd-causal-hdim64.svg) |
| --- | --- |
| (a) 前向，不带因果掩码，头维度 64 | (b) 前向，带因果掩码，头维度 64 |
| ![(c) 前向，不带因果掩码，头维度 128](./img/FlashAttention-3-fp8-fwd-hdim128.svg) | ![(d) 前向，带因果掩码，头维度 128](./img/FlashAttention-3-fp8-fwd-causal-hdim128.svg) |
| (c) 前向，不带因果掩码，头维度 128 | (d) 前向，带因果掩码，头维度 128 |
| ![(e) 前向，不带因果掩码，头维度 256](./img/FlashAttention-3-fp8-fwd-hdim256.svg) | ![(f) 前向，带因果掩码，头维度 256](./img/FlashAttention-3-fp8-fwd-causal-hdim256.svg) |
| (e) 前向，不带因果掩码，头维度 256 | (f) 前向，带因果掩码，头维度 256 |

*图 9：H100 GPU 上的注意力前向速度（FP8）。*

[^1]: 我们在 NVIDIA Hopper 架构的语境下描述我们的结果。不过，我们的算法适用于任何具备足够强的异步执行能力与低精度能力的 GPU 架构。

[^2]: 更确切地说，对于头维度 64，FlashAttention-3 FP8 领先；对于头维度 128 和 256，在不带因果掩码时两者持平，带因果掩码时则落后。

[^3]: FlashAttention-3 可在 <https://github.com/Dao-AILab/flash-attention> 获取。

[^4]: Luo 等人 [34] 报告的共享内存带宽为每个 SM 每时钟周期 128 字节，我们将其乘以 132 个 SM 和 1830 MHz 的加速时钟频率。

[^5]: CUDA 编程指南指出，每个流式多处理器（SM）每个时钟周期可执行 16 次特殊函数运算。我们将 16 乘以 132 个 SM 和 1830 MHz 的时钟频率，得到特殊函数算力为 3.9 TFLOPS。

[^6]: 注意，重叠方案的级数受环形 SMEM 缓冲区级数 $`s`$ 的限制，但不必与之相等。

[^7]: 经过优化的转置 kernel 可以达到接近设备带宽的速度 [46]。

[^8]: 在 PTX 文档中，LDSM/STSM 被描述为拷贝元素为 16 位的 $`8\times 8`$ 矩阵 [40, §9.7.13.4.15-16]，但我们可以把 8 位元素两两打包，从而在 FP8 精度下使用 LDSM/STSM。不过，LDSM/STSM 的转置版本无法拆分打包的 8 位元素，因此需要在 LDSM 与 STSM 之间进行一定的寄存器移动，才能真正完成分块级的转置；具体细节从略。

[^9]: kernel 内转置提供的这一额外自由度，使我们不必再使用 shuffle 指令在线程之间改变寄存器归属，后者是我们先前在 [7] 中描述的做法。

[^10]: 在我们的基准测试中，FP16 FlashAttention-3 采用了持久化 kernel 与负载均衡策略，而 FP8 FlashAttention-3 没有。这在一定程度上解释了为何在短序列和带因果掩码的情况下，FP8 FlashAttention-3 的表现不如 FP8 cuDNN kernel。
