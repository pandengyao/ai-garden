# FlashAttention-4：面向非对称硬件扩展的算法与内核流水线协同设计

中文 | [English](./FlashAttention-4_en.md)

- **原文链接**: [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451v1)
- **论文**: [arXiv:2603.05451](https://arxiv.org/abs/2603.05451)
- **发布日期**: 2026-03-05
- **译注**: “主要结论”是为本笔记写的摘要，不属于原文，数字均取自论文；“全文翻译”是 arXiv v1 的非官方全文中译，含正文、附录、全部图表和参考文献，格式上的改动列在该节开头。原文以 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可发布，本笔记的中英两个文件及其中的图片也按 CC BY-NC-SA 4.0 发布，仅限非商业使用，不适用本仓库默认的 CC BY 4.0。英文版的“Full Paper”一节就是原文，只做了同样的格式改动。代码见 [flash-attention 仓库的 `flash_attn/cute` 目录](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)。

## 主要结论

- **问题**：硬件在非对称地扩展。B200 的 BF16 张量核心算力是 H100 的两倍多（2.25 PFLOPS 对 1 PFLOPS），但指数单元（MUFU，每 SM 每时钟 16 次）和共享内存读带宽（每 SM 每时钟 128 字节）与 Hopper 相同。按论文的 roofline 分析，Blackwell 上典型注意力负载的共享内存流量和指数运算时间，比 MMA 计算多出 25–60%。
- **前向流水线**：沿用 FA-3 的乒乓调度，每个线程块算两个 128 行的输出分块，一个做 MMA 时另一个做 softmax。累加器在张量内存（TMEM）里，两个 softmax warpgroup 各 128 个线程、每个线程处理一整行；输出的重缩放交给单独的校正 warpgroup，移出关键路径。$`M=N=d=128`$ 时 MMA 和指数单元各需 1024 周期，共享内存 768 周期。
- **软件模拟指数**：用 Cody-Waite 区间约简加多项式，在 FMA 单元上算 $`2^x`$，与 MUFU 并行；每行只模拟 10–25% 的元素，避免寄存器溢出。3 次多项式在 FP32 下的最大相对误差为 $`8.77\times 10^{-5}`$，但舍入到 BF16 后为 $`3.90\times 10^{-3}`$，与硬件的 $`3.89\times 10^{-3}`$ 几乎一样，99% 的输入与硬件相差不超过 1 个 BF16 ULP。
- **条件式重缩放**：只有运行最大值的涨幅超过阈值 $`\tau`$（通常取 8.0，即缩放因子 256）时才重缩放输出，否则沿用旧的最大值，最后统一用 $`\ell_{\text{final}}`$ 归一化，结果仍然正确。为避免 warp 分歧，warp 内任一线程需要时就整体重缩放。
- **反向传播的瓶颈是共享内存**：$`M=N=d=128`$ 时，共享内存需要 3328 周期，比 MMA 的 2560 周期多约 30%。改用 2-CTA MMA（$`M=256`$）后，每个 CTA 只暂存一半的操作数 B，共享内存降到 2688 周期，只比 MMA 多约 5%。dQ 一步通过 DSMEM 交换半个 dS 分块，全局原子加次数减半。
- **确定性反向**：用信号量锁把 dQ 的全局归约串行化；因果掩码下按“最短处理时间优先”（SPT）安排顺序，最高达到非确定性 1-CTA 反向速度的 75%。
- **LPT 调度**：按“最长处理时间优先”排列工作分块，批次放在最外层、头按 L2 容量分段。在 H200 上测得，BF16、头维度 128 时，MHA 的 FLOPS 提升 4–8%，MQA 8 提升 7–14%；可变长度时先用一个预处理内核给批次排序。
- **整体结果**：B200、BF16 下最高 1613 TFLOPs/s，约为理论峰值的 71%；比 cuDNN 9.13 最高快 1.3 倍，比 Triton 最高快 2.7 倍。前向比 cuDNN 9.13 快 1.1–1.3 倍、比 Triton 快 2.1–2.7 倍，4k 以上序列优于所有基线，因果情形收益更大。
- **CuTe-DSL**：全部用嵌入 Python 的 CuTe-DSL 编写，单个内核的编译时间从 FA3 的 55 秒（前向）和 45 秒（反向）降到 2.5 秒和 1.4 秒，分别快 22 倍和 32 倍。
- **局限与注意**：论文自己说明，cuDNN 9.13 之后的版本已吸收了其中许多技术，性能与 FA4 相近；B300/GB300 的指数吞吐已翻倍到每 SM 每时钟 32 次，瓶颈比例会变；roofline 分析是简化的，没有计入浮点运算、寄存器带宽和 L2 带宽。附录 A.1 写的测试机是 B100、时间是 2025 年 3 月，与正文的 B200 和所列软件版本对不上。

## 全文翻译

**格式改动**：原文的各级标题都降了一级，放在本节之下；第 2.2 节和第 5 节里的段落标题放在其上级标题之下一级。图片取自 arXiv HTML 版，缩小了尺寸并压缩；左右并排的子图改为上下排列。表 2、表 3 的两行表头合并为一行。公式改为 GitHub 支持的写法；式 (2) 和式 (9) 原文只写了等号右边，这里补上了左边的 $`T_{\text{smem}}`$。作者的单位和同等贡献标记写在作者名之后，原文的页脚改为 Markdown 脚注。参考文献保留英文原文。附录 A.1 写的是 B100 和“2025 年 3 月”，与正文的 B200 和所列软件版本不一致，按原文保留。

Ted Zadouri\*$`^{1,6}`$, Markus Hoehnerbach\*$`^{2}`$, Jay Shah\*$`^{3}`$, Timmy Liu$`^{4}`$, Vijay Thakkar$`^{2,5}`$, Tri Dao$`^{1,6}`$

$`^{1}`$Princeton University, $`^{2}`$Meta, $`^{3}`$Colfax Research, $`^{4}`$NVIDIA, $`^{5}`$Georgia Tech, $`^{6}`$Together AI

\* 表示同等贡献。

### 摘要

注意力是无处不在的 Transformer 架构的核心层，也是大语言模型和长上下文应用的瓶颈。FlashAttention-3 通过异步执行和 warp 特化（warp specialization）针对 Hopper GPU 优化了注意力，但它主要面向 H100 架构。AI 行业已迅速转向部署基于 Blackwell 的系统，例如 B200 和 GB200。由于非对称的硬件扩展，这些系统的性能特征有根本性的不同：张量核心（tensor core）吞吐量翻倍，而其他功能单元（共享内存带宽、指数运算单元）扩展得更慢，甚至保持不变。我们提出了几项技术来应对 Blackwell GPU 上不断转移的瓶颈：(1) 重新设计流水线，利用完全异步的 MMA 操作和更大的分块（tile）尺寸；(2) 采用软件模拟的指数运算和条件式 softmax 重缩放，减少非矩阵乘法运算；(3) 利用张量内存和 2-CTA MMA 模式，减少反向传播中的共享内存流量和原子加操作。我们的方法 FlashAttention-4 在 B200 GPU 上使用 BF16 时，相比 cuDNN 9.13 最高加速 1.3×，相比 Triton 最高加速 2.7×，最高达到 1613 TFLOPs/s（71% 利用率）。除算法创新外，我们完全使用嵌入在 Python 中的 CuTe-DSL 实现 FlashAttention-4，在保持完整表达能力的同时，编译速度比传统基于 C++ 模板的方法快 20–30×。

### 1 引言

Transformer 架构 [27] 仍然是几乎所有 AI 应用的主干，从大语言模型 [2] 到视觉 [8] 和多模态系统。对 Transformer 而言，注意力机制是主要的计算瓶颈：查询与键之间计算的自注意力分数随序列长度呈二次增长。把注意力扩展到更长的上下文可以解锁新的能力，例如跨多个文档推理 [10, 24]、对整个代码库建模 [22]，以及处理高分辨率视频 [3, 11]。与此同时，加速器硬件持续快速演进 [19]，每一代都带来大幅提升的峰值计算吞吐量。然而这种演进是非对称的：矩阵乘法单元激进扩展，而内存带宽、专用计算单元等其他功能单元扩展较慢，导致硬件流水线越来越不平衡，需要精心的算法协同设计。

这激发了人们持续关注如何通过深度结合 GPU 硬件特性的算法创新来加速注意力。Dao 等人 [6] 提出了 FlashAttention，通过新颖的分块（tiling）和内核融合，消除了对慢速全局内存的中间读写。Dao [5] 将其重构为 FlashAttention-2，在序列长度维度上并行，提高了 GPU 占用率。Shah 等人 [23] 进一步将该算法适配到 Hopper GPU，即 FlashAttention-3，通过 warp 特化利用异步执行，并加入了 FP8 支持。近期工作也探索了低精度注意力：SageAttention [13] 通过 INT8 量化获得加速，SageAttention2 [12] 将其扩展到 INT4/FP8 量化，SageAttention3 [14] 则在 Blackwell 消费级 GPU 上展示了 FP4 量化。但这些方法主要针对消费级 GPU，而大部分 AI 算力部署在数据中心 GPU 上。同时，FlashAttention-3 主要面向 NVIDIA Hopper H100 架构，而 AI 行业已迅速转向部署基于 Blackwell 的数据中心系统 [19]，如 B200 和 GB200，它们是性能特征根本不同的新一代 GPU。

加速器演进中的一个关键趋势是硬件单元的非对称扩展。虽然 Blackwell B200 的张量核心吞吐量比 Hopper H100 翻了一倍（FP16/BF16 下 2.25 PFLOPS 对 1 PFLOPS），但其他功能单元（共享内存带宽、指数运算单元、整数/浮点 ALU）扩展较慢或保持不变。结果是非 MMA 资源成为瓶颈。我们的 roofline 分析（第 3.1 和 3.2 节）表明，令人意外的是，对于 Blackwell 上的典型注意力负载，共享内存流量和指数运算现在主导了执行时间，比 MMA 计算多出 25–60%。此外，Blackwell 引入了新的架构特性：每个 SM 有 256 KB 张量内存（TMEM），用于存储张量核心的中间结果；128×128 的 MMA 分块（面积是 Hopper 64×128 的两倍）；以及直接写入 TMEM 的完全异步张量核心操作。简单地把现有注意力算法移植到新硬件上，要么会浪费大量性能，要么因为 Hopper MMA 指令缺乏前向兼容性而根本无法实现。

为此，我们提出 FlashAttention-4，协同设计算法与内核实现，以应对现代 GPU 架构中不断转移的瓶颈。我们没有把硬件当作均匀的计算资源，而是通过算法创新，显式地识别并缓解非矩阵乘法单元中的瓶颈：

1. **为最大化重叠而重新设计的流水线**：我们为前向和反向传播开发了新的软件流水线，利用 Blackwell 完全异步的 MMA 操作和更大的分块尺寸，最大化张量核心、softmax 计算和内存操作之间的重叠。
1. **缓解指数单元瓶颈**：在前向传播中，我们在 FMA 单元上用多项式逼近实现软件模拟的指数函数，提高指数运算吞吐量。我们还引入了条件式 softmax 重缩放，跳过不必要的重缩放操作。
1. **减少共享内存流量**：在反向传播中，我们利用张量内存存储更多中间结果，减少共享内存流量。我们还利用 Blackwell 的 2-CTA MMA 模式，使每个 CTA 只暂存和加载一半的操作数 B，进一步减少共享内存流量；我们借此重构了 dQ 步骤，使原子归约次数减半。我们还实现了性能开销极小的确定性执行模式，为强化学习应用提供可复现的训练。
1. **改进的调度与资源分配**：我们针对 Blackwell 的资源约束和更大的分块尺寸，开发了新的 CTA 调度策略和寄存器分配方案。

除算法创新外，我们完全使用嵌入在 Python 中的 CuTe-DSL 实现 FlashAttention-4，在保持完整表达能力的同时，编译速度比传统基于 C++ 模板的方法快 20–30×。该框架显著提高了开发效率，降低了入门门槛，使研究者无需精通 C++ 模板元编程，即可快速设计原型并部署新的注意力变体。

为了在实验上验证我们的方法，我们在 B200 GPU 上对 FlashAttention-4 进行基准测试，结果表明：(1) BF16 下相比 cuDNN 最高加速 1.3×，相比 Triton 实现最高加速 2.7×；(2) 我们在瓶颈转移后的资源上达到了接近峰值的利用率，最高约 1600 TFLOPS（理论最大值的 71%）；(3) 在长序列上，FlashAttention-4 优于其他注意力实现。

我们以宽松的许可证开源了 FlashAttention-4，并正在将其集成到主流库中，让尽可能多的研究者和开发者受益。代码地址：<https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute>

### 2 背景

#### 2.1 多头注意力

设 $`\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d}`$ 为某一个头对应的查询、键和值输入序列，其中 $`N`$ 是序列长度，$`d`$ 是头维度。注意力输出 $`\mathbf{O}\in\mathbb{R}^{N\times d}`$ 的计算方式为：

```math
\begin{aligned}
\mathbf{S} &= \alpha\mathbf{Q}\mathbf{K}^{\top}\in\mathbb{R}^{N\times N},\\
\mathbf{P} &= \mathrm{softmax}(\mathbf{S})\in\mathbb{R}^{N\times N},\\
\mathbf{O} &= \mathbf{P}\mathbf{V}\in\mathbb{R}^{N\times d},
\end{aligned}
```

其中 $`\mathrm{softmax}`$ 按行应用，$`\alpha=1/\sqrt{d}`$ 为缩放因子。实践中，为了数值稳定性，会从 $`\mathbf{S}`$ 中减去 $`\mathrm{rowmax}(\mathbf{S})`$。对于多头注意力（MHA），每个头都有自己的一组投影，该计算在多个头和批次之间并行。

给定输出梯度 $`\mathbf{dO}\in\mathbb{R}^{N\times d}`$，反向传播计算：

```math
\begin{aligned}
\mathbf{dV} &= \mathbf{P}^{\top}\mathbf{dO},\quad\mathbf{dP}=\mathbf{dO}\mathbf{V}^{\top},\\
\mathbf{dS} &= \mathrm{dsoftmax}(\mathbf{dP}),\\
\mathbf{dQ} &= \alpha\mathbf{dS}\mathbf{K},\quad\mathbf{dK}=\alpha\mathbf{dS}^{\top}\mathbf{Q},
\end{aligned}
```

其中 $`\mathrm{dsoftmax}(\mathbf{dP})`$ 表示按行的 softmax 梯度：对于 $`p=\mathrm{softmax}(s)`$，有 $`\mathbf{d}s=(\mathrm{diag}(p)-pp^{\top})\mathbf{d}p`$。

#### 2.2 GPU 硬件特性与执行模型

我们介绍 GPU 执行模型中与 FlashAttention-4 相关的方面，重点是 NVIDIA Blackwell 架构（B200 和 GB200），并强调与之前的 Hopper 架构的关键差异，这些差异正是 FlashAttention-4 中各项优化的动机。

##### 内存层次

GPU 的内存按数据位置组织成层次结构，容量与带宽成反比。全局内存（GMEM），也称 HBM，是所有流式多处理器（SM）都能访问的片外 DRAM。来自 GMEM 的数据会被透明地缓存在片上 L2 缓存中。其次，每个 SM 在片上有一块小容量、由程序员管理、高度分 bank 的缓存，称为共享内存（SMEM）。最后是每个 SM 内的寄存器文件。

Blackwell 引入了一个新的内存层级，称为张量内存（TMEM）：每个 SM 有 256 KB 片上内存，专门用于存储张量核心运算的中间结果。与共享内存不同，TMEM 是 warp 同步的，并与张量核心紧密耦合，使矩阵乘累加（MMA）单元可以直接把输出写入 TMEM，而不占用寄存器。这缓解了困扰 Hopper 内核的极端寄存器压力，并支持更大的分块尺寸。TMEM 以 32 列（16 KB）为粒度分配，需要程序员显式管理分配、释放和数据搬运。

##### 线程层次

GPU 的编程模型围绕称为线程的执行单元的逻辑分组来组织。从最细到最粗，线程层次依次为：线程、warp（32 个线程）、warpgroup（4 个连续 warp）、线程块（即协作线程阵列，CTA）、线程块集群（cluster）和网格（grid）。同一 CTA 中的线程被共同调度到同一个 SM 上，同一集群中的 CTA 被共同调度到同一个 GPC 上。SMEM 可被 CTA 内的所有线程直接寻址，而每个线程最多拥有 256 个私有寄存器（RMEM）。

##### 张量核心与更强的异步性

Blackwell 配备第五代张量核心，其处理的分块远大于以往架构。每条 MMA 张量核心指令处理 $`128\times N`$ 的分块（通常 $`N=`$ 128 或 256），而 Hopper 上是 $`64\times N`$。关键在于，Blackwell 的 MMA 将输出异步地直接写入 TMEM，而 Hopper 的 MMA 写入寄存器。这种完全的异步性使计算与其他操作能更好地重叠，因为 MMA 单元不再因寄存器写回而阻塞。

硬件对异步的支持使得 warp 特化内核成为可能：CTA 中的 warp 被划分为生产者或消费者角色，各自只负责发出数据搬运或计算 [1]。

##### 2-CTA 张量核心

Blackwell 支持 2-CTA 张量核心 MMA 模式：同一线程块集群中的一对 CTA 协作执行一条 MMA，使该操作可以读写两个 CTA 的张量内存。由这对 CTA 中的一个线程发起 MMA，但对端 CTA 必须已启动，并在操作执行期间保持活跃。单 CTA MMA 将维度 M 限制为 128；而配对模式支持 M = 128 或 256，做法是将 A 分块和累加器沿 M 维度划分到这对 CTA 上，将 B 分块沿 N 维度划分到两个 CTA 上，这样每个 CTA 只需在自己的共享内存中暂存一半的 B，而硬件在乘法过程中使用合并后的完整 B 分块。这减少了冗余的共享内存容量占用和带宽消耗；但由于这些操作会访问 CTA 对双方的张量内存，内核必须以固定的成对方式启动 CTA，并在整个内核中对张量内存和张量核心操作一致地使用 2-CTA 模式。

##### 转移的瓶颈

Blackwell 所体现的一个关键趋势是，张量核心吞吐量的增长快于其他功能单元。与 Hopper 相比，Blackwell 的 FP16/BF16 张量核心吞吐量翻倍（每块 GPU 2.25 PFLOPS [19] 对 1 PFLOPS [17]），但共享内存带宽和指数单元吞吐量保持不变或增长更慢。这种不平衡把性能瓶颈从矩阵乘法转移到了共享内存流量和 softmax 等非矩阵乘法运算上。如第 3.1 和 3.2 节的 roofline 分析所示，这需要精心设计内核，最大化 MMA 操作与这些瓶颈资源之间的重叠。

B200（及 GB200）上几个硬件组件的吞吐量如下：

1. **张量核心**：BF16 MMA 的吞吐量为 8192 ops / clock / SM，是 Hopper 4096 ops / clock / SM 的两倍。这可以从理论最大 FLOPS 推导出来：2.25 PFLOPS / 1850 MHz 时钟频率 / 148 个 SM = 8192 ops / clock / SM。
1. **指数单元**：B200 和 GB200 上的多功能单元（MUFU）可执行 16 ops / clock / SM，与 Hopper 相同 [18]。我们注意到 B300 和 GB300 GPU 的指数吞吐量已翻倍至 32 ops / clock / SM，但在撰写本文时这些 GPU 尚未广泛可用。
1. **SMEM**：经微基准测试 [15] 测得，读吞吐量为 128 bytes / clock / SM，与 Hopper 相同。

可以看到，Blackwell 上的 MMA 吞吐量相比 Hopper 翻了一倍，但其他硬件单元的速度并不一定以相同比例提升。这反映了加速器设计中一个更广泛的趋势：在相近的功耗和硅面积约束下，提升最重要组件（通常是矩阵乘法单元）的吞吐量以获得更高性能。

### 3 算法

#### 3.1 注意力前向传播

我们首先进行 roofline 分析，揭示注意力前向传播的瓶颈。这一分析启发了我们新的流水线设计，以及对 FlashAttention 算法的改动：提高指数单元吞吐量，并避免大部分 softmax 重缩放步骤。

##### 3.1.1 吞吐与速度分析（Feeds and Speeds）

我们先基于矩阵乘法单元（张量核心）、共享内存（smem）和指数单元的吞吐量进行 roofline 分析，为内核设计与优化提供直观认识。需要指出，这是一个简化分析，没有考虑 GPU 中的所有资源（例如浮点运算、寄存器带宽、L2 带宽），但仍能识别出瓶颈。

设沿 $`\mathbf{Q}`$ 和 $`\mathbf{K}`$ 序列长度维度的分块形状为 $`M\times N`$，头维度为 $`d`$。我们分析计算量和内存流量需求，以识别性能瓶颈。

**MMA 计算。** 前向传播每次迭代执行两个矩阵乘累加（MMA）操作：$`\mathbf{Q}\mathbf{K}^{\top}`$（由 $`M\times d`$ 和 $`d\times N`$ 的输入计算 $`M\times N`$ 的输出）和 $`\mathbf{P}\mathbf{V}`$（由 $`M\times N`$ 和 $`N\times d`$ 的输入计算 $`M\times d`$ 的输出）。每个 MMA 需要 $`2MNd`$ 次浮点运算。张量核心吞吐量为每周期 8192 FLOPs，因此总计算时间为

```math
T_{\text{MMA}}=\frac{4MNd}{8192}\text{ cycles}. \tag{1}
```

**共享内存流量。** 两个 MMA 中，一个是共享-共享（SS）型，两个操作数都从共享内存读取（$`\mathbf{Q}\mathbf{K}^{\top}`$）；另一个是张量-共享（TS）型，操作数 $`A`$ 从张量内存读取，操作数 $`B`$ 从共享内存读取（$`\mathbf{P}\mathbf{V}`$）。由于每条 MMA 指令处理 $`128\times 128`$ 大小的分块，计算 $`M\times N`$ 的输出需要 $`\lceil M/128\rceil\times\lceil N/128\rceil`$ 条 MMA 指令。关键在于，当需要多条 MMA 指令时，共享内存中的操作数会被多次读取。

对于 $`\mathbf{Q}\mathbf{K}^{\top}`$（SS），计算 $`M\times N`$ 的输出需要 $`\lceil M/128\rceil\times\lceil N/128\rceil`$ 条 MMA 指令，每条指令从共享内存读取 $`\mathbf{Q}`$ 的一个 $`128\times d`$ 块和 $`\mathbf{K}^{\top}`$ 的一个 $`d\times 128`$ 块。共享内存总读取量为 $`\lceil M/128\rceil\times\lceil N/128\rceil\times(128d+128d)=\lceil M/128\rceil\lceil N/128\rceil\times 256d`$ 个元素。对于 $`\mathbf{P}\mathbf{V}`$（TS），计算 $`M\times d`$ 的输出需要 $`\lceil M/128\rceil\times\lceil d/128\rceil`$ 条 MMA 指令，每条从共享内存读取 $`\mathbf{V}`$ 的一个 $`N\times 128`$ 块，共计 $`\lceil M/128\rceil\times\lceil d/128\rceil\times 128N`$ 个元素。按每元素 2 字节（bf16）、每周期 128 字节带宽计算，共享内存读取时间（$`T_{\text{smem}}`$）为

```math
T_{\text{smem}}=2\Big\lceil\tfrac{M}{128}\Big\rceil\Big\lceil\tfrac{N}{128}\Big\rceil 256d+2\Big\lceil\tfrac{M}{128}\Big\rceil\Big\lceil\tfrac{d}{128}\Big\rceil 128N=\tfrac{3MNd}{8192}\ \text{cycles} \tag{2}
```

（假设 $`M`$、$`N`$、$`d`$ 均为 128 的倍数）。

**指数单元。** 指数单元执行 softmax 计算所需的逐元素运算。前向传播需要对 $`M\times N`$ 个值（对应注意力矩阵 $`\mathbf{S}`$）进行指数运算。吞吐量为每周期 16 次运算，指数单元所需时间为

```math
T_{\text{exp}}=\frac{MN}{16}\text{ cycles}. \tag{3}
```

表 1 汇总了两种典型分块配置的分析结果。当 $`M=N=d=128`$ 时，各资源较为均衡，共享内存（768 周期）略低于 MMA 计算和指数单元（均为 1024 周期）。对于更大的分块 $`M=256,N=d=128`$，由于 MMA 操作数被多次读取，共享内存流量增加到 1536 周期，而 MMA 计算和指数单元翻倍至 2048 周期。这一分析促使我们在内核设计中：(1) 使用大分块，并最大化 MMA 操作与 softmax 计算的重叠；(2) 借助其他硬件单元提高指数运算吞吐量；(3) 减少不必要的非矩阵乘法运算所花的时间。

![FlashAttention-4 前向流水线](./img/FlashAttention-4-fwd-pipeline.png)

*图 1：FlashAttention-4 前向流水线。上标 H 表示与“高”Q 分块对应的矩阵，上标 L 表示与“低”Q 分块对应的矩阵。每个 Q 分块对应 128 个查询 token。*

| 资源 | $`128^{3}`$ | $`256\times 128^{2}`$ |
| --- | --- | --- |
| MMA 计算 | 1024 | 2048 |
| 共享内存 | 768 | 1536 |
| 指数单元 | 1024 | 2048 |

表 1：注意力前向传播的 roofline 分析（单位：周期）。在两种分块尺寸下，MMA 计算和指数单元都是主要瓶颈。

##### 3.1.2 重叠矩阵乘法与 softmax 的新流水线

由于 Blackwell 架构再次将张量核心算力翻倍，精心重叠 softmax 与张量核心操作比在 Hopper 上更加关键。我们沿用与 FA-3 类似的乒乓（ping-pong）调度，即每个线程块计算输出的两个分块：当一个分块执行张量核心操作时，另一个分块计算 softmax。Hopper 张量核心将累加器保存在寄存器中，以交错模式每行分布在四个线程上；而 Blackwell 张量核心将累加器保存在张量内存中。此外，Blackwell 上单个累加器分块为 128×128 个元素，而 Hopper 的分块为 64×128。

因此，在这些分块上分配工作的自然方式是使用两个各含 128 个线程的 warpgroup，每个线程处理一整行。这样既不需要 warp 间 shuffle 来归约行最大值，也不需要每个线程维护多个统计量寄存器。与 FA-3 一样，我们显式同步两个 softmax warpgroup，使它们的临界区（即指数计算部分）互不重叠。每个 softmax warpgroup 的处理过程为：先将整行加载到寄存器，再计算最大值，然后计算 softmax（即减去最大值、重缩放、取指数、转换为输入精度），最后计算行和。

与 FA-3 的另一个区别是：由于我们通过张量内存而非寄存器文件传递 $`\mathbf{P}`$，可以把输出的重缩放解耦到一个单独的“校正”（correction）warpgroup 中，从而将其移出关键路径。

有多种张量内存划分方式可以实现这种流水线重叠。所有方式都必须分配两个分块大小的输出空间，这样（在头维度 128 时）只剩一半张量内存用于存储 $`\mathbf{S}`$ 和 $`\mathbf{P}`$。这部分内存可以存放两份 $`\mathbf{S}`$ 或四份 $`\mathbf{P}`$（假设张量核心输入为 FP16 或 BF16）。于是剩余张量内存大致有两种划分选择：一个 $`\mathbf{S}`$ 分块加两个 $`\mathbf{P}`$ 分块，或者两个与 $`\mathbf{P}`$ 重叠的 $`\mathbf{S}`$ 分块。我们选择后者，因为它让我们在软件流水线一开始就能立即计算两个 $`\mathbf{S}`$ 分块，同时还能留出一些张量内存，用于把重缩放统计量传递给校正 warpgroup。

更大的 Blackwell 分块尺寸和所选的线程分配方式带来一个问题：除非从张量内存重新加载，否则我们必须在寄存器中保存一整行 128 个元素。考虑到我们使用两个 softmax warpgroup、一个校正 warpgroup，以及一个负责驱动张量核心和 TMA 单元的 warpgroup，为 softmax 分配足够的寄存器并防止寄存器溢出（spill）至关重要。对于 BF16 输入数据类型，输入需要占用 128 个寄存器，输出可能还需要 64 个寄存器（外加其他杂项和临时寄存器）。为降低寄存器压力，我们分阶段存储 $`\mathbf{P}`$：前四分之三一次性存储（并触发相应的 MMA 操作），最后四分之一单独存储。

##### 3.1.3 指数函数的模拟

**指数吞吐量瓶颈。** 在现代 GPU 上，指数函数由多功能单元（MUFU）计算，其吞吐量远低于用于矩阵乘法的张量核心。在 B200 和 GB200 GPU 上，MUFU 提供每 SM 每时钟 16 次运算，而矩阵乘法为每 SM 每时钟 8192 次运算。由于 softmax 计算需要大量指数运算，这种差距使指数函数成为注意力内核的关键瓶颈。

**通过多项式逼近进行软件模拟。** 为提高指数运算吞吐量，我们使用浮点 FMA 单元实现了 $`2^{x}`$ 的软件模拟，FMA 单元可以与 MUFU 并行工作。我们采用经典的区间约简技术（Cody-Waite），再进行多项式逼近 [16]。关键思路是把指数计算分解为：

```math
2^{x}=2^{\lfloor x\rfloor}\,2^{x-\lfloor x\rfloor} \tag{4}
```

其中 $`\lfloor x\rfloor`$ 是整数部分，$`x-\lfloor x\rfloor\in[0,1)`$ 是小数部分。

整数部分 $`2^{\lfloor x\rfloor}`$ 可以通过对 IEEE 754 浮点表示进行位操作高效计算。由于指数字段直接表示 2 的幂，计算 $`2^{\lfloor x\rfloor}`$ 相当于对指数位做一次移位和加法，可以用整数 ALU 指令完成。

对于小数部分，我们用多项式逼近 $`2^{x_{\text{frac}}}`$，其中 $`x_{\text{frac}}\in[0,1)`$：

```math
2^{x_{\text{frac}}}\approx\sum_{i=0}^{n}p_{i}\,x_{\text{frac}}^{i} \tag{5}
```

其中 $`p_{0}=1.0`$，其余系数使用 Sollya 软件包 [4] 计算，使 $`[0,1)`$ 上的相对逼近误差最小。多项式求值采用基于 FMA 指令的 Horner 方法，吞吐量很高。

完整算法如下：

1. 将 $`x`$ 截断到不小于 $`-127`$，以避免下溢
1. 用向下舍入模式计算 $`\lfloor x\rfloor`$：给 $`x`$ 加上 $`2^{23}+2^{22}`$（迫使小数位进入尾数），再以向下舍入模式减回去
1. 计算小数部分：$`x_{\text{frac}}=x-\lfloor x\rfloor`$
1. 对多项式求值，得到 $`2^{x_{\text{frac}}}`$
1. 合并整数和小数部分：把 $`\lfloor x\rfloor`$ 移位到指数字段，并加上 $`2^{x_{\text{frac}}}`$ 的尾数位

通过把指数计算分摊到 MUFU 和 FMA 两种单元上，这种方法有效提高了指数运算吞吐量，缓解了注意力计算中的一个关键瓶颈。

**部分模拟。** 虽然多项式模拟提高了指数运算吞吐量，但也有代价：需要额外的寄存器（保存中间值和系数），消耗更多寄存器带宽，延迟也比 MUFU 指令更长。对所有指数运算都使用模拟会增加寄存器压力，可能导致寄存器溢出，抵消吞吐量收益。因此，我们只对每个 softmax 行中的一部分元素（10–25%）使用模拟，其余元素通过硬件 MUFU.EX2 计算。具体比例根据给定分块配置下 MMA 与指数运算吞吐量之比，通过实验调优确定。

**数值精度。** 表 2 比较了不同次数多项式逼近与硬件 MUFU.EX2 指令的精度，在 $`[0,1)`$ 内 4M 个随机输入上测得。我们报告两项指标：FP32 层面的误差（未做任何量化）和 BF16 层面的误差（将 FP32 输出舍入到 BF16 之后），均以 FP64 为参考。

在 FP32 层面，3 次多项式的最大相对误差为 $`8.8\times 10^{-5}`$，约为硬件的 600×。但舍入到 BF16 之后，误差几乎无法区分：对所有 $`\geq 3`$ 次的多项式，BF16 的量化误差（$`{\sim}3.9\times 10^{-3}`$）都远大于多项式逼近误差。3 次多项式在 99% 的输入上与硬件结果相差不超过 1 个 BF16 ULP，这对注意力计算已经足够，因为 softmax 输出本身就以 BF16 精度使用。更高次的多项式可以缩小 FP32 层面的差距：5 次多项式的最大相对误差与硬件相差在 2× 以内，代价是每次求值多两条 FMA 指令。

| 方法 | FP32 vs FP64 最大相对误差 | FP32 vs FP64 平均相对误差 | BF16 vs FP64 最大相对误差 | BF16 vs FP64 平均相对误差 |
| --- | --- | --- | --- | --- |
| 理想（FP64 → BF16） | — | — | $`3.89\times 10^{-3}`$ | $`1.41\times 10^{-3}`$ |
| 硬件 MUFU.EX2 | $`1.41\times 10^{-7}`$ | $`3.04\times 10^{-8}`$ | $`3.89\times 10^{-3}`$ | $`1.41\times 10^{-3}`$ |
| 3 次 | $`8.77\times 10^{-5}`$ | $`5.43\times 10^{-5}`$ | $`3.90\times 10^{-3}`$ | $`1.41\times 10^{-3}`$ |
| 4 次 | $`3.05\times 10^{-6}`$ | $`1.84\times 10^{-6}`$ | $`3.89\times 10^{-3}`$ | $`1.41\times 10^{-3}`$ |
| 5 次 | $`1.44\times 10^{-7}`$ | $`5.48\times 10^{-8}`$ | $`3.89\times 10^{-3}`$ | $`1.41\times 10^{-3}`$ |

表 2：$`2^{x}`$ 多项式模拟在 $`[0,1)`$ 上的精度，以 FP64 为参考，在 4M 个随机输入上测得。FP32 列衡量多项式的原始输出；BF16 列衡量舍入到 BF16 之后的结果。对所有 $`\geq 3`$ 次的多项式，BF16 量化误差占主导。

##### 3.1.4 跳过在线 softmax 重缩放

**FlashAttention 在线 softmax。** FlashAttention 分块计算注意力 $`\mathrm{softmax}(QK^{\top})V`$，以最小化内存流量。为了数值稳定性，算法在处理各块时维护运行中的统计量。计算第 $`j`$ 块时，令 $`S_{j}=QK_{j}^{\top}`$ 为该块的注意力分数。在线 softmax 算法跟踪：

```math
\begin{aligned}
m_{j} &= \mathrm{max}(m_{j-1},\mathrm{rowmax}(S_{j}))\\
\ell_{j} &= e^{m_{j-1}-m_{j}}\ell_{j-1}+\mathrm{rowsum}(e^{S_{j}-m_{j}})
\end{aligned}
```

其中 $`m_{j}`$ 是运行最大值，$`\ell_{j}`$ 是指数的运行和（归一化因子）。中间输出 $`O_{j}`$ 的更新方式为：$`O_{j}=e^{m_{j-1}-m_{j}}O_{j-1}+e^{S_{j}-m_{j}}V_{j}`$。重缩放因子 $`e^{m_{j-1}-m_{j}}`$ 在遇到更大的值时对先前结果重新归一化，从而保证数值稳定性。

**条件式重缩放。** 步骤 $`e^{m_{j-1}-m_{j}}O_{j-1}`$ 需要一次向量乘法。我们有两个简单的观察：

1. 只有当 $`m_{j}>m_{j-1}`$，即发现了新的更大值时，才需要重缩放。
1. 重缩放可以容忍一定的“松弛”：只在 $`m_{j}-m_{j-1}>\tau`$ 时才重缩放，其中 $`\tau`$ 是阈值（通常设为 $`\log_{2}(256)=8.0`$，对应重缩放因子 256.0）。只要记录统计量（即已完成的总缩放），最后仍能得到真实的分母，从而得到正确的最终输出。

在 FlashAttention-4 中，我们将算法修改为：

```math
O_{j}=\begin{cases}e^{m_{j-1}-m_{j}}O_{j-1}+e^{S_{j}-m_{j}}V_{j}&\text{if }m_{j}-m_{j-1}>\tau\\
O_{j-1}+e^{S_{j}-m_{j-1}}V_{j}&\text{otherwise}\end{cases} \tag{6}
```

当 $`m_{j}-m_{j-1}\leq\tau`$ 时，我们跳过对 $`m`$ 的更新，继续使用 $`m_{j-1}`$。这样仍能保证正确性，因为在计算结束时，所有累加值都会用真实最大值 $`m_{\text{final}}`$ 和最终归一化因子 $`\ell_{\text{final}}`$ 重新归一化：

```math
\text{Output}=\frac{1}{\ell_{\text{final}}}O_{\text{final}}
```

这一修改大幅减少了重缩放操作的次数，同时保持了数值精度，因为最终的归一化步骤会修正跳过中间重缩放所引入的小偏差。

实践中，为避免 warp 分歧（warp divergence），只要 warp 中任一线程需要重缩放，我们就执行重缩放。

#### 3.2 注意力反向传播

##### 3.2.1 吞吐与速度分析（Feeds and Speeds）

与前向传播类似，我们先基于矩阵乘法单元（张量核心）、共享内存（smem）和指数单元的吞吐量进行 roofline 分析，为内核设计与优化提供直观认识。

设沿 $`\mathbf{Q}`$ 和 $`\mathbf{K}`$ 序列长度维度的分块形状为 $`M\times N`$，头维度为 $`d`$。我们分析计算量和内存流量需求以识别性能瓶颈。与前向传播不同，为简化 smem 周期数的公式，我们假设 $`M=N=d=128`$，但为清晰起见仍保留变量名。

**MMA 计算。** 反向传播每次迭代执行五个矩阵乘累加（MMA）操作。每个 MMA 涉及一个 $`M\times N`$ 矩阵、一个 $`M\times d`$ 矩阵和一个 $`d\times N`$ 矩阵（哪个作为输出矩阵各不相同），需要 $`2MNd`$ 次浮点运算。张量核心吞吐量为每周期 8192 FLOPs，总计算时间为

```math
T_{\text{MMA}}=\frac{10MNd}{8192}\text{ cycles}. \tag{7}
```

**共享内存流量。** 五个 MMA 中，有三个——$`\mathbf{S}^{\top}=\mathbf{K}\mathbf{Q}^{\top}`$、$`\mathbf{dP}^{\top}=\mathbf{V}\mathbf{dO}^{\top}`$ 和 $`\mathbf{dQ}=\mathbf{dS}\mathbf{K}`$——是共享-共享（SS）操作，两个操作数都从共享内存读取；另外两个——$`\mathbf{dV}=\mathbf{P}^{\top}\mathbf{dO}`$ 和 $`\mathbf{dK}=\mathbf{dS}^{\top}\mathbf{Q}`$——是张量-共享（TS）操作，操作数 $`A`$ 从张量内存读取，操作数 $`B`$ 从共享内存读取。SS MMA 共从共享内存读取 $`2Md+3Nd+MN`$ 个元素，TS MMA 共从共享内存读取 $`2Md`$ 个元素。按共享内存带宽每周期 128 字节、每元素 2 字节（bf16）计算，这部分耗时为

```math
T_{\text{smem,MMA}}=\frac{4Md+3Nd+MN}{64}\text{ cycles}. \tag{8}
```

此外，算法还以 bf16 格式将大小为 $`M\times N`$ 的中间梯度 $`\mathbf{dS}`$ 写入共享内存，需要 $`2MN`$ 字节，即 $`MN/64`$ 个周期。大小为 $`M\times d`$ 的梯度 $`\mathbf{dQ}`$ 以 fp32（每元素 4 字节）写入共享内存，再通过 TMA 读回以进行归约，共产生 $`8Md`$ 字节的共享内存流量，即 $`Md/16`$ 个周期。

因此，共享内存总访问时间（$`T_{\text{smem}}`$）为

```math
T_{\text{smem}}=\frac{4Md+3Nd+MN}{64}+\frac{MN}{64}+\frac{Md}{16}\text{ cycles}. \tag{9}
```

![FlashAttention-4 反向计算图](./img/FlashAttention-4-bwd-graph.png)

*图 2：FlashAttention-4 反向计算图（5 个 MMA 操作 + 2 个逐元素操作），展示了 1-CTA MMA 模式下软件流水线在序言（prologue）、主循环和尾部（tail）中的执行顺序。*

**指数单元。** 指数单元执行 softmax 及其梯度所需的逐元素运算（指数、对数及相关非线性函数）。反向传播需要对 $`M\times N`$ 个值（对应注意力矩阵 $`\mathbf{S}`$ 及相关项）进行指数运算。吞吐量为每周期 16 次运算，指数单元所需时间为

```math
T_{\text{exp}}=\frac{MN}{16}\text{ cycles}. \tag{10}
```

表 3 汇总了典型分块配置 $`M=N=d=128`$ 的分析结果。共享内存流量耗时 3328 周期，超过了 MMA 计算时间（2560 周期）和指数单元时间（1024 周期），说明共享内存带宽是主要瓶颈，不过其严重程度不及全局内存流量的情形。这促使我们在内核设计中最大化 MMA 操作与其他计算的重叠，以隐藏共享内存延迟。

| 资源 | 周期数（$`N=d=128`$）1-CTA（$`M=128`$） | 周期数（$`N=d=128`$）2-CTA（$`M=256`$） |
| --- | --- | --- |
| MMA 计算 | 2560 | 2560 |
| 共享内存（MMA 操作数） | 2048 | 1536 |
| 共享内存（$`\mathbf{dS}`$ 写入） | 256 | 256 |
| 共享内存（$`\mathbf{dS}`$ DSMEM） | 0 | 384 |
| 共享内存（$`\mathbf{dQ}`$ 写入 + 读取） | 1024 | 512 |
| 共享内存总计 | 3328 | 2688 |
| 指数单元 | 1024 | 1024 |

表 3：注意力反向传播在 $`M=N=d=128`$ 时的 roofline 分析。共享内存流量是瓶颈，比 MMA 计算时间多约 30%。在 2-CTA 设置下，$`M=256`$、$`N=d=128`$（$`\mathbf{dQ}`$ MMA 除外，其 $`M=N=128`$、$`d=256`$），共享内存流量比 MMA 计算时间多约 5%。

##### 3.2.2 重叠矩阵乘法与 softmax 的新流水线

FlashAttention 的反向传播执行五个 MMA 操作，分别对应：重新计算 $`\mathbf{S}`$，以及由 $`\mathbf{Q}\mathbf{K}`$（产生 $`\mathbf{dQ}`$ 和 $`\mathbf{dK}`$）和 $`\mathbf{P}\mathbf{V}`$（产生 $`\mathbf{dP}`$ 和 $`\mathbf{dV}`$）各自引出的两个梯度计算。在 FA-3 中，累加器存储在寄存器里，而寄存器是有限资源。这带来了严格的顺序约束，实际上使计算图串行化，即依次计算 $`\mathbf{S},\mathbf{dP},\mathbf{dV},\mathbf{dQ},\mathbf{dK}`$，只有 TMA 加载能明显地乱序执行。除此之外，算法是类似的：沿 KV 序列长度维度迭代，并计算相对前向传播转置的值，因为 $`\mathbf{dV}`$ 和 $`\mathbf{dK}`$ 的梯度计算需要以这种布局从张量内存读取其中一个操作数。$`\mathbf{dQ}`$ 通过原子操作累加。

在 FA-4 中，与 FA-3 相比，TMEM 支持更多的调度方式，使 MMA 与非 MMA 操作之间实现显著重叠。具体而言，与前向传播一样，我们试图隐藏 softmax 计算的延迟。在 FA-3 中，softmax 计算与 $`\mathbf{dP}`$ 的 MMA 重叠。由上一节可知，在 Blackwell 上我们至少需要两个 MMA 操作并发执行。

我们通过使用上一次迭代的 $`\mathbf{dQ}`$ 和 $`\mathbf{dK}`$ MMA 来实现这一点。这需要在加载、MMA、计算和归约操作之间精心管理共享内存和张量内存资源。特别要注意的是，张量内存不足以容纳五个累加器分块：最多只能放下四个 128×128 的分块，而 $`\mathbf{dV}`$ 和 $`\mathbf{dK}`$ 需要持续累加，因此不能共享空间。在我们的实现中，$`\mathbf{S}`$ 和 $`\mathbf{P}`$ 共享其中一个 tmem 块（偏移量 0），$`\mathbf{dP}`$、$`\mathbf{dS}`$ 和 $`\mathbf{dQ}`$ 共享另一个。图 2 展示了 FA-4 反向传播的计算图。

![2-CTA 反向传播的 dQ 步骤](./img/FlashAttention-4-2cta-dq.png)

*图 3：在 2-CTA 反向传播的 $`dQ`$ 步骤中，CTA 对使用 DSMEM 交换 $`dS`$ 分块的一半，使每个 CTA 构成一个 $`(\frac{M}{2}\times 2N)`$ 的操作数，从而能以加倍的归约维度执行 CTA 对 UMMA。*

##### 3.2.3 2-CTA 反向传播：减少共享内存流量与全局原子加

即使改进了流水线，并且十个 GEMM 操作数中有两个驻留在张量内存中，共享内存带宽仍然主导着反向传播。在五个 GEMM 中，其余八个 BF16 操作数都要从共享内存加载以供给张量核心，这部分共享内存流量比张量核心计算多出约 30% 的周期。为进一步缓解这一瓶颈，我们使用 Blackwell 引入的 2-CTA MMA 模式，其输出累加器沿 M 维度划分。采用 $`M=256`$、$`N=K=128`$ 的 MMA 分块形状时，两个 CTA 就像一个更大的分块：每个 CTA 加载并暂存一半的操作数 B，并只保留自己的那份累加器切片。

**共享内存流量。** 对反向传播中的五个 GEMM，我们使用 $`M=256`$、$`N=K=128`$ 的 MMA 分块形状，这大约使操作数 B 的共享内存流量减半。在 FlashAttention 反向传播中，每个 CTA 持有一个固定的 KV 分块（将外层循环并行到 $`N`$ 个 CTA 上），并在内层循环中流式遍历各个 M 分块。$`\mathbf{dQ}`$ 的累加是在外层循环中沿 KV 序列的归约，但 2-CTA MMA 只划分输出分块，不划分归约轴，而 $`\mathbf{dQ}`$ MMA 的归约维度是 $`N`$，恰好被自然地划分到了 CTA 对上。结果是，每个 CTA 对其拥有的行仍需要完整的归约。为解决归约轴上的这一冲突，由于两个 CTA 位于同一集群中，我们使用分布式共享内存（DSMEM）在它们之间交换一半的 dS。这种方法对 $`\mathbf{dS}`$ 重新打包，使其沿非归约轴划分：每个 CTA 拥有自己的 $`\frac{M}{2}`$ 行，并持有完整的 $`2N`$ 归约维度。因此，每个 CTA 的 $`\mathbf{dQ}`$ MMA 分块形状为 $`(\frac{M}{2},2N)(2N,d)`$，并在张量内存中累加一个 $`(\frac{M}{2},d)`$ 的分块。在 2-CTA MMA 模式下，$`\mathbf{S}`$、$`\mathbf{dP}`$、$`\mathbf{dV}`$ 和 $`\mathbf{dK}`$ 的 MMA 以 $`M=256`$ 的分块运行，而 $`\mathbf{dQ}`$ 使用 $`M=128`$，但归约维度加倍为 $`2N=256`$。然后，相对于 1-CTA 版本，我们重新安排了软件流水线的顺序以隐藏 DSMEM 延迟：先计算当前分块的 $`\mathbf{dP}`$，再计算上一次迭代分块的 $`\mathbf{dQ}`$。$`\mathbf{dQ}`$ 分块足够小，可以与 $`\mathbf{P}`$ 一起放入 TMEM，复用与 $`\mathbf{S}`$ 相同的 TMEM 区域，因此不再像 1-CTA 模式那样让 $`\mathbf{dP}`$ 和 $`\mathbf{dQ}`$ 复用同一 TMEM 区域。采用这种新的流水线顺序，当前分块逐元素的 $`\mathbf{dS}`$ 计算可以与上一次迭代分块的 $`\mathbf{dQ}`$ MMA 并行进行。$`\mathbf{dQ}`$ 步骤的分解方式见图 3。

**$`\mathbf{dQ}`$ 原子加。** 这种 $`\mathbf{dQ}`$ 分解的一个附带好处是全局原子归约次数减半。原子更新会引入不确定性，而且开销很大，因为它们在内层循环的每次迭代中都会发生。采用这种分解后，每个 CTA 只写入一半的 $`\mathbf{dQ}`$ 分块，执行的全局原子归约次数是 1-CTA 版本的一半。

##### 3.2.4 确定性反向传播

由于在全局内存中进行跨 CTA 归约（通常影响 $`\mathbf{dQ}`$，在 GQA 情况下还影响 $`\mathbf{dK}`$/$`\mathbf{dV}`$），我们的反向内核在梯度计算中会引入不确定性。为保证可复现性，并便于训练期间进行可靠的调试，我们还提供了确定性执行模式。我们采用的是标准方案：使用信号量锁将全局归约串行化。具体来说，每个写入同一 $`\mathbf{dQ}`$ 分块的 CTA 都必须按照预先定义的顺序获取锁，执行归约，然后通过递增信号量计数器释放锁。

这种基于锁的方法主要因两个原因影响性能：(1) 需要发出内存栅栏（memory fence），确保信号量写入在整个设备范围内可见（这是正确的 acquire–release 语义所必需的）；(2) 每个 CTA 都要等待之前在同一 $`\mathbf{dQ}`$ 分块上归约的 CTA 完成，从而产生停顿。在负载不均衡的情况下，CTA 顺序选择不当会严重降低性能。一般而言，我们在头和批次维度上进行 CTA swizzling 以减少停顿（以 L2 缓存容量为上限，参见第 3.3 节）。对于因果掩码，我们还按降序启动 KV 块，从对角线开始按升序遍历查询块，并按查询块索引降序安排 $`\mathbf{dQ}`$ 归约。这种“最短处理时间优先”（SPT）调度确保没有 CTA 会在第一次写入 $`\mathbf{dQ}`$ 时被阻塞。

#### 3.3 调度

在许多情况下，例如因果掩码或可变序列长度（varlen），注意力内核天然存在负载不均衡：分配给各 SM 的工作分块（worktile）主循环长度不同，因为有些工作分块需要比其他分块更多的加载和 MMA。此外，我们可以选择 SM 处理分块的顺序，例如定义网格坐标的首选线性化方式。抽象掉注意力的具体特征后，我们就可以把关于相同并行处理器上最小化完工时间（makespan）的一般性结论应用到我们的场景中。具体来说，在 FlashAttention-4 中，我们使用经典的“最长处理时间优先”（LPT）调度思想 [9]。需要强调的是，我们应用这一思想的方式适用于所有 GPU 架构，并且在 Hopper GPU 上也已验证能够改进 FlashAttention-3。

**因果掩码下的 LPT。** 标准的注意力网格为 (mblocks, heads, batches)，按从左到右递增的顺序计算。但对角线以上的分数会被掩码掉，因此对于固定的头和批次，SM 最终会低效地按从短到长的顺序处理工作分块。另一方面，朴素的 LPT 顺序也不是最优的：对不同的批次，主循环的 KV 加载无法命中 L2 缓存；而如果所有 KV 头的总量超过 L2 容量，先加载所有 KV 头可能会导致 L2 缓存颠簸（thrashing）。因此，我们始终将批次作为最外层维度，并在头维度上进行 swizzle。也就是说，我们把头划分成若干不会溢出 L2 缓存的段（section）；分块调度器依次按段内的头、逆序的 mblocks、段，最后是批次来遍历网格。特别地，对于 MQA 或 GQA，我们总是在改变 mblock 之前，先遍历每个 KV 头对应的所有查询头。我们在实验中验证了这种 LPT 顺序非常有效：例如，在 H200 GPU 上测得，对于 BF16、头维度 128，MHA 获得 4–8% 的 FLOPS 提升，MQA 8 获得 7–14% 的提升。

**可变序列长度下的 LPT。** 对于 varlen，我们还要应对由批次间差异引起的负载不均衡。例如，在解码负载中，不同批次可能关注不同长度的上下文；在混合批处理或连续批处理中，有些批次可能是预填充（prefill），另一些则是解码（decode）。每个批次的查询和 KV 序列长度列表通常作为注意力元数据存储在设备上，标准的 varlen 注意力内核在运行时读取这些整数，并按递增顺序处理批次。然而，给定的批次顺序在负载均衡方面可能任意糟糕——例如，较短的方形预填充之后紧跟着长上下文解码。为改善这一点，我们可以启动一个预处理内核，按每个工作分块的最大执行时间对批次排序，并写出一份“虚拟批次索引到实际批次索引”的额外映射元数据，随后注意力内核读回该元数据，按排序后的顺序遍历批次，从而强制实现 LPT 顺序。这份元数据可以缓存，因此排序不会带来性能损失。

### 4 语言与框架

我们完全使用嵌入在 Python 中的 CuTe-DSL [21] 编写 FlashAttention-4，没有任何 CUDA C++ 组件。CuTe-DSL 编译器接收 Python 源代码，将其降低（lower）为 PTX，然后使用 PTX 编译器（ptxas）最终生成汇编代码（SASS）。

**完整表达能力与清晰的抽象。** CuTe-DSL 的编程模型与 CUTLASS C++ 同构，确保 FlashAttention-4 保留底层 GPU 编程的完整表达能力，同时受益于用 Python（而非 C++）进行元编程带来的效率提升以及快速的 JIT 编译。CuTe-DSL 提供直接访问 PTX 的“逃生舱口”，开发者可以不受框架限制地实现所需的任何功能。例如，对于尚未在 CuTe-DSL API 中完全暴露的操作，我们使用了自定义 PTX 序列（这些操作将在未来版本中集成），这说明我们的框架不会把开发者限制在 GPU 能力的有限子集内。

**通过 JIT 实现快速编译。** 由于复杂的 C++ 模板元程序，编译时间一直是以往 FlashAttention 实现的瓶颈。通过将 CuTe-DSL 嵌入 Python 并采用即时（JIT）编译，FlashAttention-4 的构建时间比传统基于 C++ 模板的方法更短。如表 4 所示，与 FlashAttention-3 相比，FlashAttention-4 将编译时间缩短了 20–30×。这种快速的迭代周期显著提高了开发效率，使内核开发中的实验和调试更快。

| 方法 | 前向传播 | 反向传播 |
| --- | --- | --- |
| FlashAttention-3 | 55s | 45s |
| FlashAttention-4 | 2.5s | 1.4s |
| 加速比 | 22× | 32× |

表 4：单个内核的编译时间：FA3（C++ 模板）与 FA4（CuTe-DSL）。通常 FA2 和 FA3 需要为不同的注意力变体预编译数百个内核。

**灵活性与易用性。** 这个基于 Python 的框架已在实践中证明了其灵活性：开发者已经在 FlashAttention-4 之上成功构建了 FlexAttention 和块稀疏注意力变体，而无需修改核心框架。通过降低入门门槛，我们的方法让只有几个月 GPU 编程经验的研究者和工程师也能贡献有意义的扩展，而不需要精通 C++ 模板元编程。这种易用性加速了创新，使注意力机制研究社区能够更快地探索新的算法变体。

我们的愿景是提供一个全面的框架，用于构建具有一流性能的各类注意力变体。FlashAttention-4 并不从零实现每一种注意力变体，而是把通用功能分解为独立、可组合的原语。块稀疏模式、掩码策略、可变序列长度处理和工作调度等操作都作为正交的原语暴露出来，可以自由组合。这种模块化设计确保优化和新特性能惠及所有基于该框架构建的注意力实现，同时通过编译为高效的 GPU 内核仍能达到最高性能。

### 5 实验评估

我们将 FlashAttention-4 的效率与多种开源和闭源基线进行比较。

#### 注意力基准测试

我们测量了 FlashAttention-4 在不同序列长度和头维度下的运行时间，并与 PyTorch 中的标准实现、FlashAttention-2[^1]、Triton（使用 B200 专用指令 [26]）、Gluon（一种比 Triton 控制更精细的更底层 GPU 编程语言 [25]）以及 cuDNN（针对 B200 GPU 优化的厂商库）进行比较。我们确认 FlashAttention-4 比 cuDNN 9.13 最高快 1.3×，比 Triton 最高快 2.7×。FlashAttention-4 最高达到 1613 TFLOPs/s，约为 B200 GPU 理论最大 TFLOPs/s 的 71%。

[^1]: FlashAttention-3 无法在 B200 上运行。

#### 基准测试设置

我们在 B200 GPU 上针对 BF16 输入，在不同设置（有/无因果掩码，头维度 64、128 以及 (192, 128)）下测量运行时间。序列长度依次取 1k、2k、…、32k，并设置批大小使总 token 数为 32k。隐藏维度设为 2048，头维度为 64 或 128（即 32 个头或 16 个头）。对于 DeepSeek V3 [7] 中使用的 (192, 128) 配置，我们使用 16 个头，查询维度为 192，键/值维度为 128。前向传播的 FLOPs 按 $`4\cdot\text{seqlen}^{2}\cdot\text{head dimension}\cdot\text{number of heads}`$ 计算。使用因果掩码时，将该数值除以 2，因为大约只有一半的元素需要计算。反向传播的 FLOPs 为前向传播 FLOPs 乘以 2.5（因为由于重计算，前向传播有 2 个矩阵乘法，而反向传播有 5 个）。

#### 5.1 前向传播

![前向传播，非因果，头维度 128](./img/FlashAttention-4-fwd-noncausal-hdim128.png)

![前向传播，因果，头维度 128](./img/FlashAttention-4-fwd-causal-hdim128.png)

*图 4：B200（FP16/BF16）上头维度为 128 时的前向传播 TFLOPS。左（上）：非因果注意力。右（下）：因果注意力。在各种序列长度下，FA4 相比 cuDNN 9.13.0 加速 1.1–1.3×，相比 Triton 加速 2.1–2.7×。自我们的实现首次发布以来，更新版本的 cuDNN 已吸收了本文所述的许多技术，性能与 FA4 相近。*

我们在图 4 和图 5 中报告前向传播结果，FlashAttention-4 比 cuDNN 9.13 快 1.1–1.3×，比 Triton 快 2.1–2.7×。对于中长序列（4k 及以上），在不同头维度和因果掩码设置下，FlashAttention-4 始终优于所有基线。因果情形下的收益更大，我们将其归功于“最长处理时间优先”（LPT）调度器。

![前向传播，因果，头维度 (192, 128)](./img/FlashAttention-4-fwd-causal-hdim192-128.png)

*图 5：B200（FP16/BF16）上头维度为 (192, 128)（DeepSeek V3 架构的典型配置）的因果注意力前向传播 TFLOPS：cuDNN 与 FA4 对比。*

#### 5.2 反向传播

![反向传播，非因果，头维度 128](./img/FlashAttention-4-bwd-noncausal-hdim128.png)

![反向传播，因果，头维度 128](./img/FlashAttention-4-bwd-causal-hdim128.png)

*图 6：B200（FP16/BF16）上头维度为 128 时的反向传播 TFLOPS。左（上）：非因果注意力。右（下）：因果注意力。*

我们在图 6 中报告反向传播结果。在长序列和因果掩码设置下，FlashAttention-4 都取得了稳定的加速，证明了我们 2-CTA 反向传播的有效性。

我们还在图 7 中展示了确定性反向传播的性能。得益于精心的 swizzling 和调度，确定性反向传播快得多，最高可达 1-CTA 非确定性反向传播速度的 75%。

![确定性反向传播消融，因果](./img/FlashAttention-4-bwd-det-causal.png)

*图 7：B200（FP16/BF16）上头维度 128 的确定性反向传播消融实验。因果注意力：SPT、逆序 mblock 的 LPT、LPT，以及不做批次/头 swizzle 的朴素方案。*

### 6 讨论与结论

FlashAttention-4 应对的是非对称硬件扩展问题：张量核心快到让主要瓶颈转移到了共享内存流量和指数运算吞吐量上，这促使我们通过算法与内核的协同设计来缓解这些限制。我们围绕完全异步的 MMA 重新设计了流水线，使 softmax 与更大分块的矩阵乘法重叠，并引入了软件模拟指数运算和条件式 softmax 重缩放，以减少非矩阵乘法运算。我们利用张量内存和 2-CTA MMA 模式减少共享内存流量。此外，2-CTA 使得全局原子累加可以重构，将全局原子加的次数减半。FlashAttention-4 完全使用嵌入在 Python 中的 CuTe-DSL 实现，在保留底层控制能力的同时，编译速度比基于 C++ 模板的内核快 20–30×。虽然本文针对 Blackwell GPU 进行优化，但随着算力的增长持续超过非矩阵乘法单元，其中一些算法也可以推广到其他加速器上。

### 致谢

感谢 Together AI、Meta、xAI 和普林斯顿语言与智能研究所（PLI）提供的算力支持。感谢 Schmidt Sciences AI2050 奖学金、Google ML and Systems Junior Faculty Awards 以及 Google Research Scholar 项目的支持。我们还要进一步感谢 NVIDIA 的以下团队：cuDNN、TensorRT-LLM 和 CUTLASS 团队，感谢他们持续的讨论、想法和反馈。

### 参考文献

[1] Michael Bauer, Henry Cook, and Brucek Khailany. CudaDMA: Optimizing GPU Memory Bandwidth via Warp Specialization. In Proceedings of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis, SC '11, New York, NY, USA, 2011. Association for Computing Machinery. ISBN 9781450307710. doi: 10.1145/2063384.2063400. URL <https://doi.org/10.1145/2063384.2063400>.

[2] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. Advances in neural information processing systems, 33:1877–1901, 2020.

[3] Richard J Chen, Chengkuan Chen, Yicong Li, Tiffany Y Chen, Andrew D Trister, Rahul G Krishnan, and Faisal Mahmood. Scaling vision transformers to gigapixel images via hierarchical self-supervised learning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 16144–16155, 2022.

[4] Sylvain Chevillard, Mioara Joldeş, and Christoph Lauter. Sollya: An environment for the development of numerical codes. In Mathematical Software – ICMS 2010, volume 6327 of Lecture Notes in Computer Science, pages 28–31. Springer Berlin Heidelberg, 2010.

[5] Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning, 2023. URL <https://arxiv.org/abs/2307.08691>.

[6] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems, 2022.

[7] DeepSeek-AI. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024.

[8] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2020.

[9] R. L. Graham. Bounds on multiprocessing timing anomalies. SIAM Journal on Applied Mathematics, 17(2):416–429, 1969. doi: 10.1137/0117039.

[10] Mandy Guo, Joshua Ainslie, David Uthus, Santiago Ontanon, Jianmo Ni, Yun-Hsuan Sung, and Yinfei Yang. Longt5: Efficient text-to-text transformer for long sequences. arXiv preprint arXiv:2112.07916, 2021.

[11] Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David J Fleet. Video diffusion models. Advances in Neural Information Processing Systems, 35:8633–8646, 2022.

[12] Jintao Lin, Mingye Luo, Jingwen Zeng, Jianfei Zhai, and Jun Hu. Sageattention2: Efficient attention with thorough outlier smoothing and per-thread int4 quantization. arXiv preprint arXiv:2411.10958, 2024a.

[13] Jintao Lin, Jia Zhang, Haofeng Zheng, Jingwen Zeng, Jianfei Zhai, and Jun Hu. Sageattention: Accurate 8-bit attention for plug-and-play inference acceleration. arXiv preprint arXiv:2410.02367, 2024b.

[14] Jintao Lin, Mingye Luo, Jia Zhang, Zheng Xu, Haofeng Zheng, Jingwen Zeng, Jianfei Zhai, and Jun Hu. Sageattention3: Fast attention on blackwell gpus via fp4 quantization. arXiv preprint arXiv:2505.11594, 2025.

[15] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Hongyuan Liu, Qiang Wang, and Xiaowen Chu. Dissecting the nvidia hopper architecture through microbenchmarking and multiple level analysis. arXiv preprint arXiv:2501.12084, 2025.

[16] Jean-Michel Muller, Nicolas Brunie, Florent de Dinechin, Claude-Pierre Jeannerod, Mioara Joldes, Vincent Lefèvre, Guillaume Melquiond, Nathalie Revol, and Serge Torres. Handbook of Floating-Point Arithmetic. Birkhäuser Boston, 2nd edition, 2018. ISBN 978-3-319-76525-9.

[17] NVIDIA. Nvidia H100 tensor core GPU architecture, 2022.

[18] NVIDIA. CUDA Programming Guide Version 12.4, 2024a. URL <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>.

[19] NVIDIA. Nvidia Blackwell architecture technical brief, 2024b. <https://nvdam.widen.net/s/xqt56dflgh/nvidia-blackwell-architecture-technical-brief>.

[20] NVIDIA. cudnn release notes. <https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html>, 2025.

[21] Nvidia. Nvidia cutlass documentation, 2025. URL <https://docs.nvidia.com/cutlass/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html>.

[22] Baptiste Roziere, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Tal Remez, Jérémy Rapin, et al. Code llama: Open foundation models for code. arXiv preprint arXiv:2308.12950, 2023.

[23] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: Fast and accurate attention with asynchrony and low-precision, 2024. URL <https://arxiv.org/abs/2407.08608>.

[24] Uri Shaham, Elad Segal, Maor Ivgi, Avia Efrat, Ori Yoran, Adi Haviv, Ankit Gupta, Wenhan Xiong, Mor Geva, Jonathan Berant, et al. Scrolls: Standardized comparison over long language sequences. arXiv preprint arXiv:2201.03533, 2022.

[25] Triton Team. Gluon: A lower-level gpu programming language. <https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/01-intro.py>, 2024.

[26] Philippe Tillet, Hsiang-Tsung Kung, and David Cox. Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, pages 10–19, 2019.

[27] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.

### 附录 A 实验与基准测试的补充细节

#### A.1 系统与库

我们在 B100 180GB SXM6（1000W）上进行速度基准测试。先预热 5 次，再重复测试 10 次，取平均耗时。

我们一般使用撰写本文时（2025 年 3 月）各库的最新版本。具体包括：

- CUDA 13.1
- FlashAttention 2.8.3
- Triton 3.6
- PyTorch 2.10.0
- CuTe-DSL 4.4.1

对于 cuDNN，正文中我们与 cuDNN 9.13 以及最新版本 cuDNN 9.19.1.2 进行比较。从 9.13 和 9.14 版本开始 [20]，我们与 cuDNN 团队合作，将 FlashAttention-4 的部分技术引入 cuDNN，让我们的工作惠及尽可能多的从业者。

#### A.2 非因果确定性反向传播

为完整起见，我们在图 8 中给出了不带因果掩码的确定性反向内核的性能数据，并与带因果掩码的结果并列展示。

![确定性反向传播消融，非因果](./img/FlashAttention-4-bwd-det-noncausal.png)

![确定性反向传播消融，因果](./img/FlashAttention-4-bwd-det-causal.png)

*图 8：B200 上头维度 128 的确定性反向传播消融实验。非因果注意力：有批次/头 swizzle 与朴素方案对比。右（下）：因果注意力：SPT、逆序 mblock 的 LPT、LPT，以及不做批次/头 swizzle 的朴素方案。*
