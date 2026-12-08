# FlashAttention-2：通过更好的并行与工作划分加速注意力

中文 | [English](./FlashAttention-2_en.md)

- **原文链接**: [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691v1)
- **论文**: [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- **官方资料**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- **发布日期**: 2023-07-17
- **范围**: 按 arXiv v1 写的通俗解读，不是全文翻译。作者是 Tri Dao（普林斯顿大学、斯坦福大学）。第 1–5 节的数字都取自论文，第 5 节另对照了官方 kernel 代码，第 6 节的后续进展各附来源。三张图是按论文内容重画的示意图。

## 一句话版本

FlashAttention 已经把注意力的显存读写降了下来，却只用上 A100 理论算力的 25–40%。FlashAttention-2 发现问题出在 GPU 上的工作怎么分，于是少做非矩阵乘法运算、沿序列长度并行、换一种 warp 切法，结果比 FlashAttention 快约 2 倍：前向最高达到理论峰值的 73%，端到端训练 GPT 风格模型最高 225 TFLOPs/s。

## 1. 先认识几个词

| 词 | 意思 |
| --- | --- |
| HBM 与 SRAM | GPU 的两级存储。HBM 就是显存，容量大（A100 为 40–80GB）但带宽有限（1.5–2.0TB/s）；SRAM 即共享内存，在芯片上，每个 SM 只有 192KB，带宽估计约 19TB/s。 |
| SM | 流式多处理器，GPU 上真正执行计算的单元，A100 有 108 个。 |
| 线程块（thread block） | 一个 kernel 的工作被切成许多线程块，每个线程块被调度到一个 SM 上运行。 |
| warp | 线程块里每 32 个线程为一组。同一 warp 内的线程可以用 shuffle 指令直接交换数据，不同 warp 之间只能经共享内存交换。 |
| 占用率（occupancy） | GPU 资源被用上的比例。线程块太少、填不满所有 SM 时，占用率就低。 |
| 非矩阵乘法 FLOPs | 取指数、取最大值、求和、缩放这类逐元素运算。Tensor Core 只加速矩阵乘法，所以这类运算慢得多。 |
| logsumexp | 一行 softmax 的统计量 $`L = m + \log \ell`$，$`m`$ 是该行最大值，$`\ell`$ 是指数和。有了它，反向时可以直接算出 $`P = \exp(S - L)`$。 |
| split-K | 把矩阵乘法的累加维度切给多个 warp，各自算出部分和，最后再加起来。 |

## 2. 它想解决什么问题

### 2.1 FlashAttention 已经做对了什么

标准注意力先算 $`S = QK^\top`$ 并写回显存，再读出来做 softmax 得到 $`P`$ 并写回显存，最后算 $`O = PV`$。$`S`$ 和 $`P`$ 都是 $`N \times N`$ 的矩阵，序列一长，显存占用和读写量都按 $`N^2`$ 增长，而这几步大多受限于显存带宽。

FlashAttention 的做法是分块（tiling）：把 Q、K、V 切成小块搬进 SRAM，在片上算完一块的注意力就更新输出，$`S`$ 和 $`P`$ 从不写回显存。softmax 需要整行的最大值和指数和，FlashAttention 用在线 softmax（online softmax）解决：每处理一块就更新这两个统计量，并按新的最大值把之前的结果重新缩放，最终结果和一次算完完全相同，没有近似。反向传播则在片上重新算出 $`S`$ 和 $`P`$，不必把它们存下来。

这样换来了 2–4 倍的实际运行加速和最高 10–20 倍的内存节省，内存占用从与 $`N^2`$ 成正比降到与 $`N`$ 成线性。

### 2.2 剩下的问题：GPU 只用上了一小半

FlashAttention 比标准实现快，但离硬件上限还很远：A100 上前向只达到理论最大 FLOPs/s 的 30–50%，反向只有 25–35%，而优化过的矩阵乘法（GEMM）能达到 80–90%。

作者通过性能剖析发现，问题出在 GPU 上的工作划分：一是线程块不够多，SM 填不满，占用率低；二是同一线程块里的 warp 要经共享内存交换中间结果，产生了不必要的读写。FlashAttention-2 针对这两点，再加上减少非矩阵乘法运算，一共做了三处改动。

## 3. 三处改动

### 3.1 少做非矩阵乘法运算

A100 上 FP16/BF16 矩阵乘法的理论吞吐是 312 TFLOPs/s，而 FP32 非矩阵乘法运算只有 19.5 TFLOPs/s，相当于每个非矩阵乘法 FLOP 的代价是矩阵乘法 FLOP 的 16 倍。这类运算在总量里占比不大，却可能占掉不少时间，所以要尽量少做。

FlashAttention-2 对在线 softmax 做了两处调整，输出不变：

1. **推迟归一化**。FlashAttention 每处理一个 K、V 块，都要把输出按当前的指数和 $`\ell`$ 重新归一化。FlashAttention-2 改为维护一个未归一化的输出 $`\tilde{O}`$，行最大值变大时只乘一个修正系数，等所有块处理完，最后除一次 $`\ell`$。
2. **只存 logsumexp**。FlashAttention 要为反向传播同时保存每行的最大值 $`m`$ 和指数和 $`\ell`$；FlashAttention-2 只存 $`L = m + \log \ell`$ 一个量。

第 $`j`$ 个 K、V 块到来时，一个 Q 行块的更新如下（指数逐元素计算，向量按行广播）：

```math
\begin{aligned}
m^{(j)} &= \max\big(m^{(j-1)},\ \mathrm{rowmax}(S^{(j)})\big) \\
\tilde{P}^{(j)} &= \exp\big(S^{(j)} - m^{(j)}\big) \\
\ell^{(j)} &= e^{m^{(j-1)} - m^{(j)}}\,\ell^{(j-1)} + \mathrm{rowsum}\big(\tilde{P}^{(j)}\big) \\
\tilde{O}^{(j)} &= \mathrm{diag}\big(e^{m^{(j-1)} - m^{(j)}}\big)\,\tilde{O}^{(j-1)} + \tilde{P}^{(j)} V_j
\end{aligned}
```

所有块处理完后，输出 $`O = \mathrm{diag}(\ell)^{-1}\,\tilde{O}`$，同时写出 $`L = m + \log \ell`$ 供反向使用。

带因果掩码（自回归语言模型）时还能再省两处：列索引全部大于行索引的块可以整块跳过，序列较长时这类块约占一半，比不带掩码的注意力快约 1.7–1.8 倍；行索引全部大于列索引的块不必施加掩码，假设块是方形的，每一行只有 1 个块需要掩码。

### 3.2 沿序列长度并行

FlashAttention 第一版只在批大小和头数两个维度上并行：一个线程块负责一个注意力头，共有“批大小 × 头数”个线程块。A100 有 108 个 SM，这个数大约在 80 以上时，GPU 基本能被填满。可序列一长，批大小和头数往往就小了，线程块不够，很多 SM 闲着。

FlashAttention-2 把循环顺序换了过来：外层循环遍历 Q 的行块，内层循环遍历 K、V 的列块。不同行块的计算彼此独立，于是每个行块交给一个线程块，序列长度也成了并行维度，线程块之间不需要通信。论文说明，交换循环顺序和沿序列长度并行这两个想法，最早由 Phil Tillet 在 Triton 的注意力实现中提出并实现。

反向传播反过来：每个线程块负责一个 K、V 列块，内层循环遍历所有行块，算出自己那一块的 $`dK`$、$`dV`$。不同列块之间唯一要共享的是 $`dQ`$，因为每个列块都要往所有行的 $`dQ`$ 里加一份，所以用原子加（atomic add）在 HBM 上累加。

![FlashAttention-2 的线程块并行方式](./img/FlashAttention-2-parallelism.png)

*图 1：前向（a）中每个线程块负责注意力矩阵的一个行块，彼此独立；反向（b）中每个线程块负责一个列块，各自往同一份 dQ 里累加。按论文图 2 重画。*

### 3.3 换一种 warp 切法

一个线程块通常有 4 或 8 个 warp，块内的工作还要再分给它们。

FlashAttention 用的是 split-K：所有 warp 共用 Q 块，K 和 V 切给 4 个 warp。每个 warp 算出 $`QK^\top`$ 的若干列，再乘上对应的 V 切片，得到的只是输出的部分和；4 个 warp 必须把部分和写进共享内存、同步、再加起来。这些共享内存读写拖慢了前向。

FlashAttention-2 改为把 Q 切给 4 个 warp，K 和 V 由所有 warp 共用。每个 warp 算出 $`QK^\top`$ 的若干行，乘上共用的 V，直接得到输出的对应行，warp 之间不需要任何通信。softmax 本来就按行计算，按行切分后，每个 warp 也能独立算完自己那几行的最大值和指数和。

反向传播同样尽量避开 split-K，但 $`Q, K, V, O, dO, dQ, dK, dV`$ 之间的依赖更复杂，仍需要一些同步。

![前向传播中 warp 之间的工作划分](./img/FlashAttention-2-warp-partitioning.png)

*图 2：（a）FlashAttention 按 K、V 切分，4 个 warp 各得一份部分和，要经共享内存同步后相加；（b）FlashAttention-2 按 Q 切分，每个 warp 直接写出自己的输出行。按论文图 3 重画。*

### 3.4 块大小与 MQA/GQA

块越大，共享内存读写越少，但需要的寄存器和共享内存也越多；超过某个大小，寄存器溢出（register spilling）会明显变慢，或者共享内存不够，kernel 根本跑不起来。论文按头维度 $`d`$ 和设备的共享内存大小，从 $`\{64, 128\} \times \{64, 128\}`$ 这 4 种块大小里手动挑选，并把自动调优留作未来工作。

多查询注意力（MQA）和分组查询注意力（GQA）让多个查询头共用同一组键值头，以缩小推理时的 KV cache。FlashAttention-2 不真的复制键值头，而是在计算时改写头的索引；反向时再把这些被隐式复制的头上的 $`dK`$、$`dV`$ 加回去。

## 4. 效果如何

### 4.1 注意力算子本身

测试在 A100 80GB SXM4 上进行：序列长度从 512 到 16k，批大小随之调整，使 token 总数固定为 16k；隐藏维度 2048，头维度 64 或 128（对应 32 或 16 个头），分别测有无因果掩码。前向 FLOPs 按 $`4 \cdot \mathrm{seqlen}^2 \cdot \mathrm{headdim} \cdot \mathrm{heads}`$ 计算，带因果掩码时除以 2；反向按前向的 2.5 倍计算，因为前向有 2 次矩阵乘法，反向因重计算有 5 次。

主要结果：

- 比 FlashAttention 快 1.7–3.0 倍，比 Triton 版 FlashAttention 快 1.3–2.5 倍，比 PyTorch 标准实现快 3–10 倍。
- 比 FlashAttention 和 xformers 中的 cutlass 实现快约 2 倍；和 Triton 版相比，前向快 1.3–1.5 倍，反向快约 2 倍。
- 前向最高达到理论峰值的 73%，即 230 TFLOPs/s；反向最高达到理论峰值的 63%。
- 同一份实现直接跑在 H100 上，不用 TMA、第四代 Tensor Core 等新特性，最高 335 TFLOPs/s；作者估计用上新指令还能再快 1.5–2 倍。

### 4.2 端到端训练

在 8 张 A100 80GB SXM 上训练 1.3B 和 2.7B 参数的 GPT 风格模型，上下文 2k 或 8k，每张 GPU 的训练吞吐（TFLOPs/s）见论文表 1：

| 模型 | 不用 FlashAttention | FlashAttention | FlashAttention-2 |
| --- | --- | --- | --- |
| GPT3-1.3B，2k 上下文 | 142 | 189 | 196 |
| GPT3-1.3B，8k 上下文 | 72 | 170 | 220 |
| GPT3-2.7B，2k 上下文 | 149 | 189 | 205 |
| GPT3-2.7B，8k 上下文 | 80 | 175 | 225 |

![GPT 风格模型的端到端训练吞吐](./img/FlashAttention-2-training-throughput.png)

*图 3：8×A100 上的训练吞吐，虚线是 A100 FP16/BF16 矩阵乘法的理论峰值 312 TFLOPs/s。数据取自论文表 1。*

几点读法：

- 最高 225 TFLOPs/s，即 72% 的模型 FLOPs 利用率（MFU）。
- 收益集中在长上下文：8k 上下文时比 FlashAttention 快 1.29 倍，比不用 FlashAttention 快 2.8–3.1 倍；2k 上下文时只比 FlashAttention 快 4–8%。论文正文所说的“快 1.3 倍”对应的是 8k 的情形。
- FLOPs 沿用 Megatron-LM 的公式 $`6 \cdot \mathrm{seqlen} \cdot \mathrm{params} + 12 \cdot \mathrm{layers} \cdot \mathrm{hidden} \cdot \mathrm{seqlen}^2`$，第二项是注意力。带因果掩码时实际只算约一半的注意力，作者为与文献保持一致没有减半，利用率是按这个口径算的。

## 5. 读原文时要注意的几处

下面几处是论文 v1 的笔误，不影响结论，但照着公式写代码时容易踩坑：

- **算法 1 第 10 行的重缩放系数多了一个求逆**。原文写作 $`\mathrm{diag}(e^{m^{(j-1)} - m^{(j)}})^{-1}\,O^{(j-1)}`$。新的行最大值满足 $`m^{(j)} \ge m^{(j-1)}`$，旧输出应当乘以 $`e^{m^{(j-1)} - m^{(j)}} \le 1`$，而不是除以它。官方 kernel 也是这么做的：[`softmax.h`](https://github.com/Dao-AILab/flash-attention/blob/d4b584161c398b2c7076829bb8753505b274f9f9/csrc/flash_attn/src/softmax.h#L157-L160) 先算 `scores_scale = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2)`，再用它去乘指数和与累加的输出。
- **两块推导里有同样的问题**。3.1.1 节 $`\tilde{O}^{(2)}`$ 的系数应为 $`\mathrm{diag}(e^{m^{(1)} - m^{(2)}})`$，不带求逆；2.3 节推导 FlashAttention 时，$`O^{(2)}`$ 前的系数 $`\mathrm{diag}(\ell^{(1)}/\ell^{(2)})^{-1}`$ 应为 $`\mathrm{diag}(\ell^{(1)}/\ell^{(2)})\,\mathrm{diag}(e^{m^{(1)} - m^{(2)}})`$。本文 3.1 节的公式已按正确写法给出。
- **4.2 节有一处笔误**。原文写“比 FlashAttention-2 快 1.3 倍”，按表 1 应为比 FlashAttention 快。
- **算法 2 第 4 行的维度写错了**。原文写 $`D \in \mathbb{R}^d`$，但 $`D`$ 是 $`dO \circ O`$ 逐行求和的结果，每行一个数，应为 $`D \in \mathbb{R}^N`$。
- **因果掩码那句的行列说反了**。3.1.1 节原文说，行索引保证严格小于列索引的块不必施加掩码。按论文自己的定义，$`j > i`$ 的元素被设为 $`-\infty`$，这样的块其实整块都被遮住，正是第一条里直接跳过的那一半；不必施加掩码的是行索引全部大于列索引的块。本文 3.1 节按后一种写法。
- **缩放因子写成了 $`1/d`$**。脚注 2 说 $`QK^\top`$ 通常乘以 $`1/d`$，PDF 和 arXiv HTML 版都是这样写的，惯例是 $`1/\sqrt{d}`$。

## 6. 后来怎么样了

- **进入 PyTorch**：PyTorch 2.2（2024-01-30 发布）把 FlashAttention-2 集成进 `torch.nn.functional.scaled_dot_product_attention`，官方称 SDPA 因此快了约 2 倍（[PyTorch 2.2 发布博客](https://pytorch.org/blog/pytorch2-2/)）。
- **硬件与数据类型**：按官方仓库 README，CUDA 版 FlashAttention-2 支持 Ampere、Ada、Hopper 架构的 GPU（如 A100、RTX 3090、RTX 4090、H100），数据类型为 fp16 和 bf16，头维度最高 256（[README](https://github.com/Dao-AILab/flash-attention/blob/d4b584161c398b2c7076829bb8753505b274f9f9/README.md)）。
- **FlashAttention-3**：论文最后计划的 H100 优化（TMA、第四代 Tensor Core、FP8）后来成了 FlashAttention-3（[arXiv:2407.08608](https://arxiv.org/abs/2407.08608)，2024-07-11，本仓库有[全文翻译](./FlashAttention-3-Fast-and-Accurate-Attention.md)）。它指出 FlashAttention-2 在 H100 上的利用率只有 35%；FlashAttention-3 的 FP16 前向比 FlashAttention-2 快 1.5–2.0 倍，最高 740 TFLOPs/s（75% 利用率），FP8 接近 1.2 PFLOPs/s。
- **FlashAttention-4**：官方仓库 README 说明 FlashAttention-4 用 CuTeDSL 编写，针对 Hopper 和 Blackwell GPU（如 H100、B200）优化（[arXiv:2603.05451](https://arxiv.org/abs/2603.05451)，2026-03-05，本仓库有[全文翻译](./FlashAttention-4.md)）。
- **推理端**：沿序列长度并行的思路后来被用到了解码阶段。查询长度只有 1 时，[Flash-Decoding](./Flash-Decoding.md) 改为沿 KV cache 的长度切分，再合并各块的结果。
