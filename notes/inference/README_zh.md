# 推理优化

中文 | [English](./README.md)

[← 返回首页](../../README_zh.md)

- [深入 SGLang 量化架构：以 W4AFP8 的权重加载与激活再量化为例](./SGLang-Quantization-Architecture.md) · 2026-12-13
  - 同样每 128 个元素一组，为什么权重能直接用分组 scale，DeepEP 发来的 FP8 激活却要再量化？用一组 PyTorch 数据复现两次舍入的差异。

- [在 SGLang 中实现 DeepSeek-R1 W4AFP8 推理：量化、Grouped GEMM 与 DeepEP](./DeepSeek-R1-W4AFP8.md) · 2026-12-13
  - 沿着 SGLang #9598 核算一个专家的权重开销，追踪 DeepEP 两种布局下的地址、有效行数和两次分组 GEMM。

- [SGLang 和 Mooncake 的 KV Cache 机制：存储层级、数据流转、淘汰、传输与调度](./SGLang-Mooncake-KVCache-Mechanisms.md) · 2026-11-28
  - SGLang HiCache 加 Mooncake 端到端共 4 级：GPU 显存、本机 Host 内存、Mooncake 分布式内存池、Mooncake 盘层；SGLang 只认 3 层，盘层属于 L3 内部。笔记按 KV 的一生梳理容量估算、前缀树、L3 的 key 与跨实例共享、各级之间何时搬和怎么搬、淘汰、计算与传输的重叠，以及调度、部署和监控。关键结论：默认 key 只带 TP rank、不带 TP 大小，MHA 模型 TP 不同的实例共用 L3 可能读到错误的 KV；权重更新后旧 KV 也会被命中。所有说法按 SGLang `0d311f2508`、Mooncake `ab259557` 核对过。

- [深入 SGLang PD 分离：KV Cache 传输、内存碎片与性能瓶颈](./SGLang-PD-Disaggregation-Mooncake-Notes.md) · 2026-11-26
  - 在单机 1024 token 的 KV 传输微基准中，分散页从每页 1 个 token 调到 64 个，带宽从 0.7–0.9 提至 41.2 GB/s。文中还对照了两端 TP 不同时的首 token 延迟。

- [Mooncake Transfer Engine 学习笔记：代码结构、调用链、本机测试与 HiCache 链路](./Mooncake-Transfer-Engine-Notes.md) · 2026-11-23
  - 按“一次 write 从 Python 到网卡再回到 COMPLETED”的顺序读经典 TE：数据结构、数据面主链、控制面握手，并对照 TENT 的取舍。本机单卡回环实测显存和 DRAM 的 RDMA 读写都约 50 GB/s，即 400Gb/s 网卡线速；最后梳理 SGLang HiCache 经 Mooncake Store 用 TE 读写 L3 的链路和 key 格式。所有说法按 Mooncake `30126135`、SGLang `f5149f367b` 核对过。

- [Mooncake Transfer Engine 源码阅读术语手册](./Mooncake-Transfer-Engine-Glossary.md) · 2026-11-20
  - 读 Transfer Engine 源码前要懂的硬件、网络、RDMA verbs 和 TE 自身术语，每个配通俗解释和例子。关键一点：TE 的 RDMA 数据面是单边 WRITE/READ，接收端 CPU 全程不参与，“数据到了”要靠另一条消息通知。附一次 RDMA WRITE 从 `submitTransfer` 经 `ibv_post_send` 到 CQ 完成的调用链。

- [Mooncake 与 SGLang：围绕 KVCache 的架构梳理](./Mooncake-SGLang-KVCache-Architecture.md) · 2026-11-13
  - 论文论证 KVCache 值得跨机复用：8×A800 机器加载带宽约 6 GB/s 即可，但单机放得下的缓存在多数负载下拿不到理论最高命中率（论文中为 40%～66%）的一半，需要分布式池。SGLang 用 Transfer Engine 做 PD 传输、用 Mooncake Store 做 HiCache L3。对照当前代码，论文的 Algorithm 1 没有开源实现：路由器只按前缀匹配和负载选实例，不估算 TTFT。

- [DeepSeek V4.1 Flash 推理部署 Q&A：DeepInfer 官方文档全文翻译](./DeepSeek-V4.1-Flash-Inference-Deployment-QA.md) · 2026-10-20
  - DeepSeek 官方的线上部署细节：单集群每天 155 万亿 tokens；Prefill 用 8 卡机器、尽量小的 EP，Decode 用 64–128 卡超节点做 Wide-EP，Block KVCache 存在约 100 PiB 的独立 3FS 集群上（TTL 3–7 天）。另含 EPLB 与 DP 负载均衡参数、SWA Bounded Replay 的命中与重算、DSpark 变长验证（生产点吞吐 +4–7%）。

- [FlashAttention-4：面向非对称硬件扩展的算法与内核流水线协同设计（论文全文翻译）](./FlashAttention-4.md) · 2026-03-05
  - Blackwell 上张量核心算力翻倍，但指数单元和共享内存带宽没变，注意力的瓶颈转到了 softmax 和共享内存上。FA4 用完全异步的 MMA 重排前向和反向流水线，在 FMA 单元上用多项式模拟部分指数运算，只在最大值涨幅超过阈值时才重缩放，反向用 2-CTA MMA 把共享内存流量降到只比 MMA 多约 5%、全局原子加减半。B200、BF16 下最高 1613 TFLOPs/s（71% 利用率），比 cuDNN 9.13 最高快 1.3 倍、比 Triton 快 2.7 倍；全用 CuTe-DSL 编写，编译快 22–32 倍。原文为 CC BY-NC-SA 4.0，本译文同样仅限非商业使用。

- [Mooncake：以更多存储换取更少计算（FAST 2025 论文全文翻译）](./Mooncake-KVCache-Centric-Serving.md) · 2025-02-25
  - 将预填充／解码分离与全局 KVCache 复用结合：真实对话轨迹中，满足 SLO 的有效请求比例提高 59%–498%；全局缓存命中率最高为本地缓存的 2.36 倍，预填充计算时间最多减少 48%。含全部图表、算法和参考文献，区分生产统计与回放实验。

- [FlashAttention-3：借助异步与低精度实现快速且精确的注意力（论文全文翻译）](./FlashAttention-3-Fast-and-Accurate-Attention.md) · 2024-07-11
  - 针对 Hopper GPU 重新设计 FlashAttention：warp 特化把 TMA 加载和 WGMMA 计算分给不同 warpgroup，乒乓调度和两级流水线把 softmax 藏在异步 GEMM 之下，FP8 用分块量化加 Hadamard 非相干处理。H100 上 FP16 前向比 FlashAttention-2 快 1.5–2.0 倍、最高 740 TFLOPs/s（75% 利用率），FP8 接近 1.2 PFLOPs/s，FP8 误差比逐张量量化低 2.6 倍。含全部图表、4 个算法、SASS 分析和附录。

- [Flash-Decoding: 长上下文推理加速](./Flash-Decoding.md) · 2023-10-12
  - 推理时 Query Length 只有 1，Batch 维度并行不起来；那就去并行 KV Cache 的序列长度维度，长序列解码最高快 8 倍。

- [FlashAttention-2：通过更好的并行与工作划分加速注意力（通俗解读）](./FlashAttention-2.md) · 2023-07-17
  - FlashAttention 只用到 A100 理论算力的 25–40%，瓶颈在 GPU 上的工作划分。FlashAttention-2 推迟 softmax 归一化、只存 logsumexp，以减少非矩阵乘法运算；沿序列长度并行，以填满 SM；warp 改按 Q 切分，免去共享内存同步。结果比 FlashAttention 快约 2 倍，前向最高达到理论峰值的 73%，GPT 风格模型训练最高 225 TFLOPs/s（MFU 72%），收益集中在 8k 长上下文。笔记还列出论文 v1 的几处笔误，其中在线 softmax 的重缩放系数多了一个求逆，已对照官方 kernel 核对。

- [FlashAttention：具备 IO 感知的快速且内存高效的精确注意力（通俗解读）](./FlashAttention.md) · 2022-05-27
  - 注意力的瓶颈是显存读写，不是浮点运算：标准实现要把 $`N \times N`$ 的中间矩阵在显存里搬三趟。FlashAttention 用分块、在线 softmax 和重计算把它留在片上，运算次数反而多了 13%，显存读写降到约 1/9，实测快 5.7 倍，而且结果精确、不是近似。省下的内存让上下文从 1K 加到 4K，困惑度改善 0.7 的同时仍比 Megatron 快 30%，并首次在 Path-X（16K）上超过随机水平。笔记逐步展开在线 softmax 的合并恒等式、定理 1 的归纳证明和反向那个 $`D_i = do_i^\top o_i`$ 的关键化简，附三段可运行的复算脚本（归纳不变式与块顺序无关、按 IO 模型逐条计数、块稀疏与蝶形块图直径），并列出原文 18 处笔误。几个自己算出来的结论：头维度 128、SRAM 较小时 IO 优势会反转到 0.68 倍；反向/前向耗时比约 2.5 由运算次数而非 IO 决定；交换循环顺序后 IO 同阶但常数更小；命题 3 的下界缺口由 2024 年两篇后续工作补上。
