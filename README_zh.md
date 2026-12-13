# 🌱 ai-garden

中文 | [English](./README.md)

> 我的 AI 数字花园：对 AI 的调研、阅读与思考，都慢慢记录在这里。

笔记按主题分目录，每个主题有一个索引页，列出全部笔记和结论摘要。每篇笔记先写中文，再配一份逐行对应的英文版，开头注明来源和日期。

## 主题

| 主题 | 内容 |
| --- | --- |
| [智能体](./notes/agent/README_zh.md) | LoongSage · Agent harness 调研 · MCP 入门 |
| [蒸馏](./notes/distillation/README_zh.md) | on-policy 蒸馏（OPD）与 on-policy 自蒸馏（OPSD）：季度论文调研、博客与论文全文翻译、单篇论文通俗解读 |
| [基础概念](./notes/fundamentals/README_zh.md) | MoE EPLB · 位置编码图解 · 熵、交叉熵与 KL 散度 |
| [推理优化](./notes/inference/README_zh.md) | W4AFP8 · Mooncake 与 KVCache 复用 · DeepSeek V4.1 Flash 线上部署 · FlashAttention-2、FlashAttention-3 与 FlashAttention-4 · Flash-Decoding |
| [模型 API](./notes/llm_api/README_zh.md) | 免费与低价大模型 API 的额度、价格与接入 |
| [多模态](./notes/multimodal/README_zh.md) | 免费与低价 TTS 和文生图 · Gemini 3 Pro Image |
| [缩放规律](./notes/scaling_laws/README_zh.md) | Kaplan、Chinchilla，以及微调与蒸馏的缩放规律 |
| [自我改进](./notes/self_improvement/README_zh.md) | 递归自我改进（RSI）文献综述与近期论文追踪 |
| [训练数据](./notes/training_data/README_zh.md) | 思维链数据合成综述 · OpenThoughts 数据配方 · 智能体轨迹精炼 · MMAT-1M |

## 最近更新

日期为收录日期。

- 2026-12-13 · 推理优化：[深入 SGLang 量化架构：以 W4AFP8 的权重加载与激活再量化为例](./notes/inference/SGLang-Quantization-Architecture.md)
- 2026-12-13 · 智能体：[长轨迹跨过权重更新后，哪些 token 还该训练？](./notes/agent/LoongSage-Partial-Rollout.md)
- 2026-12-13 · 智能体：[多轮 RL 中的 TITO：何时复用前缀，何时重新分段？](./notes/agent/LoongSage-TITO.md)
- 2026-12-13 · 基础概念：[训练侧 MoE 负载均衡：专家复制、梯度归并与优化器状态](./notes/fundamentals/Training-Side-EPLB.md)
- 2026-12-13 · 推理优化：[在 SGLang 中实现 DeepSeek-R1 W4AFP8 推理：量化、Grouped GEMM 与 DeepEP](./notes/inference/DeepSeek-R1-W4AFP8.md)
- 2026-12-08 · 推理优化：[FlashAttention：具备 IO 感知的快速且内存高效的精确注意力（通俗解读）](./notes/inference/FlashAttention.md)
- 2026-12-08 · 推理优化：[FlashAttention-2：通过更好的并行与工作划分加速注意力（通俗解读）](./notes/inference/FlashAttention-2.md)
- 2026-12-08 · 推理优化：[FlashAttention-3：借助异步与低精度实现快速且精确的注意力（论文全文翻译）](./notes/inference/FlashAttention-3-Fast-and-Accurate-Attention.md)
- 2026-12-08 · 推理优化：[FlashAttention-4：面向非对称硬件扩展的算法与内核流水线协同设计（论文全文翻译）](./notes/inference/FlashAttention-4.md)
- 2026-11-28 · 推理优化：[SGLang 和 Mooncake 的 KV Cache 机制：存储层级、数据流转、淘汰、传输与调度](./notes/inference/SGLang-Mooncake-KVCache-Mechanisms.md)

## License

笔记内容采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，仓库内代码采用 [MIT](./LICENSE)。引用的原文版权归原作者所有。
