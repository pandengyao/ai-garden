# 🌱 ai-garden

[中文](./README_zh.md) | English

> My AI digital garden: research, reading and thinking about AI, recorded here bit by bit.

Notes are grouped into topic folders. Each topic has an index page that lists all its notes with a summary of their conclusions. Every note is written in Chinese first, with a line-for-line English version, and opens with its source and date.

## Topics

| Topic | What's inside |
| --- | --- |
| [Agents](./notes/agent/README.md) | LoongSage · Agent harness survey · MCP primer |
| [Distillation](./notes/distillation/README.md) | On-policy distillation (OPD) and on-policy self-distillation (OPSD): a quarterly literature review, full translations of a blog post and papers, and plain-language paper explainers |
| [Fundamentals](./notes/fundamentals/README.md) | MoE EPLB · Positional encoding illustrated · entropy, cross entropy and KL divergence |
| [Inference](./notes/inference/README.md) | W4AFP8 · Mooncake and KVCache reuse · DeepSeek V4.1 Flash deployment · FlashAttention-2, FlashAttention-3 and FlashAttention-4 · Flash-Decoding |
| [LLM APIs](./notes/llm_api/README.md) | Free and low-cost LLM APIs: quotas, prices and setup |
| [Multimodal](./notes/multimodal/README.md) | Free and low-cost TTS and text-to-image · Gemini 3 Pro Image |
| [Scaling Laws](./notes/scaling_laws/README.md) | Kaplan, Chinchilla, and scaling laws for finetuning and distillation |
| [Self-Improvement](./notes/self_improvement/README.md) | Recursive self-improvement (RSI): literature review and recent-paper tracking |
| [Training Data](./notes/training_data/README.md) | CoT data synthesis review · OpenThoughts data recipes · agent trajectory refinement · MMAT-1M |

## Recent Updates

Dates are when the notes were added.

- 2026-12-13 · Inference: [Inside SGLang Quantization: Weight Loading and FP8 Requantization in W4AFP8 MoE](./notes/inference/SGLang-Quantization-Architecture_en.md)
- 2026-12-13 · Agents: [Which Tokens Count Toward the Loss After a Partial Rollout?](./notes/agent/LoongSage-Partial-Rollout_en.md)
- 2026-12-13 · Agents: [Token-In, Token-Out in Multi-Turn RL: When to Reuse a Prefix](./notes/agent/LoongSage-TITO_en.md)
- 2026-12-13 · Fundamentals: [Training-Side MoE Load Balancing: Expert Replication, Gradient Reduction and Optimizer State](./notes/fundamentals/Training-Side-EPLB_en.md)
- 2026-12-13 · Inference: [Implementing W4AFP8 Inference for DeepSeek-R1 in SGLang](./notes/inference/DeepSeek-R1-W4AFP8_en.md)
- 2026-12-08 · Inference: [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Plain-Language Explainer)](./notes/inference/FlashAttention_en.md)
- 2026-12-08 · Inference: [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (Plain-Language Explainer)](./notes/inference/FlashAttention-2_en.md)
- 2026-12-08 · Inference: [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (Full Paper Translation)](./notes/inference/FlashAttention-3-Fast-and-Accurate-Attention_en.md)
- 2026-12-08 · Inference: [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (Full Paper Translation)](./notes/inference/FlashAttention-4_en.md)
- 2026-11-28 · Inference: [KV Cache Mechanisms in SGLang and Mooncake: Storage Tiers, Data Movement, Eviction, Transfer and Scheduling](./notes/inference/SGLang-Mooncake-KVCache-Mechanisms_en.md)

## License

Note content is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and code in this repo under [MIT](./LICENSE). Copyright of the cited originals stays with their authors.
