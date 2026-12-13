# Inference

[中文](./README_zh.md) | English

[← Back to home](../../README.md)

- [Inside SGLang Quantization: Weight Loading and FP8 Requantization in W4AFP8 MoE](./SGLang-Quantization-Architecture_en.md) · 2026-12-13
  - Why the W4AFP8 kernel accepts group scales for weights but requantizes incoming FP8 activations, with a PyTorch example of double rounding.

- [Implementing W4AFP8 Inference for DeepSeek-R1 in SGLang](./DeepSeek-R1-W4AFP8_en.md) · 2026-12-13
  - A byte count for one expert and a trace through the two grouped GEMMs in SGLang #9598 explain how DeepEP layout affects addressing and work.

- [KV Cache Mechanisms in SGLang and Mooncake: Storage Tiers, Data Movement, Eviction, Transfer and Scheduling](./SGLang-Mooncake-KVCache-Mechanisms_en.md) · 2026-11-28
  - SGLang HiCache plus Mooncake gives 4 tiers end to end: GPU memory, local host memory, the Mooncake distributed memory pool and the Mooncake disk tier; SGLang itself sees only 3, with the disk tier inside L3. The note follows a KV entry through capacity sizing, the radix tree, L3 keys and cross-instance sharing, when and how data moves between tiers, eviction, compute-transfer overlap, and scheduling, deployment and monitoring. Key findings: the default key carries the TP rank but not the TP size, so MHA instances with different TP sharing one L3 can read wrong KV, and stale KV is still hit after a weight update. Every claim was checked against SGLang `0d311f2508` and Mooncake `ab259557`.

- [Understanding SGLang PD Disaggregation: KV Transfer, Fragmentation and Performance](./SGLang-PD-Disaggregation-Mooncake-Notes_en.md) · 2026-11-26
  - In a single-host 1024-token KV transfer microbenchmark with scattered pages, bandwidth rose from 0.7–0.9 to 41.2 GB/s as tokens per page increased from 1 to 64. The article also examines time to first token under mismatched TP.

- [Mooncake Transfer Engine Study Notes: Code Structure, Call Chain, Local Testing and the HiCache Path](./Mooncake-Transfer-Engine-Notes_en.md) · 2026-11-23
  - Reads classic TE in the order of one write going from Python to the NIC and back to COMPLETED: data structures, the data-path main chain, the control-path handshake, and how TENT differs. On one machine with a single NIC in loopback, RDMA reads and writes to both GPU memory and DRAM reach about 50 GB/s, the line rate of the 400Gb/s NIC. It ends with how SGLang HiCache reads and writes L3 through Mooncake Store and TE, and the L3 key format. Every claim was checked against Mooncake `30126135` and SGLang `f5149f367b`.

- [Mooncake Transfer Engine Source Code Reading Glossary](./Mooncake-Transfer-Engine-Glossary_en.md) · 2026-11-20
  - The hardware, networking, RDMA verbs and TE-specific terms you need before reading the Transfer Engine source, each with a plain explanation and an example. The key point: TE's RDMA data path is one-sided WRITE/READ, the receiver's CPU never takes part, and "the data has arrived" has to come in a separate message. Includes the call chain of one RDMA WRITE from `submitTransfer` through `ibv_post_send` to the CQ completion.

- [Mooncake and SGLang: An Architecture Walkthrough Centered on KVCache](./Mooncake-SGLang-KVCache-Architecture_en.md) · 2026-11-13
  - The paper argues KVCache is worth reusing across machines: about 6 GB/s of load bandwidth suffices on an 8×A800 machine, but a cache that fits on one machine reaches less than half of the theoretical maximum hit rate (40%–66% in the paper) on most workloads, so a distributed pool is needed. SGLang uses Transfer Engine for PD transfer and Mooncake Store as the HiCache L3. Checked against the current code, the paper's Algorithm 1 has no open-source implementation: the routers pick instances by prefix match and load only, without estimating TTFT.

- [DeepSeek V4.1 Flash Inference Deployment Q&A: the official DeepInfer doc, with a full Chinese translation](./DeepSeek-V4.1-Flash-Inference-Deployment-QA_en.md) · 2026-10-20
  - DeepSeek's own production deployment details: a single cluster serves 155 trillion tokens per day; prefill runs on 8-GPU machines with the smallest EP that fits, decode on 64–128-GPU supernodes with Wide-EP, and the block KV cache lives on a dedicated 3FS cluster of about 100 PiB (3–7 day TTL). Also covers EPLB and DP load-balancing settings, SWA bounded replay hits and recomputation, and DSpark variable-length verification (+4–7% throughput at the production operating point).

- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (Full Paper Translation)](./FlashAttention-4_en.md) · 2026-03-05
  - On Blackwell the tensor cores doubled but the exponential unit and shared-memory bandwidth did not, so attention's bottleneck moved to softmax and shared memory. FA4 reorders the forward and backward pipelines around fully asynchronous MMA, emulates part of the exponentials with a polynomial on the FMA units, rescales only when the max grows past a threshold, and in the backward pass uses 2-CTA MMA to cut shared-memory traffic to only about 5% above MMA and halve the global atomic adds. On B200 with BF16 it reaches up to 1613 TFLOPs/s (71% utilization), up to 1.3 times faster than cuDNN 9.13 and 2.7 times faster than Triton; written entirely in CuTe-DSL, it compiles 22–32 times faster. The original is CC BY-NC-SA 4.0, and this translation is likewise for non-commercial use only.

- [Mooncake: Trading Storage for Computation (FAST 2025 Full Paper Translation)](./Mooncake-KVCache-Centric-Serving_en.md) · 2025-02-25
  - Combines prefill/decoding disaggregation with global KVCache reuse: effective request fractions improve by 59%–498% on real conversation traces; global caching reaches up to 2.36 times the local hit rate and saves up to 48% of prefill computation. Includes all figures, tables, algorithms, and references, distinguishing production statistics from replay experiments.

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (Full Paper Translation)](./FlashAttention-3-Fast-and-Accurate-Attention_en.md) · 2024-07-11
  - Redesigns FlashAttention for Hopper GPUs: warp specialization gives TMA loads and WGMMA compute to separate warpgroups, pingpong scheduling and a two-stage pipeline hide softmax under asynchronous GEMMs, and FP8 uses block quantization plus Hadamard incoherent processing. On the H100, FP16 forward is 1.5–2.0 times faster than FlashAttention-2, reaching up to 740 TFLOPs/s (75% utilization), FP8 is close to 1.2 PFLOPs/s, and FP8 error is 2.6 times lower than with per-tensor quantization. Includes all figures and tables, 4 algorithms, the SASS analysis and the appendices.

- [Flash-Decoding: Faster Long-Context Inference](./Flash-Decoding_en.md) · 2023-10-12
  - During inference the query length is just 1, so parallelizing over the batch doesn't fill the GPU; parallelize over the KV cache's sequence length instead, and long-sequence decoding gets up to 8x faster.

- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (Plain-Language Explainer)](./FlashAttention-2_en.md) · 2023-07-17
  - FlashAttention used only 25–40% of the A100's theoretical compute, and the bottleneck was how work is divided on the GPU. FlashAttention-2 delays the softmax normalization and stores only the logsumexp, to cut non-matmul operations; parallelizes over sequence length, to fill the SMs; and splits warps by Q, removing shared-memory synchronization. The result is about 2 times faster than FlashAttention, with the forward pass reaching up to 73% of theoretical peak and GPT-style training up to 225 TFLOPs/s (72% MFU), with the gains concentrated at 8k long context. The note also lists several typos in v1 of the paper, including an extra inverse on the online-softmax rescaling factor, checked against the official kernel.

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Plain-Language Explainer)](./FlashAttention_en.md) · 2022-05-27
  - Attention is bottlenecked by memory traffic, not arithmetic: the standard implementation moves an $`N \times N`$ intermediate matrix through memory three times. FlashAttention keeps it on-chip with tiling, online softmax and recomputation, doing 13% more arithmetic while cutting memory traffic to about 1/9, for a measured 5.7x speedup — and the result is exact, not an approximation. The memory saved raises context from 1K to 4K, improving perplexity by 0.7 while still running 30% faster than Megatron, and clears chance level on Path-X (16K) for the first time. The note works through the online-softmax merge identities, the induction proof of Theorem 1 and the backward simplification $`D_i = do_i^\top o_i`$ step by step, with three runnable scripts (the induction invariant and block-order independence, line-by-line IO counting, block sparsity and the butterfly tile-graph diameter) and a list of 18 typos in the original. Some conclusions I derived: the IO advantage reverses to 0.68x at head dimension 128 with a smaller SRAM; the 2.5x backward/forward time ratio is set by the operation count, not IO; swapping the loop order keeps the same IO order with a smaller constant; and the gap in Proposition 3 was closed by two 2024 follow-ups.
