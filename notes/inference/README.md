# Inference

[中文](./README_zh.md) | English

[← Back to home](../../README.md)

- [KV Cache Mechanisms in SGLang and Mooncake: Storage Tiers, Data Movement, Eviction, Transfer and Scheduling](./SGLang-Mooncake-KVCache-Mechanisms_en.md) · 2026-11-28
  - SGLang HiCache plus Mooncake gives 4 tiers end to end: GPU memory, local host memory, the Mooncake distributed memory pool and the Mooncake disk tier; SGLang itself sees only 3, with the disk tier inside L3. The note follows a KV entry through capacity sizing, the radix tree, L3 keys and cross-instance sharing, when and how data moves between tiers, eviction, compute-transfer overlap, and scheduling, deployment and monitoring. Key findings: the default key carries the TP rank but not the TP size, so MHA instances with different TP sharing one L3 can read wrong KV, and stale KV is still hit after a weight update. Every claim was checked against SGLang `0d311f2508` and Mooncake `ab259557`.

- [SGLang PD Disaggregation Study Notes (Mooncake Backend): Code Structure, Request Flow, Transfer Layer, Fault Tolerance and Local Testing](./SGLang-PD-Disaggregation-Mooncake-Notes_en.md) · 2026-11-26
  - Reads SGLang PD disaggregation in the order of one request splitting at the router and reaching D's first decode token: HTTP handles scheduling and discovery, ZMQ carries control messages, and P uses Mooncake TE to RDMA-WRITE the KV pages and first token into GPU memory that D allocated in advance, with no work from D's CPU. On one machine, KV transfer speed depends mostly on the number of blocks: with page_size=1 and scattered free pages bandwidth drops to 0.5~1.7 GB/s, and page_size ≥16 brings it back to 25~41 GB/s; with different TP on P and D, TTFT for 16384 tokens is 43 times that with matching TP. Every claim was checked against SGLang `f5149f367b` and Mooncake `30126135`.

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
