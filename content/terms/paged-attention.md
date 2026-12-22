---
title: PagedAttention
zhTitle: 分页注意力
aliases: ["vLLM Paging", "Block-Table KV Cache"]
category: inference
summary: 借鉴操作系统虚拟内存分页思想，将连续逻辑的 KV Cache 拆分为固定大小的非连续物理显存块，几乎彻底消除推理显存碎片。
frameworks: ["vLLM", "TensorRT-LLM", "SGLang", "TGI"]
related: ["kv-cache", "continuous-batching", "prefix-caching", "flash-attention"]
references:
  - title: "Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP 2023)"
    url: "https://arxiv.org/abs/2309.06180"
    note: UC Berkeley vLLM 团队发表的奠基性论文，奠定了现代推理引擎的 KV 显存管理范式
---

## 为什么需要它

在 PagedAttention 出现之前，推理框架要求每条请求的 [[kv-cache|KV Cache]] 必须存放在**一块物理连续的 GPU 显存**中。由于大模型输出长度事先未知，系统不得不按 `max_seq_len`（如 4096 或 32768）提前预留整段连续显存。

这种静态连续分配引发三类严重浪费：
- **预留浪费（Reserved）**：为将来可能生成但尚未生成的 Token 提前锁死显存；
- **内部碎片（Internal Fragmentation）**：实际输出远短于 `max_seq_len` 导致的尾部空置；
- **外部碎片（External Fragmentation）**：不同长度请求频繁进出，留下大量无法拼成大块连续空间的零散空洞。

实测表明，传统推理引擎高达 **60%–80%** 的 KV 显存被白白浪费，直接压低了最大并发 Batch Size 与系统吞吐。

## 核心原理

PagedAttention 将操作系统的**虚拟内存与分页（Virtual Memory & Paging）** 完整搬进 GPU 显存管理中：

```text
逻辑视角 (Request A):   [Block 0: "The"] [Block 1: "quick"] [Block 2: "brown"]
                             │                │                 │
Block Table 映射:        0 ──┼──► Phys #7     │                 │
                         1 ──┼────────────────┼──► Phys #2      │
                         2 ──┼────────────────┼─────────────────┼──► Phys #14
                             ▼                ▼                 ▼
物理显存池 (HBM):       [ #0 ][ #1 ][ #2: quick ] ... [ #7: The ] ... [ #14: brown ]
```

1. **按块分配（KV Block）**：将 GPU 剩余显存预先划分为统一的物理显存块池，每个块固定容纳 $B$ 个 Token（如 $B=16$ 或 $32$）的 K/V 数据。
2. **页表映射（Block Table）**：每个请求只维护一张极小的逻辑块 → 物理块映射表。推理时每生成满一个块，才按需向全局空闲池申请下一个物理块，物理上完全不必连续。
3. **分页注意力核函数**：自定义 CUDA/Triton Attention Kernel 根据 Block Table 直接从分散的物理块中读取 K/V 计算注意力，无需先拷贝拼接成连续张量。
4. **写时复制（Copy-on-Write）与共享**：对于 Parallel Sampling（一次采样多个回答）、Beam Search 或共享系统提示词（[[prefix-caching|Prefix Caching]]），多个请求的逻辑页表直接指向**同一组只读物理块**，仅在最后一个未满块发生分叉写入时才触发 Copy-on-Write，进一步成倍节省显存。

## 工程权衡与实践

- **显存利用率跃升**：内部碎片被严格限制在每条请求的最后一个未满块内（平均仅 $B/2$ 个 Token），外部碎片归零，有效 KV 显存利用率接近 **96%+**，使系统可承载的 [[continuous-batching|连续批处理]] 并发数提升 2×–4×。
- **Block Size $B$ 的权衡**：$B$ 太小（如 4）会导致 Block Table 寻址开销变大、访存不连续及 Tensor Core 块对齐不佳；$B$ 太大（如 128）则尾部碎片与前缀匹配粒度变粗。生产中普遍选取 **16、32 或 64 **（FlashAttention-2/3 Paged Kernel 对 16/64 块高度优化）。
- **抢占与换出（Preemption / Swap）**：由于显存是按需动态增长的，当高并发导致物理块耗尽时，调度器需要选择低优先级请求将其物理块换出至 CPU 内存（Swap）或直接丢弃后续重算（Recompute）。
