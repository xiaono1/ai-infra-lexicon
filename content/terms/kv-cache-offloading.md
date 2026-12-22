---
title: KV Cache Offloading
zhTitle: KV 缓存分级卸载与池化
aliases: ["Hierarchical KV Cache", "LMCache", "Mooncake Store", "CPU/NVMe Offloading"]
category: metrics-bottlenecks
summary: 当超长上下文或超高并发前缀缓存超出 GPU HBM 容量时，将冷或半热的 KV Cache 异步分级卸载至主机 DRAM、本地 NVMe SSD 或集群分布式内存池中复用。
frameworks: ["LMCache", "Mooncake", "SGLang HiCache", "vLLM Offloading", "NVIDIA Dynamo"]
related: ["kv-cache", "prefix-caching", "prefill-decode-disaggregation", "paged-attention", "rdma-roce-infiniband"]
references:
  - title: "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (FAST 2025)"
    url: "https://arxiv.org/abs/2407.00079"
    note: 提出将集群各节点闲置 DRAM 与 SSD 汇聚为分布式 KV Cache 池以替代重复 Prefill
  - title: "LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference"
    url: "https://github.com/LMCache/LMCache"
    note: 开源跨引擎分级 KV Cache 卸载与跨节点共享层
---

## 为什么需要它

在多轮对话、复杂 Agent 循环和超长文档问答场景中，[[prefix-caching|Prefix Caching]] 可以省去海量重复 Prefill 算力。但现实的硬约束在于：**GPU HBM 是整个数据中心最昂贵、容量最小的存储介质 **（单卡通常仅 80–141 GB，扣除权重和激活后留给 KV Cache 的空间有限）。

当线上同时活跃成千上万个长会话时，一个用户停顿 2 分钟思考再发下一轮消息，他上一轮辛辛苦苦算出的几十万 Token KV Cache 早就因为 HBM 容量不足被 LRU 淘汰掉了——下一轮又不得不重新消耗昂贵的 GPU 算力重算一遍 Prefill。

## 核心原理：以“带宽搬运”换“算力重算”

**KV Cache Offloading（分级卸载）** 在昂贵的 GPU HBM 之外构建多层金字塔存储体系：

```text
Tier 1: GPU HBM          (容量 ~50 GB/卡,   带宽 ~3,350 GB/s)  ◄── 热数据 / 正在解码
   ▲ ▼  PCIe Gen5 / NVLink-C2C (异步 DMA 换入换出)
Tier 2: Host CPU DRAM    (容量 ~1–2 TB/机,  带宽 ~64 GB/s PCIe / 400+ GB/s C2C)
   ▲ ▼  GPUDirect RDMA / 异步 NVMe IO
Tier 3: 集群分布式内存池 / 本地 NVMe SSD (容量数十至数百 TB, 带宽 ~50 GB/s RDMA)
```

### 什么时候“从低速层加载 KV”比“在 GPU 上重新 Prefill”更划算？

这是一个可以直接用第一性原理算清的盈亏平衡点：
- **重算 Prefill 的耗时**随上下文长度呈**超线性/二次增长 **（尤其长上下文 Attention 项），并且会抢占宝贵的 GPU 算力、推高电费与卡数成本；
- **从主机 DRAM / RDMA 池加载 KV 的耗时**仅随长度**线性增长**，且几乎不消耗 GPU Tensor Core 算力！

对于采用 [[gqa-and-mla|GQA 或 MLA]] 架构的现代模型，每 Token KV Cache 极其轻小（如 DeepSeek-V3 MLA 单 Token 仅约 70 KB，Llama 3 70B GQA 仅 320 KB）：
- 32K Token 的 MLA KV Cache 总计约 **2.2 GB**；通过 50 GB/s 的 PCIe Gen5 或 400G RDMA 加载仅需 **~45 毫秒**，远快于重新跑一遍 32K Prefill（数秒级），且完全解放了 GPU 算力！

## 工程权衡与实践

- **逐层异步流水线加载（Layer-wise Prefetching）**：为了彻底隐藏 PCIe/RDMA 加载延迟，高级卸载引擎（如 SGLang HiCache、LMCache）在加载第 $l+1$ 层 KV Cache 时，GPU 同步计算第 $l$ 层的前向传播；写回（Offload）同样在后台异步进行，不阻塞当前推理主线程。
- **物理布局转换开销（Layout Transformation）**：GPU 上 [[paged-attention|PagedAttention]] 的 KV Block 通常按小块、分层零散排布；若直接逐个小块往磁盘或网络发会造成极差的随机小 IO 性能。生产系统往往会在传输前把同一请求的多个连续层/块聚合成连续大 Chunk（如 256 Token 一块），打满 NVMe 与 RDMA 的顺序大块吞吐。
- **与 PD 分离的合流**：在 Mooncake、NVIDIA Dynamo 等新一代分布式推理架构中，KV Cache Offloading 已经演化为**全集群共享的分布式 KV 内存池**——无论用户的下一轮请求路由到了集群里的哪一台 Prefill 或 Decode 节点，都可以先查全局分布式索引，通过 RDMA 毫秒级直拉历史 KV Cache，打破单机路由粘性的局限。
