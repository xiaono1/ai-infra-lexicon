---
title: Prefill-Decode Disaggregation
zhTitle: PD 分离架构
aliases: ["PD Disaggregation", "Splitwise", "DistServe", "Mooncake"]
category: inference
summary: 将推理中计算密集的 Prefill 阶段与访存密集的 Decode 阶段拆解到独立的 GPU 实例池，各自匹配最优并行策略与 SLA，并通过高速网络迁移 KV Cache。
frameworks: ["SGLang", "vLLM", "TensorRT-LLM", "Mooncake", "Dynamo"]
related: ["kv-cache", "ttft-tpot-itl", "chunked-prefill", "rdma-roce-infiniband", "arithmetic-intensity"]
references:
  - title: "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (OSDI 2024)"
    url: "https://arxiv.org/abs/2401.09670"
    note: 系统论证 Prefill 与 Decode 混合部署的干扰本质，提出 PD 分离架构
  - title: "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (FAST 2025)"
    url: "https://arxiv.org/abs/2407.00079"
    note: 月之暗面公开大规模生产级以 KV Cache 为中心的 PD 分离与池化架构
---

## 为什么需要它

大模型推理的两个阶段在硬件属性与延迟目标上截然相反：

| 维度 | Prefill（预填充） | Decode（自回归解码） |
| :--- | :--- | :--- |
| **系统瓶颈** | **Compute-bound **（计算密集，单条长 Prompt 即可打满 Tensor Core） | **Memory-bandwidth bound **（访存密集，需要大 Batch 摊薄权重读取） |
| **核心 SLA 指标** | [[ttft-tpot-itl|TTFT]]（首字延迟） | [[ttft-tpot-itl|TPOT / ITL]]（每字生成间隔） |
| **理想并行策略** | 低 TP 或适度 TP 降低单请求首字耗时 | 大 DP / 大 [[expert-parallelism|EP]] + 高并发 Batch 榨干显存带宽 |

把两者混布在同一台机器（Colocated）时，必然产生**强耦合干扰**：一旦接入长 Prompt 做 Prefill，正在解码的请求就会卡顿；为了让 Decode 满足 TPOT 要求，又不得不限制并行的 Prefill 与 Batch 规模，导致算力和成本双输。

## 核心原理

**PD 分离（Prefill-Decode Disaggregation）** 将推理集群逻辑切分为 **Prefill 实例池（P 节点）** 和 **Decode 实例池（D 节点）**：

```text
用户请求 ──► [Router] ──► [Prefill 节点池] ──(RDMA / NVLink 迁移 KV Cache)──► [Decode 节点池] ──► 流式返回
                          (算力型 / 低延迟 TP)                                (显存带宽型 / 大 Batch / 大 EP)
```

1. **独立扩缩容与异构硬件配比**：根据线上业务的输入/输出长度比（如长文档总结输入远大于输出，而深度推理 CoT 输出远大于输入），动态调整 P 节点与 D 节点的机器比例（例如 `2P1D` 或 `1P4D`），甚至为 P 节点选高算力卡、为 D 节点选高带宽大显存卡。
2. **零拷贝 KV Cache 传输**：Prefill 算完后，通过 [[rdma-roce-infiniband|GPUDirect RDMA]] 或机内 NVLink 将生成的 [[kv-cache|KV Cache]] 直接异步推送至目标 D 节点的预分配显存块中（甚至**逐层流水线传输**：第 $l$ 层 Prefill 刚算完就立刻发送第 $l$ 层 KV，与第 $l+1$ 层计算重叠）。
3. **全局 KV Cache 池化（Mooncake 范式）**：进一步把集群闲置的 CPU DRAM / SSD 汇聚为分布式 KV Cache 池，结合 [[prefix-caching|Prefix Caching]] 与 [[kv-cache-offloading|KV 卸载]]，先查缓存命中再决定是否需要 P 节点重算。

## 工程权衡与实践

- **KV 传输带宽开销**：PD 分离引入了额外的 KV 网络传输。以 Llama 3 70B（GQA）为例，10K Token 的 KV Cache 约 3.2 GB；在 400 Gbps（50 GB/s）RDMA 网络下仅需约 64 ms，且与分层计算重叠后几乎无感。但如果模型未采用 GQA/MLA（KV 体积庞大）且集群只有低速以太网，KV 传输反而会拖慢 TTFT。
- **何时选 PD 分离 vs. Chunked Prefill**：
  - 中小规模部署（如 1–2 台机器）或网络带宽受限时，单机内的 [[chunked-prefill|Chunked Prefill]] 架构更简洁、免运维且无跨机传输；
  - 大规模生产集群（尤其是像 DeepSeek-V3 这类 MLA 极小 KV + 超大 EP 的 MoE 模型），PD 分离能为 P 和 D 分别配置完全不同的并行拓扑（例如 P 节点用较小 EP 降延迟，D 节点用 EP=72/144 换吞吐），带来显著的成本与 Goodput 优势。
