---
title: Expert Parallelism
zhTitle: 专家并行
aliases: ["EP", "All-to-All Dispatch", "DeepEP"]
category: parallelism
summary: 专为混合专家（MoE）模型设计的并行维度：将不同专家分散部署在多张 GPU 上，通过 All-to-All 通信按路由结果动态分发与回收 Token。
frameworks: ["Megatron-LM", "DeepEP", "SGLang", "vLLM", "DeepSpeed-MoE"]
related: ["moe-architecture", "collective-communication", "comm-comp-overlap", "nvlink-and-nvswitch"]
references:
  - title: "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding (ICLR 2021)"
    url: "https://arxiv.org/abs/2006.16668"
    note: 提出针对超大稀疏 MoE 模型的专家并行与分组路由范式
  - title: "DeepEP: An Efficient Expert-Parallel Communication Library (2025)"
    url: "https://github.com/deepseek-ai/DeepEP"
    note: DeepSeek 开源的面向 NVLink 与 RDMA 异构拓扑的高吞吐、低延迟 EP 通信库
---

## 为什么需要它

对于总参数达数百亿甚至万亿的 [[moe-architecture|MoE 模型]]（如 256 个路由专家），如果用传统 [[tensor-parallelism|张量并行（TP）]] 把每个细粒度小专家再切分到 8 张卡上，每个专家的隐藏维度会被切得过窄，导致 GPU Tensor Core 利用率暴跌。

**专家并行（Expert Parallelism, EP）** 顺应 MoE 天然的模块化结构：不再切碎单个专家的权重矩阵，而是将 $E$ 个专家均匀分配到 $N_{\text{EP}}$ 张 GPU 上（每卡持有 $E / N_{\text{EP}}$ 个完整专家），既分摊了庞大的专家权重显存，又保持了每个专家矩阵乘法的健康尺寸。

## 核心原理

在标准 EP 执行流中，每个 MoE 层包含四个典型步骤：

```text
1. Router 选路   ──► 每个 Token 算出 Top-K 目标专家 ID
2. Dispatch      ──► All-to-All 集合通信：按目标专家把 Token 发往对应 GPU
3. Expert FFN    ──► 各卡执行本地专家的 Grouped GEMM（分组矩阵乘）
4. Combine       ──► 逆向 All-to-All：将计算结果传回原 GPU 并按门控权重加权求和
```

注意一个关键区别：**Attention 层与 MoE 层可以使用不同的并行组合**。
- 在训练和大规模推理中，Attention 层通常使用 DP / TP（处理所有 Token），而在进入 MoE 层时切换至大 EP（例如 DeepSeek-V3 推理部署采用 **EP=32 甚至 EP=64/144** 的大专家并行），将原本每张卡存 256 个专家压缩到每卡只存寥寥几个专家，极大释放显存用于扩大 [[kv-cache|KV Cache]] 与并发 Batch Size。

## 工程权衡与实践

- **带宽与延迟双模态挑战**：
  - **训练与 Prefill（吞吐优先）**：Token 数量巨大，`All-to-All` 呈大包吞吐特征，需要同时打满机内 [[nvlink-and-nvswitch|NVLink]] 与机间 [[rdma-roce-infiniband|RDMA]] 带宽，避免重复跨机发包（节点内合并转发）。
  - **Decode 解码（极低延迟优先）**：单步每卡可能只有几十个 Token，此时标准 NCCL 通信启动延迟过高。专用通信库（如 **DeepEP**）绕过常规软件栈，直接通过 GPU 内核触发 IBGDA（InfiniBand GPU Direct Async）单边 RDMA 读写，把跨机 Dispatch/Combine 延迟压低至几十微秒级别。
- **长尾负载与 Dropless vs. Token Dropping**：
  - 早期 MoE 设置固定 Capacity Factor，超额 Token 直接丢弃（Token Dropping），牺牲模型精度换取静态显存与同步时间；
  - 现代框架普遍采用 **Dropless（无丢弃，如 MegaBlocks / Grouped GEMM）** 配合动态均衡路由，不再丢弃 Token，但要求通信层支持变长 `All-to-All-v` 且需警惕极端倾斜下的 [[straggler|长尾卡]] 显存 OOM 风险。
- **通信隐藏**：跨机 EP 通信开销极高，必须依赖 [[comm-comp-overlap|通信计算重叠]]（如两批 Micro-batch 乒乓交替：批次 A 做 All-to-All Dispatch 时，批次 B 正在算 Attention 或 Shared Expert）。
