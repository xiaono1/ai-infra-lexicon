---
title: 3D Parallelism
zhTitle: 三维与多维混合并行
aliases: ["N-D Parallelism", "DP+TP+PP", "Hybrid Parallelism"]
category: parallelism
summary: 将数据并行（DP/ZeRO）、张量并行（TP）与流水线并行（PP）按硬件互联带宽层级正交组合，是千卡至万卡级大模型训练的标准并行架构。
frameworks: ["Megatron-LM", "DeepSpeed", "TorchTitan", "NeMo"]
related: ["tensor-parallelism", "pipeline-parallelism", "zero-and-fsdp", "context-parallelism", "expert-parallelism"]
references:
  - title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (SC 2021)"
    url: "https://arxiv.org/abs/2104.04473"
    note: 经典确立 DP + TP + PP 三维并行组合的定量建模与扩展规律
  - title: "The Llama 3 Herd of Models (2024)"
    url: "https://arxiv.org/abs/2407.21783"
    note: 详述 Meta 在 16,384 张 H100 集群上使用 4D 并行（TP+CP+PP+FSDP）的真实配置
---

## 为什么需要它

任何单一并行维度在扩展到数百张以上 GPU 时都会撞上各自的物理墙：
- **纯 DP / [[zero-and-fsdp|FSDP]]**：受限于全局 Batch Size 上限与超大跨机 `AllGather` 通信；
- **纯 [[tensor-parallelism|TP]]**：强绑定机内高带宽互联，超过 8 卡跨机即性能崩塌；
- **纯 [[pipeline-parallelism|PP]]**：阶段过多会导致流水线气泡暴涨，且要求极多 Micro-batch 填满管道。

**3D 并行（以及纳入 CP、EP 后的 4D/5D 并行）** 通过把不同通信特征的并行维度精准映射到集群的物理网络层级上，使总 GPU 数等于各维度之积：

$$N_{\text{GPU}} = N_{\text{TP}} \times N_{\text{CP}} \times N_{\text{PP}} \times N_{\text{DP}}$$

（对于 MoE 模型，EP 通常复用部分 DP/TP 通信组维度进行正交编排。）

## 核心原理：通信强度与硬件层级对齐

3D/5D 并行排布的核心第一性原理是：**把通信最频繁、延迟最敏感的维度放在物理带宽最高的内层，把最稀疏、最易异步重叠的维度放在最外层。**

```text
[最内层 · 极高带宽 NVLink / NVSwitch (900 GB/s)]
  └── TP (Tensor Parallelism)         : 每层 4 次高频同步 AllReduce
        │
[中层 · 高速机内或近距 RDMA (400 Gbps/NIC)]
  ├── CP (Context Parallelism)        : 长序列 KV 环形/All-to-All 通信
  └── EP (Expert Parallelism)         : MoE 跨卡 All-to-All Dispatch/Combine
        │
[外层 · 跨机跨交换机 InfiniBand / RoCEv2]
  ├── PP (Pipeline Parallelism)       : 仅 Stage 边界点对点 P2P 传激活，通信量极低
  └── DP / ZeRO-1 (Data Parallelism)  : 每个 Step 末异步 AllReduce / ReduceScatter 梯度
```

### 实战参考案例

- **Llama 3 405B（16K H100）**：采用 **4D 并行** —— `TP=8`（占满单机 8 卡 NVLink）× `CP=1`（长文本阶段升至 `CP=16`）× `PP=16` × `DP(FSDP)=128`。
- **DeepSeek-V3 671B MoE（2048 H800）**：由于单机带宽受限且模型为细粒度 MoE，干脆采用 **`TP=1`**（彻底免去昂贵的 TP 同步通信），以 `PP=16` × `EP=64`（跨 8 节点）× `ZeRO-1 DP` 跑出极高硬件利用率。

## 工程权衡与实践

- **并行搜索空间权衡**：给定模型结构、序列长度和固定全局 Batch Size，提高 TP 会减少单卡激活但增加同步开销；提高 PP 会减少通信但抬高气泡率；提高 DP 要求全局 Batch Size 足够大才能让每张卡分到至少 1 个 Micro-batch。
- **拓扑感知 Rank 映射（Rank Placement）**：不仅要选对数字组合，还要让底层进程号（Rank）顺序与物理机框/[[rail-optimized-topology|Rail-Optimized 网络拓扑]]对齐——例如确保同一 TP 组永远落在同一台物理服务器，同一 EP/DP 组优先落在同一个 Leaf 交换机域内，避免流量无谓跨 Spine 拥塞。
- **最小改动演进趋势**：配合 [[activation-checkpointing|选择性重计算]] 和 [[mixed-precision-fp8|FP8 显存缩减]]，许多 70B 级别模型已无需复杂的 PP，仅用 `TP=8 + FSDP/HSDP`（2D 并行）即可高效训练，大幅降低工程复杂度。
