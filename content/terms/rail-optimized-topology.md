---
title: Rail-Optimized & Fat-Tree Topology
zhTitle: 轨道优化与胖树集群网络拓扑
aliases: ["Rail-Optimized", "Fat-Tree", "Clos Network", "Non-Blocking Fabric"]
category: networking-comm
summary: 专为多卡 GPU 集群设计的物理组网架构：将不同服务器上同编号的 GPU 网卡接入同一台叶子交换机，使跨机并行通信在单跳内完成。
frameworks: ["NVIDIA SuperPOD", "InfiniBand Clos", "RoCEv2 AI Fabric"]
related: ["rdma-roce-infiniband", "nvlink-and-nvswitch", "3d-parallelism", "collective-communication"]
references:
  - title: "NVIDIA DGX SuperPOD Reference Architecture"
    url: "https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html"
    note: 详述万卡集群中 8-Rail 轨道优化 Fat-Tree 物理布线与无阻塞收敛比设计
---

## 为什么需要它

在大规模 [[3d-parallelism|3D 并行]] 或 [[expert-parallelism|专家并行]] 训练中，跨机集合通信并非所有 GPU 随机两两通信，而是呈现出极强的**结构化对齐规律**：
- 当每台 8 卡服务器内部跑 `TP=8` 时，各节点的 **GPU 0 之间** 组成一个 DP/PP 通信组，**GPU 1 之间** 组成另一个通信组……以此类推直至 GPU 7。
- 如果像传统云计算中心那样，把一台服务器上的 8 张网卡全部插进**同一台机柜顶交换机（ToR / Leaf Switch）**，那么服务器 A 的 GPU 0 想和服务器 B 的 GPU 0 通信时，所有跨机流量都必须向上穿越核心 Spine 交换机，极易在 Spine 层形成带宽瓶颈与高跳数延迟。

## 核心原理

### 1. Fat-Tree / Clos 无阻塞架构

传统企业网络通常存在高收敛比（Oversubscription，如 4:1），但在 AI 训练集群中，所有机器会同时全速打满网卡发包。因此 AI 集群后端计算网络普遍采用 **1:1 无阻塞（Non-blocking）多层 Clos / Fat-Tree 拓扑**：每台 Leaf 交换机下行接入 GPU 网卡的总带宽，严格等于其上行连向 Spine 交换机的总带宽，确保理论上任意无冲突配对都能跑满线速。

### 2. Rail-Optimized（轨道优化布线）

**轨道优化（Rail-Optimized）** 彻底改变了服务器网卡到 Leaf 交换机的连线方式：

```text
           [Spine Switch 1]   [Spine Switch 2]   ...
              /   |   \          /   |   \
       [Leaf Rail 0]        [Leaf Rail 1]   ...   [Leaf Rail 7]
        /    |    \          /    |    \           /    |    \
  Node1:G0 N2:G0 N32:G0   N1:G1 N2:G1 N32:G1    N1:G7 N2:G7 N32:G7
```

- 将 32 台 8 卡服务器（共 256 张 GPU，称作一个 **SU / Scalable Unit**）划为一组，配备 8 台 64 口 Leaf 交换机（分别对应 **Rail 0 至 Rail 7**）；
- **所有 32 台服务器的第 $k$ 张 GPU 专属网卡，统一插进第 $k$ 号 Rail Leaf 交换机**！
- **惊人收益**：在一个 256 卡 SU 内部，所有同编号 GPU 之间的 DP `AllReduce` 或 PP 点对点通信，**完全只需经过 1 跳 Leaf 交换机即可直达，零 Spine 流量、零跨层拥塞！**
- 而如果需要跨编号通信（例如 Node 1 的 GPU 0 想发数据给 Node 2 的 GPU 3，如 MoE `All-to-All`）：利用 [[nccl|NCCL PXN]] 机制，先走超快的机内 [[nvlink-and-nvswitch|NVLink]] 把数据转交给 Node 1 的 GPU 3，再通过 **Rail 3 Leaf 一跳直达** Node 2 的 GPU 3，同样绕开了拥堵的 Spine 层！

## 工程权衡与实践

- **两层 vs. 三层 Clos 规模边界**：以 64 口 400G/800G 交换机为例，两层 Leaf-Spine 网络最多可无阻塞互连约 1,024–2,048 张 GPU；迈向 **16K–100K 万卡集群** 时必须引入三层架构（Leaf → Spine → Core），此时调度器（Slurm / Kubernetes）的**拓扑感知作业编排**变得至关重要——尽量把同一个训练作业或强通信组（EP / CP）完整塞进同一个 Pod / SU 内，减少跨 Core 层的昂贵流量。
- **逻辑拓扑与物理拓扑的对齐**：如果调度器随意给作业分配零散的物理机器，或者 Rank 编号与 GPU 物理槽位错位，精心布线的 Rail-Optimized 硬件优势会瞬间荡然无存。因此大规模集群运维必须定期做全网 NCCL AllReduce / All-to-All 基准巡检与拓扑校准。
- **Rail-Only（取消部分 Spine 的激进探索）**：学术与工业界（如 Meta / 论文 *Rail-Only*）进一步发现，如果绝大部分跨编号通信都能借机内 NVLink 转发，甚至可以大幅削减或取消跨 Rail 的 Spine 互联以降低 30%+ 网络建造成本，但对上层软件拓扑路由与单点容错提出了更高要求。
