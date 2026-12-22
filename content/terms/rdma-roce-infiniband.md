---
title: RDMA, InfiniBand & RoCEv2
zhTitle: 高速远程直接内存访问与跨机网络
aliases: ["RDMA", "GPUDirect RDMA", "InfiniBand", "RoCEv2", "IBGDA"]
category: networking-comm
summary: 允许一台机器的网卡直接读写另一台机器的 GPU 显存而完全绕过双方 CPU 与操作系统内核，是万卡集群跨机通信的生命线。
frameworks: ["NVIDIA Quantum IB", "Spectrum-X Ethernet", "NCCL", "UCX", "DeepEP"]
related: ["nvlink-and-nvswitch", "rail-optimized-topology", "collective-communication", "nccl", "prefill-decode-disaggregation"]
references:
  - title: "RDMA over Ethernet for Distributed AI Training at Meta Scale (SIGCOMM 2024)"
    url: "https://dl.acm.org/doi/10.1145/3651890.3672233"
    note: Meta 披露 24K H100 集群上对比 InfiniBand 与 RoCEv2 以太网的真实工程经验与拥塞治理
---

## 为什么需要它

在传统 TCP/IP 网络栈中，把一张 GPU 里的梯度发到另一台机器的 GPU，数据必须经历极其冗长的路径：`GPU HBM → 拷贝至 Host 内存 → 操作系统内核协议栈封包 → 拷贝进网卡 → 传输 → 对端内核解包 → Host 内存 → 拷贝进对端 GPU`。这不仅会烧光 CPU 算力，更会把跨机延迟拉高到毫秒级、带宽根本跑不满 400 Gbps。

**GPUDirect RDMA** 彻底砍掉了这条路径上的所有中间商：本端 GPU 显存里的数据直接通过 PCIe 交给本地高速网卡，经由网络直接写入远端目标 GPU 的显存地址，**全程零 CPU 介入、零内核拷贝（Zero-Copy & Kernel Bypass）**。

## 核心原理

### 1. InfiniBand（IB）vs. RoCEv2（基于以太网的 RDMA）

当前大规模 AI 集群的 Scale-Out 跨机高速网络主要分为两大阵营：

| 维度 | InfiniBand（如 NDR 400G / XDR 800G） | RoCEv2（RDMA over Converged Ethernet） |
| :--- | :--- | :--- |
| **底层协议** | 专用高性能计算互连协议（子网管理器集中管控） | 标准以太网 + UDP/IP 封装 RDMA |
| **无损保障机制** | 原生链路级信用流控（Credit-based Flow Control），天然极低丢包 | 依赖 **PFC（优先流控）+ ECN（显式拥塞通知）+ DCQCN**，调优门槛高 |
| **延迟与抖动** | 端到端微秒级超低延迟，开箱即用稳定性极高 | 延迟略高，若拥塞控制配不好易引发 PFC 死锁或队头阻塞 |
| **生态与成本** | NVIDIA 单一主导，硬件昂贵但省心 | 开放多厂商（Arista/Broadcom/Cisco/Spectrum-X），大厂大规模采购成本更优 |

### 2. 常见硬件配比：1:1 GPU-to-NIC

一台标准的 8 卡 H100/H200 服务器并非只有 1 张网卡，而是配备 **8 张独立的 400 Gbps（50 GB/s 单向）RDMA 网卡**——每张 GPU 通过同一颗 PCIe Switch 就近直连一张专属网卡，整机跨机总聚合带宽高达 **3.2 Tbps（400 GB/s）**。这正是 [[rail-optimized-topology|轨道优化拓扑]] 的物理基础。

### 3. IBGDA（InfiniBand GPU Direct Async）

传统 RDMA 仍需 CPU 线程向网卡敲响“门铃（Doorbell）”触发每次发送；在 [[expert-parallelism|MoE 推理 Decode]] 这种微秒级小包高并发通信场景中，CPU 发起开销成为新瓶颈。**IBGDA** 允许 GPU 内的 CUDA Kernel 线程直接向网卡队列写控制指令并敲门铃，实现完全脱离 CPU 的极低延迟异步单边通信（如 DeepEP 低延迟模式的核心机制）。

## 工程权衡与实践

- **为什么 AI 流量特别容易打爆传统以太网？** 传统数据中心 Web 流量是成千上万条短小独立连接（“老鼠流”），而大模型训练的 [[collective-communication|AllReduce / All-to-All]] 是**高度同步的极少量超大流量（“大象流”，Elephant Flows）**。传统的 ECMP 静态哈希路由极易把两条 400G 大象流哈希到同一条物理链路上引发严重哈希冲突拥塞；因此现代 AI 以太网（如 Spectrum-X、Ultra Ethernet）和 IB 都引入了**数据包级喷洒（Packet Spraying）与自适应路由（Adaptive Routing）**。
- **推理场景的新刚需**：随着 [[prefill-decode-disaggregation|PD 分离架构]] 和 [[kv-cache-offloading|分布式 KV Cache 池]] 普及，RDMA 不再只是大规模训练的专利，也正成为大型在线推理集群的标配网络基础设施。
