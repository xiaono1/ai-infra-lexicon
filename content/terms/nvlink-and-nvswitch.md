---
title: NVLink & NVSwitch
zhTitle: 节点内高速 GPU 互联与全互联交换芯片
aliases: ["NVLink Domain", "NVL72", "SHARP", "Scale-Up Network"]
category: networking-comm
summary: NVIDIA 专为 GPU 间高带宽低延迟直连打造的 Scale-Up 互联总线与全互联交换架构，是张量并行与大专家并行的物理基石。
frameworks: ["DGX / HGX H100/H200", "GB200 NVL72", "NCCL", "NVSHMEM"]
related: ["tensor-parallelism", "rdma-roce-infiniband", "collective-communication", "nccl"]
references:
  - title: "NVIDIA NVLink & NVSwitch Technical Overview"
    url: "https://www.nvidia.com/en-us/data-center/nvlink/"
    note: 官方规格总览，涵盖第 4 代（Hopper）与第 5 代（Blackwell NVL72）互联演进
---

## 为什么需要它

传统服务器中，多张 GPU 通过主机 PCIe 总线通信（PCIe Gen5 x16 双向带宽仅 128 GB/s，且跨 NUMA 节点还需经过 CPU 根复合体，延迟高、争抢激烈）。对于每层都要执行高频同步 `AllReduce` 的 [[tensor-parallelism|张量并行（TP）]] 或高频 `All-to-All` 的 [[expert-parallelism|专家并行（EP）]]，PCIe 带宽比 HBM 显存带宽慢了几十倍，瞬间把多卡训练变成“一卡计算、七卡等通信”。

**NVLink** 提供绕过 CPU 和 PCIe 的高速点对点直连总线，而 **NVSwitch** 则像机箱内嵌的专用高速交换机，让 8 张乃至整机柜 72 张 GPU 实现**无阻塞的全互联（All-to-All Non-blocking）**。

## 核心原理与代际规格

| 架构代际 | 单 GPU 双向 NVLink 带宽 | 典型 NVLink 域规模 | 关键硬件演进 |
| :--- | :--- | :--- | :--- |
| **Ampere (A100)** | 600 GB/s（NVLink 3） | 单机 8 卡 | 机内 8 卡全互联，奠定 TP=8 标准 |
| **Hopper (H100/H200)** | **900 GB/s **（NVLink 4） | 单机 8 卡（NVSwitch 3） | 引入网内计算 **NVLS / SHARP**，直接在交换芯片里做 AllReduce 归约 |
| **Hopper 出口版 (H800)** | 400 GB/s | 单机 8 卡 | 机内带宽缩水至 H100 的 44%，倒逼软件更激进的通信优化与 TP=1 探索 |
| **Blackwell (GB200 NVL72)** | **1,800 GB/s **（NVLink 5） | **整机柜 72 卡 **（铜缆背板） | 首次将 Scale-Up 统一显存域跨机箱扩展至 72 卡，彻底改写大 EP / 长上下文边界 |

### 1. Scale-Up（纵向扩展）vs. Scale-Out（横向扩展）

现代 AI 集群网络严格区分两层：
- **Scale-Up 域（NVLink / NVSwitch）**：极高带宽（900–1800 GB/s）、极低延迟（微秒级）、支持 GPU 间直接内存加载/存储（Load/Store 语义），相当于把多张卡融合成一颗“超级大 GPU”。
- **Scale-Out 域（[[rdma-roce-infiniband|InfiniBand / RoCEv2]]）**：跨机箱连接数千至数万卡，单卡网卡双向带宽通常在 100 GB/s（400Gbps 双向）量级，比机内 NVLink 低 **9×–18×**。

### 2. NVLS（NVLink SHARP 网内计算）

从第 3 代 NVSwitch 开始，交换芯片内置了硬件归约计算单元（SHARP）。执行 `AllReduce` 时，8 张 GPU 只需各自把数据发往 NVSwitch 一次，由 NVSwitch 硬件直接完成求和并多播回各卡，**直接省去近一半的卡间数据收发流量**，并减少 GPU SM 算力占用。

## 工程权衡与实践

- **并行切分边界的硬约束**：在 8 卡 HGX 服务器上，[[tensor-parallelism|TP]] 几乎从不超过 8；而随着 **GB200 NVL72** 将全互联域一口气拉大到 72 卡，超高并发 MoE 推理的 [[expert-parallelism|EP=72]] 和超长序列 [[context-parallelism|CP]] 都可以完整装进单域 NVLink 中执行，彻底消除机间通信瓶颈。
- **P2P 内存直访与 SM 占用**：常规 [[nccl|NCCL]] 通信需要借用少量 GPU SM 线程来做拷贝和归约，会与矩阵计算争抢算力；借助 NVSwitch SHARP 或 Copy Engine（DMA 引擎）可以减少 SM 抢占，提升 [[comm-comp-overlap|通信计算重叠]] 时的有效算力。
- **国产与开放生态对照**：AMD 对应推出 Infinity Fabric / xGMI（MI300X/MI325X），行业联盟则正推进 **UALink** 开放标准，试图打破封闭 Scale-Up 生态。
