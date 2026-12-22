---
title: Collective Communication
zhTitle: 集合通信原语
aliases: ["AllReduce", "AllGather", "ReduceScatter", "All-to-All", "Ring / Tree"]
category: networking-comm
summary: 多卡分布式训练与推理中用于跨 GPU 同步、汇聚与重分布张量的四大核心通信原语（AllReduce、AllGather、ReduceScatter、All-to-All）及其带宽代价模型。
frameworks: ["NCCL", "RCCL", "PyTorch Distributed", "MPI"]
related: ["nccl", "tensor-parallelism", "zero-and-fsdp", "expert-parallelism", "comm-comp-overlap"]
references:
  - title: "Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms (2025)"
    url: "https://arxiv.org/abs/2507.04786"
    note: 深入拆解集合通信算法（Ring / Tree / NVLS）与底层传输协议
---

## 为什么需要它

分布式训练与推理不是点对点乱发消息，而是数百上千张 GPU 按严格数学语义协同交换张量。将高频出现的跨卡数据搬运模式抽象为标准化的**集合通信原语（Collective Operations）**，能让上层并行框架（TP/DP/FSDP/EP）与底层网络硬件算法彻底解耦。

## 核心原语与物理直觉

设通信组内共有 $N$ 张 GPU，每张卡本地参与通信的数据量为 $M$ 字节（或总张量为 $M$）：

```text
AllGather (聚合收集):
  卡0:[A]  卡1:[B]  卡2:[C]  ──►  每卡都得到 [A, B, C]

ReduceScatter (归约并切分):
  卡0:[A0,B0,C0]  卡1:[A1,B1,C1]  卡2:[A2,B2,C2]
  ──► 卡0:[ΣA]   卡1:[ΣB]   卡2:[ΣC]

AllReduce (全局归约，等价于 ReduceScatter + AllGather):
  卡0:[A0,B0,C0]  卡1:[A1,B1,C1]  卡2:[A2,B2,C2]
  ──► 每卡都得到 [ΣA, ΣB, ΣC]

All-to-All (全互换转置):
  卡0:[0→0, 0→1, 0→2]  卡1:[1→0, 1→1, 1→2] ...
  ──► 卡0:[0→0, 1→0, 2→0]  卡1:[0→1, 1→1, 2→1] ...
```

### 四大原语在 AI Infra 中的精确对应

| 原语 | 核心应用位置 | 单卡通信量（Ring 算法） | 通信形态特征 |
| :--- | :--- | :--- | :--- |
| **`AllReduce`** | 常规 DDP 梯度同步、[[tensor-parallelism|TP]] 行切分输出合并 | $2 \cdot \frac{N-1}{N} M$ | 带宽高效；可分解为 RS + AG |
| **`ReduceScatter`** | [[zero-and-fsdp|ZeRO-2/3 / FSDP]] 反向梯度分片归约、Megatron-SP | $\frac{N-1}{N} M$ | 通信量恰为 AllReduce 一半 |
| **`AllGather`** | [[zero-and-fsdp|ZeRO-3 / FSDP]] 前向/反向收集完整参数、Megatron-SP | $\frac{N-1}{N} M$ | 通信量恰为 AllReduce 一半 |
| **`All-to-All`** | [[expert-parallelism|MoE 专家并行]] Dispatch/Combine、[[context-parallelism|Ulysses CP]] | $\frac{N-1}{N} M$（每对卡互发） | **最吃网络全对分带宽**，极易在跨机交换机引发 Incast 拥塞 |

### 算法带宽（AlgBW）vs. 总线带宽（BusBW）

评测集合通信性能时常看两个指标：
- **Algorithm Bandwidth（算法带宽）**：直接用原始张量体积除以耗时，$\text{AlgBW} = M / t$；
- **Bus Bandwidth（总线带宽）**：折算进算法实际在物理链路上传输的倍率系数，用于对照硬件网卡/NVLink 的物理理论峰值。对于 `AllReduce`：

$$\text{BusBW}_{\text{AllReduce}} = 2 \cdot \frac{N-1}{N} \cdot \frac{M}{t}$$

当 $N$ 较大时系数趋近 2——这说明 **Ring AllReduce 的理想通信时间几乎不随卡数 $N$ 增加而膨胀 **（Bandwidth-optimal），只要消息体积 $M$ 够大就能吃满所有卡的带宽！

## 工程权衡与实践

- **Ring 算法 vs. Tree 算法**：
  - **Ring（环形）**：带宽最优（吞吐极高），但延迟随卡数 $N$ 线性增长（需 $2(N-1)$ 跳），适合**大消息（如 DDP 梯度同步）**；
  - **Double Binary Tree（双二叉树）**：延迟仅随 $O(\log N)$ 增长，适合**大规模集群下的中小消息（如延迟敏感的推理 TP AllReduce）**。
- **把 `AllReduce` 拆成 `ReduceScatter + AllGather` 的魔力**：由于 `AllReduce = ReduceScatter + AllGather` 通信总量完全一致，AI Infra 工程师经常把它们“拆开并在中间插入计算”——例如 [[tensor-parallelism|Sequence Parallelism]] 在两者之间跑 Norm/Dropout，[[zero-and-fsdp|ZeRO-1/2]] 在两者之间跑优化器更新，白白省下巨额显存而不增加 1 字节通信！
- **避免小包高频通信（Bucketing）**：单次集合通信存在不可忽视的同步与启动延迟（Latency Term $\alpha$）。因此 DDP/FSDP 都会把上百个小梯度张量打包成固定大小（如 25MB–256MB）的通信桶（Bucket）再统一触发集合通信。
