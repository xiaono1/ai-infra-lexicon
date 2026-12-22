---
title: ZeRO & FSDP
zhTitle: 零冗余优化器与全分片数据并行
aliases: ["ZeRO-1/2/3", "FSDP2", "Fully Sharded Data Parallel", "Data Parallelism"]
category: parallelism
summary: 通过将优化器状态、梯度和模型参数在数据并行卡间切分并在计算前按需聚合，彻底消除传统 DDP 的显存冗余。
frameworks: ["DeepSpeed", "PyTorch FSDP / FSDP2", "Megatron Distributed Optimizer", "Accelerate"]
related: ["collective-communication", "comm-comp-overlap", "3d-parallelism", "activation-checkpointing"]
references:
  - title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (SC 2020)"
    url: "https://arxiv.org/abs/1910.02054"
    note: Microsoft DeepSpeed 提出 ZeRO-1/2/3，系统性拆解混合精度训练的状态显存占比
  - title: "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (VLDB 2023)"
    url: "https://arxiv.org/abs/2304.11277"
    note: Meta 详解 PyTorch 原生 FSDP 的通信预取、内存管理与大规模训练实践
---

## 为什么需要它

在传统数据并行（DDP）中，每张 GPU 都要完整复制一份模型状态。对于拥有 $\Psi$ 个参数的模型，采用混合精度（BF16 权重 + AdamW 优化器）训练时，**每张卡静态状态显存高达 $16\Psi$ 字节**：
- BF16 参数：$2\Psi$ 字节
- BF16 梯度：$2\Psi$ 字节
- FP32 主权重（Master Weights）+ Adam 一阶矩 $m$ + 二阶矩 $v$：$4\Psi + 4\Psi + 4\Psi = 12\Psi$ 字节

一个 70B 模型仅静态状态就需要 **1.12 TB** 显存，即便用 64 张 80GB GPU 跑 DDP，也因为每卡都在重复存储同一份优化器状态而根本放不下。**ZeRO（Zero Redundancy Optimizer）** 与 PyTorch 原生实现 **FSDP（Fully Sharded Data Parallel）** 正是为了消除这份冗余而生。

## 核心原理

ZeRO 将静态显存拆分为三个递进切分阶段，设数据并行度为 $N_d$：

| 阶段 | 切分对象 | 每卡静态显存 | 相比 DDP 额外通信量 |
| :--- | :--- | :--- | :--- |
| **DDP** | 无 | $16\Psi$ | 基准（$2\Psi$ AllReduce） |
| **ZeRO-1** | 优化器状态（$12\Psi$） | $4\Psi + \frac{12\Psi}{N_d}$ | **0 **（同为 $2\Psi$） |
| **ZeRO-2** | 优化器状态 + 梯度 | $2\Psi + \frac{14\Psi}{N_d}$ | **0 **（ReduceScatter 替代 AllReduce） |
| **ZeRO-3 / FSDP** | 优化器状态 + 梯度 + 参数 | $\frac{16\Psi}{N_d}$ | **+50%**（总计 $3\Psi$） |

### ZeRO-3 / FSDP 的按层生命周期

在 ZeRO-3 / FSDP 中，每一层参数平时只按 $1/N_d$ 分片保存在各卡：
1. **前向计算前**：执行 `AllGather` 从所有卡拉取该层的完整权重；
2. **前向计算后**：立即释放非本卡分片的权重显存；
3. **反向计算前**：再次 `AllGather` 收集该层完整权重以求梯度；
4. **反向计算后**：执行 `ReduceScatter` 归约并切分梯度，各卡仅用本卡梯度分片原地更新本卡优化器状态。

只要通过**异步预取（Prefetch）** 把第 $i+1$ 层的 `AllGather` 与第 $i$ 层的矩阵计算做 [[comm-comp-overlap|通信计算重叠]]，额外 50% 的通信量在计算密度足够高时几乎可以完全隐藏。

## 工程权衡与实践

- **HSDP（Hybrid Sharded Data Parallel）**：当集群扩大到数千卡时，跨全部卡做 ZeRO-3 `AllGather` 会让跨机通信暴涨且分片过碎。工程最佳实践是 **HSDP**：在机内（或少数高速互联节点内）做 FSDP 分片，跨分片组做常规梯度 `AllReduce` 复制，兼顾显存节省与扩展性。
- **FSDP2（Per-Parameter Sharding）**：早期 FSDP1 将多层参数拼成大一维 `FlatParameter` 管理，给混合精度、冻结部分参数及与 [[tensor-parallelism|TP]] 组合带来诸多麻烦；PyTorch FSDP2 基于 `DTensor` 按单参数逐维切分，大幅简化了与 TP/CP/EP 的组合与 Checkpoint 转换。
- **Megatron Distributed Optimizer**：在大规模 [[3d-parallelism|3D 并行]] 训练中，如果模型权重已由 TP+PP 放下，通常只需开启 **ZeRO-1 等价的分布式优化器 **（零额外通信量），而不必启用通信更重的 ZeRO-3。
