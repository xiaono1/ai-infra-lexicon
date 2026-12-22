---
title: Comm-Comp Overlap
zhTitle: 通信计算重叠
aliases: ["Computation-Communication Overlap", "Async Prefetch", "Async TP", "DualPipe Overlap"]
category: networking-comm
summary: 利用独立 CUDA Stream 与数据切分流水线，让跨卡网络通信与 GPU 矩阵计算并发执行，把原本暴露在关键路径上的通信时间“隐藏”到计算时间背后。
frameworks: ["Megatron-LM", "PyTorch FSDP", "DeepSeek DualPipe", "Transformer Engine"]
related: ["collective-communication", "nccl", "zero-and-fsdp", "tensor-parallelism", "expert-parallelism"]
references:
  - title: "PyTorch Async Tensor Parallelism & SymmMem Documentation"
    url: "https://pytorch.org/tutorials/intermediate/TP_tutorial.html"
    note: 介绍通过微切块把原本串行阻塞的 TP 通信与 GEMM 计算细粒度重叠的技术
  - title: "DeepSeek-V3 Technical Report — DualPipe Algorithm (2024)"
    url: "https://arxiv.org/abs/2412.19437"
    note: 通过细粒度计算块与双向流水线几乎完全隐藏跨节点 MoE All-to-All 通信
---

## 为什么需要它

在理想零通信世界里，GPU 的算力利用率仅受限于单卡计算效率；但在真实分布式集群中，每一步训练或推理都穿插着大量 [[collective-communication|集合通信]]（DP 梯度归约、FSDP 参数拉取、TP 激活汇总、EP 专家分发）。

如果采用朴素的串行执行（`算完第 i 层 → 阻塞等通信完 → 再算第 i+1 层`），总耗时等于 $T_{\text{comp}} + T_{\text{comm}}$，通信占比往往高达 **20%–45%**，直接拉垮 [[mfu-and-hfu|MFU]]。**通信计算重叠（Comm-Comp Overlap）** 的目标就是把总耗时压缩至接近理想下界：

$$T_{\text{total}} \approx \max(T_{\text{comp}},\, T_{\text{comm}})$$

## 核心原理

GPU 硬件支持在不同 **CUDA Stream** 上并发调度计算内核与通信传输。根据并行维度的不同，重叠粒度由粗到细分为三层：

```text
串行执行 (无重叠):
Compute Stream: [=== Layer 1 ===]            [=== Layer 2 ===]
Comm Stream:                      [== Comm ==]                 [== Comm ==]

通信计算重叠 (流水线隐藏):
Compute Stream: [=== Layer 1 ===][=== Layer 2 ===][=== Layer 3 ===]
Comm Stream:             [== Prefetch L2 ==][== Prefetch L3 ==]
```

### 1. 粗粒度层间重叠（DP / FSDP / PP）

- **DP / ZeRO-2 反向梯度重叠**：反向传播从顶层（第 $L$ 层）向底层（第 1 层）逐层求导。第 $L$ 层的梯度一旦算完，立刻在独立通信流发起异步 `AllReduce` / `ReduceScatter`，同时计算流毫不等待地继续算第 $L-1$ 层的反向传播。
- **FSDP / ZeRO-3 参数预取（Prefetch）**：正在计算第 $i$ 层时，通信流提前异步发起第 $i+1$ 层的 `AllGather` 拉取权重，等第 $i$ 层算完时第 $i+1$ 层权重已经就绪。

### 2. 细粒度算子内微切块重叠（Async TP / Ring Attention）

[[tensor-parallelism|张量并行（TP）]] 的 `AllGather / ReduceScatter` 位于紧邻矩阵乘的强数据依赖路径上，传统上无法层间重叠。**Async TP（如 PyTorch SymmMem / Transformer Engine Userbuffers）** 将输入激活沿 Token 维度切成 $K$ 个小块（Chunks）：
- 第 1 块完成 `AllGather` 就立刻启动对应的局部 GEMM，与此同时网络正在 `AllGather` 第 2 块；
- 同理，Row-Parallel GEMM 每算完一小块输出就立刻异步发往远端做 `ReduceScatter`，实现算子内部的细粒度重叠。

### 3. 双微批交替重叠（MoE Two-Batch Overlap / DualPipe）

在 [[expert-parallelism|MoE 专家并行]] 中，跨机 `All-to-All` 耗时很重且本身处于单层数据依赖链上。现代训练（DualPipe）与推理引擎（SGLang / vLLM Two-Batch Overlap）把当前批次拆成 A、B 两个微批：
- 当微批 A 正在网卡上传输 `All-to-All Dispatch` 时，GPU 正在全速计算微批 B 的 Attention 与共享专家；
- 角色乒乓互换，使网络引擎与 Tensor Core 始终双双满载。

## 工程权衡与实践

- **SM 争抢（Interference）**：正如 [[nccl|NCCL]] 词条所述，当通信内核需要借用 GPU SM 来搬运/归约数据时，重叠期间 GEMM 能用的 SM 变少，会导致原本 10 ms 的计算变慢成 11.5 ms（即并非免费的完美隐藏）。因此需要精准控制通信占用 SM 数（如 DeepSeek-V3 定制将 132 个 SM 中的 20 个专门分配给通信，其余 112 个专心算矩阵）。
- **显存换重叠**：提前预取下一层权重（FSDP Prefetch）或同时在飞两个微批（Two-Batch Overlap）都会增加**峰值显存占用**——如果显存本就濒临 OOM，过度激进的异步预取反而可能触发显存溢出或导致 CUDA 内存分配器频繁卡顿。
- **剖析验证工具**：衡量重叠是否真正生效，不能只看端到端速度，必须通过 **PyTorch Profiler / Nsight Systems（nsys）** 查看 Compute Stream 与 NCCL Stream 的时间轴——排查是否存在意外的 Host 同步点、CPU 发射滞后或显存锁阻塞了异步流并发。
