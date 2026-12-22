---
title: Roofline Model
zhTitle: 屋顶线性能模型
aliases: ["Roofline Analysis", "Ridge Point", "Compute Roof vs Memory Roof"]
category: metrics-bottlenecks
summary: 用一张双对数坐标图直观刻画任意算子或推理阶段受限于“硬件算力天花板”还是“显存带宽斜坡”的经典第一性原理性能分析模型。
frameworks: ["Nsight Compute (ncu)", "PyTorch Profiler", "Performance Modeling"]
related: ["arithmetic-intensity", "flash-attention", "kernel-fusion", "kv-cache", "speculative-decoding"]
references:
  - title: "Roofline: An Insightful Visual Performance Model for Multicore Architectures (CACM 2009)"
    url: "https://dl.acm.org/doi/10.1145/1498765.1498785"
    note: UC Berkeley 提出的经典硬件性能天花板视觉分析框架
  - title: "How to Scale Your Model — A Systems View of LLMs on TPUs (Google DeepMind, 2025)"
    url: "https://jax-ml.github.io/scaling-book/"
    note: 极佳的大模型训练与推理 Roofline 第一性原理定量手册
---

## 为什么需要它

面对一个跑得慢的算子、模型层或推理服务，盲目调参或重写代码往往南辕北辙：如果瓶颈卡在 HBM 显存带宽上，哪怕把算力翻倍也毫无提速；如果已经打满 Tensor Core 算力，再怎么优化访存也无济于事。

**Roofline Model（屋顶线模型）** 提供了一个极其简洁、精准的定量诊断坐标系，让你在写一行优化代码之前，就能先算出当前负载的理论速度上限与真正物理瓶颈。

## 核心原理

任何硬件加速器（如 GPU/TPU）在特定精度下由两个核心物理常数定义：
- **峰值算力 $\pi$**（Peak FLOPs/s，例如 H100 SXM BF16 约 $989\text{ TFLOPS}$）；
- **峰值显存带宽 $\beta$**（Peak HBM Bandwidth，例如 H100 SXM 约 $3.35\text{ TB/s}$）。

给定一个算法或算子的 [[arithmetic-intensity|计算强度（Arithmetic Intensity）]] $I$（单位：FLOPs / Byte），它在该硬件上**理论上绝对不可能超越的可达性能（Attainable Performance）** 由两条线构成的“屋顶”封顶：

$$P_{\text{max}}(I) = \min\big(\pi,\; \beta \cdot I\big)$$

```text
可达性能 (TFLOPS, 对数轴)
   ▲
 π ┼               ┌──────────────────────────  Compute-bound (算力屋顶)
   │             ╱ │  训练 / 长 Prefill / 大 Batch GEMM
   │           ╱   │
   │         ╱     │  ← Ridge Point (拐点 I* = π / β)
   │       ╱       │
   │     ╱  Memory-bound (带宽斜坡: 斜率 = β)
   │   ╱    Decode 小 Batch / RMSNorm / RoPE / 朴素 Attention
   └───────────────┼──────────────────────────► 计算强度 I (FLOPs/Byte, 对数轴)
                   I*
```

### 拐点（Ridge Point）$I^* = \pi / \beta$

拐点 $I^*$ 是硬件最关键的“**算力-带宽平衡比**”：
- **H100 SXM (BF16)**：$I^* = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295\text{ FLOPs/Byte}}$；
- **H100 SXM (FP8)**：$I^* = \frac{1979 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{590\text{ FLOPs/Byte}}$；
- **含义**：每从 HBM 读取 1 字节数据，你的算法至少要做 **295 次 BF16 浮点运算**，才能喂饱 Tensor Core；一旦低于这个阈值，就必然落入左侧的 **Memory-bound 斜坡**。

## 工程权衡与实践

Roofline 模型几乎统一解释了整本 AI Infra 词典中所有核心优化的方向：

1. **位于斜坡区（$I < I^*$，Memory-bound）怎么办？——想办法把点往右推，或减少字节数**：
   - **提升计算强度 $I$**：增大推理 Batch Size（[[continuous-batching|连续批处理]]）、把长 Prefill 混进 Decode（[[chunked-prefill|Chunked Prefill]]）、用 [[speculative-decoding|投机解码]] 一次验证多个 Token、用 [[kernel-fusion|算子融合]] 与 [[flash-attention|FlashAttention]] 消除中间 HBM 读写；
   - **架构/数值削减字节数**：[[gqa-and-mla|GQA/MLA]] 缩小 KV Cache，[[post-training-quantization|W4A16 量化]] 缩小权重搬运量。
2. **位于屋顶区（$I > I^*$，Compute-bound）怎么办？——抬高屋顶 $\pi$ 或逼近屋顶**：
   - 切换至更高理论峰值的数值格式（如 BF16 → [[mixed-precision-fp8|FP8]] / FP4），直接把屋顶抬高 2×–4×；
   - 如果实测点远远落在屋顶下方（既没打满算力也没打满带宽），通常是遭遇了 **Latency-bound / 调度墙**——例如 [[cuda-graph|CPU Kernel Launch 瓶颈]]、小矩阵维度不对齐、通信阻塞未重叠（见 [[comm-comp-overlap|Comm-Comp Overlap]]）或寄存器溢出。
3. **跨层级 Roofline**：除了 HBM 屋顶，还可以把横轴换成 **NVLink / RDMA 网络通信字节数**，画出“通信 Roofline”，用于定量判断某个并行维度（TP/FSDP/EP）的通信能否被计算彻底掩盖。
