---
title: Arithmetic Intensity
zhTitle: 计算强度（计算密集 vs. 访存密集）
aliases: ["Operational Intensity", "Compute-bound", "Memory-bound", "FLOPs per Byte"]
category: metrics-bottlenecks
summary: 衡量一段计算每访问 1 字节显存所能执行的浮点运算次数（FLOPs/Byte），是区分大模型 Prefill 与 Decode 截然不同系统瓶颈的核心度量。
frameworks: ["Roofline Analysis", "CUDA / Triton", "LLM Inference Engines"]
related: ["roofline-model", "kv-cache", "gqa-and-mla", "flash-attention", "kernel-fusion"]
references:
  - title: "Transformer Inference Arithmetic (Kipply's Blog, 2022)"
    url: "https://kipp.ly/transformer-inference-arithmetic/"
    note: 用计算强度精炼推导大模型解码期临界 Batch Size 的经典文章
---

## 为什么需要它

在 AI Infra 讨论中，“Compute-bound（算力受限）”和“Memory-bound（显存带宽受限）”是最常出现的两个词。决定一个算子究竟落入哪一侧的精确数学标尺，正是**计算强度（Arithmetic Intensity，又称 Operational Intensity）**。

## 核心原理与直观推导

计算强度定义为总浮点运算量（FLOPs）与总片外内存读写字节数（Bytes）之比：

$$\text{Arithmetic Intensity } (I) = \frac{\text{Total FLOPs}}{\text{Total HBM Bytes Accessed}} \quad [\text{FLOPs/Byte}]$$

将 $I$ 与硬件的 [[roofline-model|Roofline 拐点]] $I^* = \text{Peak FLOPs} / \text{Peak Bandwidth}$（H100 BF16 下约为 **295 FLOPs/Byte**）比较，就能立刻看穿大模型中最核心的物理现象：

### 案例一：线性层 GEMM（Prefill / 大 Batch vs. 单请求 Decode）

考虑一个输入维度为 $[B, K]$ 与权重矩阵 $[K, N]$ 的 BF16 矩阵乘法（每元素 2 字节）：
- 总计算量：$2 B K N$ FLOPs；
- 访存量（读输入 + 读权重 + 写输出）：$2(BK + KN + BN)$ 字节；
- 当 $K, N$ 远大于批大小 $B$（即小 Batch 自回归 Decode）时，权重读取 $2KN$ 占绝对主导：

$$I_{\text{GEMM}} = \frac{2 B K N}{2(BK + KN + BN)} \approx \frac{2 B K N}{2 K N} = B \text{ FLOPs/Byte}$$

**一个震撼而极其有用的工程直觉由此诞生**：
- 在 BF16 下，对于 Linear 层，**每步处理的有效 Token 数（Batch Size $B$）近似就等于它的计算强度！**
- **单请求 Decode（$B=1$）**：计算强度仅 **1 FLOP/Byte**，距离 H100 的 295 拐点差了将近 **300 倍**！GPU 99.6% 的算力都在空转等权重从 HBM 搬过来（极度 **Memory-bound**）；
- **大并发 Decode 或 Prefill（$B \ge 295$）**：一旦批内 Token 数跨过 ~300 门槛，Linear 层立刻跨入 **Compute-bound**，Tensor Core 开始满载轰鸣。
- 如果把权重从 BF16（2 字节）量化到 INT4（0.5 字节，如 [[post-training-quantization|AWQ]]），分母缩小 4 倍，计算强度立刻提升 4 倍，达到算力饱和所需的临界 Batch Size 也随之降为原来的 1/4！

### 案例二：Decode 阶段的 Attention 算子

即便把 Batch 堆到 256 让 Linear 层进入 Compute-bound，解码阶段的 **Attention 算子** 依然顽固地停留在 Memory-bound：因为每条请求都有自己独立的 [[kv-cache|KV Cache]]，**无法跨请求共享读取**！
- 标准 MHA 中，1 个 Query 头读入 1 个 BF16 Key/Value 向量只做 2 次乘加运算，计算强度永远卡死在 **~1 FLOP/Byte**，增大 Batch Size 毫无帮助；
- 这也从第一性原理彻底解释了为什么 [[gqa-and-mla|GQA 与 MLA]] 如此关键——GQA 让 $g$ 个 Query 头共享读入同一份 K/V，直接把解码 Attention 的计算强度拉高 $g$ 倍；MLA 更是通过低秩压缩与矩阵吸收将单份 KV 访存复用给全部 $n_h$ 个头，一举把长上下文解码推近 Compute-bound！

## 工程权衡与实践

- **逐元素算子天生 Memory-bound**：RMSNorm、SiLU、RoPE、Residual Add 等算子的计算强度通常低于 1–3 FLOPs/Byte，唯一的出路就是 [[kernel-fusion|算子融合]]——把它们合并读写或融进 GEMM 的 Epilogue，消灭独立 HBM 访存。
- **硬件趋势加剧“内存墙”**：从 V100 → A100 → H100 → B200，GPU 的低精度 Tensor Core 算力飙升了数十倍，而 HBM 显存带宽只增长了约 4–8 倍，导致硬件拐点 $I^*$ 持续向右飙升（FP8/FP4 下高达 600–1200+）。这意味着未来大模型架构（如 MLA、[[linear-attention-and-ssm|线性注意力]]）与推理引擎（如 [[speculative-decoding|投机解码]]）的创新重心只会越来越向“提升计算强度、省带宽”倾斜。
