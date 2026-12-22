---
title: RoPE & Context Extension
zhTitle: 旋转位置编码与长上下文外推
aliases: ["Rotary Position Embedding", "YaRN", "NTK-Aware Scaling", "Long Context"]
category: architecture
summary: 通过复平面旋转矩阵将相对位置信息注入 Query 与 Key 向量，并借助频域缩放（如 YaRN）将上下文窗口从数 K 扩展至百万级。
frameworks: ["Llama", "Qwen", "DeepSeek", "vLLM", "FlashAttention"]
related: ["gqa-and-mla", "kv-cache", "prefix-caching", "context-parallelism"]
references:
  - title: "RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)"
    url: "https://arxiv.org/abs/2104.09864"
    note: 苏剑林等提出旋转位置编码 RoPE，成为当代 LLM 的事实标准位置编码
  - title: "YaRN: Efficient Context Window Extension of Large Language Models (ICLR 2024)"
    url: "https://arxiv.org/abs/2309.00071"
    note: 提出按频率分段插值与注意力温度缩放的长上下文外推方法 YaRN
---

## 为什么需要它

自注意力机制本身对输入顺序是置换不变的（Permutation-invariant），必须注入位置信息。早期绝对位置编码难以泛化到训练长度之外，而显式相对位置偏置（如 ALiBi / T5 Bias）会在每个位置构造 $N \times N$ 偏置矩阵，不利于 [[flash-attention|FlashAttention]] 等 IO 感知算子优化。

**RoPE（Rotary Position Embedding）** 仅通过逐元素的二维旋转变换就在点积中自然涌现出相对位置关系，同时不破坏线性注意力或 FlashAttention 的内存访问结构，成为现代大模型的绝对主流。

## 核心原理

### 1. 二维子空间旋转

RoPE 将维度为 $d$ 的 Query/Key 向量两两配对，视作 $d/2$ 个二维复平面向量。对位置 $m$ 的向量，第 $i$ 对分量旋转角度 $m\theta_i$，其中基础频率按几何级数衰减：

$$\theta_i = b^{-2i/d}, \quad i \in \{0, 1, \dots, d/2 - 1\}$$

其中 $b$ 为 Base Frequency（早期常用 $10^4$，长上下文模型普遍调大至 $5 \times 10^5$ 甚至 $10^7$）。

由于旋转矩阵满足正交性 $R_m^\top R_n = R_{n-m}$，Query 和 Key 的点积自然只依赖相对距离 $n - m$：

$$(R_m q)^\top (R_n k) = q^\top R_{n-m} k$$

高频分量（小 $i$）旋转快，负责分辨局部近邻相对位置；低频分量（大 $i$）旋转慢，负责长距离位置区分。

### 2. 长上下文外推（ABF / NTK / YaRN）

当推理长度超过预训练窗口时，低频维度会落入未见过的旋转角度导致崩坏。主流扩展策略围绕“调整各频段波长”展开：
- **Position Interpolation（PI）**：把所有位置线性压缩 $m' = m / s$，但会过度挤压高频维度，伤害局部精细区分度。
- **ABF / NTK-Aware Scaling**：增大旋转底数 $b$（Adjusted Base Frequency），拉长低频周期而基本保留高频分辨率。
- **YaRN**：按波长将维度分为高频（不插值）、中频（平滑过渡）与低频（插值）三段，同时对注意力 Softmax 施加温度补偿系数，仅需极少长文本微调即可将窗口扩展 8×–32×。

## 工程权衡与实践

- **KV Cache 必须存储 RoPE 之后的 Key 吗？**
  - 常规推理引擎在写入 [[kv-cache|KV Cache]] 前已完成 RoPE 旋转，因此缓存中的 Key 绑定了绝对位置 $m$。这直接影响 [[prefix-caching|Prefix Caching]] 的复用约束：只有从第 0 个 Token 起完全一致的前缀才能直接命中缓存；若想复用文档中间某一段（非前缀位置），需缓存未旋转的 Key（Pre-RoPE KV）并在复用时重新施加新位置旋转。
- **与 MLA 的耦合**：如 [[gqa-and-mla|GQA & MLA]] 所述，RoPE 矩阵位于 $q^\top$ 和 $k$ 之间，阻断了低秩矩阵吸收，因此 DeepSeek 采用 **Decoupled RoPE** 将携带位置信息的极小维度拆离出来。
- **融合算子**：RoPE 属于典型的逐元素访存密集操作，生产框架普遍将其与 QKV 投影或 Reshape-and-Cache 融合为单个 [[kernel-fusion|Fused Kernel]] 以消除额外 HBM 读写。
