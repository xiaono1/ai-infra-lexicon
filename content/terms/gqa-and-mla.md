---
title: GQA & MLA
zhTitle: 分组查询注意力与多头潜在注意力
aliases: ["Grouped-Query Attention", "Multi-Head Latent Attention", "MQA"]
category: architecture
summary: 通过共享 Key/Value 头或低秩联合压缩来大幅削减推理期 KV Cache 显存占用与带宽消耗的现代注意力架构演进路线。
frameworks: ["Llama 3", "Qwen", "DeepSeek-V2/V3", "vLLM", "SGLang"]
related: ["kv-cache", "arithmetic-intensity", "flash-attention", "rope-and-context-extension"]
references:
  - title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (EMNLP 2023)"
    url: "https://arxiv.org/abs/2305.13245"
    note: Google 提出 GQA，系统对比 MHA、GQA 与 MQA 的质量与吞吐权衡
  - title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (2024)"
    url: "https://arxiv.org/abs/2405.04434"
    note: 提出 MLA（Multi-Head Latent Attention）与矩阵吸收推理优化
---

## 为什么需要它

在标准多头注意力（MHA）中，每个 Query 头都对应独立的 Key 和 Value 头。进入自回归解码（Decode）阶段时，每生成一个新 Token 都需要把历史所有 Token 的 [[kv-cache|KV Cache]] 从 GPU HBM 完整读取一遍。由于解码阶段的 [[arithmetic-intensity|计算强度]] 极低，推理吞吐很快被 **HBM 显存容量与带宽** 双重锁死。

如果只用纯系统手段（如量化或卸载）难以进一步扩大 Batch Size，就必须从模型架构本身入手，在尽量不损失模型表达能力的前提下压缩每个 Token 的 KV 状态体积。

## 核心原理

从 MHA 到 MQA、GQA 再到 MLA，本质上是在**注意力容量**与 **KV Cache 字节数** 之间寻找更优的帕累托前沿：

```text
MHA:  Q1 Q2 Q3 Q4    (每个 Q 头独立拥有 K/V)
      |  |  |  |
      K1 K2 K3 K4

GQA:  Q1 Q2  Q3 Q4   (每 G 个 Q 头共享一组 K/V)
       \ /    \ /
       KV1    KV2

MLA:  h_t ──(低秩压缩 W_DKV)──► c_t^{KV}  [仅缓存极小的潜在向量]
                                   │
                       推理时通过矩阵吸收与 W_Q 合并
```

### 1. MQA 与 GQA（共享头策略）

- **MQA（Multi-Query Attention）**：所有 $n_h$ 个 Query 头共享同一组 K/V 头，KV Cache 直接缩小 $n_h$ 倍，但训练稳定性与长上下文质量容易下降。
- **GQA（Grouped-Query Attention）**：将 $n_h$ 个 Query 头分成 $n_{kv}$ 组（通常分组比 $g = n_h / n_{kv}$ 为 4 或 8），组内共享 K/V。KV Cache 体积按比例缩减：

$$\text{KV Size}_{\text{GQA}} = \frac{n_{kv}}{n_h} \cdot \text{KV Size}_{\text{MHA}}$$

与此同时，解码阶段读取一份 K/V 数据可服务 $g$ 个 Query 头，等价于将注意力算子的算术强度提升近 $g$ 倍。

### 2. MLA（Multi-Head Latent Attention）

DeepSeek-V2 提出的 MLA 走出了一条更彻底的低秩压缩路线：不再直接缓存展开后的多头 Key 和 Value，而是将隐状态 $h_t$ 投影到一个极低维的联合潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（例如 $d_c = 512 \ll n_h d_h$），**推理时只缓存 $c_t^{KV}$**。

更精妙的是**权重吸收（Weight Absorption）** 技巧：生成 K/V 时的升维矩阵 $W^{UK}, W^{UV}$ 可以在数学上分别合并进 Query 投影矩阵 $W^{UQ}$ 和输出投影矩阵 $W^O$ 中，从而避免在 Decode 阶段重新把 $c_t^{KV}$ 还原为庞大矩阵。

由于 [[rope-and-context-extension|RoPE]] 具有位置敏感性无法直接跨线性变换吸收，MLA 将位置信息拆分为一小段解耦的共享 Key（Decoupled RoPE，$d_h^R = 64$）单独缓存。最终 MLA 相比常规 MHA 可削减超过 90% 的 KV Cache，同时保留甚至超过 MHA 的建模能力。

## 工程权衡与实践

| 架构 | KV Cache 压缩比 | 解码算子复杂度 | TP 切分注意事项 |
| :--- | :--- | :--- | :--- |
| **MHA** | 1× | 标准 FlashAttention | 按头数均匀切分即可 |
| **GQA** | `4×–8×` | 原生支持良好 | 当 [[tensor-parallelism|TP]] 路数大于 $n_{kv}$ 时，K/V 头需跨卡复制 |
| **MLA** | `15×–30×+` | 需区分 Prefill（非吸收）与 Decode（矩阵吸收）双路径 Kernel | Decode 阶段常采用 DP Attention 避免小维度切分浪费 |

- **GQA 的工程甜点**：Llama 3、Qwen 2.5/3 等开源主力普遍采用 GQA，在 [[flash-attention|FlashAttention]] 和 [[paged-attention|PagedAttention]] 中已有高度优化的现成 Kernel，几乎零额外适配成本。
- **MLA 的内核适配**：MLA 在 Prefill 阶段计算量大，直接展开 $K, V$ 走标准 FlashAttention 更划算；在 Decode 阶段带宽受限，切换至吸收模式（Absorbed MLA，如 FlashMLA / SGLang MLA Kernel）才能释放最大吞吐优势。
