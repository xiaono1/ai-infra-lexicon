---
title: RMSNorm, QK-Norm & SwiGLU
zhTitle: 现代 Transformer 稳定与算子友好组件
aliases: ["RMSNorm", "SwiGLU", "Pre-Norm", "QK-Norm"]
category: architecture
summary: 当代大模型事实标准的归一化与门控激活组合：兼顾超大规模训练的数值稳定性、低精度友好性与 GPU 算子融合效率。
frameworks: ["Llama", "Qwen", "Gemma", "DeepSeek", "Transformer Engine"]
related: ["kernel-fusion", "mixed-precision-fp8", "activation-checkpointing"]
references:
  - title: "Root Mean Square Layer Normalization (NeurIPS 2019)"
    url: "https://arxiv.org/abs/1910.07467"
    note: 提出 RMSNorm，去掉均值中心化以降低归约开销并保持训练效果
  - title: "GLU Variants Improve Transformer (2020)"
    url: "https://arxiv.org/abs/2002.05202"
    note: Noam Shazeer 提出 SwiGLU 等门控线性单元变体
---

## 为什么需要它

原始 Transformer（2017）采用 **Post-LayerNorm + ReLU FFN**。但当模型规模扩大至百亿、千亿参数并使用 [[mixed-precision-fp8|BF16/FP8 低精度训练]] 时，这一经典组合暴露出两个棘手问题：
1. **梯度爆炸与注意力 Logit 发散**：Post-Norm 导致深层梯度难以直传，且 Q/K 点积随训练推进容易出现超大数值，引爆 Softmax 溢出或 Loss Spike；
2. **访存开销高**：LayerNorm 属于低算术强度的逐元素归约算子，需要两次统计量计算（均值 + 方差），拖慢整网耗时。

现代大模型因此逐步收敛到了 **Pre-RMSNorm + QK-Norm + SwiGLU** 这一高度工程化的标准组件栈。

## 核心原理

### 1. Pre-RMSNorm（均方根归一化）

相比标准 LayerNorm，**RMSNorm** 省略了减均值（Re-centering）步骤，仅按均方根（Root Mean Square）做缩放（Re-scaling）：

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$

将其置于残差分支之前（**Pre-Norm**）保留了一条从顶层直达底层的无阻尼残差高速公路，使千亿级模型在无复杂 Warmup 技巧下也能稳定收敛；去掉均值计算也减少了一次规约统计，使 [[kernel-fusion|Fused RMSNorm + Residual Add]] 算子速度提升约 15%–40%。

### 2. QK-Norm（查询-键归一化）

在 Q 和 K 做点积注意力之前，分别对每个注意力头的 $Q$ 与 $K$ 向量施加一次 RMSNorm（或 LayerNorm）。这一极小开销的改动能够从根本上限制注意力 Logits 的模长增长，在长上下文训练、多模态混合训练以及 FP8 极低精度训练中显著抑制 **Loss Spike **（如 Qwen3、Gemma 2/3、ViT-22B 均广泛采用）。

### 3. SwiGLU（门控线性单元激活）

将传统两矩阵 FFN（`Up -> ReLU -> Down`）替换为带门控分支的三矩阵结构：

$$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}$$

为了与传统 $4d$ 隐藏维度的两矩阵 FFN 保持相同参数量与计算量，SwiGLU 通常将中间维度设为 $\frac{8}{3}d$（工程上会向上对齐至 128 或 256 的整数倍，以契合 GPU Tensor Core 的 Tile 对齐要求）。

## 工程权衡与实践

- **权重合并与融合**：推理和训练引擎通常把 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 沿输出维拼接为单个大矩阵 `gate_up_proj`，只需启动一次更大规模的 GEMM 即可同时算出两路输出，再配合一个融合的 `SiLU_and_Mul` Kernel 写回结果，减少 Kernel Launch 与 HBM 访存。
- **激活显存代价**：SwiGLU 引入了额外的门控中间激活张量，反向传播时需要保存用于求导，因此常与 [[activation-checkpointing|选择性激活重计算]] 配合——只丢弃廉价的激活/归一化中间值而在反向时重算，无需重算昂贵的 GEMM。
- **高精度累加要求**：即便整网采用 BF16/FP8 计算，RMSNorm 内部的平方和归约仍必须在 **FP32** 中累加，否则大维度下会产生严重的精度截断。
