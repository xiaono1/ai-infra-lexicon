---
title: Mixed Precision & FP8
zhTitle: 混合精度与 FP8 训练推理
aliases: ["BF16", "FP8", "E4M3 / E5M2", "Block-wise Scaling", "MXFP4"]
category: kernels-memory
summary: 在神经网络不同环节混用低精度浮点格式（BF16 / FP8）与高精度累加（FP32），在保住收敛精度的前提下将算力吞吐翻倍并显著削减显存与通信量。
frameworks: ["NVIDIA Transformer Engine", "DeepGEMM", "PyTorch AMP", "vLLM", "SGLang"]
related: ["post-training-quantization", "roofline-model", "mfu-and-hfu", "zero-and-fsdp"]
references:
  - title: "FP8 Formats for Deep Learning (2022)"
    url: "https://arxiv.org/abs/2209.05433"
    note: NVIDIA、ARM 与 Intel 联合确立深度学习 FP8 双格式标准（E4M3 与 E5M2）
  - title: "DeepSeek-V3 Technical Report — FP8 Mixed Precision Training (2024)"
    url: "https://arxiv.org/abs/2412.19437"
    note: 提出细粒度 Tile/Block-wise 缩放与高精度周期累加，在 671B 模型上实现原生端到端 FP8 预训练
---

## 为什么需要它

浮点精度直接决定了 AI Infra 的三大核心资源上限：
1. **峰值算力翻倍**：在 NVIDIA H100/H200 上，FP8 Tensor Core 理论算力高达 **1979 TFLOPS**，正好是 BF16（989 TFLOPS）的 **2 倍**；
2. **显存与带宽减半**：权重、激活和 [[kv-cache|KV Cache]] 从 16-bit 降到 8-bit，容量与访存需求直接腰斩；
3. **通信量减半**：跨卡 `AllGather` 与 MoE `All-to-All` 发送 FP8 激活能显著缓解网络带宽瓶颈。

然而全网无脑降精度会导致梯度下溢（Underflow）、激活离群值截断与权重更新停滞，因此必须依靠**混合精度（Mixed Precision）** 机制精准分配数值精度。

## 核心原理

### 1. FP16 vs. BF16 vs. FP8（E4M3 / E5M2）

| 格式 | 位宽结构（符号-指数-尾数） | 动态范围 | 典型用途 |
| :--- | :--- | :--- | :--- |
| **FP32** | 1-8-23 | $\approx \pm 3.4 \times 10^{38}$ | 主权重、优化器状态、Norm/Softmax 归约累加 |
| **FP16** | 1-5-10 | $\approx \pm 6.5 \times 10^{4}$ | 易溢出，训练需配动态 Loss Scaling |
| **BF16** | 1-8-7 | 同 FP32 | 当代大模型默认训练基线，免 Loss Scaling |
| **FP8 E4M3** | 1-4-3 | $\pm 448$ | **前向权重与激活 **（尾数更多，精度更高） |
| **FP8 E5M2** | 1-5-2 | $\pm 57344$ | **反向梯度 **（指数更宽，容忍剧烈动态范围） |

### 2. FP8 训练的关键难题：离群值与细粒度缩放（Fine-grained Scaling）

由于 FP8 E4M3 的最大表示值仅 448，必须乘以缩放因子（Scale Factor）把张量映射到可表达区间内。早期 Per-Tensor 缩放（整张矩阵共用一个 Scale）一旦遇到大模型的激活离群值（Outliers），其余 99% 的正常数值都会被压成 0 导致精度崩盘。

现代原生 FP8 训练（以 DeepSeek-V3 与 Blackwell **MXFP8 / NVFP4** 微缩放格式为代表）采用**细粒度分组缩放**：
- **激活值**：按 `1 × 128`（每 128 个通道）在线动态计算独立缩放因子；
- **权重**：按 `128 × 128` 块级缩放；
- **高精度提升（Promotion）**：Hopper FP8 WGMMA 硬件指令内部累加器实际有效精度低于完整 FP32，长内积容易累积舍入误差。DeepGEMM 等方案每完成少量 K 维累加（如 4 个 MMA 步）就将部分和提升到 CUDA Core 的完整 FP32 寄存器中累加，从而把原生 FP8 训练的相对 Loss 误差压低到 **0.25% 以内**。

## 工程权衡与实践

- **不可降精度的“敏感区”**：即便宣称“全链路 FP8 训练/推理”，以下环节仍必须保留 BF16 或 FP32：Embedding 层、输出 LM Head、MoE 路由门控（Router）、归一化层（[[rmsnorm-and-swiglu|RMSNorm]]）、注意力 Softmax 统计量以及优化器一二阶矩与主权重。
- **训练 vs. 推理的 FP8 差异**：推理期的 FP8 量化（W8A8 / FP8 KV Cache）已经非常成熟，在 H100/H200/B200 上几乎是标配，通常带来 1.5×–1.9× 的吞吐提升且精度损失微乎其微；而原生 FP8 **预训练**对算子累加精度、缩放策略与数据稳定性极其敏感，需要软硬件高度协同。
- **下一代演进（FP4 / NVFP4）**：在 Blackwell（B200/GB200）架构上，硬件原生支持每 16 个元素共享一个 E4M3 缩放因子的 **NVFP4** 微缩放格式，正在把推理和部分训练场景推进 4-bit 时代。
