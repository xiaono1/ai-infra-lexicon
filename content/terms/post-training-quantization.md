---
title: PTQ: AWQ, GPTQ & SmoothQuant
zhTitle: 训练后量化主流算法
aliases: ["Post-Training Quantization", "W4A16", "W8A8", "AWQ", "GPTQ", "SmoothQuant"]
category: kernels-memory
summary: 无需重新训练模型，仅用少量校准数据将高精度权重（及激活）压缩至 INT4/INT8/FP8，是突破推理显存容量与带宽墙的核心手段。
frameworks: ["vLLM", "TensorRT-LLM", "SGLang", "Marlin", "AutoAWQ", "llama.cpp"]
related: ["mixed-precision-fp8", "arithmetic-intensity", "roofline-model", "kv-cache"]
references:
  - title: "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (MLSys 2024 Best Paper)"
    url: "https://arxiv.org/abs/2306.00978"
    note: MIT 提出基于激活分布识别关键权重通道的免反传量化方法 AWQ
  - title: "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models (ICML 2023)"
    url: "https://arxiv.org/abs/2211.10438"
    note: 通过等价数学变换把激活离群值平滑迁移至权重，打通 W8A8 硬件整数计算加速
---

## 为什么需要它

大模型部署面临两大现实成本障碍：
1. **装不下**：一个 70B BF16 模型仅权重就占 140 GB，至少需要 2 张 80GB 旗舰卡，单卡或消费级硬件根本无法运行；
2. **读太慢**：在低并发 Decode 阶段，推理速度几乎完全取决于把模型权重从 HBM 读出来的带宽时间（[[roofline-model|Memory-bound]]）。把权重从 16-bit 压到 4-bit，搬运数据量直接变为原来的 **1/4**，理论解码速度最高可翻近 3–4 倍。

**训练后量化（PTQ）** 只需几百条校准样本与数分钟至数小时离线转换，即可显著压缩模型并加速推理。

## 核心原理

大模型 PTQ 的最大拦路虎是**激活离群值（Activation Outliers）**：当模型规模超过约 6B 时，某些特定隐藏通道的激活值会比其他通道大 100 倍，直接量化会产生毁灭性截断误差。三大代表算法分别给出了优雅解法：

### 1. GPTQ（仅权重量化，W4A16）

基于二阶海森矩阵（Hessian）近似的逐列贪心量化算法：按顺序将权重矩阵的每一列量化为 INT4 后，立刻计算该列引入的输出重构误差，并利用逆海森矩阵把误差**最优补偿到尚未量化的剩余权重列中**。压缩率高，但对校准集略有轻微过拟合倾向。

### 2. AWQ（激活感知仅权重量化，W4A16）

洞察到**并非所有权重同等重要**：约 1% 对应着超大激活通道的“显著权重（Salient Weights）”决定了绝大部分精度。如果把这 1% 单独留成 FP16 会破坏硬件规整性，AWQ 巧妙采用**通道级等价缩放**：
- 在离线阶段将显著通道的权重乘以缩放因子 $s > 1$（从而降低其相对量化舍入误差），同时将前一层的对应激活除以 $s$（数学上 $Y = (X / s) \cdot (s W)$ 完全等价，且 $1/s$ 可以无损合并进前一层 RMSNorm 权重中！）。
- 不依赖反向传播，泛化性极强且量化速度极快。

### 3. SmoothQuant（权重与激活双量化，W8A8）

W4A16 只省了显存读写，计算时仍需反量化回 FP16 算矩阵乘，在 Compute-bound（大 Batch / Prefill）下无法享受低精度算力翻倍。为了实现 **W8A8（INT8 × INT8 或 FP8 × FP8）**，SmoothQuant 同样利用数学等价缩放 $Y = (X \text{diag}(s)^{-1}) \cdot (\text{diag}(s) W)$，将**极难量化的激活尖峰“削峰平滑”并转移到原本很好量化的权重上**，使权重和激活同时变得平滑易量化。

## 工程权衡与实践

| 方案 | 量化模式 | 主要收益场景 | 核心瓶颈与算子要求 |
| :--- | :--- | :--- | :--- |
| **AWQ / GPTQ** | `W4A16`（组大小 128） | **中小 Batch Decode**、单卡/端侧部署（省 70% 显存） | 极度依赖高性能融合反量化 GEMM 核函数（如 **Marlin** Kernel） |
| **SmoothQuant / FP8** | `W8A8` | **大 Batch / Prefill 高吞吐服务 **（算力与带宽双双翻倍） | 在 Hopper+ GPU 上直接用原生 [[mixed-precision-fp8|FP8]] 通常比 INT8 SmoothQuant 精度更好、更易维护 |

- **Marlin 算子的决定性作用**：朴素 W4A16 如果先把 INT4 权重反量化写回显存再做 FP16 GEMM，速度反而比纯 FP16 更慢！生产引擎（vLLM / SGLang）普遍使用 **Marlin** 等高度优化的融合算子，在数据从 HBM 搬入寄存器的流水线途中即时解包反量化并喂给 Tensor Core，才能把 4-bit 带宽优势真正兑现成延迟下降。
- **量化与 KV Cache 的组合**：超长上下文部署中，常将 W4A16/FP8 权重量化与 **FP8 KV Cache 量化** 联合使用，同时释放静态权重与动态缓存显存。
