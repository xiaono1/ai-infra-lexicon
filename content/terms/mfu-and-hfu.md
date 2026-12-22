---
title: MFU & HFU
zhTitle: 模型算力利用率与硬件算力利用率
aliases: ["Model FLOPs Utilization", "Hardware FLOPs Utilization", "6ND"]
category: cluster-ops
summary: 衡量大模型训练算力效率的黄金指标：MFU 仅计入模型理论必需的前反向计算量，HFU 额外包含激活重计算等硬件实际执行的全部算力。
frameworks: ["PaLM", "Megatron-LM", "Llama 3", "TorchTitan"]
related: ["goodput", "activation-checkpointing", "roofline-model", "comm-comp-overlap", "mixed-precision-fp8"]
references:
  - title: "PaLM: Scaling Language Modeling with Pathways (JMLR 2023)"
    url: "https://arxiv.org/abs/2204.02311"
    note: Google 正式确立 MFU 与 HFU 定义，使其成为跨硬件、跨框架横向比较训练效率的统一标尺
---

## 为什么需要它

早期衡量训练系统性能常看“GPU Utilization（`nvidia-smi` 里的 Util%）”或“每秒处理样本数”，但两者都极具误导性：
- `nvidia-smi` 的 GPU 利用率只统计“采样窗口内有没有任意 CUDA Kernel 在跑”，哪怕只有一个极慢的访存算子占着 1% 的 Tensor Core，也会显示 **100% Util**；
- 不同模型参数量和序列长度下，单纯对比 Tokens/s 毫无跨项目可比性。

Google 在 PaLM 论文中提出的 **MFU（Model FLOPs Utilization）** 成为全行业衡量训练基础设施硬实力的通用标尺。

## 核心原理与标准计算公式

### 1. MFU（模型算力利用率）

MFU 衡量的是：**系统实际产出的“理论最小必需模型计算吞吐”，占硬件标称峰值算力（如 H100 BF16 989 TFLOPS）的百分比**：

$$\text{MFU} = \frac{\text{Observed Tokens/sec} \times \text{Model FLOPs per Token}}{N_{\text{GPU}} \times \text{Peak Hardware FLOPs/sec}}$$

对于参数量为 $N$ 的稠密 Transformer（排除 Embedding），常规不计激活重计算时，每个 Token 的标准训练计算量遵循著名的 **$6N$ 近似法则 **（前向 $2N$，反向输入梯度 $2N$ + 权重梯度 $2N$）；若计入自注意力与长上下文二次项（序列长度 $S$、层数 $L$、隐藏维 $d$，或 $n_h d_h$）：

$$\text{Model FLOPs per Token} \approx 6N + 12 \cdot L \cdot S \cdot d \quad (\text{精确公式还会扣除因果掩码一半注意力})$$

### 2. HFU（硬件算力利用率）

当开启 [[activation-checkpointing|全量激活重计算]] 时，硬件在反向传播中实际上额外多算了一遍前向（单 Token 变成约 $8N$ FLOPs）。
- **HFU** 把重计算的额外 FLOPs 也算进分子，反映“GPU 芯片本身有多忙”；
- **MFU** 坚决不把重计算算进分子，只认最终推进模型收敛的“有效理论计算量”！

因此恒有 $\text{HFU} \ge \text{MFU}$。若某系统 HFU 高达 62% 而 MFU 只有 46%，说明底层算子写得很棒，但为了省显存开了过重的全量激活重计算，正把大量算力花在重复计算上。

## 工程权衡与实践

- **主流健康水位参考**：
  - 在千卡级 H100/H200 BF16 稠密模型训练中，**45%–55% MFU** 已属顶级工程水准（如 Llama 3 405B 在 16K H100 上实测约 38%–43% MFU，中小规模稠密模型可达 55%+）；
  - MoE 模型因存在大量细粒度 Grouped GEMM 与跨机 `All-to-All` 通信，按激活参数计算的 MFU 通常略低于稠密模型，一般在 30%–45% 区间。
- **警惕“口径魔术”**：横向对比各家论文公布的 MFU 时，务必核对三处口径细节：
  1. 分母用的是 **Dense 理论峰值** 还是包含 2:4 稀疏的虚标峰值（如 H100 BF16 实际稠密峰值为 989 TFLOPS，而非宣传页的 1979 TFLOPS）；
  2. 分子是否包含了注意力 $O(S^2)$ 项（长上下文下这一项占比很大）；
  3. 是单步稳态峰值 MFU，还是折算进故障重启与保存 Checkpoint 后的真实端到端 [[goodput|Effective MFU / Goodput]]。
- **MFU 不是终点**：过度调大 Batch Size 或用掉精度的方法刷高 MFU 毫无意义——最终目标是在给定美元预算和墙钟时间下把 Loss 降到最低。
