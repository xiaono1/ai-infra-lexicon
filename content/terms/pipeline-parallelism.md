---
title: Pipeline Parallelism
zhTitle: 流水线并行
aliases: ["PP", "1F1B", "Interleaved 1F1B", "ZeroBubble", "DualPipe"]
category: parallelism
summary: 按网络层将大模型纵向切分到多个阶段（Stage）并按微批次流水线执行，用极低通信量跨越机间边界，但核心挑战在于压缩流水线气泡（Bubble）。
frameworks: ["Megatron-LM", "DeepSpeed", "TorchTitan", "DeepSeek DualPipe"]
related: ["3d-parallelism", "tensor-parallelism", "comm-comp-overlap", "mfu-and-hfu"]
references:
  - title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (SC 2021)"
    url: "https://arxiv.org/abs/2104.04473"
    note: 提出 1F1B 与 Interleaved 1F1B（虚拟流水线阶段）调度策略
  - title: "Zero Bubble Pipeline Parallelism (ICLR 2024)"
    url: "https://arxiv.org/abs/2401.10241"
    note: 将反向传播拆分为输入梯度（B）与权重梯度（W），把流水线气泡压缩至接近零
---

## 为什么需要它

当模型规模超过单个 8 卡节点（[[tensor-parallelism|TP]] 的通信天花板）时，必须把模型切分到多个计算节点上。节点间网络带宽通常比机内 NVLink 低一个数量级，因此需要一种**通信频次低、只传点对点（P2P）激活边界**的切分方式——这就是**流水线并行（PP）**。

## 核心原理

将 $L$ 层 Transformer 纵向切分为 $p$ 个连续的 Stage（每个 Stage 负责 $L/p$ 层）。如果直接把整个全局 Batch 顺序推过各个 Stage，任意时刻只有 1 个 Stage 在工作，其余 $p-1$ 个 Stage 都在空等。

因此，PP 将一个全局 Batch 拆分为 $m$ 个 **Micro-batch（微批次）** 流水线推进，并围绕**降低气泡率（Bubble Fraction）** 与**降低激活显存**演进出多代调度器：

### 1. GPipe vs. 1F1B（One Forward One Backward）

- **GPipe**：先跑完所有 $m$ 个 Micro-batch 的前向，再统一跑反向。气泡率为 $\frac{p-1}{m+p-1}$，但每个 Stage 必须同时缓存全部 $m$ 个 Micro-batch 的激活，显存压力极大。
- **1F1B**：进入稳态后，每个 Stage 交替执行“1 次前向 + 1 次反向”，算完反向立刻释放该 Micro-batch 的激活，将峰值激活显存上限从 $O(m)$ 压降至 $O(p)$。

```text
1F1B 稳态示意 (p=4 Stage):
Stage 0: F1 F2 F3 F4 | B1 F5 B2 F6 | B3 B4 B5 B6
Stage 1:    F1 F2 F3 | B1 F4 B2 F5 | B3 F6 B4 B5 B6
Stage 2:       F1 F2 | B1 F3 B2 F4 | B3 F5 B4 F6 B5 B6
Stage 3:          F1 | B1 F2 B2 F3 | B3 F4 B4 F5 B5 F6 B6
         ▲ Warmup ▲    ▲ Steady ▲     ▲ Cooldown ▲
```

### 2. Interleaved 1F1B（虚拟阶段交错）

让每张卡不再只持有 1 个连续大块，而是持有 $v$ 个更小的非连续 **Virtual Stage **（如卡 0 负责第 1–2 层和第 9–10 层）。气泡率可缩小为原来的 $1/v$：

$$\text{Bubble Ratio}_{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1}$$

代价是 Stage 间的 P2P 点对点通信量增加了 $v$ 倍。

### 3. ZeroBubble 与 DualPipe

- **ZeroBubble（ZB-H1 / ZB-V）**：洞察到反向传播由两部分组成——对输入的求导 $B$（前一级 Stage 依赖它继续反向）和对权重的求导 $W$（只更新本地梯度，**不阻塞任何其他 Stage**）。于是将 $W$ 延迟调度，精准填进原本的流水线空泡里，实现近似零气泡。
- **DualPipe（DeepSeek-V3）**：从流水线两端同时双向注入微批次，并将 [[moe-architecture|MoE]] 的跨节点 `All-to-All` 通信与注意力/FFN 计算在反向/前向块间严密重叠，在大幅降低气泡的同时把 MoE 通信开销压至极低。

## 工程权衡与实践

- **Micro-batch 数量与显存的拉锯**：减小气泡需要 $m \gg p$（通常要求 $m \ge 4p$），但过大的全局 Batch Size 会影响收敛泛化；同时首尾 Stage 因额外承载 Embedding / LM Head / Loss 计算，极易造成显存与时间不均，通常需要减少首尾 Stage 分配的 Transformer 层数。
- **训练 vs. 推理中的 PP**：在训练中 PP 是万卡级 [[3d-parallelism|3D 并行]] 的标配；在在线推理中，PP 无法降低单个请求的延迟，仅在单机显存装不下超大模型权重（且不想跨机跑 TP）时用于提升总体吞吐。
