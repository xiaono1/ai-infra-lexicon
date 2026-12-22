---
title: Activation Checkpointing
zhTitle: 激活重计算
aliases: ["Gradient Checkpointing", "Rematerialization", "Selective Recomputation"]
category: kernels-memory
summary: 在前向传播时主动丢弃部分层的中间激活张量，反向传播需要求导时再临时重新前向计算，以约 20%–33% 的额外算力换取大幅显存削减。
frameworks: ["PyTorch", "Megatron-LM", "DeepSpeed", "FSDP"]
related: ["flash-attention", "zero-and-fsdp", "tensor-parallelism", "mfu-and-hfu"]
references:
  - title: "Training Deep Nets with Sublinear Memory Cost (2016)"
    url: "https://arxiv.org/abs/1604.06174"
    note: 提出通过计算图检查点把激活显存从 O(L) 压缩至 O(√L) 的理论基础
  - title: "Reducing Activation Recomputation in Large Transformer Models (MLSys 2023)"
    url: "https://arxiv.org/abs/2205.05198"
    note: NVIDIA 提出 Selective Activation Recomputation，只重算高显存低 FLOPs 算子
---

## 为什么需要它

在反向传播计算权重梯度 $\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial Y} X^\top$ 时，框架必须保留前向传播产生的所有中间输入张量 $X$（即 **Activations / 激活值**）。

虽然 [[zero-and-fsdp|ZeRO / FSDP]] 已经能把静态的模型参数和优化器显存分摊得很小，但**激活显存与 Batch Size 和序列长度成正比**。在长上下文（如 32K–128K）或大 Micro-batch 训练中，激活值往往占据单卡 60% 以上的显存，成为触发 OOM 的头号杀手。

## 核心原理

**Activation Checkpointing（又称 Gradient Checkpointing 或 Rematerialization）** 的核心思想是经典的 **“以时间换空间（Compute-for-Memory Trade-off）”**：

### 1. 全量层检查点（Full Checkpointing）

前向传播经过一个 Transformer Block 时，只保留该层最开头的输入张量（Checkpoint），内部所有子层产生的中间激活全部立即释放。等到反向传播流回该层时，从保存的输入出发再重跑一遍该层的前向，恢复出全部中间激活用于求导。

- **显存收益**：激活显存从与层数 $L$ 线性相关骤降为只需保留 $L$ 个边界输入（或分段做到 $O(\sqrt{L})$）；
- **算力代价**：由于多跑了一遍前向，单步总计算量从常规的 $3\times$ 前向（1 前向 + 2 反向）增加到 $4\times$ 前向，带来约 **33% 的额外计算耗时 **（这也是 [[mfu-and-hfu|HFU 与 MFU 出现显著差值]] 的主要来源）。

### 2. 选择性激活重计算（Selective Activation Recomputation）

Megatron-LM 的深入剖析指出，并非所有算子都值得重算——不同算子的 **“每单位 FLOPs 所占用的激活字节数”** 差异悬殊：
- **Linear GEMM 层**：计算量极重（占整网绝大部分 FLOPs），但需要保存的输入激活相对较小；
- **Attention 核心、Dropout、[[rmsnorm-and-swiglu|RMSNorm / SwiGLU]] 逐元素操作**：计算量极轻（或本身受限于显存带宽），却会产生极其庞大的中间激活张量！

因此，**选择性重计算**只丢弃并重算这些“占显存大、重算极便宜”的算子，而完整保留昂贵大矩阵乘法的激活。最终可以用 **不到 5%–10% 的额外算力开销**，削减 **70% 以上** 的激活显存。

## 工程权衡与实践

- **为什么有时开了重计算吞吐反而更高？** 表面上看重计算增加了额外 FLOPs，但释放出来的大量显存允许我们增大 Micro-batch Size、减少 [[pipeline-parallelism|流水线并行]] 气泡或减少昂贵的跨卡切分，使 GPU Tensor Core 处于更饱和的算力区间，最终单步有效吞吐（Tokens/s）反而可能反超不开重计算的配置。
- **异步激活卸载（Activation Offloading）**：在 PCIe 带宽有富余时，除了“丢弃重算”，还可以把部分激活异步拷贝到 CPU DRAM，等反向快到达该层前再异步预取回 GPU 显存，在零额外计算开销下释放显存。
- **与 FlashAttention 的配合**：[[flash-attention|FlashAttention]] 内部已经天然对注意力权重矩阵做了片上重计算，因此现代训练栈中，通常只需对剩余的 Norm / SwiGLU 或部分层按需开启精细化的 Selective Checkpointing（如 PyTorch `torch.utils.checkpoint` 的 `policy_fn` 细粒度策略）。
