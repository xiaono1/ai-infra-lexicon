---
title: Sliding Window & Sparse Attention
zhTitle: 滑动窗口与稀疏注意力
aliases: ["SWA", "NSA", "Native Sparse Attention", "DSA", "StreamingLLM"]
category: architecture
summary: 利用注意力权重的局部性与天然稀疏性，仅对局部窗口和动态筛选的关键 Token 块计算注意力，降低超长上下文的算力与显存开销。
frameworks: ["Mistral", "Gemma 2/3", "DeepSeek-V3.2", "vLLM", "FlashAttention"]
related: ["flash-attention", "kv-cache", "linear-attention-and-ssm", "context-parallelism"]
references:
  - title: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (ACL 2025)"
    url: "https://arxiv.org/abs/2502.11089"
    note: DeepSeek 提出面向硬件块对齐、端到端可训练的原生稀疏注意力（NSA）
  - title: "Efficient Streaming Language Models with Attention Sinks (ICLR 2024)"
    url: "https://arxiv.org/abs/2309.17453"
    note: 揭示 Attention Sink 现象并提出 StreamingLLM 无限流式推理框架
---

## 为什么需要它

在 128K 甚至 1M 上下文长度下，实证研究表明 Softmax 注意力矩阵呈现极高的稀疏性——绝大多数注意力质量集中在**最近的一小段局部窗口**、**序列最开头的少数汇聚 Token（Attention Sinks）** 以及**少量与当前语义高度相关的历史片段**。对所有历史 Token 做稠密 $O(N^2)$ 计算存在巨大的算力浪费。

## 核心原理

### 1. Sliding Window Attention（SWA / 滑动窗口注意力）

每个 Token 仅关注自身之前的 $W$ 个邻近 Token（如 $W=4096$）。虽然单层感受野受限，但堆叠 $L$ 层后理论感受野仍可达 $L \times W$。
- **KV Cache 上限固定**：推理期只需要维护一个长度为 $W$ 的环形缓冲区（Rolling Buffer KV Cache），显存不再随对话轮次无限增长。
- **Attention Sinks**：如果窗口滑出最开头的几个 Token（如 BOS），Softmax 分母分布会崩溃导致困惑度飙升。保留前 $k$ 个初始 Token + 最近 $W$ 个 Token（StreamingLLM 模式）即可稳定运行。

### 2. 硬件对齐的动态稀疏注意力（NSA / Block-Sparse Attention）

纯局部窗口无法做到跨数万 Token 的长距离精确跳跃检索。早期静态稀疏模式（如 BigBird）或细粒度 Token 级稀疏虽然理论 FLOPs 降低了，但因为**非连续访存无法对齐 GPU Tensor Core 的块状矩阵计算**，实测反而比 [[flash-attention|FlashAttention]] 更慢。

以 DeepSeek **NSA（Native Sparse Attention）** 为代表的新一代稀疏注意力从第一性原理出发，将稀疏粒度严格对齐 GPU Tile（如 64/128 Token 一块），通常由三条并行分支加权融合：
1. **粗粒度压缩分支（Compressed）**：将历史块池化压缩为摘要 Token，提供全局低成本视野；
2. **细粒度选择分支（Selected Top-$k$ Blocks）**：动态挑出得分最高的少数历史块做精确注意力计算；
3. **滑动窗口分支（Sliding Window）**：捕获高质量的局部语法与近期语义。

并且将稀疏模式**直接引入预训练阶段 **（而非推理期硬剪枝），让模型参数原生适应稀疏访存模式。

## 工程权衡与实践

- **GQA 与块级稀疏的协同**：若同一组内的所有 Query 头共享同一个选中的 KV Block 集合，就能在 [[flash-attention|FlashAttention]] 风格的 SRAM 分块加载中大幅提升数据复用率，避免不同头读取碎片化块导致带宽崩塌。
- **混合层策略**：Gemma 2/3、Mistral 与 GPT-OSS 等模型常将“局部滑动窗口层”与“全局全注意力层”交替排布（例如 5:1），既保留全局检索精度，又大幅削减整网的 KV Cache 占用。
- **与训练并行的配合**：使用动态稀疏注意力时，不同序列或不同块的实际计算密度可能不均，与 [[context-parallelism|上下文并行]] 结合时需要注意负载平衡调度。
