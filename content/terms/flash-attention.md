---
title: FlashAttention
zhTitle: IO 感知精确注意力
aliases: ["FA2", "FA3", "IO-Aware Attention", "Online Softmax"]
category: kernels-memory
summary: 通过分块（Tiling）与在线 Softmax 将注意力计算完全留在 GPU 高速片上 SRAM 中完成，在不做任何数学近似的前提下消除 O(N²) 显存读写。
frameworks: ["FlashAttention-2/3", "PyTorch SDPA", "vLLM", "SGLang", "Megatron-LM"]
related: ["kernel-fusion", "arithmetic-intensity", "activation-checkpointing", "context-parallelism"]
references:
  - title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (NeurIPS 2022)"
    url: "https://arxiv.org/abs/2205.14135"
    note: Tri Dao 等首次提出基于 GPU 内存层级的 IO 感知精确注意力算法
  - title: "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (NeurIPS 2024)"
    url: "https://arxiv.org/abs/2407.08608"
    note: 针对 Hopper 架构利用 TMA 异步搬运、Warp Specialization 与 FP8 块量化榨干硬件极限
---

## 为什么需要它

标准注意力计算 $O = \text{softmax}(Q K^\top / \sqrt{d})\, V$ 在朴素 PyTorch 实现中分为三步：
1. 计算 $S = QK^\top \in \mathbb{R}^{N \times N}$ 并**写回 HBM**；
2. 从 HBM 读出 $S$，做 Mask 和 Softmax 得到 $P \in \mathbb{R}^{N \times N}$ 再**写回 HBM**；
3. 从 HBM 读出 $P$ 和 $V$，乘出 $O$ 写回 HBM。

这里暴露出两个致命瓶颈：
- **显存复杂度 $O(N^2)$**：序列长度 $N=32\text{K}$ 时，单层单个注意力头的 $N \times N$ 矩阵就高达数 GB，瞬间 OOM；
- **严重的内存墙**：GPU 片上 SRAM 带宽（约 19+ TB/s）比片外 HBM 带宽（约 2–3.35 TB/s）快一个数量级，但容量极小（每个 SM 仅约 200 KB）。标准实现反复把巨大的中间矩阵 $S$、$P$ 在 HBM 与 SRAM 间来回搬运，导致整个算子高度受限于 HBM 带宽而非 Tensor Core 算力。

## 核心原理

**FlashAttention** 是一款典型的 **IO-Aware（访存感知）** 融合算子，核心由两大数学与系统技巧构成：

### 1. 分块计算（Tiling）+ 在线 Softmax（Online Softmax）

将 $Q, K, V$ 沿序列维度切分成足以完整塞进高速片上 SRAM 的小块（Tile，如 $B_r \times d$ 与 $B_c \times d$）。外层循环加载一个 $Q$ 块常驻 SRAM，内层流式遍历所有 $K, V$ 块：
- 难点在于 Softmax 需要整行的最大值 $m$ 和指数和 $\ell$ 才能归一化；
- **Online Softmax** 在遍历第 $j$ 个 $K, V$ 块时，动态维护当前局部最大值 $m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}_j)$ 与修正分母 $\ell_{\text{new}}$，用缩放因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 对此前已累加的输出块 $O$ 进行**精确在线重缩放（Rescaling）**：

$$O_{\text{new}} = \text{diag}(\ell_{\text{new}})^{-1}\Big(\text{diag}(\ell_{\text{old}}) e^{m_{\text{old}} - m_{\text{new}}} O_{\text{old}} + e^{\tilde{m}_j - m_{\text{new}}} \tilde{P}_j V_j\Big)$$

由此，巨大的 $N \times N$ 注意力矩阵**从未在 HBM 中真正物化（Never Materialized）**，HBM 显存占用从 $O(N^2)$ 直线降至 $O(N)$，HBM 访存量减少数倍至数十倍。

### 2. 反向传播按块重计算（Recomputation）

前向传播只向 HBM 额外保存极小的每行统计量（LogSumExp 标量 $L \in \mathbb{R}^N$）。反向求梯度时，直接按块在片上 SRAM 中即时重算局部 $S_{ij}$ 与 $P_{ij}$——虽然多做了一点点 FLOPs，但省去了从 HBM 读取庞大 $N \times N$ 矩阵的 IO 时间，因此**反向反而比存下来更快**！

### 3. 从 FA1 到 FA2 与 FA3 的演进

- **FlashAttention-2**：减少非矩阵乘（Non-matmul）操作开销、反转循环顺序改为沿序列长度并行（长序列下吃满所有 SM）、优化 Warp 间任务切分避免共享内存通信，在 A100 上把算力利用率推至 ~70%。
- **FlashAttention-3（面向 Hopper H100/H800）**：利用 **Warp Specialization **（部分 Warp 专职通过 TMA 硬件引擎异步搬运数据，部分 Warp 专职 WGMMA 矩阵计算，与 Softmax 流水线重叠）以及块级 [[mixed-precision-fp8|FP8]] 计算，逼近 Hopper 75%–85% 理论算力峰值。

## 工程权衡与实践

- **Decode 阶段的变体（FlashDecoding / FlashMLA）**：当推理进入 Decode 阶段时，Query 长度仅为 1（Batch Size 较小时并行度不足，大部分 GPU SM 会闲置）。**FlashDecoding** 额外沿历史 KV 序列维度做 Split-K 并行，把长上下文切给多个 SM 同时算局部注意力，最后再做一次轻量的归约合并，显著加速长上下文解码。
- **架构生态基石**：FlashAttention 是 [[context-parallelism|Ring Attention]]、[[paged-attention|PagedAttention]] 融合内核和现代万亿模型训练的绝对底座；几乎任何新提出的注意力变体（如 [[sliding-window-and-sparse-attention|NSA]]、[[gqa-and-mla|MLA]]），如果无法写成 FlashAttention 风格的片上分块算子，在真实 GPU 上都很难跑出优势。
