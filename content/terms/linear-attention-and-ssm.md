---
title: Linear Attention & SSM
zhTitle: 线性注意力与状态空间模型
aliases: ["Mamba", "State Space Model", "DeltaNet", "GLA", "Hybrid Attention"]
category: architecture
summary: 用固定大小的循环隐状态替代随序列增长的 KV Cache，将长上下文推理复杂度从 O(N²) 降至 O(N) 与 O(1) 每步状态读取。
frameworks: ["Mamba-2", "Jamba", "MiniMax-01", "Qwen3-Next", "FlashLinearAttention"]
related: ["kv-cache", "sliding-window-and-sparse-attention", "flash-attention", "context-parallelism"]
references:
  - title: "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (ICML 2024)"
    url: "https://arxiv.org/abs/2405.21060"
    note: Mamba-2 论文，建立结构化状态空间模型与线性注意力之间的数学对偶关系
  - title: "Gated Linear Attention Transformers with Hardware-Efficient Training (ICML 2024)"
    url: "https://arxiv.org/abs/2312.06635"
    note: 引入数据依赖遗忘门与分块硬件高效训练算法（GLA / FLA）
---

## 为什么需要它

标准 Softmax 注意力有两个根深蒂固的硬件痛点：
1. **训练/Prefill 计算量随长度平方增长 **（$O(N^2)$），百万级上下文成本极高；
2. **解码期 [[kv-cache|KV Cache]] 随长度线性膨胀 **（$O(N)$），即使使用 [[gqa-and-mla|GQA / MLA]]，超长上下文依然会让显存与带宽不堪重负。

线性注意力（Linear Attention）与现代选择性状态空间模型（SSM，如 Mamba、RWKV、DeltaNet）试图打破这一限制：把全部历史上下文压缩进一个**固定尺寸的矩阵状态 $S_t$**，让推理每一步的计算与访存开销都与上下文长度无关（$O(1)$）。

## 核心原理

### 1. 从 Softmax 注意力到线性状态递推

去掉 Softmax 归一化并引入核映射 $\phi(\cdot)$ 后，注意力输出可利用矩阵乘法结合律重写：

$$o_t = \sum_{i=1}^{t} (q_t^\top k_i) v_i = q_t^\top \underbrace{\left(\sum_{i=1}^{t} k_i v_i^\top\right)}_{S_t \in \mathbb{R}^{d_k \times d_v}}$$

状态 $S_t$ 可以按 RNN 形式递推更新。早期纯累加线性注意力存在记忆容量饱和与干扰问题，现代架构通过引入**数据依赖衰减门（Decay / Forget Gate）** 与**Delta Rule（差值修正）** 大幅提升了记忆保真度：

$$S_t = \alpha_t S_{t-1} + k_t v_t^\top \quad \text{(GLA / Mamba-2)}$$

$$S_t = S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top \quad \text{(DeltaNet)}$$

Mamba-2 的 SSD（Structured State Space Duality）理论进一步证明，带标量衰减的 SSM 与带因果衰减掩码的线性注意力在数学上是等价的。

### 2. Chunkwise Parallelism（硬件友好的分块训练）

如果直接按时间步串行递推，无法发挥 GPU Tensor Core 的矩阵乘法算力。现代高效实现（如 `flash-linear-attention`）将序列切分为长度为 $C$（如 64 或 128）的 Chunk：
- **块内（Intra-chunk）**：展开为小尺寸矩阵乘法（$C \times C$），充分利用 Tensor Core；
- **块间（Inter-chunk）**：仅在 Chunk 边界传递压缩状态 $S_{[c]}$，大幅减少 SRAM/HBM 访存。

这使得线性注意力兼具**训练期近似并行 GEMM 效率**与**推理期恒定显存状态**。

## 工程权衡与实践

- **召回能力短板（Recall Gap）**：由于固定维度状态 $S_t$ 是有损压缩，纯线性/SSM 模型在“大海捞针（Needle-in-a-Haystack）”精确拷贝、超长精确索引检索任务上仍弱于全注意力。
- **工程主流趋向混合架构（Hybrid Architecture）**：工业界（如 Jamba、MiniMax-01、Qwen3-Next、Bamba）普遍采用 **线性注意力/SSM 层与少量全 Softmax 注意力层交替堆叠 **（如 3:1 或 7:1 比例），用 1/4–1/8 的 KV Cache 开销换取接近全注意力的精确检索能力。
- **推理引擎适配挑战**：传统推理引擎的 [[paged-attention|PagedAttention]] 和 [[prefix-caching|Prefix Caching]] 都是围绕可追加的 KV Block 设计的；而线性层的状态 $S_t$ 是原地覆写的（In-place update），因此支持前缀缓存与 [[speculative-decoding|投机解码]] 回滚时，需要为状态维护显式的 Checkpoint / Snapshot 池。
