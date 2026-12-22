---
title: KV Cache
zhTitle: 键值缓存
aliases: ["Key-Value Cache", "Autoregressive Cache"]
category: inference
summary: 在自回归解码期间缓存历史 Token 已算出的 Key 与 Value 张量，用显存空间换取避免 O(N²) 重复计算的推理基础机制。
frameworks: ["vLLM", "SGLang", "TensorRT-LLM", "llama.cpp"]
related: ["paged-attention", "gqa-and-mla", "kv-cache-offloading", "prefix-caching", "arithmetic-intensity"]
references:
  - title: "Fast Transformer Decoding: One Write-Head is All You Need (2019)"
    url: "https://arxiv.org/abs/1911.02150"
    note: 早期系统分析自回归解码中 KV Cache 带来的显存带宽瓶颈
  - title: "Transformer Inference Arithmetic (Kipply's Blog, 2022)"
    url: "https://kipp.ly/transformer-inference-arithmetic/"
    note: 广为流传的大模型推理显存与带宽定量拆解指南
---

## 为什么需要它

大语言模型推理是逐 Token 自回归生成的：计算第 $t$ 个输出 Token 的注意力时，当前 Query 向量 $q_t$ 需要与历史所有位置 $1 \dots t$ 的 Key 和 Value 做点积加权。由于因果注意力掩码的存在，历史 Token 的 $K_{1..t-1}$ 和 $V_{1..t-1}$ **永远不会因新 Token 的加入而改变**。

若不缓存历史状态，每生成一个新 Token 都要重新对整个历史序列跑一遍完整前向传播，总计算量退化为 $O(N^3)$；将算好的 $K$ 和 $V$ 保存在 GPU 显存中复用的机制就是 **KV Cache**，使解码每步计算量骤降至 $O(N)$。

## 核心原理与显存定量计算

对于一个标准 Transformer 模型，单条请求在序列长度为 $S$ 时的 KV Cache 显存占用为：

$$\text{KV Cache Size} = 2 \times L \times n_{kv} \times d_h \times S \times b_{\text{dtype}}$$

其中：
- 系数 $2$ 代表 Key 和 Value 两份张量；
- $L$ 为总层数，$n_{kv}$ 为 KV 注意力头数，$d_h$ 为单头维度；
- $b_{\text{dtype}}$ 为单元素字节数（BF16 为 2 字节，FP8 为 1 字节）。

**直观量级示例（Llama 3 70B，BF16，采用 8 组 GQA）**：
- $L=80, n_{kv}=8, d_h=128, b=2$；
- 单个 Token 占 $2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ B} \approx 320\text{ KB}$；
- 一条 32K 上下文请求就消耗约 **10 GB** 显存；若在线并发 32 条这样的长请求，仅 KV Cache 就高达 **320 GB**，远超模型本身权重（140 GB）！

## 工程权衡与实践

KV Cache 是整个 AI 推理基础设施的核心矛盾所在，几乎所有现代推理优化都围绕它展开：

1. **显存碎片治理**：传统静态按最大长度预分配会浪费 60%–80% 显存，催生了 [[paged-attention|PagedAttention]] 分页管理。
2. **显存容量压缩**：
   - 架构侧：[[gqa-and-mla|GQA 与 MLA]]、[[sliding-window-and-sparse-attention|滑动窗口]]、[[linear-attention-and-ssm|线性注意力/SSM]] 从源头缩减单 Token 缓存大小；
   - 数值侧：KV Cache FP8 / INT4 量化直接减半或再减半显存占用与带宽消耗。
3. **跨请求复用与分级存储**：
   - 多轮对话与相同 System Prompt 可通过 [[prefix-caching|Prefix Caching]] 零拷贝共享 KV Block；
   - 超大并发或长会话冷数据可通过 [[kv-cache-offloading|KV Cache Offloading]] 异步换出至主机 DRAM 或 NVMe SSD。
4. **带宽墙本质**：在 Decode 阶段，每生成 1 个 Token 必须把整个 Batch 的 KV Cache 从 HBM 读入片上计算单元，使其成为典型的 **Memory-bandwidth bound** 负载（见 [[roofline-model|Roofline 模型]]）。
