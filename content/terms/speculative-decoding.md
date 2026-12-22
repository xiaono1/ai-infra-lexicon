---
title: Speculative Decoding
zhTitle: 投机解码
aliases: ["Speculative Sampling", "Draft-and-Verify", "EAGLE", "Medusa"]
category: inference
summary: 利用轻量级草稿模型快速连续猜测多个后续 Token，再交由大模型一次并行前向验证并无损接收，打破自回归解码的显存带宽瓶颈。
frameworks: ["vLLM", "SGLang", "TensorRT-LLM", "EAGLE-2/3", "DeepSeek MTP"]
related: ["multi-token-prediction", "arithmetic-intensity", "ttft-tpot-itl", "roofline-model"]
references:
  - title: "Fast Inference from Transformers via Speculative Decoding (ICML 2023)"
    url: "https://arxiv.org/abs/2211.17192"
    note: Google 提出投机解码与数学严格无损的拒绝采样验证算法
  - title: "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees (EMNLP 2024)"
    url: "https://arxiv.org/abs/2406.16858"
    note: 通过复用主模型高层特征与动态草稿树将投机解码加速比推向 3×–5×
---

## 为什么需要它

自回归解码（Decode）每生成 1 个 Token 就必须把庞大的模型权重从 GPU HBM 搬运到计算单元一次。根据 [[roofline-model|Roofline 模型]]，在中小 Batch 下，GPU 90% 以上的矩阵算力处于闲置状态——**验证 5 个 Token 与生成 1 个 Token 耗时几乎完全一样**！

**投机解码（Speculative Decoding）** 的核心洞察非常直觉：自然语言与代码中存在大量容易预测的局部片段（如固定搭配、语法闭环、JSON 键名）。与其让笨重的大模型一个字一个字地串行吐出，不如让一个极轻量的“草稿生成器”先快跑 $K$ 步猜出候选序列，再让大模型**一次前向并行验收**。

## 核心原理

### 1. Draft-and-Verify 两阶段循环

1. **起草（Draft）**：小模型（或轻量级预测头）以极低成本自回归连续猜测 $K$ 个候选 Token：$\tilde{x}_1, \tilde{x}_2, \dots, \tilde{x}_K$。
2. **并行验证（Verify）**：将这 $K$ 个 Token 拼成长度 $K$ 的小序列送入目标大模型，**仅需 1 次前向传播**即可同时得到目标模型在每个位置的精确概率分布 $p(x_i \mid x_{<i})$。
3. **无损拒绝采样（Lossless Rejection Sampling）**：
   - 从第 1 个候选 Token 起依次检验：若目标概率 $p(\tilde{x}_i) \ge q(\tilde{x}_i)$（草稿概率），直接接收；
   - 否则以概率 $p(\tilde{x}_i) / q(\tilde{x}_i)$ 接收；一旦某个位置被拒绝，则从修正分布 $\text{norm}(\max(0, p - q))$ 中采样一个新 Token 并截断后续草稿；
   - 如果全部 $K$ 个都被接收，目标模型还能“白嫖”最后一个位置额外产出第 $K+1$ 个 Token！

数学上可以严格证明，这套拒绝采样机制生成的最终 Token 分布与直接用目标大模型逐步采样**完全等价（100% 数学无损）**。

### 2. 草稿生成器的三条演进路线

- **独立小模型（Draft Model）**：如用同系列 1B/3B 模型配 70B 模型，实现简单但需管理双模型显存与词表对齐。
- **特征级轻量草稿头（EAGLE / Medusa / [[multi-token-prediction|MTP]]）**：直接复用主模型倒数第二层的丰富隐状态特征，仅叠加 1 层极轻量的 Decoder，参数占比不足 2%，草稿速度极快且树状搜索（Tree Attention）接受率极高。
- **无模型 N-gram / Prompt Lookup**：在文档编辑、代码补全、RAG 摘要场景，直接从输入 Prompt 历史中检索匹配 N-gram 作为草稿，零额外算力与显存开销。

## 工程权衡与实践

- **接受率决定加速比**：设平均单步接受率为 $\alpha$，草稿成本相对目标验证成本比例为 $c$，则理想加速比随 $\alpha$ 呈非线性跃升。代码补全、格式化输出与低温采样（Greedy / Low Temperature）下 $\alpha$ 可达 0.85+，端到端加速 **2×–3.5×**；创意写作高温度采样时 $\alpha$ 下降，收益收窄。
- **高并发 Batch 的拐点**：投机解码本质上是**用富余的 FLOPs 换取延迟（TPOT）下降**。当线上并发 Batch 大到让系统进入 Compute-bound 区间时，验证大量未命中的草稿 Token 会白白消耗宝贵算力，反而拉低集群总吞吐。因此生产环境通常用于**低延迟敏感场景（如 Coding Agent、实时对话）**，并在高负载时动态调低草稿长度 $K$ 或关闭投机。
- **KV Cache 回滚管理**：被拒绝的候选 Token 产生的 KV 必须能够廉价截断回收，与 [[paged-attention|PagedAttention]] 及 [[linear-attention-and-ssm|混合线性注意力状态回滚]] 的协同是推理引擎实现的关键细节。
