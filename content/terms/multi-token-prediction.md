---
title: Multi-Token Prediction (MTP)
zhTitle: 多词元预测
aliases: ["MTP", "Medusa", "Native Draft Head"]
category: architecture
summary: 在预训练阶段让模型每一步同时预测未来多个 Token，既增强表征学习信号，又能直接充当推理期零额外训练成本的投机解码草稿头。
frameworks: ["DeepSeek-V3", "Meta MTP", "vLLM", "SGLang", "TensorRT-LLM"]
related: ["speculative-decoding", "ttft-tpot-itl", "arithmetic-intensity", "kv-cache"]
references:
  - title: "Better & Faster Large Language Models via Multi-token Prediction (ICML 2024)"
    url: "https://arxiv.org/abs/2404.19737"
    note: Meta 提出多词元预测训练范式，验证其在代码与推理任务上的样本效率与加速潜力
  - title: "DeepSeek-V3 Technical Report (2024)"
    url: "https://arxiv.org/abs/2412.19437"
    note: 提出保留因果链的顺序 MTP 模块，并直接用于生产推理的投机解码加速
---

## 为什么需要它

传统自回归语言模型只训练 Next-Token Prediction（NTP），每步仅提供一个 Token 的监督信号。这带来两个局限：
1. **训练信号稀疏**：模型倾向于“短视”地优化紧邻下一个词，对中长期规划的约束较弱；
2. **推理[[speculative-decoding|投机解码]]门槛高**：传统投机解码需要额外维护一个小尺寸草稿模型（Draft Model），不仅要确保词表完全一致，还要额外占显存、做系统编排与分布对齐。

**MTP（Multi-Token Prediction）** 在架构层面将训练目标与推理加速合二为一：把轻量的多步预测模块直接“长”在主干模型之上。

## 核心原理

### 1. 并行独立头 vs. 顺序因果模块

- **Meta 并行式 MTP**：主干 Transformer 输出隐状态 $h_t$ 后，接 $D$ 个共享主干的独立输出头（如 4 个轻量投影层），并行预测 $t+1, t+2, \dots, t+D$。因为共享庞大的词表 Softmax 投影矩阵，在训练显存上可以通过顺序计算各头损失再即时释放 Logits 来避免显存爆炸。
- **DeepSeek-V3 顺序因果式 MTP**：不再让各个预测头相互独立猜测，而是将第 $k$ 个 MTP 模块设计为一层轻量级 Transformer Block：把上一预测步的隐状态 $h_t^{(k-1)}$ 与真实第 $t+k$ 个 Token 的 Embedding 拼接投影，顺序预测第 $t+k+1$ 个 Token，从而**严格保留了预测链的因果依赖**，大幅提升草稿接受率。

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^{(k)}$$

### 2. 推理期无缝转为投机解码

预训练完成后，MTP 模块可以直接丢弃（零推理开销），也可以保留在推理引擎中充当**原生 Draft Head**：
1. 主模型生成 $t+1$ 的同时，MTP 模块利用主模型刚算出的最终隐状态，以极低代价顺手预测出 $t+2$（或级联预测 $t+2, t+3$）；
2. 下一步推理中，主模型把候选 Token 打包成一个小 Batch 一次性并行前向验证（Verify），利用 [[arithmetic-intensity|Memory-bound 解码阶段的富余算力]] 实现近乎“免费”的多 Token 验证；
3. 若接受率达到 80%–90%，单步生成速度（[[ttft-tpot-itl|TPOT]]）可提升 **1.6×–1.8×**，且数学上保证输出分布与纯自回归主模型完全无损一致。

## 工程权衡与实践

- **与独立 Draft Model 的对比**：MTP 共享主模型的 Embedding、LM Head 与高层语义表示，参数开销仅增加主模型的 1%–3%，无需部署异构双模型，对高并发服务引擎（vLLM、SGLang）的调度侵入性显著低于外挂小模型。
- **训练期显存与流水线切分**：在 [[pipeline-parallelism|流水线并行]] 中，MTP 模块通常挂在最后一个 Pipeline Stage 上，会略微加重末级 Stage 的显存与计算负载，工程上需要在末级 Stage 少分配 1–2 个主干层来做负载均衡。
- **高 Batch 下的收益边界**：当线上并发 Batch 已经大到让 Decode 趋近 Compute-bound 时，多验证候选 Token 会占用真实算力，此时 MTP 的加速比会收窄甚至不如直接增大 Batch，因此推理引擎通常会根据当前活跃请求数动态开关 MTP 投机步数。
