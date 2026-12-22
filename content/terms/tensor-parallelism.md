---
title: Tensor Parallelism
zhTitle: 张量并行
aliases: ["TP", "Megatron-LM TP", "Sequence Parallelism"]
category: parallelism
summary: 将单层神经网络的权重矩阵按行或列切分到多张 GPU 上同步计算，以高频高带宽的卡间通信换取更低单卡显存与推理延迟。
frameworks: ["Megatron-LM", "vLLM", "TensorRT-LLM", "PyTorch DTensor"]
related: ["nvlink-and-nvswitch", "collective-communication", "3d-parallelism", "comm-comp-overlap"]
references:
  - title: "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (2019)"
    url: "https://arxiv.org/abs/1909.08053"
    note: 提出经典的 Column-Row 配对张量并行切分方案，将每层通信压缩至两次 AllReduce
  - title: "Reducing Activation Recomputation in Large Transformer Models (MLSys 2023)"
    url: "https://arxiv.org/abs/2205.05198"
    note: 提出与 TP 配套的 Sequence Parallelism（SP），切分非矩阵乘区域的冗余激活
---

## 为什么需要它

当模型单层权重或总参数超过单张 GPU 显存，或者线上推理需要通过多卡共同读取权重来压缩单 Token 延迟（[[ttft-tpot-itl|TPOT]]）时，仅靠数据并行已无能为力。[[pipeline-parallelism|流水线并行]] 虽能跨卡切分模型层，但无法降低单个请求的串行延迟；**张量并行（TP）** 则把“同一层内的单个大矩阵乘法”拆到多张 GPU 上并行完成。

## 核心原理

### 1. Column-Parallel 与 Row-Parallel 配对

Megatron-LM 提出的经典切分策略巧妙地利用线性代数的分块乘法，避免在两个相邻线性层之间插入冗余通信：

```text
MLP 块:  Y = GeLU(X · A) · B

1) A 按列切分 [A1 | A2]  ──►  GPU 0 算 GeLU(X·A1),  GPU 1 算 GeLU(X·A2)  (无通信!)
2) B 按行切分 [B1 / B2]  ──►  GPU 0 算 Y1·B1,        GPU 1 算 Y2·B2
3) 跨卡 AllReduce(Sum)   ──►  Y = Y1·B1 + Y2·B2
```

- **Attention 块同理**：$W_Q, W_K, W_V$ 按多头维度做列切分，各卡独立完成各自注意力头的计算（零通信），最后输出投影 $W_O$ 按行切分并执行一次 `AllReduce`。
- 由此，每一个 Transformer Layer 在前向传播中仅需 **2 次 `AllReduce`**（Attention 后 1 次、MLP 后 1 次），反向传播同样只需 2 次。

### 2. Sequence Parallelism（SP，序列并行补丁）

纯 TP 只能切分矩阵乘（Linear/Attention）区域的激活值，而 LayerNorm/RMSNorm 和 Dropout 等非切分区域在每张 TP 卡上仍存有完整副本。Megatron-SP 将原先的 `AllReduce` 拆解为 `ReduceScatter` + `AllGather`（通信总量完全不变）：
- 在进入 Norm/Dropout 前做 `ReduceScatter`，按序列长度维度把激活切分到各卡独立计算；
- 进入下一线性层前做 `AllGather` 恢复完整激活，从而把 TP 组内几乎所有激活显存也降为 $1/N_{\text{TP}}$。

## 工程权衡与实践

- **强依赖节点内高带宽互联**：TP 通信位于每一层的前向/反向关键路径上，通信频次极高且同步敏感。工程铁律是 **TP 严格限制在单机 [[nvlink-and-nvswitch|NVLink / NVSwitch]] 域内 **（如 8 卡机器上 $\text{TP} \le 8$），跨机走 RDMA 跑 TP 会导致通信严重拖垮 [[mfu-and-hfu|MFU]]。
- **推理场景的加速利器**：在推理服务中，TP 直接把权重读取带宽放大 $N_{\text{TP}}$ 倍，是降低首字延迟（TTFT）与生成延迟（TPOT）最直接的手段；但切分过细（如小模型强行 TP=8）会让矩阵变窄、GPU Tensor Core 利用率骤降且 AllReduce 固定延迟占比升高。
- **与 GQA 的头数约束**：使用 [[gqa-and-mla|GQA]] 时，如果 TP 路数超过 KV 头数 $n_{kv}$（例如 $n_{kv}=8$ 却跑 TP=16），多卡不得不重复保存相同 KV 头，削弱了显存收益。
