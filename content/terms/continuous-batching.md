---
title: Continuous Batching
zhTitle: 连续批处理
aliases: ["In-Flight Batching", "Iteration-Level Scheduling", "Orca"]
category: inference
summary: 将推理调度粒度从“整个请求级”细化到“单步解码迭代级”，允许已完成的请求立即退出、新请求随时插队合批，大幅消除长尾空等。
frameworks: ["vLLM", "TensorRT-LLM", "SGLang", "Orca", "TGI"]
related: ["paged-attention", "chunked-prefill", "ttft-tpot-itl", "prefill-decode-disaggregation"]
references:
  - title: "Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI 2022)"
    url: "https://www.usenix.org/conference/osdi22/presentation/yu"
    note: 首次系统提出 Iteration-Level Scheduling（连续批处理）与 Selective Batching
---

## 为什么需要它

大模型请求的输入与输出长度差异极大：同一批进入系统的请求里，请求 A 可能只生成 20 个 Token 就输出 `<EOS>` 结束，而请求 B 需要生成 1500 个 Token。

在传统的**静态批处理（Static Batching）** 中，整个 Batch 必须等到最长那条请求完全生成完毕，才能统一返回结果并接入下一批请求。这导致两个致命问题：
- 早已结束的槽位持续做无效填充计算（Padding Bubble），GPU 利用率暴跌；
- 后面新到达的请求被迫在队列里干等整轮最长生成结束，首字延迟（[[ttft-tpot-itl|TTFT]]）失控。

## 核心原理

**Continuous Batching（又称 In-Flight Batching 或 Iteration-Level Scheduling）** 将调度决策点从“请求结束”前移到**每一次前向解码步（Iteration）之间**：

```text
Static Batching (传统静态批):
Req 1: [P][D][D][EOS] · · · · · · (空等)
Req 2: [P][D][D][D][D][D][D][EOS]
Req 3:                           [P][D][D][EOS]  ◄── 被迫苦等

Continuous Batching (连续批处理):
Slot 1: [P1][D1][D1][EOS][P3][D3][D3][EOS][P4]...
Slot 2: [P2][D2][D2][D2][D2][D2][D2][EOS][P5]...
         ▲ 每一步迭代后动态检出完成请求并无缝填入新请求
```

### 选择性批处理（Selective Batching）

不同请求处于不同长度甚至不同阶段（有的在做 Prefill，有的在做 Decode），无法把所有张量拼成规整的 `[Batch, SeqLen, Hidden]` 形状。Orca 与现代推理引擎采用 **Ragged Tensor（变长拼接张量）**：
- **Linear / FFN / Norm 层**：各 Token 彼此独立，把 Batch 内所有请求的 Token 直接展平拼接为 1 个大二维矩阵 `[TotalTokens, Hidden]`，零 Padding 执行一次大 GEMM；
- **Attention 层**：按每条请求各自的序列长度与 [[paged-attention|PagedAttention]] 块表分别计算注意力（变长 FlashAttention Varlen Kernel）。

## 工程权衡与实践

- **Prefill 阻塞 Decode 抖动问题**：在朴素的连续批处理中，如果一个超长 Prompt（如 16K Token）突然插队进入当前正在平稳解码的 Batch，单步迭代耗时会被这个 Prefill 瞬间拉长几百毫秒，导致同批所有正在流式输出的用户的词间延迟（[[ttft-tpot-itl|ITL]]）卡顿。
- **两大演进解法**：
  1. **单实例内解法**：引入 [[chunked-prefill|分块预填充（Chunked Prefill）]]，把长 Prompt 切成小块与 Decode 令牌混合成固定 Token 预算的 Batch；
  2. **集群级解法**：引入 [[prefill-decode-disaggregation|PD 分离架构]]，彻底把 Prefill 和 Decode 隔离在独立机器池中运行。
- **与 CUDA Graph 的配合**：连续批处理每步的 Batch Size 都在动态变化，为了消除 Python 调度和 GPU 启动开销，引擎通常会预先录制一组离散 Batch Size（如 1, 2, 4, 8, 16, 32, 64, 128...）的 [[cuda-graph|CUDA Graph]]，运行时向上对齐微调 Padding 执行。
