---
title: TTFT, TPOT & ITL
zhTitle: 推理延迟核心服务指标
aliases: ["Time To First Token", "Time Per Output Token", "Inter-Token Latency", "E2E Latency"]
category: metrics-bottlenecks
summary: 刻画流式大模型在线推理用户体验与系统 SLA 的三大核心延迟指标，分别对应首字响应速度、平均吐字节奏与单字卡顿抖动。
frameworks: ["vLLM", "SGLang", "TensorRT-LLM", "GenAI-Perf"]
related: ["prefill-decode-disaggregation", "chunked-prefill", "continuous-batching", "prefix-caching", "speculative-decoding"]
references:
  - title: "NVIDIA GenAI-Perf & LLM Benchmarking Metrics Guide"
    url: "https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/client/src/c++/perf_analyzer/genai-perf/README.html"
    note: 行业广泛采用的流式 LLM 推理延迟与吞吐基准评测口径定义
---

## 为什么需要它

在传统 Web 服务中，一个请求只有一个单一的端到端延迟（Latency）。但大语言模型服务普遍采用**流式输出（Streaming SSE）**——用户的真实体感不是等整篇 1000 字文章全部写完，而是分为“**等多久开始吐出第一个字**”以及“**吐字过程是否如阅读速度般流畅无卡顿**”。

因此，AI 推理基础设施将延迟精细拆解为三个正交的核心指标：

```text
请求到达      首 Token 吐出      Token 2      Token 3       ...      末 Token (<EOS>)
  │◄── TTFT ──►│◄── ITL_1 ──►│◄── ITL_2 ──►│                        │
  │            │◄─────────────── 总解码耗时 ────────────────────────►│
  │◄─────────────────────────── E2E Latency ────────────────────────►│
```

## 核心指标定义

### 1. TTFT（Time To First Token，首字延迟）

从请求进入推理系统（含排队时间）到生成并吐出**第 1 个输出 Token** 的时间。
- **物理决定因素**：排队等待时间 + 整个输入 Prompt 的 **Prefill 计算耗时 **（长上下文下通常为 Compute-bound）。
- **核心优化手段**：[[prefix-caching|Prefix Caching]]（命中直接跳过 Prefill）、增加 [[tensor-parallelism|TP]] 或 [[context-parallelism|CP]]、以及通过 [[prefill-decode-disaggregation|PD 分离]] 消除 Decode 队列干扰。

### 2. TPOT（Time Per Output Token，单输出词元平均耗时）

扣除首字后，平均每生成一个后续输出 Token 所需的时间：

$$\text{TPOT} = \frac{T_{\text{E2E}} - \text{TTFT}}{N_{\text{output\_tokens}} - 1}$$

其倒数（$1 / \text{TPOT}$）就是单用户看到的“每秒吐字速率（Tokens/s per user）”。人类舒适阅读速度约为 5–10 Tokens/s（对应 TPOT 100–200 ms），但在 Coding Agent / 深度思考推理（Reasoning CoT）场景下，用户往往期望 50–150+ Tokens/s（对应 **TPOT 7–20 ms**）。
- **核心优化手段**：压缩权重与 KV 读取量（[[post-training-quantization|量化]]、[[gqa-and-mla|GQA/MLA]]）、[[cuda-graph|CUDA Graph]]、[[speculative-decoding|投机解码 / MTP]] 以及控制并发 Batch Size。

### 3. ITL（Inter-Token Latency，词间延迟）

连续两个输出 Token 之间的**瞬时时间间隔**。
- **为什么有了 TPOT 还要看 ITL？** TPOT 是整条请求的平均值，会掩盖中途的剧烈卡顿！例如某次回复平均 TPOT 是 30 ms，但中途因为别的用户的超长 Prompt 插队做 Prefill，导致某两个字之间卡住了 **800 ms**——平均数看着很美，用户体感极差。
- **监控重点**：工程上重点盯 **P95 / P99 ITL**，核心治理工具是 [[chunked-prefill|Chunked Prefill]] 与 [[prefill-decode-disaggregation|PD 分离]]。

## 工程权衡与实践：吞吐 vs. 延迟的帕累托前沿

在固定 GPU 数量下，推理服务本质上是在画一条 **“单用户速度（1/TPOT） vs. 单卡总吞吐（Total Tokens/s per GPU）”** 的权衡曲线：
- **调大并发 Batch Size**：权重读取成本被更多请求摊薄，集群总吞吐（成本效率）大幅上升，但每步迭代变慢，TPOT 变大；
- **严格压低 TPOT（如 < 20 ms）**：必须限制单卡并发 Batch 上限或加大 TP 切分，直接推高单百万 Token 的推理成本。

因此，成熟推理评测绝不脱离延迟约束空谈最大吞吐，而是始终以 **“满足 `P95 TTFT < X` 且 `P95 TPOT < Y` 条件下的最大 [[goodput|Goodput]]”** 作为架构选型与压测准绳。
