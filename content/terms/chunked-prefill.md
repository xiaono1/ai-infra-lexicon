---
title: Chunked Prefill
zhTitle: 分块预填充
aliases: ["Sarathi", "Split Prefill", "Token Budget Batching"]
category: inference
summary: 将超长 Prompt 的 Prefill 切分为多个小块，与正在进行的 Decode Token 打包进同一前向步执行，同时消除解码卡顿并提升 GPU 算力利用率。
frameworks: ["vLLM", "SGLang", "TensorRT-LLM", "Sarathi-Serve"]
related: ["continuous-batching", "prefill-decode-disaggregation", "ttft-tpot-itl", "arithmetic-intensity"]
references:
  - title: "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI 2024)"
    url: "https://arxiv.org/abs/2403.02310"
    note: Microsoft Research 提出 Chunked Prefill 与 Stall-Free Batching，成为主流单实例推理标配
---

## 为什么需要它

在经典的 [[continuous-batching|连续批处理]] 中，系统面临一个棘手的“**Prefill-Decode 冲突**”：
- **Prefill 优先策略**：新到来的长 Prompt（如 16K Token）一次性插队跑完，导致同一批正在流式输出的 Decode 请求被迫暂停几百毫秒，用户肉眼可见“卡顿”（[[ttft-tpot-itl|ITL]] 尖峰飙升）。
- **Decode 优先策略**：为了保解码流畅，只能等现有批清空或降并发再跑 Prefill，严重拖慢新请求首字延迟（TTFT）；而且纯 Decode 批次的 [[arithmetic-intensity|计算强度]] 极低，GPU 大量算力空转。

**Chunked Prefill（分块预填充）** 用一个极其优雅的思路同时缓解了这两个问题：**把长 Prefill 切碎，并让它“搭便车”与 Decode 一起共享权重读取**。

## 核心原理

引擎设定一个单步迭代的**固定 Token 预算（Token Budget，如 `max_num_batched_tokens = 2048`）**：

```text
每一步 Iteration (总预算 = 2048 Tokens):
┌───────────────────────────────────────┬──────────────────────────┐
│  所有活跃请求的 Decode Tokens (例如 128) │ 长 Prompt 的一个 Prefill 块 │
│  (Memory-bound, 读权重但吃不满算力)     │ (1920 Tokens, 填满算力!)   │
└───────────────────────────────────────┴──────────────────────────┘
   └── 合并为同一次前向传播，Linear 权重只需从 HBM 读取一次！
```

1. **优先装入所有正在生成的 Decode Token **（每个活跃请求仅占 1 个 Token），保证解码流从不中断（Stall-Free）；
2. **用剩余预算切片装入等待队列中长 Prompt 的一部分（Chunk）**，算完该块并写入 [[kv-cache|KV Cache]]；未算完的后缀留到下一步继续切块推进；
3. **Piggybacking（搭便车效应）**：因为混合批次里的 Decode Token 与 Prefill Chunk 共用同一套 FFN / Projection 权重，把大块 Prefill 塞进原本访存受限的 Decode 步里，几乎“顺带”白嫖了权重读取带宽，将 Linear 层整体推入高效的 Compute-bound 区间。

## 工程权衡与实践

- **KV Cache 重复读取开销**：把一个长度 $S$ 的 Prompt 切成 $C$ 块计算时，第 $k$ 块在算注意力时需要重新从 HBM 读取前面 $k-1$ 块刚写入的 KV Cache。因此如果切得过碎（Chunk Size 过小），长上下文注意力层的 KV 重复访存会明显增加。生产中通常将 Chunk Size 设在 **512 – 4096 Tokens** 之间，使注意力重复读开销相比 GEMM 收益微不足道。
- **Token Budget 调优**：
  - 预算调小（如 512）→ 单步耗时极短，ITL 极其平滑流畅，但长 Prompt 首字耗时（TTFT）和吞吐会略降；
  - 预算调大（如 4096）→ 吞吐更高、TTFT 更短，但单步解码间隔会略有波动。
- **与 PD 分离的关系**：在单机或中小集群中，Chunked Prefill 已经是 vLLM 和 SGLang 的默认核心调度模式；在超大规模集群中，它依然可以部署在 [[prefill-decode-disaggregation|PD 分离]] 的 Prefill 节点内部，用来防止超长请求把 Prefill 节点显存打爆或造成内部队列阻塞。
