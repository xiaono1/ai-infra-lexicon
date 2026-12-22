---
title: Prefix Caching
zhTitle: 前缀缓存与基数树注意力
aliases: ["Automatic Prefix Caching", "APC", "RadixAttention", "Prompt Caching"]
category: inference
summary: 将多个请求共享的相同提示词前缀（如 System Prompt、多轮历史、共享文档）对应的 KV Cache 持久化在显存或内存树结构中跨请求复用，跳过重复 Prefill。
frameworks: ["SGLang (RadixAttention)", "vLLM (APC)", "TensorRT-LLM", "Anthropic/OpenAI API"]
related: ["kv-cache", "paged-attention", "kv-cache-offloading", "ttft-tpot-itl", "rope-and-context-extension"]
references:
  - title: "SGLang: Efficient Execution of Structured Language Model Programs (NeurIPS 2024)"
    url: "https://arxiv.org/abs/2312.07104"
    note: 提出基于基数树（Radix Tree）与 LRU 淘汰机制的自动前缀复用算法 RadixAttention
---

## 为什么需要它

真实生产中的大模型流量具有极高的前缀重合度：
- **多轮对话**：第 $N$ 轮请求完整包含了前 $N-1$ 轮的所有对话历史；
- **Agent / 工具调用**：每次思考与调用工具循环都带着数千至数万 Token 相同的 System Prompt、工具定义（Tools Schema）和上下文轨迹；
- **Few-shot 与长文档问答**：成百上千次并发查询共享同一份几万字的背景材料或代码库上下文。

如果没有前缀缓存，引擎每次收到请求都会把完全一致的前缀重新算一遍 Prefill，造成巨额算力浪费与极高的首字延迟（[[ttft-tpot-itl|TTFT]]）。

## 核心原理

### 1. 基于块哈希的自动前缀缓存（vLLM APC）

依托 [[paged-attention|PagedAttention]] 的固定大小 KV Block（如每块 16 Token），为每个填满的 KV 块计算一个**链式哈希指纹**：

$$\text{Hash}(\text{Block}_i) = H\big(\text{Hash}(\text{Block}_{i-1}) \;\|\; \text{Tokens}_i\big)$$

链式哈希保证了只有从第 0 个 Token 起完全一致的前缀才会产出相同的块哈希（天然契合因果注意力与 [[rope-and-context-extension|RoPE]] 位置依赖）。请求结束后，这些物理 KV Block 不立刻清零，而是留在空闲队列里并保留哈希索引；新请求到达时查表命中即可直接将页表指向已有物理块，仅对未命中的后缀部分执行 Prefill。

### 2. 基数树自动管理（SGLang RadixAttention）

SGLang 将所有请求的 Token 序列及其对应的 KV Cache 组织在一棵**压缩前缀树（Radix Tree）** 中：

```text
                [Root]
                  │
       "You are a coding agent..." (共享 System Prompt KV)
          ┌───────┴───────┐
   "User: fix bug A"   "User: explain file B"
          │
   "Assistant: ... User: add test"  ◄── 多轮直接命中整条祖先路径
```

- 节点按**边上的 Token 序列**动态分裂与合并，天然支持树状分支（如多路采样、Tree-of-Thoughts、多轮对话分叉）；
- 当显存紧张时，对无活跃引用的叶子节点按 **LRU（最近最少使用）** 策略优雅淘汰；
- 配合**缓存感知调度（Cache-Aware Scheduling）**：调度器优先把与当前树中已有前缀重合度最高的等待请求排进同一批，最大化缓存命中率。

## 工程权衡与实践

- **集群级路由粘性（Prefix-Aware Routing）**：在多副本分布式推理集群中，如果负载均衡器采用简单随机轮询（Round-Robin），同一多轮会话的下一轮请求被打到另一台没有对应 KV 缓存的机器上，本地前缀缓存就会完全失效。生产环境必须配备**前缀感知路由器 **（按前缀哈希或全局树状态路由），将同前缀流量导向同一副本，或借助 [[kv-cache-offloading|分布式 KV 缓存池]] 跨节点拉取。
- **RoPE 位置约束的局限**：由于标准缓存的 Key 已经施加了 RoPE 位置编码，只有严格对齐前缀（Prefix）才能直接复用；如果相同的一段 RAG 文档在不同请求里排在第 1 段还是第 3 段，常规 Prefix Caching 无法命中（这也是 CacheBlend / Pre-RoPE 复用等研究试图突破的方向）。
- **显存与吞吐的收益**：在 Agent 与多轮对话场景中，高命中率的前缀缓存可将 Prefill 算力消耗降低 **70%–90%**，将长上下文 TTFT 从数秒压缩至百毫秒级。
