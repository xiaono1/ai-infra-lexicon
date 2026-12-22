---
title: Mixture of Experts (MoE)
zhTitle: 混合专家架构与负载均衡
aliases: ["MoE", "Sparse MoE", "Auxiliary-Loss-Free Balancing", "Fine-grained MoE"]
category: architecture
summary: 将稠密 FFN 替换为多个稀疏激活的子网络（专家），通过门控路由为每个 Token 仅激活极少数专家，从而将模型总参数量与单 Token 计算量解耦。
frameworks: ["DeepSeek-V3", "Mixtral", "Qwen3-MoE", "Megatron-LM", "SGLang"]
related: ["expert-parallelism", "collective-communication", "comm-comp-overlap", "arithmetic-intensity"]
references:
  - title: "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (JMLR 2022)"
    url: "https://arxiv.org/abs/2101.03961"
    note: Google 系统化阐明大规模稀疏 MoE 的路由、容量因子与负载均衡机制
  - title: "DeepSeek-V3 Technical Report (2024)"
    url: "https://arxiv.org/abs/2412.19437"
    note: 提出无辅助损失负载均衡（Auxiliary-Loss-Free）与细粒度/共享专家协同设计
---

## 为什么需要它

在稠密（Dense）Transformer 中，每增加 1 倍参数量，单 Token 训练与推理所需的 FLOPs 就同步翻倍。当模型逼近万亿参数时，稠密架构的训练算力预算与推理延迟（[[ttft-tpot-itl|TPOT]]）都会触及天花板。

**MoE（Mixture of Experts）** 利用条件计算（Conditional Computation），将“知识容量（总参数量）”与“单步算力（激活参数量）”解耦：例如一个 671B 总参数的 MoE 模型，每个 Token 仅激活约 37B 参数，就能以接近 37B 稠密模型的算力消耗，获得远超该算力级别的能力上限。

## 核心原理

在 MoE 层中，原本的 FFN 被替换为 $E$ 个独立专家网络 $\{ \text{FFN}_1, \dots, \text{FFN}_E \}$ 和一个轻量级路由门控（Router）：

$$g(x) = \text{TopK}\big(\text{Score}(W_r x),\, K\big), \qquad y = \sum_{i \in \text{TopK}} g_i(x)\,\text{FFN}_i(x)$$

### 现代 MoE 的三大架构演进

1. **细粒度专家（Fine-grained Experts）**：不再使用“8 选 2”的少数大专家，而是拆分为“64 选 8”或“256 选 8”的细粒度小专家，以相同激活计算量获得指数级增长的专家组合多样性。
2. **共享专家（Shared Experts）**：固定设置 1–2 个始终对所有 Token 激活的共享专家，专门吸收跨领域通用知识，避免路由专家之间重复学习基础语法而造成参数冗余。
3. **负载均衡机制（Load Balancing）**：
   - 若放任路由自由演化，极易出现**路由坍缩（Routing Collapse）**——绝大多数 Token 挤向少数热门专家，导致算力与显存热点、产生严重 [[straggler|拖尾延迟]]。
   - 传统方案在总损失中加入**辅助均衡损失（Auxiliary Loss）**，但过强的辅助损失会干扰语言建模梯度。
   - DeepSeek-V3 引入 **Auxiliary-Loss-Free Balancing**：仅为每个专家维护一个动态偏置项 $b_i$ 参与 Top-K 选路（但不参与最终门控加权），每步根据各专家负载轻重微调 $b_i$，实现了无梯度干扰的均衡调度。

## 工程权衡与实践

MoE 把“计算问题”转化成了典型的 **AI Infra 系统问题**：

- **显存换算力**：推理时即使单 Token 只激活 5%–15% 参数，**全部专家权重仍必须常驻显存**。因此小 Batch 解码时，MoE 的显存带宽压力（[[arithmetic-intensity|计算强度]]）更敏感，往往需要足够大的并发 Batch 才能让每个专家分到足够的 Token，把 Grouped GEMM 跑进 Compute-bound 区间。
- **跨卡通信爆发**：当专家分散在不同 GPU 上（即 [[expert-parallelism|专家并行 EP]]）时，每层前后都需要一次全局 `All-to-All` [[collective-communication|集合通信]]（Dispatch 与 Combine）。为此，工业界普遍采用节点限制路由（Device-Limited Routing，限制单个 Token 最多发往 $M$ 个节点）+ [[comm-comp-overlap|双微批流水线重叠（如 DualPipe）]] 来隐藏通信开销。
- **专家冗余放置（EPLB）**：线上推理时热门专家负载仍会随业务流量波动，SGLang / vLLM 等引擎支持在多卡上复制高频热门专家权重，动态均衡单卡计算时间。
