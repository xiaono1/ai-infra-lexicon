---
title: Context Parallelism
zhTitle: 上下文并行与环形注意力
aliases: ["CP", "Ring Attention", "Ulysses", "DeepSpeed-Ulysses"]
category: parallelism
summary: 沿序列长度（Sequence）维度将超长上下文切分到多张 GPU 并行计算注意力，突破单卡激活显存上限，支撑 128K 至百万级长文本训练与 Prefill。
frameworks: ["Megatron-LM", "DeepSpeed-Ulysses", "Ring FlashAttention", "PyTorch"]
related: ["flash-attention", "comm-comp-overlap", "collective-communication", "rope-and-context-extension"]
references:
  - title: "Ring Attention with Blockwise Transformers for Near-Infinite Context (ICLR 2024)"
    url: "https://arxiv.org/abs/2310.01889"
    note: UC Berkeley 提出环形传递 KV 块与计算重叠的 Ring Attention
  - title: "DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models (2023)"
    url: "https://arxiv.org/abs/2309.14509"
    note: 提出基于 All-to-All 维度转置（Sequence ↔ Head）的长序列并行方案
---

## 为什么需要它

即便模型权重不大，只要训练或 Prefill 的上下文长度拉长到 **128K、512K 甚至 1M Tokens**，单条样本的中间激活显存与注意力计算量（$O(N^2)$）就会瞬间撑爆单张 GPU。[[tensor-parallelism|TP + SP]] 虽然也能切分激活，但受限于机内 NVLink 规模（通常 $\le 8$），无法继续扩展。**上下文并行（CP）** 直接沿序列维度（Sequence Length）将输入切分到 $P$ 张卡上，同时切分前向/反向的所有激活与注意力计算。

## 核心原理

非注意力层（Linear、RMSNorm、SwiGLU、RoPE）天然按 Token 相互独立，在序列切分后无需任何通信即可本地计算。真正棘手的是 **Self-Attention**——每个 Query Token 需要看到它之前的所有 Key/Value Token。工业界围绕这一步演化出两条经典技术路线：

### 1. Ring Attention（环形通信重叠）

将所有 CP 卡连成一个逻辑环。每张卡持有本地序列切片的 $Q_i, K_i, V_i$，并在 $P$ 轮迭代中：
1. 利用 [[flash-attention|FlashAttention]] 的在线 Softmax（Online Softmax）合并机制，计算本地 $Q_i$ 与当前手中 KV 块的局部注意力；
2. **同时**通过异步 P2P `Send/Recv` 将当前 KV 块发给环上的下一张卡，并接收上一张卡发来的新 KV 块。

```text
Step t:  GPU 0 (算 Q0·K0) ──发 K0,V0──► GPU 1 (算 Q1·K1) ──► GPU 2 ──► GPU 3 ──┐
           ▲                                                                    │
           └─────────────────────────── 发 K3,V3 ───────────────────────────────┘
```

- **因果掩码负载均衡（Zig-Zag / Striped切分）**：在因果（Causal）注意力中，序列前半段 Token 只需看很少的历史，后半段 Token 计算量极重。如果直接连续切块，卡 0 很快算完干等卡 $P-1$。生产实现（如 Megatron-CP）采用 **首尾配对（Zig-Zag）切分**：将序列切为 $2P$ 段，卡 $i$ 持有第 $i$ 段与第 $2P-1-i$ 段，完美抹平因果三角掩码的计算负载不均。

### 2. DeepSpeed-Ulysses（All-to-All 维度转置）

Ulysses 不在环上传递 KV，而是通过一次 `All-to-All` [[collective-communication|集合通信]]，把张量切分维度从 **按序列切分（所有注意力头完整）** 动态转置为 **按注意力头切分（完整序列长度）**：
- 转置后，每张卡拿到完整长度序列的 $n_h / P$ 个注意力头，直接调用标准本地 FlashAttention 即可；
- 算完后再做一次 `All-to-All` 转回序列切分。

## 工程权衡与实践

| 维度 | Ring Attention | DeepSpeed-Ulysses |
| :--- | :--- | :--- |
| **单卡总通信量** | $O(N \cdot d)$（与序列长度线性相关，不随 $P$ 缩小） | $O(N \cdot d / P)$（随 $P$ 增大而缩小，带宽更省） |
| **通信计算重叠** | 极易与 FlashAttention 块计算重叠 | `All-to-All` 在注意力前后阻塞，重叠空间较小 |
| **并行度上限** | 不受注意力头数限制，可扩至上百卡 | 受限于 **KV 头数 **（使用 [[gqa-and-mla|GQA]] 时 $n_{kv}$ 常仅 4–8，导致并行度受限） |

- **混合 CP（USP / Hybrid Ulysses + Ring）**：现代长上下文训练集群普遍采用两级混合：机内高速 NVLink 跑 Ulysses（利用其低通信量），跨机 RDMA 跑 Ring Attention（利用其计算通信重叠与不受头数限制的扩展性）。
- **推理 Prefill 加速**：在百万级超长 Prompt 推理中，CP 也常用于 Prefill 阶段，多卡合力缩短首字延迟（[[ttft-tpot-itl|TTFT]]）。
