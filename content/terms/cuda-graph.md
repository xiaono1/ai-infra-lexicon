---
title: CUDA Graph
zhTitle: CUDA 计算图
aliases: ["Graph Capture", "Kernel Launch Overhead Elimination"]
category: kernels-memory
summary: 将 CPU 连续下发的一连串 GPU 核函数与依赖关系提前录制为静态执行图，推理运行时仅需单次 Launch 即可在 GPU 端连贯执行，彻底消除 CPU 发射瓶颈。
frameworks: ["vLLM", "SGLang", "TensorRT-LLM", "PyTorch"]
related: ["kernel-fusion", "continuous-batching", "ttft-tpot-itl"]
references:
  - title: "CUDA C++ Programming Guide — CUDA Graphs"
    url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs"
    note: NVIDIA 官方文档，详述 Stream Capture、图实例化与执行机制
  - title: "Accelerating PyTorch with CUDA Graphs (PyTorch Blog)"
    url: "https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/"
    note: 解释 PyTorch 生态中 CUDA Graph 的内存池隔离与动态形状约束
---

## 为什么需要它

GPU 的计算速度在过去几年暴涨了一个数量级，但单核 CPU 的指令调度速度提升非常有限。在大模型自回归 Decode（尤其是小 Batch 或小尺寸模型）场景下，每前向一层 Transformer 都要启动十几个细碎的 CUDA Kernel（Norm、QKV 投影、RoPE、Attention、Residual、SwiGLU……），整网几十层下来单步可能需要 **数百次 Kernel Launch**。

每次 CPU 通过 Python + PyTorch C++ Dispatcher + CUDA Driver 发射一个 Kernel，耗时约 5–20 微秒；而小 Batch 下某些小算子在 H100 上真正执行只需要 **2–5 微秒**！结果出现荒诞的一幕：**GPU 算得飞快，但大部分时间都在空等 CPU 一条一条地把下一个 Kernel 派发下来（CPU-bound / Launch-bound）**。

## 核心原理

**CUDA Graph** 把原本“边解释、边逐个下发”的动态执行流，拆分成**录制（Capture）** 与**重放（Replay）** 两个阶段：

```text
常规 Eager 执行:
CPU: [Launch K1] [Launch K2] [Launch K3] ... (几百次 Python/Driver 调度开销)
GPU:   [K1]  空闲   [K2]  空闲   [K3]

CUDA Graph 重放:
CPU: [单次 Graph Replay Launch] ─────────────────────────────► (CPU 立刻解放!)
GPU:   [K1][K2][K3][K4][K5]... (核函数间微秒级无缝背靠背衔接)
```

1. **图录制（Stream Capture）**：在服务启动预热阶段，用哑元张量跑一遍前向传播，CUDA 驱动不实际提交单个算子，而是把期间调用的所有 Kernel、参数指针、内存拷贝和 Stream 依赖完整记录成一张有向无环图（DAG）。
2. **图实例化（Instantiate）**：驱动对整张图做一次性拓扑校验与硬件指令预编译，驻留 GPU 端。
3. **极速重放（Replay）**：正式推理时，只需把新请求的输入数据写进预先绑定的固定输入显存地址，CPU 调用一次 `cudaGraphLaunch` 即可触发整张图在 GPU 侧全速连贯跑完，单步发射开销降至几微秒。

## 工程权衡与实践

- **静态形状与固定地址的铁律**：CUDA Graph 录制完成后，图内所有张量的**显存地址与形状（Shape）都已写死**，且图内不允许任何 CPU-GPU 同步（如 `.item()` 或依赖张量数值的 Python `if` 控制流）。
- **如何在动态推理中落地（Bucketing 策略）**：线上 [[continuous-batching|连续批处理]] 的 Batch Size 每步都在变，vLLM / SGLang 等引擎的解法是**分桶预录制**：启动时针对一组离散的 Batch Size（如 `[1, 2, 4, 8, 16, 24, 32, 48, 64, ..., 256]`）分别录制对应的 CUDA Graph。运行时若实际 Batch=19，就向上对齐填充到 24 的静态输入缓冲区并重放 `Graph(24)`，同时把每条请求动态变化的序列长度和 [[paged-attention|Block Table]] 放在固定显存位置的元数据张量里原地更新。
- **Piecewise CUDA Graph（分段图录制）**：对于包含复杂变长 Attention 或混合 Prefill/Decode（[[chunked-prefill|Chunked Prefill]]）的场景，vLLM v1 / `torch.compile` 支持分段录制：把形状规则的 Linear/MLP/Norm 录进 CUDA Graph，仅在动态 Attention 节点处切开，兼顾极低 CPU 开销与调度灵活性。
- **显存开销注意**：每录制一张 Graph 都会占用私有显存池空间，虽然同一模型的多张 Graph 可以通过共享 Memory Pool 复用中间缓冲，但录制过多分桶仍会吃掉数 GB 原本可留给 KV Cache 的显存。
