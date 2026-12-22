---
title: Kernel Fusion
zhTitle: 算子融合
aliases: ["Operator Fusion", "Triton", "torch.compile", "Memory-bound Fusion"]
category: kernels-memory
summary: 将多个连续的细粒度算子合并为单个 GPU 核函数，让中间结果直接留在高速寄存器或片上 SRAM 中消费，避免反复读写低速 HBM 显存。
frameworks: ["Triton", "torch.compile (Inductor)", "CUTLASS", "FlashInfer", "TensorRT"]
related: ["flash-attention", "roofline-model", "arithmetic-intensity", "cuda-graph", "rmsnorm-and-swiglu"]
references:
  - title: "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (MAPL 2019)"
    url: "https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf"
    note: OpenAI 提出 Triton，大幅降低编写高性能块级融合 GPU 算子的门槛
  - title: "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation (ASPLOS 2024)"
    url: "https://pytorch.org/assets/pytorch2-2.pdf"
    note: 详述 torch.compile 与 TorchInductor 自动算子融合编译器的设计
---

## 为什么需要它

现代 GPU 的计算与访存极度不平衡：以 H100 为例，BF16 矩阵算力高达 989 TFLOPS，而 HBM 显存带宽只有 3.35 TB/s——**每从 HBM 读取 1 个字节的数据，GPU 已经足够执行近 300 次浮点运算 **（见 [[arithmetic-intensity|计算强度]]）。

在常规深度学习框架的 Eager 模式下，连续执行几个简单操作——比如 `Residual Add -> RMSNorm -> Cast to FP8`——会产生灾难性的显存流量：
1. `Add` 从 HBM 读入 $x, r$，算完 $y$ **写回 HBM**；
2. `RMSNorm` 再次从 HBM 读入刚写进去的 $y$，归约归一化后 **写回 HBM**；
3. `Quantize` 又一次从 HBM 读出结果，量化后写回 HBM。

这三步几乎没做多少浮点运算，绝大多数时间都花在把同一份中间张量反复往返搬运于片外 HBM 之间，并且产生了三次额外的 Kernel 启动延迟。

## 核心原理

**Kernel Fusion（算子融合）** 将多个相邻算子合并为**同一个 GPU Kernel**：数据仅从 HBM 读入一次，加载进速度极快的片上寄存器（Registers）或共享内存（SRAM），在片上连续完成加法、归一化、激活与量化，最后只把最终结果写回 HBM 一次。

```text
未融合 (3 次 Kernel Launch, 6 次 HBM 张量访问):
HBM ──读──► [Add] ──写──► HBM ──读──► [RMSNorm] ──写──► HBM ──读──► [SiLU] ──写──► HBM

算子融合后 (1 次 Kernel Launch, 2 次 HBM 张量访问):
HBM ──读──► [ Add → RMSNorm → SiLU (全部留在片上寄存器/SRAM) ] ──写──► HBM
```

### 常见融合模式

1. **逐元素/归约融合（Elementwise & Reduction Fusion）**：如 `Fused Add + RMSNorm`、`Fused RoPE + KV Cache Copy`、`Fused SiLU + Mul`（用于 [[rmsnorm-and-swiglu|SwiGLU]]）、`Fused Cross-Entropy Loss`（避免把庞大的 `[B*S, Vocab]` FP32 Logits 写回显存）。
2. **GEMM 尾声融合（Epilogue Fusion）**：利用 CUTLASS / cuBLASLt 在矩阵乘法累加器结果尚在寄存器中时，直接融合 Bias 加法、激活函数（GeLU/SiLU）、反量化缩放或残差连接，零额外访存。
3. **复杂多步算法融合**：如 [[flash-attention|FlashAttention]]，通过数学重构将 `MatMul -> Mask -> Softmax -> MatMul` 四个原本需要跨行同步的算子彻底融合成一个单通 Kernel。

## 工程权衡与实践

- **自动编译融合 vs. 手写定制 Kernel**：
  - `torch.compile`（TorchInductor）能自动捕获计算图并生成 Triton 融合算子，覆盖 80% 的常见逐元素和归约融合，开发成本极低；
  - 涉及复杂硬件异步特性（如 Hopper TMA、Warp Specialization、量化反量化 GEMM、[[paged-attention|PagedAttention]]）的核心热点路径，目前仍高度依赖手写 CUDA/CUTLASS 或 Triton 定制算子库（如 FlashInfer、DeepGEMM、Liger Kernel）。
- **寄存器压力与 Occupancy 反噬**：算子并非融合得越多越好。如果把过多逻辑硬塞进同一个 Kernel，每个线程所需的寄存器（Registers）或共享内存暴增，会触发 **Register Spilling（溢出到本地慢速显存）** 或导致每个 SM 能并发驻留的线程块数（Occupancy）骤降，反而性能倒退。
- **与 CUDA Graph 的协同**：算子融合减少 HBM 带宽消耗并合并 Kernel 数量，[[cuda-graph|CUDA Graph]] 进一步消除剩余 Kernel 之间的 CPU 发射间隙，两者通常组合开启以榨干推理延迟极限。
