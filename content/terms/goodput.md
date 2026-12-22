---
title: Goodput
zhTitle: 有效吞吐与有效训练时间占比
aliases: ["Effective Training Time Ratio", "ETTR", "Serving Goodput"]
category: cluster-ops
summary: 扣除硬件故障宕机、重启恢复、检查点阻塞、回滚重算以及推理 SLA 超时请求后，集群真正转化为有效模型进展或合规服务的产出比例。
frameworks: ["Llama 3 Cluster Ops", "DistServe", "PyTorch TorchElastic", "Kubernetes / Slurm"]
related: ["mfu-and-hfu", "async-checkpointing", "straggler", "ttft-tpot-itl", "gang-scheduling"]
references:
  - title: "The Llama 3 Herd of Models — Infrastructure & Reliability (2024)"
    url: "https://arxiv.org/abs/2407.21783"
    note: 公开 16K H100 训练 54 天期间 419 次意外中断的故障解剖与 >90% ETTR 治理实践
  - title: "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs (NSDI 2024)"
    url: "https://arxiv.org/abs/2402.15627"
    note: 字节跳动系统阐述万卡集群下全链路稳定性监控、自动容错与 Goodput 提升方法论
---

## 为什么需要它

一台机器跑 100 步测出 55% 的 [[mfu-and-hfu|MFU]]，并不代表你在 10,000 张卡上连续跑两个月还能保持 55% 的效率。

在万卡规模下，硬件故障从“偶发意外”变成了“必然常态”：假设单张 GPU 平均无故障时间（MTBF）高达 5 年，16,000 张卡组成的同步训练作业平均每 **2–3 小时** 就会遇到一次 HBM 不可纠正 ECC 错误、光模块闪断、NVLink 掉卡、散热降频或主机宕机！每一次掉卡都会打断整个 [[gang-scheduling|成组调度]] 作业，造成排查、踢除坏节点、拉起备用节点、加载上一个 Checkpoint 以及**重跑上次保存之后所有丢失 Step** 的巨大浪费。

## 核心原理：训练与推理中的双重视角

### 1. 大规模训练 Goodput（ETTR）

训练场景的 Goodput 常定义为 **ETTR（Effective Training Time Ratio，有效训练时间占比）**：

$$\text{Goodput (ETTR)} = \frac{T_{\text{productive\_steps}}}{T_{\text{wall\_clock}}}$$

其中分子仅包含**最终成功落盘并推进模型权重向前的有效训练步耗时**，而被扣减掉的时间黑洞（Overhead）主要包括：
- **故障检测与定位时间（MTTD）**：等待 [[nccl|NCCL]] Watchdog 超时、自动健康巡检隔离故障节点；
- **作业重启与初始化时间（MTTR）**：重新调度容器、建链 NCCL ProcessGroup、重新加载海量数据加载器状态；
- **回滚重算损失（Wasted Work）**：从故障时刻回退到最近一次 [[async-checkpointing|Checkpoint]] 之间白跑的所有 Step；
- **同步保存 Checkpoint 的停顿时间 **（若未做异步保存）。

因此，万卡集群的真实产出公式是：

$$\text{Effective MFU} = \text{Steady-State MFU} \times \text{Goodput (ETTR)}$$

### 2. 在线推理 Goodput（SLA-Constrained Throughput）

在推理服务（如 DistServe / [[prefill-decode-disaggregation|PD 分离]] 论文）中，**Serving Goodput** 指的是：**同时满足预设 [[ttft-tpot-itl|TTFT 与 TPOT 延迟 SLA 约束]] 的最大有效每秒请求数（QPS）或每秒 Token 数**。一味把 Batch 拉大虽然能让原始 Throughput 变漂亮，但一旦延迟超过用户可忍受的 SLA 阈值，超标请求的产出在 Goodput 口径下全部归零。

## 工程权衡与实践

- **把训练 Goodput 从 70% 推向 95%+ 的工程支柱**：
  1. **高频低成本异步保存**：通过 [[async-checkpointing|内存级高频快照 + 异步持久化]]，把每次崩溃回滚的算力损失从 30 分钟压至 1–2 分钟；
  2. **热备节点池（Hot Spares）与秒级自动替补**：预先留出 2%–5% 预装好镜像的备用机，发现坏机瞬间自动摘除并无缝补入；
  3. **分钟级前置诊断**：在重拉万卡作业前自动对疑似问题机做轻量 DCGM / NVLink / RDMA 快速自检，防止同一颗隐性坏卡反复拉崩大作业（“毒丸节点”）；
  4. **软容错与弹性训练（In-flight Recovery）**：发生单卡故障时不销毁其余 99.9% 健康进程与 NCCL 通信上下文，仅局部重建受影响的通信组（如 TorchFT / 字节 MegaScale 快速恢复）。
- **收益杠杆惊人**：在千万美元级的预训练任务中，将 Steady-State MFU 硬抠高 3% 可能需要重写底层汇编内核，而把集群 Goodput 从 78% 提升到 93% 往往能直接省下数百万美元算力成本。
