---
title: Async Checkpointing
zhTitle: 异步检查点与快速容错恢复
aliases: ["Asynchronous Checkpointing", "In-Memory Checkpointing", "Distributed Checkpoint", "DCP"]
category: cluster-ops
summary: 将模型权重与优化器状态先毫秒级快照至主机内存再由后台线程异步刷盘，并结合集群内内存冗余实现极速容错恢复，大幅减少训练停顿。
frameworks: ["PyTorch DCP", "NVIDIA Megatron-Core", "Orbax", "ByteCheckpoint", "Gemini"]
related: ["goodput", "zero-and-fsdp", "gang-scheduling", "mfu-and-hfu"]
references:
  - title: "Check-N-Run: A Checkpointing System for Training Deep Learning Recommendation Models (NSDI 2022)"
    url: "https://www.usenix.org/conference/nsdi22/presentation/eisenman"
    note: 早期系统化落地异步与增量检查点机制的大规模工业实践
  - title: "ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development (NSDI 2025)"
    url: "https://arxiv.org/abs/2407.20143"
    note: 字节跳动提出支持异步流水线与任意并行拓扑自动重分片（Resharding）的统一检查点系统
---

## 为什么需要它

万卡训练千亿模型时，单份完整 Checkpoint（包含模型权重、FP32 主权重、Adam 一二阶矩以及数据加载器偏移量）体量高达 **1 TB – 10 TB**。

在传统的同步检查点（Synchronous Checkpointing）模式下：
- 每隔几十分钟，成千上万张 GPU 必须**同时停下计算**，一起把数 TB 状态通过网络向共享并行文件系统（Lustre / GPFS / 对象存储）并发写入；
- 一方面瞬间形成恐怖的存储 I/O 风暴（写盘动辄耗时 5–15 分钟），白白烧掉数万卡时；
- 另一方面因为保存代价太高，团队被迫把保存间隔拉长到 1–2 小时，一旦中途掉卡就白白损失整整一小时的算力，严重拖低 [[goodput|Goodput]]。

## 核心原理

现代大规模训练检查点通过 **“三级流水线异步化 + 内存快照 + 分布式重分片”** 彻底破解这一瓶颈：

```text
同步保存 (训练彻底冻结数分钟):
GPU: [Train] ──────── 停机空等数分钟写远端存储 ──────── [Train]

异步检查点 (训练仅停顿几百毫秒至几秒):
GPU:      [Train] [D2H拷贝] [      继续全速训练下一批 Steps      ]
CPU/IO:             └──────► [Pinned RAM] ──► 后台慢速异步刷入 SSD / 对象存储
```

1. **毫秒级设备到主机快照（GPU → Host Pinned Memory）**：到达保存步时，GPU 仅通过高速 PCIe（单卡 32–64 GB/s）把本卡负责的 [[zero-and-fsdp|分片状态]] 拷贝至主机锁页内存（Pinned RAM），耗时通常仅 **0.5 – 2 秒**。拷贝一完成，GPU 立刻恢复全速训练，与写盘彻底解耦！
2. **后台流式持久化**：由独立的 CPU 后台进程（或专用存储代理）在接下来的几分钟里，平缓限速地把内存里的状态异步上传到本地 NVMe SSD 及远端对象存储（S3 / OSS / Lustre），避免把共享存储集群打挂。
3. **无冗余去重保存**：如果多个 [[3d-parallelism|DP 副本]] 持有相同的权重副本，只需指定 DP Rank 0 负责写出权重，避免重复写盘放大几十倍存储流量。
4. **内存级高频容错（In-Memory / Peer-to-Peer Recovery）**：更进一步（如微软 Gemini / 字节 MegaScale），每台机器每隔几分钟就把状态快照异步互备到另一台不同机柜邻居节点的富余 CPU 内存中。当某台机器宕机、热备机顶上时，直接走 RDMA 从邻居内存秒级拉取最新状态恢复，连远端持久化存储都不用读！

## 工程权衡与实践

- **Resharding（离线与在线重分片）**：真实训练中经常需要在中途调整并行策略（比如从 512 卡扩到 1024 卡，或者改变 TP/PP/FSDP 配置）。早期按每个 Rank 各自写私有文件的格式一旦换卡数就无法加载。现代分布式检查点格式（如 **PyTorch DCP / TensorStore / SafeTensors Sharded**）以**全局逻辑张量坐标**为索引记录元数据，加载时自动按新并行拓扑动态重分片拼装，彻底解耦保存与恢复拓扑。
- **主机内存压力与写时复制风险**：异步检查点要求主机拥有足够富余的 CPU DRAM 来暂存整份待落盘的状态（单机常需 512 GB – 2 TB RAM），且必须确保在上一份异步快照彻底落盘前不会触发下一份覆盖，防止产生状态撕裂（Corrupted Checkpoint）。
- **确定性数据状态保存**：仅仅保存模型权重是不够的，还必须同步记录每个数据分片的精确读取位置与随机数种子（RNG State），否则恢复后数据分布跳变或重复喂入同一批数据会引发明显 Loss Spike。
