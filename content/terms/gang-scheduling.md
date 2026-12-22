---
title: Gang Scheduling
zhTitle: 成组调度
aliases: ["All-or-Nothing Scheduling", "Coscheduling", "Volcano", "Slurm"]
category: cluster-ops
summary: 分布式训练集群中的“全有或全无”资源调度策略：要求一个多节点训练作业所需的全部 GPU 同时就绪才启动执行，彻底避免资源死锁与半残空转。
frameworks: ["Slurm", "Kubernetes (Volcano / Kueue / YuniKorn)", "Ray"]
related: ["goodput", "rail-optimized-topology", "nccl", "straggler"]
references:
  - title: "Kubernetes Kueue & Volcano Gang Scheduling Architecture"
    url: "https://kueue.sigs.k8s.io/docs/overview/"
    note: 云原生 AI 集群中实现队列管理、成组准入与拓扑感知调度的主流方案
---

## 为什么需要它

传统云计算调度器（如默认 Kubernetes `kube-scheduler`）是面向无状态微服务设计的，按单个 Pod 逐个调度：能起 5 个先起 5 个，剩下 3 个慢慢排队。

但大模型分布式训练是**紧耦合同步作业 **（所有进程必须在 [[nccl|NCCL]] 集合通信点齐步同步）。如果用默认单 Pod 调度同时提交两个各需 8 台机器的训练作业，而集群当前只剩 10 台空机器，就会发生灾难性的**分布式资源死锁（Resource Deadlock）**：
- 作业 A 抢到 5 台机器，启动后卡在 `init_process_group` 干等另外 3 台；
- 作业 B 抢到另外 5 台机器，同样卡死干等另外 3 台；
- 10 台昂贵的 GPU 服务器全部被占满、账单疯狂燃烧，但两个作业都一步向前推不动！

## 核心原理

**Gang Scheduling（成组调度 / 协同调度）** 将整个分布式作业的 $N$ 个 Worker 视作一个不可分割的原子调度单元（PodGroup / Job），严格遵守 **All-or-Nothing（全有或全无）** 语义：

1. **原子资源预留与准入**：调度器先在内存中校验集群是否同时满足整个作业所需的全部 GPU、CPU、内存和 RDMA 网卡配额；只有凑齐全部 $N$ 份资源时，才一次性将所有 Worker 统一下发运行；否则整个作业留在等待队列中，**不占用任何一台机器的 GPU**。
2. **拓扑感知成组放置（Topology-Aware Gang Scheduling）**：光凑够卡数还不够——现代 AI 调度器还会把 [[rail-optimized-topology|物理网络拓扑（NVLink 域 / Leaf 交换机 / SU 单元）]] 作为约束条件，尽量把同一成组作业的所有节点紧凑打包在同一个低跳数网络域内，减少跨 Spine 拥塞。
3. **成组抢占与回填（Preemption & Backfilling）**：当高优先级大作业排队等待时，支持按“整组”优雅抢占低优先级可中断作业（触发保存 [[async-checkpointing|Checkpoint]] 后整体释放）；同时允许短小测试任务利用大作业等待凑齐资源期间的碎片空档“见缝插针”回填运行（Backfill），拉高集群整体利用率。

## 工程权衡与实践

- **集群碎片化与排队饥饿（Head-of-Line Blocking）**：超大成组作业（如申请 512 台机器）在混布集群中极易因为零散小任务把空闲机器打散而长期凑不齐资源。通常需要配置资源预留池、严格优先级配额（Quota + Fair-Share）以及小作业定时整理（Defragmentation）。
- **成组容错的僵化与弹性演进**：纯刚性 Gang Scheduling 意味着“1000 张卡里坏了 1 张，整个组必须全部杀掉重排”。为了提高 [[goodput|Goodput]]，现代平台正走向 **弹性成组调度（Elastic Gang Scheduling，设置 `minAvailable` 与 `maxAvailable`）**——允许作业在节点临时掉线时先以略小规模（或切出备用机）继续推进，避免整群反复冷启动。
- **Slurm vs. Kubernetes 的生态博弈**：传统 HPC 调度器 **Slurm** 原生内置极成熟的成组调度与物理拓扑感知，至今仍是许多前沿实验室预训练集群的主力；而 **Kubernetes + Volcano / Kueue / KAI Scheduler** 则凭借容器隔离、弹性扩缩与训推一体编排优势，正快速成为云厂商与大型互联网公司 AI 基础设施的统一底座。
