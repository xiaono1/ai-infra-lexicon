import type { CategoryId, CategoryMeta } from '../types';

export const CATEGORIES: CategoryMeta[] = [
  {
    id: 'architecture',
    name: '模型架构与硬件协同',
    enName: 'Architecture & Co-Design',
    shortName: '模型架构',
    description: '面向显存带宽、长上下文复杂度与算力利用率协同演进的现代大模型架构设计。',
    accentColor: '#C96442',
  },
  {
    id: 'parallelism',
    name: '分布式并行策略',
    enName: 'Distributed Parallelism',
    shortName: '分布式并行',
    description: '跨越数百至数万张加速卡的模型切分、状态分片与流水线编排范式。',
    accentColor: '#5B7065',
  },
  {
    id: 'inference',
    name: '推理引擎与服务调度',
    enName: 'Inference & Serving',
    shortName: '推理引擎',
    description: '决定线上吞吐、首字延迟与显存利用率的核心推理运行时与批处理机制。',
    accentColor: '#8B6B4A',
  },
  {
    id: 'kernels-memory',
    name: '算子、显存与量化',
    enName: 'Kernels, Memory & Quantization',
    shortName: '算子与显存',
    description: '贴近 GPU 内存层级与 Tensor Core 特性的 IO 感知算子、低精度数值与显存优化。',
    accentColor: '#4E677A',
  },
  {
    id: 'networking-comm',
    name: '互联拓扑与集合通信',
    enName: 'Interconnects & Collectives',
    shortName: '互联与通信',
    description: '卡间与机间高速网络、集合通信原语及计算通信重叠的底层支撑体系。',
    accentColor: '#7A5C6E',
  },
  {
    id: 'cluster-ops',
    name: '集群调度与容错效率',
    enName: 'Cluster Ops & Reliability',
    shortName: '集群与容错',
    description: '万卡级大规模训练集群中的作业编排、故障恢复、慢节点治理与有效产出度量。',
    accentColor: '#6D6853',
  },
  {
    id: 'metrics-bottlenecks',
    name: '性能建模与系统瓶颈',
    enName: 'Performance & Bottlenecks',
    shortName: '性能建模',
    description: '用第一性原理拆解算力上限、内存墙与线上延迟指标的定量分析框架。',
    accentColor: '#A35D49',
  },
];

export const CATEGORY_MAP: Record<CategoryId, CategoryMeta> = Object.fromEntries(
  CATEGORIES.map((c) => [c.id, c])
) as Record<CategoryId, CategoryMeta>;
