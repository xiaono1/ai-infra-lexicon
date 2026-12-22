import { KnowledgeGraph } from '../components/KnowledgeGraph';

export function GraphPage() {
  return (
    <div className="container graph-shell">
      <div className="hero-eyebrow">CONCEPTUAL TOPOLOGY</div>
      <h1
        style={{
          fontFamily: 'var(--font-serif)',
          fontSize: 'clamp(1.9rem, 3.5vw, 2.7rem)',
          fontWeight: 400,
          letterSpacing: '-0.02em',
          margin: '0 0 12px',
        }}
      >
        知识关联图谱
      </h1>
      <p
        style={{
          color: 'var(--ink-secondary)',
          maxWidth: 660,
          margin: '0 0 28px',
          fontSize: '0.96rem',
          lineHeight: 1.7,
        }}
      >
        AI Infra 的概念从不孤立存在——注意力架构改动直接改变 KV Cache 显存占用与计算强度，MoE 稀疏路由直接推高 All-to-All 通信开销。点击任意节点查看其上下文关联，或按领域筛选局部子图。
      </p>

      <KnowledgeGraph />
    </div>
  );
}
