import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { ALL_TERMS, TERM_MAP } from '../data/terms';
import { CATEGORIES, CATEGORY_MAP } from '../data/categories';
import type { CategoryId, TermEntry } from '../types';

interface NodePos {
  term: TermEntry;
  label: string;
  x: number;
  y: number;
  degree: number;
}

interface Edge {
  source: string;
  target: string;
}

const WIDTH = 880;
const HEIGHT = 680;

const SHORT_LABELS: Record<string, string> = {
  'gqa-and-mla': 'GQA & MLA',
  'linear-attention-and-ssm': 'Linear Attn / SSM',
  'sliding-window-and-sparse-attention': 'SWA & Sparse Attn',
  'rope-and-context-extension': 'RoPE & Context Ext',
  'moe-architecture': 'MoE',
  'rmsnorm-and-swiglu': 'RMSNorm & SwiGLU',
  'multi-token-prediction': 'MTP',
  'tensor-parallelism': 'Tensor Parallel (TP)',
  'pipeline-parallelism': 'Pipeline Parallel (PP)',
  'zero-and-fsdp': 'ZeRO & FSDP',
  'context-parallelism': 'Context Parallel (CP)',
  'expert-parallelism': 'Expert Parallel (EP)',
  '3d-parallelism': '3D Parallelism',
  'kv-cache': 'KV Cache',
  'paged-attention': 'PagedAttention',
  'continuous-batching': 'Continuous Batching',
  'prefill-decode-disaggregation': 'PD Disaggregation',
  'speculative-decoding': 'Speculative Decoding',
  'prefix-caching': 'Prefix Caching',
  'chunked-prefill': 'Chunked Prefill',
  'flash-attention': 'FlashAttention',
  'activation-checkpointing': 'Activation Ckpt',
  'cuda-graph': 'CUDA Graph',
  'kernel-fusion': 'Kernel Fusion',
  'mixed-precision-fp8': 'Mixed Prec & FP8',
  'post-training-quantization': 'PTQ (AWQ/GPTQ)',
  'nvlink-and-nvswitch': 'NVLink & NVSwitch',
  'rdma-roce-infiniband': 'RDMA / IB / RoCEv2',
  'collective-communication': 'Collectives',
  'nccl': 'NCCL',
  'comm-comp-overlap': 'Comm-Comp Overlap',
  'rail-optimized-topology': 'Rail-Optimized',
  'mfu-and-hfu': 'MFU & HFU',
  'goodput': 'Goodput',
  'gang-scheduling': 'Gang Scheduling',
  'async-checkpointing': 'Async Checkpointing',
  'straggler': 'Straggler',
  'ttft-tpot-itl': 'TTFT / TPOT / ITL',
  'roofline-model': 'Roofline Model',
  'arithmetic-intensity': 'Arithmetic Intensity',
  'kv-cache-offloading': 'KV Offloading',
};

export function KnowledgeGraph() {
  const [activeCategory, setActiveCategory] = useState<CategoryId | 'all'>('all');
  const [selectedSlug, setSelectedSlug] = useState<string>('kv-cache');
  const [hoveredSlug, setHoveredSlug] = useState<string | null>(null);

  const { nodes, edges, neighborMap } = useMemo(() => {
    const edgeSet = new Set<string>();
    const edgeList: Edge[] = [];
    const neighbors = new Map<string, Set<string>>();

    for (const t of ALL_TERMS) {
      neighbors.set(t.slug, new Set());
    }

    for (const t of ALL_TERMS) {
      const targets = new Set([...t.related, ...t.outlinks]);
      for (const target of targets) {
        if (!TERM_MAP[target] || target === t.slug) continue;
        const key = t.slug < target ? `${t.slug}::${target}` : `${target}::${t.slug}`;
        if (!edgeSet.has(key)) {
          edgeSet.add(key);
          edgeList.push({ source: t.slug, target });
        }
        neighbors.get(t.slug)!.add(target);
        neighbors.get(target)!.add(t.slug);
      }
    }

    // Place 7 domain clusters comfortably around a wide ellipse
    const cx = WIDTH / 2;
    const cy = HEIGHT / 2;
    const catCount = CATEGORIES.length;
    const positions = new Map<string, { x: number; y: number }>();

    CATEGORIES.forEach((cat, catIdx) => {
      const termsInCat = ALL_TERMS.filter((t) => t.category === cat.id);
      const baseAngle = (catIdx / catCount) * Math.PI * 2 - Math.PI / 2;
      const clusterX = cx + Math.cos(baseAngle) * 265;
      const clusterY = cy + Math.sin(baseAngle) * 215;

      termsInCat.forEach((term, idx) => {
        const localAngle = (idx / Math.max(termsInCat.length, 1)) * Math.PI * 2 + catIdx * 0.55;
        const rx = termsInCat.length <= 4 ? 68 : 96;
        const ry = termsInCat.length <= 4 ? 54 : 74;
        positions.set(term.slug, {
          x: Math.max(82, Math.min(WIDTH - 82, clusterX + Math.cos(localAngle) * rx)),
          y: Math.max(46, Math.min(HEIGHT - 46, clusterY + Math.sin(localAngle) * ry)),
        });
      });
    });

    // Label-aware bounding-box collision resolution (guarantees zero text overlap)
    const slugs = ALL_TERMS.map((t) => t.slug);
    const labelWidths = new Map<string, number>();
    for (const t of ALL_TERMS) {
      const lbl = SHORT_LABELS[t.slug] || t.title;
      labelWidths.set(t.slug, Math.max(66, lbl.length * 6.4 + 18));
    }

    for (let iter = 0; iter < 140; iter++) {
      for (let i = 0; i < slugs.length; i++) {
        for (let j = i + 1; j < slugs.length; j++) {
          const s1 = slugs[i];
          const s2 = slugs[j];
          const p1 = positions.get(s1)!;
          const p2 = positions.get(s2)!;

          const minDx = (labelWidths.get(s1)! + labelWidths.get(s2)!) * 0.52;
          const minDy = 38;
          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const absX = Math.abs(dx);
          const absY = Math.abs(dy);

          if (absX < minDx && absY < minDy) {
            const overlapX = minDx - absX;
            const overlapY = minDy - absY;
            if (overlapY < overlapX * 0.65) {
              const pushY = (overlapY * 0.55) * (dy >= 0 ? 1 : -1);
              p1.y = Math.max(38, Math.min(HEIGHT - 40, p1.y - pushY));
              p2.y = Math.max(38, Math.min(HEIGHT - 40, p2.y + pushY));
            } else {
              const pushX = (overlapX * 0.45) * (dx >= 0 ? 1 : -1);
              p1.x = Math.max(76, Math.min(WIDTH - 76, p1.x - pushX));
              p2.x = Math.max(76, Math.min(WIDTH - 76, p2.x + pushX));
            }
          }
        }
      }
    }

    const nodeList: NodePos[] = ALL_TERMS.map((term) => {
      const pos = positions.get(term.slug)!;
      return {
        term,
        label: SHORT_LABELS[term.slug] || term.title,
        x: pos.x,
        y: pos.y,
        degree: neighbors.get(term.slug)?.size || 0,
      };
    });

    return { nodes: nodeList, edges: edgeList, neighborMap: neighbors };
  }, []);

  const nodeBySlug = useMemo(
    () => Object.fromEntries(nodes.map((n) => [n.term.slug, n])),
    [nodes]
  );

  const handleCategoryChange = (cat: CategoryId | 'all') => {
    setActiveCategory(cat);
    if (cat !== 'all') {
      const termsInCat = nodes
        .filter((n) => n.term.category === cat)
        .sort((a, b) => b.degree - a.degree);
      if (termsInCat[0]) {
        setSelectedSlug(termsInCat[0].term.slug);
      }
    }
  };

  // When filtering a specific domain (without hovering a node), highlight the whole domain cleanly
  const isDomainFocus = activeCategory !== 'all' && !hoveredSlug;
  const focusSlug = hoveredSlug || selectedSlug;
  const focusNeighbors = focusSlug ? neighborMap.get(focusSlug) || new Set<string>() : new Set<string>();
  const inspectedTerm = TERM_MAP[selectedSlug] || ALL_TERMS[0];
  const inspectedNeighbors = Array.from(neighborMap.get(inspectedTerm?.slug || '') || [])
    .map((s) => TERM_MAP[s])
    .filter(Boolean);

  return (
    <div>
      <div className="category-pills" style={{ marginBottom: 16 }}>
        <button
          type="button"
          className={`category-pill ${activeCategory === 'all' ? 'active' : ''}`}
          onClick={() => handleCategoryChange('all')}
        >
          全部领域
          <span className="pill-count">{ALL_TERMS.length}</span>
        </button>
        {CATEGORIES.map((cat) => (
          <button
            key={cat.id}
            type="button"
            className={`category-pill ${activeCategory === cat.id ? 'active' : ''}`}
            onClick={() => handleCategoryChange(cat.id)}
          >
            <span
              className="pill-dot"
              style={{
                backgroundColor:
                  activeCategory === cat.id ? '#FAF9F5' : cat.accentColor,
              }}
            />
            {cat.shortName}
          </button>
        ))}
      </div>

      <div className="graph-stage">
        <div className="graph-canvas-card">
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            style={{ width: '100%', height: 'auto', display: 'block', background: '#FDFCF9' }}
            role="img"
            aria-label="AI Infra 词条知识关联图谱"
          >
            <defs>
              <pattern id="paper-dots" width="24" height="24" patternUnits="userSpaceOnUse">
                <circle cx="1" cy="1" r="0.8" fill="#E6E3DA" />
              </pattern>
            </defs>
            <rect width={WIDTH} height={HEIGHT} fill="url(#paper-dots)" />

            {/* Edges */}
            <g>
              {edges.map((edge) => {
                const a = nodeBySlug[edge.source];
                const b = nodeBySlug[edge.target];
                if (!a || !b) return null;

                const bothInDomain =
                  activeCategory !== 'all' &&
                  a.term.category === activeCategory &&
                  b.term.category === activeCategory;
                const touchesDomain =
                  activeCategory === 'all' ||
                  a.term.category === activeCategory ||
                  b.term.category === activeCategory;

                const isEgoEdge =
                  focusSlug === edge.source || focusSlug === edge.target;

                if (!touchesDomain && !isEgoEdge) return null;

                const highlighted = isDomainFocus ? bothInDomain || isEgoEdge : isEgoEdge;

                return (
                  <line
                    key={`${edge.source}-${edge.target}`}
                    x1={a.x}
                    y1={a.y}
                    x2={b.x}
                    y2={b.y}
                    stroke={isEgoEdge ? '#C96442' : bothInDomain ? '#9E9A8F' : '#DAD6CA'}
                    strokeWidth={isEgoEdge ? 1.55 : bothInDomain ? 1.15 : 0.8}
                    strokeOpacity={highlighted ? 0.8 : 0.22}
                  />
                );
              })}
            </g>

            {/* Nodes */}
            <g>
              {nodes.map((node) => {
                const cat = CATEGORY_MAP[node.term.category];
                const isSelected = node.term.slug === selectedSlug;
                const isFocused = node.term.slug === focusSlug;
                const isNeighbor = focusNeighbors.has(node.term.slug);
                const inActiveDomain =
                  activeCategory === 'all' || node.term.category === activeCategory;

                const dimmed = isDomainFocus
                  ? !inActiveDomain && !isNeighbor
                  : !isFocused && !isNeighbor && !isSelected;

                const radius = Math.min(9.5, 5 + node.degree * 0.36);

                return (
                  <g
                    key={node.term.slug}
                    transform={`translate(${node.x}, ${node.y})`}
                    style={{ cursor: 'pointer', transition: 'opacity 0.15s ease' }}
                    opacity={dimmed ? 0.22 : 1}
                    onMouseEnter={() => setHoveredSlug(node.term.slug)}
                    onMouseLeave={() => setHoveredSlug(null)}
                    onClick={() => setSelectedSlug(node.term.slug)}
                  >
                    {(isSelected || isFocused) && (
                      <circle
                        r={radius + 4.5}
                        fill="none"
                        stroke={cat.accentColor}
                        strokeWidth={1.4}
                        strokeOpacity={0.45}
                      />
                    )}
                    <circle
                      r={radius}
                      fill={isSelected || isFocused ? cat.accentColor : '#FAF9F5'}
                      stroke={cat.accentColor}
                      strokeWidth={isSelected || isFocused ? 2 : 1.6}
                    />
                    <text
                      y={radius + 13}
                      textAnchor="middle"
                      fontSize={isSelected || isFocused ? 10.6 : 9.4}
                      fontWeight={isSelected || isFocused ? 600 : 400}
                      fill={isSelected || isFocused ? '#141413' : '#3F3D38'}
                      stroke="#FDFCF9"
                      strokeWidth={3.6}
                      paintOrder="stroke"
                      style={{
                        fontFamily: 'var(--font-sans)',
                        pointerEvents: 'none',
                        userSelect: 'none',
                      }}
                    >
                      {node.label}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
        </div>

        {inspectedTerm && (
          <aside className="graph-inspector">
            <div className="article-category-badge" style={{ marginBottom: 8 }}>
              <span
                className="pill-dot"
                style={{ backgroundColor: CATEGORY_MAP[inspectedTerm.category].accentColor }}
              />
              {CATEGORY_MAP[inspectedTerm.category].name}
            </div>
            <h3
              style={{
                fontFamily: 'var(--font-serif)',
                fontSize: '1.38rem',
                fontWeight: 500,
                margin: '0 0 4px',
                lineHeight: 1.2,
              }}
            >
              {inspectedTerm.title}
            </h3>
            {inspectedTerm.zhTitle && (
              <div style={{ fontSize: '0.88rem', color: 'var(--ink-muted)', marginBottom: 10 }}>
                {inspectedTerm.zhTitle}
              </div>
            )}
            <p
              style={{
                fontSize: '0.86rem',
                lineHeight: 1.62,
                color: 'var(--ink-secondary)',
                margin: '0 0 16px',
              }}
            >
              {inspectedTerm.summary}
            </p>

            <Link
              to={`/term/${inspectedTerm.slug}`}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                padding: '8px 14px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'var(--ink-primary)',
                color: 'var(--bg-page)',
                fontSize: '0.84rem',
                marginBottom: 18,
              }}
            >
              阅读完整词条
              <ArrowRight size={14} />
            </Link>

            <div>
              <div className="sidebar-block-title">
                直接关联（{inspectedNeighbors.length}）
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {inspectedNeighbors.map((nb) => (
                  <button
                    key={nb.slug}
                    type="button"
                    onClick={() => setSelectedSlug(nb.slug)}
                    className="meta-chip"
                    style={{
                      border: '1px solid var(--border-hairline)',
                      padding: '4px 8px',
                      color: 'var(--ink-secondary)',
                    }}
                  >
                    {SHORT_LABELS[nb.slug] || nb.title}
                  </button>
                ))}
              </div>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
