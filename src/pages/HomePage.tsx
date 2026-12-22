import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, BookOpen, LayoutGrid, List, Search, X } from 'lucide-react';
import { ALL_TERMS, searchTerms } from '../data/terms';
import { CATEGORIES, CATEGORY_MAP } from '../data/categories';
import type { CategoryId } from '../types';

type ViewMode = 'domains' | 'cards' | 'az';

const ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

export function HomePage() {
  const [query, setQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState<CategoryId | 'all'>('all');
  const [viewMode, setViewMode] = useState<ViewMode>('domains');

  const filteredTerms = useMemo(
    () => searchTerms(query, selectedCategory),
    [query, selectedCategory]
  );

  const totalLinks = useMemo(
    () => ALL_TERMS.reduce((acc, t) => acc + t.outlinks.length + t.related.length, 0),
    []
  );

  const groupedByDomain = useMemo(() => {
    return CATEGORIES.map((cat) => ({
      category: cat,
      terms: filteredTerms.filter((t) => t.category === cat.id),
    })).filter((g) => g.terms.length > 0);
  }, [filteredTerms]);

  const groupedByAZ = useMemo(() => {
    const map = new Map<string, typeof filteredTerms>();
    for (const term of filteredTerms) {
      const ch = term.title.charAt(0).toUpperCase();
      const key = /[A-Z0-9]/.test(ch) ? ch : '#';
      if (!map.has(key)) map.set(key, []);
      map.get(key)!.push(term);
    }
    return Array.from(map.entries()).sort(([a], [b]) => a.localeCompare(b));
  }, [filteredTerms]);

  const activeLetters = useMemo(
    () => new Set(groupedByAZ.map(([letter]) => letter)),
    [groupedByAZ]
  );

  const effectiveView: ViewMode = query.trim() && viewMode === 'domains' ? 'cards' : viewMode;

  return (
    <div className="container">
      {/* Editorial Hero */}
      <section className="hero-section">
        <div className="hero-eyebrow">
          <span>CURATED REFERENCE · EDITION 2026</span>
        </div>
        <h1 className="hero-title">
          AI Infra 词典
        </h1>
        <p className="hero-subtitle">
          一本面向大模型训练与推理基础设施的精选小维基。略去入门常识与冷门论文代号，系统收录真正决定算力利用率、显存墙、通信拓扑与架构演进的高频核心概念。
        </p>

        <div className="hero-controls">
          <div className="hero-search-wrap">
            <Search size={16} strokeWidth={1.8} className="hero-search-icon" />
            <input
              type="text"
              className="hero-search-input"
              placeholder="筛选术语、缩写或框架（如 MLA、vLLM、NCCL）"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="筛选词条"
            />
            {query && (
              <button
                type="button"
                className="hero-search-clear"
                onClick={() => setQuery('')}
                aria-label="清空筛选"
              >
                <X size={14} />
              </button>
            )}
          </div>

          <div className="hero-stats">
            <span className="hero-stat-item">
              <strong>{ALL_TERMS.length}</strong> 精选词条
            </span>
            <span className="hero-stat-item">
              <strong>{CATEGORIES.length}</strong> 核心领域
            </span>
            <span className="hero-stat-item">
              <strong>{totalLinks}</strong> 交叉引用
            </span>
          </div>
        </div>
      </section>

      {/* Filter Toolbar */}
      <section className="toolbar-section" aria-label="领域筛选与视图切换">
        <div className="category-pills">
          <button
            type="button"
            className={`category-pill ${selectedCategory === 'all' ? 'active' : ''}`}
            onClick={() => setSelectedCategory('all')}
          >
            全部
            <span className="pill-count">{ALL_TERMS.length}</span>
          </button>
          {CATEGORIES.map((cat) => {
            const count = ALL_TERMS.filter((t) => t.category === cat.id).length;
            return (
              <button
                key={cat.id}
                type="button"
                className={`category-pill ${selectedCategory === cat.id ? 'active' : ''}`}
                onClick={() => setSelectedCategory(cat.id)}
              >
                <span
                  className="pill-dot"
                  style={{
                    backgroundColor:
                      selectedCategory === cat.id ? '#FAF9F5' : cat.accentColor,
                  }}
                />
                {cat.shortName}
                <span className="pill-count">{count}</span>
              </button>
            );
          })}
        </div>

        <div className="view-switcher" role="tablist" aria-label="索引视图">
          <button
            type="button"
            role="tab"
            aria-selected={effectiveView === 'domains'}
            className={`view-btn ${effectiveView === 'domains' ? 'active' : ''}`}
            onClick={() => setViewMode('domains')}
          >
            <BookOpen size={13} />
            领域目录
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={effectiveView === 'cards'}
            className={`view-btn ${effectiveView === 'cards' ? 'active' : ''}`}
            onClick={() => setViewMode('cards')}
          >
            <LayoutGrid size={13} />
            卡片总览
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={effectiveView === 'az'}
            className={`view-btn ${effectiveView === 'az' ? 'active' : ''}`}
            onClick={() => setViewMode('az')}
          >
            <List size={13} />
            A–Z
          </button>
        </div>
      </section>

      {/* Content Listing */}
      {filteredTerms.length === 0 ? (
        <div className="empty-state">
          <p style={{ fontSize: '1rem', marginBottom: 8 }}>
            没有找到与「{query}」匹配的词条
          </p>
          <button
            type="button"
            className="category-pill"
            onClick={() => {
              setQuery('');
              setSelectedCategory('all');
            }}
          >
            重置筛选条件
          </button>
        </div>
      ) : effectiveView === 'domains' ? (
        <div style={{ paddingBottom: 48 }}>
          {groupedByDomain.map(({ category, terms }) => (
            <section key={category.id} className="domain-group">
              <div className="domain-header">
                <div className="domain-meta">
                  <div className="domain-eyebrow">
                    <span
                      className="pill-dot"
                      style={{ backgroundColor: category.accentColor }}
                    />
                    {category.enName}
                  </div>
                  <h2 className="domain-title">{category.name}</h2>
                  <p className="domain-desc">{category.description}</p>
                </div>

                <div className="term-list">
                  {terms.map((term) => (
                    <Link
                      key={term.slug}
                      to={`/term/${term.slug}`}
                      className="term-row"
                    >
                      <div>
                        <div className="term-row-head">
                          <span className="term-row-title">{term.title}</span>
                          {term.zhTitle && (
                            <span className="term-row-zh">{term.zhTitle}</span>
                          )}
                        </div>
                        <p className="term-row-summary">{term.summary}</p>
                        <div className="term-row-tags">
                          {term.aliases.slice(0, 3).map((alias) => (
                            <span key={alias} className="meta-chip">
                              {alias}
                            </span>
                          ))}
                          {term.frameworks.slice(0, 3).map((fw) => (
                            <span
                              key={fw}
                              className="meta-chip"
                              style={{
                                backgroundColor: 'transparent',
                                borderColor: 'var(--border-hairline)',
                              }}
                            >
                              {fw}
                            </span>
                          ))}
                        </div>
                      </div>
                      <span className="term-row-arrow" aria-hidden="true">
                        <ArrowRight size={17} strokeWidth={1.6} />
                      </span>
                    </Link>
                  ))}
                </div>
              </div>
            </section>
          ))}
        </div>
      ) : effectiveView === 'cards' ? (
        <div className="flat-list-grid">
          {filteredTerms.map((term) => {
            const cat = CATEGORY_MAP[term.category];
            return (
              <Link
                key={term.slug}
                to={`/term/${term.slug}`}
                className="term-card"
              >
                <div>
                  <div className="term-card-cat">
                    <span
                      className="pill-dot"
                      style={{ backgroundColor: cat.accentColor }}
                    />
                    {cat.name}
                  </div>
                  <h3 className="term-card-title">{term.title}</h3>
                  {term.zhTitle && (
                    <div className="term-card-zh">{term.zhTitle}</div>
                  )}
                  <p className="term-card-summary">{term.summary}</p>
                </div>
                <div className="term-row-tags">
                  {term.aliases.slice(0, 2).map((alias) => (
                    <span key={alias} className="meta-chip">
                      {alias}
                    </span>
                  ))}
                  {term.frameworks.slice(0, 2).map((fw) => (
                    <span
                      key={fw}
                      className="meta-chip"
                      style={{
                        backgroundColor: 'transparent',
                        borderColor: 'var(--border-hairline)',
                      }}
                    >
                      {fw}
                    </span>
                  ))}
                </div>
              </Link>
            );
          })}
        </div>
      ) : (
        <div style={{ paddingBottom: 48 }}>
          <div className="az-bar">
            {ALPHABET.filter((l) => l === '3' || /[A-Z]/.test(l)).map((letter) => {
              const hasItems = activeLetters.has(letter);
              return (
                <button
                  key={letter}
                  type="button"
                  className="az-letter-btn"
                  disabled={!hasItems}
                  onClick={() => {
                    const el = document.getElementById(`az-${letter}`);
                    el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                  }}
                >
                  {letter}
                </button>
              );
            })}
          </div>

          {groupedByAZ.map(([letter, terms]) => (
            <div key={letter} id={`az-${letter}`} className="az-group" style={{ scrollMarginTop: 88 }}>
              <h2 className="az-heading">{letter}</h2>
              <div className="term-list">
                {terms.map((term) => (
                  <Link
                    key={term.slug}
                    to={`/term/${term.slug}`}
                    className="term-row"
                  >
                    <div>
                      <div className="term-row-head">
                        <span className="term-row-title">{term.title}</span>
                        {term.zhTitle && (
                          <span className="term-row-zh">{term.zhTitle}</span>
                        )}
                      </div>
                      <p className="term-row-summary" style={{ marginBottom: 0 }}>
                        {term.summary}
                      </p>
                    </div>
                    <span className="term-row-arrow" aria-hidden="true">
                      <ArrowRight size={17} strokeWidth={1.6} />
                    </span>
                  </Link>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
