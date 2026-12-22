import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { Link, useParams } from 'react-router-dom';
import ReactMarkdown, { defaultUrlTransform } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { ArrowLeft, ExternalLink, Pencil } from 'lucide-react';
import { ALL_TERMS, TERM_MAP, slugifyHeading } from '../data/terms';
import { CATEGORY_MAP } from '../data/categories';
import { WikiLink } from '../components/WikiLink';
import { GITHUB_REPO_URL } from '../components/Header';

function extractText(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(extractText).join('');
  if (node && typeof node === 'object' && 'props' in node) {
    return extractText((node as { props?: { children?: ReactNode } }).props?.children);
  }
  return '';
}

export function TermPage() {
  const { slug } = useParams<{ slug: string }>();
  const term = slug ? TERM_MAP[slug] : undefined;
  const [activeHeading, setActiveHeading] = useState<string>('');

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [slug]);

  useEffect(() => {
    if (!term || term.headings.length === 0) return;
    setActiveHeading(term.headings[0].id);

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          setActiveHeading(visible[0].target.id);
        }
      },
      { rootMargin: '-84px 0px -65% 0px', threshold: 0 }
    );

    const elements = term.headings
      .map((h) => document.getElementById(h.id))
      .filter((el): el is HTMLElement => Boolean(el));

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [term]);

  const { prevTerm, nextTerm, relatedTerms, backlinkTerms } = useMemo(() => {
    if (!term) {
      return { prevTerm: null, nextTerm: null, relatedTerms: [], backlinkTerms: [] };
    }
    const idx = ALL_TERMS.findIndex((t) => t.slug === term.slug);
    const prev = idx > 0 ? ALL_TERMS[idx - 1] : null;
    const next = idx >= 0 && idx < ALL_TERMS.length - 1 ? ALL_TERMS[idx + 1] : null;

    const relSlugs = Array.from(new Set([...term.related, ...term.outlinks]));
    const rel = relSlugs.map((s) => TERM_MAP[s]).filter(Boolean);
    const relSet = new Set(relSlugs);
    const back = term.backlinks
      .filter((s) => !relSet.has(s))
      .map((s) => TERM_MAP[s])
      .filter(Boolean);

    return {
      prevTerm: prev,
      nextTerm: next,
      relatedTerms: rel,
      backlinkTerms: back,
    };
  }, [term]);

  if (!term) {
    return (
      <div className="container" style={{ padding: '80px 28px' }}>
        <h1 className="article-title">未找到该词条</h1>
        <p style={{ color: 'var(--ink-secondary)', marginBottom: 24 }}>
          词条「{slug}」尚未收录或链接已更改。
        </p>
        <Link to="/" className="category-pill active">
          <ArrowLeft size={14} />
          返回词典首页
        </Link>
      </div>
    );
  }

  const category = CATEGORY_MAP[term.category];

  return (
    <div className="container">
      <div className="article-layout">
        <article>
          {/* Breadcrumb */}
          <nav className="breadcrumb" aria-label="面包屑导航">
            <Link to="/">词典索引</Link>
            <span>/</span>
            <span>{category.name}</span>
            <span>/</span>
            <span style={{ color: 'var(--ink-primary)' }}>{term.title}</span>
          </nav>

          {/* Editorial Article Header */}
          <header className="article-header">
            <div className="article-category-badge">
              <span
                className="pill-dot"
                style={{ backgroundColor: category.accentColor }}
              />
              {category.name} · {category.enName}
            </div>
            <h1 className="article-title">{term.title}</h1>
            {term.zhTitle && <div className="article-zh-title">{term.zhTitle}</div>}

            <div className="tldr-box">
              <span className="tldr-label">TL;DR · 核心定义</span>
              {term.summary}
            </div>

            <div className="article-meta-grid">
              {term.aliases.length > 0 && (
                <div>
                  <span className="meta-field-label">别名 / 缩写</span>
                  <div className="meta-field-values">
                    {term.aliases.map((a) => (
                      <span key={a} className="meta-chip">
                        {a}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {term.frameworks.length > 0 && (
                <div>
                  <span className="meta-field-label">代表系统与框架</span>
                  <div className="meta-field-values">
                    {term.frameworks.map((f) => (
                      <span
                        key={f}
                        className="meta-chip"
                        style={{
                          backgroundColor: 'transparent',
                          borderColor: 'var(--border-hairline)',
                        }}
                      >
                        {f}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <span className="meta-field-label">预计阅读</span>
                <div className="meta-field-values" style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}>
                  约 {term.readingMinutes} 分钟
                </div>
              </div>
            </div>
          </header>

          {/* Markdown Prose */}
          <div className="prose">
            <ReactMarkdown
              remarkPlugins={[remarkGfm, remarkMath]}
              rehypePlugins={[rehypeKatex]}
              urlTransform={(url) =>
                url.startsWith('wiki://') ? url : defaultUrlTransform(url)
              }
              components={{
                h2: ({ children }) => {
                  const id = slugifyHeading(extractText(children));
                  return <h2 id={id}>{children}</h2>;
                },
                h3: ({ children }) => {
                  const id = slugifyHeading(extractText(children));
                  return <h3 id={id}>{children}</h3>;
                },
                a: ({ href, children }) => {
                  if (href && href.startsWith('wiki://')) {
                    const targetSlug = href.replace('wiki://', '');
                    return <WikiLink slug={targetSlug}>{children}</WikiLink>;
                  }
                  return (
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="external-link"
                    >
                      {children}
                    </a>
                  );
                },
              }}
            >
              {term.processedBody}
            </ReactMarkdown>
          </div>

          {/* References */}
          {term.references.length > 0 && (
            <section className="references-section" aria-label="延伸阅读">
              <h2 className="references-title">延伸阅读与原始文献</h2>
              <ol className="reference-list">
                {term.references.map((ref, idx) => (
                  <li key={ref.url} className="reference-item">
                    <span className="reference-idx">[{idx + 1}]</span>
                    <div>
                      <a
                        href={ref.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="reference-link"
                      >
                        {ref.title}
                        <ExternalLink
                          size={12}
                          style={{ marginLeft: 5, verticalAlign: '-1px' }}
                        />
                      </a>
                      {ref.note && <span className="reference-note">— {ref.note}</span>}
                    </div>
                  </li>
                ))}
              </ol>
            </section>
          )}

          {/* Previous / Next Navigation */}
          <nav className="article-footer-nav" aria-label="相邻词条">
            {prevTerm ? (
              <Link to={`/term/${prevTerm.slug}`} className="pager-card">
                <span className="pager-label">← 上一条（按字母序）</span>
                <span className="pager-title">{prevTerm.title}</span>
              </Link>
            ) : (
              <div />
            )}
            {nextTerm && (
              <Link to={`/term/${nextTerm.slug}`} className="pager-card next">
                <span className="pager-label">下一条（按字母序） →</span>
                <span className="pager-title">{nextTerm.title}</span>
              </Link>
            )}
          </nav>

          <div className="edit-github-bar">
            <span>词条源码：content/terms/{term.slug}.md</span>
            <a
              href={`${GITHUB_REPO_URL}/edit/main/content/terms/${term.slug}.md`}
              target="_blank"
              rel="noopener noreferrer"
              className="edit-github-link"
            >
              <Pencil size={13} />
              在 GitHub 上编辑此词条
            </a>
          </div>
        </article>

        {/* Right Editorial Sidebar */}
        <aside className="article-sidebar" aria-label="词条导览与关联">
          {term.headings.length > 0 && (
            <div>
              <h3 className="sidebar-block-title">本页目录</h3>
              <ul className="toc-list">
                {term.headings.map((h) => (
                  <li key={h.id} className={`toc-item level-${h.level}`}>
                    <a
                      href={`#${h.id}`}
                      className={activeHeading === h.id ? 'active' : ''}
                    >
                      {h.text}
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {relatedTerms.length > 0 && (
            <div>
              <h3 className="sidebar-block-title">关联词条（{relatedTerms.length}）</h3>
              <div className="sidebar-links">
                {relatedTerms.slice(0, 8).map((rel) => (
                  <Link
                    key={rel.slug}
                    to={`/term/${rel.slug}`}
                    className="sidebar-term-link"
                  >
                    <span className="sidebar-term-title">{rel.title}</span>
                    {rel.zhTitle && (
                      <span className="sidebar-term-zh">{rel.zhTitle}</span>
                    )}
                  </Link>
                ))}
              </div>
            </div>
          )}

          {backlinkTerms.length > 0 && (
            <div>
              <h3 className="sidebar-block-title">反向引用（{backlinkTerms.length}）</h3>
              <div className="sidebar-links">
                {backlinkTerms.slice(0, 6).map((bk) => (
                  <Link
                    key={bk.slug}
                    to={`/term/${bk.slug}`}
                    className="sidebar-term-link"
                  >
                    <span className="sidebar-term-title">{bk.title}</span>
                    {bk.zhTitle && (
                      <span className="sidebar-term-zh">{bk.zhTitle}</span>
                    )}
                  </Link>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
