import { useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { TERM_MAP } from '../data/terms';
import { CATEGORY_MAP } from '../data/categories';

interface WikiLinkProps {
  slug: string;
  children: ReactNode;
}

export function WikiLink({ slug, children }: WikiLinkProps) {
  const [hovered, setHovered] = useState(false);
  const target = TERM_MAP[slug];

  if (!target) {
    return <span>{children}</span>;
  }

  const cat = CATEGORY_MAP[target.category];

  return (
    <span
      className="wiki-link-wrap"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <Link to={`/term/${target.slug}`} className="wiki-link">
        {children}
      </Link>
      {hovered && (
        <span className="wiki-popover" role="tooltip">
          <span className="wiki-popover-cat" style={{ display: 'block' }}>
            {cat.name}
          </span>
          <span className="wiki-popover-title" style={{ display: 'block' }}>
            {target.title}
            {target.zhTitle ? ` · ${target.zhTitle}` : ''}
          </span>
          <span className="wiki-popover-summary" style={{ display: 'block' }}>
            {target.summary}
          </span>
        </span>
      )}
    </span>
  );
}
