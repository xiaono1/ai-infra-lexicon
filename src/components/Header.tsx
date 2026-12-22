import { Link, useLocation } from 'react-router-dom';
import { Search, Github } from 'lucide-react';

interface HeaderProps {
  onOpenSearch: () => void;
}

export const GITHUB_REPO_URL = 'https://github.com/xiaono1/ai-infra-lexicon';

export function Header({ onOpenSearch }: HeaderProps) {
  const { pathname } = useLocation();
  const isHome = pathname === '/' || pathname.startsWith('/term/');
  const isGraph = pathname === '/graph';
  const isAbout = pathname === '/about';

  return (
    <header className="site-header">
      <div className="container header-inner">
        <Link to="/" className="brand-link" aria-label="AI Infra Lexicon 首页">
          <span className="brand-mark">
            <span className="brand-dot" aria-hidden="true" />
            AI Infra Lexicon
          </span>
          <span className="brand-sub">人工智能基础设施词典</span>
        </Link>

        <nav className="header-nav" aria-label="主导航">
          <Link to="/" className={`nav-link ${isHome ? 'active' : ''}`}>
            词典索引
          </Link>
          <Link to="/graph" className={`nav-link ${isGraph ? 'active' : ''}`}>
            知识图谱
          </Link>
          <Link to="/about" className={`nav-link ${isAbout ? 'active' : ''}`}>
            关于与收录标准
          </Link>
        </nav>

        <div className="header-actions">
          <button
            type="button"
            className="search-trigger"
            onClick={onOpenSearch}
            aria-label="搜索词条"
          >
            <Search size={14} strokeWidth={1.8} />
            <span>搜索词条</span>
            <kbd className="kbd-badge">⌘K</kbd>
          </button>
          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="icon-link"
            title="GitHub Repository"
            aria-label="GitHub 仓库"
          >
            <Github size={17} strokeWidth={1.8} />
          </a>
        </div>
      </div>
    </header>
  );
}
