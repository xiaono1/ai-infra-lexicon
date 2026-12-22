import { useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Header, GITHUB_REPO_URL } from './components/Header';
import { SearchModal } from './components/SearchModal';
import { HomePage } from './pages/HomePage';
import { TermPage } from './pages/TermPage';
import { GraphPage } from './pages/GraphPage';
import { AboutPage } from './pages/AboutPage';

export function App() {
  const [searchOpen, setSearchOpen] = useState(false);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const basename = import.meta.env.BASE_URL.replace(/\/$/, '') || '/';

  return (
    <BrowserRouter basename={basename}>
      <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
        <Header onOpenSearch={() => setSearchOpen(true)} />
        <main style={{ flex: 1 }}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/term/:slug" element={<TermPage />} />
            <Route path="/graph" element={<GraphPage />} />
            <Route path="/about" element={<AboutPage />} />
            <Route path="*" element={<HomePage />} />
          </Routes>
        </main>
        <footer className="site-footer">
          <div className="container footer-inner">
            <div>
              <span style={{ fontFamily: 'var(--font-serif)', color: 'var(--ink-primary)' }}>
                AI Infra Lexicon
              </span>{' '}
              · 以第一性原理梳理人工智能基础设施核心概念
            </div>
            <div style={{ display: 'flex', gap: 18 }}>
              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                style={{ textDecoration: 'underline', textUnderlineOffset: 3 }}
              >
                GitHub
              </a>
              <span>Markdown-driven · Deployed on GitHub Pages</span>
            </div>
          </div>
        </footer>
      </div>

      <SearchModal open={searchOpen} onClose={() => setSearchOpen(false)} />
    </BrowserRouter>
  );
}

export default App;
