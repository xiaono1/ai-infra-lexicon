import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Search, X } from 'lucide-react';
import { searchTerms } from '../data/terms';
import { CATEGORY_MAP } from '../data/categories';

interface SearchModalProps {
  open: boolean;
  onClose: () => void;
}

export function SearchModal({ open, onClose }: SearchModalProps) {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  const results = useMemo(() => searchTerms(query).slice(0, 14), [query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setSelectedIndex((i) => Math.min(i + 1, Math.max(0, results.length - 1)));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setSelectedIndex((i) => Math.max(i - 1, 0));
      } else if (e.key === 'Enter' && results[selectedIndex]) {
        e.preventDefault();
        navigate(`/term/${results[selectedIndex].slug}`);
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, results, selectedIndex, navigate, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="搜索词条"
      onClick={onClose}
    >
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-search-bar">
          <Search size={17} strokeWidth={1.8} color="var(--ink-muted)" />
          <input
            ref={inputRef}
            type="text"
            className="modal-search-input"
            placeholder="输入术语、缩写、中文名或框架（如 GQA、KV Cache、NCCL、vLLM）..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <button
            type="button"
            onClick={onClose}
            style={{
              border: 'none',
              background: 'transparent',
              color: 'var(--ink-muted)',
              display: 'flex',
              padding: 4,
            }}
            aria-label="关闭搜索"
          >
            <X size={16} />
          </button>
        </div>

        <div className="modal-results">
          {results.length === 0 ? (
            <div className="empty-state" style={{ padding: '40px 16px' }}>
              未找到匹配「{query}」的词条
            </div>
          ) : (
            results.map((term, idx) => {
              const cat = CATEGORY_MAP[term.category];
              return (
                <button
                  key={term.slug}
                  type="button"
                  className={`modal-result-item ${idx === selectedIndex ? 'selected' : ''}`}
                  onMouseEnter={() => setSelectedIndex(idx)}
                  onClick={() => {
                    navigate(`/term/${term.slug}`);
                    onClose();
                  }}
                >
                  <div className="modal-result-top">
                    <div>
                      <span className="modal-result-title">{term.title}</span>
                      {term.zhTitle && <span className="modal-result-zh">{term.zhTitle}</span>}
                    </div>
                    <span className="modal-result-cat">{cat.shortName}</span>
                  </div>
                  <div className="modal-result-summary">{term.summary}</div>
                </button>
              );
            })
          )}
        </div>

        <div className="modal-footer">
          <span>↑↓ 选择 · Enter 打开 · Esc 关闭</span>
          <span>共 {results.length} 条结果</span>
        </div>
      </div>
    </div>
  );
}
