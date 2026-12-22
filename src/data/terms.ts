import type { CategoryId, HeadingItem, TermEntry, TermReference } from '../types';

const rawModules = import.meta.glob('/content/terms/*.md', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;

interface RawFrontmatter {
  title?: string;
  zhTitle?: string;
  aliases?: string[];
  category?: CategoryId;
  summary?: string;
  frameworks?: string[];
  related?: string[];
  references?: TermReference[];
}

function unquote(val: string): string {
  const trimmed = val.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"')) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'"))
  ) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function parseInlineArray(val: string): string[] {
  const inner = val.trim().slice(1, -1).trim();
  if (!inner) return [];
  const items: string[] = [];
  let current = '';
  let quote: string | null = null;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if ((ch === '"' || ch === "'") && inner[i - 1] !== '\\') {
      if (quote === ch) {
        quote = null;
      } else if (!quote) {
        quote = ch;
      } else {
        current += ch;
      }
    } else if (ch === ',' && !quote) {
      if (current.trim()) items.push(unquote(current));
      current = '';
    } else {
      current += ch;
    }
  }
  if (current.trim()) items.push(unquote(current));
  return items;
}

function parseFrontmatter(raw: string): { data: RawFrontmatter; body: string } {
  const normalized = raw.replace(/\r\n/g, '\n');
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return { data: {}, body: normalized };
  }

  const yamlBlock = match[1];
  const body = match[2].trim();
  const data: RawFrontmatter = {};
  const lines = yamlBlock.split('\n');

  let currentArrayKey: 'aliases' | 'frameworks' | 'related' | null = null;
  let inReferences = false;
  let currentRef: Partial<TermReference> | null = null;
  const refs: TermReference[] = [];

  for (const line of lines) {
    if (!line.trim() || line.trim().startsWith('#')) continue;

    // Reference list item
    if (inReferences) {
      if (/^\s+-\s+/.test(line)) {
        if (currentRef?.title && currentRef?.url) {
          refs.push(currentRef as TermReference);
        }
        currentRef = {};
        const rest = line.replace(/^\s+-\s+/, '');
        const kv = rest.match(/^(\w+):\s*(.*)$/);
        if (kv) {
          (currentRef as Record<string, string>)[kv[1]] = unquote(kv[2]);
        }
        continue;
      } else if (/^\s{2,}\w+:/.test(line) && currentRef) {
        const kv = line.trim().match(/^(\w+):\s*(.*)$/);
        if (kv) {
          (currentRef as Record<string, string>)[kv[1]] = unquote(kv[2]);
        }
        continue;
      } else {
        if (currentRef?.title && currentRef?.url) {
          refs.push(currentRef as TermReference);
        }
        currentRef = null;
        inReferences = false;
      }
    }

    // String list item
    if (currentArrayKey && /^\s+-\s+/.test(line)) {
      const val = unquote(line.replace(/^\s+-\s+/, ''));
      if (!data[currentArrayKey]) data[currentArrayKey] = [];
      data[currentArrayKey]!.push(val);
      continue;
    } else if (!/^\s/.test(line)) {
      currentArrayKey = null;
    }

    const kvMatch = line.match(/^(\w+):\s*(.*)$/);
    if (!kvMatch) continue;
    const key = kvMatch[1];
    const value = kvMatch[2].trim();

    if (key === 'references') {
      inReferences = true;
      continue;
    }

    if (key === 'aliases' || key === 'frameworks' || key === 'related') {
      if (value.startsWith('[') && value.endsWith(']')) {
        data[key] = parseInlineArray(value);
      } else {
        data[key] = [];
        currentArrayKey = key;
      }
      continue;
    }

    if (key === 'title') data.title = unquote(value);
    else if (key === 'zhTitle') data.zhTitle = unquote(value);
    else if (key === 'category') data.category = unquote(value) as CategoryId;
    else if (key === 'summary') data.summary = unquote(value);
  }

  if (currentRef?.title && currentRef?.url) {
    refs.push(currentRef as TermReference);
  }
  if (refs.length > 0) {
    data.references = refs;
  }

  return { data, body };
}

export function slugifyHeading(text: string): string {
  return text
    .toLowerCase()
    .replace(/[`*_~]/g, '')
    .replace(/[^\u4e00-\u9fa5a-z0-9\s-]/g, '')
    .trim()
    .replace(/\s+/g, '-');
}

function extractHeadings(markdown: string): HeadingItem[] {
  const headings: HeadingItem[] = [];
  const lines = markdown.split('\n');
  let inCodeBlock = false;
  for (const line of lines) {
    if (line.trim().startsWith('```')) {
      inCodeBlock = !inCodeBlock;
      continue;
    }
    if (inCodeBlock) continue;
    const m = line.match(/^(#{2,3})\s+(.+)$/);
    if (m) {
      const level = m[1].length;
      const rawText = m[2].replace(/\[\[([^|\]]+)\|([^\]]+)\]\]/g, '$2').replace(/\[\[([^\]]+)\]\]/g, '$1').trim();
      headings.push({
        id: slugifyHeading(rawText),
        text: rawText,
        level,
      });
    }
  }
  return headings;
}

function estimateReadingMinutes(markdown: string): number {
  const cjkChars = (markdown.match(/[\u4e00-\u9fa5]/g) || []).length;
  const latinWords = (markdown.replace(/[\u4e00-\u9fa5]/g, ' ').match(/[A-Za-z0-9]+/g) || []).length;
  const minutes = cjkChars / 360 + latinWords / 200;
  return Math.max(2, Math.round(minutes));
}

function parseTerms(): TermEntry[] {
  const preliminary: TermEntry[] = [];

  for (const [path, raw] of Object.entries(rawModules)) {
    const fileMatch = path.match(/\/([^/]+)\.md$/);
    if (!fileMatch) continue;
    const slug = fileMatch[1];
    const { data, body } = parseFrontmatter(raw);

    const outlinksSet = new Set<string>();
    const processedBody = body.replace(/\[\[([^\]]+)\]\]/g, (_, inner: string) => {
      const parts = inner.split('|');
      const targetSlug = parts[0].trim();
      const label = (parts[1] || parts[0]).trim();
      outlinksSet.add(targetSlug);
      return `[${label}](wiki://${targetSlug})`;
    });

    preliminary.push({
      slug,
      title: data.title || slug,
      zhTitle: data.zhTitle || '',
      aliases: data.aliases || [],
      category: data.category || 'inference',
      summary: data.summary || '',
      frameworks: data.frameworks || [],
      related: data.related || [],
      references: data.references || [],
      body,
      processedBody,
      headings: extractHeadings(body),
      readingMinutes: estimateReadingMinutes(body),
      outlinks: Array.from(outlinksSet),
      backlinks: [],
    });
  }

  const slugSet = new Set(preliminary.map((t) => t.slug));
  const backlinkMap = new Map<string, Set<string>>();

  for (const term of preliminary) {
    // Clean outlinks & related to existing slugs
    term.outlinks = term.outlinks.filter((s) => slugSet.has(s) && s !== term.slug);
    term.related = term.related.filter((s) => slugSet.has(s) && s !== term.slug);

    const allTargets = new Set([...term.outlinks, ...term.related]);
    for (const target of allTargets) {
      if (!backlinkMap.has(target)) backlinkMap.set(target, new Set());
      backlinkMap.get(target)!.add(term.slug);
    }
  }

  for (const term of preliminary) {
    term.backlinks = Array.from(backlinkMap.get(term.slug) || []).sort();
  }

  return preliminary.sort((a, b) => a.title.localeCompare(b.title, 'en', { sensitivity: 'base' }));
}

export const ALL_TERMS: TermEntry[] = parseTerms();

export const TERM_MAP: Record<string, TermEntry> = Object.fromEntries(
  ALL_TERMS.map((t) => [t.slug, t])
);

export function searchTerms(query: string, category?: CategoryId | 'all'): TermEntry[] {
  const q = query.trim().toLowerCase();
  const pool =
    category && category !== 'all'
      ? ALL_TERMS.filter((t) => t.category === category)
      : ALL_TERMS;

  if (!q) return pool;

  const scored = pool
    .map((term) => {
      let score = 0;
      const titleL = term.title.toLowerCase();
      const zhL = term.zhTitle.toLowerCase();
      const aliasesL = term.aliases.map((a) => a.toLowerCase());
      const frameworksL = term.frameworks.map((f) => f.toLowerCase());
      const summaryL = term.summary.toLowerCase();
      const bodyL = term.body.toLowerCase();

      if (titleL === q || aliasesL.includes(q)) score += 120;
      else if (titleL.startsWith(q) || aliasesL.some((a) => a.startsWith(q))) score += 80;
      else if (titleL.includes(q) || zhL.includes(q) || aliasesL.some((a) => a.includes(q))) score += 55;

      if (frameworksL.some((f) => f.includes(q))) score += 30;
      if (summaryL.includes(q)) score += 25;
      if (bodyL.includes(q)) score += 10;

      return { term, score };
    })
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score || a.term.title.localeCompare(b.term.title));

  return scored.map((s) => s.term);
}
