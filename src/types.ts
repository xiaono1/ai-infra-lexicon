export type CategoryId =
  | 'architecture'
  | 'parallelism'
  | 'inference'
  | 'kernels-memory'
  | 'networking-comm'
  | 'cluster-ops'
  | 'metrics-bottlenecks';

export interface CategoryMeta {
  id: CategoryId;
  name: string;
  enName: string;
  shortName: string;
  description: string;
  accentColor: string;
}

export interface TermReference {
  title: string;
  url: string;
  note?: string;
}

export interface HeadingItem {
  id: string;
  text: string;
  level: number;
}

export interface TermEntry {
  slug: string;
  title: string;
  zhTitle: string;
  aliases: string[];
  category: CategoryId;
  summary: string;
  frameworks: string[];
  related: string[];
  references: TermReference[];
  body: string;
  processedBody: string;
  headings: HeadingItem[];
  readingMinutes: number;
  outlinks: string[];
  backlinks: string[];
}
