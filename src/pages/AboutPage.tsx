import { Link } from 'react-router-dom';
import { ALL_TERMS } from '../data/terms';
import { CATEGORIES } from '../data/categories';

export function AboutPage() {
  return (
    <div className="container">
      <div className="about-wrapper">
        <div className="hero-eyebrow">EDITORIAL NOTE</div>
        <h1 className="article-title" style={{ marginBottom: 20 }}>
          关于 AI Infra Lexicon
        </h1>

        <div className="prose">
          <p>
            <strong>AI Infra Lexicon（人工智能基础设施词典）</strong> 是一本克制、以第一性原理为导向的小型维基百科，目前收录{' '}
            <strong>{ALL_TERMS.length}</strong> 个跨越 <strong>{CATEGORIES.length}</strong>{' '}
            大领域的核心词条。
          </p>

          <h2>收录标准：不偏门，也不流于基础</h2>
          <ul>
            <li>
              <strong>不收过于基础的通用词</strong>：跳过 GPU、CUDA、Docker、HTTP、Transformer 基础定义等随手可查的入门术语。
            </li>
            <li>
              <strong>不收过于冷门的单篇论文代号</strong>：仅收录已经在主流训练/推理引擎（如 Megatron-LM、DeepSpeed、PyTorch FSDP、vLLM、SGLang、TensorRT-LLM）或前沿架构演进中形成行业共识的概念。
            </li>
            <li>
              <strong>强调架构与硬件的协同视角</strong>：现代大模型架构（如 GQA/MLA、线性注意力/SSM、稀疏注意力、MoE、MTP）与底层系统深度耦合，因此本词典将模型架构与并行、推理、算子、网络、集群放进同一张知识网络中交叉阐释。
            </li>
          </ul>

          <h2>如何新增或维护词条</h2>
          <p>
            所有词条均以纯 Markdown 文件存放在仓库的 <code>content/terms/</code>{' '}
            目录下。新增词条只需创建一个 <code>&lt;slug&gt;.md</code> 文件并填写 YAML
            Frontmatter，正文内可使用标准 LaTeX 公式（<code>$...$</code> / <code>$$...$$</code>）与维基双链语法（<code>[[kv-cache|KV Cache]]</code>），推送至 GitHub
            后将自动构建并发布到 GitHub Pages。
          </p>

          <pre>
            <code>{`---
title: PagedAttention
zhTitle: 分页注意力
aliases: ["vLLM Paging"]
category: inference
summary: 借鉴操作系统虚拟内存分页思想，将 KV Cache 切分为非连续物理块以消除显存碎片。
frameworks: ["vLLM", "TensorRT-LLM", "SGLang"]
related: ["kv-cache", "continuous-batching", "prefix-caching"]
references:
  - title: "Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP 2023)"
    url: "https://arxiv.org/abs/2309.06180"
---

## 为什么需要它
...`}</code>
          </pre>

          <p style={{ marginTop: 32 }}>
            <Link to="/" className="wiki-link">
              ← 返回词典首页浏览全部词条
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
