# AI Infra Lexicon · 人工智能基础设施词典

一本克制、以第一性原理为导向的 AI Infrastructure 精选小维基，参考 [Anthropic Research](https://www.anthropic.com/research) 的暖米白纸感 + 衬线学术排版风格。

**在线访问**：`https://xiaono1.github.io/ai-infra-lexicon/`

## 收录范围（41 个精选核心词条 · 7 大领域）

略去通用入门词与冷门论文代号，聚焦大模型架构协同设计、分布式训练与在线推理系统中真正决定性能上限的高频核心概念：

1. **模型架构与硬件协同**：GQA & MLA、Linear Attention & SSM、Sliding Window & Sparse Attention、RoPE & Context Extension、Mixture of Experts (MoE)、RMSNorm / QK-Norm & SwiGLU、Multi-Token Prediction (MTP)
2. **分布式并行策略**：Tensor Parallelism、Pipeline Parallelism、ZeRO & FSDP、Context Parallelism (Ring Attention / Ulysses)、Expert Parallelism、3D Parallelism
3. **推理引擎与服务调度**：KV Cache、PagedAttention、Continuous Batching、Prefill-Decode Disaggregation、Speculative Decoding、Prefix Caching (RadixAttention)、Chunked Prefill
4. **算子、显存与量化**：FlashAttention、Activation Checkpointing、CUDA Graph、Kernel Fusion、Mixed Precision & FP8、PTQ (AWQ / GPTQ / SmoothQuant)
5. **互联拓扑与集合通信**：NVLink & NVSwitch、RDMA / InfiniBand / RoCEv2、Collective Communication、NCCL、Comm-Comp Overlap、Rail-Optimized & Fat-Tree Topology
6. **集群调度与容错效率**：MFU & HFU、Goodput、Gang Scheduling、Async Checkpointing、Straggler
7. **性能建模与系统瓶颈**：TTFT / TPOT / ITL、Roofline Model、Arithmetic Intensity、KV Cache Offloading

## 主要特性

- **Markdown 驱动**：每个词条是 `content/terms/<slug>.md` 下的独立文件，增删改只需提交 Markdown。
- **维基式双向链接与悬停预览**：支持 `[[slug|展示文本]]` 语法，正文内悬停预览摘要，侧栏自动生成反向引用（Backlinks）。
- **KaTeX 数学公式渲染**：原生支持行内 `$...$` 与块级 `$$...$$` 学术公式。
- **多维浏览与即时搜索**：支持领域目录 / 卡片总览 / A–Z 索引、`⌘K` 全局即时搜索，以及交互式知识关联图谱。

## 本地开发、新增词条与部署

```bash
npm install
npm run dev
```

在 `content/terms/` 下新建 `<slug>.md` 即可自动收录并建立交叉索引。发布到 GitHub Pages 只需运行：

```bash
npm run deploy
```

> 如希望改为推送 `main` 后由 GitHub Actions 自动构建，可先执行 `gh auth refresh -s workflow` 授权 `workflow` 权限，再将 `docs/github-pages-workflow.yml` 移动到 `.github/workflows/deploy.yml` 并在仓库 Settings → Pages 中将构建源切换为 GitHub Actions。
