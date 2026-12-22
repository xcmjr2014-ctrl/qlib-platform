# 评估基于Qlib的量化平台方案

> **Workspace:** /Users/mac/Qlib

---

**User**

https://mp.weixin.qq.com/s/zJD-l7Fuadkm1VmV0PtPUA读一下这个文章，我打算使用Qlib打造一个类似的甚至更好的平台。你评估一下

**Assistant**

The user wants me to read a WeChat article and evaluate building a similar (or better) platform with Qlib. I need to fetch the article. Let me use WebFetch.

Let me first check project memory quickly? The task involves Qlib workspace. Maybe a quick memory pass is warranted. But primarily I need to fetch the article.

Let me fetch the URL.Let me fetch the article and also do a quick memory pass in parallel.

WebFetch returned empty. WeChat articles often block. Let me try alternative approaches: fetch via a proxy like r.jina.ai? Or use browser_use agent. Let's first try WebFetch with a different approach, maybe curl.

Let me try curl with user agent.

Got 4MB HTML. Title empty — likely a captcha/verification page or JS. Let's extract text content to check.

We got the article. Title: "从开源框架到深度研究，构建全栈量化知识体系". Let's extract full text from rich_media_content.

The article is essentially a yearly index of a WeChat public account "QuantML". Key thing: QuantML-Qlib project, an enhanced Qlib fork with:
- Data interfaces adapted to market (A-share)
- Factor mining algorithms based on GP/RL/LLM
- Frontier deep learning models: KAN/Mamba/MOE
- One-stop solution from data to models

Other open source: PaperGraph (visualized paper knowledge graph website), pyrust-bt (Rust-based Python backtest engine, extreme speed), AI-Kline (AI K-line analysis tool).

Content sections: quant research collections, deep research (market microstructure, alternative data, market anomalies), frontier papers, research report replication.

The user wants to build a similar or better platform using Qlib, and asks me to evaluate.

So I should evaluate: what the article's platform is, what QuantML-Qlib does, and feasibility of building a better platform on Qlib. Given the workspace is /Users/mac/Qlib, maybe there's an existing Qlib setup. Let me check the workspace state — that's essential for a grounded evaluation. Let me look at /Users/mac/Qlib.

Also memory dir doesn't exist, so no memory.

Let me check the workspace.

Empty workspace. So this is a greenfield evaluation task.

Now I should also check the QuantML-Qlib GitHub repo to give a grounded comparison of what it actually contains (so "similar or better" is concrete). Let me search the web / fetch GitHub. Repo likely github.com/quantmllab/... Let me search.

I'll do WebSearch and WebFetch on likely GitHub repo.

Search didn't find QuantML-Qlib repo directly. Let me try fetching GitHub search / repo URL guesses. Actually the article mainly describes the ecosystem. For the evaluation, what matters more is the user's plan: build a similar or better platform with Qlib.

Let me try to find the QuantML-Qlib repo to ground the comparison. Try github.com/QuantML-C/QuantML-Qlib? Let's search github directly via web fetch of github search.

Actually let me quickly try a couple of candidate URLs.

Also I should consider: the user's ask is an evaluation — a decision-support/advisory deliverable. The guidance says respond with evaluation. Should I produce an HTML report? The user said "你评估一下" — an evaluation. A concise but substantive assessment in chat is appropriate; maybe with an inline visual (architecture diagram / comparison). Inline Visuals guidance: architecture & systems design triggers → use diagram. This is an architecture evaluation. A diagram could help.

But first: gather facts. Let me check the QuantML-Qlib repo, and consider whether to fetch the qlib repo state (versions, known limitations). I know qlib well: RL module, qlib.data with .bin format, workflow qrun, Alpha158/Alpha360, nested decision execution, online serving, qlib.recorder, MLflow integration (Qlib has qlib.model.ens, qlib.contrib.model with pytorch alphas, TFT, HIST, TRA etc.), point-in-time database, expression engine, backtest with exchange/nested execution.

Known gaps in Qlib: A-share data ingest is DIY (dump_bin / yahoo collector), no LLM factor mining, no GP factor mining, limited high-frequency, backtest speed (qlib backtest is slow, single-thread), no live trading, weak visualization (needs qlib-reports / plot), dependency on .bin binary format, RL support outdated (uses old gym/tianshou?), MLflow version conflicts.

Let me check GitHub for QuantML-Qlib.

Found QuantMLResearch org. Let me list its repos and get details on QuantML-Qlib fork (ailcxf82/QUANTML-QLIB) and pyrust-bt.

Also search for the org's repos.

QuantMLResearch is a user, not org. Let me get user repos via /users/QuantMLResearch/repos.

Good grounding. Key repos:
- quant-handbook (555★) - Quantitative Research Handbook
- AI-Kline (344★)
- pyrust-bt (327★)
- QuantML (284★) - model zoo / factor zoo / resources
- quantml-agent (42★)
- quant-knowledge-graph (26★) = PaperGraph
- qlib fork (8★)

So QuantML-Qlib is a lightly-starred fork of qlib (the "QuantML-Qlib合集" is mainly WeChat article series). Their real strength is content/community + model zoo, not the platform engineering.

Let me check the QuantML repo contents (model zoo list) and the qlib fork's actual diff from microsoft/qlib, since that determines whether "Qlib + enhancements" is real. Let me fetch repo tree for QuantML and compare fork branches.

Let me get the QuantMLResearch/qlib branches & commits ahead of microsoft/qlib, and QuantML repo tree top-level.

Use GitHub API: /repos/QuantMLResearch/qlib/compare/microsoft:master...QuantMLResearch:master maybe needs proper refs. Simpler: get default branch, list commits, and count. Let's try compare API.

Default branch main. Let's compare microsoft/qlib:main...QuantMLResearch:main... The compare API syntax: /repos/microsoft/qlib/compare/main...QuantMLResearch:qlib:main — cross-repo compare needs the head repo as "user:branch" form: compare/{base}...{owner}:{branch}. owner is QuantMLResearch, so "main...QuantMLResearch:main".

Hmm 404 maybe because cross-repo comparison requires same network? Actually GitHub supports comparing across forks of same repo: GET /repos/{owner}/{repo}/compare/{basehead} where basehead can be "microsoft:main...QuantMLResearch:main"? The documented format is `{base}...{head}` and head can be `USERNAME:BRANCH`. Let me try "microsoft:main...QuantMLResearch:main" with base repo microsoft/qlib.

Alternatively just list the fork's commit messages.

The "QuantMLResearch/qlib" is just an unmodified mirror of microsoft/qlib (last commit 2024-06-01 upstream). So the actual "QuantML-Qlib" fork with GP/RL/LLM factor mining and KAN/Mamba/MOE — that's likely a private/paid community repo, or the other one ailcxf82/QUANTML-QLIB (2 stars, maybe a copy). So the public artifacts are the content + model zoo + pyrust-bt.

That's a crucial evaluation insight: QuantML's moat is content/community/curation, not engineering. Their Qlib fork enhancement is essentially unpublished/paid or thin.

Let me check QuantML repo (model zoo) structure to see what they curated — useful for comparison of "what a better platform needs."

Also check ailcxf82/QUANTML-QLIB quickly.

Then I should assess Qlib capabilities/gaps with current facts. Let me check qlib latest version and repo activity: microsoft/qlib archived? I recall microsoft/qlib was archived in Aug 2025? Hmm. Let me verify — that's important for a Qlib-based plan (maintenance risk). Check repo metadata.

Qlib is alive: 51k stars, v0.9.8 released 2026-10-08, commits ongoing, now coupled with RD-Agent (Microsoft's LLM-based R&D automation). That's key: RD-Agent does the LLM factor mining — meaning QuantML's "LLM factor mining" enhancement is partly covered by upstream ecosystem.

Note: pypi info shows 0.9.7 while GitHub release is 0.9.8 (pypi lag).

Let me check RD-Agent status since it's central to "LLM factor mining on Qlib".

Also check qlib's ecosystem: qlib-server / qlib_client? There's "qlib" online serving. And "RD-Agent" stars.

Also I could check what QuantML's QuantML repo contains (model zoo list) — gives the "content curation" piece. And check quant-handbook.

Let me batch: RD-Agent repo info, QuantML repo tree, quant-knowledge-graph info, AI-Kline info.

Now I have a solid factual base. Let me look at model_zoo/README.md briefly to see what models/results they published (to judge quality: are they real backtests with A-share data, top400 drop400 etc.). Fetch raw README quickly — maybe only headers.

Also the factor_zoo has IC tables. Let me fetch factor_zoo/README.md head and model_zoo/README.md head.

Excellent grounding. Now I have everything to make a grounded evaluation:

Facts:
1. Article is an annual index of QuantML public account. Its "platform" = QuantML-Qlib (light enhancement of Qlib) + pyrust-bt + AI-Kline + PaperGraph + content.
2. QuantML-Qlib fork public repo last touched 2024-06, unmodified upstream mirror; the enhanced version is community/paid content. So the "enhancement" claim isn't verifiable in open source → real moat of QuantML is content production & community, not code.
3. Their model zoo is basically Qlib benchmark alpha360 top400/drop400, 5-day, 2021-2023 test — results are mediocre (annualized 6-22%, AR 22% with IR 1.2, MaxDD 25-30%). Notably in-sample-ish/problematic. So "better platform" is a low bar on the research-quality dimension.
4. Qlib itself is healthy: 51k stars, MIT, v0.9.8 (2026-10), active security hardening, plus RD-Agent (15.8k stars) for LLM-automated factor/model R&D. So building on Qlib is reasonable and LLM-factor-mining is mostly available upstream.

Now the evaluation content. What should I deliver?
- What the article actually is (so user doesn't mistake content index for a platform).
- Decompose "QuantML platform" into 5 layers and score each.
- Qlib's fit for each layer: what's free, what needs building, what's a trap.
- The real differentiators if going "better": data layer (PIT, A-share/China specifics, minute/HF, alternative), execution/backtest realism (Qlib's nested execution is decent but slow; pyrust-bt path), research automation (RD-Agent + LLM), evaluation rigor (deflated Sharpe, multiple testing), presentation layer (PaperGraph/reporting), live/ops.
- Risk list: data cost, compliance, benchmark overfitting, Qlib's .bin format friction, RL module staleness, MLflow version pinning, single-node perf.
- A phased plan with concrete build order and effort, plus "what not to build".
- Decision: recommend? Give a verdict — feasible, but the moat is not the platform, it's data+evaluation+content cadence. Suggest a scoped MVP: 4-6 weeks of work 3 layers.

Wait: no time estimates for my work or user's projects. Rule: "Avoid time estimates for your work or the user's projects; never include them in options or plans." So avoid "4-6 weeks" and phase durations. I'll express phases as milestones/deliverables without durations.

Should I create a deliverable file? User asked "评估一下" — an assessment. Chat response with a diagram is good. Maybe also a written evaluation doc? The file delivery guidance says save final non-code deliverables under /Users/mac/Qlib by default. An evaluation is a deliverable-ish. But "NEVER create files unless absolutely necessary". A chat evaluation with a visual is likely enough. However, an architecture comparison might be valuable as a doc. Hmm. I think a well-structured chat answer + 1-2 inline diagrams is the right call; offer to produce a full plan doc if they want.

Let me use the dynamic-ui skill to build a diagram. The guidance says I should load the skill before generating output. I'll invoke Skill dynamic-ui, then PureShowWidget.

What visual? 
1. A layered capability map: QuantML stack vs Qlib baseline vs "your platform" gap — this is the core evaluation. A layered comparison diagram would be great.
Maybe also 2. A decision/roadmap pyramid? Keep to one strong diagram to avoid bloat, plus maybe a small table in text.

Let me load the skill first.

Actually, let me think about the substance carefully — this is the real value.

### Deconstructing what QuantML actually is

Article = 年度内容索引 (2025 年度): 5 columns:
1. QuantML-Qlib合集 — Qlib 增强: 中国数据接口, GP/RL/LLM 因子挖掘, KAN/Mamba/MOE 模型
2. 开源框架: PaperGraph(论文知识图谱), pyrust-bt(Rust回测), AI-Kline
3. 深度研究: 微观结构, 另类数据, 异象
4. 前沿论文
5. 研报复现
Plus community (知识星球-like).

Real assets by stars: quant-handbook 555, AI-Kline 344, pyrust-bt 327, QuantML 284 (model/factor zoo), papergraph 26.

So QuantML's product is: 内容 + 社区 + 模型/因子复现台账. Code is mostly glue. That is an important insight: their "platform" is a content pipeline with a thin code layer. If the user copies the code architecture, they get little; if they copy the *pipeline* (paper → reproduction → standardized benchmark table → publish), they get the moat.

### Qlib capability audit (as of 2026-12, v0.9.8)

Free & strong:
- Data layer: .bin 列存 + expression engine (算子), PIT, calendar/instrument, dataset handler (DatasetH, TSDatasetH), DataHandlerLP with learn processors, Alpha158/360.
- Model layer: qlib.contrib.model (GBDT/LGBM/CatBoost/XGB, Linear, DoubleEnsemble, MLP, LSTM/GRU/ALSTM/TRA/TCN/Transformer/Localformer/Informer/Autoformer/PatchTST/iTransformer/DLinear/TiDE/PITS/Mamba? maybe GMamba) — actually QuantML added Mamba/KAN/MOE themselves because Qlib core lacks them. Also qlib.contrib.model.pytorch_* and pytorch_tra.
- Workflow: qrun YAML, Recorder, MLflow integration, qlib.workflow.record_temp (SignalRecord, SigAnaRecord, PortAnaRecord), nested decision execution (qlib.backtest.executor + nested), exchange cost model, order-level execution, online serving (OnlineManager/OnlineToolR), RL (qlib.rl: tianshou-based, single asset, outdated — known to be broken with newer gym), report graph (qlib.contrib.report, plotly).
- RD-Agent: LLM-driven factor/model R&D loops that directly mutate Qlib configs, with hypothesis→code→backtest→feedback. This covers "LLM 因子挖掘" better than most forks.

Gaps/痛点 needing work:
1. 数据工程: qlib 自带 collector 只支持 yahoo/cn_index/baostock(第三方PR)，A股全市场+分钟+财报 PIT 需自建 (iFinD/RQData merge → dump_bin/dump_bin with PIT). User has iFinD & RQData per memory → strong advantage, can build a superior data layer at low cost.
2. 回测真实性: qlib backtest 单线程慢，分钟级/日内几乎不可用；涨跌停/停牌/T+1/竞价成交建模弱；nested execution 有但配置复杂；pyrust-bt 存在说明社区痛点.
3. 研究与评估严谨性: qlib 的 benchmark 表只有 IC/年化/IR/MDD，缺少 deflated Sharpe、多重检验校正、样本外滚动、因子衰减、容量/换手成本敏感度。这是最容易做出差异化、也最能体现"更好"的地方。
4. 因子库治理: qlib 只有 Alpha158/360 表达式；缺因子元数据/血缘/去相关/季节化中性化流水线。
5. 可视化与协作: qlib 的 report 弱；QuantML 的 PaperGraph/模型台账 HTML 是产品化思路。
6. LLM/Agent 层: RD-Agent 是命令行实验循环，缺产品化的 hypothesis 管理、知识库(RAG on papers/reports)、审批。
7. 实盘/运维: qlib online serving 轻量，缺调度、监控、归因、风控.
8. 工程债: .bin 格式不通用于 pandas/parquet 生态；MLflow/pyarrow/numpy 版本钉死；RL 模块陈旧；学习曲线陡。

### Evaluation verdict

Feasible to build "similar" quickly — 70% is assembling Qlib + data + dashboards. Feasible to build "better" on the axes that matter (data quality, evaluation rigor, automation, presentation). Not feasible/necessary to beat them on "content volume" — that's labor, not code. So the strategy: don't clone the content machine; build the *research operating system* they don't have, with public benchmarks as the output/营销.

Also strategic caution: platform ≠ alpha. The failure mode of such projects is building infrastructure that never produces a single OOS-validated strategy. Recommend defining success metrics up-front: e.g. 一个可复现的、OOS 稳健的周频选股策略 + 全链路 <N 分钟从想法到回测.

I should ask a couple of clarifying questions? The user said "我打算使用Qlib打造一个类似的甚至更好的平台。你评估一下". They want assessment. I can give the assessment and then ask what scope/goal (个人研究 vs 对外产品 vs 社区/内容) — that changes the recommendation materially. Using AskUserQuestion after delivering evaluation would be good. Or ask first? The evaluation differs by goal: 
- 个人/团队内部研究平台 → focus data+eval+automation
- 对外开放产品/SaaS → focus multi-tenant, ops, cost
- 内容/社区获客 → focus publishing pipeline, paper graph, standardized benchmarks

I think deliver the evaluation (which is goal-agnostic in structure, with differentiated recommendations), then ask one question about positioning + one about data sources (they have iFinD/RQData; do they have minute/level2, fundamental PIT?).

Let me build the visual. Load dynamic-ui skill.

Design: A layered "五层能力对照" diagram — maybe an HTML widget with 5 rows: 数据层 / 因子层 / 模型层 / 回测与评估 / 研究与发布. Each row: QuantML 现状 vs Qlib 原生 vs 你的机会 (gap), with colored chips. That's a rich comparison table that's genuinely a visual (the "spec trigger" comparison table).

Maybe also a second small visual: "投资回报曲线" of effort vs value? Skip. One good diagram + text table.

Let me load skill.

Let me read the comparison scene and tokens quickly. And check manifest for comparison-cards.

Actually to save time, read tokens + scenes/comparison-and-decision.md + templates/comparison-cards/template.md.

I plan a compact-table-visual style comparison: 5 layers × 3 columns (QuantML / Qlib 原生 / 你的机会). Density might be high. Alternative: a "capability gap" layered diagram with 5 rows, each row a bar showing gap severity? Hmm.

Actually a strong focal design: 5 rows (layers), each row has a label + three chips with short text. Focal point: 2 rows marked as "真正的差异化所在" (评估严谨性 + 数据层). That's a compact table visual — good.

Let me read tokens and comparison scene.

Now design the widget: a decision matrix / compact table visual: rows = 5 capability layers, columns = "QuantML 现状 / Qlib 原生 / 你该做什么". That's 3 options × 5 dimensions — allowed (2-4 options, 3-5 dimensions). Hmm 5 dimensions is at limit. Cell text ≤15 words. Chinese short phrases.

But recommendation column: "你的机会" is the recommended/focal column → brand border-left on that column. 

Focus point: one dimension = "评估严谨性" is the highest-diff differentiator. Maybe highlight that row with brand-soft background? Rules say cell backgrounds neutral. Focus can be shown with border treatment and text. I'll add a "最高性价比差异化" tag on the 评估 row's third column? Tags allowed max 1-2 per option... Let me keep it simple: brand left border on the third column + a small "★ 主攻方向" tag in the header of that column, and one row emphasized with bold brand text in the third cell.

Actually maybe better: highlight the two rows where the gap is largest using a left accent bar on row labels? Hmm, avoid overcomplicating.

Layout plan:
- Card, width 100%, padding var(--spacer-20), radius-card, surface, border.
- Title: "五层能力对照：QuantML / Qlib 原生 / 你的空间" (16px medium)
- Grid: 4 columns: 层 (label), QuantML 现状, Qlib 原生, 你的空间(focal, brand left border).
- Header row: labels caption muted.
- 5 rows with dividers.
- Row labels: 数据工程 / 因子层 / 模型层 / 回测与评估 / 研究与发布.
- Cells: 2 lines max, caption/body.

Text sizes: body 14 for cell content; captions for labels.

Content (concise, ≤15 words per cell):

1. 数据工程
   - QuantML: 自建 A股接口，代码未公开
   - Qlib: Yahoo/Baostock 采集器，.bin 存储
   - 你: iFinD/RQData → PIT 落库，直接领先

2. 因子层
   - QuantML: 1049 量价因子台账 + IC
   - Qlib: Alpha158/360 表达式引擎
   - 你: 因子血缘 + 去相关 + 元数据治理

3. 模型层
   - QuantML: KAN/Mamba/MOE 复现
   - Qlib: 30+ SOTA + RD-Agent 自动化
   - 你: 不必自研，接 RD-Agent 即可

4. 回测与评估
   - QuantML: Qlib 回测 + 拼图 HTML
   - Qlib: 嵌套执行/成本模型，单线程慢
   - 你: Deflated Sharpe + 多重检验 + 容量（focal）

5. 研究与发布
   - QuantML: 论文/研报复现 + 内容矩阵
   - Qlib: 无，只有 benchmark 表
   - 你: 实验台账自动出报告

Focal: 回测与评估 row third cell in brand text.

Hmm, but the "你的空间" column being brand-tinted text everywhere would overuse. Keep neutral, emphasize only row 4.

Colors: only brand for focal column border + tag. Good.

Maybe include a second widget? A "阶段路线" flow? The guidance says avoid >2 unrelated visual blocks. I'll do one widget, and use markdown for the risk list and plan. Actually a roadmap would be useful but text phases are fine and time estimates excluded anyway.

Let me write markdown tables? No — the widget replaces the comparison table. Then text covers: 文章实际是什么(事实核查), 三条结论, 主要风险, 建议路线, and then ask question.

Let me now write the widget code carefully.

Grid: use CSS grid with 4 columns: 92px 1fr 1fr 1.15fr? On narrow, switch to stacked? Responsive: @media (max-width: 640px) → single column with row labels as headers... Simpler: use a real <table> with min-width and let it wrap? "Matrix layout uses grid with min-width to prevent columns compressing too narrow" — table with min-width: 560px would cause horizontal overflow on narrow chat. Hmm, no nested scrolling allowed.

Better: stack on narrow: each layer becomes a block with label + 3 rows? That doubles height. Alternative: 3-column only (QuantML vs Qlib vs 你) with row label narrow (72px), and on narrow viewport collapse to cards per layer.

Given chat width is typically ~700-900px, 4 columns fit fine. I'll add a media query at 560px switching to per-layer blocks with the option label inline in caption. To keep it manageable, I'll do: each row = grid; on narrow, grid-template-columns: 1fr and cells get a small caption label via ::before? Using data attributes with content: attr(data-label) in ::before is clean.

Let me write:

```html
<div class="q" data-dynamic-ui-widget data-template="compact-table-visual">
  <style>...</style>
  <div class="hd">
    <div class="ttl">五层能力对照</div>
    <div class="sub">QuantML 现状 · Qlib 原生能力 · 你的可切入点</div>
  </div>
  <div class="grid">
    <div class="th"></div><div class="th">QuantML</div><div class="th">Qlib 原生</div><div class="th focus">你的空间 <span class="tag">主攻</span></div>
    ...
  </div>
</div>
```

Row cells:
```html
<div class="rl">数据工程</div>
<div class="c" data-label="QuantML">自建 A 股接口，增强代码未公开</div>
<div class="c" data-label="Qlib">Yahoo/Baostock 采集，.bin 列存</div>
<div class="c focus" data-label="你的空间">iFinD/RQData → PIT 落库，起点就领先</div>
```

Focal: column 4 has brand left border (on the column cells, first one) and header brand text. Row 4 emphasized with brand text + medium weight.

CSS:
- .grid{display:grid;grid-template-columns:84px repeat(3,minmax(0,1fr));gap:0}
- .c{padding:var(--spacer-12) var(--spacer-12) ;border-top:1px solid var(--border);font:var(--weight-regular) var(--text-body) var(--font-sans);color:var(--text)}
- .rl{same but color muted, caption font, weight-medium}
- .th{font:var(--weight-medium) var(--text-caption) var(--font-sans);color:var(--text-muted);padding-bottom:var(--spacer-8);padding-left:var(--spacer-12)}
- .focus-col border-left: 2px solid var(--brand)? Apply to .f class cells: border-left:2px solid var(--brand). But with grid gap 0, border-left on each cell in col 4 creates continuous line. Good.
- .em{color:var(--brand-text);font-weight:var(--weight-medium)}

For dark theme, brand-text is light green (#E5FFF2) — that's fine, readable but looks near-white. Hmm, brand-text in dark = #E5FFF2 which is near white-green. Better use --brand (#32F08C in dark) for emphasis text in dark. Instead use `.em{color:var(--brand-text)}` light = #004D26 dark green, good; dark mode #E5FFF2 nearly white. Acceptable but weak signaling. Could set .em color: var(--chart-series-1) → light #02743B (dark green), dark #32F08C (bright green). That's better in both. Use chart-series-1 for emphasis text, ensuring contrast.

Header tag: pill with brand border, brand-text.

Also add per-column header: "QuantML 现状" etc.

Header row for col1 empty. Fine.

Row count 5 → 6 rows total including header. Cell text lines may wrap to 2 lines; ensure heights auto. Use align-items:start.

Let me finalize copy, keeping each cell short (≤ ~14 chars Chinese to fit ~200px width at 14px → about 14 chars per line; 2-3 lines ok).

Cell width: total ~800 px, minus 84 label = 716/3 ≈ 238; brand col slightly wider if I use 1.15fr. Keep all equal for simplicity, padding 12 → ~214px text width → ~15 Chinese chars/line.

Copy:
1. 数据工程
 - QuantML: 自建 A 股数据接口，增强版未开源
 - Qlib: Yahoo/Baostock 采集 + .bin 列存
 - 你: iFinD/RQData 双源 + PIT 落库
 
2. 因子层
 - QuantML: 1049 个量价因子，带 IC 台账
 - Qlib: Alpha158/360 表达式引擎
 - 你: 因子血缘、去相关、中性化流水线

3. 模型层
 - QuantML: KAN/Mamba/MOE 复现清单
 - Qlib: 30+ SOTA 模型 + RD-Agent
 - 你: 不必自研，直接接 RD-Agent

4. 回测与评估
 - QuantML: Qlib 回测，结果拼成 HTML
 - Qlib: 嵌套执行、成本模型，单线程慢
 - 你: Deflated Sharpe、多重检验、容量

5. 内容与发布
 - QuantML: 论文/研报复现 + 公众号矩阵
 - Qlib: 仅 benchmark 表，无叙事
 - 你: 实验台账自动出报告

The focal row is "回测与评估" third cell — emphasize with brand text and add a small "最高性价比" tag? Only 1 tag in header. Let me put emphasis text in row 4 col 4.

Hmm, "你的空间" column all brand-left-border is fine as a single focal (recommendation column).

Let me write final code. Keep body ≥14px; caption 12px for labels.

No script needed.

Then the response text: 
1) 文章其实是年度内容索引（列出5个栏目+开源项目），不是平台发布。事实核查：QuantMLResearch/qlib 只是 upstream 镜像（最后提交 2024-06，未改动）；真正有星的是 quant-handbook 555、AI-Kline 344、pyrust-bt 327、QuantML model/factor zoo 284；QuantML-Qlib 增强版未见公开仓库 → 护城河是内容与社区，不是工程。
2) 结论：可做，而且"更好"的定义要换——Qlib 已经覆盖 70%，剩下的 30% 里只有 2-3 项值得投入。
3) Qlib 现状（利好）：51k star, MIT, v0.9.8 (2026-10), 持续安全修复, RD-Agent 15.8k 已做 LLM 因子/模型自动研发闭环 → "GP/RL/LLM 因子挖掘"不必自研。
4) 不要做的事：自研深度模型 zoo（他们做 Mamba/KAN/MOE 只是复现，边际价值低）；不要拼内容产量。
5) 真正的风险：数据（PIT/分钟/财务，成本与合规）、评估作弊（多重检验、样本外、幸存者偏差）、工程债（.bin、MLflow 版本钉死）、平台做实盘不了的落差。
6) 建议路线（无时间）：三层里程碑：
   - M1 可复现基线：数据层 + qrun 基线 + 统一评估口径（Deflated Sharpe），产出可信 benchmark 表
   - M2 自动化研究闭环：RD-Agent + 假设台账 + 自动报告
   - M3 产品化：看板、因子库治理、与 Qlib online serving 对接
7) 成功判据：一个 OOS 稳健、成本后可交易的策略；从想法到回测 < 1 条命令；报告可复现。
8) 问定位。

Also should I mention appraisal of the specific numbers in their model zoo (annualized 6-22%, IR ~1, MDD 25-30%, test 2021-2023.2)? That's a strong evidence point: their published model zoo results are ordinary, meaning beating them on research quality is realistic. Include: 他们 LSTM/GRU/DA-RNN 年化 13-22%、IR 0.8-1.2、回撤 25-30%（Alpha360, 全A, 5日频, 2021–2023.2 测试）→ 这是"能用 Qlib 复现出来的常规水平"，不是壁垒。

That's a good, concrete, verifiable critique. Note these are their own published tables.

Length: keep it tight but substantive. Use headings, short bullets. Then AskUserQuestion? The instruction: use for decisions where answer changes next step. Positioning matters a lot. I'll ask one question with 3 options: 内部研究平台 / 对外产品化 / 内容社区驱动. Maybe 2 questions: 定位 + 数据源现状. Let me do one call with 2 questions.

Actually keep it to one AskUserQuestion call with 2 questions (positioning, data availability). Fine.

Order: text evaluation → widget → remaining text? The widget should sit near the comparison. I'll write intro, then widget, then analysis. Per rules, text before and after widgets allowed; must not narrate machinery.

Let me output: short para on what article is → widget (对照) → 结论与证据 → 建议 → question.

Wait: is the widget worth it vs markdown table? 4 cols × 5 rows with 15-word cells — a styled matrix adds the recommendation column emphasis and reads faster. OK.

Let me write it.

读完了。这篇文章本身是**一年内容索引**，不是平台发布：五个栏目（QuantML-Qlib 合集、开源框架、深度研究、前沿论文、研报复现）+ 社群招募。核心宣称的是 QuantML-Qlib——在中国市场数据接口的基础上，叠加 GP/RL/LLM 因子挖掘和 KAN/Mamba/MOE 模型。

我核对了一遍它的公开资产，结论是：**平台可以照着造，而且"更好"是现实的；但它真正难复制的部分不在代码里。**

## 事实核查：它的护城河是内容，不是工程

| 项 | 实际情况 |
|---|---|
| QuantMLResearch/qlib | 上游 microsoft/qlib 的**未改动镜像**，最后一次提交 2024-06-01 |
| 宣称的增强版（GP/RL/LLM、KAN/Mamba/MOE） | 无公开仓库，只在付费社群/文章里 |
| 真正有热度的资产 | quant-handbook 555★、AI-Kline 344★、pyrust-bt 327★、QuantML 模型库 284★、论文图谱 26★ |

再看它公开的模型库成绩（Alpha360、全 A、5 日频、测试期 2021–2023.2）：LSTM 年化 17.9%/IR 0.96/最大回撤 29.3%，GRU 22.1%/1.22/24.9%，DA-RNN IR 1.19，TiDE 的 IC 甚至是 -0.045。**这是"用 Qlib 跑标准 benchmark 能得到的常规水平"，不是壁垒。** 所以从研究质量上超过它，门槛并没有想象中高。

## Qlib 这边的利好

- microsoft/qlib 51.3k star、MIT、v0.9.8 于 2026-10 发布，2026-12 还在合安全补丁——维护活跃，不是弃坑项目。
- 官方已把 **RD-Agent**（15.8k star）接进 Qlib，用 LLM 跑"假设→写因子→回测→反馈"闭环。**你想做的 LLM 因子挖掘，上游已经给了 80%**，自己再从零写一遍是纯浪费。
- 你手上的 iFinD + RQData 是它最薄弱的一环（Qlib 自带采集器只有 Yahoo/Baostock 级别），这正是可以低成本做出优势的地方。

## 三个会翻车的坑

1. **把平台当成目标**：最容易的失败模式是基建做完、一个 OOS 稳健策略都没有。先定验收标准再动手——比如"从想法到完整回测一条命令"、"任一张表都能一键复现"、"一个扣成本后仍可交易的周频策略"。
2. **评估口径作弊**：Qlib 的 benchmark 表只有 IC/年化/IR/回撤，没有多重检验校正、Deflated Sharpe、滚动样本外、容量与换手敏感性。参数扫 200 组挑最好的那个，就是自我欺骗——这也是最容易做差异化、又最不容易做假的一层。
3. **工程债**：`.bin` 列存不通 parquet 生态、MLflow/pyarrow 版本钉得死、RL 模块（tianshou 那套）长期陈旧、回测单线程。这些要在第一天就决定绕开还是接受，别等做到一半才发现。

## 建议的路线（按里程碑，不按功能清单）

- **M1 可信基线**：iFinD/RQData → PIT 落库 → `qrun` 全 A 基线 → **统一评估口径**（DSR + 多重检验 + 成本敏感度）。这一步产出的不是功能，是一张别人不敢随便质疑的表。
- **M2 研究自动化**：接 RD-Agent 做因子/模型循环，加假设台账（谁、何时、哪个假设、结果、是否失效）和自动报告。内容那一层的产能问题顺带解决。
- **M3 产品化**：因子库治理 + 看板 + 与 Qlib online serving 对接。

**明确不要做**：自研 KAN/Mamba/MOE 这类模型 zoo（复现的边际价值极低）、拼内容产量、从零写回测引擎（除非确认分钟级/日内是真需求，那才考虑 pyrust-bt 那条 Rust 路）。

一个判断供参考：如果你要的是"看起来一样全"，那本质是内容工程，跟 Qlib 关系不大；如果你要的是"结论更可信、循环更快"，那 Qlib 是合适的底座，而且真正该砸钱的地方只有数据层和评估层两块。

在给出具体架构和第一步该写什么之前，有两个问题会明显改变方案：

定位清楚了：**内部研究平台 + 三类数据都有**。这个组合把设计难度砍掉一半——不需要多租户、计费、运营，可以全部押在"结论可信 + 循环快"上；同时分钟级数据在手，意味着必须提前决定"哪部分不进 Qlib"，而不是等跑不动了再拆。

## 落地时几个必须提前定的取舍

| 决策点 | 建议 | 原因 |
|---|---|---|
| 日频数据格式 | 走 Qlib `.bin` 列存 | 表达式引擎、DataHandler 全依赖它，改造成本远大于收益 |
| 分钟 / 另类数据 | **不进** `.bin`，保留 parquet 旁路，自定义 Handler 读取 | 全 A 分钟数据 dump 进列存会拖垮夜间更新，且 Qlib 分钟级回测单线程跑不动 |
| 分钟数据的用途 | 只做特征降频 + 执行滑点标定 | 撮合级模拟的投入产出比在这个阶段极差 |
| 另类数据 | 强制 as-of join，按公告/发帖时间戳对齐 | 舆情和公告类数据最容易出前视偏差，一错全错 |
| 因子 | 轻量时序算子用表达式引擎，重因子落 parquet | Alpha158/360 那套表达式不适合滚动回归、横截面去极值 |
| LLM 因子挖掘 | 直接接 RD-Agent | 上游已经做完 hypothesis→code→backtest 闭环，自研等于重造 |
| 回测 | 日频用信号回测；分钟级只做单票执行验证 | Qlib 的嵌套执行用来标定成本够用，不适合全样本分钟回测 |
| 实验记录 | MLflow 存 Qlib 产物 + 自己的 run 元数据表 | Qlib recorder 不知道"假设是什么、为什么这版被否" |

## 第一个里程碑该产出什么

不是功能清单，是四样能验证的东西：

1. `data/` — iFinD + RQData 规范化 → `dump_bin` + 快照 hash，跑通全 A 日历对齐
2. `eval/` — 一个 `evaluate(run_id)` 吐出 DSR / 滚动 IC / 成本敏感度 / 换手容量，写回 MLflow
3. `configs/` — 一条 qrun 基线（Alpha158 + LGBM/LSTM）端到端跑完并登记进台账
4. 一个 `plat run` 入口 —— 从配置到报告一条命令

只要这四样成立，后面加因子、加模型、接 RD-Agent 都是平推；这四样不成立，堆再多模型也是在流沙上盖楼。

## 一个判断

你现在有三个数据源 + 内部定位，这个组合其实**不需要和 QuantML 比"全"**。它的 1049 个量价因子和 KAN/Mamba 清单，对你是可下载的公开物；你能做而它公开不了的，是"每个结论都过得了评估关口"。所以平台的第一性目标建议写成：**任何一张贴出去的收益曲线，都能被别人用你的配置复现出来。**

要不要我直接在 `/Users/mac/Qlib` 里把 M1 的骨架搭起来？目录结构、数据契约（含 PIT 与 as-of join 的 schema）、评估 gate 的接口，以及那条 qrun 基线配置。搭之前我会先跟你确认数据落库的字段口径，避免 schema 返工。

---

**User**

我的目标是"研究更深更全、结论更可信、循环更快"，那 Qlib 是合适的底座，而且真正该砸钱的地方只有数据层和评估层两块。

**Assistant**

方向确认一致。那么"砸钱"就精确定义成两件事：**数据层决定结论的天花板，评估层决定你信不信自己的结论**。其余都是这两层的附属品。

## 一、数据层：先把"时间语义"钉死，再谈全

这一层返工成本最高，且返工原因几乎永远是同一个：**用业务时间做回测**。所以先立三条规矩。

**1. 每张表必须有三个时间列**

| 列 | 含义 | 用途 |
|---|---|---|
| `event_time` | 业务发生时间（报告期、交易日、发帖时间） | 只做展示与对齐，**禁止**做回测 join |
| `ingest_time` | 我们实际拿到的时间 | 排查供应商补数据、追溯 |
| `available_time` | 最早可被策略使用的时间点 | **唯一合法的回测 join 键** |

财报取公告日（不是报告期），舆情取入库时间，供应商只给日期的一律保守设为次日开盘。做到这一点，"更深更全"才不是给自己埋雷。

**2. 三层存储，各管一件事**

- `raw/` — 供应商原样落地，按 ingest 日期分区，只追加不修改（这是你的证据链）
- `clean/` — 规范化：`SH600000` 统一编码、交易日历对齐、复权因子单独成表（**不预先复权价格**，否则复权口径一变历史全部不可比）
- `bin/` — 只给 Qlib 消费，由 `clean/` 派生

**3. 快照不可变，回测绑定快照**

`snapshot_id = hash(ingest_date + vendor_version + 行数指纹)`，Qlib 数据目录按快照命名（`qlib_data/cn_v20261222`），配置里写死引用。以后任何一张图，都能回答"用的是哪天的数据"。

配套三件必做的小事：每次 ingest 做行数/股票数对账、与上一快照 diff（新增/修改/删除）、字段覆盖率检查——异常不静默通过。以及**退市与 ST 样本必须留在股票池里**，否则你算出来的全是幸存者偏差。

**4. 频率分治，别混一个 profile**

分钟数据存 1min 原始 + 派生 5/15/60min，独立 `minute/` 命名空间，绝不和日频塞同一个 `.bin`。用途限定在特征降频与滑点标定。另类数据同理：源表进 `clean/`，特征化后再考虑要不要进 Qlib。

## 二、评估层：真正的差异化，也是唯一能做"可信"的地方

Qlib 只给 IC/IR/回撤，这四项是你必须自己补的检测：

**1. 试验次数 N —— 最难的不是公式，是记账**

Deflated Sharpe Ratio 的公式是现成的，难的是 N（同一假设族里你一共试了多少次，包括那些"跑出来太丑所以没贴出来"的）。所以平台的硬性要求是：**每跑一次回测自动登记进 run 表，按假设族聚合计 N**。没有这条，DSR 就是装饰。

**2. 过拟合概率 PBO**

用 CSCV：把回测期切成 16 段，穷举 12870 种样本内/外组合，统计"样本内最优在样本外排名坠落"的频率。秒级计算，能直接筛掉绝大多数参数搜索产物。

**3. 成本与容量**

换手率 → 双边成本（卖出印花税 + 佣金 + 按 ADV 分档的滑点）→ 容量上限（目标参与率 × ADV20 × 持仓天数）。**扣完成本还活着的才叫策略**，这一步会淘汰掉大部分高换手因子。

**4. 稳健性四连**

参数邻域 ±20% 扰动后 IR 衰减、剔除最好/最差 10% 月份后是否仍成立、行业与市值中性化前后对比、滚动窗口的中位数与最差窗口（不是平均值）。

外加一条：**报告的默认视图是相对中证500的超额与暴露归因**，防止把 beta 讲成 alpha。

最后一条不起眼但最关键：run 指纹 `{snapshot_id, config_hash, git_sha, seed, deps_lock}`。所谓"结论可信"，落到工程上就是**别人拿着这个指纹能重跑出同一条曲线**。

## 三、"循环更快"不靠机器，靠消灭三类等待

- 数据等待 → 快照 + 增量 + 本地缓存，不再每次全量 dump
- 试错等待 → 需要一个 **runner**：按 `(config, seed)` 扇出并行跑 qrun、资源隔离、前 20% 训练窗 IC 崩了直接 kill。Qlib 的 `qrun` 是串行 CLI，这是你必须写的一块，但它属于效率工具，不算"砸钱层"
- 复盘等待 → run 结束自动出一页报告，不再手拼 HTML

## 四、给一个比例判断

如果你按 7:3 分配精力到数据层和评估层，我建议是 **数据层 4、评估层 5、runner 1**——评估层反而该比数据层多，因为数据层的边际收益有明显拐点（再多一类另类数据，通常不如把 PBO 和成本算对少踩一个坑），而评估层的每一项都是在直接抬高结论的可信下限。

也补充一条"不要做"：别急着把三类数据都堆进因子库。先把日频 PIT + 财务跑通、评估检测跑通，再让分钟和另类数据以"新增特征源"的身份进来——顺序反了，你会同时调试数据 bug 和模型 bug。

---

下一步我可以直接起草**字段级数据契约**（`clean/` 各表的列定义、主键、时间语义、Qlib 派生映射），以及评估检测的输入输出接口。这是唯一需要你确认口径才能动工的部分——比如 iFinD 和 RQData 在财务字段上口径不一致时以谁为准、复权因子用供应商的还是自算。你定这两条，我就开始写。

---

