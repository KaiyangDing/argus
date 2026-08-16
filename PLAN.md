# Argus v2 · 一页计划（唯一计划文档）

> **状态：S1–S4 全部收口（2026-08-16）· 本版封存 tag v2.0 · 后续优化进新版本**

**定位**：多 Agent 深度研究平台——输入一家公司，产出带引用的尽调研究报告。LangGraph 实现。

**铁律**：①有成熟框架的能力一律不自研；②每步验收 = 你能独立向面试官讲明白；③计划只有这一页，写代码为主。

## 带走的 v1 资产

- `corpus/` 语料快照（sha256:129d200e…，封版勿动；raw/derived 不入 git，凭证在 `reports/`）
- `argus/core/` LLM 薄客户端 + cassette 录放 + BudgetGate——唯一保留的 v1 代码；开发默认 replay 零真实调用
- 评测思路（S3 时从旧 `D:\newproject\docs` 挑着用；旧 docs 只是资料，不是规范）

## 四步

| 步 | 内容 | 验收（你能讲清） |
|----|------|------------------|
| S1 | 最小闭环：计划 → 检索 → 写报告，一条 LangGraph 链，CLI 触发；检索先用语料关键词匹配；LLM 走薄客户端 | State / 节点 / 边 / checkpointer 是什么，断点续跑怎么发生 |
| S2 | 多 Agent 化：supervisor + 并行 researcher 子图，报告带引用；工具接 MCP | supervisor 模式、子图并行、MCP 是什么 |
| S3 | 评测：用封版语料出题，LLM judge 打分，建回归基线 | 指标怎么定、judge 怎么防作弊 |
| S4 | 交付：demo 界面 + README + 简历稿重写 | 全项目 5 分钟讲通 |

## 禁做清单

- 自研调度 / 重试 / 持久化 / 断点续跑（LangGraph 内置）
- PostgreSQL：先用内存或 SQLite checkpointer，框架真需要落盘再说
- 多文档规划、ADR、施工手册
- 任何讲不清的抽象——发现方案变复杂就喊停砍掉

## 预算

真实调用一律过 BudgetGate；开发默认 replay。项目 API 预算沿用 ¥300–600 封顶。
