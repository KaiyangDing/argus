# v3 语料重建报告（reports/v3_corpus_rebuild.md）

> 2026-08-17 · v3 首个模块收口凭证 · 起草 [AI写]，数字出自 convert_report / build_report / eval/baseline.json
> **新基线锚点：corpus_hash = `sha256:89c5f1fe…ca361017` · replay 模式 · 基线与全套重录 cassette 同 commit**
> （v2 锚点 `sha256:129d200e…d7e12150` 的 derived 三件已归档 `corpus/derived/archive-v2/`，v2.0 tag 可复现性保留）

## 一、一句话结论

用 MinerU 表格感知解析重建语料——**检索算法一行未动**——要点覆盖 0/18 → **7/18**，忠实度 88.9% → **100%**，
越界引用 2 → 0。v2 基线"检索端全责"的结论被修正为"语料可读性占七分"；剩余 11 条 miss（lpz 全部 6 条在内）
移交混合检索。

## 二、为什么重做 parse（立项证据）

v2 语料由 pdfplumber `extract_text` 线性化产出，对表格三形态退化（真实页面实测）：

1. 单行表行 → 基本可读（幸运面；18 条金标在场性全踩在此面上）；
2. 表头单元格换行 → 词沙拉（"简化处理的短期 / 未纳入租赁负债 / 产租赁的租金费…"逐行交错）；
3. 数据单元格换行 → **数字劈半**：`321,100.95` 存成 `321,10` + `0.95` 两行，公司名被剁成五段。

定量：57/1995 块含"数字被换行劈开"模式。要害不在检索而在**忠实度闸门失效面**——writer 若照抄劈半数字，
judge 对照的是同一段乱码证据，错数字被"合法"判定为忠实。乱码证据可以洗白错误结论，此口必须堵。

## 三、选型（样张实测，2026-08-16）

验收样张：szss-ar-2024 p167-169（灾难表）+ lpz-ar-2024 p8（财务摘要表），7 项锚点（劈半数字复原 /
两个被剁公司名 / 交错表头 / 摘要表三整数）。

| 方案 | 得分 | 备注 |
|---|---|---|
| 现管线 pdfplumber | 3/7 | 灾难页 0/4 |
| docling（ACCURATE 表格模式） | 7/7* | *靠空白不敏感匹配才过：平面 markdown 表、胞内残留断行空格；本机需三连修（镜像/Xet/MSVC） |
| **MinerU 3.4.5 pipeline** | **7/7** | HTML 表含 rowspan/colspan 完整重组；ModelScope 模型源零障碍；venv 343M（onnx，无 torch 拖累） |

GPU：RTX 4060 Laptop 8G，cu130 torch 换装后 `MINERU_DEVICE_MODE=cuda`，样张纯推理 ≈2 倍+（Batch Ratio 4）。

## 四、管线（A→E）与纪律

| 阶段 | 内容 | 关键数字 |
|---|---|---|
| A `scripts/corpus/mineru_convert.py` | manifest 驱动 · 逐文档 sha256 停机闸 · `-b pipeline -m auto -l ch` · 可续跑 · convert_report 逐文档记账 | 23/23 成功，GPU 60.7 分钟；v1 唯一失败页 yh-notice p47 经 OCR 捞回（实为"本页无正文"签署页） |
| B `scripts/corpus/build_chunks.py` | content_list → chunks：页眉/页脚/页码丢弃 · text_level→章节面包屑（卷名过滤）· 800/1200 聚合换节冲洗 · 表格竖线渲染（剥 75% 标签噪声+修劈半数字）· <400 小表随文 · >2000 行组切+表头准入判定 · ≤200 表前折叠 · 图题随文/[图述] 旁挂接口 · v1 sanitize 移植 | 5770 块 / 2.01M 字符 / 金标 18/18 在场 / 13 项单测；伪表头准入为跨页合并表实战修复 |
| C `scripts/corpus/embed.py`（复用 v1） | text-embedding-v4 全量重算，断点续跑按 chunk_id | 5770 块 ≈151 万 token，实花 ¥0.7279 |
| D `scripts/corpus/finalize.py`（复用 v1） | corpus_hash = sha256(manifest+chunks+embeddings) | `sha256:89c5f1febb98b9b57c915c64041fb7e6a14ffdfb90a42dfcd777901aca361017`，unique_text_count=4799 |
| E 重录 + promote | s1-lpz（新增 `scripts/record_s1.py` 录制入口）/ s2-lpz / s3×3 全套重录 → 人工复核 → `--promote` | 录制合计 ¥0.225，58 项测试全绿 |

**纪律变化声明（v3 起）**：模型驱动的 parse 不承诺字节级复现（GPU 浮点与模型版本漂移），v1 的
"同输入必得同输出"在 A 阶段改为 **"产物一经取得即冻结 + corpus_hash 锚定"**（与 embedding 冻结同律）；
B 阶段为纯函数，确定性在该站恢复。chunk_id 公式随之由 `sha256(doc_sha:char_offset)` 改为
`sha256(doc_sha:seq)`（重排文本无原文偏移）。schema 新增 company / kind / section / seq（产品契约同口径）。

## 五、v3 新基线（2026-08-17 --promote 钉定；`uv run argus-eval` replay 应逐字复现）

| 指标 | v2 基线 | v3 基线 | 说明 |
|---|---|---|---|
| 要点覆盖 | 0/18 | **7/18** | lpz 0/6 · yh 4/6 · szss 3/6 |
| 忠实度 | 88.9% | **100%** | 三案全 6/6 |
| 越界引用 | 2 | **0** | v2 计划小件#2 未改 writer 而自愈 |
| 陷阱泄漏 | 0/6 | 0/6 | 生成端持续不编 |
| 引用率 | 76.1% | 78.7%（lpz 85.2 / yh 60.0 / szss 90.9） | — |
| quote 纠错 | 0 | 2 | 见下 |
| 评测花费 | ¥0.163 | ¥0.176 | replay 后零费用 |

读法三条：

1. **命中的 7 条全部是财务数字类**（yh 675.7亿/亏14.65亿/31家调改/关闭232家；szss 106.2亿/4.08亿/证监会
   接收）——正是 v2 时代"永远排不进证据表"的类别。归因干净：面包屑标签词 + 干净表行让关键词计分
   第一次够得着财务事实。
2. **7/18 是保守口径**：yh-m6 与 szss-m3 两笔 judge 判"覆盖"但摘句非逐字在场，被 quote 在场校验降级
   （judge 摘句实含金标事实，宽口径 9/18）。宁严勿放是该闸门的存在意义，维持不动。
3. **lpz 0/6 = 混合检索主战场**：lpz 金标全在年报深处全精度数字段，关键词计分仍够不着，向量语义为此而来。

## 六、已知边界（如实入档）

- 跨页合并表：全部切片记在合并点页码（引用页有偏移）；换来被翻页劈断的单元格文本复原，利大于弊。
- 50% 块 <200 字：结构感知切块的章节尾料，是否需要合并策略，待混合检索评测数字说话（切块算法评判排下一模块）。
- 图片：全库真图 42 块、带题 2 块（图题已随文入库）；VLM 图述旁挂方案就绪但挂决策闸——混检后 miss 点名才立项。
- MinerU 标题检测非全召回：漏网标题当正文流入，无信息损失，仅降面包屑精度。

## 七、费用与复现

v3 全程 API 实花 **¥0.9531**（embed 0.7279 + eval 录制 0.1763 + s2 0.0333 + s1 0.0156）；MinerU 本地推理零 API 费。

```powershell
# 工具环境（一次性）：uv venv D:/newproject/_parse_lab/venv-mineru --python 3.12
#   uv pip install "mineru[core]"；GPU 换装 cu130 torch 见 mineru_convert.py docstring
uv run python scripts/corpus/mineru_convert.py            # A：全量转换（可续跑）
uv run python scripts/corpus/build_chunks.py              # B：chunks.jsonl（纯函数）
# C：embed（live 花钱）与 D：finalize 见各脚本 docstring；E：录制见 cli.py / record_s1.py / eval docstring
uv run argus-eval                                         # replay 应与上表逐字一致
```