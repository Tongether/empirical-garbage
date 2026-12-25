# STATUS — 协作黑板

## 当前状态
- 阶段：
  - **项目 1（星巴克/瑞幸与创业质量）**：先导试算触发 H0 警示，已归档 PR #1 并合入 `main`（待拍板是否封版反转备忘或升级区县级）。
  - **项目 2（灵感池 #8：塞尔达与 3A 大作发售 → 拖延型自我提升）**：**✅ 已定稿！** 终稿见 `studies/zelda_job_search/paper/FINAL_ARTICLE.md`。
- 一页纸：ONEPAGER.md（Anton 产出，2026-12-24，未改动）
- 下一步：可按需发公众号/知乎/作品集，或补充 Google Trends 跨平台复核；新开题目请从 `DASHBOARD.md` 挑卡。

## 日志（最新在上）

- **2026-12-25 Antigravity × Anton（灵感池 #8《海拉鲁救公主，谁还写简历？》定稿完成）**
  - **做了什么**：融合 Anton 的 `article_draft.md` 文风与 30 词条机制检验（软拖延 `n=10` vs 硬 deadline `n=8` vs 中性安慰剂 `n=12`、BH/FDR 校正、500 次置换、`GitHub` 逐游戏审计），产出终稿 `FINAL_ARTICLE.md`，更新 `studies/zelda_job_search/data/README.md`。
  - **关键数字**：`60 序列 / 158,918 行` 日度数据；`Résumé` `k=0 = -6.7% (p=0.056)`、`k=+1/+2 = -9.2%`、`k=+3 = -2.7%`（事前 `p=0.654`，置换单侧 `p=0.034`）；3 周窗口软拖延组中位数 **`-5.13%` (80% 为负)** vs 硬 deadline 组中位数 **`-0.34%`** vs 12 个中性安慰剂均值 **`+2.70%`**（软拖延 vs 安慰剂：Welch **`p=0.0039`**, Mann–Whitney **`p=0.0013`**）；破案 `GitHub +12.6%` 系 2023 上半年两款游戏（霍格沃茨 `+44.4%`、王国之泪 `+57.1%`）撞上 AI 开源狂潮。
  - **产出文件**：`studies/zelda_job_search/paper/FINAL_ARTICLE.md`、`studies/zelda_job_search/outputs/figures/fig1–5*.png`、`studies/zelda_job_search/outputs/tables/*.csv`、`studies/zelda_job_search/code/01–04*.py`。
  - **卡点与下一步**：已诚实标注单平台代理、9 款成功者样本及 12 个安慰剂 `+2.70%` 漂移警告；可直接发布或作面试代表作。

- **2026-12-25 Antigravity（星巴克/瑞幸先导试算与生死线 ③ 核验）**
  - **做了什么**：因暂无 CNRDS RICE 权限，先从 Figshare 拉取两套公开学术复现地级市面板（`33606796` 246 城 2009–2021；`34447935` 296 城 2011–2022，4 位国标码 246/246 精确匹配），补核验星巴克晚进/2022+未进对照城至 **60 城**、瑞幸 **32 城**（共 92 条带链接与置信度记录），跑通 Sun–Abraham (2021) 交互权重事件研究、PPML、OLS-TWFE 与 500 次置换安慰剂。**未改 ONEPAGER.md 预注册假设。**
  - **关键数字**：星巴克先导样本 **50 城**（处理 40 + 2022+未处理对照 10，剔除北上广深，650 观测）：① `log(发明专利授权+1)` IW `ATT(0..2) = -0.004 (SE=0.091, p=0.965, 事前p=0.190)`，PPML `= -0.072 (p=0.490)`，OLS-TWFE `= -0.148 (p=0.138, 置换p=0.096)`；② `log(实用新型+1)` `= -0.038 (p=0.656)`；③ `绿色发明授权 (2011–22)` `= +0.150 (p=0.150)`；④ `log(复旦创新指数+1)` 表面 `+0.299 (p=0.00014)` 但**事前趋势笔直上升（`k=-4…+5`: `-0.357 → -0.247 → -0.139 → 0 → +0.143 → +0.304 → +0.451 → +0.575 → +0.713 → +0.814`, 事前 `p=0.00024`）**，且 2009 基期均值早进城（5.79）vs 未进城（0.43）差 **13 倍**导致 `log(Y+1)` 缩放幻觉；改纯 `log(Y)` 仅处理城 not-yet-treated 后翻负为 **`-0.086 (p=0.427)`**；⑤ 瑞幸条件增量仅 **11 城**（样本过薄），发明专利 `-0.084 (p=0.388)`，复旦创新 `-0.047 (p=0.206)`。
  - **产出文件**：`data/README.md`、`data/processed/first_store_years_seed.csv`、`data/processed/real_pilot_panel_2009_2021.csv`、`code/01_eda_entry_waves.py`、`code/02_did_estimation.py`、`code/03_did_estimation.do`、`code/04_first_pass_real_did.py`、`output/figures/fig1_entry_waves_seed.png`、`output/figures/fig2_real_first_pass_event_study.png`、`output/figures/fig3_real_permutation_sb_inv.png`、`output/tables/real_first_pass_did_summary.csv`、`paper/pilot_memo_starbucks_h0.md`。
  - **卡点与下一步**：地级市尺度物理半径错位 + 强烈选址内生性（触发 **H0 / 止损警示**），且缺少 CNRDS RICE 分行业新注册企业数；建议直接定性为“地级市版潜力不大/反直觉反转备忘”，或升级为**区县级/写字楼网格级 + 城市×年份 FE**。已按朵拉指示同步评估并试跑灵感池 #8（塞尔达新作发售 → 求职强度）。

- 2026-12-24 Anton：交付一页纸设计与交接包。生死线：① CNRDS/CSMAR 权限；② 首店年份可核验城市数；③ 事件研究事前趋势。
