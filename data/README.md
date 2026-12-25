# 数据字典与溯源（`data/README.md`）

最后更新：2026-12-25。遵守 `AGENTS.md` 数据溯源铁律：每份文件登记来源、下载日期、口径、覆盖范围与已知缺口。

## 1. 原始/外部面板（因 `.gitignore` 规则不提交 `data/raw/*` 二进制原件，提供精确获取链接）

| 数据集 | 官方来源 / DOI | 下载日期 | 覆盖范围 | 关键字段与口径说明 |
|---|---|---|---|---|
| **中国 246 地级市创新与专利面板** | Figshare `33606796` (`https://api.figshare.com/v2/file/download/68447404`, DOI: `10.6084/m9.figshare.33606796.v1`) | 2026-12-24 | 246 地级市（4位行政区划代码），2009–2021 | `invten`（发明专利授权数，0缺失/0值）、`utility`（实用新型授权数）、`City and Industrial Innovation`（复旦大学城市与产业创新指数）、`gdp`/`pgdp`、`Tertiary Industry (%)`、`R&D funding`、`Loans` |
| **中国 296 地级市绿色发明专利面板** | Figshare `34447935` (`https://api.figshare.com/v2/file/download/70045116`, DOI: `10.6084/m9.figshare.34447935.v1`) | 2026-12-24 | 296 地级市，2011–2022（跳过 2020） | 用于 4 位国标码精确映射中文城市名（与 `33606796` **246/246 精确匹配**）及 `green_invention_grant` 2022 延长检验 |

> **关键缺口（待校内权限补齐）**：上述公开面板**不含** `ONEPAGER.md` 主结果变量 `Y1`（CNRDS RICE 科技类新注册企业数，门类 I+M），**不含**普通高校在校学生数与高铁开通年份，且 `33606796` 截至 2021 年（无法覆盖瑞幸 2021–2022 联营下沉波）。

## 2. 本仓库已追踪的清洗文件（`data/processed/`）

| 文件名 | 内容说明 | 生成/核验方式 |
|---|---|---|
| `first_store_years_seed.csv` | **92 条**星巴克（60 城：`high=16, medium=41, low=3`）与瑞幸（32 城：`high=5, medium=20, low=7`）首店年份种子表 | 公开新闻/公告检索；每条保留原始日期、店名、波次标签、置信度与来源链接；含 2022–2026 才进星巴克的 10 个 `never-treated` 对照城 |
| `real_pilot_panel_2009_2021.csv` | `33606796` 与 `34447935` 中文名映射及 `first_store_years_seed.csv` 合并后的先导试算面板 | 见 `code/04_first_pass_real_did.py`（未做任何插值） |
| `panel_schema.csv` | 未来对接 CNRDS RICE + CCSD 正式面板的标准字段字典 | 设计稿 |
| `cnrds_extraction_checklist.md` | 北大图书馆 CNRDS RICE/专利库/CCSD 及分支机构工商注册提取清单 | 设计稿 |
