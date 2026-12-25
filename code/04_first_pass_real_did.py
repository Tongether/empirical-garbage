"""
04_first_pass_real_did.py
使用真实公开学术复现面板数据（Figshare）+ 已核验的首店年份种子表，
跑出第一版“粗略看符号与显著性”的真实交错 DID 试算结果！

真实数据来源（严禁混入合成数据）：
1. Figshare 33606796 (246个中国地级市, 2009–2021):
   - invten: 发明专利授权数（硬核技术创新质量）
   - City and Industrial Innovation: 复旦大学城市与产业创新指数
   - utility: 实用新型专利授权数（对照）
   - gdp / pgdp / Tertiary Industry (%) / Loans / R&D funding
2. Figshare 34447935 (296个中国地级市, 2011–2022, 跳过2020):
   - 通过 4 位行政区划代码精确匹配中文城市名（246/246 零误差）
   - green_invention_grant / green_invention_application（含 2022 年，供瑞幸对比）
3. data/coffee_entry_seed.csv（公开新闻/公告核验的星巴克与瑞幸首店年份）
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data" / "external"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

# 复用 02_did_estimation.py 中的 Sun-Abraham IW / PPML / Permutation 函数
spec = importlib.util.spec_from_file_location("did_mod", ROOT / "code" / "02_did_estimation.py")
did = importlib.util.module_from_spec(spec)
spec.loader.exec_module(did)


def build_real_merged_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    p1 = EXT / "figshare_33606796_246cities_2009_2021.xlsx"
    p2 = EXT / "figshare_34447935_dfi_innovation.xlsx"
    seed = pd.read_csv(ROOT / "data" / "coffee_entry_seed.csv")

    # 1. 读取 33606796 主面板（2009-2021）
    df1 = pd.read_excel(p1, sheet_name="raw datasets").dropna(subset=["id", "year"]).copy()
    df1["year"] = df1["year"].astype(int)
    df1["city_id4"] = (df1["id"].astype(int) // 100).astype(int)

    # 2. 读取 34447935（含中文城名 + 绿色发明专利至 2022）
    df2 = pd.read_excel(p2, sheet_name="Regression_data").copy()
    df2["city_short"] = df2["city_name"].str.replace("市$", "", regex=True)
    name_map = df2[["city_id", "city_short", "province_name"]].drop_duplicates().rename(columns={"city_id": "city_id4"})

    # 3. 整理星巴克、瑞幸首店年份（若存在重复取最早年份）
    sb = (
        seed[seed["brand"] == "Starbucks"]
        .dropna(subset=["entry_year"])
        .groupby("city", as_index=False)["entry_year"]
        .min()
        .rename(columns={"city": "city_short", "entry_year": "entry_year_sb"})
    )
    lk = (
        seed[seed["brand"] == "Luckin"]
        .dropna(subset=["entry_year"])
        .groupby("city", as_index=False)["entry_year"]
        .min()
        .rename(columns={"city": "city_short", "entry_year": "entry_year_lk"})
    )

    # 4. 合并主面板（2009-2021）
    panel1 = df1.merge(name_map, on="city_id4", how="left")
    panel1 = panel1.merge(sb, on="city_short", how="left").merge(lk, on="city_short", how="left")
    panel1 = panel1.rename(
        columns={
            "invten": "invention_patent_grant",
            "City and Industrial Innovation": "fudan_innov_index",
            "utility": "utility_patent_grant",
            "gdp (Ten thousand yuan)": "gdp_10k",
            "pgdp (Ten thousand yuan)": "gdp_pc",
            "Tertiary Industry (%)": "tertiary_share",
            "R&D funding investment (Ten thousand yuan)": "rd_funding",
        }
    )
    panel1["is_bsgs"] = panel1["city_short"].isin(["北京", "上海", "广州", "深圳"]).astype(int)

    # 对 2009–2021 面板：如果 entry_year_sb > 2021，设为 NaN（即样本期内 never-treated）
    panel1["g_sb_2021"] = panel1["entry_year_sb"].where(panel1["entry_year_sb"] <= 2021, np.nan)
    panel1["g_lk_2021"] = panel1["entry_year_lk"].where(panel1["entry_year_lk"] <= 2021, np.nan)

    # 构造 2009 基期协变量（避免时变坏控制）
    base = panel1[panel1["year"] == 2009][["city_id4", "gdp_pc", "gdp_10k", "tertiary_share"]].copy()
    base["base_log_gdp_pc"] = np.log(base["gdp_pc"].clip(lower=1))
    base["base_log_gdp"] = np.log(base["gdp_10k"].clip(lower=1))
    base["base_tertiary"] = base["tertiary_share"]
    panel1 = panel1.merge(base[["city_id4", "base_log_gdp_pc", "base_log_gdp", "base_tertiary"]], on="city_id4", how="left")

    # 5. 合并绿色发明面板（2011-2022，含 2022，适合瑞幸对比）
    panel2 = df2.merge(sb, on="city_short", how="left").merge(lk, on="city_short", how="left")
    panel2["is_bsgs"] = panel2["city_short"].isin(["北京", "上海", "广州", "深圳"]).astype(int)
    panel2["g_sb_2022"] = panel2["entry_year_sb"].where(panel2["entry_year_sb"] <= 2022, np.nan)
    panel2["g_lk_2022"] = panel2["entry_year_lk"].where(panel2["entry_year_lk"] <= 2022, np.nan)
    base2 = panel2[panel2["year"] == 2011][["city_id", "pgdp_yuan", "population_10k"]].copy()
    base2["base_log_gdp_pc"] = np.log(base2["pgdp_yuan"].clip(lower=1))
    base2["base_log_pop"] = np.log(base2["population_10k"].clip(lower=1))
    panel2 = panel2.merge(base2[["city_id", "base_log_gdp_pc", "base_log_pop"]], on="city_id", how="left")

    return panel1, panel2


def run_twfe_static(df: pd.DataFrame, y_col: str, g_col: str, unit_col: str, year_col: str, log1p: bool = True) -> dict:
    w = df.copy()
    min_y = int(w[year_col].min())
    g = pd.to_numeric(w[g_col], errors="coerce")
    w = w.loc[~(g.notna() & (g <= min_y))].copy()
    g = pd.to_numeric(w[g_col], errors="coerce")
    w["post"] = (g.notna() & (w[year_col] >= g)).astype(float)
    w["y_est"] = np.log1p(w[y_col].clip(lower=0)) if log1p else w[y_col].astype(float)
    dm = did._demean_two_way(w, ["y_est", "post"], unit_col, year_col)
    m = sm.OLS(dm["y_est"].to_numpy(), dm[["post"]].to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": w[unit_col].to_numpy()}
    )
    return {"coef": float(m.params[0]), "se": float(m.bse[0]), "p": float(m.pvalues[0]), "n_obs": len(w), "n_units": int(w[unit_col].nunique())}


def plot_real_results(es_dict: dict[str, pd.DataFrame], out_path: Path) -> None:
    did.configure_chinese_font()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=200)
    fig.patch.set_facecolor("white")

    panels = [
        ("sb_inv", "(a) 星巴克 → log(发明专利授权+1)", "#00704A", "2009–2021, Sun–Abraham IW"),
        ("sb_fudan", "(b) 星巴克 → log(复旦城市创新指数+1)", "#0F766E", "2009–2021, Sun–Abraham IW"),
        ("lk_inv_cond", "(c) 瑞幸条件增量 → log(发明专利授权+1)", "#1D4ED8", "星巴克≤2015已在场城市"),
    ]
    for ax, (key, title, color, sub) in zip(axes, panels):
        es = es_dict[key]
        ax.axhline(0, color="#374151", linewidth=0.9)
        ax.axvline(-0.5, color="#9CA3AF", linestyle="--", linewidth=0.9)
        ax.errorbar(
            es["k"],
            es["coef"],
            yerr=1.96 * es["se"],
            fmt="o-",
            color=color,
            capsize=3.2,
            linewidth=1.8,
            markersize=5,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel(f"相对首店进入年份 k（基准 k = -1）\n[{sub}]", fontsize=8.8)
        ax.set_ylabel("估计系数（95% 置信区间）", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    panel1, panel2 = build_real_merged_panel()
    panel1.to_csv(ROOT / "data" / "real_pilot_panel_2009_2021.csv", index=False, encoding="utf-8-sig")

    # 仅保留首店年份已核验（either treated in window or verified post-2021 never-treated）的子样本，避免把未知城市误当对照组！
    sb_known = panel1[(panel1["entry_year_sb"].notna()) & (panel1["is_bsgs"] == 0)].copy()
    sb_known_clean = sb_known.dropna(subset=["invention_patent_grant", "fudan_innov_index", "base_log_gdp_pc", "base_tertiary"]).copy()

    n_sb_treated = sb_known_clean[sb_known_clean["g_sb_2021"].notna()]["city_id4"].nunique()
    n_sb_never = sb_known_clean[sb_known_clean["g_sb_2021"].isna()]["city_id4"].nunique()
    print(f"=== 真实先导样本（星巴克已知首店年份，剔除北上广深）===")
    print(f"总城市数 = {sb_known_clean['city_id4'].nunique()} （2010–2021处理城市 = {n_sb_treated}，2022+未处理对照 = {n_sb_never}）")
    print("队列分布:")
    print(sb_known_clean.drop_duplicates("city_id4")["entry_year_sb"].value_counts().sort_index().to_string())

    covs = ["base_log_gdp_pc", "base_tertiary"]

    results = []
    es_store = {}

    # 1. 星巴克 → 发明专利授权（无协变量 vs 含基期协变量×年 FE）
    for label, use_covs in [("无协变量", ()), ("含基期协变量×年FE", covs)]:
        es, s = did.sun_abraham_event_study(
            sb_known_clean, "invention_patent_grant", "g_sb_2021", "city_id4", "year", base_covs=use_covs, k_min=-4, k_max=5
        )
        if use_covs:
            es_store["sb_inv"] = es
            es.to_csv(TAB_DIR / "real_es_sb_inv_cov.csv", index=False, encoding="utf-8-sig")
        else:
            es.to_csv(TAB_DIR / "real_es_sb_inv_nocov.csv", index=False, encoding="utf-8-sig")
        results.append({
            "model": f"SB→发明专利授权 (IW, {label}, k=0..2)",
            "coef": s["att_k0_2"], "se": s["att_k0_2_se"], "p": s["att_k0_2_p"],
            "pretrend_p": s["pretrend_p"], "n_obs": s["n_obs"], "n_units": s["n_units"],
        })

    # 2. 星巴克 → 复旦城市创新指数（无协变量 vs 含基期协变量×年 FE）
    for label, use_covs in [("无协变量", ()), ("含基期协变量×年FE", covs)]:
        es, s = did.sun_abraham_event_study(
            sb_known_clean, "fudan_innov_index", "g_sb_2021", "city_id4", "year", base_covs=use_covs, k_min=-4, k_max=5
        )
        if use_covs:
            es_store["sb_fudan"] = es
            es.to_csv(TAB_DIR / "real_es_sb_fudan_cov.csv", index=False, encoding="utf-8-sig")
        results.append({
            "model": f"SB→复旦创新指数 (IW, {label}, k=0..2)",
            "coef": s["att_k0_2"], "se": s["att_k0_2_se"], "p": s["att_k0_2_p"],
            "pretrend_p": s["pretrend_p"], "n_obs": s["n_obs"], "n_units": s["n_units"],
        })

    # 3. 星巴克 → 实用新型专利授权（对照，含基期协变量）
    es_util, s_util = did.sun_abraham_event_study(
        sb_known_clean, "utility_patent_grant", "g_sb_2021", "city_id4", "year", base_covs=covs, k_min=-4, k_max=5
    )
    results.append({
        "model": "SB→实用新型专利 (IW, 含基期协变量, k=0..2)",
        "coef": s_util["att_k0_2"], "se": s_util["att_k0_2_se"], "p": s_util["att_k0_2_p"],
        "pretrend_p": s_util["pretrend_p"], "n_obs": s_util["n_obs"], "n_units": s_util["n_units"],
    })

    # 4. 星巴克 PPML & TWFE 静态参照
    ppml_inv = did.ppml_did(sb_known_clean, "invention_patent_grant", "g_sb_2021", "city_id4", "year")
    results.append({
        "model": "SB→发明专利授权 (PPML-TWFE, 静态)",
        "coef": ppml_inv["ppml_coef"], "se": ppml_inv["ppml_se"], "p": ppml_inv["ppml_p"],
        "pretrend_p": np.nan, "n_obs": ppml_inv["n_obs"], "n_units": sb_known_clean["city_id4"].nunique(),
    })
    twfe_inv = run_twfe_static(sb_known_clean, "invention_patent_grant", "g_sb_2021", "city_id4", "year")
    results.append({
        "model": "SB→发明专利授权 (OLS-TWFE, 静态)",
        "coef": twfe_inv["coef"], "se": twfe_inv["se"], "p": twfe_inv["p"],
        "pretrend_p": np.nan, "n_obs": twfe_inv["n_obs"], "n_units": twfe_inv["n_units"],
    })

    # 5. 瑞幸条件增量模型（星巴克≤2015已在场的城市中：对比 2018-2019 瑞幸已进入 vs 尚未进入的已知城市）
    lk_elig = panel1[
        (panel1["is_bsgs"] == 0)
        & (panel1["entry_year_sb"].notna())
        & (panel1["entry_year_sb"] <= 2015)
        & (panel1["entry_year_lk"].notna())  # 仅用已知瑞幸进入年份的城市（not-yet-treated 作对照）
    ].dropna(subset=["invention_patent_grant", "fudan_innov_index"]).copy()
    # 同时纳入“星巴克<=2015已在场但瑞幸到2022才进入(如银川2022)”的 city
    lk_elig["g_lk_2021"] = lk_elig["entry_year_lk"].where(lk_elig["entry_year_lk"] <= 2021, np.nan)
    print(f"\n=== 瑞幸条件增量样本（星巴克≤2015已在场，且瑞幸年份已知）===")
    print("城市数:", lk_elig["city_id4"].nunique(), "| 瑞幸队列:", lk_elig.drop_duplicates("city_id4")["entry_year_lk"].value_counts().sort_index().to_dict())

    # 仅保留有至少 1 年对照窗口（用 2018 瑞幸对比 2019+ 尚未进城的城市）
    es_lk, s_lk = did.sun_abraham_event_study(
        lk_elig, "invention_patent_grant", "g_lk_2021", "city_id4", "year", base_covs=(), k_min=-4, k_max=2
    )
    es_store["lk_inv_cond"] = es_lk
    es_lk.to_csv(TAB_DIR / "real_es_lk_cond_inv.csv", index=False, encoding="utf-8-sig")
    results.append({
        "model": "LK条件增量→发明专利授权 (IW, k=0..2)",
        "coef": s_lk["att_k0_2"], "se": s_lk["att_k0_2_se"], "p": s_lk["att_k0_2_p"],
        "pretrend_p": s_lk["pretrend_p"], "n_obs": s_lk["n_obs"], "n_units": s_lk["n_units"],
    })

    es_lk_f, s_lk_f = did.sun_abraham_event_study(
        lk_elig, "fudan_innov_index", "g_lk_2021", "city_id4", "year", base_covs=(), k_min=-4, k_max=2
    )
    results.append({
        "model": "LK条件增量→复旦创新指数 (IW, k=0..2)",
        "coef": s_lk_f["att_k0_2"], "se": s_lk_f["att_k0_2_se"], "p": s_lk_f["att_k0_2_p"],
        "pretrend_p": s_lk_f["pretrend_p"], "n_obs": s_lk_f["n_obs"], "n_units": s_lk_f["n_units"],
    })

    # 6. 补充：用 34447935（2011–2022，多 1 年 2022）看星巴克与瑞幸对“绿色发明专利申请/授权”
    sb2 = panel2[(panel2["entry_year_sb"].notna()) & (panel2["is_bsgs"] == 0)].dropna(subset=["green_invention_grant"]).copy()
    twfe_g = run_twfe_static(sb2, "green_invention_grant", "g_sb_2022", "city_id", "year")
    results.append({
        "model": "SB→绿色发明专利授权 (2011-22, OLS-TWFE)",
        "coef": twfe_g["coef"], "se": twfe_g["se"], "p": twfe_g["p"],
        "pretrend_p": np.nan, "n_obs": twfe_g["n_obs"], "n_units": twfe_g["n_units"],
    })

    # 7. 随机化置换安慰剂（星巴克 → 发明专利授权，500次）
    true_c, perm_c = did.permutation_placebo(
        sb_known_clean, "invention_patent_grant", "g_sb_2021", "city_id4", "year", n_perm=500, seed=2026
    )
    perm_p = float(np.mean(np.abs(perm_c) >= abs(true_c)))
    did.plot_permutation(true_c, perm_c, FIG_DIR / "fig3_real_permutation_sb_inv.png", title_suffix="（真实先导数据）")

    # 保存汇总表与主图
    res_df = pd.DataFrame(results)
    res_df.to_csv(TAB_DIR / "real_first_pass_did_summary.csv", index=False, encoding="utf-8-sig")
    plot_real_results(es_store, FIG_DIR / "fig2_real_first_pass_event_study.png")

    print("\n=== 真实先导数据 DID 试算结果汇总 ===")
    print(res_df.to_string(index=False))
    print(f"\n星巴克→发明专利授权 500次随机化置换 p = {perm_p:.4f} (真实静态TWFE={true_c:.4f})")

    # 打印无协变量与有协变量完整动态系数，供肉眼检查事前趋势！
    print("\n--- 动态系数：星巴克 → log(发明专利授权+1) [含基期协变量×年FE] ---")
    print(es_store["sb_inv"].to_string(index=False))
    print("\n--- 动态系数：星巴克 → log(复旦创新指数+1) [含基期协变量×年FE] ---")
    print(es_store["sb_fudan"].to_string(index=False))
    print("\n--- 动态系数：瑞幸条件增量 → log(发明专利授权+1) [无协变量] ---")
    print(es_store["lk_inv_cond"].to_string(index=False))


if __name__ == "__main__":
    main()
