"""
02_did_estimation.py
“坐下来聊，还是拿了就走？”——交错 DID 估计主脚本（v2 修正版）

核心功能：
1. Sun & Abraham (2021) 交互权重 (IW) 事件研究估计量（避免 TWFE 负权重）
   - 仅使用 not-yet-treated / never-treated 作为对照组
   - 协变量使用基期值 × 年份固定效应（避免时变“坏控制”）
   - 聚类稳健标准误（聚类至城市；升级轨 B 可聚类至区县/城市）
2. 事前趋势联合 Wald 检验（H0: beta_k = 0 for all k < -1）
3. PPML（泊松伪极大似然）稳健性检验（处理三四线城市零值）
4. 双品牌条件增量模型（在星巴克早已在场的城市中检验瑞幸首店增量）
5. 随机化置换安慰剂检验（默认 500 次）
6. --smoke-test 模式：仅用合成数据验证脚本全流程可运行，结果写入 outputs/smoke_test/，严禁当作真实结论

用法示例：
  python code/02_did_estimation.py --smoke-test
  python code/02_did_estimation.py --panel data/city_panel.csv --unit-col city_id --year-col year --y-col new_tech_firms
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent


def configure_chinese_font() -> None:
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def make_synthetic_panel(seed: int = 42) -> pd.DataFrame:
    """生成合成面板数据，仅用于端到端代码冒烟测试（非真实数据）。"""
    rng = np.random.default_rng(seed)
    n_cities = 120
    years = np.arange(2010, 2024)

    rows = []
    for cid in range(1, n_cities + 1):
        # 分配星巴克进入队列：部分 never-treated (NaN)
        sb_g = rng.choice([2011, 2012, 2013, 2014, 2015, 2016, 2018, np.nan], p=[0.1, 0.12, 0.12, 0.14, 0.12, 0.1, 0.1, 0.2])
        # 分配瑞幸进入队列：分两波（2018-2019 核心、2021-2022 下沉）或 never-treated
        if not np.isnan(sb_g) and sb_g <= 2015:
            lk_g = rng.choice([2018, 2019, 2021, 2022, np.nan], p=[0.18, 0.27, 0.2, 0.2, 0.15])
        else:
            lk_g = rng.choice([2021, 2022, np.nan], p=[0.2, 0.25, 0.55])

        alpha_c = rng.normal(4.2, 0.8)
        base_gdp = rng.normal(10.5, 0.4)
        base_pop = rng.normal(5.8, 0.5)
        base_col = rng.normal(150, 60)

        for y in years:
            gamma_t = 0.08 * (y - 2010)
            sb_eff = 0.0
            if not np.isnan(sb_g) and y >= sb_g:
                k = y - sb_g
                sb_eff = 0.05 + 0.025 * min(k, 4)
            lk_eff = 0.0
            if not np.isnan(lk_g) and y >= lk_g:
                lk_eff = 0.015  # 合成测试设定较小的瑞幸效应

            mu = alpha_c + gamma_t + 0.02 * (y - 2010) * (base_gdp - 10.5) + sb_eff + lk_eff + rng.normal(0, 0.15)
            tech_cnt = int(rng.poisson(max(np.exp(mu), 1.0)))
            rows.append(
                {
                    "city_id": f"SYN_{cid:03d}",
                    "year": int(y),
                    "entry_year_sb": sb_g,
                    "entry_year_lk": lk_g,
                    "new_tech_firms": tech_cnt,
                    "base_log_gdp_pc": base_gdp,
                    "base_log_pop": base_pop,
                    "base_college_per10k": base_col,
                    "is_bsgs": 0,
                }
            )
    return pd.DataFrame(rows)


def _demean_two_way(df: pd.DataFrame, cols: list[str], unit_col: str, year_col: str) -> pd.DataFrame:
    """对低维度固定效应做精确交替投影去均值（适合城市-年份面板）。"""
    out = df[cols].astype(float).copy()
    u_idx = df[unit_col].to_numpy()
    t_idx = df[year_col].to_numpy()
    for _ in range(40):
        prev = out.to_numpy().copy()
        out = out - out.groupby(u_idx, sort=False).transform("mean")
        out = out - out.groupby(t_idx, sort=False).transform("mean")
        if np.max(np.abs(out.to_numpy() - prev)) < 1e-10:
            break
    return out


def sun_abraham_event_study(
    df: pd.DataFrame,
    y_col: str,
    cohort_col: str,
    unit_col: str,
    year_col: str,
    base_covs: Iterable[str] = (),
    k_min: int = -4,
    k_max: int = 5,
    ref_k: int = -1,
    log1p: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Sun & Abraham (2021) 交互权重 (IW) 事件研究：
    1. 对每个 (cohort g, rel_time k) 放入独立虚拟变量（剔除 k=ref_k，以及 never-treated）；
       超出 [k_min, k_max] 的时期分别归入 cohort-specific bin（或只估计窗口内并保留全部样本 FE）。
    2. 仅保留 cohort 内在观测窗口里同时有事前/基准期的有效队列，对照组为 never-treated 与尚未处理的城市。
    3. 按各相对时期内有效队列的观测占比加权汇总 beta_k，并传播城市聚类协方差矩阵。
    """
    work = df.copy()
    work["y_est"] = np.log1p(work[y_col].clip(lower=0)) if log1p else work[y_col].astype(float)
    min_y, max_y = int(work[year_col].min()), int(work[year_col].max())

    # 标记有效处理队列（必须在样本期内发生处理，且有 ref_k 基期）
    g_raw = pd.to_numeric(work[cohort_col], errors="coerce")
    work["_g"] = g_raw
    valid_cohorts = sorted(
        int(g)
        for g in g_raw.dropna().unique()
        if (min_y < int(g) <= max_y) and ((int(g) + ref_k) >= min_y)
    )

    # 剔除样本期前已处理单位（always-treated）
    is_always = g_raw.notna() & (g_raw <= min_y)
    work = work.loc[~is_always].copy()

    # 若存在样本期内未处理单位（never-treated），全部队列可用；否则剔除最早队列或仅保留有未处理对照时期的观测
    has_never = work["_g"].isna().any()
    if not has_never:
        last_g = int(work["_g"].max())
        work = work.loc[work[year_col] < last_g].copy()
        valid_cohorts = [g for g in valid_cohorts if g < last_g]

    # 构造 cohort × rel_time 饱和交互项（一次 concat 避免 DataFrame 碎片化）
    inter_dict: dict[str, np.ndarray] = {}
    inter_cols: list[str] = []
    meta: list[tuple[str, int, int]] = []  # (col_name, g, k)
    for g in valid_cohorts:
        g_mask = work["_g"] == g
        rel = work[year_col] - g
        for k in sorted(rel[g_mask].unique()):
            k = int(k)
            if k == ref_k:
                continue
            cname = f"__d_g{g}_k{k}"
            inter_dict[cname] = (g_mask & (rel == k)).astype(float).to_numpy()
            inter_cols.append(cname)
            meta.append((cname, g, k))

    # 基期协变量 × 年份虚拟变量（避免时变坏控制）
    cov_dict: dict[str, np.ndarray] = {}
    cov_cols: list[str] = []
    for c in base_covs:
        if c not in work.columns or work[c].isna().all():
            continue
        c_centered = work[c] - work[c].mean()
        for y in sorted(work[year_col].unique())[1:]:
            cname = f"__cov_{c}_{y}"
            cov_dict[cname] = (c_centered * (work[year_col] == y).astype(float)).to_numpy()
            cov_cols.append(cname)

    if not inter_cols:
        raise ValueError(f"{cohort_col}: 没有足够的交错处理队列可估计事件研究。")

    extra_df = pd.DataFrame({**inter_dict, **cov_dict}, index=work.index)
    work = pd.concat([work, extra_df], axis=1)

    reg_cols = ["y_est"] + inter_cols + cov_cols
    dm = _demean_two_way(work, reg_cols, unit_col, year_col)
    y_dm = dm["y_est"].to_numpy()
    X_dm = dm[inter_cols + cov_cols].to_numpy()

    model = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": work[unit_col].to_numpy()})

    # 聚合至相对时期 k ∈ [k_min, k_max]
    records = []
    w_matrix_rows = []
    ks_all = []

    for k in range(k_min, k_max + 1):
        if k == ref_k:
            records.append({"k": k, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_cohorts": 0, "n_obs": 0})
            continue
        matches = [(cn, g) for cn, g, kk in meta if kk == k]
        if not matches:
            continue
        counts = np.array([work[cn].sum() for cn, _ in matches], dtype=float)
        if counts.sum() <= 0:
            continue
        weights = counts / counts.sum()
        w_vec = np.zeros(len(inter_cols + cov_cols))
        for (cn, _), w in zip(matches, weights):
            w_vec[inter_cols.index(cn)] = w
        coef = float(w_vec @ model.params)
        var = float(w_vec @ model.cov_params() @ w_vec)
        se = float(np.sqrt(max(var, 0.0)))
        records.append(
            {
                "k": k,
                "coef": coef,
                "se": se,
                "ci_low": coef - 1.96 * se,
                "ci_high": coef + 1.96 * se,
                "n_cohorts": len(matches),
                "n_obs": int(counts.sum()),
            }
        )
        w_matrix_rows.append(w_vec)
        ks_all.append(k)

    es_df = pd.DataFrame(records).sort_values("k").reset_index(drop=True)

    # 事前趋势联合 Wald 检验 (k < ref_k)
    pre_rows = [row for row, kk in zip(w_matrix_rows, ks_all) if kk < ref_k]
    pre_p = np.nan
    pre_stat = np.nan
    if pre_rows:
        R = np.vstack(pre_rows)
        b_pre = R @ model.params
        V_pre = R @ model.cov_params() @ R.T
        try:
            pre_stat = float(b_pre @ np.linalg.pinv(V_pre) @ b_pre)
            pre_p = float(1.0 - stats.chi2.cdf(pre_stat, df=len(pre_rows)))
        except np.linalg.LinAlgError:
            pass

    # Post 平均效应 (k ∈ [0, 2] 共同可比窗口)
    post_rows = [row for row, kk in zip(w_matrix_rows, ks_all) if 0 <= kk <= 2]
    att_0_2, att_0_2_se, att_0_2_p = np.nan, np.nan, np.nan
    if post_rows:
        w_post = np.mean(np.vstack(post_rows), axis=0)
        att_0_2 = float(w_post @ model.params)
        att_0_2_se = float(np.sqrt(max(float(w_post @ model.cov_params() @ w_post), 0.0)))
        if att_0_2_se > 0:
            att_0_2_p = float(2 * (1 - stats.norm.cdf(abs(att_0_2 / att_0_2_se))))

    summary = {
        "n_obs": int(len(work)),
        "n_units": int(work[unit_col].nunique()),
        "n_cohorts": len(valid_cohorts),
        "cohorts": valid_cohorts,
        "has_never_treated": bool(has_never),
        "pretrend_chi2": pre_stat,
        "pretrend_p": pre_p,
        "att_k0_2": att_0_2,
        "att_k0_2_se": att_0_2_se,
        "att_k0_2_p": att_0_2_p,
    }
    return es_df, summary


def ppml_did(
    df: pd.DataFrame,
    y_col: str,
    cohort_col: str,
    unit_col: str,
    year_col: str,
) -> dict:
    """简单交错 TWFE-PPML（处理零值），聚类到城市。"""
    work = df.copy()
    min_y = int(work[year_col].min())
    g = pd.to_numeric(work[cohort_col], errors="coerce")
    work = work.loc[~(g.notna() & (g <= min_y))].copy()
    g = pd.to_numeric(work[cohort_col], errors="coerce")
    work["post"] = (g.notna() & (work[year_col] >= g)).astype(float)

    # 若无 never-treated，去掉全处理尾期
    if not g.isna().any():
        work = work.loc[work[year_col] < int(g.max())].copy()

    u_dummies = pd.get_dummies(work[unit_col], prefix="u", drop_first=True, dtype=float)
    t_dummies = pd.get_dummies(work[year_col], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=work.index, name="const"), work[["post"]], u_dummies, t_dummies], axis=1)
    y = work[y_col].clip(lower=0).astype(float)

    glm = sm.GLM(y, X, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": work[unit_col].to_numpy()}, maxiter=100
    )
    return {
        "ppml_coef": float(glm.params["post"]),
        "ppml_se": float(glm.bse["post"]),
        "ppml_p": float(glm.pvalues["post"]),
        "n_obs": int(len(work)),
    }


def conditional_incremental_luckin(
    df: pd.DataFrame,
    y_col: str,
    unit_col: str,
    year_col: str,
    min_gap_years: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """
    v2 核心对比：限定在“星巴克早已进入（早于瑞幸至少 min_gap_years 年，或瑞幸未进但星巴克早期已在场）”
    的城市样本中，检验瑞幸首店进入的增量效应。
    """
    work = df.copy()
    sb = pd.to_numeric(work["entry_year_sb"], errors="coerce")
    lk = pd.to_numeric(work["entry_year_lk"], errors="coerce")

    eligible = (sb.notna()) & (sb <= 2015) & (lk.isna() | ((lk - sb) >= min_gap_years))
    sub = work.loc[eligible].copy()
    return sun_abraham_event_study(
        sub,
        y_col=y_col,
        cohort_col="entry_year_lk",
        unit_col=unit_col,
        year_col=year_col,
        k_min=-4,
        k_max=4,
    )


def permutation_placebo(
    df: pd.DataFrame,
    y_col: str,
    cohort_col: str,
    unit_col: str,
    year_col: str,
    n_perm: int = 200,
    seed: int = 2026,
) -> tuple[float, np.ndarray]:
    """随机打乱各城市的进入年份，计算 TWFE 静态 post 系数分布。"""
    rng = np.random.default_rng(seed)
    work = df.copy()
    min_y = int(work[year_col].min())
    g_raw = pd.to_numeric(work[cohort_col], errors="coerce")
    work = work.loc[~(g_raw.notna() & (g_raw <= min_y))].copy()
    work["y_est"] = np.log1p(work[y_col].clip(lower=0))
    y_dm = _demean_two_way(work, ["y_est"], unit_col, year_col)["y_est"].to_numpy()

    units = work[[unit_col, cohort_col]].drop_duplicates(subset=[unit_col]).reset_index(drop=True)
    unit_g = pd.to_numeric(units[cohort_col], errors="coerce").to_numpy()
    u_codes = pd.Categorical(work[unit_col], categories=units[unit_col]).codes
    yr_vals = work[year_col].to_numpy()

    def _twfe_coef(g_vec: np.ndarray) -> float:
        g_obs = g_vec[u_codes]
        post = (np.isfinite(g_obs) & (yr_vals >= g_obs)).astype(float)
        tmp = pd.DataFrame({"p": post, "u": work[unit_col].to_numpy(), "t": yr_vals})
        p_dm = _demean_two_way(tmp, ["p"], "u", "t")["p"].to_numpy()
        denom = float(np.dot(p_dm, p_dm))
        return float(np.dot(p_dm, y_dm) / denom) if denom > 1e-12 else 0.0

    true_coef = _twfe_coef(unit_g)
    perm_coefs = np.array([_twfe_coef(rng.permutation(unit_g)) for _ in range(n_perm)])
    return true_coef, perm_coefs


def plot_comparison(
    es_sb: pd.DataFrame,
    es_lk: pd.DataFrame,
    out_path: Path,
    title_suffix: str = "",
) -> None:
    configure_chinese_font()
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=200)
    fig.patch.set_facecolor("white")

    ax.axhline(0, color="#374151", linewidth=0.9)
    ax.axvline(-0.5, color="#9CA3AF", linestyle="--", linewidth=0.9)
    ax.axvspan(-0.15, 2.15, color="#FEF3C7", alpha=0.45, zorder=0, label="共同可比窗口 (k = 0…+2)")

    ax.errorbar(
        es_sb["k"] - 0.08,
        es_sb["coef"],
        yerr=1.96 * es_sb["se"],
        fmt="o-",
        color="#00704A",
        capsize=3.5,
        linewidth=1.8,
        label="星巴克首店 (坐下来聊)",
    )
    ax.errorbar(
        es_lk["k"] + 0.08,
        es_lk["coef"],
        yerr=1.96 * es_lk["se"],
        fmt="s--",
        color="#1D4ED8",
        capsize=3.5,
        linewidth=1.8,
        label="瑞幸首店 (条件增量 / 拿了就走)",
    )

    ax.set_xlabel("相对首店进入年份 k（k = −1 为基准）")
    ax.set_ylabel("对数创业指标效应（95% 置信区间）")
    ax.set_title(f"星巴克 vs 瑞幸事件研究对比{title_suffix}", fontsize=11.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_permutation(true_coef: float, perm_coefs: np.ndarray, out_path: Path, title_suffix: str = "") -> None:
    configure_chinese_font()
    p_val = float(np.mean(np.abs(perm_coefs) >= abs(true_coef)))
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
    fig.patch.set_facecolor("white")

    ax.hist(perm_coefs, bins=25, color="#CBD5E1", edgecolor="white", density=True, label="随机置换安慰剂分布")
    ax.axvline(true_coef, color="#DC2626", linewidth=2.0, linestyle="--", label=f"真实估计值 = {true_coef:.3f}\n双侧置换 p = {p_val:.3f}")
    ax.set_xlabel("安慰剂静态 DID 系数")
    ax.set_ylabel("密度")
    ax.set_title(f"星巴克进入年份随机化置换检验{title_suffix}", fontsize=11, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Staggered DID estimation pipeline (v2).")
    parser.add_argument("--smoke-test", action="store_true", help="Run end-to-end check on synthetic data ONLY.")
    parser.add_argument("--panel", type=str, default=str(ROOT / "data" / "city_panel.csv"))
    parser.add_argument("--unit-col", type=str, default="city_id")
    parser.add_argument("--year-col", type=str, default="year")
    parser.add_argument("--y-col", type=str, default="new_tech_firms")
    parser.add_argument("--n-perm", type=int, default=200)
    args = parser.parse_args()

    if args.smoke_test:
        df = make_synthetic_panel()
        fig_dir = ROOT / "outputs" / "smoke_test"
        tab_dir = ROOT / "outputs" / "smoke_test"
        suffix = "（合成数据管道测试，非真实结论）"
        print("[SMOKE TEST] 使用合成面板验证代码管道，输出仅存入 outputs/smoke_test/ ...")
    else:
        panel_path = Path(args.panel)
        if not panel_path.exists():
            raise FileNotFoundError(
                f"未找到真实面板文件：{panel_path}\n"
                "请先按 data/cnrds_extraction_checklist.md 提取数据并保存为 data/city_panel.csv，"
                "或先运行：python code/02_did_estimation.py --smoke-test"
            )
        df = pd.read_csv(panel_path)
        fig_dir = ROOT / "outputs" / "figures"
        tab_dir = ROOT / "outputs" / "tables"
        suffix = ""

    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    if "is_bsgs" in df.columns:
        df = df.loc[df["is_bsgs"] != 1].copy()

    covs = [c for c in ["base_log_gdp_pc", "base_log_pop", "base_college_per10k"] if c in df.columns]

    es_sb, sum_sb = sun_abraham_event_study(
        df, y_col=args.y_col, cohort_col="entry_year_sb", unit_col=args.unit_col, year_col=args.year_col, base_covs=covs
    )
    es_lk, sum_lk = conditional_incremental_luckin(
        df, y_col=args.y_col, unit_col=args.unit_col, year_col=args.year_col, min_gap_years=3
    )
    ppml_sb = ppml_did(df, y_col=args.y_col, cohort_col="entry_year_sb", unit_col=args.unit_col, year_col=args.year_col)
    true_c, perm_c = permutation_placebo(
        df, y_col=args.y_col, cohort_col="entry_year_sb", unit_col=args.unit_col, year_col=args.year_col, n_perm=args.n_perm
    )

    summary_rows = [
        {"model": "Starbucks_IW_DID (k=0..2)", "coef": sum_sb["att_k0_2"], "se": sum_sb["att_k0_2_se"], "p": sum_sb["att_k0_2_p"], "pretrend_p": sum_sb["pretrend_p"], "n_obs": sum_sb["n_obs"], "n_units": sum_sb["n_units"]},
        {"model": "Luckin_Cond_Incr_IW (k=0..2)", "coef": sum_lk["att_k0_2"], "se": sum_lk["att_k0_2_se"], "p": sum_lk["att_k0_2_p"], "pretrend_p": sum_lk["pretrend_p"], "n_obs": sum_lk["n_obs"], "n_units": sum_lk["n_units"]},
        {"model": "Starbucks_PPML_TWFE", "coef": ppml_sb["ppml_coef"], "se": ppml_sb["ppml_se"], "p": ppml_sb["ppml_p"], "pretrend_p": np.nan, "n_obs": ppml_sb["n_obs"], "n_units": sum_sb["n_units"]},
    ]
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(tab_dir / "did_summary.csv", index=False, encoding="utf-8-sig")
    es_sb.to_csv(tab_dir / "event_study_starbucks.csv", index=False, encoding="utf-8-sig")
    es_lk.to_csv(tab_dir / "event_study_luckin_cond.csv", index=False, encoding="utf-8-sig")

    plot_comparison(es_sb, es_lk, fig_dir / "fig2_event_study_comparison.png", title_suffix=suffix)
    plot_permutation(true_c, perm_c, fig_dir / "fig3_permutation_placebo.png", title_suffix=suffix)

    print("\n=== 估计汇总 ===")
    print(sum_df.to_string(index=False))
    print(f"\n置换检验双侧 p 值 = {np.mean(np.abs(perm_c) >= abs(true_c)):.4f}")
    print(f"结果已保存至：{tab_dir}")


if __name__ == "__main__":
    main()
