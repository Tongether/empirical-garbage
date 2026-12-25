"""
04_deadline_mechanism.py
检验核心行为机制假说：
  “3A 大作挤出的是没有硬 deadline 的拖延型自我提升（写简历/学编程/看高数），
   挤不动有硬 deadline 的外部承诺任务（面试/报税/护照/房贷/合同）。”

包含：
1. 三组共 30 个词条（软拖延 10 个 vs 硬截止 8 个 vs 中性安慰剂 12 个），全部在 9 款干净大作上跑预设 3 周窗口 (k=0..+2 vs k=-4..-1)
2. Benjamini–Hochberg (BH/FDR) 多重检验校正
3. 组间差异检验（Welch t-test + Mann-Whitney U）
4. GitHub +12.6% 异动逐游戏拆解与尖峰日排查
5. 生成核心机制对比图 fig5_deadline_vs_procrastination.png
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wikimedia_daily_v3.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

spec = importlib.util.spec_from_file_location("zm", ROOT / "code" / "02_zelda_full_battery.py")
zm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zm)

GROUPS = [
    # 软拖延 / 自我提升型 (Flexible / Self-paced)
    ("resume_en", "Résumé (写简历)", "soft"),
    ("cv_en", "CV (履历)", "soft"),
    ("cover_letter_en", "Cover letter (求职信)", "soft"),
    ("python_en", "Python", "soft"),
    ("js_en", "JavaScript", "soft"),
    ("sql_en", "SQL", "soft"),
    ("ml_en", "Machine learning", "soft"),
    ("calc_en", "Calculus (微积分)", "soft"),
    ("linalg_en", "Linear algebra (线代)", "soft"),
    ("pfin_en", "Personal finance (理财)", "soft"),
    # 硬截止 / 外部日程绑定 (Hard-deadline / Committed)
    ("interview_en", "Job interview (面试)", "hard"),
    ("tax_en", "Tax (报税)", "hard"),
    ("passport_en", "Passport (护照)", "hard"),
    ("mortgage_en", "Mortgage (房贷)", "hard"),
    ("contract_en", "Contract (合同)", "hard"),
    ("lease_en", "Lease (租约)", "hard"),
    ("court_en", "Court (法院)", "hard"),
    ("visa_en", "Visa (签证)", "hard"),
    # 纯中性安慰剂 (12 个)
    ("arthritis_en", "Arthritis (关节炎)", "placebo"),
    ("diabetes_en", "Diabetes (糖尿病)", "placebo"),
    ("photo_en", "Photosynthesis (光合作用)", "placebo"),
    ("volcano_en", "Volcano (火山)", "placebo"),
    ("penguin_en", "Penguin (企鹅)", "placebo"),
    ("potato_en", "Potato (土豆)", "placebo"),
    ("jupiter_en", "Jupiter (木星)", "placebo"),
    ("oxygen_en", "Oxygen (氧气)", "placebo"),
    ("ren_en", "Renaissance (文艺复兴)", "placebo"),
    ("eiffel_en", "Eiffel Tower (埃菲尔铁塔)", "placebo"),
    ("giraffe_en", "Giraffe (长颈鹿)", "placebo"),
    ("piano_en", "Piano (钢琴)", "placebo"),
]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def est_3week(raw: pd.DataFrame, total_df: pd.DataFrame, key: str, games: list[tuple]) -> dict:
    stk = zm.build_stacked_panel(raw, total_df, key, games)
    work = stk.copy().sort_values(["episode", "rel_day"]).reset_index(drop=True)
    work["post_0_2"] = ((work["treated"] == 1) & (work["rel_week"].isin([0, 1, 2]))).astype(float)
    work["post_3"] = ((work["treated"] == 1) & (work["rel_week"] == 3)).astype(float)
    work["g_rw"] = work["game_id"] + "_" + work["rel_week"].astype(str)

    dm = work[["log_y", "post_0_2", "post_3"]].astype(float).copy()
    g1, g2, g3 = work["episode"].to_numpy(), work["g_rw"].to_numpy(), work["dow"].to_numpy()
    for _ in range(60):
        prev = dm.to_numpy().copy()
        dm = dm - dm.groupby(g1, sort=False).transform("mean")
        dm = dm - dm.groupby(g2, sort=False).transform("mean")
        dm = dm - dm.groupby(g3, sort=False).transform("mean")
        if np.max(np.abs(dm.to_numpy() - prev)) < 1e-10:
            break

    wc = (work["episode"] + "_w" + work["rel_week"].astype(str)).to_numpy()
    m = sm.OLS(dm["log_y"].to_numpy(), dm[["post_0_2", "post_3"]].to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": wc}
    )
    return {
        "coef": float(m.params[0]),
        "se": float(m.bse[0]),
        "p": float(m.pvalues[0]),
        "k3_coef": float(m.params[1]),
        "k3_p": float(m.pvalues[1]),
        "n_obs": len(work),
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA_PATH)
    raw["date"] = pd.to_datetime(raw["date"])
    total_df = raw[raw["series"] == "en_wiki_total"][["date", "views"]].rename(columns={"views": "total_views"})

    rows = []
    for key, label, grp in GROUPS:
        res = est_3week(raw, total_df, key, zm.CLEAN_GAMES)
        rows.append({"series": key, "label": label, "group": grp, **res})
    df = pd.DataFrame(rows)
    df["q_fdr"] = bh_fdr(df["p"].to_numpy())
    df.to_csv(TAB_DIR / "zelda_deadline_mechanism_30items.csv", index=False, encoding="utf-8-sig")

    print("=== [1] 30 个词条 3 周通关窗口 (k=0..+2 vs k=-4..-1) 完整结果 ===")
    print(df[["label", "group", "coef", "se", "p", "q_fdr", "k3_coef"]].round(4).to_string(index=False))

    # 组间汇总与统计检验
    print("\n=== [2] 三组均值与组间检验 ===")
    grp_sum = df.groupby("group")["coef"].agg(["count", "mean", "median", "std"])
    grp_sum["share_negative"] = df.groupby("group")["coef"].apply(lambda s: float((s < 0).mean()))
    print(grp_sum.round(4).to_string())

    soft = df[df["group"] == "soft"]["coef"].to_numpy()
    hard = df[df["group"] == "hard"]["coef"].to_numpy()
    plac = df[df["group"] == "placebo"]["coef"].to_numpy()
    print(f"Welch t (soft vs hard)    : diff={soft.mean()-hard.mean():+.4f}, t={stats.ttest_ind(soft, hard, equal_var=False).statistic:+.3f}, p={stats.ttest_ind(soft, hard, equal_var=False).pvalue:.4f}")
    print(f"Welch t (soft vs placebo) : diff={soft.mean()-plac.mean():+.4f}, t={stats.ttest_ind(soft, plac, equal_var=False).statistic:+.3f}, p={stats.ttest_ind(soft, plac, equal_var=False).pvalue:.4f}")
    print(f"Welch t (hard vs placebo) : diff={hard.mean()-plac.mean():+.4f}, t={stats.ttest_ind(hard, plac, equal_var=False).statistic:+.3f}, p={stats.ttest_ind(hard, plac, equal_var=False).pvalue:.4f}")
    print(f"Mann-Whitney U (soft<plac): p={stats.mannwhitneyu(soft, plac, alternative='less').pvalue:.4f}")
    print(f"Mann-Whitney U (soft<hard): p={stats.mannwhitneyu(soft, hard, alternative='less').pvalue:.4f}")

    # [3] 排查 GitHub +12.6% 到底是哪款游戏/哪天搞的鬼！
    print("\n=== [3] GitHub +12.6% 异动逐游戏拆解 ===")
    gh_rows = []
    for g in zm.CLEAN_GAMES:
        r = est_3week(raw, total_df, "github_en", [g])
        gh_w = raw[(raw["series"] == "github_en") & (raw["date"] >= pd.Timestamp(g[2])) & (raw["date"] <= pd.Timestamp(g[2]) + pd.Timedelta(days=20))]
        top = gh_w.sort_values("views", ascending=False).iloc[0]
        gh_rows.append({"game": g[1], "release": g[2], "k0_2_coef": r["coef"], "p": r["p"], "peak_date": top["date"].strftime("%Y-%m-%d"), "peak_views": int(top["views"])})
    gh_df = pd.DataFrame(gh_rows)
    gh_df.to_csv(TAB_DIR / "github_anomaly_audit.csv", index=False, encoding="utf-8-sig")
    print(gh_df.round(4).to_string(index=False))

    # [4] 绘制 fig5：软拖延 vs 硬承诺 vs 12个中性安慰剂
    zm.configure_chinese_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 7.6), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("white")

    order_map = {"soft": 0, "hard": 1, "placebo": 2}
    pdf = df.assign(_go=df["group"].map(order_map)).sort_values(["_go", "coef"], ascending=[False, False]).reset_index(drop=True)
    col_map = {"soft": "#1D4ED8", "hard": "#D97706", "placebo": "#9CA3AF"}
    lab_map = {"soft": "软拖延/自我提升 (n=10)", "hard": "硬deadline/外部承诺 (n=8)", "placebo": "纯中性安慰剂 (n=12)"}

    ax1.axvline(0, color="#111827", linewidth=1.0)
    used_labs = set()
    for i, r in pdf.iterrows():
        g = r["group"]
        lb = lab_map[g] if g not in used_labs else None
        used_labs.add(g)
        ax1.errorbar(r["coef"], i, xerr=1.96 * r["se"], fmt="o", color=col_map[g], capsize=2.8, markersize=5.5, label=lb)
    # 分组分隔线
    for g_split in [12, 20]:
        ax1.axhline(g_split - 0.5, color="#E5E7EB", linestyle="--", linewidth=1.0)
    ax1.set_yticks(range(len(pdf)))
    ax1.set_yticklabels(pdf["label"], fontsize=8.4)
    ax1.set_xlabel("发售后 3 周均值 (k=0..+2 vs k=−4..−1) log 差分系数（95% CI）")
    ax1.set_title("(a) 全部 30 个词条分层森林图（9 款干净 3A 大作）", fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False); ax1.grid(axis="x", linestyle="--", alpha=0.3)

    # 面板 B：组均值 + 箱线/散点对比
    grp_order = ["soft", "hard", "placebo"]
    grp_names = ["软拖延/自我提升\n(n=10)", "硬deadline/承诺\n(n=8)", "纯中性安慰剂\n(n=12)"]
    data_lists = [df[df["group"] == g]["coef"].to_numpy() for g in grp_order]
    ax2.axhline(0, color="#111827", linewidth=1.0)
    rng = np.random.default_rng(7)
    for idx, (g, vals) in enumerate(zip(grp_order, data_lists)):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(np.full_like(vals, idx) + jitter, vals, color=col_map[g], s=52, alpha=0.85, zorder=3)
        mu = float(np.mean(vals))
        se_g = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        ax2.errorbar(idx, mu, yerr=1.96 * se_g, fmt="D", color="#111827", markersize=7.5, capsize=5, linewidth=2.0, zorder=4)
        ax2.text(idx, mu + 1.96 * se_g + 0.008, f"{mu:+.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(grp_names, fontsize=9.2)
    ax2.set_ylabel("3 周平均 log 差分系数")
    ax2.set_title("(b) 三组分布与均值（菱形 = 组均值 ± 95% 组内 CI）", fontsize=10.8, fontweight="bold")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False); ax2.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_deadline_vs_procrastination.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("\n已生成机制主图:", FIG_DIR / "fig5_deadline_vs_procrastination.png")


if __name__ == "__main__":
    main()
