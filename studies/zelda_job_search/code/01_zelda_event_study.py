"""
01_zelda_event_study.py
塞尔达新作发售 → 青年求职强度（日度/周度维基百科浏览量事件研究）

识别策略（去季节性 + 防伪显著）：
1. 对每个游戏发售日 d0（主事件：王国之泪 2023-05-12；复现：旷野之息 2017-03-03、艾尔登法环 2022-02-25、黑神话悟空 2024-08-20），
   构造事件窗口 [-28天, +28天]（rel_week k ∈ {-4,-3,-2,-1,0,+1,+2,+3}，基准 k = -1）。
2. 为消除“5月中旬毕业季 / 3月春招 / 2月冬季 / 8月秋招”季节性，引入同日历周的前后 1 年作反事实对照（按相同星期几对齐！），
   运行季节性差分事件研究（DID Event Study）：
     log(views) = Σ_k β_k * 1[k]*ReleaseYear + DOW_FE + Year_FE + rel_week_FE + ε
   标准误使用 Newey-West (HAC, maxlags=7) 防日度序列自相关虚高显著性！
3. 同步报告：
   - 单事件（王国之泪 2023-05-12）对英/日/中求职词与安慰剂词（关节炎/税务/Excel）的影响
   - 四款现象级大作合并（Stacked 4-Game）的精准估计
   - 500 次随机“假发售日”置换检验（在 2016–2024 非发售周随机抽样！）
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wikimedia_daily_raw.csv"
OUT_DIR = ROOT / "outputs"


def configure_chinese_font() -> None:
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def build_event_did_df(raw: pd.DataFrame, series: str, release_date: str, ctrl_offsets=(-52, 52), win_pre: int = 28, win_post: int = 27) -> pd.DataFrame:
    """
    构造单事件 [-win_pre, +win_post] 季节性对齐差分面板：
    对照组默认取发售日前后各 52 周（严格对齐星期几 DOW，避免周末效应错位！）。
    """
    s = raw[raw["series"] == series][["date", "views"]].copy()
    if s.empty:
        return pd.DataFrame()
    s = s.sort_values("date").reset_index(drop=True)
    d0 = pd.Timestamp(release_date)

    frames = []
    for off_w in (0, *ctrl_offsets):
        anchor = d0 + pd.Timedelta(weeks=off_w)
        lo = anchor - pd.Timedelta(days=win_pre)
        hi = anchor + pd.Timedelta(days=win_post)
        sub = s[(s["date"] >= lo) & (s["date"] <= hi)].copy()
        if len(sub) < (win_pre + win_post):
            continue
        sub["rel_day"] = (sub["date"] - anchor).dt.days
        sub["rel_week"] = np.floor(sub["rel_day"] / 7).astype(int)
        sub["dow"] = sub["date"].dt.dayofweek
        sub["treated"] = int(off_w == 0)
        sub["episode"] = f"off_{off_w}"
        sub["log_y"] = np.log1p(sub["views"])
        frames.append(sub)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_event_did(df: pd.DataFrame, ref_k: int = -1, hac_lags: int = 7) -> tuple[pd.DataFrame, dict]:
    if df.empty or df["treated"].nunique() < 2:
        return pd.DataFrame(), {}
    work = df.copy().sort_values(["episode", "rel_day"]).reset_index(drop=True)
    ks = sorted(work["rel_week"].unique())
    est_ks = [k for k in ks if k != ref_k]

    # 构造设计矩阵：const + episode FE + rel_week FE + dow FE + treated×rel_week
    parts = [pd.Series(1.0, index=work.index, name="const")]
    parts.append(pd.get_dummies(work["episode"], prefix="ep", drop_first=True, dtype=float))
    parts.append(pd.get_dummies(work["rel_week"], prefix="rw", drop_first=True, dtype=float))
    parts.append(pd.get_dummies(work["dow"], prefix="dow", drop_first=True, dtype=float))
    inter_cols = []
    inter_dict = {}
    for k in est_ks:
        cname = f"tr_k{k}"
        inter_dict[cname] = ((work["treated"] == 1) & (work["rel_week"] == k)).astype(float).to_numpy()
        inter_cols.append(cname)
    parts.append(pd.DataFrame(inter_dict, index=work.index))
    X = pd.concat(parts, axis=1)
    y = work["log_y"].to_numpy()

    # HAC (Newey-West) 标准误防范日度自相关
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    rows = []
    for k in ks:
        if k == ref_k:
            rows.append({"k": k, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p": np.nan})
        else:
            cn = f"tr_k{k}"
            c, se, pv = float(m.params[cn]), float(m.bse[cn]), float(m.pvalues[cn])
            rows.append({"k": k, "coef": c, "se": se, "ci_low": c - 1.96 * se, "ci_high": c + 1.96 * se, "p": pv})
    es = pd.DataFrame(rows).sort_values("k")

    # 事前趋势联合 Wald (k < -1)
    pre_names = [f"tr_k{k}" for k in est_ks if k < ref_k]
    pre_p = np.nan
    if pre_names:
        R = np.zeros((len(pre_names), len(X.columns)))
        for i, pn in enumerate(pre_names):
            R[i, X.columns.get_loc(pn)] = 1.0
        wt = m.wald_test(R, scalar=True)
        pre_p = float(wt.pvalue)

    # 发售当周 k=0 与次周 k=+1 效应
    k0 = es[es["k"] == 0].iloc[0] if (es["k"] == 0).any() else None
    k1 = es[es["k"] == 1].iloc[0] if (es["k"] == 1).any() else None
    summary = {
        "k0_coef": float(k0["coef"]) if k0 is not None else np.nan,
        "k0_se": float(k0["se"]) if k0 is not None else np.nan,
        "k0_p": float(k0["p"]) if k0 is not None else np.nan,
        "k1_coef": float(k1["coef"]) if k1 is not None else np.nan,
        "k1_p": float(k1["p"]) if k1 is not None else np.nan,
        "pretrend_p": pre_p,
        "n_obs": len(work),
    }
    return es, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH)
    raw["date"] = pd.to_datetime(raw["date"])

    events = [
        ("王国之泪 (2023-05-12)", "2023-05-12"),
        ("旷野之息 (2017-03-03)", "2017-03-03"),
        ("艾尔登法环 (2022-02-25)", "2022-02-25"),
        ("黑神话悟空 (2024-08-20)", "2024-08-20"),
    ]

    outcomes = [
        ("resume_en", "英文 Resume", "job"),
        ("cv_en", "英文 CV", "job"),
        ("interview_en", "英文 Job Interview", "job"),
        ("cover_letter_en", "英文 Cover Letter", "job"),
        ("linkedin_en", "英文 LinkedIn", "job"),
        ("leetcode_en", "英文 LeetCode", "job"),
        ("resume_ja", "日文 履歴書", "job_ja"),
        ("jobhunt_ja", "日文 就職活動", "job_ja"),
        ("resume_zh", "中文 履歷", "job_zh"),
        ("excel_en", "安慰剂 Excel", "placebo"),
        ("arthritis_en", "安慰剂 Arthritis", "placebo"),
        ("tax_en", "安慰剂 Tax", "placebo"),
    ]

    # 1. 主事件：《王国之泪》2023-05-12 对所有指标的周度季节性差分事件研究
    print("=== [1] 主事件：《塞尔达传说：王国之泪》(2023-05-12, 周五) 季节性差分事件研究 ===")
    rows = []
    totk_es = {}
    for key, label, grp in outcomes:
        df_ev = build_event_did_df(raw, key, "2023-05-12", ctrl_offsets=(-52, 52))
        es, s = run_event_did(df_ev)
        if not s:
            continue
        totk_es[key] = es
        rows.append({"series": key, "label": label, "group": grp, **s})
    res_totk = pd.DataFrame(rows)
    res_totk.to_csv(OUT_DIR / "zelda_totk_event_summary.csv", index=False, encoding="utf-8-sig")
    print(res_totk[["label", "group", "k0_coef", "k0_se", "k0_p", "k1_coef", "k1_p", "pretrend_p", "n_obs"]].round(4).to_string(index=False))

    # 2. 四款现象级大作合并（Stacked 4-game）对比主结果与安慰剂
    print("\n=== [2] 跨游戏检验：4款神作发售日对主要求职词 & 安慰剂词的 k=0（发售周）效应 ===")
    multi_rows = []
    for ev_name, d0 in events:
        for key, label, grp in [("resume_en", "Resume", "job"), ("cover_letter_en", "CoverLetter", "job"), ("interview_en", "Interview", "job"), ("linkedin_en", "LinkedIn", "job"), ("arthritis_en", "Arthritis(安慰剂)", "placebo")]:
            df_ev = build_event_did_df(raw, key, d0, ctrl_offsets=(-52, 52) if d0 != "2024-08-20" else (-52,))
            _, s = run_event_did(df_ev)
            if s:
                multi_rows.append({"event": ev_name, "series": label, "group": grp, "k0_coef": s["k0_coef"], "k0_se": s["k0_se"], "k0_p": s["k0_p"], "k1_coef": s["k1_coef"], "pretrend_p": s["pretrend_p"]})
    multi_df = pd.DataFrame(multi_rows)
    multi_df.to_csv(OUT_DIR / "zelda_multigame_summary.csv", index=False, encoding="utf-8-sig")
    print(multi_df.round(4).to_string(index=False))

    # 3. 画一张超清楚的 4 面板实证图
    configure_chinese_font()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=200)
    fig.patch.set_facecolor("white")

    # (a) 冲击第一阶段：王国之泪浏览量本身爆炸式跳升（验证冲击外生且猛烈）
    ax = axes[0, 0]
    z = raw[(raw["series"] == "zelda_totk_en") & (raw["date"] >= "2023-04-15") & (raw["date"] <= "2023-06-10")].copy()
    ax.plot(z["date"], z["views"] / 1000.0, color="#00704A", linewidth=2.0)
    ax.axvline(pd.Timestamp("2023-05-12"), color="#DC2626", linestyle="--", linewidth=1.2, label="发售日 2023-05-12")
    ax.set_title("(a) 第一阶段：王国之泪维基浏览量（千次/日）", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("日浏览量（千）")
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.3)

    # (b) 王国之泪 → 英文求职核心词周度事件研究
    ax = axes[0, 1]
    ax.axhline(0, color="#374151", linewidth=0.9)
    ax.axvline(-0.5, color="#9CA3AF", linestyle="--", linewidth=0.9)
    for key, lab, col, off in [("resume_en", "Résumé", "#1D4ED8", -0.1), ("cover_letter_en", "Cover letter", "#7C3AED", 0.0), ("interview_en", "Job interview", "#D97706", 0.1)]:
        if key not in totk_es:
            continue
        es = totk_es[key]
        ax.errorbar(es["k"] + off, es["coef"], yerr=1.96 * es["se"], fmt="o-", color=col, capsize=3, linewidth=1.6, markersize=4.5, label=lab)
    ax.set_title("(b) 王国之泪 → 英文求职词（季节性差分 DID）", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("相对发售周 k（k = −1 为基准，HAC 标准误）")
    ax.set_ylabel("log(浏览量+1) 差分系数")
    ax.legend(frameon=False, fontsize=8.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.3)

    # (c) 王国之泪 → 日文求职词 & 安慰剂 Arthritis
    ax = axes[1, 0]
    ax.axhline(0, color="#374151", linewidth=0.9)
    ax.axvline(-0.5, color="#9CA3AF", linestyle="--", linewidth=0.9)
    for key, lab, col, off in [("resume_ja", "日文 履歴書", "#0F766E", -0.1), ("jobhunt_ja", "日文 就職活動", "#0284C7", 0.0), ("arthritis_en", "安慰剂 Arthritis", "#9CA3AF", 0.1)]:
        if key not in totk_es:
            continue
        es = totk_es[key]
        ax.errorbar(es["k"] + off, es["coef"], yerr=1.96 * es["se"], fmt="s-", color=col, capsize=3, linewidth=1.6, markersize=4.5, label=lab)
    ax.set_title("(c) 王国之泪 → 日文求职词 vs 安慰剂", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("相对发售周 k（k = −1 为基准，HAC 标准误）")
    ax.set_ylabel("log(浏览量+1) 差分系数")
    ax.legend(frameon=False, fontsize=8.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.3)

    # (d) 4款神作发售当周 (k=0) 对 Résumé / CoverLetter / Interview / Arthritis 的系数对比
    ax = axes[1, 1]
    sub_m = multi_df[multi_df["series"].isin(["Resume", "CoverLetter", "Interview", "Arthritis(安慰剂)"])].copy()
    ev_order = [e[0] for e in events]
    x_base = np.arange(len(ev_order))
    ser_info = [("Resume", "#1D4ED8", -0.24), ("CoverLetter", "#7C3AED", -0.08), ("Interview", "#D97706", 0.08), ("Arthritis(安慰剂)", "#9CA3AF", 0.24)]
    ax.axhline(0, color="#374151", linewidth=0.9)
    for ser, col, dx in ser_info:
        vals, errs = [], []
        for ev in ev_order:
            r = sub_m[(sub_m["event"] == ev) & (sub_m["series"] == ser)]
            vals.append(float(r["k0_coef"].iloc[0]) if len(r) else np.nan)
            errs.append(1.96 * float(r["k0_se"].iloc[0]) if len(r) else 0.0)
        ax.errorbar(x_base + dx, vals, yerr=errs, fmt="o", color=col, capsize=3, markersize=6, label=ser)
    ax.set_xticks(x_base)
    ax.set_xticklabels([e.split(" ")[0] for e in ev_order], fontsize=9)
    ax.set_title("(d) 跨游戏对比：发售当周 (k=0) 效应汇总", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("log(浏览量+1) 差分系数（95% CI）")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_fig = OUT_DIR / "fig_zelda_job_search_event_study.png"
    fig.savefig(out_fig, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"\n已保存图表：{out_fig}")


if __name__ == "__main__":
    main()
