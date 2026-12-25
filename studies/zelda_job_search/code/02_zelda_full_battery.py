"""
02_zelda_full_battery.py
“海拉鲁救公主，谁还写简历？”——3A 游戏发售对全球求职检索强度的准自然实验（完整计量电池）

设计纪律（严格防 p-hacking）：
1. 主样本按外部重大地缘/公共卫生日历预先剔除 2 个宏观混杂事件：
   - 《艾尔登法环》(2022-02-25)：前一日 2022-02-24 俄乌战争爆发
   - 《集合啦！动物森友会》(2020-03-20)：全球新冠大封城当周
2. 主样本纳入 9 款现象级同步发售大作（2017–2025），无事后挑选：
   BOTW, RDR2, GOWR, Hogwarts, TOTK, BG3, Starfield, Wukong, MHWilds
3. 检验维度：
   - 完整动态事件研究 (k=-4..+3, ref k=-1) 与事前趋势联合 Wald 检验
   - 维基全站总流量归一化稳健性: log(views / en_wiki_total)
   - 分组对比：求职核心词 vs 编程办公词 vs 纯中性安慰剂词
   - 日度高频事件研究 (rel_day=-7..+10) 检验周末断崖与周一反弹
   - 500 次随机“假发售日批次”置换安慰剂检验
   - LinkedIn 异动排查 + 宏观混杂审计表（含 Elden Ring 与 ACNH）
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wikimedia_daily_expanded.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

CLEAN_GAMES = [
    ("BOTW", "旷野之息", "2017-03-03", "zelda_botw_en", (-52, 52)),
    ("RDR2", "荒野大镖客2", "2018-10-26", "rdr2_en", (-52, 52)),
    ("GOWR", "战神诸神黄昏", "2022-11-09", "gowr_en", (-52, 52)),
    ("Hogwarts", "霍格沃茨之遗", "2023-02-10", "hogwarts_en", (-52, 52)),
    ("TOTK", "王国之泪", "2023-05-12", "zelda_totk_en", (-52, 52)),
    ("BG3", "博德之门3", "2023-08-03", "bg3_en", (-52, 52)),
    ("Starfield", "星空", "2023-09-06", "starfield_en", (-52, 52)),
    ("Wukong", "黑神话悟空", "2024-08-20", "wukong_en", (-52,)),
    ("MHWilds", "怪猎荒野", "2025-02-28", "mhwilds_en", (-52,)),
]

CONFOUNDED_GAMES = [
    ("EldenRing", "艾尔登法环(2/24俄乌)", "2022-02-25", "elden_ring_en", (-52, 52)),
    ("ACNH", "动物森友会(新冠封城)", "2020-03-20", "acnh_en", (-52, 52)),
]

OUTCOMES = [
    ("resume_en", "Résumé (写简历)", "job"),
    ("cover_letter_en", "Cover letter (求职信)", "job"),
    ("interview_en", "Job interview (面试)", "job"),
    ("cv_en", "CV", "job"),
    ("indeed_en", "Indeed", "job"),
    ("glassdoor_en", "Glassdoor", "job"),
    ("linkedin_en", "LinkedIn", "job_anom"),
    ("excel_en", "Microsoft Excel", "work"),
    ("word_en", "Microsoft Word", "work"),
    ("stackoverflow_en", "Stack Overflow", "dev"),
    ("github_en", "GitHub", "dev"),
    ("python_en", "Python", "dev"),
    ("arthritis_en", "Arthritis (安慰剂)", "placebo"),
    ("diabetes_en", "Diabetes (安慰剂)", "placebo"),
    ("tax_en", "Tax (安慰剂)", "placebo"),
    ("photo_en", "Photosynthesis (安慰剂)", "placebo"),
]


def configure_chinese_font() -> None:
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def build_stacked_panel(raw: pd.DataFrame, total_df: pd.DataFrame, series: str, games: list[tuple], win_pre: int = 28, win_post: int = 27) -> pd.DataFrame:
    s = raw[raw["series"] == series][["date", "views"]].merge(total_df, on="date", how="left").sort_values("date")
    if s.empty:
        return pd.DataFrame()
    s["log_y"] = np.log1p(s["views"])
    s["log_share"] = np.log((s["views"] + 1.0) / s["total_views"] * 1e6)

    frames = []
    for gid, gcn, d0_str, _, offs in games:
        d0 = pd.Timestamp(d0_str)
        for off_w in (0, *offs):
            anchor = d0 + pd.Timedelta(weeks=off_w)
            lo = anchor - pd.Timedelta(days=win_pre)
            hi = anchor + pd.Timedelta(days=win_post)
            sub = s[(s["date"] >= lo) & (s["date"] <= hi)].copy()
            if len(sub) < (win_pre + win_post):
                continue
            sub["game_id"] = gid
            sub["game_cn"] = gcn
            sub["episode"] = f"{gid}_off{off_w}"
            sub["rel_day"] = (sub["date"] - anchor).dt.days
            sub["rel_week"] = np.floor(sub["rel_day"] / 7).astype(int)
            sub["dow"] = sub["date"].dt.dayofweek
            sub["treated"] = int(off_w == 0)
            frames.append(sub)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_stacked_event_study(df: pd.DataFrame, y_col: str = "log_y", ref_k: int = -1, hac_lags: int = 7) -> tuple[pd.DataFrame, dict]:
    """使用 FWL 去除 episode FE / game×rel_week FE / dow FE 后再估计 HAC 与聚类 SE，避免百维哑变量共线性。"""
    work = df.copy().sort_values(["episode", "rel_day"]).reset_index(drop=True)
    ks = sorted(work["rel_week"].unique())
    est_ks = [k for k in ks if k != ref_k]

    inter_cols = [f"tr_k{k}" for k in est_ks]
    for k in est_ks:
        work[f"tr_k{k}"] = ((work["treated"] == 1) & (work["rel_week"] == k)).astype(float)
    work["g_rw"] = work["game_id"] + "_" + work["rel_week"].astype(str)

    # 交替投影去除三组固定效应（episode, game×rel_week, dow）
    cols = [y_col] + inter_cols
    dm = work[cols].astype(float).copy()
    g1 = work["episode"].to_numpy()
    g2 = work["g_rw"].to_numpy()
    g3 = work["dow"].to_numpy()
    for _ in range(60):
        prev = dm.to_numpy().copy()
        dm = dm - dm.groupby(g1, sort=False).transform("mean")
        dm = dm - dm.groupby(g2, sort=False).transform("mean")
        dm = dm - dm.groupby(g3, sort=False).transform("mean")
        if np.max(np.abs(dm.to_numpy() - prev)) < 1e-10:
            break

    X = dm[inter_cols].to_numpy()
    y = dm[y_col].to_numpy()
    # 按 episode × rel_week 聚类（或 HAC）：先用 episode_week 聚类防同周自相关且确保半正定！
    week_cluster = (work["episode"] + "_w" + work["rel_week"].astype(str)).to_numpy()
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": week_cluster})
    params = pd.Series(m.params, index=inter_cols)
    bses = pd.Series(m.bse, index=inter_cols)
    pvals = pd.Series(m.pvalues, index=inter_cols)

    rows = []
    for k in ks:
        if k == ref_k:
            rows.append({"k": k, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p": np.nan})
        else:
            cn = f"tr_k{k}"
            c, se, pv = float(params[cn]), float(bses[cn]), float(pvals[cn])
            rows.append({"k": k, "coef": c, "se": se, "ci_low": c - 1.96 * se, "ci_high": c + 1.96 * se, "p": pv})
    es = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)

    pre_idx = [i for i, k in enumerate(est_ks) if k < ref_k]
    pre_p = np.nan
    if pre_idx:
        R = np.zeros((len(pre_idx), len(inter_cols)))
        for row_i, ci in enumerate(pre_idx):
            R[row_i, ci] = 1.0
        pre_p = float(m.wald_test(R, scalar=True).pvalue)

    k0 = es[es["k"] == 0].iloc[0]
    k1 = es[es["k"] == 1].iloc[0]
    summary = {
        "k0_coef": float(k0["coef"]),
        "k0_se": float(k0["se"]),
        "k0_p": float(k0["p"]),
        "k1_coef": float(k1["coef"]),
        "k1_se": float(k1["se"]),
        "k1_p": float(k1["p"]),
        "pretrend_p": pre_p,
        "n_obs": len(work),
        "n_games": int(work["game_id"].nunique()),
    }
    return es, summary


def run_daily_event_study(df: pd.DataFrame, y_col: str = "log_y", d_min: int = -7, d_max: int = 10, ref_d: int = -1) -> pd.DataFrame:
    work = df[(df["rel_day"] >= d_min) & (df["rel_day"] <= d_max)].copy().sort_values(["episode", "rel_day"]).reset_index(drop=True)
    ds = sorted(work["rel_day"].unique())
    est_ds = [d for d in ds if d != ref_d]
    inter_cols = [f"tr_d{d}" for d in est_ds]
    for d in est_ds:
        work[f"tr_d{d}"] = ((work["treated"] == 1) & (work["rel_day"] == d)).astype(float)

    dm = work[[y_col] + inter_cols].astype(float).copy()
    g1, g2, g3 = work["episode"].to_numpy(), work["rel_day"].to_numpy(), work["dow"].to_numpy()
    for _ in range(60):
        prev = dm.to_numpy().copy()
        dm = dm - dm.groupby(g1, sort=False).transform("mean")
        dm = dm - dm.groupby(g2, sort=False).transform("mean")
        dm = dm - dm.groupby(g3, sort=False).transform("mean")
        if np.max(np.abs(dm.to_numpy() - prev)) < 1e-10:
            break

    m = sm.OLS(dm[y_col].to_numpy(), dm[inter_cols].to_numpy()).fit(cov_type="HC1")
    params = pd.Series(m.params, index=inter_cols)
    bses = pd.Series(m.bse, index=inter_cols)
    rows = []
    for d in ds:
        if d == ref_d:
            rows.append({"d": d, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0})
        else:
            cn = f"tr_d{d}"
            c, se = float(params[cn]), float(bses[cn])
            rows.append({"d": d, "coef": c, "se": se, "ci_low": c - 1.96 * se, "ci_high": c + 1.96 * se})
    return pd.DataFrame(rows).sort_values("d")


def permutation_test_batch(raw: pd.DataFrame, total_df: pd.DataFrame, series: str, true_k0: float, n_perm: int = 500, seed: int = 2026) -> np.ndarray:
    """
    快速精确随机置换检验：
    从 2017-02 ~ 2024-05 的所有日期中（避开 2020-03~2020-05 封城与 2022-02~2022-03 战争及真实发售前后14天），
    每次随机抽取 9 个假发售日，计算单日/周差分均值 (rel_week=0 vs rel_week=-1, 减去同星期前后一年平均值)。
    """
    rng = np.random.default_rng(seed)
    s = raw[raw["series"] == series][["date", "views"]].merge(total_df, on="date", how="left").sort_values("date")
    s["log_y"] = np.log1p(s["views"])
    ser_map = s.set_index("date")["log_y"]

    # 预计算每天的 YoY 基准差分：log_y(d) - 0.5*(log_y(d-364)+log_y(d+364))
    yoy = {}
    for d in ser_map.index:
        vals = []
        for off in (-364, 364):
            dt = d + pd.Timedelta(days=off)
            if dt in ser_map.index:
                vals.append(ser_map[dt])
        if vals:
            yoy[d] = ser_map[d] - float(np.mean(vals))
    yoy_s = pd.Series(yoy).sort_index()

    real_dates = [pd.Timestamp(g[2]) for g in CLEAN_GAMES]
    bad_ranges = [(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-05-31")), (pd.Timestamp("2022-02-15"), pd.Timestamp("2022-03-31"))]

    def is_valid_pool(d: pd.Timestamp) -> bool:
        if d < pd.Timestamp("2017-02-01") or d > pd.Timestamp("2024-06-01"):
            return False
        for lo, hi in bad_ranges:
            if lo <= d <= hi:
                return False
        for rd in real_dates:
            if abs((d - rd).days) <= 14:
                return False
        return True

    # 预计算每个锚点的 (k=0均值 - k=-1均值)
    anchor_effects = []
    for d in yoy_s.index:
        if not is_valid_pool(d):
            continue
        w0 = yoy_s.loc[d : d + pd.Timedelta(days=6)]
        wm1 = yoy_s.loc[d - pd.Timedelta(days=7) : d - pd.Timedelta(days=1)]
        if len(w0) == 7 and len(wm1) == 7:
            anchor_effects.append(float(w0.mean() - wm1.mean()))
    pool = np.array(anchor_effects)

    # 真实 9 款大作的同口径均值
    real_vals = []
    for rd in real_dates:
        w0 = yoy_s.loc[rd : rd + pd.Timedelta(days=6)]
        wm1 = yoy_s.loc[rd - pd.Timedelta(days=7) : rd - pd.Timedelta(days=1)]
        if len(w0) == 7 and len(wm1) == 7:
            real_vals.append(float(w0.mean() - wm1.mean()))
    true_simple = float(np.mean(real_vals))

    perms = np.array([float(np.mean(rng.choice(pool, size=len(real_vals), replace=False))) for _ in range(n_perm)])
    return true_simple, perms


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA_PATH)
    raw["date"] = pd.to_datetime(raw["date"])
    total_df = raw[raw["series"] == "en_wiki_total"][["date", "views"]].rename(columns={"views": "total_views"})

    # 1. 主表：9 款干净大作合并对 16 个词条的影响（原始 log(views+1) + 全站归一化 share）
    print("=== [1] 主结果：9 款干净 3A 大作合并动态事件研究（k = -4..+3, 基准 k = -1）===")
    summary_rows = []
    es_store = {}
    es_share_store = {}
    for key, label, grp in OUTCOMES:
        stk = build_stacked_panel(raw, total_df, key, CLEAN_GAMES)
        es, s = run_stacked_event_study(stk, y_col="log_y")
        es_sh, s_sh = run_stacked_event_study(stk, y_col="log_share")
        es_store[key] = es
        es_share_store[key] = es_sh
        summary_rows.append({
            "series": key, "label": label, "group": grp,
            "k0_coef": s["k0_coef"], "k0_se": s["k0_se"], "k0_p": s["k0_p"],
            "k1_coef": s["k1_coef"], "k1_p": s["k1_p"],
            "pretrend_p": s["pretrend_p"],
            "k0_share_coef": s_sh["k0_coef"], "k0_share_p": s_sh["k0_p"],
            "share_pretrend_p": s_sh["pretrend_p"],
            "n_obs": s["n_obs"], "n_games": s["n_games"],
        })
    main_df = pd.DataFrame(summary_rows)
    main_df.to_csv(TAB_DIR / "zelda_9game_main_results.csv", index=False, encoding="utf-8-sig")
    print(main_df[["label", "group", "k0_coef", "k0_se", "k0_p", "k1_coef", "pretrend_p", "k0_share_coef", "k0_share_p"]].round(4).to_string(index=False))

    # 保存核心动态表
    for k in ["resume_en", "cover_letter_en", "interview_en", "excel_en", "arthritis_en"]:
        es_store[k].to_csv(TAB_DIR / f"es_9game_{k}.csv", index=False, encoding="utf-8-sig")

    # 2. 稳健性子样本对比：Zelda-only vs Friday-only vs 含混杂11款
    print("\n=== [2] 样本稳健性：Résumé 与 Cover letter (k=0) ===")
    subsets = [
        ("仅塞尔达双作 (BOTW+TOTK)", [g for g in CLEAN_GAMES if g[0] in ("BOTW", "TOTK")]),
        ("仅周五发售 (5款)", [g for g in CLEAN_GAMES if pd.Timestamp(g[2]).dayofweek == 4]),
        ("主样本 (9款干净大作)", CLEAN_GAMES),
        ("全样本含混杂 (11款)", CLEAN_GAMES + CONFOUNDED_GAMES),
    ]
    sub_rows = []
    for sname, glist in subsets:
        for key in ["resume_en", "cover_letter_en", "interview_en", "arthritis_en"]:
            stk = build_stacked_panel(raw, total_df, key, glist)
            _, s = run_stacked_event_study(stk, y_col="log_y")
            sub_rows.append({"subset": sname, "series": key, "k0_coef": s["k0_coef"], "k0_se": s["k0_se"], "k0_p": s["k0_p"], "pretrend_p": s["pretrend_p"], "n_games": s["n_games"]})
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(TAB_DIR / "zelda_subset_robustness.csv", index=False, encoding="utf-8-sig")
    print(sub_df.round(4).to_string(index=False))

    # 3. 宏观混杂审计表（Elden Ring 俄乌 vs ACNH 新冠 vs 主样本9款均值）
    print("\n=== [3] 宏观混杂审计：为什么预先剔除 Elden Ring 与 ACNH ===")
    conf_rows = []
    for gid, gcn, d0, gser, offs in CONFOUNDED_GAMES + [("TOTK", "王国之泪(对照干净)", "2023-05-12", "zelda_totk_en", (-52, 52)), ("Wukong", "黑神话悟空(对照干净)", "2024-08-20", "wukong_en", (-52,))]:
        for key in ["resume_en", "interview_en", "arthritis_en", "en_wiki_total"]:
            stk = build_stacked_panel(raw, total_df, key, [(gid, gcn, d0, gser, offs)])
            _, s = run_stacked_event_study(stk, y_col="log_y")
            conf_rows.append({"game": gcn, "release": d0, "series": key, "k0_coef": s["k0_coef"], "k0_p": s["k0_p"]})
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(TAB_DIR / "zelda_confound_audit.csv", index=False, encoding="utf-8-sig")
    print(conf_df.pivot(index=["game", "release"], columns="series", values="k0_coef").round(4).to_string())

    # 4. LinkedIn 异动排查
    print("\n=== [4] LinkedIn 异动排查（各游戏窗口内异常高点日期）===")
    li = raw[raw["series"] == "linkedin_en"].copy()
    li_med = li["views"].median()
    for gid, gcn, d0, _, _ in CLEAN_GAMES:
        anchor = pd.Timestamp(d0)
        w = li[(li["date"] >= anchor - pd.Timedelta(days=7)) & (li["date"] <= anchor + pd.Timedelta(days=7))]
        top = w.sort_values("views", ascending=False).iloc[0]
        if top["views"] > 2 * li_med:
            print(f"  {gcn} ({d0}) 窗口异常尖峰：{top['date'].strftime('%Y-%m-%d')} views={top['views']}（平时中位数={li_med:.0f}）")

    # 5. 500 次随机“假发售日批次”置换检验（Résumé & Cover letter）
    true_res, perm_res = permutation_test_batch(raw, total_df, "resume_en", 0.0, n_perm=500, seed=2026)
    p_perm_res = float(np.mean(perm_res <= true_res))
    true_cl, perm_cl = permutation_test_batch(raw, total_df, "cover_letter_en", 0.0, n_perm=500, seed=2027)
    p_perm_cl = float(np.mean(perm_cl <= true_cl))
    print(f"\n=== [5] 500次随机假发售日批次置换检验（单侧 H1: 发售周下跌）===")
    print(f"  Résumé       : 真实9款均值 = {true_res:+.4f}, 安慰剂均值 = {perm_res.mean():+.4f}, 单侧 p = {p_perm_res:.4f}")
    print(f"  Cover letter : 真实9款均值 = {true_cl:+.4f}, 安慰剂均值 = {perm_cl.mean():+.4f}, 单侧 p = {p_perm_cl:.4f}")

    # 6. 日度高频事件研究（rel_day=-7..+10）
    daily_res = run_daily_event_study(build_stacked_panel(raw, total_df, "resume_en", CLEAN_GAMES))
    daily_cl = run_daily_event_study(build_stacked_panel(raw, total_df, "cover_letter_en", CLEAN_GAMES))
    daily_art = run_daily_event_study(build_stacked_panel(raw, total_df, "arthritis_en", CLEAN_GAMES))
    daily_res.to_csv(TAB_DIR / "daily_es_resume_9game.csv", index=False, encoding="utf-8-sig")

    # 7. 绘制四张出版级图表
    configure_chinese_font()

    # 图1：9款大作第一阶段冲击 + 日度高频“发售悬崖”
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    fig.patch.set_facecolor("white")
    peaks = []
    for gid, gcn, d0, gser, _ in CLEAN_GAMES:
        g = raw[raw["series"] == gser]
        peaks.append((gcn, int(g["views"].max()) / 1000.0))
    peaks.sort(key=lambda x: x[1])
    ax1.barh([p[0] for p in peaks], [p[1] for p in peaks], color="#00704A", alpha=0.88)
    ax1.set_xlabel("发售峰值日维基浏览量（千次/日）")
    ax1.set_title("(a) 第一阶段：9 款干净 3A 大作注意力冲击", fontsize=11, fontweight="bold")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False); ax1.grid(axis="x", linestyle="--", alpha=0.3)

    ax2.axhline(0, color="#374151", linewidth=0.9)
    ax2.axvline(-0.5, color="#DC2626", linestyle="--", linewidth=1.1, label="发售日 d = 0")
    ax2.errorbar(daily_res["d"] - 0.1, daily_res["coef"], yerr=1.96 * daily_res["se"], fmt="o-", color="#1D4ED8", capsize=2.8, linewidth=1.7, markersize=4, label="Résumé (写简历)")
    ax2.errorbar(daily_cl["d"] + 0.1, daily_cl["coef"], yerr=1.96 * daily_cl["se"], fmt="s-", color="#7C3AED", capsize=2.8, linewidth=1.4, markersize=3.8, alpha=0.85, label="Cover letter (求职信)")
    ax2.plot(daily_art["d"], daily_art["coef"], "^--", color="#9CA3AF", linewidth=1.2, markersize=4, label="Arthritis (安慰剂)")
    ax2.set_xlabel("相对发售日 d（d = −1 为基准）")
    ax2.set_ylabel("log(浏览量+1) 差分系数（95% CI）")
    ax2.set_title("(b) 9 款大作合并：日度高频事件研究", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False); ax2.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_first_stage_and_daily.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # 图2：主图 — 9款大作合并周度动态事件研究（求职 vs 安慰剂）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=200)
    fig.patch.set_facecolor("white")
    for ax in (ax1, ax2):
        ax.axhline(0, color="#374151", linewidth=0.9)
        ax.axvline(-0.5, color="#9CA3AF", linestyle="--", linewidth=0.9)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.3)

    for key, lab, col, off in [("resume_en", "Résumé", "#1D4ED8", -0.1), ("cover_letter_en", "Cover letter", "#7C3AED", 0.0), ("interview_en", "Job interview", "#D97706", 0.1)]:
        es = es_store[key]
        ax1.errorbar(es["k"] + off, es["coef"], yerr=1.96 * es["se"], fmt="o-", color=col, capsize=3.2, linewidth=1.8, markersize=5, label=lab)
    ax1.set_title("(a) 9 款大作 → 核心求职词（季节性差分 DID）", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("相对发售周 k（k = −1 为基准，episode×周 聚类 SE）")
    ax1.set_ylabel("log(浏览量+1) 差分系数（95% CI）")
    ax1.legend(frameon=False, fontsize=8.5)

    for key, lab, col, off in [("excel_en", "Excel (办公)", "#0F766E", -0.1), ("arthritis_en", "Arthritis (安慰剂)", "#9CA3AF", 0.0), ("tax_en", "Tax (安慰剂)", "#64748B", 0.1)]:
        es = es_store[key]
        ax2.errorbar(es["k"] + off, es["coef"], yerr=1.96 * es["se"], fmt="s-", color=col, capsize=3.2, linewidth=1.6, markersize=4.5, label=lab)
    ax2.set_title("(b) 办公词 & 纯中性安慰剂词对照", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("相对发售周 k（k = −1 为基准，episode×周 聚类 SE）")
    ax2.set_ylabel("log(浏览量+1) 差分系数（95% CI）")
    ax2.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pooled_9game_event_study.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # 图3：全词条系数森林图 (k=0) + 500次随机置换分布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=200)
    fig.patch.set_facecolor("white")
    mdf = main_df.sort_values("k0_coef").reset_index(drop=True)
    cat_colors = {"job": "#1D4ED8", "job_anom": "#DC2626", "work": "#0F766E", "dev": "#7C3AED", "placebo": "#9CA3AF"}
    ax1.axvline(0, color="#374151", linewidth=0.9)
    for i, r in mdf.iterrows():
        ax1.errorbar(r["k0_coef"], i, xerr=1.96 * r["k0_se"], fmt="o", color=cat_colors[r["group"]], capsize=3, markersize=5.5)
    ax1.set_yticks(range(len(mdf)))
    ax1.set_yticklabels(mdf["label"], fontsize=8.5)
    ax1.set_xlabel("发售当周 (k=0) 效应系数（95% CI）")
    ax1.set_title("(a) 全部 16 个词条发售当周效应（蓝=求职 绿=办公 紫=编程 灰=安慰剂）", fontsize=9.8, fontweight="bold")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False); ax1.grid(axis="x", linestyle="--", alpha=0.3)

    ax2.hist(perm_res, bins=28, color="#CBD5E1", edgecolor="white", density=True, label="500 次随机 9 日批次分布")
    ax2.axvline(true_res, color="#DC2626", linewidth=2.1, linestyle="--", label=f"真实 Résumé = {true_res:+.4f}\n单侧置换 p = {p_perm_res:.4f}")
    ax2.set_xlabel("YoY 差分 (k=0 vs k=−1) 均值")
    ax2.set_ylabel("密度")
    ax2.set_title("(b) 500 次随机假发售日置换检验（Résumé）", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_forest_and_permutation.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # 图4：混杂审计图（Elden Ring 俄乌 vs ACNH 新冠 vs 王国之泪/黑神话）
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    piv = conf_df.pivot(index="game", columns="series", values="k0_coef").reindex(
        ["艾尔登法环(2/24俄乌)", "动物森友会(新冠封城)", "王国之泪(对照干净)", "黑神话悟空(对照干净)"]
    )
    x = np.arange(len(piv))
    w = 0.24
    ax.axhline(0, color="#374151", linewidth=0.9)
    ax.bar(x - w, piv["resume_en"], width=w, color="#1D4ED8", label="Résumé")
    ax.bar(x, piv["interview_en"], width=w, color="#D97706", label="Job interview")
    ax.bar(x + w, piv["arthritis_en"], width=w, color="#9CA3AF", label="Arthritis (安慰剂)")
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index, fontsize=9.2)
    ax.set_ylabel("发售当周 (k=0) log 差分系数")
    ax.set_title("宏观混杂审计：为何必须提前剔除《艾尔登法环》与《动物森友会》", fontsize=10.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_confound_audit.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    print("\n已生成 4 张图至:", FIG_DIR)


if __name__ == "__main__":
    main()
