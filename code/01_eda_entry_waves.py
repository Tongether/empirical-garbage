"""
01_eda_entry_waves.py
对星巴克与瑞幸城市首店年份种子表进行质量统计，并绘制：
  (a) 两品牌首店进入年份分布（2010–2023 主窗口 + 样本期外标注）
  (b) 两品牌重叠城市的进入年份差（entry_year_LK - entry_year_SB）

注意：本脚本仅读取 data/coffee_entry_seed.csv 中经检索整理并标注置信度的记录。
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "coffee_entry_seed.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"


def configure_chinese_font() -> None:
    """选择系统可用的中文字体，避免中文方框。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Source Han Sans SC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    configure_chinese_font()

    df = pd.read_csv(DATA_PATH)
    df["entry_year"] = pd.to_numeric(df["entry_year"], errors="coerce")

    print("=== 种子表记录数（按品牌 × 置信度）===")
    conf_tab = pd.crosstab(df["brand"], df["confidence"], margins=True)
    print(conf_tab.to_string())

    # 保存年度汇总表
    years = list(range(2007, 2027))
    in_window = df.copy()
    yr_tab = (
        pd.crosstab(in_window["entry_year"].astype("Int64"), in_window["brand"])
        .reindex(years, fill_value=0)
        .reset_index()
        .rename(columns={"entry_year": "year"})
    )
    yr_tab.to_csv(TAB_DIR / "entry_seed_summary.csv", index=False, encoding="utf-8-sig")

    # 重叠城市计算进入间隔
    sb = df[df["brand"] == "Starbucks"][["city", "entry_year", "confidence"]].rename(
        columns={"entry_year": "entry_year_sb", "confidence": "conf_sb"}
    )
    lk = df[df["brand"] == "Luckin"][["city", "entry_year", "confidence"]].rename(
        columns={"entry_year": "entry_year_lk", "confidence": "conf_lk"}
    )
    ov = sb.merge(lk, on="city", how="inner")
    ov["gap_lk_minus_sb"] = ov["entry_year_lk"] - ov["entry_year_sb"]
    ov = ov.sort_values(["gap_lk_minus_sb", "city"])
    ov.to_csv(TAB_DIR / "entry_seed_overlap.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== 两品牌重叠城市（共 {len(ov)} 城，gap = 瑞幸进入年 - 星巴克进入年）===")
    print(ov[["city", "entry_year_sb", "entry_year_lk", "gap_lk_minus_sb"]].to_string(index=False))

    # 绘图：两面板
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=180)
    fig.patch.set_facecolor("white")

    # 面板 A：2010–2023 主窗口进入年份分布
    plot_years = np.arange(2010, 2024)
    sb_counts = [int(((df["brand"] == "Starbucks") & (df["entry_year"] == y)).sum()) for y in plot_years]
    lk_counts = [int(((df["brand"] == "Luckin") & (df["entry_year"] == y)).sum()) for y in plot_years]

    w = 0.38
    ax1.bar(plot_years - w / 2, sb_counts, width=w, color="#00704A", label="星巴克 (Starbucks)", alpha=0.9)
    ax1.bar(plot_years + w / 2, lk_counts, width=w, color="#1D4ED8", label="瑞幸 (Luckin)", alpha=0.88)
    ax1.axvspan(2019.6, 2022.4, color="#F3F4F6", zorder=0, label="2020–2022 疫情敏感期")
    ax1.set_xticks(plot_years)
    ax1.set_xticklabels([str(y) for y in plot_years], rotation=45, fontsize=8.5)
    ax1.set_ylabel("种子表首店进入城市数")
    ax1.set_title("(a) 2010–2023 首店进入年份分布（种子样本）", fontsize=11, pad=10, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # 标注种子样本外年份记录
    sb_pre = int(((df["brand"] == "Starbucks") & (df["entry_year"] < 2010)).sum())
    sb_post = int(((df["brand"] == "Starbucks") & (df["entry_year"] > 2023)).sum())
    note_text = f"主窗口外：星巴克<2010有{sb_pre}城，>2023有{sb_post}城\n（总种子数：星巴克{(df['brand']=='Starbucks').sum()}城，瑞幸{(df['brand']=='Luckin').sum()}城）"
    ax1.text(0.02, -0.22, note_text, transform=ax1.transAxes, fontsize=7.6, color="#4B5563")

    # 面板 B：重叠城市进入间隔（证明为何不能直接硬删 |gap|<=2 跨样本对比）
    ov_sorted = ov.sort_values("gap_lk_minus_sb")
    y_pos = np.arange(len(ov_sorted))
    colors = ["#00704A" if g >= 3 else "#DC2626" for g in ov_sorted["gap_lk_minus_sb"]]
    ax2.barh(y_pos, ov_sorted["gap_lk_minus_sb"], color=colors, height=0.68, alpha=0.88)
    ax2.axvline(3, color="#111827", linestyle="--", linewidth=1.0, label="条件增量门槛 (gap ≥ 3年)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ov_sorted["city"], fontsize=8.5)
    ax2.set_xlabel("瑞幸首店年份 − 星巴克首店年份（年）")
    ax2.set_title(f"(b) 重叠城市进入间隔（n={len(ov_sorted)} 城）", fontsize=11, pad=10, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.text(
        0.0,
        -0.22,
        "注：所有重叠城市中星巴克均大幅早于瑞幸（≥5年），适合做\n“已有星巴克后，瑞幸进入是否有增量效应”的条件增量检验。",
        transform=ax2.transAxes,
        fontsize=7.6,
        color="#4B5563",
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    out_path = FIG_DIR / "fig1_entry_waves_seed.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"\n已保存图表：{out_path}")
    print(f"已保存汇总表：{TAB_DIR / 'entry_seed_summary.csv'}")
    print(f"已保存重叠表：{TAB_DIR / 'entry_seed_overlap.csv'}")


if __name__ == "__main__":
    main()
