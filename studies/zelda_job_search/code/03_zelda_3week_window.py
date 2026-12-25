"""
03_zelda_3week_window.py
9 款干净 3A 大作：预设 3 周通关窗口均值 (k=0..+2 vs 基准周 k=-4..-1) 静态 DID 检验。
输出：outputs/tables/zelda_9game_3week_window.csv
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wikimedia_daily_expanded.csv"
TAB_DIR = ROOT / "outputs" / "tables"

spec = importlib.util.spec_from_file_location("zm", ROOT / "code" / "02_zelda_full_battery.py")
zm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zm)


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH)
    raw["date"] = pd.to_datetime(raw["date"])
    total_df = raw[raw["series"] == "en_wiki_total"][["date", "views"]].rename(columns={"views": "total_views"})

    rows = []
    for key, label, grp in zm.OUTCOMES:
        if grp not in ("job", "dev", "work", "placebo"):
            continue
        stk = zm.build_stacked_panel(raw, total_df, key, zm.CLEAN_GAMES)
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
        rows.append({
            "series": key,
            "label": label,
            "group": grp,
            "k0_2_coef": float(m.params[0]),
            "k0_2_se": float(m.bse[0]),
            "k0_2_p": float(m.pvalues[0]),
            "k3_coef": float(m.params[1]),
            "k3_se": float(m.bse[1]),
            "k3_p": float(m.pvalues[1]),
            "n_obs": len(work),
        })

    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "zelda_9game_3week_window.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
