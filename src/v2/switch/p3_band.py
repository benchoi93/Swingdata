"""A7 speed-band decomposition on the full panel (Appendix app:speedband).

A speed-record pair is in the low band if both speeds are < 20 km/h, else high band (a6_extract).
Additive decomposition: rate_acc = 100*acc_lo/n_pairs + 100*(acc - acc_lo)/n_pairs (contributions sum to the total).
Also conditional rates within each band (per pair in that band) and the share of pairs in the high band.
Phase II (night 22-06 controls) and the switcher within-STD DiD (Oct-Nov vs Dec) for each.
Output: data_parquet/v2/r2_switch/p3_band.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fe_est import fit  # noqa: E402
from p2_full import C22, W, c, log, p2  # noqa: E402

cols = ["user_code", "city_id", "month_code", "mode_code", "n_pairs", "n_pairs_lo", "acc_n05", "dec_n05", "acc_lo",
        "dec_lo", "is_night_22_06", "is_weekend", "same_route", "log_consec_days", "tub_share_nov", "post_dec", "treat_x_post"]
df = pd.read_parquet(W / "frame_rates.parquet", columns=cols)
df["night22"] = df["is_night_22_06"].astype(float)
ys = []
for k in ["acc", "dec"]:
    df[f"{k}_lo_contrib"] = 100 * df[f"{k}_lo"] / df["n_pairs"]
    df[f"{k}_hi_contrib"] = 100 * (df[f"{k}_n05"] - df[f"{k}_lo"]) / df["n_pairs"]
    df[f"{k}_lo_rate"] = np.where(df["n_pairs_lo"] > 0, 100 * df[f"{k}_lo"] / df["n_pairs_lo"].clip(lower=1), np.nan)
    nhi = df["n_pairs"] - df["n_pairs_lo"]
    df[f"{k}_hi_rate"] = np.where(nhi > 0, 100 * (df[f"{k}_n05"] - df[f"{k}_lo"]) / nhi.clip(lower=1), np.nan)
    ys += [f"{k}_lo_contrib", f"{k}_hi_contrib"]
df["hi_pair_share"] = 100 * (1 - df["n_pairs_lo"] / df["n_pairs"])
ys += ["hi_pair_share"]
tub = df["mode_code"] == 1
ever = df.loc[tub, "user_code"].unique()
sw = np.intersect1d(df.loc[tub & df["month_code"].isin([8, 9]), "user_code"].unique(),
                    df.loc[~tub & (df["month_code"] == 10), "user_code"].unique())
df["sw"] = df["user_code"].isin(sw).astype(float)
df["ctl"] = (~df["user_code"].isin(ever)).astype(float)

RES = {"phase2_additive": p2(df, ys, C22, None, "A7 add")}
for k in ["acc", "dec"]:
    for b in ["lo", "hi"]:
        y = f"{k}_{b}_rate"
        RES[f"phase2_{y}"] = p2(df.dropna(subset=[y]), [y], C22, None, f"A7 cond")
g = df[(df["mode_code"] == 0) & df["month_code"].isin([8, 9, 10]) & (df["sw"].eq(1) | df["ctl"].eq(1))].copy()
g["sw_post"] = g["sw"] * (g["month_code"] == 10)
r = fit(g, ys, ["sw_post"] + C22)
RES["switcher_STD"] = {y: c(r, y, "sw_post") for y in ys}
for y in ys:
    e = RES["switcher_STD"][y]
    log(f"[A7 sw STD] {y:14s} b={e['b']:+.5f} 90%[{e['lo90']:+.5f},{e['hi90']:+.5f}] p={e['p']:.3f}")
pre = df[df["post_dec"] == 0]
RES["pre_means_by_mode"] = pre.groupby("mode_code")[ys].mean().to_dict(orient="index")
log(pre.groupby("mode_code")[ys].mean().round(4).to_string())
(W / "p3_band.json").write_text(json.dumps(RES, indent=1, default=float))
log("DONE")
