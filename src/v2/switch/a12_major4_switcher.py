"""Major 4: switcher comparison with equivalence tests, per-pair interval rate as the main outcome.

All parts use the raw re-extract frame (work/frame_rates.parquet), threshold 0.5 m/s^2.
Switchers: >=1 TUB trip in Oct-Nov 2023 and >=1 governed (STD/ECO) trip in Dec 2023.
Controls : no TUB trip in Feb-Dec 2023.
Model    : y ~ switcher x post + night + weekend | rider + city + month, city-clustered SE, 90% CI.

A. Intensity on STD trips (Oct-Nov vs Dec); margin = 20% of the switchers' pre-ban TUB - STD difference.
B. Exposure on governed trips (distance, duration, night, weekend); margin = 10% of the control pre-ban mean.
C. Intensity pooled over governed modes (STD + ECO), for comparison with the original composition check.
D. Placebo on STD trips (Aug-Sep vs Oct-Nov).
E. Trip counts by group and month (description only).
"""
from __future__ import annotations

import platform


def _no_wmi(*a, **k):
    raise OSError("WMI disabled")


platform._wmi_query = _no_wmi

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fe_est import fit  # noqa: E402

HERE = Path(__file__).parent
COLS = ["user_code", "city_id", "month_code", "mode_code", "n_pairs", "acc_n05", "dec_n05", "is_night",
        "is_night_22_06", "is_weekend", "distance", "travel_time", "speed_mean"]
df = pd.read_parquet(HERE / "work" / "frame_rates.parquet", columns=COLS)
df["rate_acc"] = (df["acc_n05"] / df["n_pairs"]).astype("float64")
df["rate_dec"] = (df["dec_n05"] / df["n_pairs"]).astype("float64")
res: dict = {}

tub = df["mode_code"] == 1
ever_tub = df.loc[tub, "user_code"].unique()
tub_on = df.loc[tub & df["month_code"].isin([8, 9]), "user_code"].unique()
gov_dec = df.loc[~tub & (df["month_code"] == 10), "user_code"].unique()
sw_ids = np.intersect1d(tub_on, gov_dec)
df["sw"] = df["user_code"].isin(sw_ids).astype(float)
df["ctl"] = (~df["user_code"].isin(ever_tub)).astype(float)
g = df[(df["sw"] == 1) | (df["ctl"] == 1)]
print(f"switchers {len(sw_ids):,}; never-TUB riders {int(g.loc[g['ctl'] == 1, 'user_code'].nunique()):,}")

YI = ["rate_acc", "rate_dec"]
pre_sw = g[(g["sw"] == 1) & g["month_code"].isin([8, 9]) & g["mode_code"].isin([0, 1])].copy()
pre_sw["is_tub"] = (pre_sw["mode_code"] == 1).astype(float)
gp = fit(pre_sw, YI, ["is_tub", "is_night", "is_weekend"])
gap = {y: gp["y"][y]["is_tub"]["b"] for y in YI}
std_pre = {y: float(pre_sw.loc[pre_sw["mode_code"] == 0, y].mean()) for y in YI}
print("switchers' pre-ban TUB - STD difference (within rider): " + ", ".join(f"{y} {gap[y]:+.5f}" for y in YI))
print("switchers' pre-ban STD mean: " + ", ".join(f"{y} {std_pre[y]:.5f}" for y in YI))
res["gap"], res["std_pre_mean"] = gap, std_pre


def did(d: pd.DataFrame, pre_m: list[int], post_m: list[int], ycols: list[str], xextra: list[str]) -> dict:
    d = d[d["month_code"].isin(pre_m + post_m)].copy()
    d["sw_post"] = d["sw"] * d["month_code"].isin(post_m)
    r = fit(d, ycols, ["sw_post"] + xextra)
    r["n_sw"] = int(d.loc[d["sw"] == 1, "user_code"].nunique())
    r["n_ctl"] = int(d.loc[d["ctl"] == 1, "user_code"].nunique())
    r["ctl_pre_mean"] = {y: float(d.loc[(d["ctl"] == 1) & d["month_code"].isin(pre_m), y].mean()) for y in ycols}
    return r


def show(label: str, r: dict, ycols: list[str], margin: dict, scale: dict) -> dict:
    print(f"\n== {label}: N={r['n']:,} trips, riders {r['users']:,} (switchers {r['n_sw']:,}, controls {r['n_ctl']:,}), cities {r['cities']}")
    out = {"n": r["n"], "users": r["users"], "n_sw": r["n_sw"], "n_ctl": r["n_ctl"], "cities": r["cities"], "y": {}}
    for y in ycols:
        c = r["y"][y]["sw_post"]
        m, u = margin[y], scale[y]
        eq = c["lo90"] > -m and c["hi90"] < m
        out["y"][y] = {**c, "margin": m, "equivalent": bool(eq), "ctl_pre_mean": r["ctl_pre_mean"][y]}
        print(f"   {y:<16s} b={c['b']*u:+.4f} se={c['se']*u:.4f} 90% CI [{c['lo90']*u:+.4f}, {c['hi90']*u:+.4f}] "
              f"margin +-{m*u:.4f} p={c['p']:.4f} ctl pre mean {r['ctl_pre_mean'][y]*u:.4f} -> {'equivalent' if eq else 'NOT equivalent'}")
    return out


m_int = {y: 0.2 * abs(gap[y]) for y in YI}
s_int = {y: 100.0 for y in YI}
std = g[g["mode_code"] == 0]
res["A_intensity_std"] = show("A. intensity, STD trips, Oct-Nov vs Dec (rates in % of pairs)",
                              did(std, [8, 9], [10], YI, ["is_night", "is_weekend"]), YI, m_int, s_int)

gov = g[g["mode_code"] != 1].copy()
gov["night"] = gov["is_night"].astype(float)
gov["night2206"] = gov["is_night_22_06"].astype(float)
gov["weekend"] = gov["is_weekend"].astype(float)
r1 = did(gov, [8, 9], [10], ["distance", "travel_time"], ["is_night", "is_weekend"])
r2 = did(gov, [8, 9], [10], ["night", "night2206", "weekend"], [])
r1["y"].update(r2["y"])
r1["ctl_pre_mean"].update(r2["ctl_pre_mean"])
YE = ["distance", "travel_time", "night", "night2206", "weekend"]
m_exp = {y: 0.10 * r1["ctl_pre_mean"][y] for y in YE}
s_exp = {"distance": 1.0, "travel_time": 1.0, "night": 100.0, "night2206": 100.0, "weekend": 100.0}
res["B_exposure_gov"] = show("B. exposure, governed trips, Oct-Nov vs Dec (m, s, % of trips)", r1, YE, m_exp, s_exp)

res["C_intensity_pooled"] = show("C. intensity, governed modes pooled (STD + ECO), Oct-Nov vs Dec",
                                 did(gov, [8, 9], [10], YI, ["is_night", "is_weekend"]), YI, m_int, s_int)
gov["is_std"] = (gov["mode_code"] == 0).astype(float)
r = did(gov, [8, 9], [10], ["is_std"], ["is_night", "is_weekend"])
c = r["y"]["is_std"]["sw_post"]
res["C_std_share"] = c
print(f"   STD share among governed trips: b={100*c['b']:+.2f}pp 90% CI [{100*c['lo90']:+.2f}, {100*c['hi90']:+.2f}] p={c['p']:.4f}")
r = did(std, [8, 9], [10], ["speed_mean"], ["is_night", "is_weekend"])
c = r["y"]["speed_mean"]["sw_post"]
res["A_speed_mean_std"] = c
print(f"   mean speed on STD trips (km/h): b={c['b']:+.3f} 90% CI [{c['lo90']:+.3f}, {c['hi90']:+.3f}] p={c['p']:.4f}")

res["D_placebo_std"] = show("D. placebo, STD trips, Aug-Sep vs Oct-Nov",
                            did(std, [6, 7], [8, 9], YI, ["is_night", "is_weekend"]), YI, m_int, s_int)

print("\n== E. trips and riders by group and month (all modes; description only) ==")
gm = g[g["month_code"].isin([8, 9, 10])].copy()
gm["group"] = np.where(gm["sw"] == 1, "switchers", "never-TUB")
tab = gm.groupby(["group", "month_code"]).agg(trips=("n_pairs", "size"), riders=("user_code", "nunique"))
tab["trips_per_rider"] = tab["trips"] / tab["riders"]
print(tab.round(2).to_string())

(HERE / "a12_major4_results.json").write_text(json.dumps(res, indent=2, default=float))
print("\nsaved a12_major4_results.json")
