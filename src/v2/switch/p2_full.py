"""TR-F revision, items 2-3: every Phase II / benchmark / robustness number on the FULL trip panel with the
manuscript's night definition (22:00-06:00). Replaces the 25% rider-sample numbers of r2_all_checks.py and
r2_speed_checks.py.

Frame: frame_rates.parquet (20,361,909 trips Feb-Dec). Estimator fe_est.fit: y ~ x + controls | rider + city +
month, CRV1 by city. Dose = city November TUB share; avg-city effect = beta x mean city dose.

Sections
  P0 reproduce Yoo a3 (night 19-06) for the binary outcomes; then night 22-06, with and without controls
  P1 all outcomes (binary, rates, speed mean/p85, share >= 20 km/h), event study (Nov ref), placebo posts Sep/Oct
  P2 within-rider TUB-STD benchmark on pre-ban trips (raw; + log trip length) and the implied avg-city forecast
  P3 city groups: 8-city metropolitan (manuscript text) and 9-city is_urban (Yoo)
  P4 distance >= 100 m
  P5 harsh-threshold sweep 0.3-0.6 m/s^2: Phase II + switcher within-STD DiD and Cohen's d
  P6 subgroup Phase II for the forest figure (rider median splits on Sep-Nov history, as Phase I masks)
  P7 pre/post descriptives and sample counts
Output: data_parquet/v2/r2_switch/p2_full.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fe_est import fit  # noqa: E402
from s1_switcher import change_d  # noqa: E402

W = Path(__file__).resolve().parents[3] / "data_parquet/v2/r2_switch"
RES: dict = {}
METRO8 = {"Seoul", "Busan", "Incheon", "Daegu", "Daejeon", "Gwangju", "Ulsan", "Sejong"}
C19 = ["is_night", "is_weekend", "same_route", "log_consec_days"]
C22 = ["night22", "is_weekend", "same_route", "log_consec_days"]
BIN, RATE, SPD = ["any_acc", "any_dec"], ["rate_acc", "rate_dec"], ["speed_mean", "speed_p85", "share_ge20"]
THR = ["03", "04", "05", "06"]


def log(*a):
    print(*a, flush=True)


def save():
    (W / "p2_full.json").write_text(json.dumps(RES, indent=1, default=float))


def load():
    cols = ["user_code", "city_id", "month_code", "mode_code", "n_pairs", "n_pts", "n_pts_ge20", "is_night",
            "is_night_22_06", "is_weekend", "same_route", "log_consec_days", "distance", "travel_time",
            "speed_mean", "speed_p85", "tub_share_nov", "has_nov", "post_dec", "treat_x_post", "is_urban"] + \
           [f"{k}_n{t}" for t in THR for k in ["acc", "dec"]]
    df = pd.read_parquet(W / "frame_rates.parquet", columns=cols)
    for t in THR:
        for k in ["acc", "dec"]:
            df[f"rate_{k}_{t}"] = 100 * df[f"{k}_n{t}"] / df["n_pairs"]
            df[f"any_{k}_{t}"] = (df[f"{k}_n{t}"] > 0).astype(float)
    df["rate_acc"], df["rate_dec"] = df["rate_acc_05"], df["rate_dec_05"]
    df["any_acc"], df["any_dec"] = df["any_acc_05"], df["any_dec_05"]
    df["share_ge20"] = 100 * df["n_pts_ge20"] / df["n_pts"]
    df["night22"] = df["is_night_22_06"].astype(float)
    df["log_npts"] = np.log(df["n_pts"])
    names = pd.read_csv(W / "city_ids_rates.csv", encoding="utf-8-sig").set_index("city_id")["city"]
    df["city"] = df["city_id"].map(names)
    tub = df["mode_code"] == 1
    ever = df.loc[tub, "user_code"].unique()
    sw = np.intersect1d(df.loc[tub & df["month_code"].isin([8, 9]), "user_code"].unique(),
                        df.loc[~tub & (df["month_code"] == 10), "user_code"].unique())
    df["sw"] = df["user_code"].isin(sw).astype(float)
    df["ctl"] = (~df["user_code"].isin(ever)).astype(float)
    dose = df[df["has_nov"] == 1].groupby("city_id")["tub_share_nov"].first()
    print(f"dose: city mean {dose.mean():.4f}, trip-weighted {df['tub_share_nov'].mean():.4f}", flush=True)
    return df, sw, float(df["tub_share_nov"].mean())


def c(r, y, x="treat_x_post"):
    return {k: float(v) for k, v in r["y"][y][x].items()}


def p2(d, ys, ctrl, dbar, label):
    """dbar is ignored: as in Yoo a3, the avg-city effect scales beta by the TRIP-weighted mean dose of the sample."""
    r = fit(d, ys, ["treat_x_post"] + ctrl)
    dbar = float(d["tub_share_nov"].mean())
    out = {"_n": r["n"], "_users": r["users"], "_cities": r["cities"], "_dose_trip": dbar}
    for y in ys:
        e = c(r, y)
        pre = float(d.loc[d["post_dec"] == 0, y].mean())
        out[y] = e | {"avg_city": e["b"] * dbar, "avg_lo": e["lo"] * dbar, "avg_hi": e["hi"] * dbar, "pre_mean": pre}
        log(f"[{label}] {y:12s} b={e['b']:+.5f} se={e['se']:.5f} p={e['p']:.4f} avg-city={e['b'] * dbar:+.4f} "
            f"[{e['lo'] * dbar:+.4f},{e['hi'] * dbar:+.4f}] pre={pre:.4f} ({100 * e['b'] * dbar / pre:+.1f}%)")
    log(f"[{label}] N={r['n']:,} riders={r['users']:,} G={r['cities']} dose(trip-weighted)={dbar:.4f}")
    return out


def event_placebo(df, ys, ctrl):
    d = df.copy()
    months = [m for m in range(11) if m != 9]
    for m in months:
        d[f"es{m}"] = d["tub_share_nov"] * (d["month_code"] == m)
    r = fit(d, ys, [f"es{m}" for m in months] + ctrl)
    es = {y: {m: c(r, y, f"es{m}") for m in months} for y in ys}
    pre = df[df["post_dec"] == 0].copy()
    plc = {}
    for fake in (7, 8):                               # fake ban in Sep / Oct, pre-ban data only
        pre["treat_x_post"] = pre["tub_share_nov"] * (pre["month_code"] >= fake)
        rr = fit(pre, ys, ["treat_x_post"] + ctrl)
        plc[fake] = {y: c(rr, y) for y in ys}
    for y in ys:
        log(f"[P1 ES] {y:12s} " + "  ".join(f"{m}:{es[y][m]['b']:+.4f}({es[y][m]['p']:.2f})" for m in months) +
            f" | placebo Sep p={plc[7][y]['p']:.3f} Oct p={plc[8][y]['p']:.3f}")
    return {"event": es, "placebo": plc}


def benchmark(df, ys, ctrl, dbar, p2res):
    pre = df[(df["post_dec"] == 0) & df["mode_code"].isin([0, 1])].copy()
    pre["is_tub"] = (pre["mode_code"] == 1).astype(float)
    sh = pre.groupby("user_code")["is_tub"].transform("mean")
    pre = pre[(sh > 0) & (sh < 1)]
    out = {}
    for lab, xs in [("raw", ["is_tub"] + ctrl), ("len_adj", ["is_tub", "log_npts"] + ctrl)]:
        r = fit(pre, ys, xs)
        for y in ys:
            g = c(r, y, "is_tub")
            fc, act = -dbar * g["b"], p2res[y]["avg_city"]
            out[f"{y}/{lab}"] = {"gap": g, "forecast": fc, "actual": act, "actual_ci": [p2res[y]["avg_lo"], p2res[y]["avg_hi"]],
                                 "actual_over_forecast": act / fc if fc else None}
            log(f"[P2 {lab:7s}] {y:12s} TUB-STD gap={g['b']:+.4f} forecast={fc:+.4f} actual={act:+.4f} "
                f"[{p2res[y]['avg_lo']:+.4f},{p2res[y]['avg_hi']:+.4f}] actual/forecast={act / fc:.2f}")
    log(f"[P2] riders with both modes pre-ban: {pre['user_code'].nunique():,}, trips {len(pre):,}")
    return out


def switcher_thr(df, sw):
    """Within-STD switcher DiD (Oct-Nov vs Dec) per threshold, rates and binary; Cohen's d on rates."""
    g = df[(df["mode_code"] == 0) & df["month_code"].isin([8, 9, 10]) & (df["sw"].eq(1) | df["ctl"].eq(1))].copy()
    g["sw_post"] = g["sw"] * (g["month_code"] == 10)
    ys = [f"{p}_{k}_{t}" for t in THR for k in ["acc", "dec"] for p in ["rate", "any"]]
    r = fit(g, ys, ["sw_post"] + C22)
    dd = change_d(df, sw, [8, 9], [10], [f"rate_{k}_{t}" for t in THR for k in ["acc", "dec"]])
    out = {}
    for y in ys:
        e = c(r, y, "sw_post")
        out[y] = e | ({"cohen_d": dd[y]} if y in dd else {})
        extra = f" d={dd[y]['d']:+.4f} [{dd[y]['d_lo90']:+.4f},{dd[y]['d_hi90']:+.4f}]" if y in dd else ""
        log(f"[P5 sw] {y:12s} b={e['b']:+.5f} 90%[{e['lo90']:+.5f},{e['hi90']:+.5f}] p={e['p']:.3f}{extra}")
    return out


def subgroups(df):
    h = df[df["month_code"].isin([7, 8, 9])].copy()
    prior = df.groupby("user_code").cumcount()                   # prior trips since Feb (as Phase I log_exp)
    h["log_exp"] = np.log1p(prior.loc[h.index])
    a = h.groupby("user_code").agg(exp=("log_exp", "max"), night=("night22", "mean"), same=("same_route", "mean"))
    out = {}
    for col, lab in [("exp", "Experience"), ("night", "Night-freq"), ("same", "Same-route")]:
        med = a[col].median()
        out[f"{lab}: high"] = a.index[a[col] > med]
        out[f"{lab}: low"] = a.index[a[col] <= med]
    return out


def main():
    df, sw, dbar = load()
    log(f"frame trips={len(df):,} riders={df['user_code'].nunique():,} dose mean (cities)={dbar:.4f} switchers={len(sw):,}")
    RES["dose_mean"] = dbar

    log("== P0 binary: night 19-06 (Yoo a3), night 22-06, no controls ==")
    RES["P0_night19"] = p2(df, BIN, C19, dbar, "P0 n19")
    RES["P0_noctrl"] = p2(df, BIN + RATE, [], dbar, "P0 none")
    save()
    log("== P1 all outcomes, night 22-06 ==")
    ALL = BIN + RATE + SPD
    RES["P1_main"] = p2(df, ALL, C22, dbar, "P1")
    RES["P1_es"] = event_placebo(df, ALL, C22)
    save()
    log("== P2 within-rider benchmark ==")
    RES["P2_benchmark"] = benchmark(df, ALL, C22, dbar, RES["P1_main"])
    save()
    log("== P3 city groups ==")
    RES["P3"] = {}
    for lab, m in [("metro8", df["city"].isin(METRO8)), ("nonmetro8", ~df["city"].isin(METRO8)),
                   ("urban9", df["is_urban"] == 1), ("nonurban9", df["is_urban"] != 1)]:
        RES["P3"][lab] = p2(df[m], BIN + RATE + ["speed_mean"], C22, dbar, f"P3 {lab}")
        RES["P3"][lab]["_cities_list"] = sorted(df.loc[m, "city"].dropna().unique().tolist())
    save()
    log("== P4 distance >= 100 m ==")
    d100 = df[df["distance"] >= 100]
    RES["P4"] = {"dropped_share": 1 - len(d100) / len(df)} | p2(d100, ALL, C22, dbar, "P4")
    log(f"[P4] dropped {100 * RES['P4']['dropped_share']:.2f}%")
    del d100
    save()
    log("== P5 thresholds ==")
    ys = [f"{p}_{k}_{t}" for t in THR for k in ["acc", "dec"] for p in ["rate", "any"]]
    RES["P5_phase2"] = p2(df, ys, C22, dbar, "P5")
    RES["P5_switcher"] = switcher_thr(df, sw)
    save()
    log("== P6 subgroups ==")
    RES["P6"] = {}
    for lab, ids in subgroups(df).items():
        RES["P6"][lab] = p2(df[df["user_code"].isin(ids)], BIN + RATE, C22, dbar, f"P6 {lab}") | {"_riders_def": int(len(ids))}
    save()
    log("== P7 descriptives ==")
    df["period"] = np.select([df["month_code"] <= 8, df["month_code"] == 9], ["Feb-Oct", "Nov"], "Dec")
    g = df.groupby("period")
    desc = pd.DataFrame({
        "trips": g.size(), "riders": g["user_code"].nunique(), "months": g["month_code"].nunique(),
        "TUB": g["mode_code"].apply(lambda m: (m == 1).mean()), "STD": g["mode_code"].apply(lambda m: (m == 0).mean()),
        "ECO": g["mode_code"].apply(lambda m: (m == 2).mean()), "speed_mean": g["speed_mean"].mean(),
        "speed_p85": g["speed_p85"].mean(), "share_ge20": g["share_ge20"].mean(),
        "dist_median_m": g["distance"].median(), "dur_median_s": g["travel_time"].median(),
        "any_acc": g["any_acc"].mean(), "any_dec": g["any_dec"].mean(), "rate_acc": g["rate_acc"].mean(),
        "rate_dec": g["rate_dec"].mean(), "night22": g["night22"].mean()}).loc[["Feb-Oct", "Nov", "Dec"]]
    desc["trips_per_month"] = desc["trips"] / desc["months"]
    log(desc.T.round(4).to_string())
    RES["P7_desc"] = desc.to_dict(orient="index")
    cnt = df["user_code"].map(df["user_code"].value_counts())
    RES["P7_counts"] = {"trips": len(df), "riders": int(df["user_code"].nunique()), "trips_nonsingleton": int((cnt >= 2).sum()),
                        "riders_nonsingleton": int(df.loc[cnt >= 2, "user_code"].nunique()), "cities": int(df["city_id"].nunique())}
    log(RES["P7_counts"])
    save()
    log("DONE")


if __name__ == "__main__":
    main()
