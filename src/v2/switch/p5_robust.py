"""Full-panel replacements for the Phase II robustness appendix and the exposure equivalence tests.

R1 main DiD (any_acc, any_dec, any_spd, rates): SE by city / month / two-way, Holm and BH, R^2 overall and within-rider
R2 Oster (2019) bound (short = treatment only, no FE; full = R1)
R3 placebo fake bans (Sep, Oct) on pre-ban data: no trends, city linear trends, city linear + quadratic trends
R4 city-level checks: Nov->Dec change on dose (continuous DiD, permutation p), Pearson r with TUB-share change, 2x2 ATT
R5 trip-level subsamples: night (22-06), weekend, long trips (> median distance), 9-city urban
R6 exposure equivalence: Cohen's d on rider change scores (all modes), main (Oct-Nov vs Dec) and placebo (Aug-Sep vs Oct-Nov)
Output: data_parquet/v2/r2_switch/p5_robust.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from fe_est import fit  # noqa: E402
from p2_full import C22, W, load, log  # noqa: E402

RES = {}
YS = ["any_acc", "any_dec", "any_spd", "rate_acc", "rate_dec"]


def save():
    (W / "p5_robust.json").write_text(json.dumps(RES, indent=1, default=float))


def holm_bh(p):
    p = np.asarray(p)
    m, o = len(p), np.argsort(p)
    holm = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))[np.argsort(o)]
    bh = np.minimum(1, np.minimum.accumulate((p[o] * m / (np.arange(m) + 1))[::-1])[::-1])[np.argsort(o)]
    return holm.tolist(), bh.tolist(), np.minimum(1, m * p).tolist()


def ols_short(y, x):
    X = np.c_[np.ones_like(x), x]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return float(b[1]), float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum())


def d_change(per, ids_sw, ys):
    """per: rider x {pre, post} means (MultiIndex columns (y, post)); Cohen's d of switcher - control change."""
    out = {}
    for y in ys:
        ch = (per[(y, True)] - per[(y, False)]).dropna()
        a, b = ch[ch.index.isin(ids_sw)], ch[~ch.index.isin(ids_sw)]
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        z = stats.norm.ppf(0.95)
        out[y] = {"n_sw": int(len(a)), "n_ctl": int(len(b)), "diff": float(diff), "sd_change": float(sp),
                  "d": float(diff / sp), "d_lo90": float((diff - z * se) / sp), "d_hi90": float((diff + z * se) / sp),
                  "ctl_pre_mean": float(per.loc[b.index, (y, False)].mean())}
        log(f"   {y:16s} d={diff / sp:+.4f} [{(diff - z * se) / sp:+.4f},{(diff + z * se) / sp:+.4f}] diff={diff:+.4f} "
            f"n_sw={len(a):,} n_ctl={len(b):,}")
    return out


def exposure(df, sw, pre, post, days_pre, days_post):
    g = df[df["month_code"].isin(pre + post) & (df["sw"].eq(1) | df["ctl"].eq(1))].copy()
    g["post"] = g["month_code"].isin(post)
    g["dist_km"] = g["distance"] / 1000
    g["dur_min"] = g["travel_time"] / 60
    m = g.groupby(["user_code", "post"]).agg(trips=("month_code", "size"), dist_km=("dist_km", "mean"),
                                              dur_min=("dur_min", "mean"), night22=("night22", "mean"),
                                              weekend=("is_weekend", "mean")).unstack()
    m = m.dropna()                                        # riders active in both periods
    m[("trips_per_30d", False)] = m[("trips", False)] / days_pre * 30
    m[("trips_per_30d", True)] = m[("trips", True)] / days_post * 30
    return d_change(m, sw, ["trips_per_30d", "dist_km", "dur_min", "night22", "weekend"])


def main():
    df, sw, dbar = load()
    df["any_spd"] = (pd.read_parquet(W / "frame_rates.parquet", columns=["speed_max_arr"])["speed_max_arr"] > 25).astype(float)
    df["city_month"] = df["city_id"].astype(np.int64) * 100 + df["month_code"]

    log("== R1 main with alternative clustering, R^2 ==")
    r = fit(df, YS, ["treat_x_post"] + C22, extra_cl=["month_code", "city_month"])
    R1 = {}
    for y in YS:
        e = r["y"][y]["treat_x_post"]
        se_m = r["se_extra"]["month_code"][y]["treat_x_post"]
        se_cm = r["se_extra"]["city_month"][y]["treat_x_post"]
        se_tw = float(np.sqrt(max(e["se"] ** 2 + se_m ** 2 - se_cm ** 2, 0)))
        r2 = 1 - r["ssr"][y] / r["tss_raw"][y]
        R1[y] = {"b": e["b"], "se_city": e["se"], "p_city": e["p"], "se_month": se_m,
                 "p_month": float(2 * stats.t.sf(abs(e["b"] / se_m), 10)), "se_twoway": se_tw,
                 "p_twoway": float(2 * stats.t.sf(abs(e["b"] / se_tw), 10)),
                 "r2": r2, "r2_within_rider": 1 - r["ssr"][y] / r["tss_within"][y],
                 "r2_adj": 1 - (1 - r2) * (r["n"] - 1) / (r["n"] - r["k_tot"]), "avg_city": e["b"] * dbar,
                 "avg_lo": e["lo"] * dbar, "avg_hi": e["hi"] * dbar}
        log(f"[R1] {y:9s} b={e['b']:+.5f} se city={e['se']:.5f} (p={e['p']:.4f}) month={se_m:.5f} two-way={se_tw:.5f} "
            f"R2={r2:.4f} within={R1[y]['r2_within_rider']:.4f} adj={R1[y]['r2_adj']:.4f} avg-city={e['b'] * dbar:+.4f}")
    holm, bh, bonf = holm_bh([R1["any_acc"]["p_city"], R1["any_dec"]["p_city"]])
    RES["R1"] = R1 | {"_mt_binary": {"bonferroni": bonf, "holm": holm, "bh": bh}, "_n": r["n"], "_users": r["users"]}
    log(f"[R1] multiple testing (acc, dec): Bonferroni {bonf} Holm {holm} BH {bh}")
    save()

    log("== R2 Oster ==")
    RES["R2"] = {}
    for y in ["any_acc", "any_dec", "any_spd"]:
        bs, r2s = ols_short(df[y].to_numpy(float), df["treat_x_post"].to_numpy(float))
        bf, r2f = R1[y]["b"], R1[y]["r2"]
        rmax = min(1.0, 1.3 * r2f)
        bstar = bf - (bs - bf) * (rmax - r2f) / (r2f - r2s)
        RES["R2"][y] = {"b_short": bs, "r2_short": r2s, "b_full": bf, "r2_full": r2f, "r2_max": rmax, "b_star": bstar}
        log(f"[R2] {y}: short {bs:+.4f} (R2 {r2s:.4f}) full {bf:+.4f} (R2 {r2f:.4f}) Rmax {rmax:.4f} beta* {bstar:+.4f}")
    save()

    log("== R3 placebo with city trends (pre-ban only) ==")
    pre = df[df["post_dec"] == 0].copy()
    cities = sorted(pre["city_id"].unique())[1:]
    t = pre["month_code"].to_numpy(float)
    lin, quad = [], []
    for c in cities:
        m = (pre["city_id"].to_numpy() == c)
        pre[f"lt{c}"], pre[f"qt{c}"] = m * t, m * t ** 2
        lin.append(f"lt{c}"); quad.append(f"qt{c}")
    RES["R3"] = {}
    for fake, lab in [(7, "Sep"), (8, "Oct")]:
        pre["treat_x_post"] = pre["tub_share_nov"] * (pre["month_code"] >= fake)
        for tl, extra in [("none", []), ("linear", lin), ("quadratic", lin + quad)]:
            rr = fit(pre, YS[:3] + YS[3:], ["treat_x_post"] + C22 + extra)
            RES["R3"][f"{lab}|{tl}"] = {y: rr["y"][y]["treat_x_post"] for y in YS}
            log(f"[R3] {lab} {tl:9s} " + "  ".join(f"{y}={rr['y'][y]['treat_x_post']['b']:+.4f}(p={rr['y'][y]['treat_x_post']['p']:.3f})" for y in YS))
        save()
    del pre

    log("== R4 city-level ==")
    cm = df[df["month_code"].isin([9, 10])].groupby(["city_id", "month_code"]).agg(
        **{y: (y, "mean") for y in YS}, tub=("mode_code", lambda m: (m == 1).mean()), dose=("tub_share_nov", "first"), n=("mode_code", "size"))
    cm = cm[cm["n"] >= 100].unstack("month_code").dropna()
    RES["R4"] = {"n_cities": int(len(cm))}
    rng = np.random.default_rng(42)
    dose = cm[("dose", 9)].to_numpy()
    dtub = (cm[("tub", 10)] - cm[("tub", 9)]).to_numpy()
    hi = dose > np.median(dose)
    for y in YS:
        dy = (cm[(y, 10)] - cm[(y, 9)]).to_numpy()
        X = np.c_[np.ones_like(dose), dose]
        b = np.linalg.lstsq(X, dy, rcond=None)[0]
        res = dy - X @ b
        XtXi = np.linalg.inv(X.T @ X)
        se = np.sqrt((XtXi @ (X.T * res ** 2) @ X @ XtXi)[1, 1] * len(dy) / (len(dy) - 2))
        perm = np.array([np.polyfit(rng.permutation(dose), dy, 1)[0] for _ in range(5000)])
        pr, pp = stats.pearsonr(dtub, dy)                  # as in the manuscript: change in TUB share vs change in outcome
        att = dy[hi].mean() - dy[~hi].mean()
        att_se = np.sqrt(dy[hi].var(ddof=1) / hi.sum() + dy[~hi].var(ddof=1) / (~hi).sum())
        RES["R4"][y] = {"slope": float(b[1]), "slope_se_hc1": float(se), "perm_p": float((np.abs(perm) >= abs(b[1])).mean()),
                        "pearson_r": float(pr), "pearson_p": float(pp), "att_2x2": float(att), "att_se": float(att_se)}
        log(f"[R4] {y:9s} slope={b[1]:+.4f} ({se:.4f}) perm p={RES['R4'][y]['perm_p']:.4f} | r(dTUB, dy)={pr:+.3f} p={pp:.2g} "
            f"| 2x2 ATT={att:+.4f} ({att_se:.4f})")
    save()

    log("== R5 subsamples (trip level) ==")
    RES["R5"] = {}
    med = df["distance"].median()
    for lab, m in [("night", df["night22"] == 1), ("weekend", df["is_weekend"] == 1), ("long", df["distance"] > med),
                   ("urban9", df["is_urban"] == 1)]:
        d = df[m]
        ctrl = [c for c in C22 if not ((lab == "night" and c == "night22") or (lab == "weekend" and c == "is_weekend"))]
        rr = fit(d, YS[:3], ["treat_x_post"] + ctrl)
        db = float(d["tub_share_nov"].mean())
        RES["R5"][lab] = {y: rr["y"][y]["treat_x_post"] | {"avg_city": rr["y"][y]["treat_x_post"]["b"] * db} for y in YS[:3]} | {"_n": rr["n"]}
        log(f"[R5] {lab:8s} N={rr['n']:,} " + "  ".join(
            f"{y}={100 * rr['y'][y]['treat_x_post']['b'] * db:+.2f}pp(p={rr['y'][y]['treat_x_post']['p']:.3f})" for y in YS[:3]))
    save()

    log("== R6 exposure equivalence (all modes, riders active in both periods) ==")
    log(" main Oct-Nov vs Dec")
    RES["R6_main"] = exposure(df, sw, [8, 9], [10], 61, 31)
    log(" placebo Aug-Sep vs Oct-Nov")
    RES["R6_placebo"] = exposure(df, sw, [6, 7], [8, 9], 61, 61)
    save()
    log("DONE")


if __name__ == "__main__":
    main()
