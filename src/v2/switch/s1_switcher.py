"""TR-F revision, full panel: switcher pre-trend diagnosis and the switcher comparison with the manuscript's
night definition (22:00-06:00).

Frame: data_parquet/v2/r2_switch/frame_rates.parquet (Yoo's a6/a7 pipeline, rebuilt here from the raw CSVs;
20,361,909 trips Feb-Dec, identical to Yoo's extract). month_code 0 = Feb ... 9 = Nov, 10 = Dec.
Groups (as in Yoo a12 and the manuscript): switchers = >=1 TUB trip in Oct-Nov and >=1 governed trip in Dec;
controls = no TUB trip in Feb-Dec. Estimator: y ~ x + controls | rider + city + month, CRV1 by city (fe_est).

Sections
  V  validation: reproduce Yoo a12 A (main) and D (placebo) with his night definition (19-06)
  E1 monthly event study on STD trips, Jun-Dec (Nov = reference)
  E2 placebo Aug-Sep vs Oct-Nov and main Oct-Nov vs Dec, night 22-06
  E3 trend-adjusted DiD: switcher-specific linear trend estimated over Jun-Nov
  E4 matched controls (CEM on pre-ban activity), same tests
  E5 alternative switcher definition not selected on Oct-Nov (TUB users in Feb-Jul)
  E6 exposure (distance, duration, night 22-06, weekend) and channels (mode choice, speed on STD)
  E7 Cohen's d on rider change scores (as in a17) for the main and trend-adjusted contrasts
  E8 trip frequency: monthly conditional-Poisson event study, riders active in Oct-Nov and in Dec
Output: data_parquet/v2/r2_switch/s1_switcher.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from fe_est import fit  # noqa: E402

W = Path(__file__).resolve().parents[3] / "data_parquet/v2/r2_switch"
MON = {4: "Jun", 5: "Jul", 6: "Aug", 7: "Sep", 8: "Oct", 9: "Nov", 10: "Dec"}
RES: dict = {}
T90 = None


def log(*a):
    print(*a, flush=True)


def load():
    cols = ["user_code", "city_id", "month_code", "mode_code", "n_pairs", "acc_n05", "dec_n05", "is_night",
            "is_night_22_06", "is_weekend", "distance", "travel_time", "speed_mean", "n_pts", "n_pts_ge20"]
    df = pd.read_parquet(W / "frame_rates.parquet", columns=cols)
    df["rate_acc"] = 100 * df["acc_n05"] / df["n_pairs"]          # % of speed-record pairs
    df["rate_dec"] = 100 * df["dec_n05"] / df["n_pairs"]
    df["any_acc"] = (df["acc_n05"] > 0).astype(float)
    df["any_dec"] = (df["dec_n05"] > 0).astype(float)
    df["share_ge20"] = 100 * df["n_pts_ge20"] / df["n_pts"]
    df["night22"] = df["is_night_22_06"].astype(float)
    tub = df["mode_code"] == 1
    ever = df.loc[tub, "user_code"].unique()
    sw = np.intersect1d(df.loc[tub & df["month_code"].isin([8, 9]), "user_code"].unique(),
                        df.loc[~tub & (df["month_code"] == 10), "user_code"].unique())
    df["sw"] = df["user_code"].isin(sw).astype(float)
    df["ctl"] = (~df["user_code"].isin(ever)).astype(float)
    return df, sw, ever


def coef(r, y, x):
    c = r["y"][y][x]
    return {k: float(v) for k, v in c.items()}


def did(d, pre, post, ys, ctrl, wcol=None, extra=None):
    d = d[d["month_code"].isin(pre + post)].copy()
    d["sw_post"] = d["sw"] * d["month_code"].isin(post)
    xs = ["sw_post"] + (extra or []) + ctrl
    if extra and "sw_t" in extra:
        d["sw_t"] = d["sw"] * d["month_code"]
    r = fit(d, ys, xs, wcol=wcol)
    return {y: coef(r, y, "sw_post") for y in ys} | {"_n": r["n"], "_users": r["users"]}


def event(d, months, ref, ys, ctrl, wcol=None):
    d = d[d["month_code"].isin(months)].copy()
    xs = []
    for m in months:
        if m != ref:
            d[f"sw_m{m}"] = d["sw"] * (d["month_code"] == m)
            xs.append(f"sw_m{m}")
    r = fit(d, ys, xs + ctrl, wcol=wcol)
    out = {y: {MON[m]: (coef(r, y, f"sw_m{m}") if m != ref else {"b": 0.0, "se": 0.0, "lo": 0.0, "hi": 0.0})
               for m in months} for y in ys}
    # joint pre-period test (months before ref, excluding ref): Wald with diagonal SE is not valid; report each month
    return out


def show_event(label, ev, ys, scale=1.0):
    log(f"\n[{label}]")
    for y in ys:
        row = "  ".join(f"{m}:{c['b']*scale:+.4f}({c['se']*scale:.4f})" for m, c in ev[y].items())
        log(f"  {y:9s} {row}")


def show(label, r, ys):
    log(f"[{label}] n={r['_n']:,}")
    for y in ys:
        c = r[y]
        log(f"   {y:12s} b={c['b']:+.5f} se={c['se']:.5f} 90%CI[{c['lo90']:+.5f},{c['hi90']:+.5f}] p={c['p']:.4f}")


def modal_city(d):
    c = d.groupby(["user_code", "city_id"]).size().reset_index(name="n").sort_values(["user_code", "n"], ascending=[True, False])
    return c.drop_duplicates("user_code").set_index("user_code")["city_id"]


def cem_weights(df, sw_ids, ctl_mask_ids):
    """Coarsened exact matching on pre-ban activity (Jun-Nov): modal city, number of active months (0-6),
    decile of total trips Jun-Nov, decile of STD trips Jun-Nov. Rider-level weights: switchers 1, matched
    controls n_sw(s)/n_ctl(s) * N_ctl/N_sw; unmatched riders dropped."""
    pre = df[df["month_code"].between(4, 9) & (df["sw"].eq(1) | df["ctl"].eq(1))]
    pre = pre.assign(is_std=(pre["mode_code"] == 0).astype(int))
    g = pre.groupby("user_code")
    f = pd.DataFrame({"city": modal_city(pre), "act": g["month_code"].nunique(), "trips": g.size(),
                      "std": g["is_std"].sum(), "sw": g["sw"].first()})
    f["trips_q"] = pd.qcut(f["trips"].rank(method="first"), 10, labels=False)
    f["std_q"] = pd.qcut(f["std"].rank(method="first"), 10, labels=False)
    f["stratum"] = f["city"].astype(str) + "_" + f["act"].astype(str) + "_" + f["trips_q"].astype(str) + "_" + f["std_q"].astype(str)
    cnt = f.groupby(["stratum", "sw"]).size().unstack(fill_value=0)
    ok = cnt[(cnt[0.0] > 0) & (cnt[1.0] > 0)]
    f = f[f["stratum"].isin(ok.index)].copy()
    Nsw, Nct = ok[1.0].sum(), ok[0.0].sum()
    f["w"] = np.where(f["sw"] == 1, 1.0, f["stratum"].map(ok[1.0] / ok[0.0]) * Nct / Nsw)
    log(f"[CEM] strata matched {len(ok):,}; switchers kept {int(Nsw):,} of {int((cnt[1.0]).sum()):,}; "
        f"controls kept {int(Nct):,} of {int(cnt[0.0].sum()):,}")
    bal = f.assign(ww=np.where(f["sw"] == 1, 1, f["w"])).groupby("sw").apply(
        lambda x: pd.Series({k: np.average(x[k], weights=x["ww"]) for k in ["act", "trips", "std"]}))
    log("[CEM] weighted pre-ban activity by group (0 = control, 1 = switcher):\n" + bal.round(2).to_string())
    return f["w"], {"strata": int(len(ok)), "sw_kept": int(Nsw), "sw_all": int(cnt[1.0].sum()),
                    "ctl_kept": int(Nct), "ctl_all": int(cnt[0.0].sum()), "balance": bal.round(3).to_dict()}


def change_d(df, ids_sw, months_pre, months_post, ys):
    """Cohen's d on rider-level change scores (STD trips), Welch SE, 90% CI (as in Yoo a17)."""
    g = df[(df["mode_code"] == 0) & df["month_code"].isin(months_pre + months_post) & (df["sw"].eq(1) | df["ctl"].eq(1))].copy()
    g["post"] = g["month_code"].isin(months_post)
    m = g.groupby(["user_code", "post"])[ys].mean().unstack().dropna()
    out = {}
    for y in ys:
        ch = m[(y, True)] - m[(y, False)]
        a, b = ch[ch.index.isin(ids_sw)], ch[~ch.index.isin(ids_sw)]
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        z = stats.norm.ppf(0.95)
        out[y] = {"n_sw": int(len(a)), "n_ctl": int(len(b)), "diff": float(diff), "se": float(se), "sd_change": float(sp),
                  "d": float(diff / sp), "d_lo90": float((diff - z * se) / sp), "d_hi90": float((diff + z * se) / sp)}
    return out


def cpois_event(cnt, months, ref, label):
    """Conditional Poisson (rider FE) on rider-month counts: P_im ~ exp(tau_m + beta_m * sw_i).
    Newton on the multinomial likelihood; sandwich SE clustered by modal city. Returns beta_m (log points)."""
    Y = cnt[months].to_numpy(float)
    sw = cnt["sw"].to_numpy()
    N = Y.sum(1)
    M = len(months)
    ir = months.index(ref)
    # params: tau_m (m != first month), beta_m (m != ref)
    tau_idx = [j for j in range(M) if j != 0]
    beta_idx = [j for j in range(M) if j != ir]
    K = len(tau_idx) + len(beta_idx)

    def design_eta(th):
        eta = np.zeros((len(cnt), M))
        for k, j in enumerate(tau_idx):
            eta[:, j] += th[k]
        for k, j in enumerate(beta_idx):
            eta[:, j] += th[len(tau_idx) + k] * sw
        return eta

    # x_ijk: derivative of eta_ij wrt param k
    def xk(k):
        x = np.zeros((len(cnt), M))
        if k < len(tau_idx):
            x[:, tau_idx[k]] = 1.0
        else:
            x[:, beta_idx[k - len(tau_idx)]] = sw
        return x

    X = [xk(k) for k in range(K)]
    th = np.zeros(K)
    for _ in range(100):
        eta = design_eta(th)
        P = np.exp(eta - eta.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        R = Y - N[:, None] * P
        S = np.column_stack([(R * X[k]).sum(1) for k in range(K)])
        mk = [(P * X[k]).sum(1) for k in range(K)]
        H = np.array([[(N * ((P * X[a] * X[b]).sum(1) - mk[a] * mk[b])).sum() for b in range(K)] for a in range(K)])
        step = np.linalg.solve(H, S.sum(0))
        th += step
        if np.abs(step).max() < 1e-10:
            break
    gidx = pd.factorize(cnt["city"])[0]
    G = gidx.max() + 1
    Sg = np.zeros((G, K)); np.add.at(Sg, gidx, S)
    Hi = np.linalg.inv(H)
    V = Hi @ (Sg.T @ Sg) @ Hi * (G / (G - 1))
    t90 = stats.t.ppf(0.95, G - 1)
    out = {}
    for k, j in enumerate(beta_idx):
        b, se = th[len(tau_idx) + k], np.sqrt(V[len(tau_idx) + k, len(tau_idx) + k])
        out[MON[months[j]]] = {"b": float(b), "se": float(se), "pct": float(100 * np.expm1(b)),
                               "lo90_pct": float(100 * np.expm1(b - t90 * se)), "hi90_pct": float(100 * np.expm1(b + t90 * se)),
                               "p": float(2 * stats.t.sf(abs(b / se), G - 1))}
    out[MON[ref]] = {"b": 0.0, "se": 0.0, "pct": 0.0}
    log(f"[{label}] riders {len(cnt):,} (switchers {int(sw.sum()):,}, controls {int((sw == 0).sum()):,})")
    log("   " + "  ".join(f"{m}:{out[MON[m]]['pct']:+.1f}%" for m in months))
    return out


def main():
    df, sw_ids, ever = load()
    g = df[(df["sw"] == 1) | (df["ctl"] == 1)]
    std = g[g["mode_code"] == 0]
    gov = g[g["mode_code"] != 1]
    log(f"switchers {len(sw_ids):,}; controls {int(g.loc[g['ctl'] == 1, 'user_code'].nunique()):,}; STD trips {len(std):,}")
    RATES, BINS = ["rate_acc", "rate_dec"], ["any_acc", "any_dec"]
    Y = RATES + BINS
    C19, C22 = ["is_night", "is_weekend"], ["night22", "is_weekend"]

    # V: reproduce Yoo a12 (expected rate_acc: main +0.0006, placebo -0.0298; rate_dec: -0.0463, -0.0019)
    RES["V_main_19"] = did(std, [8, 9], [10], RATES, C19)
    RES["V_placebo_19"] = did(std, [6, 7], [8, 9], RATES, C19)
    show("V main Oct-Nov vs Dec, night 19-06 (Yoo a12 A)", RES["V_main_19"], RATES)
    show("V placebo Aug-Sep vs Oct-Nov, night 19-06 (Yoo a12 D)", RES["V_placebo_19"], RATES)

    # E2: main spec with night 22-06
    RES["E2_main"] = did(std, [8, 9], [10], Y + ["speed_mean", "share_ge20"], C22)
    RES["E2_placebo"] = did(std, [6, 7], [8, 9], Y, C22)
    show("E2 main Oct-Nov vs Dec, night 22-06", RES["E2_main"], Y + ["speed_mean", "share_ge20"])
    show("E2 placebo Aug-Sep vs Oct-Nov, night 22-06", RES["E2_placebo"], Y)

    # E1: monthly event study Jun-Dec, Nov reference
    months = [4, 5, 6, 7, 8, 9, 10]
    RES["E1_event"] = event(std, months, 9, Y + ["speed_mean"], C22)
    show_event("E1 event study, STD trips, switcher - control by month (Nov = 0)", RES["E1_event"], Y + ["speed_mean"])

    # E3: trend-adjusted DiD (switcher-specific linear trend over Jun-Dec; Dec effect = deviation from trend)
    RES["E3_trend_JunDec"] = did(std, [4, 5, 6, 7, 8, 9], [10], Y, C22, extra=["sw_t"])
    RES["E3_trend_AugDec"] = did(std, [6, 7, 8, 9], [10], Y, C22, extra=["sw_t"])
    show("E3 trend-adjusted, Jun-Nov trend", RES["E3_trend_JunDec"], Y)
    show("E3 trend-adjusted, Aug-Nov trend", RES["E3_trend_AugDec"], Y)

    # E4: CEM-matched controls
    w, RES["E4_cem_info"] = cem_weights(df, sw_ids, None)
    stdw = std.join(w.rename("w"), on="user_code", how="inner")
    RES["E4_main"] = did(stdw, [8, 9], [10], Y, C22, wcol="w")
    RES["E4_placebo"] = did(stdw, [6, 7], [8, 9], Y, C22, wcol="w")
    RES["E4_event"] = event(stdw, months, 9, Y, C22, wcol="w")
    RES["E4_trend_JunDec"] = did(stdw, [4, 5, 6, 7, 8, 9], [10], Y, C22, wcol="w", extra=["sw_t"])
    show("E4 CEM main", RES["E4_main"], Y)
    show("E4 CEM placebo", RES["E4_placebo"], Y)
    show_event("E4 CEM event study", RES["E4_event"], Y)
    show("E4 CEM trend-adjusted", RES["E4_trend_JunDec"], Y)

    # E5: alternative switchers = majority-TUB riders in Feb-Jul (months 0-5) with a governed trip in Dec
    early = df[df["month_code"].between(0, 5)].groupby("user_code")["mode_code"].agg(lambda s: (s == 1).mean())
    dec_gov = df.loc[(df["mode_code"] != 1) & (df["month_code"] == 10), "user_code"].unique()
    alt_ids = np.intersect1d(early.index[early >= 0.5], dec_gov)
    alt = df[df["user_code"].isin(alt_ids) | ~df["user_code"].isin(ever)].copy()
    alt["sw"] = alt["user_code"].isin(alt_ids).astype(float)
    astd = alt[alt["mode_code"] == 0]
    log(f"\n[E5] alternative switchers (TUB share >= 50% in Feb-Jul, governed in Dec): {len(alt_ids):,}")
    RES["E5_main"] = did(astd, [8, 9], [10], Y, C22)
    RES["E5_placebo"] = did(astd, [6, 7], [8, 9], Y, C22)
    RES["E5_event"] = event(astd, months, 9, Y, C22)
    show("E5 alt main", RES["E5_main"], Y)
    show("E5 alt placebo", RES["E5_placebo"], Y)
    show_event("E5 alt event study", RES["E5_event"], Y)

    # E6: exposure and channels, night 22-06
    gv = gov.copy()
    gv["is_std"] = (gv["mode_code"] == 0).astype(float) * 100
    RES["E6_exposure"] = did(gv, [8, 9], [10], ["distance", "travel_time"], C22)
    gv["night22p"], gv["weekendp"] = 100 * gv["night22"], 100 * gv["is_weekend"]
    RES["E6_exposure"].update(did(gv, [8, 9], [10], ["night22p", "weekendp"], []))
    RES["E6_std_share"] = did(gv, [8, 9], [10], ["is_std"], C22)
    RES["E6_pooled_gov"] = did(gv, [8, 9], [10], RATES, C22)
    for k in ["E6_exposure", "E6_std_share", "E6_pooled_gov"]:
        show(k, RES[k], [y for y in RES[k] if not y.startswith("_")])
    base = {y: float(gv.loc[(gv["sw"] == 0) & gv["month_code"].isin([8, 9]), y].mean()) for y in ["distance", "travel_time", "night22p", "weekendp"]}
    RES["E6_ctl_pre_mean"] = base
    log("   control pre-ban means: " + json.dumps({k: round(v, 3) for k, v in base.items()}))

    # E7: Cohen's d on rider change scores
    RES["E7_d_main"] = change_d(df, sw_ids, [8, 9], [10], RATES)
    RES["E7_d_placebo"] = change_d(df, sw_ids, [6, 7], [8, 9], RATES)
    for k in ["E7_d_main", "E7_d_placebo"]:
        for y, c in RES[k].items():
            log(f"[{k}] {y} d={c['d']:+.4f} [{c['d_lo90']:+.4f},{c['d_hi90']:+.4f}] sd_change={c['sd_change']:.4f} n_sw={c['n_sw']:,} n_ctl={c['n_ctl']:,}")
    for k in ["E3_trend_JunDec", "E4_trend_JunDec", "E4_main"]:
        RES[f"{k}_as_d"] = {y: {"d": RES[k][y]["b"] / RES["E7_d_main"][y]["sd_change"],
                                "d_lo90": RES[k][y]["lo90"] / RES["E7_d_main"][y]["sd_change"],
                                "d_hi90": RES[k][y]["hi90"] / RES["E7_d_main"][y]["sd_change"]} for y in RATES}
        log(f"[{k} in d units] " + json.dumps({y: {kk: round(v, 4) for kk, v in c.items()} for y, c in RES[f"{k}_as_d"].items()}))

    # E8: trip frequency event study (all modes), riders with >=1 trip in Oct-Nov and >=1 in Dec
    cm = [4, 5, 6, 7, 8, 9, 10]
    gg = g[g["month_code"].isin(cm)]
    cnt = gg.groupby(["user_code", "month_code"]).size().unstack(fill_value=0).reindex(columns=cm, fill_value=0)
    cnt["sw"] = cnt.index.isin(sw_ids).astype(float)
    cnt["city"] = modal_city(gg).reindex(cnt.index).to_numpy()
    both = ((cnt[8] + cnt[9]) > 0) & (cnt[10] > 0)
    RES["E8_freq_event_both"] = cpois_event(cnt[both], cm, 9, "E8 trips per rider-month, active Oct-Nov and Dec")
    allact = (cnt[4] + cnt[5] + cnt[6] + cnt[7] > 0) & both
    RES["E8_freq_event_long"] = cpois_event(cnt[allact], cm, 9, "E8 same, also active Jun-Sep")

    (W / "s1_switcher.json").write_text(json.dumps(RES, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    main()
