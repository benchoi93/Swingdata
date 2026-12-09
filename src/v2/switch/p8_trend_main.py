"""Sensitivity of the main Phase II estimate to the pre-period window and to city-specific trends.
Specs: full Feb-Dec (baseline); Jun-Dec and Sep-Dec windows; Feb-Dec with city linear trends; with city linear +
quadratic trends. Output data_parquet/v2/r2_switch/p8_trend_main.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fe_est import fit  # noqa: E402
from p2_full import C22, W, load, log  # noqa: E402

YS = ["any_acc", "any_dec", "rate_acc", "rate_dec"]
df, sw, dbar = load()
cities = sorted(df["city_id"].unique())[1:]
t = df["month_code"].to_numpy(float)
cid = df["city_id"].to_numpy()
tr = {}
for c in cities:
    m = cid == c
    tr[f"lt{c}"], tr[f"qt{c}"] = m * t, m * t ** 2
df = pd.concat([df, pd.DataFrame(tr, index=df.index)], axis=1)
lin, quad = [f"lt{c}" for c in cities], [f"qt{c}" for c in cities]
RES = {}
for lab, d, extra in [("FebDec", df, []), ("JunDec", df[df["month_code"] >= 4], []), ("SepDec", df[df["month_code"] >= 7], []),
                      ("FebDec_lin", df, lin), ("FebDec_quad", df, lin + quad), ("JunDec_lin", df[df["month_code"] >= 4], lin)]:
    r = fit(d, YS, ["treat_x_post"] + C22 + extra)
    db = float(d["tub_share_nov"].mean())
    RES[lab] = {y: r["y"][y]["treat_x_post"] | {"avg_city": r["y"][y]["treat_x_post"]["b"] * db} for y in YS} | {"_n": r["n"]}
    log(f"[{lab:11s}] N={r['n']:,} " + "  ".join(
        f"{y}={r['y'][y]['treat_x_post']['b']:+.4f}({r['y'][y]['treat_x_post']['se']:.4f},p={r['y'][y]['treat_x_post']['p']:.3f})" for y in YS))
    (W / "p8_trend_main.json").write_text(json.dumps(RES, indent=1, default=float))
log("DONE")
