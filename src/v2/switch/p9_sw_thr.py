"""Switcher within-STD DiD per threshold with the switcher-test controls of s1_switcher (night 22-06, weekend),
so that the 0.5 column equals the main switcher estimate. Output data_parquet/v2/r2_switch/p9_sw_thr.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fe_est import fit  # noqa: E402
from p2_full import THR, W, c, load, log  # noqa: E402
from s1_switcher import change_d  # noqa: E402

df, sw, _ = load()
g = df[(df["mode_code"] == 0) & df["month_code"].isin([8, 9, 10]) & (df["sw"].eq(1) | df["ctl"].eq(1))].copy()
g["sw_post"] = g["sw"] * (g["month_code"] == 10)
ys = [f"{p}_{k}_{t}" for t in THR for k in ["acc", "dec"] for p in ["rate", "any"]]
r = fit(g, ys, ["sw_post", "night22", "is_weekend"])
dd = change_d(df, sw, [8, 9], [10], [f"{p}_{k}_{t}" for t in THR for k in ["acc", "dec"] for p in ["rate", "any"]])
out = {"_n": r["n"], "_users": r["users"], "_sw_riders": int(g.loc[g.sw == 1, "user_code"].nunique()),
       "_ctl_riders": int(g.loc[g.ctl == 1, "user_code"].nunique())}
for y in ys:
    out[y] = c(r, y, "sw_post") | {"cohen_d": dd[y]}
    e = out[y]
    log(f"{y:12s} b={e['b']:+.5f} 90%[{e['lo90']:+.5f},{e['hi90']:+.5f}] p={e['p']:.3f} d={dd[y]['d']:+.4f} [{dd[y]['d_lo90']:+.4f},{dd[y]['d_hi90']:+.4f}] n_sw={dd[y]['n_sw']} n_ctl={dd[y]['n_ctl']}")
log(f"N={r['n']:,} riders={r['users']:,} sw={out['_sw_riders']:,} ctl={out['_ctl_riders']:,}")
(W / "p9_sw_thr.json").write_text(json.dumps(out, indent=1, default=float))
