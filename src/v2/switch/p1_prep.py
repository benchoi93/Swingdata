"""Phase I on the full pre-ban data: build the design matrix once and save it for the GPU fit (p1_fit.py).

Rows: every pre-ban trip (Feb-Nov 2023) in frame_rates.parquet, in frame order (sorted by rider, date, hour).
Columns as in src/v2/r2_phase1_rplogit.design(): const, TUB, ECO, TUB x {log_exp, night, same_route},
ECO x log_exp, W = {night (22:00-06:00), weekend, same_route, log(1+consecutive riding days), log(1+prior trips)},
Mundlak means of W and of TUB and ECO over the rider's pre-ban history, city FE, month FE (first level dropped).
Outcomes: any high-acceleration / high-deceleration interval (0.5 m/s^2), any speed record above 25 km/h.
Also saves rider-level subgroup masks (median splits on Sep-Nov history) for the forest figure.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parents[3] / "data_parquet/v2/r2_switch"
OUT = W / "p1_full"
OUT.mkdir(exist_ok=True)

cols = ["user_code", "city_id", "month_code", "mode_code", "acc_n05", "dec_n05", "speed_max_arr",
        "is_night_22_06", "is_weekend", "same_route", "log_consec_days"]
fr = pd.read_parquet(W / "frame_rates.parquet", columns=cols)
fr["log_exp"] = np.log1p(fr.groupby("user_code", sort=False).cumcount())     # prior trips since Feb 2023
df = fr[fr["month_code"] <= 9].reset_index(drop=True)
del fr
assert (np.diff(df["user_code"].to_numpy()) >= 0).all(), "frame not sorted by rider"
df["TUB"] = (df["mode_code"] == 1).astype(float)
df["ECO"] = (df["mode_code"] == 2).astype(float)
df["night"] = df["is_night_22_06"].astype(float)
df["weekend"] = df["is_weekend"].astype(float)
df["log_consec"] = df["log_consec_days"].astype(float)
Wv = ["night", "weekend", "same_route", "log_consec", "log_exp"]
for c in Wv + ["TUB", "ECO"]:
    df[f"m_{c}"] = df.groupby("user_code", sort=False)[c].transform("mean")
cities, months = sorted(df["city_id"].unique()), sorted(df["month_code"].unique())

names = ["const", "TUB", "ECO", "TUB_x_log_exp", "TUB_x_night", "TUB_x_same_route", "ECO_x_log_exp"] + Wv + \
        [f"m_{c}" for c in Wv + ["TUB", "ECO"]] + [f"city_{c}" for c in cities[1:]] + [f"month_{m}" for m in months[1:]]
X = np.lib.format.open_memmap(OUT / "X.npy", mode="w+", dtype=np.float64, shape=(len(df), len(names)))
X[:, 0] = 1.0
X[:, 1], X[:, 2] = df["TUB"], df["ECO"]
X[:, 3] = df["TUB"] * df["log_exp"]
X[:, 4] = df["TUB"] * df["night"]
X[:, 5] = df["TUB"] * df["same_route"]
X[:, 6] = df["ECO"] * df["log_exp"]
for j, c in enumerate(Wv + [f"m_{c}" for c in Wv + ["TUB", "ECO"]]):
    X[:, 7 + j] = df[c]
base = 7 + len(Wv) + len(Wv) + 2
city = df["city_id"].to_numpy()
for j, c in enumerate(cities[1:]):
    X[:, base + j] = (city == c)
base += len(cities) - 1
mon = df["month_code"].to_numpy()
for j, m in enumerate(months[1:]):
    X[:, base + j] = (mon == m)
X.flush()
del X

np.save(OUT / "rider.npy", df["user_code"].to_numpy(np.int64))
np.save(OUT / "month.npy", mon.astype(np.int8))
np.save(OUT / "any_acc.npy", (df["acc_n05"] > 0).to_numpy(np.float64))
np.save(OUT / "any_dec.npy", (df["dec_n05"] > 0).to_numpy(np.float64))
np.save(OUT / "any_spd.npy", (df["speed_max_arr"] > 25).to_numpy(np.float64))

# subgroup masks: rider-level median splits on Sep-Nov pre-ban history (as in r2_phase1_rplogit.subgroups)
h = df[df["month_code"].isin([7, 8, 9])].groupby("user_code").agg(exp=("log_exp", "max"), night=("night", "mean"),
                                                                    same=("same_route", "mean"))
sub = {}
for c, lab in [("exp", "Experience"), ("night", "Night-freq"), ("same", "Same-route")]:
    med = h[c].median()
    for hl, ids in [("high", h.index[h[c] > med]), ("low", h.index[h[c] <= med])]:
        m = df["user_code"].isin(ids).to_numpy()
        np.save(OUT / f"mask_{lab}_{hl}.npy", m)
        sub[f"{lab}: {hl}"] = {"riders": int(len(ids)), "trips": int(m.sum()), "median": float(med)}
meta = {"names": names, "n_trips": int(len(df)), "n_riders": int(df["user_code"].nunique()), "n_cities": len(cities),
        "tub_share": float(df["TUB"].mean()), "outcome_means": {y: float(np.load(OUT / f"{y}.npy").mean()) for y in ["any_acc", "any_dec", "any_spd"]},
        "subgroups": sub}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: v for k, v in meta.items() if k != "names"}, indent=1), flush=True)
