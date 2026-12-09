"""Phase I random-parameters logit on ALL pre-ban trips (design from p1_prep.py), GPU.

usage: python p1_fit.py full  -> any_acc, any_dec, any_spd on Feb-Nov, forecasts overall + subgroup masks
       python p1_fit.py halves -> any_acc, any_dec on Feb-Jun (months 0-4) and Jul-Nov (5-9), stability check
Run in the train_stack venv with CUDA_VISIBLE_DEVICES set.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rp_gpu import RPLogitGPU

D = Path(__file__).resolve().parents[3] / "data_parquet/v2/r2_switch/p1_full"
meta = json.loads((D / "meta.json").read_text())
NAMES = meta["names"]
CF = ["TUB", "TUB_x_log_exp", "TUB_x_night", "TUB_x_same_route"]
PICK = ["const", "TUB", "ECO", "TUB_x_log_exp", "TUB_x_night", "TUB_x_same_route", "ECO_x_log_exp",
        "night", "weekend", "same_route", "log_consec", "log_exp"]
mode = sys.argv[1]
out_path = D / f"fit_{mode}.json"
out = json.loads(out_path.read_text()) if out_path.exists() else {}

Xall = np.load(D / "X.npy", mmap_mode="r")
rider = np.load(D / "rider.npy")
month = np.load(D / "month.npy")
jobs = [("all", None, y) for y in ["any_acc", "any_dec", "any_spd"]] if mode == "full" else \
       [(h, rows, y) for h, rows in [("FebJun", month <= 4), ("JulNov", month >= 5)] for y in ["any_acc", "any_dec"]]

cur, m = None, None
for sub, rows, ycol in jobs:
    key = f"{sub}|{ycol}"
    if key in out:
        continue
    if cur != sub:                                       # (re)build the model only when the row set changes
        del m
        torch.cuda.empty_cache()
        X = np.asarray(Xall) if rows is None else np.asarray(Xall[rows])
        keep = np.flatnonzero(np.abs(X).max(0) > 0)      # drop month dummies absent from a half
        X, names = X[:, keep], [NAMES[i] for i in keep]
        r = rider if rows is None else rider[rows]
        m = RPLogitGPU(X, np.zeros(len(X)), r, names.index("TUB"), names.index("ECO"), R=200, device="cuda:0", chunk=600_000)
        del X
        masks = {} if rows is not None else {
            p.stem[5:]: torch.as_tensor(np.load(p), device="cuda:0") for p in sorted(D.glob("mask_*.npy"))}
        cur = sub
    y = np.load(D / f"{ycol}.npy") if rows is None else np.load(D / f"{ycol}.npy")[rows]
    m.y = torch.as_tensor(y, dtype=torch.float64, device="cuda:0")
    ybar, N = float(y.mean()), len(y)
    p0 = np.r_[np.zeros(len(names)), 0.5, 0.5]
    p0[0] = np.log(ybar / (1 - ybar))
    t = time.time()
    m.negll_grad(p0)
    print(f"[{key}] N={N:,} riders={m.n:,} K={len(names)} one eval {time.time() - t:.1f}s", flush=True)
    t = time.time()
    m.fit(p0, maxiter=3000)
    print(f"[{key}] fit {time.time() - t:.0f}s conv={m.converged} nit={m.nit} ll={m.ll:.1f}", flush=True)
    ll_c = N * (ybar * np.log(ybar) + (1 - ybar) * np.log(1 - ybar))
    c = dict(zip(names + ["sigma_TUB", "sigma_ECO"], zip(m.p, m.se)))
    t = time.time()
    pred = m.predict([names.index(k) for k in CF], ndraw=200, masks=masks)
    print(f"[{key}] predict {time.time() - t:.0f}s", flush=True)
    res = {"n": N, "riders": m.n, "ybar": ybar, "converged": m.converged, "nit": m.nit, "loglik": m.ll,
           "r2_vs_const": 1 - m.ll / ll_c, "r2_vs_zero": 1 - m.ll / (-N * np.log(2)),
           "coef": {k: {"b": float(c[k][0]), "se": float(c[k][1])} for k in PICK + ["sigma_TUB", "sigma_ECO"]},
           "pred": pred, "p": m.p.tolist(), "names": names}
    out[key] = res
    out_path.write_text(json.dumps(out, indent=1, default=float))
    cf = res["coef"]
    print(f"[{key}] TUB={cf['TUB']['b']:+.3f}({cf['TUB']['se']:.3f}) sdT={abs(cf['sigma_TUB']['b']):.3f} "
          f"TUBxExp={cf['TUB_x_log_exp']['b']:+.3f}({cf['TUB_x_log_exp']['se']:.3f}) "
          f"TUBxNight={cf['TUB_x_night']['b']:+.3f}({cf['TUB_x_night']['se']:.3f}) "
          f"R2c={res['r2_vs_const']:.3f} R2z={res['r2_vs_zero']:.3f}", flush=True)
    for k, v in pred.items():
        print(f"     {k:22s} {v['delta_pp']:+.2f} pp {np.round(v['ci95_pp'], 2).tolist()}  base {100 * v['pr_as_is']:.2f}%", flush=True)
print("DONE", flush=True)
