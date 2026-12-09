"""y ~ x | rider + city + month, CRV1 by city. Numpy implementation that matches pyfixest
(coefficients and SE checked against phase2_fit_diagnostics.json in a1_02_reconcile.py).

Rider FE is removed by within-rider demeaning; city and month FE enter as rider-demeaned
dummies (FWL). Riders with a single trip are dropped, as in the original pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats

CHUNK = 400_000


def fit(d: pd.DataFrame, ycols: list[str], xcols: list[str], ci: float = 0.95, wcol: str | None = None,
        extra_cl: list[str] | None = None) -> dict:
    """wcol: optional RIDER-LEVEL weight column (constant within rider), e.g. CEM weights. Because the weight is
    constant within rider, within-rider demeaning is unchanged and WLS = OLS on rows scaled by sqrt(w).
    extra_cl: further cluster columns; their CRV1 SEs on xcols are returned in out["se_extra"][col][y] (unweighted only).
    Also returns per-outcome SSR and the within-rider TSS (for R^2)."""
    cnt = d["user_code"].map(d["user_code"].value_counts())
    d = d[cnt >= 2].sort_values("user_code", kind="stable")
    user = pd.factorize(d["user_code"])[0]
    city = pd.factorize(d["city_id"])[0]
    month = pd.factorize(d["month_code"])[0]
    n, ny, k = len(d), len(ycols), len(xcols)
    U, G, T = int(user.max()) + 1, int(city.max()) + 1, int(month.max()) + 1
    Z = d[ycols + xcols].to_numpy(dtype=float)
    sw_ = np.sqrt(d[wcol].to_numpy(dtype=float)) if wcol else None
    ecl = {c: pd.factorize(d[c])[0] for c in (extra_cl or [])}
    yraw = d[ycols].to_numpy(dtype=float)
    tss_raw = ((yraw - yraw.mean(0)) ** 2).sum(0)
    del yraw
    ucnt = np.bincount(user).astype(float)
    for j in range(Z.shape[1]):
        Z[:, j] -= (np.bincount(user, weights=Z[:, j]) / ucnt)[user]
    nd = (G - 1) + (T - 1)
    ustart = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])
    cuts = [0]
    while cuts[-1] < n:
        nxt = cuts[-1] + CHUNK
        pos = np.searchsorted(ustart, nxt)
        cuts.append(n if (nxt >= n or pos >= len(ustart)) else int(ustart[pos]))

    def block(a: int, b: int) -> np.ndarray:
        m = b - a
        D = np.zeros((m, nd))
        r = np.arange(m)
        c = city[a:b]
        ok = c > 0
        D[r[ok], c[ok] - 1] = 1.0
        mo = month[a:b]
        ok = mo > 0
        D[r[ok], (G - 1) + mo[ok] - 1] = 1.0
        ub = user[a:b]
        st = np.flatnonzero(np.r_[True, ub[1:] != ub[:-1]])
        cn = np.diff(np.r_[st, m])
        D -= np.repeat(np.add.reduceat(D, st, axis=0) / cn[:, None], cn, axis=0)
        out = np.hstack([Z[a:b, ny:], D])
        return out * sw_[a:b, None] if sw_ is not None else out

    p = k + nd
    XtX = np.zeros((p, p))
    XtY = np.zeros((p, ny))
    for a, b in zip(cuts[:-1], cuts[1:]):
        X = block(a, b)
        XtX += X.T @ X
        Yb = Z[a:b, :ny] * sw_[a:b, None] if sw_ is not None else Z[a:b, :ny]
        XtY += X.T @ Yb
    A = np.linalg.pinv(XtX, rcond=1e-12, hermitian=True)
    B = A @ XtY
    S = np.zeros((ny, G, p))
    SE_ = {c: np.zeros((ny, int(v.max()) + 1, p)) for c, v in ecl.items()}
    ssr = np.zeros(ny)
    tss_w = (Z[:, :ny] ** 2).sum(0)
    for a, b in zip(cuts[:-1], cuts[1:]):
        X = block(a, b)
        Yb = Z[a:b, :ny] * sw_[a:b, None] if sw_ is not None else Z[a:b, :ny]
        Rr = Yb - X @ B
        ind = sparse.csr_matrix((np.ones(b - a), (city[a:b], np.arange(b - a))), shape=(G, b - a))
        XS = ind @ X  # not used directly; scores need residual weighting per outcome
        del XS
        ssr += (Rr ** 2).sum(0)
        for j in range(ny):
            S[j] += ind @ (X * Rr[:, [j]])
        for cname, v in ecl.items():
            ie = sparse.csr_matrix((np.ones(b - a), (v[a:b], np.arange(b - a))), shape=(SE_[cname].shape[1], b - a))
            for j in range(ny):
                SE_[cname][j] += ie @ (X * Rr[:, [j]])
    k_tot = k + U + (G - 1) + (T - 1)
    tcrit = stats.t.ppf(0.5 + ci / 2, G - 1)
    t90 = stats.t.ppf(0.95, G - 1)
    out = {"n": int(n), "users": U, "cities": G, "k_tot": int(k_tot), "y": {}, "se_extra": {},
           "ssr": dict(zip(ycols, ssr.tolist())), "tss_within": dict(zip(ycols, tss_w.tolist())),
           "tss_raw": dict(zip(ycols, tss_raw.tolist()))}
    for cname, Sc in SE_.items():
        Gc = Sc.shape[1]
        out["se_extra"][cname] = {}
        for j, y in enumerate(ycols):
            Vc = A @ (Sc[j].T @ Sc[j]) @ A * (Gc / (Gc - 1)) * ((n - 1) / (n - k_tot))
            out["se_extra"][cname][y] = {x: float(np.sqrt(max(Vc[i, i], 0))) for i, x in enumerate(xcols)}
    for j, y in enumerate(ycols):
        V = A @ (S[j].T @ S[j]) @ A * (G / (G - 1)) * ((n - 1) / (n - k_tot))
        res = {}
        for i, x in enumerate(xcols):
            b0, se = float(B[i, j]), float(np.sqrt(V[i, i]))
            res[x] = {"b": b0, "se": se, "p": float(2 * stats.t.sf(abs(b0 / se), G - 1)) if se > 0 else float("nan"),
                      "lo": b0 - tcrit * se, "hi": b0 + tcrit * se, "lo90": b0 - t90 * se, "hi90": b0 + t90 * se}
        out["y"][y] = res
    return out
