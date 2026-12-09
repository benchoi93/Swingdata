"""Phase I random-parameters panel binary logit on the FULL pre-ban data (GPU, float64).

Same model as src/v2/r2_phase1_rplogit.py (re-implementation with a fixed intercept):
  logit Pr(y_it=1) = X_it theta + sigma_T xi_iT TUB_it + sigma_E xi_iE ECO_it
  X: const, TUB, ECO, TUB x {log_exp, night, same_route}, ECO x log_exp, W (5), Mundlak means (7), city FE, month FE.
  xi_i ~ N(0, I_2), 200 scrambled-Halton draws per rider shared by all of the rider's trips (panel).
Estimated by simulated ML (L-BFGS-B on CPU, likelihood and gradient on GPU in rider-contiguous chunks).
SE from a central-difference Hessian of the analytic gradient.

Because the fit uses every pre-ban trip, the model-implied TUB -> governed change is evaluated on the
same trip population as Phase II; no stratified sample and no natural-mix re-weighting are needed.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import norm, qmc

DT = torch.float64


class RPLogitGPU:
    def __init__(self, X, y, rider, k_T, k_E, R=200, seed=42, device="cuda:0", chunk=1_500_000):
        """X (T x K) float, y (T,), rider (T,) integer codes; rows MUST be sorted by rider."""
        rider = np.asarray(rider)
        assert np.all(np.diff(rider) >= 0), "rows must be sorted by rider"
        self.dev, self.R = torch.device(device), R
        r = np.unique(rider, return_inverse=True)[1]
        self.n = int(r.max()) + 1
        self.T, self.K = X.shape
        self.X = torch.as_tensor(np.ascontiguousarray(X), dtype=DT, device=self.dev)
        self.y = torch.as_tensor(y, dtype=DT, device=self.dev)
        self.r = torch.as_tensor(r, dtype=torch.long, device=self.dev)
        h = qmc.Halton(d=2, scramble=True, seed=seed).random(self.n * R)
        xi = norm.ppf(np.clip(h, 1e-10, 1 - 1e-10)).reshape(self.n, R, 2)
        self.xi = torch.as_tensor(xi, dtype=DT, device=self.dev)
        del h, xi
        self.kT, self.kE = k_T, k_E
        # chunk boundaries at rider starts
        starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        cuts = [0]
        while cuts[-1] < self.T:
            nxt = cuts[-1] + chunk
            pos = np.searchsorted(starts, nxt)
            cuts.append(self.T if (nxt >= self.T or pos >= len(starts)) else int(starts[pos]))
        self.cuts = cuts

    def _v(self, th, sT, sE, a, b, X=None):
        X = self.X if X is None else X
        rr = self.r[a:b]
        xi = self.xi[rr]                                                     # c x R x 2
        return (X[a:b] @ th)[:, None] + sT * xi[:, :, 0] * X[a:b, self.kT, None] + sE * xi[:, :, 1] * X[a:b, self.kE, None]

    def negll_grad(self, p):
        p_t = torch.as_tensor(p, dtype=DT, device=self.dev)
        ll, g = 0.0, torch.zeros_like(p_t)
        for a, b in zip(self.cuts[:-1], self.cuts[1:]):
            q = p_t.clone().requires_grad_(True)
            v = self._v(q[:-2], q[-2], q[-1], a, b)
            s = 2 * self.y[a:b, None] - 1
            lp = torch.nn.functional.logsigmoid(s * v)                        # c x R
            rr = self.r[a:b] - self.r[a]
            nr = int(rr[-1]) + 1
            L = torch.zeros(nr, self.R, dtype=DT, device=self.dev).index_add_(0, rr, lp)
            lli = torch.logsumexp(L, dim=1) - np.log(self.R)
            tot = lli.sum()
            tot.backward()
            ll += float(tot)
            g += q.grad
        return -ll, -g.cpu().numpy()

    def fit(self, p0, maxiter=3000, verbose=True, hessian=True):
        it = [0]

        def f(p):
            val, gr = self.negll_grad(p)
            it[0] += 1
            if verbose and it[0] % 25 == 0:
                print(f"    eval {it[0]}: -ll={val:.2f} |g|={np.abs(gr).max():.3g}", flush=True)
            return val, gr

        res = minimize(f, p0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-5, "maxcor": 30})
        self.p, self.ll, self.converged, self.nit = res.x, -res.fun, bool(res.success), res.nit
        if hessian:
            k, H = len(res.x), np.zeros((len(res.x), len(res.x)))
            for j in range(k):
                e = np.zeros(k); e[j] = 1e-5
                H[:, j] = (self.negll_grad(res.x + e)[1] - self.negll_grad(res.x - e)[1]) / 2e-5
            self.V = np.linalg.pinv((H + H.T) / 2)
            self.se = np.sqrt(np.clip(np.diag(self.V), 0, None))
        return self

    @torch.no_grad()
    def mean_probs(self, p, cf_cols=None, masks=None):
        """Sample-average unconditional simulated Pr(y=1), overall and for each boolean row mask (dict of
        torch bool tensors on device). cf_cols: columns set to 0 on every row (TUB -> governed counterfactual)."""
        p_t = torch.as_tensor(p, dtype=DT, device=self.dev)
        masks = masks or {}
        tot = {"all": 0.0} | {k: 0.0 for k in masks}
        n = {"all": 0} | {k: int(m.sum()) for k, m in masks.items()}
        for a, b in zip(self.cuts[:-1], self.cuts[1:]):
            X = self.X
            if cf_cols is not None:
                X = self.X[a:b].clone()
                X[:, cf_cols] = 0
                rr = self.r[a:b]
                xi = self.xi[rr]
                v = (X @ p_t[:-2])[:, None] + p_t[-2] * xi[:, :, 0] * X[:, self.kT, None] + p_t[-1] * xi[:, :, 1] * X[:, self.kE, None]
            else:
                v = self._v(p_t[:-2], p_t[-2], p_t[-1], a, b)
            pr = torch.sigmoid(v).mean(1)
            tot["all"] += float(pr.sum()); n["all"] += pr.numel()
            for k, m in masks.items():
                tot[k] += float(pr[m[a:b]].sum())
        return {k: tot[k] / n[k] for k in tot}

    def predict(self, cf_cols, ndraw=200, seed=42, masks=None):
        """Average change in Pr(y=1) when every TUB trip is relabelled governed (overall and per mask),
        with Krinsky-Robb 95% intervals from ndraw parameter draws."""
        p0, p1 = self.mean_probs(self.p, None, masks), self.mean_probs(self.p, cf_cols, masks)
        sims = np.random.default_rng(seed).multivariate_normal(self.p, self.V, size=ndraw)
        ds = {k: [] for k in p0}
        for s in sims:
            a, b = self.mean_probs(s, None, masks), self.mean_probs(s, cf_cols, masks)
            for k in ds:
                ds[k].append(b[k] - a[k])
        return {k: {"pr_as_is": p0[k], "pr_tub_removed": p1[k], "delta_pp": 100 * (p1[k] - p0[k]),
                    "ci95_pp": [float(100 * np.percentile(ds[k], 2.5)), float(100 * np.percentile(ds[k], 97.5))]}
                for k in p0}


def selftest(device="cuda:0"):
    """Recover known parameters from simulated panel data; gradient check against finite differences."""
    from scipy.special import expit
    rng = np.random.default_rng(0)
    n, t = 4000, 6
    rider = np.repeat(np.arange(n), t)
    tub = rng.integers(0, 2, n * t); eco = (1 - tub) * rng.integers(0, 2, n * t); x1 = rng.normal(size=n * t)
    X = np.c_[np.ones(n * t), tub, eco, x1]
    truth = np.array([-1.0, 0.8, -1.5, 0.5, 0.9, 0.6])
    bT, bE = truth[1] + truth[4] * rng.normal(size=n), truth[2] + truth[5] * rng.normal(size=n)
    v = truth[0] + bT[rider] * tub + bE[rider] * eco + truth[3] * x1
    y = (rng.random(n * t) < expit(v)).astype(float)
    m = RPLogitGPU(X, y, rider, 1, 2, R=100, device=device, chunk=7000)
    p = np.r_[truth[:4] + 0.05, 0.7, 0.5]
    f0, g = m.negll_grad(p)
    for j in [1, 4]:
        e = np.zeros_like(p); e[j] = 1e-6
        fd = (m.negll_grad(p + e)[0] - m.negll_grad(p - e)[0]) / 2e-6
        assert abs(fd - g[j]) < 1e-3 * max(1, abs(g[j])), f"gradient mismatch {j}: {fd} vs {g[j]}"
    m.fit(np.r_[np.zeros(4), 0.3, 0.3], verbose=False)
    est = np.r_[m.p[:4], np.abs(m.p[4:])]
    print("truth", truth, "\nest  ", est.round(3), "\nse   ", m.se.round(3))
    assert np.all(np.abs(est - truth) < 4 * m.se + 0.05), "parameters not recovered"
    print("selftest OK")


if __name__ == "__main__":
    selftest()
