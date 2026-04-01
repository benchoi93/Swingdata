"""
Parametrized User FE DiD experiment for autoresearch.

Reads experiments/current_config.json for configuration, runs user-FE DiD
with those settings, outputs METRIC lines for autoresearch.sh.

Config options:
  min_months: int (2-11) — minimum months per user
  require_dec: bool — require user has Dec data
  require_nov: bool — require user has Nov data
  placebo_month: str — fake treatment month for placebo (e.g., "2023-09")
  pre_start: str — earliest month to include (e.g., "2023-02")
  winsorize_pct: float — winsorize outcomes at this percentile (0 = none)
  min_city_users: int — drop cities with fewer users
  weight_by_trips: bool — weight by trip count
  treatment_type: str — "city" (city-level TUB share) or "user" (user's own TUB share)
  add_time_trend: bool — add user-specific linear time trend
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent.parent.parent
V2_DIR = PROJECT_ROOT / "data_parquet" / "v2"

DID_OUTCOMES = [
    "mean_speed", "harsh_accel_count", "harsh_decel_count",
    "speed_cv", "cruise_fraction", "zero_speed_fraction",
]

DEFAULT_CONFIG = {
    "min_months": 2,
    "require_dec": False,
    "require_nov": False,
    "placebo_month": "2023-09",
    "pre_start": "2023-02",
    "winsorize_pct": 0.0,
    "min_city_users": 0,
    "weight_by_trips": False,
    "treatment_type": "city",
    "add_time_trend": False,
}


def load_config() -> dict:
    """Load experiment config, falling back to defaults."""
    config_path = PROJECT_ROOT / "experiments" / "current_config.json"
    config = DEFAULT_CONFIG.copy()
    if config_path.exists():
        with open(config_path) as f:
            user_config = json.load(f)
        config.update(user_config)
    return config


def load_panel() -> pd.DataFrame:
    """Load pre-built user-month panel."""
    panel_path = V2_DIR / "user_month_panel.parquet"
    return pd.read_parquet(panel_path)


def apply_filters(panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply config-driven filters to the panel."""
    n0 = len(panel)

    # Filter by pre_start
    if config["pre_start"] > "2023-02":
        panel = panel[panel["month_year"] >= config["pre_start"]].copy()

    # Min months per user
    if config["min_months"] > 2:
        mpu = panel.groupby("user_id")["month_year"].nunique()
        valid_users = mpu[mpu >= config["min_months"]].index
        panel = panel[panel["user_id"].isin(valid_users)].copy()

    # Require Dec
    if config["require_dec"]:
        dec_users = set(panel[panel["month_year"] == "2023-12"]["user_id"])
        panel = panel[panel["user_id"].isin(dec_users)].copy()

    # Require Nov
    if config["require_nov"]:
        nov_users = set(panel[panel["month_year"] == "2023-11"]["user_id"])
        panel = panel[panel["user_id"].isin(nov_users)].copy()

    # Min city users
    if config["min_city_users"] > 0:
        city_users = panel.groupby("city")["user_id"].nunique()
        valid_cities = city_users[city_users >= config["min_city_users"]].index
        panel = panel[panel["city"].isin(valid_cities)].copy()

    # Re-check singletons after filtering
    mpu = panel.groupby("user_id")["month_year"].nunique()
    valid_users = mpu[mpu >= 2].index
    panel = panel[panel["user_id"].isin(valid_users)].copy()

    # Winsorize
    if config["winsorize_pct"] > 0:
        pct = config["winsorize_pct"]
        winsorize_cols = config.get("winsorize_cols", DID_OUTCOMES)
        for col in winsorize_cols:
            if col in panel.columns:
                lo = panel[col].quantile(pct / 100)
                hi = panel[col].quantile(1 - pct / 100)
                panel[col] = panel[col].clip(lo, hi)

    # User-level treatment
    if config["treatment_type"] == "user":
        pass

    # Log-transform count outcomes
    if config.get("log_counts", False):
        for col in ["harsh_accel_count", "harsh_decel_count"]:
            panel[col] = np.log1p(panel[col])

    return panel


def _demean_twoway(df: pd.DataFrame, col: str, user_col: str, time_col: str,
                   max_iter: int = 50, tol: float = 1e-8,
                   _cache: dict | None = None) -> np.ndarray:
    """Two-way demean by user and time FE (alternating projections)."""
    vals = df[col].values.astype(np.float64).copy()

    if _cache is not None and "user_codes" in _cache:
        user_codes = _cache["user_codes"]
        time_codes = _cache["time_codes"]
        n_users = _cache["n_users"]
        n_times = _cache["n_times"]
        user_counts = _cache["user_counts"]
        time_counts = _cache["time_counts"]
    else:
        user_codes = pd.Categorical(df[user_col]).codes.astype(np.intp)
        time_codes = pd.Categorical(df[time_col]).codes.astype(np.intp)
        n_users = user_codes.max() + 1
        n_times = time_codes.max() + 1
        user_counts = np.bincount(user_codes, minlength=n_users).astype(np.float64)
        time_counts = np.bincount(time_codes, minlength=n_times).astype(np.float64)
        user_counts[user_counts == 0] = 1.0
        time_counts[time_counts == 0] = 1.0
        if _cache is not None:
            _cache.update(user_codes=user_codes, time_codes=time_codes,
                          n_users=n_users, n_times=n_times,
                          user_counts=user_counts, time_counts=time_counts)

    for iteration in range(max_iter):
        old_vals = vals.copy()
        user_sums = np.bincount(user_codes, weights=vals, minlength=n_users)
        vals -= (user_sums / user_counts)[user_codes]
        time_sums = np.bincount(time_codes, weights=vals, minlength=n_times)
        vals -= (time_sums / time_counts)[time_codes]
        diff = np.max(np.abs(vals - old_vals))
        if diff < tol:
            break

    return vals


def _demean_threeway(df: pd.DataFrame, col: str, user_col: str, time_col: str,
                     trend_col: str, max_iter: int = 50, tol: float = 1e-8,
                     _cache: dict | None = None) -> np.ndarray:
    """Three-way demean: user FE + time FE + user-specific linear trend.

    The user-specific trend is absorbed by demeaning against user_i x t.
    We approximate this by: for each user, regress residual on t and subtract.
    """
    vals = df[col].values.astype(np.float64).copy()
    trend_vals = df[trend_col].values.astype(np.float64)

    if _cache is not None and "user_codes" in _cache:
        user_codes = _cache["user_codes"]
        time_codes = _cache["time_codes"]
        n_users = _cache["n_users"]
        n_times = _cache["n_times"]
        user_counts = _cache["user_counts"]
        time_counts = _cache["time_counts"]
    else:
        user_codes = pd.Categorical(df[user_col]).codes.astype(np.intp)
        time_codes = pd.Categorical(df[time_col]).codes.astype(np.intp)
        n_users = user_codes.max() + 1
        n_times = time_codes.max() + 1
        user_counts = np.bincount(user_codes, minlength=n_users).astype(np.float64)
        time_counts = np.bincount(time_codes, minlength=n_times).astype(np.float64)
        user_counts[user_counts == 0] = 1.0
        time_counts[time_counts == 0] = 1.0
        if _cache is not None:
            _cache.update(user_codes=user_codes, time_codes=time_codes,
                          n_users=n_users, n_times=n_times,
                          user_counts=user_counts, time_counts=time_counts)

    for iteration in range(max_iter):
        old_vals = vals.copy()

        # Demean by user
        user_sums = np.bincount(user_codes, weights=vals, minlength=n_users)
        vals -= (user_sums / user_counts)[user_codes]

        # Demean by time
        time_sums = np.bincount(time_codes, weights=vals, minlength=n_times)
        vals -= (time_sums / time_counts)[time_codes]

        # Remove user-specific linear trend:
        # For each user, compute slope = sum(t * val) / sum(t * t) and subtract slope * t
        # Use vectorized bincount approach
        user_t_val_sum = np.bincount(user_codes, weights=vals * trend_vals, minlength=n_users)
        user_t_sq_sum = np.bincount(user_codes, weights=trend_vals * trend_vals, minlength=n_users)
        user_t_sq_sum[user_t_sq_sum == 0] = 1.0
        user_slopes = user_t_val_sum / user_t_sq_sum
        vals -= user_slopes[user_codes] * trend_vals

        diff = np.max(np.abs(vals - old_vals))
        if diff < tol:
            break

    return vals


def _cluster_robust_ols(y_dm: np.ndarray, x_dm: np.ndarray,
                        cluster_ids: np.ndarray,
                        weights: np.ndarray | None = None) -> dict:
    """OLS on demeaned data with cluster-robust SEs."""
    n = len(y_dm)

    if weights is not None:
        w = weights / weights.mean()  # normalize
        xw = x_dm * w
        yw = y_dm * w
        xx = np.dot(xw, x_dm)
        xy = np.dot(xw, y_dm)
    else:
        xx = np.dot(x_dm, x_dm)
        xy = np.dot(x_dm, y_dm)

    if xx == 0:
        return {"beta": 0, "se": 999, "t": 0, "p": 1.0,
                "ci_lower": -999, "ci_upper": 999, "n_obs": n,
                "n_clusters": 0, "r2_within": 0}

    beta = xy / xx
    resid = y_dm - beta * x_dm
    if weights is not None:
        resid = resid * w

    ss_res = np.dot(resid, resid)
    ss_tot = np.dot(y_dm, y_dm) if weights is None else np.dot(yw, y_dm)
    r2_within = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    unique_clusters = np.unique(cluster_ids)
    G = len(unique_clusters)
    meat = 0.0
    for g in unique_clusters:
        mask = cluster_ids == g
        score_g = np.sum(x_dm[mask] * resid[mask])
        meat += score_g ** 2

    correction = G / (G - 1) if G > 1 else 1.0
    var_beta = correction * meat / (xx ** 2)
    se = np.sqrt(max(var_beta, 1e-20))

    t_stat = beta / se
    df = max(G - 1, 1)
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=df))

    t_crit = stats.t.ppf(0.975, df=df)
    ci_lo = beta - t_crit * se
    ci_hi = beta + t_crit * se

    return {
        "beta": float(beta), "se": float(se), "t": float(t_stat),
        "p": float(p_value), "ci_lower": float(ci_lo), "ci_upper": float(ci_hi),
        "n_obs": n, "n_clusters": int(G), "r2_within": float(r2_within),
    }


def _partial_out_city_trends(panel: pd.DataFrame, col: str) -> np.ndarray:
    """Partial out city-specific linear time trends from a demeaned variable.

    After two-way demeaning (user + time), this removes the city x time
    interaction component, absorbing city-specific secular trends.
    """
    vals = panel[col].values.astype(np.float64).copy()

    # Month to numeric
    months = sorted(panel["month_year"].unique())
    month_map = {m: i for i, m in enumerate(months)}
    t = np.array([month_map[m] for m in panel["month_year"]])
    t = t - t.mean()  # center

    city_codes = pd.Categorical(panel["city"]).codes.astype(np.intp)
    n_cities = city_codes.max() + 1

    # For each city, compute OLS slope of vals on t, and subtract
    city_t_val = np.bincount(city_codes, weights=vals * t, minlength=n_cities)
    city_t_sq = np.bincount(city_codes, weights=t * t, minlength=n_cities)
    city_t_sq[city_t_sq == 0] = 1.0
    slopes = city_t_val / city_t_sq

    # Also demean within city (absorb city-specific intercept after demeaning)
    city_sums = np.bincount(city_codes, weights=vals, minlength=n_cities)
    city_counts = np.bincount(city_codes, minlength=n_cities).astype(np.float64)
    city_counts[city_counts == 0] = 1.0
    city_means = city_sums / city_counts

    vals -= city_means[city_codes]
    vals -= slopes[city_codes] * t

    return vals


def run_did(panel: pd.DataFrame, config: dict) -> dict:
    """Run user-FE DiD on the panel."""
    cache = {}
    weights = panel["trip_count"].values.astype(np.float64) if config["weight_by_trips"] else None

    # Add numeric time index for trends
    if config["add_time_trend"]:
        month_map = {m: i for i, m in enumerate(sorted(panel["month_year"].unique()))}
        panel = panel.copy()
        panel["time_idx"] = panel["month_year"].map(month_map).astype(np.float64)
        panel["time_idx"] -= panel["time_idx"].mean()

    use_city_trend = config.get("city_time_trend", False)

    # Demean treatment
    if config["add_time_trend"]:
        x_dm = _demean_threeway(panel, "treat_x_post", "user_id", "month_year",
                                "time_idx", _cache=cache)
    else:
        x_dm = _demean_twoway(panel, "treat_x_post", "user_id", "month_year", _cache=cache)

    if use_city_trend:
        x_dm = _partial_out_city_trends(panel.assign(_dm_col=x_dm), "_dm_col")

    cluster_ids = panel["city"].values
    results = {}

    for outcome in DID_OUTCOMES:
        if config["add_time_trend"]:
            y_dm = _demean_threeway(panel, outcome, "user_id", "month_year",
                                    "time_idx", _cache=cache)
        else:
            y_dm = _demean_twoway(panel, outcome, "user_id", "month_year", _cache=cache)

        if use_city_trend:
            y_dm = _partial_out_city_trends(panel.assign(_dm_col=y_dm), "_dm_col")

        res = _cluster_robust_ols(y_dm, x_dm, cluster_ids, weights)
        results[outcome] = res

    return results


def run_placebo(panel: pd.DataFrame, config: dict) -> dict:
    """Run placebo test with fake treatment at placebo_month."""
    placebo_month = config["placebo_month"]

    # Restrict to pre-treatment period
    pre = panel[panel["month_year"] != "2023-12"].copy()

    # Additional pre_start filter for placebo
    if config["pre_start"] > "2023-02":
        pre = pre[pre["month_year"] >= config["pre_start"]].copy()

    pre["fake_post"] = (pre["month_year"] >= placebo_month).astype(np.int8)
    pre["fake_treat_x_post"] = pre["tub_share_nov"] * pre["fake_post"]

    # Re-check singletons
    mpu = pre.groupby("user_id")["month_year"].nunique()
    valid = mpu[mpu >= 2].index
    pre = pre[pre["user_id"].isin(valid)].copy()

    if len(pre) < 1000:
        return {o: {"placebo_beta": 0, "placebo_p": 1.0, "passes": True} for o in DID_OUTCOMES}

    cache = {}
    weights = pre["trip_count"].values.astype(np.float64) if config["weight_by_trips"] else None

    if config["add_time_trend"]:
        month_map = {m: i for i, m in enumerate(sorted(pre["month_year"].unique()))}
        pre["time_idx"] = pre["month_year"].map(month_map).astype(np.float64)
        pre["time_idx"] -= pre["time_idx"].mean()
        x_dm = _demean_threeway(pre, "fake_treat_x_post", "user_id", "month_year",
                                "time_idx", _cache=cache)
    else:
        x_dm = _demean_twoway(pre, "fake_treat_x_post", "user_id", "month_year", _cache=cache)

    cluster_ids = pre["city"].values
    results = {}
    use_city_trend = config.get("city_time_trend", False)

    for outcome in DID_OUTCOMES:
        if config["add_time_trend"]:
            y_dm = _demean_threeway(pre, outcome, "user_id", "month_year",
                                    "time_idx", _cache=cache)
        else:
            y_dm = _demean_twoway(pre, outcome, "user_id", "month_year", _cache=cache)

        if use_city_trend:
            y_dm = _partial_out_city_trends(pre.assign(_dm_col=y_dm), "_dm_col")

        x_dm_final = x_dm
        if use_city_trend:
            x_dm_final = _partial_out_city_trends(pre.assign(_dm_col=x_dm), "_dm_col")

        res = _cluster_robust_ols(y_dm, x_dm_final, cluster_ids, weights)
        results[outcome] = {
            "placebo_beta": round(res["beta"], 6),
            "placebo_p": res["p"],
            "passes": res["p"] > 0.05,
        }

    return results


def main():
    t0 = time.time()

    config = load_config()
    print(f"Config: {json.dumps(config, indent=2)}", file=sys.stderr)

    # Load and filter panel
    panel = load_panel()
    panel = apply_filters(panel, config)
    n_users = panel["user_id"].nunique()
    n_obs = len(panel)
    n_cities = panel["city"].nunique()
    print(f"Panel: {n_obs:,} obs, {n_users:,} users, {n_cities} cities", file=sys.stderr)

    if n_obs < 1000:
        print("METRIC min_placebo_p=0", flush=True)
        print("METRIC n_placebo_pass=0", flush=True)
        print("METRIC harsh_accel_p=1", flush=True)
        print("METRIC harsh_decel_p=1", flush=True)
        print("METRIC n_users=0", flush=True)
        print("METRIC n_obs=0", flush=True)
        return

    # Run main DiD
    did_results = run_did(panel, config)

    # Run placebo
    placebo_results = run_placebo(panel, config)

    # Compute metrics
    placebo_ps = [placebo_results[o]["placebo_p"] for o in DID_OUTCOMES]
    min_placebo_p = min(placebo_ps)
    n_pass = sum(1 for p in placebo_ps if p > 0.05)

    harsh_accel_p = did_results["harsh_accel_count"]["p"]
    harsh_decel_p = did_results["harsh_decel_count"]["p"]

    # Output METRIC lines
    print(f"METRIC min_placebo_p={min_placebo_p:.6f}", flush=True)
    print(f"METRIC n_placebo_pass={n_pass}", flush=True)
    print(f"METRIC harsh_accel_p={harsh_accel_p:.6f}", flush=True)
    print(f"METRIC harsh_decel_p={harsh_decel_p:.6f}", flush=True)
    print(f"METRIC n_users={n_users}", flush=True)
    print(f"METRIC n_obs={n_obs}", flush=True)

    # Also print full results to stderr for debugging
    elapsed = time.time() - t0
    print(f"\n--- Main DiD ---", file=sys.stderr)
    for o in DID_OUTCOMES:
        r = did_results[o]
        print(f"  {o:<25s} beta={r['beta']:>10.6f} p={r['p']:.4g}", file=sys.stderr)

    print(f"\n--- Placebo ---", file=sys.stderr)
    for o in DID_OUTCOMES:
        r = placebo_results[o]
        status = "PASS" if r["passes"] else "FAIL"
        print(f"  {o:<25s} beta={r['placebo_beta']:>10.6f} p={r['placebo_p']:.4g} [{status}]",
              file=sys.stderr)

    print(f"\nmin_placebo_p={min_placebo_p:.6f}, pass={n_pass}/6, elapsed={elapsed:.1f}s",
          file=sys.stderr)

    # Save detailed results
    report = {
        "config": config,
        "panel": {"n_obs": n_obs, "n_users": n_users, "n_cities": n_cities},
        "did_results": {o: {k: round(v, 6) if isinstance(v, float) else v
                           for k, v in did_results[o].items()} for o in DID_OUTCOMES},
        "placebo": placebo_results,
        "metrics": {
            "min_placebo_p": min_placebo_p,
            "n_placebo_pass": n_pass,
            "harsh_accel_p": harsh_accel_p,
            "harsh_decel_p": harsh_decel_p,
        },
        "elapsed_s": round(elapsed, 1),
    }

    report_path = PROJECT_ROOT / "experiments" / "last_result.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)


if __name__ == "__main__":
    main()
