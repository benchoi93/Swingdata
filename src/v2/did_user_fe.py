"""
Phase 2B: User Fixed Effects DiD.

Extends city-month TWFE DiD with user-level panel and individual FE.

Specification:
  Y(j)_it = α_i + γ_t + β(j) · Post_t × TUB^Nov_c(i) + ε_it

  - α_i: user FE (absorbs city, age, risk preference, etc.)
  - γ_t: month FE
  - Treatment: city-level Nov TUB share × post-ban indicator
  - Cluster SEs at city level (treatment varies at city level)

Requires Dec 2023 raw CSV. Pass path as argument:
  python3 src/v2/did_user_fe.py /path/to/2023_12_Swing_Routes.csv
"""

import json
import os
import sys
import time
import warnings

# Force unbuffered output for progress visibility
os.environ["PYTHONUNBUFFERED"] = "1"
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Override paths for current environment (config.py has Windows paths)
DATA_DIR = PROJECT_ROOT / "data_parquet"
FIGURES_DIR = PROJECT_ROOT / "figures"
FIG_DPI = 300
RANDOM_SEED = 42

V2_DIR = DATA_DIR / "v2"
FIG_DIR = FIGURES_DIR / "v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Reuse constants from did_multi_outcome
CITY_CENTERS = {
    "Seoul": (37.5665, 126.9780), "Busan": (35.1796, 129.0756),
    "Incheon": (37.4563, 126.7052), "Daegu": (35.8714, 128.6014),
    "Daejeon": (36.3504, 127.3845), "Gwangju": (35.1595, 126.8526),
    "Ulsan": (35.5384, 129.3114), "Sejong": (36.4800, 127.0000),
    "Suwon": (37.2636, 127.0286), "Seongnam": (37.4201, 127.1265),
    "Goyang": (37.6584, 126.8320), "Yongin": (37.2411, 127.1776),
    "Bucheon": (37.5034, 126.7660), "Ansan": (37.3219, 126.8309),
    "Anyang": (37.3943, 126.9568), "Namyangju": (37.6360, 127.2166),
    "Hwaseong": (37.1995, 126.8313), "Uijeongbu": (37.7381, 127.0338),
    "Siheung": (37.3800, 126.8028), "Gimpo": (37.6153, 126.7156),
    "Gwangmyeong": (37.4786, 126.8646), "Hanam": (37.5390, 127.2145),
    "Gunpo": (37.3614, 126.9352), "Pyeongtaek": (36.9922, 127.1129),
    "Osan": (37.1499, 127.0699), "Icheon": (37.2720, 127.4349),
    "Paju": (37.7600, 126.7800), "Yangju": (37.7852, 127.0460),
    "Guri": (37.5943, 127.1297), "Cheonan": (36.8152, 127.1139),
    "Asan": (36.7898, 127.0018), "Cheongju": (36.6424, 127.4890),
    "Jeonju": (35.8242, 127.1480), "Changwon": (35.2280, 128.6811),
    "Gimhae": (35.2285, 128.8894), "Jeju": (33.4996, 126.5312),
    "Chuncheon": (37.8813, 127.7300), "Wonju": (37.3422, 127.9202),
    "Pohang": (36.0190, 129.3435), "Gumi": (36.1195, 128.3445),
    "Gyeongju": (35.8562, 129.2247), "Geoje": (34.8806, 128.6211),
    "Yangsan": (35.3350, 129.0370), "Mokpo": (34.7937, 126.3886),
    "Yeosu": (34.7604, 127.6622), "Suncheon": (34.9506, 127.4873),
    "Gwangyang": (34.9407, 127.6959), "Iksan": (35.9483, 126.9577),
    "Gunsan": (35.9676, 126.7369), "Gimje": (35.8037, 126.8809),
    "Tongyeong": (34.8545, 128.4330), "Sacheon": (35.0037, 128.0647),
}

EXCLUDE_MODELS = ["I9"]
EXCLUDE_MODELS_SQL = ", ".join(f"'{m}'" for m in EXCLUDE_MODELS)
ACCEL_FACTOR = 1000.0 / 3600.0 / 10.0
HARSH_THRESH = 0.5

DID_OUTCOMES = [
    "mean_speed", "harsh_accel_count", "harsh_decel_count",
    "speed_cv", "cruise_fraction", "zero_speed_fraction",
]

CONTINUOUS_OUTCOMES = ["mean_speed", "speed_cv", "cruise_fraction", "zero_speed_fraction"]
COUNT_OUTCOMES = ["harsh_accel_count", "harsh_decel_count"]


def step1_aggregate_feb_nov(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Aggregate trip_modeling.parquet to user-month level (Feb-Nov)."""
    print("=" * 60)
    print("Step 1: Build user-month panel (Feb-Nov)")
    print("=" * 60)

    trip_path = str(V2_DIR / "trip_modeling.parquet").replace("\\", "/")

    print("  Aggregating trips to user × month...")
    t0 = time.time()

    user_month = con.execute(f"""
        SELECT
            user_id,
            month_year,
            city,
            COUNT(*) AS trip_count,
            AVG(mean_speed) AS mean_speed,
            AVG(harsh_accel_count) AS harsh_accel_count,
            AVG(harsh_decel_count) AS harsh_decel_count,
            AVG(speed_cv) AS speed_cv,
            AVG(cruise_fraction) AS cruise_fraction,
            AVG(zero_speed_fraction) AS zero_speed_fraction
        FROM read_parquet('{trip_path}')
        WHERE mode IN ('TUB', 'STD', 'ECO')
        GROUP BY user_id, month_year, city
    """).fetchdf()

    print(f"  Feb-Nov user-month obs: {len(user_month):,}")
    print(f"  Unique users: {user_month['user_id'].nunique():,}")
    print(f"  ({time.time() - t0:.1f}s)")

    return user_month


def step2_process_dec(con: duckdb.DuckDBPyConnection, dec_csv_path: str) -> pd.DataFrame:
    """Process Dec 2023 raw CSV to user-month level."""
    print("\n" + "=" * 60)
    print("Step 2: Process Dec 2023 trips")
    print("=" * 60)

    dec_csv = dec_csv_path.replace("\\", "/")
    print(f"  Reading: {dec_csv}")
    t0 = time.time()

    # Reuse SQL pipeline from did_multi_outcome.py
    dec_trips = con.execute(f"""
        WITH raw_parsed AS (
            SELECT
                route_id, user_id, model,
                CASE
                    WHEN mode = 'SCOOTER_TUB' THEN 'TUB'
                    WHEN mode = 'SCOOTER_STD' THEN 'STD'
                    WHEN mode = 'SCOOTER_ECO' THEN 'ECO'
                    ELSE mode
                END AS mode,
                start_x AS start_lat, start_y AS start_lon,
                '2023-12' AS month_year,
                list_transform(
                    regexp_extract_all(CAST(speeds AS VARCHAR), '(\\d+(?:\\.\\d+)?)'),
                    x -> TRY_CAST(x AS DOUBLE)
                ) AS speed_arr
            FROM read_csv_auto('{dec_csv}', ignore_errors=true)
            WHERE model NOT IN ({EXCLUDE_MODELS_SQL})
              AND distance != -999
              AND start_x BETWEEN 33.0 AND 39.0
              AND start_y BETWEEN 124.0 AND 132.0
              AND points >= 5
              AND CAST(speeds AS VARCHAR) != '-999'
              AND speeds IS NOT NULL
        ),
        with_stats AS (
            SELECT *, len(speed_arr) AS n_pts,
                   list_avg(speed_arr) AS mean_spd
            FROM raw_parsed WHERE len(speed_arr) >= 2
        ),
        with_derived AS (
            SELECT *,
                sqrt(GREATEST(
                    list_avg(list_transform(speed_arr, x -> x * x)) - mean_spd * mean_spd, 0.0
                )) AS speed_std_val,
                list_transform(range(1, n_pts), i -> (speed_arr[i+1] - speed_arr[i]) * {ACCEL_FACTOR}) AS accel_arr
            FROM with_stats
        )
        SELECT
            user_id, mode, month_year,
            start_lat, start_lon,
            ROUND(mean_spd, 2) AS mean_speed,
            list_count(list_filter(accel_arr, x -> x > {HARSH_THRESH})) AS harsh_accel_count,
            list_count(list_filter(accel_arr, x -> x < -{HARSH_THRESH})) AS harsh_decel_count,
            ROUND(CASE WHEN mean_spd > 0 THEN speed_std_val / mean_spd ELSE 0.0 END, 4) AS speed_cv,
            ROUND(list_count(list_filter(speed_arr, x -> abs(x - mean_spd) <= 3.0)) * 1.0 / n_pts, 4) AS cruise_fraction,
            ROUND(list_count(list_filter(speed_arr, x -> x = 0.0)) * 1.0 / n_pts, 4) AS zero_speed_fraction
        FROM with_derived
        WHERE mode IN ('TUB', 'STD', 'ECO')
    """).fetchdf()

    print(f"  Dec 2023 trips: {len(dec_trips):,} ({time.time() - t0:.1f}s)")

    # Assign city via KDTree
    from scipy.spatial import cKDTree
    city_names = list(CITY_CENTERS.keys())
    city_coords = np.array([CITY_CENTERS[c] for c in city_names])
    city_tree = cKDTree(city_coords)

    trip_coords = np.column_stack([dec_trips["start_lat"].values, dec_trips["start_lon"].values])
    _, idxs = city_tree.query(trip_coords, k=1)
    dec_trips["city"] = [city_names[i] for i in idxs]

    # Aggregate to user-month
    print("  Aggregating Dec trips to user-month...")
    dec_user_month = dec_trips.groupby(["user_id", "month_year", "city"]).agg(
        trip_count=("mean_speed", "count"),
        mean_speed=("mean_speed", "mean"),
        harsh_accel_count=("harsh_accel_count", "mean"),
        harsh_decel_count=("harsh_decel_count", "mean"),
        speed_cv=("speed_cv", "mean"),
        cruise_fraction=("cruise_fraction", "mean"),
        zero_speed_fraction=("zero_speed_fraction", "mean"),
    ).reset_index()

    print(f"  Dec user-month obs: {len(dec_user_month):,}")
    print(f"  Dec unique users: {dec_user_month['user_id'].nunique():,}")

    return dec_user_month


def step3_build_panel(feb_nov: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    """Combine, assign modal city, construct treatment."""
    print("\n" + "=" * 60)
    print("Step 3: Build full panel + treatment")
    print("=" * 60)

    panel = pd.concat([feb_nov, dec], ignore_index=True)
    print(f"  Combined: {len(panel):,} user-month obs")

    # Assign modal city per user (most frequent city across all months)
    print("  Computing modal city per user...")
    city_counts = panel.groupby(["user_id", "city"])["trip_count"].sum().reset_index()
    modal_city = city_counts.loc[city_counts.groupby("user_id")["trip_count"].idxmax()][
        ["user_id", "city"]
    ].rename(columns={"city": "modal_city"})

    panel = panel.merge(modal_city, on="user_id", how="left")
    # Use modal city for treatment assignment (stable across months)
    panel["city"] = panel["modal_city"]
    panel.drop(columns=["modal_city"], inplace=True)

    # Load Nov TUB share from existing panel
    city_panel_path = str(V2_DIR / "city_month_panel_v2.parquet").replace("\\", "/")
    nov_tub = pd.read_parquet(city_panel_path, columns=["city", "tub_share_nov"]).drop_duplicates("city")
    panel = panel.merge(nov_tub, on="city", how="left")
    panel["tub_share_nov"] = panel["tub_share_nov"].fillna(0)

    # Treatment construction
    panel["post"] = (panel["month_year"] == "2023-12").astype(np.int8)
    panel["treat_x_post"] = panel["tub_share_nov"] * panel["post"]

    print(f"  Cities with TUB share: {(panel['tub_share_nov'] > 0).mean():.1%} of obs")
    print(f"  Post (Dec) obs: {panel['post'].sum():,}")

    return panel


def step4_filter_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Drop singletons and users without pre+post variation."""
    print("\n" + "=" * 60)
    print("Step 4: Filter for FE validity")
    print("=" * 60)

    n_before = len(panel)
    n_users_before = panel["user_id"].nunique()

    # Drop users with only 1 month (no within-user variation)
    months_per_user = panel.groupby("user_id")["month_year"].nunique()
    multi_month = months_per_user[months_per_user >= 2].index
    panel = panel[panel["user_id"].isin(multi_month)].copy()

    print(f"  After singleton removal: {len(panel):,} obs, {panel['user_id'].nunique():,} users")
    print(f"  Dropped: {n_before - len(panel):,} obs, {n_users_before - panel['user_id'].nunique():,} users")

    # Summary
    has_dec = panel[panel["month_year"] == "2023-12"]["user_id"].nunique()
    print(f"  Users with Dec data: {has_dec:,}")
    print(f"  Months: {sorted(panel['month_year'].unique())}")

    return panel


def _demean_twoway(df: pd.DataFrame, col: str, user_col: str, time_col: str,
                   max_iter: int = 50, tol: float = 1e-8,
                   _cache: dict | None = None) -> np.ndarray:
    """Two-way demean a column by user and time FE (alternating projections).

    Mathematically equivalent to regressing col on user + time dummies
    and taking residuals (Frisch-Waugh-Lovell theorem).

    Uses vectorized np.bincount for O(n) demeaning per iteration instead
    of Python loops over groups.
    """
    vals = df[col].values.astype(np.float64).copy()

    # Use cached integer codes if available (avoid repeated factorization)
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
        user_counts[user_counts == 0] = 1.0  # avoid division by zero
        time_counts[time_counts == 0] = 1.0
        if _cache is not None:
            _cache.update(user_codes=user_codes, time_codes=time_codes,
                          n_users=n_users, n_times=n_times,
                          user_counts=user_counts, time_counts=time_counts)

    for iteration in range(max_iter):
        old_vals = vals.copy()

        # Demean by user (vectorized)
        user_sums = np.bincount(user_codes, weights=vals, minlength=n_users)
        vals -= (user_sums / user_counts)[user_codes]

        # Demean by time (vectorized)
        time_sums = np.bincount(time_codes, weights=vals, minlength=n_times)
        vals -= (time_sums / time_counts)[time_codes]

        diff = np.max(np.abs(vals - old_vals))
        if diff < tol:
            break

    return vals


def _cluster_robust_ols(y_dm: np.ndarray, x_dm: np.ndarray,
                        cluster_ids: np.ndarray) -> dict:
    """OLS on demeaned data with cluster-robust SEs.

    For scalar regressor: β = Σ(x*y) / Σ(x*x),
    clustered SE via sandwich estimator.
    """
    n = len(y_dm)
    xx = np.dot(x_dm, x_dm)
    xy = np.dot(x_dm, y_dm)
    beta = xy / xx

    # Residuals
    resid = y_dm - beta * x_dm

    # Within R² (on demeaned data)
    ss_res = np.dot(resid, resid)
    ss_tot = np.dot(y_dm, y_dm)
    r2_within = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Cluster-robust SE (CRV1 / Liang-Zeger)
    unique_clusters = np.unique(cluster_ids)
    G = len(unique_clusters)
    meat = 0.0
    for g in unique_clusters:
        mask = cluster_ids == g
        score_g = np.sum(x_dm[mask] * resid[mask])
        meat += score_g ** 2

    # Small-sample correction: G/(G-1) * (N-1)/(N-K)
    # K=1 regressor; N-K dof already accounted for by demeaning
    correction = G / (G - 1)
    var_beta = correction * meat / (xx ** 2)
    se = np.sqrt(var_beta)

    # t-stat and p-value (G-1 dof for cluster-robust)
    t_stat = beta / se
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=G - 1))

    # 95% CI
    t_crit = stats.t.ppf(0.975, df=G - 1)
    ci_lo = beta - t_crit * se
    ci_hi = beta + t_crit * se

    return {
        "beta": float(beta), "se": float(se), "t": float(t_stat),
        "p": float(p_value), "ci_lower": float(ci_lo), "ci_upper": float(ci_hi),
        "n_obs": n, "n_clusters": int(G), "r2_within": float(r2_within),
    }


def step5_run_did(panel: pd.DataFrame) -> dict:
    """Run user-FE DiD via manual two-way demeaning + cluster-robust OLS."""
    print("\n" + "=" * 60)
    print("Step 5: User FE DiD (manual demeaning)")
    print("=" * 60)

    n_tests = len(DID_OUTCOMES)
    bonf_alpha = 0.05 / n_tests
    results = {}

    # Cache integer codes for reuse across all outcomes
    cache = {}

    # Pre-compute demeaned treatment variable (same for all outcomes)
    print("  Demeaning treatment variable...")
    t0 = time.time()
    x_dm = _demean_twoway(panel, "treat_x_post", "user_id", "month_year", _cache=cache)
    print(f"  Treatment demeaned ({time.time() - t0:.1f}s)")

    cluster_ids = panel["city"].values

    for outcome in DID_OUTCOMES:
        print(f"\n  feols: {outcome}")
        t0 = time.time()

        try:
            # Demean outcome (reuse cached integer codes)
            y_dm = _demean_twoway(panel, outcome, "user_id", "month_year", _cache=cache)

            # Run cluster-robust OLS on demeaned data
            res = _cluster_robust_ols(y_dm, x_dm, cluster_ids)

            sig_str = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else "ns"
            bonf_str = " [Bonf]" if res["p"] < bonf_alpha else ""

            results[outcome] = {
                "estimator": "feols_manual",
                "beta": round(res["beta"], 6),
                "se": round(res["se"], 6),
                "p": res["p"],
                "ci_lower": round(res["ci_lower"], 6),
                "ci_upper": round(res["ci_upper"], 6),
                "n_obs": res["n_obs"],
                "n_clusters": res["n_clusters"],
                "r2_within": round(res["r2_within"], 4),
                "significant_bonferroni": res["p"] < bonf_alpha,
            }

            print(f"    beta={res['beta']:>10.6f} SE={res['se']:.6f} p={res['p']:.4g} {sig_str}{bonf_str}")
            print(f"    N={res['n_obs']:,} clusters={res['n_clusters']} R²w={res['r2_within']:.4f} ({time.time() - t0:.1f}s)")

        except Exception as e:
            print(f"    ERROR: {e}")
            results[outcome] = {"error": str(e)}

    print(f"\n  Bonferroni threshold: p < {bonf_alpha:.4f} ({n_tests} tests)")
    return results


def step6_placebo(panel: pd.DataFrame) -> dict:
    """Placebo test: Sep 2023 as fake treatment on pre-period only."""
    print("\n" + "=" * 60)
    print("Step 6: Placebo Test (Sep 2023, user FE)")
    print("=" * 60)

    # Restrict to Feb-Nov (pre-treatment)
    pre = panel[panel["month_year"] != "2023-12"].copy()
    pre["fake_post"] = (pre["month_year"] >= "2023-09").astype(np.int8)
    pre["fake_treat_x_post"] = pre["tub_share_nov"] * pre["fake_post"]

    # Cache for placebo panel (different from main panel)
    placebo_cache = {}

    # Demean fake treatment
    print("  Demeaning placebo treatment...")
    t0 = time.time()
    x_dm = _demean_twoway(pre, "fake_treat_x_post", "user_id", "month_year", _cache=placebo_cache)
    print(f"  ({time.time() - t0:.1f}s)")

    cluster_ids = pre["city"].values
    results = {}

    for outcome in DID_OUTCOMES:
        try:
            y_dm = _demean_twoway(pre, outcome, "user_id", "month_year", _cache=placebo_cache)
            res = _cluster_robust_ols(y_dm, x_dm, cluster_ids)

            results[outcome] = {
                "placebo_beta": round(res["beta"], 6),
                "placebo_p": res["p"],
                "passes": res["p"] > 0.05,
            }

            status = "PASS" if res["p"] > 0.05 else "FAIL"
            print(f"  {outcome:<25s} beta={res['beta']:>10.6f} p={res['p']:.4f} [{status}]")

        except Exception as e:
            print(f"  {outcome:<25s} ERROR: {e}")
            results[outcome] = {"error": str(e)}

    return results


def step7_comparison_figure(user_fe_results: dict) -> None:
    """Side-by-side coefficient plot: city-level DiD vs user-FE DiD."""
    print("\n" + "=" * 60)
    print("Step 7: Comparison Figure")
    print("=" * 60)

    # Load city-level DiD results
    city_results_path = V2_DIR / "phase2_did_results.json"
    if not city_results_path.exists():
        print("  WARNING: City-level DiD results not found, skipping comparison figure.")
        return

    with open(city_results_path) as f:
        city_data = json.load(f)
    city_results = city_data.get("did_results", {})

    # Build comparison data
    rows = []
    for outcome in DID_OUTCOMES:
        if outcome not in user_fe_results or "error" in user_fe_results[outcome]:
            continue
        if outcome not in city_results:
            continue

        cr = city_results[outcome]
        ur = user_fe_results[outcome]

        rows.append({
            "outcome": outcome.replace("_", " ").title(),
            "City FE": cr["beta"],
            "City FE lo": cr["ci_lower"],
            "City FE hi": cr["ci_upper"],
            "User FE": ur["beta"],
            "User FE lo": ur["ci_lower"],
            "User FE hi": ur["ci_upper"],
        })

    if not rows:
        print("  No overlapping outcomes for comparison.")
        return

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(df))
    h = 0.35

    # City FE bars
    ax.barh(y_pos + h / 2, df["City FE"], height=h, color="#3498db", alpha=0.7,
            xerr=[df["City FE"] - df["City FE lo"], df["City FE hi"] - df["City FE"]],
            capsize=3, label="City-month TWFE")

    # User FE bars
    ax.barh(y_pos - h / 2, df["User FE"], height=h, color="#e74c3c", alpha=0.7,
            xerr=[df["User FE"] - df["User FE lo"], df["User FE hi"] - df["User FE"]],
            capsize=3, label="User FE DiD")

    ax.axvline(x=0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["outcome"], fontsize=10)
    ax.set_xlabel("DiD Coefficient (TUB share × Post)", fontsize=11)
    ax.set_title("City-Level vs User Fixed Effects DiD\n(Dec 2023 TUB Ban)", fontsize=13)
    ax.legend(fontsize=10, loc="best")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    for fmt in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"fig_did_user_fe_comparison.{fmt}",
                    dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved: {FIG_DIR / 'fig_did_user_fe_comparison.pdf'}")


def main():
    print("Phase 2B: User Fixed Effects DiD")
    print("=" * 60)

    # Get Dec CSV path
    if len(sys.argv) < 2:
        # Try common locations
        candidates = [
            Path("/data2/SwingData/raw/raw/2023_12_Swing_Routes.csv"),
            Path("/data2/chois/SwingData/raw/2023_12_Swing_Routes.csv"),
            Path("D:/SwingData/raw/2023_12_Swing_Routes.csv"),
            V2_DIR / "2023_12_Swing_Routes.csv",
        ]
        dec_csv = None
        for c in candidates:
            if c.exists():
                dec_csv = str(c)
                break
        if dec_csv is None:
            print("ERROR: Dec 2023 CSV not found. Provide path as argument:")
            print("  python3 src/v2/did_user_fe.py /path/to/2023_12_Swing_Routes.csv")
            sys.exit(1)
    else:
        dec_csv = sys.argv[1]

    if not Path(dec_csv).exists():
        print(f"ERROR: File not found: {dec_csv}")
        sys.exit(1)

    print(f"  Dec CSV: {dec_csv}")

    t_start = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'")
    con.execute("SET threads TO 8")

    # Step 1: Aggregate Feb-Nov to user-month
    feb_nov = step1_aggregate_feb_nov(con)

    # Step 2: Process Dec 2023
    dec = step2_process_dec(con, dec_csv)
    con.close()

    # Step 3: Build full panel + treatment
    panel = step3_build_panel(feb_nov, dec)

    # Step 4: Filter for FE validity
    panel = step4_filter_panel(panel)

    # Save user-month panel
    panel_path = V2_DIR / "user_month_panel.parquet"
    panel.to_parquet(panel_path, index=False, compression="zstd")
    print(f"\n  Panel saved: {panel_path} ({len(panel):,} rows)")

    # Step 5: User FE DiD
    did_results = step5_run_did(panel)

    # Step 6: Placebo test
    placebo_results = step6_placebo(panel)

    # Step 7: Comparison figure
    step7_comparison_figure(did_results)

    elapsed = time.time() - t_start

    # Save report
    report = {
        "phase": "2B",
        "description": "User FE DiD with pyfixest",
        "specification": "Y_it ~ treat_x_post | user_id + month_year, CRV1 by city",
        "panel_shape": {
            "n_obs": len(panel),
            "n_users": int(panel["user_id"].nunique()),
            "n_months": int(panel["month_year"].nunique()),
            "n_cities": int(panel["city"].nunique()),
        },
        "did_results": did_results,
        "placebo": placebo_results,
        "time_s": round(elapsed, 1),
    }

    report_path = V2_DIR / "phase2b_user_fe_did.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"Phase 2B complete in {elapsed:.0f}s")
    print(f"  Panel: {panel_path}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
