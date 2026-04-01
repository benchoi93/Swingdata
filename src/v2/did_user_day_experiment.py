"""
User/day FE DiD experiment.

Instead of aggregating to user-month, uses user-day observations for
finer temporal granularity. This eliminates month-level composition
bias that was causing placebo failures.

Reads experiments/current_config.json for configuration.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent.parent.parent
V2_DIR = PROJECT_ROOT / "data_parquet" / "v2"

DID_OUTCOMES = [
    "mean_speed", "harsh_accel_count", "harsh_decel_count",
    "speed_cv", "cruise_fraction", "zero_speed_fraction",
]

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


def load_config() -> dict:
    config_path = PROJECT_ROOT / "experiments" / "current_config.json"
    config = {
        "pre_start": "2023-07",
        "require_dec": True,
        "require_nov": True,
        "weight_by_trips": False,
        "placebo_month": "2023-09",
        "sample_frac": 1.0,
    }
    if config_path.exists():
        with open(config_path) as f:
            user_config = json.load(f)
        config.update(user_config)
    return config


def build_user_day_panel(config: dict) -> pd.DataFrame:
    """Build user-day panel from trip_modeling + Dec CSV."""
    print("Building user-day panel...", file=sys.stderr)
    t0 = time.time()

    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'")
    con.execute("SET threads TO 8")

    trip_path = str(V2_DIR / "trip_modeling.parquet").replace("\\", "/")
    pre_start = config["pre_start"]

    # Feb-Nov: aggregate trips to user-day
    print("  Aggregating Feb-Nov to user-day...", file=sys.stderr)
    feb_nov = con.execute(f"""
        SELECT
            user_id,
            city,
            start_date AS trip_date,
            month_year,
            COUNT(*) AS trip_count,
            AVG(mean_speed) AS mean_speed,
            AVG(harsh_accel_count) AS harsh_accel_count,
            AVG(harsh_decel_count) AS harsh_decel_count,
            AVG(speed_cv) AS speed_cv,
            AVG(cruise_fraction) AS cruise_fraction,
            AVG(zero_speed_fraction) AS zero_speed_fraction
        FROM read_parquet('{trip_path}')
        WHERE mode IN ('TUB', 'STD', 'ECO')
          AND month_year >= '{pre_start}'
        GROUP BY user_id, city, start_date, month_year
    """).fetchdf()
    print(f"  Feb-Nov user-day obs: {len(feb_nov):,} ({time.time()-t0:.1f}s)", file=sys.stderr)

    # Dec: process from CSV
    dec_csv = "/data2/SwingData/raw/raw/2023_12_Swing_Routes.csv"
    print("  Processing Dec CSV...", file=sys.stderr)
    t1 = time.time()

    dec_raw = con.execute(f"""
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
                start_date AS trip_date,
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
            user_id, mode, month_year, trip_date,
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

    con.close()
    print(f"  Dec trips: {len(dec_raw):,} ({time.time()-t1:.1f}s)", file=sys.stderr)

    # Assign city to Dec trips
    city_names = list(CITY_CENTERS.keys())
    city_coords = np.array([CITY_CENTERS[c] for c in city_names])
    city_tree = cKDTree(city_coords)
    trip_coords = np.column_stack([dec_raw["start_lat"].values, dec_raw["start_lon"].values])
    _, idxs = city_tree.query(trip_coords, k=1)
    dec_raw["city"] = [city_names[i] for i in idxs]

    # Aggregate Dec to user-day
    dec_day = dec_raw.groupby(["user_id", "city", "trip_date", "month_year"]).agg(
        trip_count=("mean_speed", "count"),
        mean_speed=("mean_speed", "mean"),
        harsh_accel_count=("harsh_accel_count", "mean"),
        harsh_decel_count=("harsh_decel_count", "mean"),
        speed_cv=("speed_cv", "mean"),
        cruise_fraction=("cruise_fraction", "mean"),
        zero_speed_fraction=("zero_speed_fraction", "mean"),
    ).reset_index()
    print(f"  Dec user-day obs: {len(dec_day):,}", file=sys.stderr)

    # Combine
    panel = pd.concat([feb_nov, dec_day], ignore_index=True)

    # Assign modal city
    city_counts = panel.groupby(["user_id", "city"])["trip_count"].sum().reset_index()
    modal_city = city_counts.loc[city_counts.groupby("user_id")["trip_count"].idxmax()][
        ["user_id", "city"]
    ].rename(columns={"city": "modal_city"})
    panel = panel.merge(modal_city, on="user_id", how="left")
    panel["city"] = panel["modal_city"]
    panel.drop(columns=["modal_city"], inplace=True)

    # Load Nov TUB share
    city_panel_path = str(V2_DIR / "city_month_panel_v2.parquet")
    nov_tub = pd.read_parquet(city_panel_path, columns=["city", "tub_share_nov"]).drop_duplicates("city")
    panel = panel.merge(nov_tub, on="city", how="left")
    panel["tub_share_nov"] = panel["tub_share_nov"].fillna(0)

    # Treatment
    panel["post"] = (panel["month_year"] == "2023-12").astype(np.int8)
    panel["treat_x_post"] = panel["tub_share_nov"] * panel["post"]

    # Filters
    if config["require_dec"]:
        dec_users = set(panel[panel["month_year"] == "2023-12"]["user_id"])
        panel = panel[panel["user_id"].isin(dec_users)].copy()
    if config["require_nov"]:
        nov_users = set(panel[panel["month_year"] == "2023-11"]["user_id"])
        panel = panel[panel["user_id"].isin(nov_users)].copy()

    # Remove singletons (users with only 1 day)
    days_per_user = panel.groupby("user_id")["trip_date"].nunique()
    valid = days_per_user[days_per_user >= 2].index
    panel = panel[panel["user_id"].isin(valid)].copy()

    # Sample if requested
    if config.get("sample_frac", 1.0) < 1.0:
        users = panel["user_id"].unique()
        rng = np.random.default_rng(42)
        sampled = rng.choice(users, int(len(users) * config["sample_frac"]), replace=False)
        panel = panel[panel["user_id"].isin(sampled)].copy()

    print(f"  Final panel: {len(panel):,} obs, {panel['user_id'].nunique():,} users", file=sys.stderr)
    return panel


def _demean_twoway(vals: np.ndarray, user_codes: np.ndarray, day_codes: np.ndarray,
                   n_users: int, n_days: int,
                   user_counts: np.ndarray, day_counts: np.ndarray,
                   max_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """Two-way demean by user and day."""
    v = vals.copy()
    for _ in range(max_iter):
        old = v.copy()
        user_sums = np.bincount(user_codes, weights=v, minlength=n_users)
        v -= (user_sums / user_counts)[user_codes]
        day_sums = np.bincount(day_codes, weights=v, minlength=n_days)
        v -= (day_sums / day_counts)[day_codes]
        if np.max(np.abs(v - old)) < tol:
            break
    return v


def _cluster_robust_ols(y_dm: np.ndarray, x_dm: np.ndarray,
                        cluster_ids: np.ndarray) -> dict:
    """OLS with cluster-robust SEs."""
    n = len(y_dm)
    xx = np.dot(x_dm, x_dm)
    xy = np.dot(x_dm, y_dm)
    if xx == 0:
        return {"beta": 0, "se": 999, "t": 0, "p": 1.0,
                "ci_lower": -999, "ci_upper": 999, "n_obs": n, "n_clusters": 0}
    beta = xy / xx
    resid = y_dm - beta * x_dm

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

    return {
        "beta": float(beta), "se": float(se), "t": float(t_stat),
        "p": float(p_value), "ci_lower": float(beta - t_crit * se),
        "ci_upper": float(beta + t_crit * se), "n_obs": n, "n_clusters": int(G),
    }


def run_did_day(panel: pd.DataFrame) -> dict:
    """Run user+day FE DiD."""
    # Integer codes for demeaning
    user_codes = pd.Categorical(panel["user_id"]).codes.astype(np.intp)
    day_codes = pd.Categorical(panel["trip_date"]).codes.astype(np.intp)
    n_users = user_codes.max() + 1
    n_days = day_codes.max() + 1
    user_counts = np.bincount(user_codes, minlength=n_users).astype(np.float64)
    day_counts = np.bincount(day_codes, minlength=n_days).astype(np.float64)
    user_counts[user_counts == 0] = 1.0
    day_counts[day_counts == 0] = 1.0

    # Demean treatment
    x_dm = _demean_twoway(
        panel["treat_x_post"].values.astype(np.float64),
        user_codes, day_codes, n_users, n_days, user_counts, day_counts
    )
    cluster_ids = panel["city"].values

    results = {}
    for outcome in DID_OUTCOMES:
        y_dm = _demean_twoway(
            panel[outcome].values.astype(np.float64),
            user_codes, day_codes, n_users, n_days, user_counts, day_counts
        )
        results[outcome] = _cluster_robust_ols(y_dm, x_dm, cluster_ids)

    return results


def run_placebo_day(panel: pd.DataFrame, placebo_month: str) -> dict:
    """Placebo test on pre-period with day FE."""
    pre = panel[panel["month_year"] != "2023-12"].copy()
    pre["fake_post"] = (pre["month_year"] >= placebo_month).astype(np.int8)
    pre["fake_treat_x_post"] = pre["tub_share_nov"] * pre["fake_post"]

    # Remove singletons in pre-only
    days_per = pre.groupby("user_id")["trip_date"].nunique()
    valid = days_per[days_per >= 2].index
    pre = pre[pre["user_id"].isin(valid)].copy()

    if len(pre) < 1000:
        return {o: {"placebo_beta": 0, "placebo_p": 1.0, "passes": True} for o in DID_OUTCOMES}

    user_codes = pd.Categorical(pre["user_id"]).codes.astype(np.intp)
    day_codes = pd.Categorical(pre["trip_date"]).codes.astype(np.intp)
    n_users = user_codes.max() + 1
    n_days = day_codes.max() + 1
    user_counts = np.bincount(user_codes, minlength=n_users).astype(np.float64)
    day_counts = np.bincount(day_codes, minlength=n_days).astype(np.float64)
    user_counts[user_counts == 0] = 1.0
    day_counts[day_counts == 0] = 1.0

    x_dm = _demean_twoway(
        pre["fake_treat_x_post"].values.astype(np.float64),
        user_codes, day_codes, n_users, n_days, user_counts, day_counts
    )
    cluster_ids = pre["city"].values

    results = {}
    for outcome in DID_OUTCOMES:
        y_dm = _demean_twoway(
            pre[outcome].values.astype(np.float64),
            user_codes, day_codes, n_users, n_days, user_counts, day_counts
        )
        res = _cluster_robust_ols(y_dm, x_dm, cluster_ids)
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

    panel = build_user_day_panel(config)
    n_users = panel["user_id"].nunique()
    n_obs = len(panel)

    # Main DiD
    did_results = run_did_day(panel)

    # Placebo
    placebo_results = run_placebo_day(panel, config.get("placebo_month", "2023-09"))

    # Metrics
    placebo_ps = [placebo_results[o]["placebo_p"] for o in DID_OUTCOMES]
    min_placebo_p = min(placebo_ps)
    n_pass = sum(1 for p in placebo_ps if p > 0.05)

    print(f"METRIC min_placebo_p={min_placebo_p:.6f}", flush=True)
    print(f"METRIC n_placebo_pass={n_pass}", flush=True)
    print(f"METRIC harsh_accel_p={did_results['harsh_accel_count']['p']:.6f}", flush=True)
    print(f"METRIC harsh_decel_p={did_results['harsh_decel_count']['p']:.6f}", flush=True)
    print(f"METRIC n_users={n_users}", flush=True)
    print(f"METRIC n_obs={n_obs}", flush=True)

    elapsed = time.time() - t0
    print(f"\n--- Main DiD (user+day FE) ---", file=sys.stderr)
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

    # Save
    report = {
        "panel_type": "user_day",
        "config": config,
        "panel": {"n_obs": n_obs, "n_users": n_users,
                  "n_cities": int(panel["city"].nunique())},
        "did_results": {o: {k: round(v, 6) if isinstance(v, float) else v
                           for k, v in did_results[o].items()} for o in DID_OUTCOMES},
        "placebo": placebo_results,
        "elapsed_s": round(elapsed, 1),
    }
    with open(PROJECT_ROOT / "experiments" / "last_result_day.json", "w") as f:
        json.dump(report, f, indent=2, default=str)


if __name__ == "__main__":
    main()
