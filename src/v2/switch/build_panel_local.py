"""
Build city_month_panel_v2.parquet directly from local raw monthly CSVs.

Bypasses the upstream prepare_data → build_modeling_dataset chain by computing
the 6 DiD outcomes directly from raw CSVs using the same DuckDB SQL pattern as
did_multi_outcome.py task_2_1 (Dec path).

For each month Feb-Dec 2023:
  - DuckDB read raw CSV, parse speed array, compute 6 outcomes per trip
  - Filter: model != I9, GPS in Korea bbox, points >= 5, valid speeds
For all months:
  - Concatenate
  - Assign city via cKDTree on CITY_CENTERS
  - Aggregate to (city, month_year) panel
  - Compute tub_share_nov, post, treat_x_post
  - Save to data_parquet/v2/city_month_panel_v2.parquet
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# Local raw CSVs are in the parent dir of swingdata_repo
RAW_DIR = Path(__file__).resolve().parents[3]  # ../../../ from src/v2/
REPO_ROOT = Path(__file__).resolve().parents[2]
V2_DIR = REPO_ROOT / "data_parquet" / "v2"
V2_DIR.mkdir(parents=True, exist_ok=True)

# Constants matching the GitHub config
EXCLUDE_MODELS = ["I9"]
EXCLUDE_MODELS_SQL = ", ".join(f"'{m}'" for m in EXCLUDE_MODELS)
ACCEL_FACTOR = 1000.0 / 3600.0 / 10.0  # km/h -> m/s^2 at 10s interval
HARSH_THRESH = 0.5
KOREA_LAT_MIN, KOREA_LAT_MAX = 33.0, 39.0
KOREA_LON_MIN, KOREA_LON_MAX = 124.0, 132.0
SENTINEL = -999

# 50 city centers from did_multi_outcome.py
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

DID_OUTCOMES = [
    "mean_speed", "harsh_accel_count", "harsh_decel_count",
    "speed_cv", "cruise_fraction", "zero_speed_fraction",
]


def _find_csv(year: int, month: int) -> Path:
    """Local files use {year}_{mm}_Swing_Routes.csv or *_Swing_Routes-2.csv."""
    for pattern in [f"{year}_{month:02d}_Swing_Routes.csv",
                    f"{year}_{month:02d}_Swing_Routes-2.csv"]:
        p = RAW_DIR / pattern
        if p.exists():
            return p
    raise FileNotFoundError(f"No CSV for {year}-{month:02d}")


def _extract_query(csv_path: str, month_year: str) -> str:
    csv_fwd = csv_path.replace("\\", "/")
    return f"""
    WITH raw_parsed AS (
        SELECT
            user_id,
            CASE
                WHEN mode = 'SCOOTER_TUB' THEN 'TUB'
                WHEN mode = 'SCOOTER_STD' THEN 'STD'
                WHEN mode = 'SCOOTER_ECO' THEN 'ECO'
                ELSE mode
            END AS mode,
            start_x AS start_lat,
            start_y AS start_lon,
            '{month_year}' AS month_year,
            list_transform(
                regexp_extract_all(CAST(speeds AS VARCHAR), '(\\d+(?:\\.\\d+)?)'),
                x -> TRY_CAST(x AS DOUBLE)
            ) AS speed_arr
        FROM read_csv_auto('{csv_fwd}', ignore_errors=true)
        WHERE
            model NOT IN ({EXCLUDE_MODELS_SQL})
            AND distance != {SENTINEL}
            AND start_x BETWEEN {KOREA_LAT_MIN} AND {KOREA_LAT_MAX}
            AND start_y BETWEEN {KOREA_LON_MIN} AND {KOREA_LON_MAX}
            AND points >= 5
            AND CAST(speeds AS VARCHAR) != '-999'
            AND speeds IS NOT NULL
    ),
    with_stats AS (
        SELECT *,
            len(speed_arr) AS n_pts,
            list_avg(speed_arr) AS mean_spd
        FROM raw_parsed
        WHERE len(speed_arr) >= 2
    ),
    with_derived AS (
        SELECT *,
            sqrt(GREATEST(
                list_avg(list_transform(speed_arr, x -> x * x)) - mean_spd * mean_spd, 0.0
            )) AS speed_std_val,
            list_transform(range(1, n_pts),
                i -> (speed_arr[i + 1] - speed_arr[i]) * {ACCEL_FACTOR}
            ) AS accel_arr
        FROM with_stats
    )
    SELECT
        user_id, mode, month_year, start_lat, start_lon,
        ROUND(mean_spd, 2) AS mean_speed,
        list_count(list_filter(accel_arr, x -> x > {HARSH_THRESH})) AS harsh_accel_count,
        list_count(list_filter(accel_arr, x -> x < -{HARSH_THRESH})) AS harsh_decel_count,
        ROUND(CASE WHEN mean_spd > 0 THEN speed_std_val / mean_spd ELSE 0.0 END, 4) AS speed_cv,
        ROUND(list_count(list_filter(speed_arr, x -> abs(x - mean_spd) <= 3.0)) * 1.0 / n_pts, 4) AS cruise_fraction,
        ROUND(list_count(list_filter(speed_arr, x -> x = 0.0)) * 1.0 / n_pts, 4) AS zero_speed_fraction
    FROM with_derived
    WHERE mode IN ('TUB', 'STD', 'ECO')
    """


def main():
    t_start = time.time()
    print(f"RAW_DIR = {RAW_DIR}")
    print(f"V2_DIR  = {V2_DIR}")

    # Use DuckDB with disk spilling for large files
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='12GB'")
    con.execute(f"PRAGMA temp_directory='{(V2_DIR / 'duckdb_tmp').as_posix()}'")

    monthly_parts = []
    for year, month in [(2023, m) for m in range(2, 13)]:
        csv_path = _find_csv(year, month)
        month_year = f"{year}-{month:02d}"
        print(f"\n[{month_year}] reading {csv_path.name} ({csv_path.stat().st_size/1024/1024/1024:.1f} GB)...")
        t0 = time.time()
        query = _extract_query(str(csv_path), month_year)
        try:
            df = con.execute(query).fetchdf()
            print(f"  -> {len(df):,} trips in {time.time()-t0:.0f}s")
            monthly_parts.append(df)
            tmp_path = V2_DIR / f"trips_{month_year}.parquet"
            df.to_parquet(tmp_path, index=False, compression="zstd")
            print(f"  -> saved {tmp_path.name}")
        except Exception as e:
            print(f"  ERROR: {e}")
            raise

    print("\n=== Combining all months ===")
    all_trips = pd.concat(monthly_parts, ignore_index=True)
    print(f"Total trips: {len(all_trips):,}")

    # Assign city via cKDTree
    print("\n=== Assigning city ===")
    city_names = list(CITY_CENTERS.keys())
    city_coords = np.array([CITY_CENTERS[c] for c in city_names])
    tree = cKDTree(city_coords)
    coords = np.column_stack([all_trips["start_lat"].values, all_trips["start_lon"].values])
    _, idxs = tree.query(coords, k=1)
    all_trips["city"] = [city_names[i] for i in idxs]

    # Aggregate to city x month_year panel
    print("\n=== Aggregating to city x month_year panel ===")
    panel = all_trips.groupby(["city", "month_year"]).agg(
        trip_count=("user_id", "count"),
        active_users=("user_id", "nunique"),
        mean_speed=("mean_speed", "mean"),
        harsh_accel_count=("harsh_accel_count", "mean"),
        harsh_decel_count=("harsh_decel_count", "mean"),
        speed_cv=("speed_cv", "mean"),
        cruise_fraction=("cruise_fraction", "mean"),
        zero_speed_fraction=("zero_speed_fraction", "mean"),
        tub_share=("mode", lambda x: (x == "TUB").mean()),
    ).reset_index()

    # Treatment intensity = Nov 2023 TUB share per city
    nov_tub = panel[panel["month_year"] == "2023-11"][["city", "tub_share"]].rename(
        columns={"tub_share": "tub_share_nov"}
    )
    panel = panel.merge(nov_tub, on="city", how="left")
    panel["tub_share_nov"] = panel["tub_share_nov"].fillna(0)

    # Post indicator
    panel["post"] = (panel["month_year"] == "2023-12").astype(int)
    panel["treat_x_post"] = panel["tub_share_nov"] * panel["post"]

    print(f"Panel: {len(panel)} rows = {panel['city'].nunique()} cities x {panel['month_year'].nunique()} months")
    print(f"Cities: {panel['city'].nunique()}")
    print(f"tub_share_nov stats:")
    print(panel[panel.month_year=='2023-11']['tub_share_nov'].describe().round(3))

    panel_path = V2_DIR / "city_month_panel_v2.parquet"
    panel.to_parquet(panel_path, index=False, compression="zstd")
    print(f"\nSaved {panel_path}")
    print(f"Total elapsed: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
