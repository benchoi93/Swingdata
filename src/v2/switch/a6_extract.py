"""Re-extract trip-level interval counts from the raw monthly CSVs.

Same row filters and the same acceleration formula as swingdata_repo/src/v2/rp_logit_rich_profile.py
(_trip_query), so the 0.5 m/s^2 indicators must reproduce phase1_trip_panel_rich.parquet.
Adds, per trip: number of speed-record pairs, interval counts at 0.3/0.4/0.5/0.6 m/s^2,
counts by speed band (both speeds < 20 km/h vs at least one >= 20), counts after clipping
speeds at 21 and 23 km/h (observed STD maxima), and speed summaries.

Usage: python a6_extract.py 2023-12 [2023-11 ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb

HERE = Path(__file__).parent
RAW_DIR = Path('/data2/SwingData/raw/raw')
OUT_DIR = Path('/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/extract')
OUT_DIR.mkdir(parents=True, exist_ok=True)
F = repr(1000.0 / 3600.0 / 10.0)  # km/h per 10 s -> m/s^2, identical to ACCEL_FACTOR
THRESH = [("03", "0.3"), ("04", "0.4"), ("05", "0.5"), ("06", "0.6")]


def query(csv: Path, month: str, out: Path) -> str:
    cnt = []
    for tag, thr in THRESH:
        cnt.append(f"list_count(list_filter(acc, x -> x > {thr})) AS acc_n{tag}")
        cnt.append(f"list_count(list_filter(acc, x -> x < -{thr})) AS dec_n{tag}")
    for cap in ("21", "23"):
        cnt.append(f"list_count(list_filter(acc_c{cap}, x -> x > 0.5)) AS acc_clip{cap}")
        cnt.append(f"list_count(list_filter(acc_c{cap}, x -> x < -0.5)) AS dec_clip{cap}")
    cnt_sql = ",\n        ".join(cnt)
    return f"""
    COPY (
    WITH raw_parsed AS (
        SELECT
            CAST(route_id AS VARCHAR) AS route_id,
            user_id,
            CASE mode WHEN 'SCOOTER_TUB' THEN 'TUB' WHEN 'SCOOTER_STD' THEN 'STD'
                      WHEN 'SCOOTER_ECO' THEN 'ECO' ELSE mode END AS mode,
            CAST("type" AS VARCHAR) AS device_type,
            CAST(model AS VARCHAR) AS model_raw,
            start_x AS start_lat,
            start_y AS start_lon,
            CAST(distance AS DOUBLE) AS distance,
            CAST(travel_time AS DOUBLE) AS travel_time,
            CAST(max_speed AS DOUBLE) AS max_speed,
            TRY_CAST(avg_speed AS DOUBLE) AS avg_speed_raw,
            TRY_CAST(points AS BIGINT) AS points,
            CAST(start_date AS VARCHAR) AS start_date_raw,
            CAST(start_time AS VARCHAR) AS start_time_raw,
            '{month}' AS month_year,
            list_transform(
                regexp_extract_all(CAST(speeds AS VARCHAR), '(\\d+(?:\\.\\d+)?)'),
                x -> TRY_CAST(x AS DOUBLE)
            ) AS speed_arr
        FROM read_csv_auto('{csv.as_posix()}', ignore_errors=true)
        WHERE model NOT IN ('I9')
          AND distance != -999 AND travel_time != -999
          AND max_speed != -999
          AND distance > 0 AND travel_time > 0
          AND start_x BETWEEN 33.0 AND 39.0
          AND start_y BETWEEN 124.0 AND 132.0
          AND points >= 5
          AND CAST(speeds AS VARCHAR) != '-999'
          AND speeds IS NOT NULL
    ),
    d AS (
        SELECT *, len(speed_arr) AS n_pts FROM raw_parsed
        WHERE len(speed_arr) >= 2 AND mode IN ('TUB', 'STD', 'ECO')
    ),
    e AS (
        SELECT *,
            list_transform(range(1, n_pts), i -> (speed_arr[i + 1] - speed_arr[i]) * {F}) AS acc,
            list_transform(range(1, n_pts), i -> greatest(speed_arr[i], speed_arr[i + 1])) AS vhi,
            list_transform(range(1, n_pts), i -> (least(speed_arr[i + 1], 21.0) - least(speed_arr[i], 21.0)) * {F}) AS acc_c21,
            list_transform(range(1, n_pts), i -> (least(speed_arr[i + 1], 23.0) - least(speed_arr[i], 23.0)) * {F}) AS acc_c23
        FROM d
    )
    SELECT
        route_id, user_id, mode, device_type, model_raw, month_year,
        start_lat, start_lon, distance, travel_time, max_speed, avg_speed_raw, points,
        start_date_raw, start_time_raw,
        n_pts, n_pts - 1 AS n_pairs,
        {cnt_sql},
        list_count(list_filter(vhi, x -> x < 20)) AS n_pairs_lo,
        list_count(list_filter(acc, (x, i) -> x > 0.5 AND vhi[i] < 20)) AS acc_lo,
        list_count(list_filter(acc, (x, i) -> x < -0.5 AND vhi[i] < 20)) AS dec_lo,
        list_avg(speed_arr) AS speed_mean,
        list_max(speed_arr) AS speed_max_arr,
        list_aggregate(speed_arr, 'quantile_cont', 0.85) AS speed_p85,
        list_count(list_filter(speed_arr, x -> x >= 20)) AS n_pts_ge20
    FROM e
    ) TO '{out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """


def main() -> None:
    con = duckdb.connect()
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
    con.execute("PRAGMA memory_limit='60GB'")
    con.execute("PRAGMA threads=16")
    tmp = Path('/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/duckdb_tmp')
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    for month in sys.argv[1:]:
        y, m = month.split("-")
        cands = sorted(RAW_DIR.glob(f"{y}_{m}_Swing_Routes*.csv"))
        if not cands:
            print(f"[{month}] raw file not found", flush=True)
            continue
        out = OUT_DIR / f"trips_{month}.parquet"
        t0 = time.time()
        con.execute(query(cands[0], month, out))
        r = con.execute(f"""
            SELECT count(*), avg((acc_n05 >= 1)::INT), avg((dec_n05 >= 1)::INT), avg((mode = 'TUB')::INT),
                   sum(acc_n05)::DOUBLE / sum(n_pairs), sum(dec_n05)::DOUBLE / sum(n_pairs), avg(n_pairs)
            FROM '{out.as_posix()}'""").fetchone()
        print(f"[{month}] {cands[0].name}: trips={r[0]:,} any_acc={r[1]:.4f} any_dec={r[2]:.4f} tub={r[3]:.4f} "
              f"rate_acc={r[4]:.5f} rate_dec={r[5]:.5f} pairs/trip={r[6]:.1f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
