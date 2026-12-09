"""Per-trip descriptive speed variables for Table tab:descriptive and Section speed_modes, on the same rows as
a6_extract.py (identical WHERE clause and n_pts >= 2): speed CV, cruise fraction (within +/-3 km/h of the trip mean),
zero-speed fraction, mean speed, trip-maximum recorded speed, seconds per speed-record pair.
Usage: python p7_desc_extract.py 2023-02 ... ; output data_parquet/v2/r2_switch/desc/desc_<month>.parquet
"""
import sys
from pathlib import Path

import duckdb

from a6_extract import RAW_DIR

OUT = Path(__file__).resolve().parents[3] / "data_parquet/v2/r2_switch/desc"
OUT.mkdir(exist_ok=True)
con = duckdb.connect()
con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
con.execute("PRAGMA memory_limit='60GB'")
con.execute("PRAGMA threads=16")
for month in sys.argv[1:]:
    y, m = month.split("-")
    csv = sorted(RAW_DIR.glob(f"{y}_{m}_Swing_Routes*.csv"))[0]
    con.execute(f"""
    COPY (
    WITH raw_parsed AS (
        SELECT CASE mode WHEN 'SCOOTER_TUB' THEN 'TUB' WHEN 'SCOOTER_STD' THEN 'STD'
                         WHEN 'SCOOTER_ECO' THEN 'ECO' ELSE mode END AS mode,
               CAST(travel_time AS DOUBLE) AS travel_time,
               list_transform(regexp_extract_all(CAST(speeds AS VARCHAR), '(\\d+(?:\\.\\d+)?)'),
                              x -> TRY_CAST(x AS DOUBLE)) AS s
        FROM read_csv_auto('{csv.as_posix()}', ignore_errors=true)
        WHERE model NOT IN ('I9')
          AND distance != -999 AND travel_time != -999
          AND max_speed != -999
          AND distance > 0 AND travel_time > 0
          AND start_x BETWEEN 33.0 AND 39.0
          AND start_y BETWEEN 124.0 AND 132.0
          AND points >= 5
          AND CAST(speeds AS VARCHAR) != '-999'
          AND speeds IS NOT NULL),
    d AS (SELECT *, list_avg(s) AS mu, len(s) AS n FROM raw_parsed WHERE len(s) >= 2 AND mode IN ('TUB', 'STD', 'ECO'))
    SELECT mode, '{month}' AS month, mu AS speed_mean, list_max(s) AS speed_max,
           CASE WHEN mu > 0 THEN list_stddev_samp(s) / mu END AS speed_cv,
           list_count(list_filter(s, v -> abs(v - mu) <= 3)) / n AS cruise_frac,
           list_count(list_filter(s, v -> v = 0)) / n AS zero_frac,
           travel_time / (n - 1) AS sec_per_pair, n AS n_pts
    FROM d) TO '{(OUT / f"desc_{month}.parquet").as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    print(month, con.execute(f"SELECT count(*) FROM '{(OUT / f'desc_{month}.parquet').as_posix()}'").fetchone(), flush=True)
