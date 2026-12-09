"""Build the analysis frame from the raw re-extract (work/extract/trips_*.parquet).

Covariates follow rp_logit_rich_profile._enrich and compute_phase2_fit.py:
hour / day of week from start date+time, night = hour >= 19 or <= 6, city = nearest CITY_CENTERS,
urban = nine largest cities, same_route (0.005-degree grid), consecutive riding days,
dose = November TUB share of the city.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from build_panel_local import CITY_CENTERS  # noqa: E402

URBAN = {"Seoul", "Busan", "Daegu", "Incheon", "Gwangju", "Daejeon", "Ulsan", "Suwon", "Seongnam"}
OUT = Path('/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/frame_rates.parquet')

t0 = time.time()
files = sorted(Path('/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/extract').glob("trips_2023-*.parquet"))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
print(f"[load] {len(df):,} trips from {len(files)} files ({time.time()-t0:.0f}s)", flush=True)

dt = pd.to_datetime(df["start_date_raw"].astype(str).str.strip() + " " + df["start_time_raw"].astype(str).str.strip(),
                    errors="coerce")
df["hour"] = dt.dt.hour.fillna(-1).astype(int)
df["dow"] = dt.dt.dayofweek.fillna(-1).astype(int)
df["is_night"] = ((df["hour"] >= 19) | (df["hour"] <= 6)).astype(int)
df["is_night_22_06"] = ((df["hour"] >= 22) | ((df["hour"] >= 0) & (df["hour"] < 6))).astype(int)
df["is_weekend"] = (df["dow"] >= 5).astype(int)
df["calendar_date"] = dt.dt.normalize()
names = list(CITY_CENTERS.keys())
tree = cKDTree(np.array([CITY_CENTERS[c] for c in names]))
_, idx = tree.query(np.column_stack([df["start_lat"].values, df["start_lon"].values]), k=1)
df["city"] = np.array(names)[idx]
df["is_urban"] = df["city"].isin(URBAN).astype(int)

df = df.sort_values(["user_id", "calendar_date", "hour"]).reset_index(drop=True)
g_lat = np.round(df["start_lat"] / 0.005).astype(int)
g_lon = np.round(df["start_lon"] / 0.005).astype(int)
ug = df["user_id"] + "_" + g_lat.astype(str) + "_" + g_lon.astype(str)
df["same_route"] = (ug.groupby(ug).cumcount() > 0).astype(int)
del ug, g_lat, g_lon
ud = df[["user_id", "calendar_date"]].drop_duplicates().sort_values(["user_id", "calendar_date"])
ud["gap"] = ud.groupby("user_id")["calendar_date"].diff().dt.days
ud["streak"] = (ud["gap"] != 1).astype(int).groupby(ud["user_id"]).cumsum()
ud["consec_days"] = ud.groupby(["user_id", "streak"]).cumcount() + 1
df = df.merge(ud[["user_id", "calendar_date", "consec_days"]], on=["user_id", "calendar_date"], how="left")
df["log_consec_days"] = np.log1p(df["consec_days"].fillna(1).astype(float))

nov = df[df["month_year"] == "2023-11"].groupby("city")["mode"].agg(lambda s: float((s == "TUB").mean())).rename("tub_share_nov")
df = df.merge(nov, on="city", how="left")
df["has_nov"] = df["tub_share_nov"].notna().astype("int8")
df["tub_share_nov"] = df["tub_share_nov"].fillna(0.0)
df["post_dec"] = (df["month_year"] == "2023-12").astype(float)
df["treat_x_post"] = df["tub_share_nov"] * df["post_dec"]
df["city_id"] = pd.factorize(df["city"])[0].astype("int16")
df["user_code"] = pd.factorize(df["user_id"])[0].astype("int32")
df["month_code"] = pd.factorize(df["month_year"], sort=True)[0].astype("int8")
df["mode_code"] = df["mode"].map({"STD": 0, "TUB": 1, "ECO": 2}).astype("int8")
df["day"] = df["calendar_date"].dt.day.fillna(0).astype("int8")

drop = ["user_id", "route_id", "device_type", "model_raw", "start_date_raw", "start_time_raw", "calendar_date",
        "mode", "month_year", "city", "consec_days", "dow", "start_lat", "start_lon", "avg_speed_raw"]
df.drop(columns=drop).to_parquet(OUT, index=False, compression="zstd")
df[["city", "city_id", "is_urban"]].drop_duplicates().to_csv(Path('/data/chois/active/SwingData/Swingdata/data_parquet/v2/r2_switch/city_ids_rates.csv'), index=False, encoding="utf-8-sig")
print(f"[saved] {OUT} rows={len(df):,} riders={df['user_code'].nunique():,} ({time.time()-t0:.0f}s)")
print(df.drop(columns=drop).dtypes.to_string())
