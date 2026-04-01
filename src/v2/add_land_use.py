"""
Task 7C.3-7C.4: Add land use controls from two sources and compare model fit.

Approach A: WorldPop 100m population density (continuous control)
Approach B: OSM landuse polygons from Geofabrik (categorical control)

After extracting both, runs individual FE models with each set of controls
and compares model R² / coefficient stability to select the better approach.

Output:
  - data_parquet/v2/trip_land_use.parquet  (trip-level land use columns)
  - data_parquet/v2/phase7c_land_use_comparison.json  (model comparison)
"""

import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

import duckdb
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf
import rasterio
from scipy.spatial import cKDTree
from shapely.geometry import Point

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data_parquet"
FIGURES_DIR = PROJECT_ROOT / "figures"
FIG_DPI = 300
RANDOM_SEED = 42

V2_DIR = DATA_DIR / "v2"
LU_DIR = V2_DIR / "land_use"
FIG_DIR = FIGURES_DIR / "v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LU_DIR.mkdir(parents=True, exist_ok=True)

TRIP_PATH = str(V2_DIR / "trip_modeling.parquet")

# WorldPop raster path
WORLDPOP_TIF = LU_DIR / "worldpop_kor_2020.tif"

# Geofabrik shapefile zip
OSM_SHP_ZIP = LU_DIR / "south-korea-osm.shp.zip"

# OSM landuse category mapping for interpretability
OSM_LANDUSE_MAP = {
    "residential": "residential",
    "commercial": "commercial",
    "retail": "commercial",
    "industrial": "industrial",
    "construction": "industrial",
    "farmland": "green",
    "farmyard": "green",
    "forest": "green",
    "grass": "green",
    "meadow": "green",
    "orchard": "green",
    "vineyard": "green",
    "recreation_ground": "green",
    "allotments": "green",
    "cemetery": "other",
    "military": "other",
    "quarry": "industrial",
    "reservoir": "green",
    "basin": "green",
}

SAMPLE_SIZE = 2_000_000  # For FE model estimation


# ============================
# Approach A: WorldPop
# ============================

def extract_worldpop(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Extract population density from WorldPop 100m raster for each unique location."""
    print("\n" + "=" * 60)
    print("Approach A: WorldPop 100m Population Density")
    print("=" * 60)

    if not WORLDPOP_TIF.exists():
        print(f"  ERROR: WorldPop raster not found at {WORLDPOP_TIF}")
        return pd.DataFrame()

    t0 = time.time()

    # Get unique rounded locations (3 decimal places ≈ 111m resolution)
    print("  Getting unique trip origin locations...")
    locs = con.execute(f"""
        SELECT
            ROUND(start_lat, 3) AS lat_r,
            ROUND(start_lon, 3) AS lon_r,
            COUNT(*) AS n_trips
        FROM read_parquet('{TRIP_PATH}')
        WHERE start_lat IS NOT NULL AND start_lon IS NOT NULL
        GROUP BY lat_r, lon_r
    """).fetchdf()
    print(f"  {len(locs):,} unique locations (from 19.5M trips)")

    # Sample raster at each location
    print(f"  Reading WorldPop raster: {WORLDPOP_TIF}")
    with rasterio.open(WORLDPOP_TIF) as src:
        print(f"  Raster CRS: {src.crs}, shape: {src.shape}, resolution: {src.res}")
        band = src.read(1)
        nodata = src.nodata

        # Convert lat/lon to raster row/col
        coords = list(zip(locs["lon_r"], locs["lat_r"]))
        rows, cols = rasterio.transform.rowcol(src.transform, [c[0] for c in coords], [c[1] for c in coords])

        pop_values = []
        for r, c in zip(rows, cols):
            if 0 <= r < src.height and 0 <= c < src.width:
                val = float(band[r, c])
                if nodata is not None and val == nodata:
                    pop_values.append(np.nan)
                else:
                    pop_values.append(val)
            else:
                pop_values.append(np.nan)

    locs["pop_density"] = pop_values

    # Stats
    valid = locs["pop_density"].notna()
    print(f"  Coverage: {valid.sum():,}/{len(locs):,} locations ({100*valid.mean():.1f}%)")
    print(f"  Pop density range: {locs['pop_density'].min():.1f} - {locs['pop_density'].max():.1f}")
    print(f"  Mean: {locs['pop_density'].mean():.1f}, Median: {locs['pop_density'].median():.1f}")
    print(f"  Time: {time.time()-t0:.1f}s")

    return locs[["lat_r", "lon_r", "pop_density"]]


# ============================
# Approach B: OSM Landuse
# ============================

def extract_osm_landuse(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Extract OSM landuse type from Geofabrik shapefiles for each unique location."""
    print("\n" + "=" * 60)
    print("Approach B: OSM Landuse Polygons (Geofabrik)")
    print("=" * 60)

    if not OSM_SHP_ZIP.exists():
        print(f"  ERROR: Geofabrik shapefile not found at {OSM_SHP_ZIP}")
        return pd.DataFrame()

    t0 = time.time()

    # Extract landuse shapefile from zip
    print("  Loading OSM landuse polygons from shapefile...")
    landuse_path = None
    with zipfile.ZipFile(OSM_SHP_ZIP, 'r') as z:
        # List files to find the landuse shapefile
        names = z.namelist()
        landuse_files = [n for n in names if 'landuse' in n.lower() and n.endswith('.shp')]
        print(f"  Landuse shapefiles in zip: {landuse_files}")

        if not landuse_files:
            print("  ERROR: No landuse shapefile found in zip")
            return pd.DataFrame()

        # Extract all landuse-related files
        landuse_base = landuse_files[0].replace('.shp', '')
        for n in names:
            if n.startswith(landuse_base):
                z.extract(n, LU_DIR)
        landuse_path = LU_DIR / landuse_files[0]

    landuse_gdf = gpd.read_file(landuse_path)
    print(f"  Loaded {len(landuse_gdf):,} landuse polygons")
    print(f"  Columns: {list(landuse_gdf.columns)}")

    # Identify the landuse type column
    type_col = None
    for col in ['fclass', 'type', 'landuse', 'code']:
        if col in landuse_gdf.columns:
            type_col = col
            break
    if type_col is None:
        # Try to find any string column
        for col in landuse_gdf.columns:
            if col != 'geometry' and landuse_gdf[col].dtype == 'object':
                type_col = col
                break

    print(f"  Using type column: '{type_col}'")
    if type_col:
        print(f"  Landuse types: {landuse_gdf[type_col].value_counts().head(15).to_dict()}")

    # Map to simplified categories
    if type_col:
        landuse_gdf["lu_category"] = landuse_gdf[type_col].map(OSM_LANDUSE_MAP).fillna("other")
        print(f"  Categories: {landuse_gdf['lu_category'].value_counts().to_dict()}")

    # Ensure CRS is WGS84
    if landuse_gdf.crs and landuse_gdf.crs.to_epsg() != 4326:
        landuse_gdf = landuse_gdf.to_crs(epsg=4326)

    # Build spatial index
    print("  Building spatial index...")
    sindex = landuse_gdf.sindex

    # Get unique locations
    print("  Getting unique trip origin locations...")
    locs = con.execute(f"""
        SELECT
            ROUND(start_lat, 3) AS lat_r,
            ROUND(start_lon, 3) AS lon_r,
            COUNT(*) AS n_trips
        FROM read_parquet('{TRIP_PATH}')
        WHERE start_lat IS NOT NULL AND start_lon IS NOT NULL
        GROUP BY lat_r, lon_r
    """).fetchdf()

    # Spatial join: for each location, find containing landuse polygon
    print(f"  Spatial matching {len(locs):,} locations against {len(landuse_gdf):,} polygons...")
    t1 = time.time()

    # Create points
    points = gpd.GeoDataFrame(
        locs,
        geometry=[Point(lon, lat) for lon, lat in zip(locs["lon_r"], locs["lat_r"])],
        crs="EPSG:4326"
    )

    # Spatial join (within polygons)
    joined = gpd.sjoin(points, landuse_gdf[["geometry", "lu_category"]], how="left", predicate="within")

    # Handle duplicates (point in multiple overlapping polygons) — take first
    joined = joined.drop_duplicates(subset=["lat_r", "lon_r"], keep="first")

    result = joined[["lat_r", "lon_r", "lu_category"]].copy()
    result["lu_category"] = result["lu_category"].fillna("unmapped")

    # Stats
    mapped = result["lu_category"] != "unmapped"
    print(f"  Coverage: {mapped.sum():,}/{len(result):,} locations ({100*mapped.mean():.1f}%)")
    print(f"  Categories: {result['lu_category'].value_counts().to_dict()}")
    print(f"  Time: {time.time()-t0:.1f}s")

    return result[["lat_r", "lon_r", "lu_category"]]


# ============================
# Merge with trips
# ============================

def merge_land_use_to_trips(
    con: duckdb.DuckDBPyConnection,
    worldpop_locs: pd.DataFrame,
    osm_locs: pd.DataFrame,
) -> None:
    """Merge land use data back to trip_modeling via rounded coordinates."""
    print("\n" + "=" * 60)
    print("Merging land use features to trip dataset")
    print("=" * 60)
    t0 = time.time()

    # Register lookup tables in DuckDB
    con.register("wp_locs", worldpop_locs if not worldpop_locs.empty else pd.DataFrame(columns=["lat_r", "lon_r", "pop_density"]))
    con.register("osm_locs", osm_locs if not osm_locs.empty else pd.DataFrame(columns=["lat_r", "lon_r", "lu_category"]))

    # Join trip origins to land use features via rounded coordinates
    query = f"""
        SELECT
            t.route_id,
            ROUND(t.start_lat, 3) AS lat_r,
            ROUND(t.start_lon, 3) AS lon_r,
            wp.pop_density,
            osm.lu_category
        FROM read_parquet('{TRIP_PATH}') t
        LEFT JOIN wp_locs wp ON ROUND(t.start_lat, 3) = wp.lat_r AND ROUND(t.start_lon, 3) = wp.lon_r
        LEFT JOIN osm_locs osm ON ROUND(t.start_lat, 3) = osm.lat_r AND ROUND(t.start_lon, 3) = osm.lon_r
    """

    out_path = V2_DIR / "trip_land_use.parquet"
    con.execute(f"COPY ({query}) TO '{out_path}' (FORMAT PARQUET)")

    # Verify
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path}')").fetchone()[0]
    stats = con.execute(f"""
        SELECT
            COUNT(*) as n,
            SUM(CASE WHEN pop_density IS NOT NULL THEN 1 ELSE 0 END) as n_pop,
            SUM(CASE WHEN lu_category IS NOT NULL AND lu_category != 'unmapped' THEN 1 ELSE 0 END) as n_osm,
            AVG(pop_density) as avg_pop,
            MEDIAN(pop_density) as med_pop
        FROM read_parquet('{out_path}')
    """).fetchone()

    print(f"  Saved {n:,} trips to {out_path}")
    print(f"  WorldPop coverage: {stats[1]:,}/{stats[0]:,} ({100*stats[1]/stats[0]:.1f}%)")
    print(f"  OSM landuse coverage: {stats[2]:,}/{stats[0]:,} ({100*stats[2]/stats[0]:.1f}%)")
    print(f"  Pop density: mean={stats[3]:.1f}, median={stats[4]:.1f}")
    print(f"  Time: {time.time()-t0:.1f}s")


# ============================
# FE Model Comparison
# ============================

def run_model_comparison(con: duckdb.DuckDBPyConnection) -> dict:
    """Run FE models with each land use control and compare R²."""
    print("\n" + "=" * 60)
    print("Task 7C.4: Model Comparison — Baseline vs WorldPop vs OSM")
    print("=" * 60)

    t0 = time.time()

    lu_path = str(V2_DIR / "trip_land_use.parquet").replace("\\", "/")

    # Load sample with land use features
    print(f"  Sampling {SAMPLE_SIZE:,} trips with land use controls...")
    df = con.execute(f"""
        SELECT
            t.user_id, t.mode, t.time_of_day, t.day_type,
            t.is_major_road, t.is_cycling_infra, t.distance,
            t.harsh_accel_count, t.harsh_decel_count,
            t.speed_cv, t.cruise_fraction, t.zero_speed_fraction,
            t.mean_speed,
            lu.pop_density,
            lu.lu_category
        FROM read_parquet('{TRIP_PATH}') t
        JOIN read_parquet('{lu_path}') lu ON t.route_id = lu.route_id
        USING SAMPLE {SAMPLE_SIZE} ROWS (reservoir)
    """).fetchdf()

    print(f"  Loaded {len(df):,} trips, {df['user_id'].nunique():,} users")

    # Prepare variables
    df["log_distance"] = np.log1p(df["distance"])
    df["mode_STD"] = (df["mode"] == "STD").astype(np.int8)
    df["mode_ECO"] = (df["mode"] == "ECO").astype(np.int8)
    for tod in ["morning_rush", "afternoon_rush", "evening", "night"]:
        df[f"tod_{tod}"] = (df["time_of_day"] == tod).astype(np.int8)
    df["is_weekend"] = (df["day_type"] == "weekend").astype(np.int8)
    df["is_major_road"] = df["is_major_road"].astype(np.int8)
    df["is_cycling_infra"] = df["is_cycling_infra"].astype(np.int8)

    # WorldPop: log-transform, fill NaN with median
    pop_med = df["pop_density"].median()
    df["log_pop_density"] = np.log1p(df["pop_density"].fillna(pop_med))

    # OSM landuse dummies (reference: unmapped)
    for cat in ["residential", "commercial", "industrial", "green"]:
        df[f"lu_{cat}"] = (df["lu_category"] == cat).astype(np.int8)

    # Remove singleton users
    user_counts = df["user_id"].value_counts()
    multi = user_counts[user_counts >= 2].index
    df = df[df["user_id"].isin(multi)].copy()
    print(f"  After singleton removal: {len(df):,} trips")

    # Three model specs
    base_rhs = "mode_STD + mode_ECO + tod_morning_rush + tod_afternoon_rush + tod_evening + tod_night + is_weekend + is_major_road + is_cycling_infra + log_distance"
    specs = {
        "baseline": base_rhs,
        "worldpop": base_rhs + " + log_pop_density",
        "osm_landuse": base_rhs + " + lu_residential + lu_commercial + lu_industrial + lu_green",
        "both": base_rhs + " + log_pop_density + lu_residential + lu_commercial + lu_industrial + lu_green",
    }

    outcomes = {
        "mean_speed": "Mean speed",
        "speed_cv": "Speed CV",
        "cruise_fraction": "Cruise fraction",
        "zero_speed_fraction": "Zero-speed fraction",
    }

    results = {}

    for outcome, label in outcomes.items():
        print(f"\n  --- {label} ({outcome}) ---")
        results[outcome] = {}

        for spec_name, rhs in specs.items():
            fml = f"{outcome} ~ {rhs} | user_id"
            try:
                fit = pf.feols(fml, data=df, vcov={"CRV1": "user_id"}, lean=True)
                r2 = float(fit._r2)
                r2_within = float(fit._r2_within) if hasattr(fit, '_r2_within') and fit._r2_within is not None else None

                # Extract land use coefficients
                coefs = fit.coef()
                pvals = fit.pvalue()
                lu_coefs = {}
                for v in coefs.index:
                    if "pop_density" in v or v.startswith("lu_"):
                        lu_coefs[v] = {
                            "coef": round(float(coefs[v]), 6),
                            "p": float(pvals[v]),
                        }

                # Mode coefficients
                mode_coefs = {}
                for v in ["mode_STD", "mode_ECO"]:
                    if v in coefs.index:
                        mode_coefs[v] = round(float(coefs[v]), 6)

                results[outcome][spec_name] = {
                    "r2": round(r2, 6),
                    "r2_within": round(r2_within, 6) if r2_within else None,
                    "n_obs": int(fit._N),
                    "land_use_coefs": lu_coefs,
                    "mode_coefs": mode_coefs,
                }

                lu_str = ", ".join(f"{k}={v['coef']:.4f}" for k, v in lu_coefs.items()) if lu_coefs else "—"
                print(f"    {spec_name:15s}: R²={r2:.6f}  mode_STD={mode_coefs.get('mode_STD', '?'):.4f}  LU: {lu_str}")

            except Exception as e:
                print(f"    {spec_name:15s}: ERROR — {e}")
                results[outcome][spec_name] = {"error": str(e)}

    # Also run count models (Poisson) for harsh events
    count_outcomes = {
        "harsh_accel_count": "Harsh accel",
        "harsh_decel_count": "Harsh decel",
    }

    for outcome, label in count_outcomes.items():
        print(f"\n  --- {label} ({outcome}) ---")
        results[outcome] = {}

        for spec_name, rhs in specs.items():
            fml = f"{outcome} ~ {rhs} | user_id"
            try:
                fit = pf.fepois(fml, data=df, vcov={"CRV1": "user_id"}, lean=True)
                coefs = fit.coef()
                pvals = fit.pvalue()

                lu_coefs = {}
                for v in coefs.index:
                    if "pop_density" in v or v.startswith("lu_"):
                        lu_coefs[v] = {"coef": round(float(coefs[v]), 6), "p": float(pvals[v])}

                mode_coefs = {}
                for v in ["mode_STD", "mode_ECO"]:
                    if v in coefs.index:
                        mode_coefs[v] = round(float(coefs[v]), 6)

                results[outcome][spec_name] = {
                    "n_obs": int(fit._N),
                    "land_use_coefs": lu_coefs,
                    "mode_coefs": mode_coefs,
                }

                lu_str = ", ".join(f"{k}={v['coef']:.4f}" for k, v in lu_coefs.items()) if lu_coefs else "—"
                print(f"    {spec_name:15s}: mode_STD={mode_coefs.get('mode_STD', '?'):.4f}  LU: {lu_str}")

            except Exception as e:
                print(f"    {spec_name:15s}: ERROR — {e}")
                results[outcome][spec_name] = {"error": str(e)}

    elapsed = time.time() - t0
    print(f"\n  Model comparison complete in {elapsed:.0f}s")

    return results


def select_best_approach(results: dict) -> str:
    """Compare R² improvements and select the better land use control."""
    print("\n" + "=" * 60)
    print("Model Comparison Summary")
    print("=" * 60)

    continuous_outcomes = ["mean_speed", "speed_cv", "cruise_fraction", "zero_speed_fraction"]

    wp_improvements = []
    osm_improvements = []
    both_improvements = []

    print(f"\n  {'Outcome':<22s} {'Baseline R²':>12s} {'WorldPop R²':>12s} {'OSM R²':>12s} {'Both R²':>12s}")
    print("  " + "-" * 70)

    for outcome in continuous_outcomes:
        if outcome not in results:
            continue
        r = results[outcome]
        base_r2 = r.get("baseline", {}).get("r2", 0)
        wp_r2 = r.get("worldpop", {}).get("r2", 0)
        osm_r2 = r.get("osm_landuse", {}).get("r2", 0)
        both_r2 = r.get("both", {}).get("r2", 0)

        wp_diff = wp_r2 - base_r2
        osm_diff = osm_r2 - base_r2
        both_diff = both_r2 - base_r2

        wp_improvements.append(wp_diff)
        osm_improvements.append(osm_diff)
        both_improvements.append(both_diff)

        print(f"  {outcome:<22s} {base_r2:>12.6f} {wp_r2:>12.6f} {osm_r2:>12.6f} {both_r2:>12.6f}")

    avg_wp = np.mean(wp_improvements) if wp_improvements else 0
    avg_osm = np.mean(osm_improvements) if osm_improvements else 0
    avg_both = np.mean(both_improvements) if both_improvements else 0

    print(f"\n  {'Average R² improvement':<22s} {'':>12s} {avg_wp:>+12.6f} {avg_osm:>+12.6f} {avg_both:>+12.6f}")

    # Check mode coefficient stability
    print(f"\n  Mode coefficient stability (STD vs TUB):")
    print(f"  {'Outcome':<22s} {'Baseline':>10s} {'WorldPop':>10s} {'OSM':>10s} {'Both':>10s}")
    print("  " + "-" * 62)

    for outcome in continuous_outcomes:
        if outcome not in results:
            continue
        r = results[outcome]
        base_c = r.get("baseline", {}).get("mode_coefs", {}).get("mode_STD", "?")
        wp_c = r.get("worldpop", {}).get("mode_coefs", {}).get("mode_STD", "?")
        osm_c = r.get("osm_landuse", {}).get("mode_coefs", {}).get("mode_STD", "?")
        both_c = r.get("both", {}).get("mode_coefs", {}).get("mode_STD", "?")
        print(f"  {outcome:<22s} {base_c:>10.4f} {wp_c:>10.4f} {osm_c:>10.4f} {both_c:>10.4f}")

    # Decision
    if avg_wp > avg_osm and avg_wp > 0:
        winner = "worldpop"
    elif avg_osm > avg_wp and avg_osm > 0:
        winner = "osm_landuse"
    elif avg_both > avg_wp and avg_both > avg_osm:
        winner = "both"
    else:
        winner = "worldpop"  # default to simpler approach if tie

    # If both barely improve, note that
    if max(avg_wp, avg_osm, avg_both) < 0.0001:
        print(f"\n  NOTE: All land use controls show negligible R² improvement (<0.01%)")
        print(f"  Land use may not matter much with individual FE (absorbs location effects)")
        winner_note = "negligible_improvement"
    else:
        winner_note = "meaningful_improvement"

    print(f"\n  SELECTED: {winner} (avg R² improvement: {max(avg_wp, avg_osm, avg_both):+.6f})")

    return winner


def make_comparison_figure(results: dict, winner: str) -> None:
    """Create figure comparing model specifications."""
    continuous = ["mean_speed", "speed_cv", "cruise_fraction", "zero_speed_fraction"]
    specs = ["baseline", "worldpop", "osm_landuse", "both"]
    colors = {"baseline": "#95a5a6", "worldpop": "#3498db", "osm_landuse": "#2ecc71", "both": "#e74c3c"}
    labels = {"baseline": "Baseline", "worldpop": "WorldPop", "osm_landuse": "OSM landuse", "both": "Both"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: R² comparison
    ax = axes[0]
    x = np.arange(len(continuous))
    width = 0.2
    for i, spec in enumerate(specs):
        r2_vals = []
        for outcome in continuous:
            r2 = results.get(outcome, {}).get(spec, {}).get("r2", 0)
            r2_vals.append(r2)
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, r2_vals, width, label=labels[spec],
                      color=colors[spec], alpha=0.8, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([o.replace("_", "\n") for o in continuous], fontsize=9)
    ax.set_ylabel("R²")
    ax.set_title("(a) Model R² by Specification", fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Mode STD coefficient stability
    ax = axes[1]
    for i, spec in enumerate(specs):
        coef_vals = []
        for outcome in continuous:
            c = results.get(outcome, {}).get(spec, {}).get("mode_coefs", {}).get("mode_STD", 0)
            coef_vals.append(c)
        offset = (i - 1.5) * width
        ax.bar(x + offset, coef_vals, width, label=labels[spec],
               color=colors[spec], alpha=0.8, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([o.replace("_", "\n") for o in continuous], fontsize=9)
    ax.set_ylabel("Coefficient (STD vs TUB)")
    ax.set_title("(b) Mode Effect Stability Across Specs", fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Land Use Control Comparison — Selected: {labels.get(winner, winner)}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    for fmt in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"fig_land_use_comparison.{fmt}", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved: {FIG_DIR / 'fig_land_use_comparison.pdf'}")


def main() -> None:
    print("=" * 60)
    print("Phase 7C: Land Use Controls — Two-Source Comparison")
    print("=" * 60)

    t_start = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'")
    con.execute("SET threads TO 8")

    # Step 1: Extract both land use sources
    worldpop_locs = extract_worldpop(con)
    osm_locs = extract_osm_landuse(con)

    # Step 2: Merge to trips
    if not worldpop_locs.empty or not osm_locs.empty:
        merge_land_use_to_trips(con, worldpop_locs, osm_locs)

    # Step 3: Run model comparison
    model_results = run_model_comparison(con)

    # Step 4: Select best approach
    winner = select_best_approach(model_results)

    # Step 5: Create comparison figure
    make_comparison_figure(model_results, winner)

    con.close()
    elapsed = time.time() - t_start

    # Save report
    report = {
        "task": "7C.3-7C.4",
        "description": "Land use controls: WorldPop vs OSM landuse comparison",
        "worldpop_available": not worldpop_locs.empty,
        "osm_available": not osm_locs.empty,
        "worldpop_coverage_pct": round(100 * worldpop_locs["pop_density"].notna().mean(), 1) if not worldpop_locs.empty else 0,
        "osm_coverage_pct": round(100 * (osm_locs["lu_category"] != "unmapped").mean(), 1) if not osm_locs.empty else 0,
        "model_results": model_results,
        "selected_approach": winner,
        "time_s": round(elapsed, 1),
    }

    out_path = V2_DIR / "phase7c_land_use_comparison.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"Phase 7C complete in {elapsed:.0f}s")
    print(f"  Results: {out_path}")
    print(f"  Selected approach: {winner}")
    print(f"  Figure: {FIG_DIR / 'fig_land_use_comparison.pdf'}")


if __name__ == "__main__":
    main()
