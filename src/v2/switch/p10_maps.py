"""Regenerate the two map figures on the full trip panel with the revised outcome name.

fig_city_map_2panel: per city, (a) Nov 2023 TUB trip share, (b) Dec - Nov change in
P(trip has a high-acceleration or high-deceleration interval at 0.5 m/s^2).
fig_harsh_heatmap_prepost: the same trip-level probability on a 2 km grid, Sep-Nov vs Dec.
City = nearest CITY_CENTERS, as in a7_frame.py. Outline: Natural Earth 10m admin-0 (KOR).
"""
import json
import sys
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_panel_local import CITY_CENTERS  # noqa: E402

ROOT = Path("/data/chois/active/SwingData/Swingdata")
EXT = ROOT / "data_parquet/v2/r2_switch/extract"
OUTDIRS = [ROOT / "figures/v2", ROOT / "overleaf_new/figures"]
KOR = json.load(open(ROOT / "data_parquet/spatial/ne/kor_admin0_10m.geojson"))
LABEL = ["Seoul", "Incheon", "Suwon", "Daejeon", "Daegu", "Busan", "Ulsan", "Gwangju",
         "Jeonju", "Cheongju", "Changwon", "Pohang", "Chuncheon", "Jeju"]
CELL = 2.0 / 111.0  # ~2 km in degrees latitude; longitude cell scaled by cos(lat)
MIN_TRIPS = 100
OFFSET = {"Seoul": (4, 6, "left"), "Incheon": (-4, -2, "right"), "Suwon": (5, -6, "left"),
          "Changwon": (-4, 5, "right"), "Busan": (5, -7, "left"), "Daegu": (-4, 4, "right")}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 10,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

con = duckdb.connect()
files = ",".join(f"'{(EXT / f'trips_2023-{m}.parquet').as_posix()}'" for m in ["09", "10", "11", "12"])
df = con.execute(f"""SELECT month_year, mode, start_lat, start_lon,
       ((acc_n05 > 0) OR (dec_n05 > 0))::INT AS any_ad
FROM read_parquet([{files}])""").df()
names = list(CITY_CENTERS)
_, idx = cKDTree(np.array([CITY_CENTERS[c] for c in names])).query(df[["start_lat", "start_lon"]].values, k=1)
df["city"] = np.array(names)[idx]
print(f"[load] {len(df):,} trips Sep-Dec", flush=True)


def outline(ax):
    for poly in KOR["features"][0]["geometry"]["coordinates"]:
        ring = np.array(poly[0])
        ax.plot(ring[:, 0], ring[:, 1], color="black", lw=0.6, zorder=1)
    ax.set_xlim(125.8, 130.1)
    ax.set_ylim(33.0, 38.7)
    ax.set_aspect(1 / np.cos(np.deg2rad(36)))
    ax.set_xlabel("Longitude")
    ax.grid(alpha=0.25, lw=0.5)


def labels(ax):
    for c in LABEL:
        lat, lon = CITY_CENTERS[c]
        ax.plot(lon, lat, "s", ms=3, mfc="white", mec="black", mew=0.6, zorder=4)
        dx, dy, ha = OFFSET.get(c, (3, 3, "left"))
        ax.annotate(c, (lon, lat), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, ha=ha, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))


def save(fig, stem):
    for d in OUTDIRS:
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUTDIRS[0] / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---- Figure 1: city level --------------------------------------------------------------
nov = df[df.month_year == "2023-11"].groupby("city").agg(n=("any_ad", "size"), tub=("mode", lambda s: (s == "TUB").mean()),
                                                         p=("any_ad", "mean"))
dec = df[df.month_year == "2023-12"].groupby("city").agg(n=("any_ad", "size"), p=("any_ad", "mean"))
cty = nov.join(dec.add_suffix("_dec"), how="outer")
cty["dp"] = cty["p_dec"] - cty["p"]
cty["lat"] = [CITY_CENTERS[c][0] for c in cty.index]
cty["lon"] = [CITY_CENTERS[c][1] for c in cty.index]
cty = cty[cty["n"].fillna(0) >= MIN_TRIPS]
size = lambda n: 6 + 260 * np.sqrt(n) / np.sqrt(cty["n"].max())  # noqa: E731
order = cty.sort_values("n", ascending=False)

fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
s0 = axs[0].scatter(order.lon, order.lat, s=size(order.n), c=order.tub, cmap="Reds", vmin=0, vmax=0.8,
                    edgecolor="black", lw=0.4, alpha=0.9, zorder=3)
both = order[order["dp"].notna() & (order["n_dec"] >= MIN_TRIPS)]
lim = float(np.nanmax(np.abs(both.dp)))
s1 = axs[1].scatter(both.lon, both.lat, s=size(both.n), c=both.dp, cmap="RdBu_r", vmin=-lim, vmax=lim,
                    edgecolor="black", lw=0.4, alpha=0.9, zorder=3)
gone = order.drop(both.index)
axs[1].scatter(gone.lon, gone.lat, s=size(gone.n), facecolor="none", edgecolor="grey", lw=0.6, zorder=3)
for ax, sc, t, cl in [(axs[0], s0, "(a) Pre-ban TUB trip share (Nov 2023)", "TUB trip share"),
                      (axs[1], s1, "(b) Change, Dec $-$ Nov 2023", "$\\Delta P$(high-acc. or high-dec. interval)")]:
    outline(ax)
    labels(ax)
    ax.set_title(t)
    fig.colorbar(sc, ax=ax, shrink=0.8, label=cl)
axs[0].set_ylabel("Latitude")
save(fig, "fig_city_map_2panel")
print(f"[fig1] cities {len(order)}, with Dec {len(both)}; corr(tub, dp) = {np.corrcoef(both.tub, both.dp)[0, 1]:+.2f}", flush=True)

# ---- Figure 6: 2 km grid -----------------------------------------------------------------
df["gy"] = np.floor(df.start_lat / CELL).astype(int)
df["gx"] = np.floor(df.start_lon / (CELL / np.cos(np.deg2rad(36)))).astype(int)
df["post"] = (df.month_year == "2023-12").astype(int)
g = df.groupby(["post", "gy", "gx"]).agg(n=("any_ad", "size"), p=("any_ad", "mean"),
                                        lat=("start_lat", "mean"), lon=("start_lon", "mean")).reset_index()
g = g[g.n >= MIN_TRIPS]
vmax = float(np.quantile(g.p, 0.99))
nmax = g.n.max()
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
for ax, post, t in [(axs[0], 0, "Pre-ban (Sep$-$Nov 2023)"), (axs[1], 1, "Post-ban (Dec 2023)")]:
    h = g[g.post == post].sort_values("n", ascending=False)
    sc = ax.scatter(h.lon, h.lat, s=3 + 120 * np.sqrt(h.n / nmax), c=h.p, cmap="YlOrRd", vmin=0, vmax=vmax,
                    edgecolor="none", alpha=0.85, zorder=3)
    outline(ax)
    labels(ax)
    ax.set_title(t)
    print(f"[fig6] post={post}: cells {len(h)}, trip-weighted P = {np.average(h.p, weights=h.n):.3f}", flush=True)
axs[0].set_ylabel("Latitude")
fig.colorbar(sc, ax=axs, shrink=0.8, label="$P$(high-acc. or high-dec. interval on trip)")
save(fig, "fig_harsh_heatmap_prepost")
