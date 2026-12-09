"""Forest figure on the full panel: Phase I forecast (p1_fit full) vs Phase II subgroup estimates (p2_full P1/P6).
Writes figures/v2/fig_forest_subgroups_full.{pdf,png}; copy into overleaf_new/figures once approved."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
W = ROOT / "data_parquet/v2/r2_switch"
P1 = json.loads((W / "p1_full/fit_full.json").read_text())
P2 = json.loads((W / "p2_full.json").read_text())
ROWS = ["Aggregate", "Experience: high", "Experience: low", "Night-freq: high", "Night-freq: low",
        "Same-route: high", "Same-route: low"]


def get(y, row):
    q = P1[f"all|{y}"]["pred"]["all" if row == "Aggregate" else row.replace(": ", "_")]
    e = P2["P1_main"][y] if row == "Aggregate" else P2["P6"][row][y]
    return (q["delta_pp"], *q["ci95_pp"]), (100 * e["avg_city"], 100 * e["avg_lo"], 100 * e["avg_hi"])


plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (y, title) in zip(axes, [("any_acc", "High acceleration"), ("any_dec", "High deceleration")]):
    for i, row in enumerate(ROWS):
        yy = len(ROWS) - 1 - i
        (q, qlo, qhi), (e, lo, hi) = get(y, row)
        ax.errorbar(e, yy - 0.12, xerr=[[e - lo], [hi - e]], fmt="o", color="#1f6f9f", ms=7, capsize=3, lw=1.2)
        ax.errorbar(q, yy + 0.12, xerr=[[q - qlo], [qhi - q]], fmt="D", color="#444444", ms=6, capsize=2, lw=0.8)
        ax.text(2.6, yy, f"pred {q:+.2f} | obs {e:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.axhline(len(ROWS) - 1.5, color="grey", lw=0.6, ls=":")
    ax.set_yticks(range(len(ROWS)), ROWS[::-1])
    ax.set_xlim(-12, 13)
    ax.set_xlabel("Change in trip-level probability (pp)")
    ax.set_title(title, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
h1 = plt.Line2D([], [], marker="D", color="#444444", label="Phase I forecast, all pre-ban trips (95% Krinsky-Robb)")
h2 = plt.Line2D([], [], marker="o", color="#1f6f9f", label="Phase II estimate (95% CI, city-clustered)")
fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=True, fontsize=9)
fig.subplots_adjust(left=0.1, right=0.98, wspace=0.42, bottom=0.22, top=0.92)
for ext in ["pdf", "png"]:
    fig.savefig(ROOT / f"figures/v2/fig_forest_subgroups_full.{ext}", dpi=300)
print("saved")
