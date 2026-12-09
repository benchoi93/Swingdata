"""Event-study figure on the full panel (p2_full.json P1_es): month x dose coefficients, Nov 2023 = reference."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
ES = json.loads((ROOT / "data_parquet/v2/r2_switch/p2_full.json").read_text())["P1_es"]["event"]
LAB = ["Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, (y, title) in zip(axes, [("any_acc", "High acceleration (trip indicator)"), ("any_dec", "High deceleration (trip indicator)")]):
    for m in range(11):
        if m == 9:
            ax.plot(m, 0, "o", color="#2ca02c", ms=7)
            continue
        e = ES[y][str(m)]
        col = "#d62728" if m == 10 else "#555555"
        ax.errorbar(m, e["b"], yerr=[[e["b"] - e["lo"]], [e["hi"] - e["b"]]], fmt="o", color=col, ms=6, capsize=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(9.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(range(11), LAB)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Month (2023)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"Coefficient on TUB$^{\mathrm{Nov}}_c \times$ month")
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(ROOT / f"figures/v2/fig_event_study_full.{ext}", dpi=300)
print("saved")
