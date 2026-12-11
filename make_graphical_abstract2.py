"""Graphical abstract, revision 3 (drawn at 2656 x 1062 px)."""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans"})
N = json.load(open("outputs/numbers3.json"))
fig = plt.figure(figsize=(13.28, 5.31), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 13.28); ax.set_ylim(0, 5.31); ax.axis("off")
def box(x, y, w, h, title, lines, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=col, ec="#444", lw=1.2))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=13, fontweight="bold")
    for i, t in enumerate(lines):
        cont = t.startswith("  ")
        ax.text(x + (0.42 if cont else 0.18), y + h - 0.85 - i * 0.39, t.strip() if cont else "• " + t, ha="left", va="center", fontsize=10.5)
ax.text(6.64, 5.0, "When do Google Trends features improve e-commerce demand forecasts?", ha="center", fontsize=15, fontweight="bold")
box(0.2, 0.55, 3.75, 4.0, "Test design", ["Inputs dated to complete weeks/months", "Simulator with known link β,", "  driven by weekly Google Trends", "3 negative controls, incl. a", "  placebo with no future values", "9 mechanisms, 10 histories,", "  measured + assumed noise", "Real check: Olist, Brazil"], "#dbe9f6")
ax.add_patch(FancyArrowPatch((3.98, 2.55), (4.38, 2.55), arrowstyle="-|>", mutation_scale=22, lw=2, color="#333"))
ax.add_patch(FancyBboxPatch((4.45, 0.55), 4.55, 4.0, boxstyle="round,pad=0.04", fc="#e3f1df", ec="#444", lw=1.2))
ax.text(6.72, 4.23, "Gain from search vs. link strength", ha="center", fontsize=12.5, fontweight="bold")
sub = fig.add_axes([0.385, 0.2, 0.28, 0.52])
b = [r["beta"] for r in N["beta"]]
for pair, col, lab in (("Ridge_B-Ridge_A", "#e08214", "Ridge regression"), ("XGB_B-XGB_A", "#2166ac", "XGBoost")):
    m = [-r[pair + ":mean"] for r in N["beta"]]
    lo = [-r[pair + ":ci_hi"] for r in N["beta"]]; hi = [-r[pair + ":ci_lo"] for r in N["beta"]]
    sub.errorbar(b, m, yerr=[np.array(m) - lo, np.array(hi) - m], marker="o", color=col, capsize=3, label=lab)
sub.axhspan(-0.5, 0.5, color="#dddddd", zorder=0); sub.axhline(0, color="k", lw=0.8)
sub.set_xlabel("Search–demand link β", fontsize=9); sub.set_ylabel("MAPE reduction (points)", fontsize=9)
sub.tick_params(labelsize=8); sub.legend(fontsize=7.5, frameon=False, loc="upper left")
ax.add_patch(FancyArrowPatch((9.03, 2.55), (9.43, 2.55), arrowstyle="-|>", mutation_scale=22, lw=2, color="#333"))
pw = [r for r in N["power"] if r["learner"] == "Ridge" and abs(r["beta"] - 0.2) < 1e-9 and r["T"] == 52][0]["power"]
box(9.5, 0.55, 3.6, 4.0, "Findings", ["No effect: both learners", "  equivalent to zero", "Monthly instead of weekly", "  search: most gain lost", "Year-shifted placebo can", "  mislead; synthetic does not", "Olist: insufficient evidence"], "#fdf0d5")
ax.text(6.64, 0.17, "Grey band: ±0.5 MAPE points, the smallest gain of practical interest.", ha="center", fontsize=9.5, style="italic")
fig.savefig("figures/Graphical_Abstract.png", dpi=200, facecolor="white")
