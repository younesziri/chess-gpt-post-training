"""Engine score vs score against the base model, for every evaluated model.

Run: python results/plot_tradeoff.py   (writes results/tradeoff.png)
"""
import math
import matplotlib.pyplot as plt

def score_se(levels):
    """Mean score over levels and its standard error; levels = [(W, D, L), ...]."""
    means, var = [], 0.0
    for w, d, l in levels:
        n = w + d + l
        m = (w + 0.5 * d) / n
        v = (w + 0.25 * d) / n - m * m
        means.append(m); var += v / n
    return sum(means) / len(means), math.sqrt(var) / len(levels)

def h2h_se(w, d, l):
    n = w + d + l
    m = (w + 0.5 * d) / n
    return m, math.sqrt(((w + 0.25 * d) / n - m * m) / n)

# (label, family, engine W/D/L per level 1-3, games per level, head-to-head W/D/L vs base)
models = [
    ("base model", "Base", [(2, 23, 75), (0, 16, 84), (0, 10, 90)], 100, None),
    ("distillation (lr 1e-4)", "Distillation from Stockfish", [(0, 12, 28), (0, 7, 33), (0, 3, 37)], 40, (6, 81, 13)),
    ("GRPO, depth 6, 400 steps", "GRPO (from distillation)", [(0, 32, 68), (0, 21, 79), (0, 11, 89)], 100, (8, 130, 22)),
    ("GRPO, β 0.2", "GRPO (from distillation)", [(1, 9, 30), (0, 10, 30), (0, 4, 36)], 40, (2, 89, 9)),
    ("GRPO, depth 8, 400 steps", "GRPO (from distillation)", [(0, 35, 65), (1, 22, 77), (0, 8, 92)], 100, (3, 87, 10)),
    ("GRPO, depth 8, 600 steps (final)", "GRPO (from distillation)", [(0, 49, 51), (1, 31, 68), (0, 15, 85)], 100, (1, 81, 18)),
    ("course script", "Course script, engine as teacher", [(1, 13, 26), (0, 7, 33), (1, 3, 36)], 40, (4, 76, 20)),
    ("course script + GRPO", "Course script, engine as teacher", [(0, 17, 23), (0, 10, 30), (0, 3, 37)], 40, (0, 73, 27)),
    ("averaged with base, 0.7", "Weight averaging with base", [(0, 15, 25), (0, 7, 33), (0, 0, 40)], 40, (6, 77, 17)),
    ("averaged with base, 0.5", "Weight averaging with base", [(0, 14, 26), (0, 5, 35), (0, 1, 39)], 40, (3, 87, 10)),
]
colors = {  # fixed categorical order (validated palette), base in neutral gray
    "Base": "#7a7a7a",
    "Distillation from Stockfish": "#257de0",
    "GRPO (from distillation)": "#f47230",
    "Course script, engine as teacher": "#00b894",
    "Weight averaging with base": "#f2a600",
}
offsets = {  # label placement in points: (dx, dy, horizontal alignment)
    "base model": (0, 12, "center"),
    "distillation (lr 1e-4)": (2, 15, "left"),
    "GRPO, β 0.2": (-6, -13, "right"),
    "GRPO, depth 6, 400 steps": (10, -11, "left"),
    "GRPO, depth 8, 400 steps": (10, 7, "left"),
    "GRPO, depth 8, 600 steps (final)": (0, -17, "center"),
    "course script": (10, 8, "left"),
    "course script + GRPO": (10, -9, "left"),
    "averaged with base, 0.7": (-10, -10, "right"),
    "averaged with base, 0.5": (-8, -12, "right"),
}

ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                     "xtick.color": ink2, "ytick.color": ink2})
fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=200)
ax.grid(True, color=grid, linewidth=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax.axhline(0.5, color=ink2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
ax.text(0.172, 0.503, "as strong as base", color=ink2, fontsize=8.5, ha="right", va="bottom")

seen = set()
for label, fam, levels, n, h in models:
    x, xe = score_se(levels)
    y, ye = (0.5, 0.0) if h is None else h2h_se(*h)
    c = colors[fam]
    filled = n == 100
    ax.errorbar(x, y, xerr=xe, yerr=ye or None, fmt="none", ecolor=c, alpha=0.35,
                elinewidth=1.2, capsize=0, zorder=2)
    ax.scatter(x, y, s=70, marker="o", facecolor=c if filled else "white", edgecolor=c,
               linewidth=2, zorder=3, label=fam if fam not in seen else None)
    ax.scatter(x, y, s=150, marker="o", facecolor="none", edgecolor="white", linewidth=2, zorder=2.5)
    seen.add(fam)
    dx, dy, ha = offsets[label]
    ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=ink,
                ha=ha, va="center", zorder=4,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

ax.set_xlabel("Score against the engine (mean of levels 1–3)")
ax.set_ylabel("Score against the base model, head to head")
ax.set_xlim(0.055, 0.185); ax.set_ylim(0.33, 0.53)
ax.set_title("Gains against the engine cost strength against the base model",
             loc="left", fontsize=12, color=ink, fontweight="bold", pad=22)
ax.text(0, 1.015, "Filled: 300-game engine evaluation (seed 1). Hollow: 120 games (seed 0). "
        "Bars: ±1 standard error. Head to head: 100–160 games.",
        transform=ax.transAxes, fontsize=8, color=ink2, va="bottom")
leg = ax.legend(loc="lower left", fontsize=8.5, frameon=False, handletextpad=0.4)
fig.tight_layout()
fig.savefig("results/tradeoff.png", facecolor="white")
print("saved results/tradeoff.png")
