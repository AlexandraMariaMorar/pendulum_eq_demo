"""Comparison plots for the simulated benchmark, read from results/summary.csv.

    python -m pendulum_lab.plots    # writes results/figures/*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pendulum_lab import data
from pendulum_lab.expressions import complexity, parse



OUT = Path("results/figures")
COLORS = {"sindy": "#2a78d6", "aifeynman": "#eb6834"}    # colourblind-safe pair
NAMES = {"sindy": "SINDy", "aifeynman": "AI Feynman"}
GREY = "#52514e"
# change one factor at a time; c00 (N = 1200, no noise) is in both panels
PANELS = [(["c00", "c01", "c02", "c03"], "noise", "Noise on acceleration (N = 1200)"),
          (["c04", "c05", "c06", "c00"], "n", "Training samples N (no noise)")]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def tick_labels(df, conds, by):
    rows = [df[df.condition == c].iloc[0] for c in conds]
    return [f"{r.noise * 100:g}%" if by == "noise" else str(r.n) for r in rows]


def recovery(df):
    """One marker per run: did it find the exact equation, and if not, how did it miss?"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, (conds, by, title) in zip(axes, PANELS):
        for row, m in enumerate(["aifeynman", "sindy"]):
            for i, c in enumerate(conds):
                runs = df[(df.condition == c) & (df.method == m)].sort_values("seed")
                for j, r in enumerate(runs.itertuples()):
                    x = i + (j - 1) * 0.22
                    if r.recovered:
                        ax.scatter(x, row, s=90, color=COLORS[m])
                    elif r.structure == "established":
                        ax.scatter(x, row, s=90, facecolor="none", edgecolor=COLORS[m], linewidth=2)
                    else:
                        ax.scatter(x, row, s=70, marker="x", color=COLORS[m], linewidth=2)
        ax.set_xticks(range(len(conds)), tick_labels(df, conds, by))
        ax.set_yticks([0, 1], [NAMES["aifeynman"], NAMES["sindy"]])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.set_title(title, loc="left", fontsize=11)
    marks = [Line2D([], [], ls="", marker="o", color=GREY, markersize=9,
                    label="recovered: right terms, a and b within 5%"),
             Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=GREY,
                    markeredgewidth=2, markersize=9, label="right terms, a or b off by more than 5%"),
             Line2D([], [], ls="", marker="x", color=GREY, markeredgewidth=2, markersize=8,
                    label="different terms (extra or missing)")]
    fig.legend(handles=marks, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "recovery.png", dpi=160)
    plt.close(fig)

def seed_dots(ax, df, conds, column):
    """One dot per run: methods side by side, the 3 seeds next to each other."""
    for k, m in enumerate(["sindy", "aifeynman"]):
        for i, c in enumerate(conds):
            runs = df[(df.condition == c) & (df.method == m)]
            x = i + (k - 0.5) * 0.3 + (runs.seed - 102) * 0.06
            ax.scatter(x, runs[column], s=40, color=COLORS[m], edgecolor="#fcfcfb",
                       zorder=3, label=NAMES[m] if i == 0 else None)

def swing_error(df):
    """Dots: swing (angle) error of every run; the shaded band is a failed run."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (conds, by, title) in zip(axes, PANELS):
        ax.axhspan(0.05, 0.075, color="#f0efec", zorder=0)
        ax.axhline(0.05, color=GREY, lw=1, ls="--")
        seed_dots(ax, df, conds, "mean_angle_error")
        ax.set_xticks(range(len(conds)), tick_labels(df, conds, by))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, 0.075)
    axes[0].text(-0.3, 0.068, "fails: error above 0.05", fontsize=8, color=GREY)
    axes[0].set_ylabel("error of the predicted swing\n(relative, 0 = perfect)")
    axes[1].legend(frameon=False, loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "swing_error.png", dpi=160)
    plt.close(fig)

def fit_time(df, budget):
    """Dots: fit time of every run, log scale, with the fit budget from the config."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labels = []
    for k, m in enumerate(["sindy", "aifeynman"]):
        t = df[df.method == m].fit_time
        x = k + np.random.default_rng(0).uniform(-0.12, 0.12, len(t))
        ax.scatter(x, t, s=30, color=COLORS[m], edgecolor="#fcfcfb", zorder=3)
        med = t.median()
        labels.append(f"{NAMES[m]}\nmedian " + (f"{med:.3f} s" if med < 60 else f"{med / 60:.0f} min"))
    ax.axhline(budget, color=GREY, lw=1, ls="--")
    ax.text(1.75, budget * 1.3, f"time budget {budget / 3600:g} h", ha="right", fontsize=8, color=GREY)
    ax.set_yscale("log")
    ax.set_yticks([0.01, 1, 60, 3600], ["0.01 s", "1 s", "1 min", "1 h"])
    ax.minorticks_off()
    ax.set_ylim(0.003, budget * 4)

    ax.set_xlim(-0.5, 1.8)
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel("fit time per run\n(log scale)")
    fig.tight_layout()
    fig.savefig(OUT / "fit_time.png", dpi=160)
    plt.close(fig)

def acceleration_error(df):
    """Dots: how well each chosen equation predicts acceleration on the clean test states."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (conds, by, title) in zip(axes, PANELS):
        seed_dots(ax, df, conds, "acceleration_error")
        ax.set_xticks(range(len(conds)), tick_labels(df, conds, by))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("acceleration error\n(relative, 0 = perfect)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "acceleration_error.png", dpi=160)
    plt.close(fig)


def equation_size(df, true_size):
    """Dots: size of every chosen equation, side by side when equal."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for k, m in enumerate(["sindy", "aifeynman"]):
        for size, n in df[df.method == m].complexity.value_counts().items():
            x = k + (np.arange(n) - (n - 1) / 2) * 0.04
            ax.scatter(x, np.full(n, size), s=30, color=COLORS[m], edgecolor="#fcfcfb", zorder=3)
    ax.axhline(true_size, color=GREY, lw=1, ls="--", zorder=0)
    ax.text(1.75, true_size - 0.2, f"true equation: {true_size}", ha="right", va="top", fontsize=8, color=GREY)
    ax.set_xticks([0, 1], [NAMES["sindy"], NAMES["aifeynman"]])
    ax.set_xlim(-0.6, 1.8)
    ax.set_ylim(0, df.complexity.max() + 1)
    ax.set_ylabel("operations in the\nchosen equation")
    fig.tight_layout()
    fig.savefig(OUT / "complexity.png", dpi=160)
    plt.close(fig)


def main():
    df = pd.read_csv("results/summary.csv")
    cfg = data.load_config("configs/experiment.yaml")
    budget = cfg["budgets_seconds"]["fit"]
    true = cfg["evaluation"]["true_coefficients"]
    true_size = complexity(parse(f"-{true['a']}*sin(theta) - {true['b']}*v"))
    OUT.mkdir(parents=True, exist_ok=True)
    recovery(df)
    swing_error(df)
    fit_time(df, budget)
    acceleration_error(df)
    equation_size(df, true_size)
    print(f"wrote 5 figures to {OUT}/")



if __name__ == "__main__":
    main()
