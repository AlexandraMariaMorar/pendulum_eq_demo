"""Comparison plots for the simulated benchmark, read from results/summary.csv.

    python -m pendulum_lab.plots    # writes results/figures/*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import sympy as sp
from pendulum_lab import data
from pendulum_lab.contracts import check_test
from pendulum_lab.evaluate import rollout
from pendulum_lab.expressions import THETA, V, complexity, parse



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


def mark(ax, x, y, run, color, size=90):
    """Marker shape = what the run found: filled = exact law, ring = right terms but a or b
    off by more than 5%, x = different terms."""
    if run.recovered:
        ax.scatter(x, y, s=size, color=color, zorder=3)
    elif run.structure == "established":
        ax.scatter(x, y, s=size, facecolor="none", edgecolor=color, linewidth=2, zorder=3)
    else:
        ax.scatter(x, y, s=size * 0.78, marker="x", color=color, linewidth=2, zorder=3)


def outcome_legend(markersize=9):
    """Legend entries for the three marker shapes, in grey because they mean the same for both methods."""
    return [Line2D([], [], ls="", marker="o", color=GREY, markersize=markersize,
                   label="recovered: right terms, a and b within 5%"),
            Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=GREY,
                   markeredgewidth=2, markersize=markersize, label="right terms, a or b off by more than 5%"),
            Line2D([], [], ls="", marker="x", color=GREY, markeredgewidth=2, markersize=markersize - 1,
                   label="different terms (extra or missing)")]


def recovery(df):
    """One marker per run: did it find the exact equation, and if not, how did it miss?"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, (conds, by, title) in zip(axes, PANELS):
        for row, m in enumerate(["aifeynman", "sindy"]):
            for i, c in enumerate(conds):
                runs = df[(df.condition == c) & (df.method == m)].sort_values("seed")
                for j, r in enumerate(runs.itertuples()):
                    mark(ax, i + (j - 1) * 0.22, row, r, COLORS[m])
        ax.set_xticks(range(len(conds)), tick_labels(df, conds, by))
        ax.set_yticks([0, 1], [NAMES["aifeynman"], NAMES["sindy"]])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.set_title(title, loc="left", fontsize=11)
    fig.legend(handles=outcome_legend(), loc="lower center", ncol=3, frameon=False, fontsize=9)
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


def slide_simulated(df, true, threshold):
    """Slide figure (16:9): SINDy and AI Feynman side by side.
    Height = swing error of each run, marker shape = what equation it found."""
    with plt.rc_context({"font.size": 15}):
        fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5), sharey=True)
        for col, m in enumerate(["sindy", "aifeynman"]):
            runs_m = df[df.method == m]
            for row, (conds, by, title) in enumerate(PANELS):
                ax = axes[row, col]
                ax.axhspan(threshold, 1.5 * threshold, color="#f0efec", zorder=0)
                ax.axhline(threshold, color=GREY, lw=1, ls="--")
                for i, c in enumerate(conds):
                    runs = runs_m[runs_m.condition == c].sort_values("seed")
                    for j, r in enumerate(runs.itertuples()):
                        mark(ax, i + (j - 1) * 0.18, r.mean_angle_error, r, COLORS[m], size=110)
                ax.set_xticks(range(len(conds)), tick_labels(df, conds, by))
                ax.set_xlim(-0.5, len(conds) - 0.5)
                ax.set_ylim(-0.004, 1.5 * threshold)          # a little below 0 so markers at 0 show whole
                ax.set_xlabel(title, fontsize=13, color=GREY)
            med = runs_m.fit_time.median()
            time = f"{med:.3f} s" if med < 60 else f"{med / 60:.0f} min"
            axes[0, col].set_title(NAMES[m], loc="left", fontsize=24, fontweight="bold", pad=36)
            axes[0, col].text(0, 1.05, f"exact law {int(runs_m.recovered.sum())}/{len(runs_m)}  ·  "
                                       f"good swings {int(runs_m.success.sum())}/{len(runs_m)}  ·  "
                                       f"fit {time}",
                              transform=axes[0, col].transAxes, fontsize=14)
        for ax in axes[:, 0]:
            ax.set_ylabel("swing error")
        fail = Patch(facecolor="#f0efec", edgecolor=GREY, linestyle="--", label=f"fails: swing error above {threshold:g}")
        fig.legend(handles=outcome_legend(11) + [fail], loc="upper left", bbox_to_anchor=(0.075, 0.995),
                   ncol=2, frameon=False, fontsize=12)
        fig.text(0.08, 0.015, f"Simulated swings of θ″ = −{true['a']:g} sin θ − {true['b']:g} θ′ with Gaussian "
                              "noise on the acceleration. One marker per run, 3 seeds per setting.\n"
                              "Swing error: predicted vs true swing from 4 starting positions never used "
                              "in training (0 = perfect).", fontsize=12, color=GREY, linespacing=1.5)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.16, hspace=0.42, wspace=0.1)
        fig.savefig(OUT / "slide_simulated.png", dpi=150)
        plt.close(fig)


def pretty(expression):
    """The chosen equation rounded for a label, e.g. 'θ″ = −4 sin θ − 0.2 θ′ + 0.000225'.
    Labels only: every computation uses the unrounded expression."""
    names = {sp.sin(THETA): "sin θ", V: "θ′", sp.Integer(1): ""}
    terms = [t.as_coeff_Mul() for t in sp.Add.make_args(sp.expand(sp.N(parse(expression))))]
    terms.sort(key=lambda cr: list(names).index(cr[1]) if cr[1] in names else 9)
    text = ""
    for i, (c, rest) in enumerate(terms):
        name = names.get(rest, str(rest).replace("theta", "θ").replace("v", "θ′").replace("**", "^").replace("*", "·"))
        piece = f"{abs(float(c)):.3g} {name}".strip()
        text += ("−" if c < 0 else "") + piece if i == 0 else f" {'−' if c < 0 else '+'} {piece}"
    return "θ″ = " + text


def slide_swings(df, cfg, seed=101, start=0):
    """Slide figure (16:9): true vs predicted swing, SINDy and AI Feynman side by side, same seed,
    from one test starting position never used in training; no noise and the highest noise."""
    t, X, _ = check_test("data/benchmark/test.npz")
    truth = X[start]
    settings = [("c00", "no noise"), ("c03", "5% noise")]
    with plt.rc_context({"font.size": 15}):
        fig, axes = plt.subplots(2, 2, figsize=(13.33, 7.5), sharex=True, sharey=True)
        for col, m in enumerate(["sindy", "aifeynman"]):
            for row, (c, label) in enumerate(settings):
                ax = axes[row, col]
                run = df[(df.condition == c) & (df.method == m) & (df.seed == seed)].iloc[0]
                states, _ = rollout(parse(run.expression), truth[0], t, cfg)
                ax.plot(t, np.degrees(truth[:, 0]), color=GREY, lw=7, alpha=0.3, label="true swing")
                if states is not None:
                    ax.plot(t, np.degrees(states[:, 0]), color=COLORS[m], lw=2.2, label=f"{NAMES[m]} prediction")
                ax.set_title(f"{label}:  {pretty(run.expression)}", loc="left", fontsize=13)
                ax.text(0.99, 0.05, f"error on this swing {getattr(run, f'angle_error_{start + 1}'):.4f}",
                        transform=ax.transAxes, ha="right", fontsize=13, color=GREY)
            axes[0, col].text(0, 1.22, NAMES[m], transform=axes[0, col].transAxes,
                              fontsize=24, fontweight="bold")
        for ax in axes[:, 0]:
            ax.set_ylabel("angle (degrees)")
        for ax in axes[1]:
            ax.set_xlabel("time")
        handles = [Line2D([], [], color=GREY, lw=7, alpha=0.3, label="true swing")] + \
                  [Line2D([], [], color=COLORS[m], lw=2.2, label=f"{NAMES[m]} prediction") for m in COLORS]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.995), ncol=3,
                   frameon=False, fontsize=13)
        start_text = f"θ = {truth[0, 0]:g} rad, θ′ = {truth[0, 1]:g}".replace("-", "−")
        fig.text(0.08, 0.015, f"Seed {seed} for both methods; swing started at {start_text}, a start never "
                              "used in training. Equations rounded for display only.", fontsize=12, color=GREY)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.12, hspace=0.38, wspace=0.08)
        fig.savefig(OUT / "slide_simulated_swings.png", dpi=150)
        plt.close(fig)


def swings(df, cfg):
    """One figure per condition and seed, in the style of slide_simulated_swings.png: SINDy and
    AI Feynman side by side, one row per test start (never used in training), true swing in grey."""
    t, X, _ = check_test("data/benchmark/test.npz")
    (OUT / "swings").mkdir(exist_ok=True)
    with plt.rc_context({"font.size": 15}):
        for (condition, seed), runs in df.groupby(["condition", "seed"]):
            fig, axes = plt.subplots(len(X), 2, figsize=(13.33, 3.2 * len(X)), sharex=True, sharey="row")
            for col, m in enumerate(["sindy", "aifeynman"]):
                run = runs[runs.method == m].iloc[0]
                for k, ax in enumerate(axes[:, col]):
                    states, _ = rollout(parse(run.expression), X[k, 0], t, cfg)
                    ax.plot(t, np.degrees(X[k, :, 0]), color=GREY, lw=7, alpha=0.3)
                    if states is not None:
                        ax.plot(t, np.degrees(states[:, 0]), color=COLORS[m], lw=2.2)
                    ax.text(0.99, 0.05, f"error on this swing {getattr(run, f'angle_error_{k + 1}'):.4f}",
                            transform=ax.transAxes, ha="right", fontsize=13, color=GREY)
                axes[0, col].set_title(pretty(run.expression), loc="left", fontsize=13)
                axes[0, col].text(0, 1.3, NAMES[m], transform=axes[0, col].transAxes,
                                  fontsize=24, fontweight="bold")
            for k, ax in enumerate(axes[:, 0]):
                ax.set_ylabel(f"start {k + 1}\nangle (deg)")
            for ax in axes[-1]:
                ax.set_xlabel("time")
            handles = [Line2D([], [], color=GREY, lw=7, alpha=0.3, label="true swing")] + \
                      [Line2D([], [], color=COLORS[m], lw=2.2, label=f"{NAMES[m]} prediction") for m in COLORS]
            fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.995), ncol=3,
                       frameon=False, fontsize=13)
            r = runs.iloc[0]
            fig.text(0.08, 0.01, f"{condition} (N = {r.n}, noise {r.noise * 100:g}%), seed {seed} for both methods. "
                                 "Each row starts from a position never used in training. "
                                 "Equations rounded for display only.", fontsize=12, color=GREY)
            fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.07, hspace=0.25, wspace=0.08)
            fig.savefig(OUT / "swings" / f"{condition}_seed{seed}.png", dpi=150)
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
    slide_simulated(df, true, cfg["evaluation"]["success_angle_error"])
    slide_swings(df, cfg)
    swings(df, cfg)
    print(f"wrote 7 figures and {df.groupby(['condition', 'seed']).ngroups} swing figures to {OUT}/")



if __name__ == "__main__":
    main()
