"""Slide figure: SINDy and AI Feynman side by side on the real pendulum video.

    python physical_data_experiment/extras/real_video/slide_figure.py   # after fit_physical.py --aifeynman (real and --synthetic)

Reads only the saved results/*.json records; refits nothing. Writes results/slide_real.png (16:9).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import sympy as sp                       # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import fit_physical as fp                # noqa: E402

COLORS = {"SINDy": "#2a78d6", "AI Feynman": "#eb6834"}    # same colours as the benchmark figures
GREY, INK, BG = "#52514e", "#14213d", "#fbfbf8"
SHOW = ("090g", "exp4")                                   # the test release drawn in both panels
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG})


def record(mass, source):
    name = f"{mass}_real_core.json" if source == "real" else f"{mass}_synthetic_noise{fp.TRUTH[mass][2]:g}_core.json"
    return json.loads((fp.OUT / name).read_text())


def errors(method, source):
    """Test errors on every test release, in SETUPS order, as text: '1.03 · 1.50 · blew up'."""
    errs = [e for mass in fp.SETUPS for e in record(mass, source)["chosen"][method]["test_err"].values()]
    return " · ".join("blew up" if not np.isfinite(e) else f"{e:.2f}" for e in errs)


def releases():
    """The test releases in the same order: '90 g exp3, exp4; 136 g exp2'."""
    return "; ".join(f"{int(m[:3])} g {', '.join(s['test'])}" for m, s in fp.SETUPS.items())


def expr(rec, method):
    return sp.sympify(rec["chosen"][method]["expr"], locals={"theta": fp.TH, "v": fp.V})


def describe(e):
    if e == 0:
        return "θ″ = 0"
    terms = sp.Add.make_args(e)
    if len(terms) <= 2:                                       # short enough to print (rounded, label only)
        text = str(sp.N(e, 4)).replace("theta", "θ").replace("v", "θ′").replace("*", "·").replace("-", "−")
        return f"θ″ = {text}"
    biggest = max(abs(float(t.as_coeff_Mul()[0])) for t in terms)
    return f"{len(terms)} terms, largest coefficient {biggest:,.0f}"


def main():
    mass, exp = SHOW
    rec = record(mass, "real")
    t, theta = fp.load(mass, exp)
    k, th, v, _ = fp.smooth(t, theta)
    i0 = k.start
    t, theta, th0, v0 = t[i0:], theta[i0:], th[i0], v[i0]
    lim = 1.6 * np.max(np.abs(np.degrees(theta)))
    reference = fp.simulate(expr(rec, "known form"), th0, v0, t)

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    for ax, method in zip(axes, COLORS):
        ax.plot(t, np.degrees(theta), ".", ms=6, color="#8a8985", label="measured (video)")
        ax.plot(t, np.degrees(reference), "--", lw=1.8, color=GREY, label="reference: a·sin θ + b·θ′ (form given)")
        pred = fp.simulate(expr(rec, method), th0, v0, t)
        if pred is not None:
            ax.plot(t, np.degrees(pred), lw=2.8, color=COLORS[method], label=method)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("time (s)")
        ax.set_title(method, loc="left", fontsize=24, fontweight="bold", color=INK)
        ax.text(0, -0.21, f"Test error, real video: {errors(method, 'real')}\n"
                         f"Test error, simulated video: {errors(method, 'synthetic')}\n"
                         f"Equation found: {describe(expr(rec, method))}",
                transform=ax.transAxes, va="top", fontsize=14, color=INK, linespacing=1.6)
    axes[0].set_ylabel("angle (degrees)")
    handles = [h for ax in axes for h in ax.get_legend_handles_labels()[0]]
    labels = [lab for ax in axes for lab in ax.get_legend_handles_labels()[1]]
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), frameon=False, fontsize=13, ncol=4, loc="upper left",
               bbox_to_anchor=(0.075, 0.935))
    fig.text(0.08, 0.955, f"Real pendulum video: {int(mass[:3])} g bob, release {exp} (never used in fitting)",
             fontsize=15, color=GREY)
    fig.text(0.08, 0.02, f"Test error on the releases never used in fitting ({releases()}), in that order.\n"
                         "0 = perfect, about 1 = no better than a pendulum at rest. "
                         "A line leaving the plot is a runaway prediction.\n"
                         "Simulated video: the same pipeline on recordings simulated from the reference "
                         "equation with the camera’s measured noise.",
             fontsize=12, color=GREY, linespacing=1.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.38, wspace=0.08)
    fig.savefig(fp.OUT / "slide_real.png", dpi=150)
    print(f"wrote {fp.OUT / 'slide_real.png'}")


if __name__ == "__main__":
    main()
