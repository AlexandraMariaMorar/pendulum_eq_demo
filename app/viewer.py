"""Saved-results viewer (Person B). Performs no fitting and imports no fitting engine.

    python -m streamlit run app/viewer.py        (from the repository root)

Shows Person A's 42 benchmark runs (7 scenarios x 3 seeds x 2 methods):
    results/summary.csv                        one row per run, written by pendulum_lab.summary
    results/benchmark/<run_id>/evaluation.json the saved score of that run's selected equation
    data/benchmark/test.npz                    the 4 hidden test swings (the reference)

The swings are drawn by re-simulating each run's saved, selected equation from the
test starting states with A's own evaluate.rollout, the function that produced the
saved scores. The viewer re-computes each angle error and compares it with the
saved one, so a mismatch (wrong run, stale file) is shown instead of hidden.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pendulum_lab import data  # noqa: E402
from pendulum_lab.evaluate import rms, rollout  # noqa: E402
from pendulum_lab.expressions import parse  # noqa: E402

CONFIG = ROOT / "configs" / "experiment.yaml"
SUMMARY = ROOT / "results" / "summary.csv"
RUNS = ROOT / "results" / "benchmark"
TEST = ROOT / "data" / "benchmark" / "test.npz"

METHODS = ("sindy", "aifeynman")
NAMES = {"sindy": "SINDy", "aifeynman": "AI Feynman"}
COLORS = {"reference": "#0b0b0b", "sindy": "#2a78d6", "aifeynman": "#eb6834"}
CONDITIONS = {"c00": "clean, N = 1200", "c01": "noise r = 0.005", "c02": "noise r = 0.02",
              "c03": "noise r = 0.05", "c04": "N = 120", "c05": "N = 300", "c06": "N = 600"}
FRAME_STEP = 2            # draw every 2nd saved state: 251 frames, 0.04 tau apart
MATCH_TOL = 1e-6          # recomputed vs saved angle error, relative ...
MATCH_FLOOR = 1e-9        # ... with an absolute floor: exact fits score ~1e-15, pure round-off


@st.cache_data
def load_summary(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_test(path: str):
    with np.load(path) as z:
        return z["time"], z["X"]


@st.cache_data
def load_config(path: str) -> dict:
    return data.load_config(path)


@st.cache_data
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_data
def swing(expression: str, k: int):
    """Re-simulate one run's selected equation from test start k. Returns (X, n_valid, status)."""
    t, X_ref = load_test(str(TEST))
    states, message = rollout(parse(expression), X_ref[k, 0], t, load_config(str(CONFIG)))
    if states is None:
        return np.full_like(X_ref[k], np.nan), 0, message or "rollout failed"
    return states, len(t), "ok"


def find_run(df: pd.DataFrame, cid: str, seed: int, method: str) -> pd.Series:
    """The one summary row for this menu choice; stops loudly if it is missing or doubled."""
    rows = df[(df["condition"] == cid) & (df["seed"] == seed) & (df["method"] == method)]
    if len(rows) != 1:
        st.error(f"Expected 1 row for {cid} / seed {seed} / {method}, found {len(rows)}.")
        st.stop()
    r = rows.iloc[0]
    expected = f"{cid}_{method}_seed{seed}"
    if r["run_id"] != expected:
        st.error(f"Row run_id {r['run_id']} does not match the menu choice {expected}.")
        st.stop()
    return r


def label_expr(expr: str) -> str:
    """Rounded copy for display only; the full string stays in the record."""
    try:
        e = sp.sympify(expr)
        return str(e.xreplace({n: sp.Float(n, 4) for n in e.atoms(sp.Float)}))
    except Exception:
        return expr


def pendulum_figure(time, panels):
    """One figure, three pendulums side by side on the same clock."""
    offsets = [-2.6, 0.0, 2.6]
    idx = np.arange(0, len(time), FRAME_STEP)

    def traces(j):
        out = []
        for (name, color, X, n_valid, _), dx in zip(panels, offsets):
            if j < n_valid:
                th = X[j, 0]
                x, y = dx + np.sin(th), -np.cos(th)
                out.append(go.Scatter(x=[dx, x], y=[0, y], mode="lines+markers",
                                      line=dict(color=color, width=3),
                                      marker=dict(size=[6, 18], color=color),
                                      showlegend=False, hoverinfo="skip"))
            else:   # failed rollout: only the pivot is drawn
                out.append(go.Scatter(x=[dx], y=[0], mode="markers",
                                      marker=dict(size=6, color=color),
                                      showlegend=False, hoverinfo="skip"))
        return out

    fig = go.Figure(data=traces(0),
                    frames=[go.Frame(data=traces(j), name=str(j)) for j in idx])
    for (name, color, _, n_valid, status), dx in zip(panels, offsets):
        txt = name if status == "ok" else f"{name}<br><b>stopped: {status}</b>"
        fig.add_annotation(x=dx, y=1.35, text=txt, showarrow=False,
                           font=dict(color=color, size=12))
    fig.update_layout(
        xaxis=dict(range=[-4, 4], visible=False, fixedrange=True),
        yaxis=dict(range=[-1.3, 1.6], visible=False, scaleanchor="x", fixedrange=True),
        height=360, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
        updatemenus=[dict(type="buttons", x=0, y=-0.05, xanchor="left", buttons=[
            dict(label="Play", method="animate",
                 args=[None, dict(frame=dict(duration=40, redraw=False),
                                  transition=dict(duration=0), fromcurrent=True)]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(x=0.12, len=0.88, y=-0.02, currentvalue=dict(prefix="τ = "),
                      steps=[dict(method="animate", label=f"{time[j]:.2f}",
                                  args=[[str(j)], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=False))])
                             for j in idx])])
    return fig


def fmt(x, spec=".2e"):
    return "—" if pd.isna(x) else format(float(x), spec)


def main():
    st.set_page_config(page_title="Pendulum discovery", layout="wide")
    st.title("Pendulum equation discovery")
    st.caption("Benchmark results (results/summary.csv): 7 scenarios × 3 seeds × 2 methods, "
               "scored on the 4 hidden test swings.")

    missing = [p for p in (SUMMARY, TEST, CONFIG) if not p.exists()]
    if missing:
        st.error("Missing: " + ", ".join(f"`{p.relative_to(ROOT)}`" for p in missing)
                 + ". Run the viewer from an up-to-date checkout of main.")
        return
    df = load_summary(str(SUMMARY))
    t, X_ref = load_test(str(TEST))

    conds = [c for c in CONDITIONS if c in set(df["condition"])]
    cid = st.sidebar.selectbox("Scenario", conds, format_func=lambda c: f"{c}: {CONDITIONS[c]}")
    seeds = sorted(int(s) for s in df.loc[df["condition"] == cid, "seed"].unique())
    seed = st.sidebar.selectbox("Seed (shared by both methods)", seeds)
    k = st.sidebar.selectbox("Test starting state", range(len(X_ref)),
                             format_func=lambda i: f"#{i + 1}: θ₀ = {X_ref[i, 0, 0]:+.1f}, "
                                                   f"v₀ = {X_ref[i, 0, 1]:+.1f}")

    runs = {m: find_run(df, cid, seed, m) for m in METHODS}
    panels = [("Reference (true physics)", COLORS["reference"], X_ref[k], len(t), "ok")]
    for m in METHODS:
        X, n_valid, status = swing(str(runs[m]["expression"]), k)
        panels.append((NAMES[m], COLORS[m], X, n_valid, status))

    st.plotly_chart(pendulum_figure(t, panels), width="stretch")

    cols = st.columns(len(METHODS))
    for col, m, (_, _, X, n_valid, status) in zip(cols, METHODS, panels[1:]):
        r = runs[m]
        saved = r[f"angle_error_{k + 1}"]
        ev = load_json(str(RUNS / r["run_id"] / "evaluation.json"))
        with col:
            st.subheader(NAMES[m])
            st.caption(f"run `{r['run_id']}` · candidate `{r['selected_candidate_id']}`")
            st.code(f"θ'' = {label_expr(str(r['expression']))}", language=None)
            st.write(f"Structure: **{r['structure']}** · recovered: **{r['recovered']}** · "
                     f"swing success: **{r['success']}**")
            if r["structure"] == "established":
                st.write(f"a = {fmt(r['a'], '.4f')} (true 4) · b = {fmt(r['b'], '.4f')} (true 0.2)")
            st.write(f"Angle error, this start: {fmt(saved)} · mean of 4 starts: "
                     f"{fmt(r['mean_angle_error'])} · fit time {float(r['fit_time']):.1f} s")
            if pd.notna(r["failure_reason"]):
                st.write(f"Failure: {r['failure_reason']}")

            # Same run? The saved evaluation and the summary row must agree, and the
            # swing drawn above must reproduce the saved score.
            problems = []
            if ev["expression"] != r["expression"]:
                problems.append("summary.csv and evaluation.json name different equations")
            if status == "ok":
                again = rms(X[:, 0] - X_ref[k, :, 0]) / rms(X_ref[k, :, 0])
                if pd.isna(saved) or abs(again - saved) > max(MATCH_TOL * abs(saved), MATCH_FLOOR):
                    problems.append(f"re-simulated angle error {again:.3e} ≠ saved {fmt(saved)}")
            elif pd.notna(saved):
                problems.append(f"rollout failed here ({status}) but a saved score exists")
            if problems:
                st.error("Check failed: " + "; ".join(problems))
            with st.expander("Full-precision equation"):
                st.code(str(r["expression"]), language=None)
    st.caption("Reference: θ'' = −4 sin θ − 0.2 θ'.")

    # Angle curves on the same clock
    fig = go.Figure()
    fig.add_scatter(x=t, y=X_ref[k, :, 0], name="reference", line=dict(color=COLORS["reference"]))
    for (name, color, X, n_valid, _) in panels[1:]:
        fig.add_scatter(x=t[:n_valid], y=X[:n_valid, 0], name=name,
                        line=dict(color=color, dash="dash"))
    fig.update_layout(height=280, xaxis_title="τ", yaxis_title="angle θ (rad)",
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    with st.expander("Recovery counts for this scenario (all seeds)"):
        d = df[df["condition"] == cid]
        st.dataframe(d.groupby("method").agg(
            recovered=("recovered", lambda s: f"{int(s.sum())}/{len(s)}"),
            swing_success=("success", lambda s: f"{int(s.sum())}/{len(s)}"),
            median_angle_error=("mean_angle_error", "median"),
            median_fit_time_s=("fit_time", "median")))


main()
