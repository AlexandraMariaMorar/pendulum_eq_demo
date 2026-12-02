# pendulum-discovery-demo

A reproducible comparison of **AI Feynman** and **SINDy** at recovering damped-pendulum dynamics from simulated data, with an interactive viewer showing the recovered equations and the predicted motion.

Reference dynamics (dimensionless time, angles in radians):

```
theta_dot = v
v_dot     = -4 * sin(theta) - 0.2 * v
```

Both methods learn only the acceleration `v_dot` from `(theta, v)`. The experiment varies acceleration-label noise and training sample count. It is a controlled rediscovery demonstration. It does not discover new physics or rank symbolic-regression methods in general.

## Results

42 runs: 7 conditions (noise 0–5 % at N = 1200; N = 120, 300, 600 without noise) × 3 seeds × 2 methods.

| | SINDy | AI Feynman |
|---|---|---|
| Law recovered (form `a sin θ + b θ′`, both coefficients within 5 %) | 20 / 21 | 0 / 21 |
| Right two-term form, coefficients further off | 0 | 8 (b ≈ 0.18) |
| Good swing prediction on the 4 test starts (mean angle error < 0.05) | 21 / 21 | 14 / 21 |
| Median fit time | 0.008 s | 29 min |

AI Feynman's 13 other runs find a ≈ 4 and b ≈ 0.19–0.20 but add a small constant term
(|c| < 0.02), so their form does not match. SINDy's one miss (c03, seed 102) is a five-term equation that
still predicts the swings well. Per-run numbers: `results/summary.csv`; figures:
`results/figures/`.

## View the saved results (no fitting needed)

Needs Python 3.11 and git. AI Feynman is not needed.

```
git clone https://github.com/AlexandraMariaMorar/pendulum_eq_demo.git
cd pendulum_eq_demo
python3.11 -m venv .venv-core
.venv-core/bin/pip install -r env/core-freeze.txt
.venv-core/bin/pip install -e . --no-deps
.venv-core/bin/python -m pytest -q                     # 47 tests, about 1 min
.venv-core/bin/python -m streamlit run app/viewer.py   # opens in the browser
```

The viewer only reads saved files (`results/summary.csv`, `results/benchmark/`,
`data/benchmark/test.npz`); it never fits. It re-simulates each saved equation and shows a
warning if the result disagrees with the saved score.

## What is where

| Path | What it is |
|---|---|
| `configs/experiment.yaml` | Frozen settings: physics, conditions, seeds, method settings, selection rule, budgets. |
| `pendulum_lab/data.py` | Simulates and saves every dataset (`data/`). |
| `pendulum_lab/adapters/` | SINDy, AI Feynman and the known-form reference (least squares on `sin θ`, `v`; a reference, not a competitor). |
| `pendulum_lab/evaluate.py` | Picks each run's equation on validation data, then scores it on the 4 test starts. |
| `pendulum_lab/run.py` | Runs the queue: fit → select → evaluate → `results/benchmark/<run_id>/record.json`. |
| `pendulum_lab/summary.py`, `plots.py` | `results/summary.csv`, `results/attempts.csv` and `results/figures/`. |
| `app/viewer.py` | Saved-results viewer (Streamlit). |
| `env/` | Exact package versions and machine records for both environments. |
| `docs/changes.md` | Every change made after the protocol was frozen, and its effect. |

## Reproduce

All commands from the repository root with the core environment.

| Step | Command | Time |
|---|---|---|
| Datasets | `.venv-core/bin/python -m pendulum_lab.data --config configs/experiment.yaml --out data` | seconds |
| Pilot: c00, seed 999, both methods | `.venv-core/bin/python -m pendulum_lab.run pilot` | ≈ 30 min (AI Feynman) |
| Full batch, 42 runs, one at a time | `.venv-core/bin/python -m pendulum_lab.run batch` | 9.5 h measured |
| Resume after a stop | run the same `batch` command again; finished runs are skipped | |
| Redo only the scoring | `.venv-core/bin/python -m pendulum_lab.run reevaluate` | seconds |
| AI Feynman: re-read saved output, redo selection and scoring | `.venv-core/bin/python -m pendulum_lab.run reselect` | seconds |
| Results table | `.venv-core/bin/python -m pendulum_lab.summary` | seconds |
| Figures | `.venv-core/bin/python -m pendulum_lab.plots` | seconds |

Each run's folder holds its candidates, the selection table, the evaluation and a record
with the code commit, config hash, data hash, seeds, versions, hardware and times. To
start a run again from scratch, delete its folder under `results/benchmark/`.

Checked from a fresh clone of `main` on 2 Dec 2026:

- `pytest`, `summary` and `plots` run, and `summary` and `plots` rewrite the committed
  files byte for byte; the viewer starts.
- `reevaluate` recomputes all 42 evaluations byte for byte from the saved equations.
- Regenerating the datasets gives the same row IDs and values within 3·10⁻¹⁴ (relative),
  but not the same file hashes: floating-point rounding differs between machines, and
  `metadata.json` stores the config hash (see below). Use the committed `data/` to
  reproduce the benchmark exactly.

`reselect` needs AI Feynman's raw output (`fit/stdout.log`, `fit/results/`,
`fit/run_settings.json`), which is too large for the repository and is not committed.

## AI Feynman environment (only needed to refit)

Recorded in `env/aifeynman-environment.json`, `env/aifeynman-freeze.txt` and
`env/aifeynman-local.patch`:

- `aifeynman` 2.0.7 built from source, https://github.com/SJ001/AI-Feynman at commit
  `a05bc4a5be23d6eb3e1d0b2f7eb1ab5b78a920ad`, plus one local patch
  (`S_NN_train.py`: `range(epochs)` → `range(int(epochs))`, a Python 3 bug that ended
  runs without a solution file; it does not change the method).
- Python 3.9.6, numpy 1.25.2, torch 2.8.0 on CPU, gfortran (Homebrew GCC 16.2.0) for the
  brute-force step.
- `setup.py` uses `numpy.distutils`, so it needs `numpy<1.26` and `setuptools<60`;
  installed with `--no-deps --no-build-isolation`, with `scikit-learn` in place of
  `sklearn`.
- The interpreter goes in `.venv-aifeynman/` (path set in `configs/experiment.yaml`). The
  adapter puts that environment's `bin/` first on `PATH` so AI Feynman finds its Fortran
  programs.

The run records leave `method_version` empty for AI Feynman; the version above is the one
used for all 21 runs.

## Machine and budgets

- One machine for every timed run: Apple M5 Pro (18 cores), macOS 26.5.1, arm64; CPU only.
  Runs one at a time; AI Feynman with 1 thread.
- Core environment: Python 3.11.18, exact versions in `env/core-freeze.txt` (pysindy 2.1.0).
- Budgets (config): 7200 s per fit (raised from 900 s after the pilot, where AI Feynman
  timed out with no candidates), 60 s for selection, 30 s per test rollout.
- Measured: AI Feynman 29.3 min per fit (median; max 29.4 min, no time-outs), 9.5 h for
  all 21; SINDy 0.008 s per fit (median; max 0.8 s).

## Protocol and changes

- Tag `protocol-v1` marks the frozen protocol. Every benchmark record names the code commit
  that produced it (`d97cde1`) and the config hash (`159bfb50…`).
- The datasets were generated on 15 Nov 2026 from an earlier version of the config, so
  `data/manifest.json` has another config hash (`cf6e01f7…`). Between the two versions only
  the AI Feynman settings, the fit budget and comments changed; physics, seeds, starting
  states, sampling and noise are the same.
- Two changes were made afterwards, both re-reading saved output with no refitting, and
  both are in `docs/changes.md`: an evaluator fix for exact constants such as `exp(pi)`
  (8 AI Feynman runs changed from "different" to the right form), and AI Feynman's
  raw-data candidates (no benchmark selection changed).

## What the results do and do not show

- Noise is added to the acceleration labels only; θ and θ′ are exact.
- SINDy picks terms from a supplied 14-term dictionary that contains `sin θ` and `θ′`.
  AI Feynman builds equations from operators and is not told the terms.
- "AI Feynman" here is the `aifeynman` 2.0.7 code with the settings in the config
  (1 thread, 500 NN epochs, 30 s brute-force tries), not the setup or results of the
  original papers.
- The test uses 4 starting states for 10 time units. Passing it is evidence for the
  recovered equation, not proof that it holds everywhere.
- One pendulum, one machine, three seeds: not a general ranking of the two methods.

## Real pendulum video (separate extra)

`physical_data_experiment/extras/real_video/` applies both methods to angles tracked in
videos of a real pendulum. It has its own data, pipeline and README, and its results are
not part of the benchmark above.

## Ownership

| Area | Owner |
|---|---|
| `configs/`, `contracts.py`, `expressions.py`, `evaluate.py`, `run.py`, AI Feynman adapter | Alex |
| `data.py`, `features.py`, SINDy adapter, `report.py`, `app/viewer.py` | Stephan |

Work on short task branches (`a/...`, `b/...`) from an up-to-date `main` and merge through reviewed pull requests. Never force-push `main`.
