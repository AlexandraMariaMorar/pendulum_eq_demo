"""Run the experiment one run at a time: fit, select, evaluate, save.

    python -m pendulum_lab.run pilot     # c00, seed 999, both methods, pilot states
    python -m pendulum_lab.run batch     # all 42 benchmark runs, real test set
    python -m pendulum_lab.run reevaluate  # redo only the evaluation of finished batch runs
    python -m pendulum_lab.run reselect    # AI Feynman: re-read saved output, redo selection + evaluation

Finished runs are skipped, so running the same command again resumes.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from pendulum_lab import contracts, data
from pendulum_lab.adapters import aifeynman_adapter, sindy_adapter
from pendulum_lab.evaluate import evaluate, run_selection

CONFIG = "configs/experiment.yaml"


def planned_runs(cfg):
    """Every (condition, seed, method) exactly once; fallback conditions first."""
    first = cfg["fallback_conditions"]
    order = first + [c for c in cfg["conditions"] if c not in first]
    return [(cond, seed, method)
            for cond in order
            for seed in cfg["seeds"]["repetitions"]
            for method in cfg["methods"]]

def fit(method, train_path, out_dir, model_seed, cfg):
    """Run one method on one training file; it writes candidates.json and fit_status.json."""
    budget = cfg["budgets_seconds"]["fit"]
    if method == "sindy":
        return sindy_adapter.fit(train_path, out_dir, model_seed, dict(cfg["sindy"], fit_cap_s=budget))
    a = cfg["aifeynman"]
    return aifeynman_adapter.fit(train_path, out_dir, model_seed, a["settings"], a["python"], budget)

def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def run_one(cfg, condition, seed, method, data_dir, test_path, out_root):
    """Fit, select and evaluate one run, then save record.json. Skips finished runs."""
    rid = contracts.run_id(condition, method, seed)
    out = Path(out_root) / rid
    if (out / "record.json").exists():
        print(f"skip {rid} (already done)")
        return
    print(f"run  {rid}")
    folder = Path(data_dir) / condition / f"seed{seed}"
    meta = json.loads((folder / "metadata.json").read_text())

    status = fit(method, folder / "train.npz", out / "fit", meta["model_seed"], cfg)

    t0 = time.perf_counter()
    selection = run_selection(out / "fit" / "candidates.json", folder / "validation.npz",
                              cfg["selection"], out / "selection.json")
    selection_time = time.perf_counter() - t0

    chosen = selection["selected_candidate_id"]
    evaluation_status, evaluation_time = "not_run", None
    if chosen is not None:
        expression = next(r["expression"] for r in selection["candidates"] if r["selected"])
        t0 = time.perf_counter()
        try:
            evaluate(expression, test_path, meta["scale_s"], cfg, out / "evaluation.json")
            evaluation_status = "ok"
        except contracts.ContractError as exc:
            evaluation_status = f"error: {exc}"
        evaluation_time = time.perf_counter() - t0

    record = {
        "schema_version": contracts.SCHEMA_VERSION, "experiment_id": cfg["experiment_id"],
        "condition_id": condition, "run_id": rid, "attempt_id": contracts.attempt_id(rid, 1),
        "method": method, "method_version": status.get("method_version"),
        "git_commit": git_commit(), "config_hash": contracts.hash_config(CONFIG),
        "data_hash": meta["hashes"]["train"], "data_seed": seed, "model_seed": meta["model_seed"],
        "n": meta["n"], "noise": meta["noise_r"], "hardware": platform.platform(),
        "fit_time": status["fit_time"], "selection_time": selection_time,
        "evaluation_time": evaluation_time, "selected_candidate_id": chosen,
        "fit_status": status["status"], "evaluation_status": evaluation_status,
    }
    contracts.write_json_atomic(out / "record.json", contracts.check_run_record(record))

def main():
    cfg = data.load_config(CONFIG)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "pilot":
        for method in cfg["methods"]:
            run_one(cfg, "c00", cfg["seeds"]["pilot"], method, "data/pilot",
                    "data/pilot/pilot_rollout.npz", "results/pilot_runs")
    elif mode == "batch":
        for condition, seed, method in planned_runs(cfg):
            run_one(cfg, condition, seed, method, "data/benchmark",
                    "data/benchmark/test.npz", "results/benchmark")
    elif mode == "reevaluate":
        for condition, seed, method in planned_runs(cfg):
            reevaluate(cfg, condition, seed, method, "data/benchmark",
                       "data/benchmark/test.npz", "results/benchmark")
    elif mode == "reselect":
        for condition, seed, method in planned_runs(cfg):
            reselect(cfg, condition, seed, method, "data/benchmark",
                     "data/benchmark/test.npz", "results/benchmark")
    else:
        print(__doc__)

def reevaluate(cfg, condition, seed, method, data_dir, test_path, out_root):
    """Redo only the evaluation of a finished run; fit and selection stay as they are."""
    out = Path(out_root) / contracts.run_id(condition, method, seed)
    selection = json.loads((out / "selection.json").read_text())
    if selection["selected_candidate_id"] is None:
        return
    meta = json.loads((Path(data_dir) / condition / f"seed{seed}" / "metadata.json").read_text())
    expression = next(r["expression"] for r in selection["candidates"] if r["selected"])
    evaluate(expression, test_path, meta["scale_s"], cfg, out / "evaluation.json")
    print(f"re-evaluated {out.name}")


def reselect(cfg, condition, seed, method, data_dir, test_path, out_root):
    """AI Feynman runs only: re-read the saved fit output (no refit), then redo selection and evaluation."""
    if method != "aifeynman":
        return
    out = Path(out_root) / contracts.run_id(condition, method, seed)
    folder = Path(data_dir) / condition / f"seed{seed}"
    meta = json.loads((folder / "metadata.json").read_text())
    aifeynman_adapter.rebuild_candidates(out / "fit")
    selection = run_selection(out / "fit" / "candidates.json", folder / "validation.npz",
                              cfg["selection"], out / "selection.json")
    record = json.loads((out / "record.json").read_text())
    record["selected_candidate_id"] = selection["selected_candidate_id"]
    record["evaluation_status"] = "not_run"
    if selection["selected_candidate_id"] is not None:
        expression = next(r["expression"] for r in selection["candidates"] if r["selected"])
        try:
            evaluate(expression, test_path, meta["scale_s"], cfg, out / "evaluation.json")
            record["evaluation_status"] = "ok"
        except contracts.ContractError as exc:
            record["evaluation_status"] = f"error: {exc}"
    contracts.write_json_atomic(out / "record.json", contracts.check_run_record(record))
    print(f"re-selected {out.name}: {selection['selected_candidate_id']}")


if __name__ == "__main__":
    main()
