"""One row per planned benchmark run, read from the saved JSON files.

    python -m pendulum_lab.summary    # writes results/summary.csv and results/attempts.csv

Missing files and undefined metrics stay empty (null) instead of being guessed.
"""
import json
from pathlib import Path

import pandas as pd

from pendulum_lab import contracts, data
from pendulum_lab.run import CONFIG, planned_runs

RESULTS = Path("results/benchmark")


def read(path):
    """A JSON file as a dict, or {} if it doesn't exist (a run that never finished)."""
    return json.loads(path.read_text()) if path.exists() else {}


def failure_reason(record, ev):
    """The first thing that went wrong in a run, or None if nothing did."""
    if not record:
        return "missing: run not finished"
    if record["fit_status"] != "ok":
        return f"fit {record['fit_status']}"
    if record["selected_candidate_id"] is None:
        return "no usable candidate"
    if record["evaluation_status"] != "ok":
        return record["evaluation_status"]
    failed = [t["message"] for t in ev["trajectories"] if not t["ok"]]
    return "; ".join(failed) or None

def summary_row(cfg, condition, seed, method):
    """Everything about one run in a flat dict: settings, chosen equation, scores, times."""
    rid = contracts.run_id(condition, method, seed)
    record = read(RESULTS / rid / "record.json")
    ev = read(RESULTS / rid / "evaluation.json")
    row = {"run_id": rid, "condition": condition, "n": cfg["conditions"][condition]["n"],
           "noise": cfg["conditions"][condition]["r"], "seed": seed, "method": method,
           "fit_status": record.get("fit_status"),
           "selected_candidate_id": record.get("selected_candidate_id")}
    for key in ["expression", "structure", "a", "b", "a_error", "b_error", "recovered",
                "acceleration_error", "mean_angle_error", "success"]:
        row[key] = ev.get(key)
    selection = read(RESULTS / rid / "selection.json")
    chosen = [c for c in selection.get("candidates", []) if c["selected"]]
    row["complexity"] = chosen[0]["complexity"] if chosen else None

    for i, t in enumerate(ev.get("trajectories", []), start=1):
        row[f"angle_error_{i}"] = t["angle_error"]
    for key in ["fit_time", "selection_time", "evaluation_time"]:
        row[key] = record.get(key)
    row["failure_reason"] = failure_reason(record, ev)
    return row


def main():
    cfg = data.load_config(CONFIG)
    runs = planned_runs(cfg)
    summary = pd.DataFrame([summary_row(cfg, *run) for run in runs])
    summary = summary.sort_values(["condition", "method", "seed"])
    summary.to_csv("results/summary.csv", index=False)

    records = [read(RESULTS / contracts.run_id(c, m, s) / "record.json") for c, s, m in runs]
    pd.DataFrame([r for r in records if r]).to_csv("results/attempts.csv", index=False)
    print(f"{len(summary)} runs, {summary['failure_reason'].notna().sum()} with a failure reason")


if __name__ == "__main__":
    main()
