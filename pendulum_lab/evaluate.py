"""Selection and scoring of candidate equations.

Selection uses only the external validation data. Scoring (added later) uses
the test data, and only for the selected equation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pendulum_lab.contracts import ContractError, check_train, write_json_atomic
from pendulum_lab.expressions import complexity, parse, predict


def validation_error(expr, X, y, s):
    """Acceleration RMSE on the validation rows, divided by the scale s."""
    if not s > 0:
        raise ContractError(f"scale s must be positive, got {s}")
    pred = predict(expr, X[:, 0], X[:, 1])
    return float(np.sqrt(np.mean((pred - y) ** 2)) / s)

def select(candidates, X, y, s, tol_abs, tol_rel):
    """Score every candidate on validation data and pick one by the plan's rule.

    Returns (table, chosen): one row per candidate, and the chosen row or None.
    """
    table = []
    for c in candidates:
        row = {"candidate_id": c["candidate_id"], "expression": c["expression"],
               "valid": False, "message": "", "validation_error": None,
               "complexity": None, "selected": False}
        try:
            expr = parse(c["expression"])
            row["validation_error"] = validation_error(expr, X, y, s)
            row["complexity"] = complexity(expr)
            row["valid"] = True
        except ContractError as exc:
            row["message"] = str(exc)
        table.append(row)

    valid = [r for r in table if r["valid"]]
    if not valid:
        return table, None
    best_error = min(r["validation_error"] for r in valid)
    allowed = best_error + max(tol_abs, tol_rel * best_error)
    near = [r for r in valid if r["validation_error"] <= allowed]
    chosen = min(near, key=lambda r: (r["complexity"], r["validation_error"], r["expression"]))
    chosen["selected"] = True
    return table, chosen

def run_selection(candidates_path, validation_path, selection_cfg, out_path):
    """Select one candidate for one run and save the candidate table."""
    candidates = json.loads(Path(candidates_path).read_text())
    X, y = check_train(validation_path, is_validation=True)
    s = json.loads(Path(validation_path).with_name("metadata.json").read_text())["scale_s"]
    table, chosen = select(candidates, X, y, s,
                           selection_cfg["tolerance_abs"], selection_cfg["tolerance_rel"])
    record = {"selected_candidate_id": chosen["candidate_id"] if chosen else None,
              "candidates": table}
    write_json_atomic(out_path, record)
    return record
