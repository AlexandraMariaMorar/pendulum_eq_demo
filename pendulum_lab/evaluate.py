"""Selection and scoring of candidate equations.

Selection uses only the external validation data. Scoring (added later) uses
the test data, and only for the selected equation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from pendulum_lab.contracts import ContractError, check_train, write_json_atomic, check_test
from pendulum_lab.expressions import THETA, V, complexity, parse, predict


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

def structure(expr):
    """Is expr exactly c1*sin(theta) + c2*v? Returns (status, a, b) where expr = -a*sin(theta) - b*v."""
    try:
        terms = sp.Add.make_args(sp.expand(sp.N(sp.simplify(expr))))
    except Exception:
        return "unresolved", None, None
    coefs = {}
    for term in terms:
        number, part = term.as_independent(THETA, V)
        if part not in (sp.sin(THETA), V) or part in coefs:
            return "different", None, None
        coefs[part] = float(number)
    if len(coefs) != 2:
        return "different", None, None
    return "established", -coefs[sp.sin(THETA)], -coefs[V]

# test accelerations have no noise
#the score measures how close the equation is to the true physics, not how well it fits noise
def clean_acceleration_error(expr, X_test, acc_test, s):
    """Acceleration RMSE / s on every state of all test trajectories."""
    return validation_error(expr, X_test.reshape(-1, 2), acc_test.reshape(-1), s)

#rollout is a simulation run forward in time: you start the pendulum somewhere and let an equation "roll it out" step by step
def rollout(expr, start, t, cfg):
    """Simulate [theta, v] from start with the learned acceleration. Returns (states, message)."""
    f = sp.lambdify((THETA, V), expr, modules="numpy")
    sv, ev = cfg["solver"], cfg["evaluation"]
    deadline = time.perf_counter() + cfg["budgets_seconds"]["rollout_per_trajectory"]

    def rhs(_, y):
        if time.perf_counter() > deadline:
            raise TimeoutError("rollout took too long")
        return [y[1], float(f(y[0], y[1]))]

    def blew_up(_, y):
        return min(ev["stop_abs_theta"] - abs(y[0]), ev["stop_abs_v"] - abs(y[1]))
    blew_up.terminal = True

    try:
        sol = solve_ivp(rhs, (t[0], t[-1]), list(start), method=sv["method"], t_eval=t,
                        rtol=sv["rtol"], atol=sv["atol"], events=blew_up)
    except TimeoutError as exc:
        return None, str(exc)
    if sol.status != 0:
        return None, f"failed at tau={sol.t[-1]:.2f}: {sol.message}"
    return sol.y.T, ""

def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def evaluate(expression, test_path, s, cfg, out_path):
    """Score one selected equation on the test states and save the result."""
    expr = parse(expression)
    t, X, acc = check_test(test_path)
    ev = cfg["evaluation"]
    true_a, true_b = ev["true_coefficients"]["a"], ev["true_coefficients"]["b"]

    status, a, b = structure(expr)
    a_error = abs(a - true_a) / true_a if a is not None else None
    b_error = abs(b - true_b) / true_b if b is not None else None

    trajectories = []
    for ref in X:
        states, message = rollout(expr, ref[0], t, cfg)
        if states is None:
            trajectories.append({"ok": False, "message": message,
                                 "angle_error": None, "velocity_rmse": None})
        else:
            trajectories.append({"ok": True, "message": "",
                                 "angle_error": rms(states[:, 0] - ref[:, 0]) / rms(ref[:, 0]),
                                 "velocity_rmse": rms(states[:, 1] - ref[:, 1])})
    all_ok = all(tr["ok"] for tr in trajectories)
    mean_angle_error = float(np.mean([tr["angle_error"] for tr in trajectories])) if all_ok else None
    tol = ev["recovery_rel_tol"]

    record = {
        "expression": expression,
        "structure": status, "a": a, "b": b, "a_error": a_error, "b_error": b_error,
        "recovered": status == "established" and a_error <= tol and b_error <= tol,
        "acceleration_error": clean_acceleration_error(expr, X, acc, s),
        "trajectories": trajectories,
        "mean_angle_error": mean_angle_error,
        "success": all_ok and mean_angle_error <= ev["success_angle_error"],
    }
    write_json_atomic(out_path, record)
    return record
