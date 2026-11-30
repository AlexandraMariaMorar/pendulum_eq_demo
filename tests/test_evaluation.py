"""Checks for the evaluator on the pilot rollout states."""
import copy
import json

import pytest

from pendulum_lab import data
from pendulum_lab.contracts import ContractError
from pendulum_lab.evaluate import evaluate

CFG = data.load_config("configs/experiment.yaml")
PILOT_TEST = "data/pilot/pilot_rollout.npz"
S = json.load(open("data/pilot/c00/seed999/metadata.json"))["scale_s"]


def test_exact_equation_scores_perfectly(tmp_path):
    r = evaluate("-4*sin(theta) - 0.2*v", PILOT_TEST, S, CFG, tmp_path / "e.json")
    assert r["structure"] == "established" and r["recovered"] and r["success"]
    assert r["acceleration_error"] < 1e-12 and r["mean_angle_error"] < 1e-9


def test_wrong_linear_equation_is_detected(tmp_path):
    r = evaluate("-4*theta - 0.2*v", PILOT_TEST, S, CFG, tmp_path / "e.json")
    assert r["structure"] == "different" and not r["recovered"] and not r["success"]
    assert r["acceleration_error"] > 0.01


def test_invalid_expression_is_refused(tmp_path):
    with pytest.raises(ContractError):
        evaluate("log(0)", PILOT_TEST, S, CFG, tmp_path / "e.json")


def test_rollout_timeout_is_recorded(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["budgets_seconds"]["rollout_per_trajectory"] = 0.0
    r = evaluate("-4*sin(theta) - 0.2*v", PILOT_TEST, S, cfg, tmp_path / "e.json")
    assert not r["success"]
    assert all(tr["message"] == "rollout took too long" for tr in r["trajectories"])

def test_exact_constant_counts_as_one_coefficient(tmp_path):
    # real AI Feynman output (c03 seed 102): the sin(theta) coefficient is written with exp(pi)
    r = evaluate("-0.181180975415*(v+(sin(theta)*(exp(pi)-1)))", PILOT_TEST, S, CFG, tmp_path / "e.json")
    assert r["structure"] == "established"
