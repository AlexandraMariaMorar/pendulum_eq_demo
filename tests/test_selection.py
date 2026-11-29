"""Checks for candidate selection."""
import numpy as np

from pendulum_lab import data
from pendulum_lab.evaluate import run_selection, select

CFG = data.load_config("configs/experiment.yaml")["selection"]
VALIDATION = "data/pilot/c00/seed999/validation.npz"


def test_aifeynman_pilot_picks_row18(tmp_path):
    record = run_selection("results/pilot/c00_aifeynman_seed999/candidates.json",
                           VALIDATION, CFG, tmp_path / "selection.json")
    assert record["selected_candidate_id"] == "aifeynman_row18"
    assert (tmp_path / "selection.json").exists()


def test_timed_out_run_selects_nothing(tmp_path):
    record = run_selection("results/pilot/c00_aifeynman_seed999_cap900/candidates.json",
                           VALIDATION, CFG, tmp_path / "selection.json")
    assert record["selected_candidate_id"] is None


def test_simpler_wins_only_when_close_enough():
    theta = np.linspace(-1, 1, 50)
    X = np.column_stack([theta, np.zeros(50)])
    y = theta + 0.0001 * theta**3
    candidates = [
        {"candidate_id": "exact", "expression": "theta + 0.0001*theta**3"},
        {"candidate_id": "close", "expression": "theta"},
        {"candidate_id": "far", "expression": "0"},
    ]
    table, chosen = select(candidates, X, y, 1.0, 0.001, 0.01)
    assert chosen["candidate_id"] == "close"
