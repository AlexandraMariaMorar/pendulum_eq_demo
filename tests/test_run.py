"""Checks for the run queue."""
from pendulum_lab import data
from pendulum_lab.run import planned_runs, run_one

CFG = data.load_config("configs/experiment.yaml")


def test_42_runs_each_exactly_once():
    runs = planned_runs(CFG)
    assert len(runs) == 42
    assert len(set(runs)) == 42


def test_finished_run_is_skipped(tmp_path):
    args = (CFG, "c00", 999, "sindy", "data/pilot", "data/pilot/pilot_rollout.npz", tmp_path)
    run_one(*args)
    record = tmp_path / "c00_sindy_seed999" / "record.json"
    first = record.stat().st_mtime
    run_one(*args)
    assert record.stat().st_mtime == first
