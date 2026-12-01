"""Every viewer menu choice shows the run it names (checked against the saved files).

    python -m pytest tests/test_viewer.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.csv"
RUNS = ROOT / "results" / "benchmark"

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def test_summary_matches_saved_run_files():
    df = pd.read_csv(SUMMARY)
    assert len(df) == 42 and df["run_id"].is_unique
    for _, r in df.iterrows():
        assert r["run_id"] == f"{r['condition']}_{r['method']}_seed{r['seed']}"
        ev = json.loads((RUNS / r["run_id"] / "evaluation.json").read_text())
        sel = json.loads((RUNS / r["run_id"] / "selection.json").read_text())
        chosen = [c for c in sel["candidates"] if c["selected"]]
        assert ev["expression"] == r["expression"] == chosen[0]["expression"]
        assert chosen[0]["candidate_id"] == r["selected_candidate_id"]
        for k, tr in enumerate(ev["trajectories"], start=1):
            assert np.isclose(tr["angle_error"], r[f"angle_error_{k}"], rtol=1e-12, atol=0)


def test_every_menu_choice_shows_its_run():
    df = pd.read_csv(SUMMARY)
    at = AppTest.from_file(str(ROOT / "app" / "viewer.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    conditions = at.sidebar.selectbox[0].options
    assert len(conditions) == 7
    checked = 0
    for ci, cid in enumerate(sorted(df["condition"].unique())):
        at.sidebar.selectbox[0].set_value(cid).run()
        for seed in sorted(df.loc[df["condition"] == cid, "seed"].unique()):
            at.sidebar.selectbox[1].set_value(int(seed)).run()
            for k in range(4):
                at.sidebar.selectbox[2].set_value(k).run()
                assert not at.exception, at.exception
                assert not at.error, [e.value for e in at.error]
                captions = " ".join(c.value for c in at.caption)
                for m in ("sindy", "aifeynman"):
                    rid = f"{cid}_{m}_seed{seed}"
                    assert f"run `{rid}`" in captions
                    full = json.loads((RUNS / rid / "evaluation.json").read_text())["expression"]
                    assert any(c.value == full for c in at.code), rid
                    saved = df.loc[df["run_id"] == rid, f"angle_error_{k + 1}"].item()
                    assert any(f"this start: {saved:.2e}" in md.value for md in at.markdown), rid
                checked += 1
    assert checked == 7 * 3 * 4
