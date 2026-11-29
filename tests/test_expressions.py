"""Checks for expressions.py: parsing, rejection and agreement with each method."""
import json

import numpy as np
import pytest
import sympy as sp

from pendulum_lab import data, features
from pendulum_lab.adapters import sindy_adapter
from pendulum_lab.contracts import ContractError
from pendulum_lab.expressions import FUNCTIONS, SYMBOLS, parse, predict

CFG_PATH = "configs/experiment.yaml"
PILOT = "data/pilot/c00/seed999"
AIF_PILOT = "results/pilot/c00_aifeynman_seed999/candidates.json"
X0, X1 = sp.symbols("x0 x1")


@pytest.fixture(scope="module")
def validation():
    d = np.load(f"{PILOT}/validation.npz")
    return d["X"][:, 0], d["X"][:, 1]


def test_sindy_predictions_match_parsed_expressions(validation, tmp_path):
    cfg = data.load_config(CFG_PATH)
    sindy_adapter.fit(f"{PILOT}/train.npz", tmp_path, 999, cfg["sindy"])
    candidates = json.loads((tmp_path / "candidates.json").read_text())
    assert len(candidates) == len(cfg["sindy"]["thresholds"])
    theta, v = validation
    Phi = features.feature_matrix(np.column_stack([theta, v]))
    for c in candidates:
        d = c["diagnostics"]
        w = np.array(json.loads(c["raw_expression"])["scaled_weights"])
        coefs = d["scale_s"] * w / np.array(d["column_rms_q"])
        native = Phi @ coefs
        parsed = predict(parse(c["expression"]), theta, v)
        np.testing.assert_allclose(parsed, native, rtol=1e-9, atol=1e-9)

#does our reading of AI Feynman's equation give the same numbers as AI Feynman's own text?
def native_predictions(raw_text, theta, v):
    """AI Feynman's own text (x0, x1) evaluated directly; None if unusable."""
    try:
        raw = sp.lambdify((X0, X1), sp.sympify(raw_text), "numpy")
        with np.errstate(all="ignore"):
            out = np.broadcast_to(np.asarray(raw(theta, v), dtype=np.float64), theta.shape)
    except Exception:
        return None
    return out if np.all(np.isfinite(out)) else None


def test_aifeynman_parsed_expressions_match_raw_output(validation):
    theta, v = validation
    with open(AIF_PILOT) as fh:
        candidates = json.load(fh)
    for c in candidates:
        native = native_predictions(c["raw_expression"], theta, v)
        try:
            parsed = predict(parse(c["expression"]), theta, v)
        except ContractError:
            assert native is None, f"{c['candidate_id']} was refused but works"
            continue
        assert native is not None, f"{c['candidate_id']} was accepted but is unusable"
        np.testing.assert_allclose(parsed, native, rtol=1e-9, atol=1e-9)

@pytest.mark.parametrize("text", [
    "",                         # blank
    "sin(theta) +",             # not valid maths
    "theta, v",                 # two things, not one equation
    "x0 + 1",                   # unknown variable
    "foo(theta)",               # unknown function
    "__import__('os')",         # Python code, not maths
    "log(0)",                   # infinite
    "sqrt(-1)*theta",           # complex number
    "atan(666 + 1/sin(pi))",    # division by zero (from the AI Feynman pilot)
])
def test_parse_refuses_invalid_text(text):
    with pytest.raises(ContractError):
        parse(text)


def test_predict_refuses_nonfinite_and_mismatched_inputs():
    theta = np.array([-1.0, 0.0, 1.0])
    v = np.array([2.0, 0.0, -2.0])
    with pytest.raises(ContractError):
        predict(parse("sqrt(theta)"), theta, v)
    with pytest.raises(ContractError):
        predict(parse("theta + v"), theta, v[:2])


def test_constant_gives_one_number_per_row(validation):
    theta, v = validation
    out = predict(parse("3"), theta, v)
    assert out.shape == theta.shape
    assert np.all(out == 3.0)

def test_vocabulary_matches_config():
    cfg = data.load_config(CFG_PATH)
    assert set(FUNCTIONS) - {"pi"} == set(cfg["selection"]["allowed_functions"])
    assert set(SYMBOLS) == set(cfg["selection"]["allowed_symbols"])

