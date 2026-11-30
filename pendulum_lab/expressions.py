"""Candidate expressions: turn equation text into SymPy and into predictions.

Both methods save equations as text in candidates.json. This module parses
that text with one fixed vocabulary, shared by both methods, and rejects
anything outside it.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations
from sympy.core.function import AppliedUndef

from pendulum_lab.contracts import ContractError

THETA, V = sp.symbols("theta v", real=True)
SYMBOLS = {"theta": THETA, "v": V}

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "tanh": sp.tanh,
    "pi": sp.pi,
}


_PARSER_GLOBALS = {
    "Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational,
    "Symbol": sp.Symbol, "Function": sp.Function, "__builtins__": {},
}
_BAD_VALUES = (sp.zoo, sp.oo, -sp.oo, sp.nan, sp.I, sp.AccumBounds)

# we need to convert the candidates.json text into a SymPy equation object
def parse(text: str) -> sp.Expr:
    """Parse one equation string; raise ContractError if it is not allowed."""
    if not isinstance(text, str) or not text.strip():
        raise ContractError("expression must be a non-empty string")
    try:
        expr = parse_expr(text, local_dict={**SYMBOLS, **FUNCTIONS},
                          global_dict=dict(_PARSER_GLOBALS),
                          transformations=standard_transformations)
    except Exception as exc:
        raise ContractError(f"cannot parse {text!r}: {exc}") from exc
    if not isinstance(expr, sp.Expr):
        raise ContractError(f"{text!r} is not a single expression")
    unknown = expr.free_symbols - {THETA, V}
    if unknown:
        raise ContractError(f"unknown symbols {sorted(map(str, unknown))} in {text!r}")
    undefined = expr.atoms(AppliedUndef)
    if undefined:
        raise ContractError(f"unknown functions {sorted(map(str, undefined))} in {text!r}")
    if expr.has(*_BAD_VALUES):
        raise ContractError(f"{text!r} contains an infinite, undefined or complex value")
    return expr
# we input the sympy object 
def predict(expr: sp.Expr, theta, v) -> np.ndarray:
    """Evaluate expr on arrays of theta and v, always return one number per row (the shape (N,))"""
    theta = np.asarray(theta, dtype=np.float64)
    v = np.asarray(v,dtype=np.float64)
    if theta.ndim !=1 or theta.shape != v.shape:
        raise ContractError(f"theta and v must be 1D arrays of the same shape, got {theta.shape} and {v.shape}")
    f = sp.lambdify((THETA, V), expr, modules="numpy") # we create a python function from the symbolic eq
    try: 
        with np.errstate(all="ignore"): # we check this here so we can ignore numpy warnings
            out = np.asarray(f(theta,v), dtype=np.float64)# these are the predicted accelerations
        out = np.broadcast_to(out, theta.shape).copy()
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{expr} cannot be evaluated as N real numbers: {exc}") from exc
    if not np.all(np.isfinite(out)):
        raise ContractError(f"{expr} gives non-finite predictions")
    return out

"""ex:
intput: theta = [-1.0, -0.5, 0.0,0.5,1.0] 5 angles
        v = [-2.0, -1.0, 0.0, 1.0, 2.0]   5 speeds
eq : -4 * sin(theta) - 0.2*v => out: [3.766, 2.118 , 0. 0 , -2.118,-3.766] 5 predicted accelerations
"""
#among the most accurate candidates, pick the one with the fewest operations
def complexity(expr: sp.Expr) -> int:
    """Operation count after the common simplification rule, the same for both methods."""
    return int(sp.count_ops(sp.simplify(expr)))

"""One limitation
simplify is a best effort, not a guarantee. SymPy tries many rewriting tricks but may not find the very simplest form of an unusual equation. 
That's acceptable because the same rule applies to both methods, which is what the plan asks for ("a common simplification rule"). It can also be slow on very long equations. 
That's why the config has a 60-second selection limit, which run.py will enforce later.
"""