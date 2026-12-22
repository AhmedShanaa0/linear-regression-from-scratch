"""Tests for the from-scratch linear regression functions.

The script runs its full pipeline on import, so the tests load only the
function definitions from the source file via AST instead of importing it.
"""

import ast
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "linear_regression.py"


def load_functions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


FUNCS = load_functions()


def test_cost_function_zero_error():
    x = np.array([[1.0], [2.0]])
    y = np.array([3.0, 5.0])
    w = np.array([2.0])
    assert FUNCS["cost_function"](x, y, w, 1.0) == 0.0


def test_gradient_descent_recovers_line():
    x = np.linspace(-1, 1, 50).reshape(-1, 1)
    y = 2.0 * x.ravel() + 1.0
    w, b, history = FUNCS["gradient_descent"](x, y, alpha=0.1, iterations=500)
    assert abs(w[0] - 2.0) < 0.01
    assert abs(b - 1.0) < 0.01
    assert history[-1] < history[0]


def test_rmse_and_r2_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert FUNCS["rmse"](y, y) == 0.0
    assert FUNCS["r2_score"](y, y) == 1.0
