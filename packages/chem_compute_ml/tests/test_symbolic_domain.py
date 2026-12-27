"""A finite result cannot restore the domain lost by an intermediate operation."""

import numpy as np
import pytest
from chem_compute_ml.grouped_regression import Column
from chem_compute_ml.symbolic_regression import _formula, evaluate_formula

SCALAR = Column(name="ratio", unit="1", source="isolated numeric example")


def evaluate(expression, values):
    return evaluate_formula(_formula(expression, {"x": 0}), np.array(values)[:, None], [SCALAR], SCALAR)


@pytest.mark.parametrize("expression, bad", [
    ("1 / (1 / x)", 0.0),
    ("1 / (x * x)", 1e200),
    ("1 / ((1e200 * 1e200) + x)", 1.0),
    ("1 / (x + x)", 1e308),
    ("1 / (x - 2) / (1 / (x - 3))", 3.0),
])
def test_intermediate_singularity_or_overflow_rejects_whole_batch(expression, bad):
    with pytest.raises(ValueError, match="nonfinite_symbolic_prediction"):
        evaluate(expression, [-3.0, bad, 5.0])


def test_regular_zero_negative_and_integer_values_are_supported():
    assert evaluate("x / 2", [0.0, -1.0]).tolist() == [0, -0.5]
    assert evaluate("1 / (1 / x)", [1, -2]).tolist() == [1, -2]
    assert evaluate("1 / x", [1e-200])[0] == pytest.approx(1e200)


def test_bad_constant_and_nonfinite_leaf_cannot_disappear():
    with pytest.raises(ValueError, match="unsupported_symbolic_expression"):
        _formula(f"x / {10**400}", {"x": 0})
    with pytest.raises(ValueError, match="nonfinite_symbolic_prediction"):
        evaluate_formula(["constant", 10**400], np.array([[1.0]]), [SCALAR], SCALAR)
    with pytest.raises(ValueError, match="nonfinite_symbolic_prediction"):
        evaluate("1 / x", [np.inf])
