"""Remaining steps are a held-out prediction, never an instruction to stop."""

from dataclasses import replace

import pytest
from chem_compute_vasp.relaxation_forecast import Observation, estimate


def observation(i: int, steps: int) -> Observation:
    return Observation(str(i), f"{i:064x}", f"{i + 100:064x}", "same", steps)


def case():
    return (
        observation(0, 5),
        [observation(i, k) for i, k in enumerate((3, 9, 10, 12, 15, 18), 1)],
        [observation(7, 17), observation(8, 11)],
    )


def test_upper_rank_excludes_finished_before_landmark_and_never_trains_on_holdout():
    target, historical, held = case()
    result = estimate(target, historical, held, 0.8)
    assert result["prediction_interval"] == [1, 13]
    assert result["calibration_size"] == 5 and result["rank"] == 5
    assert result["validation_hits"] == result["validation_size"] == 2
    assert result["validation_coverage"] == 1
    assert result["advisory_only"]
    assert estimate(target, historical[::-1], held[::-1], .8) == result
    failed = estimate(target, historical, [held[0], replace(held[1], step=19)], .8)
    assert failed["prediction_interval"] is None
    assert failed["validation_coverage"] == .5
    assert failed["reason"] == "holdout_coverage_below_requested"
    assert estimate(target, historical, held, .9)["reason"] == "insufficient_calibration"
    assert estimate(target, historical, [observation(9, 4)], .8)["reason"] == "insufficient_validation"


@pytest.mark.parametrize("field", ["parent", "outcar", "geometry"])
def test_identity_collision_across_any_split_is_not_independent(field):
    target, historical, held = case()
    for other in (target, historical[0], held[0]):
        changed = replace(held[1], **{field: getattr(other, field)})
        withheld = estimate(target, historical, [held[0], changed], .8)
        assert withheld["reason"] == "nonindependent_trajectories"
        assert withheld["prediction_interval"] is None
    assert estimate(target, historical, [replace(held[1], cohort="other")], .8)["reason"] == "cohort_mismatch"


@pytest.mark.parametrize("invalid", [True, "0.8", 0, -1, 1.0, float("nan")])
def test_coverage_is_a_fraction(invalid):
    with pytest.raises(ValueError, match="coverage"):
        estimate(*case(), invalid)
