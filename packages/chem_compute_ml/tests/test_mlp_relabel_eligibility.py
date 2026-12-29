"""Historical dynamics and retry receipts must still respect the current budget."""

import pytest
from chem_compute_ml.mlp_aimd import RelabelBudget, plan_relabel_candidates
from chem_compute_ml.mlp_dynamics import DynamicsRequest
from chem_compute_ml.mlp_fitting_data import MlpError, digest
from chem_compute_ml.mlp_neb import NebRequest
from packages.chem_compute_ml.tests.test_mlp_dynamics import (
    _neb_request,
    analytic_segment,
    settings,
)


def _budget(**changes):
    return RelabelBudget.model_validate({
        "cost_unit": "core_hour", "cost_per_label": 0.1, "max_candidates": 3, "budget": 0.3,
        **changes,
    })


def _segment():
    return analytic_segment(settings(
        electronic_state=dict(charge=0, multiplicity=1), candidate_stride=1,
    ), 3)


@pytest.mark.parametrize("changes", [
    {"cost_unit": "?"}, {"budget": True}, {"cost_per_label": True}, {"minimum_spacing_fs": True},
])
def test_budget_requires_explicit_costs(changes):
    with pytest.raises(ValueError):
        _budget(**changes)


def test_small_unit_cost_cannot_overflow_numeric_quota():
    manifest = plan_relabel_candidates([_segment()], _budget(cost_per_label=1e-33, max_candidates=1))
    assert len(manifest["frames"]) == 1
    assert manifest["planned_cost"] == 1e-33


@pytest.mark.parametrize("field", ["parent_id", "trajectory_id", "rotation_group"])
def test_trajectory_and_path_reject_indeterminate_family(field):
    with pytest.raises(ValueError):
        DynamicsRequest.model_validate(settings(**{field: "NaN"}))
    with pytest.raises(ValueError):
        NebRequest.model_validate(_neb_request(**{field: "unknown"}))


def test_holdout_in_late_frame_protects_entire_family_before_scoring():
    segment = _segment()
    candidates = segment["relabel_candidates"]
    candidates[-1]["held_out"] = True
    segment["relabel_candidates_sha256"] = digest(candidates)
    manifest = plan_relabel_candidates([segment], _budget(max_candidates=1))
    assert manifest["frames"] == []
    assert manifest["planned_cost"] == 0 and manifest["excluded_protected_holdout"] == 3


def test_skip_failed_frame_before_quota_then_resume_once():
    segment = _segment()
    candidates = segment["relabel_candidates"]
    candidates[0]["source_status"] = "failed"
    segment["relabel_candidates_sha256"] = digest(candidates)
    first = plan_relabel_candidates([segment], _budget())
    assert [row["step"] for row in first["frames"]] == [2, 3]
    assert first["planned_cost"] == 0.2
    assert first["excluded_ineligible"] == {"failed": 1}
    candidates[0]["source_status"] = "ok"
    segment["relabel_candidates_sha256"] = digest(candidates)
    second = plan_relabel_candidates([segment], _budget(), [first])
    assert [row["step"] for row in second["frames"]] == [1]
    assert second["planned_cost"] == 0.1
    assert plan_relabel_candidates([segment], _budget(), [first, second])["planned_cost"] == 0


def test_archived_parent_alias_must_not_override_the_dynamics_run():
    segment = _segment()
    segment["relabel_candidates"][0]["parent_ref"] = "other"
    segment["relabel_candidates_sha256"] = digest(segment["relabel_candidates"])
    with pytest.raises(MlpError, match="candidate_segment_identity_mismatch"):
        plan_relabel_candidates([segment], _budget())
