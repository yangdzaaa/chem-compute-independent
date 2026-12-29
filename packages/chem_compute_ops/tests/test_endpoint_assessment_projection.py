"""A project endpoint needs both retained output identity and species checks."""
import pytest
from chem_compute_ops.project_task_tracking import (
    _commit_execution_result,
    _project_retained_assessment,
)

from chem_compute_ops import project_task_store as tasks


@pytest.mark.parametrize(("stage", "source", "digest"), [("relax", "CONTCAR", "b"), ("static", "POSCAR", "c")])
def test_only_same_source_and_assessment_can_qualify_project_endpoint(stage, source, digest, monkeypatch):
    saved = {
        "context": {"engine": "vasp"}, "action": "assess", "status": "accepted",
        "scientific_qualification_passed": True, "qualification_ceiling": "engineering_validation",
        "publication_ready": False, "output_origin": "collected", "event_id": "1" * 32,
        "recorded_at_ns": 1, "calculation_id": "calculation." + "d" * 64,
        "input_identity": {"POSCAR": {"sha256": "c" * 64, "bytes": 12}},
        "output_identity": {"OUTCAR": {"sha256": "a" * 64, "bytes": 45},
                            "CONTCAR": {"sha256": "b" * 64, "bytes": 15}},
    }
    saved["assessment"] = tasks._assessment_summary(saved)
    assert saved["assessment"]
    result = {
        "stage": stage, "status": "accepted", "summary": {"completed": True, "source_sha256": "a" * 64},
        "original_species_metric_eligible": True, "retain_original_label": True,
        "original_species_status": "declared_checks_passed",
        "scientific_qualification_passed": True,
        "endpoint_identity": {"source_poscar_sha256": digest * 64, "reference_sha256": "c" * 64},
        "endpoint_structure": {"name": source, "sha256": digest * 64, "matches_output_frame": True},
    }
    _project_retained_assessment(result, saved)
    assert result["project_original_species_metric_eligible"]
    assert result["stage_response"]["scientific_qualification_passed"]
    assert not result["stage_response"]["claim_release_allowed"]
    persisted = {}

    def refuse_write(arguments, *, result, **kwargs):
        persisted.update(result)
        raise OSError("controlled_record_failure")

    monkeypatch.setattr(tasks, "save_task_event", refuse_write)
    failed = _commit_execution_result("assess", {}, dict(result), saved, None,
                                      {"calculation_id": saved["calculation_id"]})
    assert persisted["project_original_species_metric_eligible"]
    assert failed["recording_error"] == "controlled_record_failure"
    assert not failed["project_original_species_metric_eligible"]
    assert not failed["scientific_qualification_passed"]
    _commit_execution_result("assess", {}, dict(result), saved, None, {"calculation_id": "other_run"})
    assert not persisted["project_original_species_metric_eligible"]
    for patch in (
        {"stage": "frequency"},
        {"status": "blocked"},
        {"original_species_metric_eligible": False},
        {"numerical_convergence": {"electronic": False, "ionic": True}},
        {"numerical_convergence": {"electronic": True, "ionic": False}},
        {"ionic_converged": False},
        {"endpoint_identity": dict(result["endpoint_identity"], classification="dissociated")},
        {"endpoint_identity": dict(result["endpoint_identity"], changes=["proton_transfer"])},
        {"endpoint_identity": dict(result["endpoint_identity"], evidence_gaps=["missing_origin"])},
        {"endpoint_identity": dict(result["endpoint_identity"], geometry_blockers=["collision"])},
        {"endpoint_identity": dict(result["endpoint_identity"], retain_original_label=False)},
        {"endpoint_identity": {}},
        {"scientific_qualification_passed": False},
        {"retain_original_label": None},
        {"original_species_status": "changed"},
        {"summary": {"completed": True, "source_sha256": "e" * 64}},
        {"endpoint_structure": dict(result["endpoint_structure"], sha256="d" * 64)},
        {"endpoint_structure": dict(result["endpoint_structure"], matches_output_frame=False)},
        {"endpoint_structure": {}},
    ):
        candidate = {**result, **patch}
        _project_retained_assessment(candidate, saved)
        assert not candidate["project_original_species_metric_eligible"]
    _project_retained_assessment(result, dict(saved, event_id="2" * 32))
    assert not result["project_original_species_metric_eligible"]
