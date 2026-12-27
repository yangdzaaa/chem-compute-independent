"""Exercise the optional-checkpoint contract with a local store and simulated run."""

from pathlib import Path

import pytest
from chem_compute_core.contracts import (
    ClaimEligibility,
    DomainRef,
    EvidenceLevel,
    GateStatus,
    RunnerQueueState,
)
from chem_compute_gaussian.product_evidence import assemble_gaussian_product_evidence
from chem_compute_gaussian.thermochemistry_evidence import (
    GaussianThermochemistryEvidenceRequest,
    assemble_gaussian_thermochemistry_evidence,
    finalize_gaussian_thermochemistry_evidence_document,
)
from packages.chem_compute_gaussian.tests.test_product_evidence import _context
from packages.chem_compute_gaussian.tests.test_thermochemistry_evidence import _provenance_ref


@pytest.fixture
def evidence(tmp_path: Path):
    source = _context(tmp_path).request
    fields = set(GaussianThermochemistryEvidenceRequest.model_fields) - {"contract_version"}
    data = source.model_dump(mode="python", include=fields)
    kinds = {
        "input_file": "input_gjf",
        "checkpoint_file": "checkpoint_chk",
        "log_file": "log_file",
        "runner_stdout": "stdout_log",
        "runner_stderr": "stderr_log",
    }
    data["artifact_evidence"] = [
        {
            "kind": kinds[item.kind.value],
            "write_receipt": item.write_receipt,
            "read_receipt": item.read_receipt,
        }
        for item in source.artifact_evidence
    ]
    data["parsed_result"]["data"]["thermochemistry_available"] = True
    return data


def assemble(data):
    return assemble_gaussian_thermochemistry_evidence(
        GaussianThermochemistryEvidenceRequest.model_validate(data)
    )


def blocked(data, reason):
    package = assemble(data)
    assert package.qualification_gate.status == GateStatus.BLOCKED
    assert reason in package.qualification_gate.blockers
    assert package.result_package.result_state == "evidence_incomplete"
    if package.assembly:
        assert (
            package.assembly.evidence_package.claim_eligibility_ceiling
            == ClaimEligibility.ENGINEERING_VALIDATION
        )
    with pytest.raises(ValueError, match="not qualified"):
        finalize_gaussian_thermochemistry_evidence_document(
            package, provenance_graph_ref=_provenance_ref()
        )


def test_thermochemistry_can_qualify_without_restart_data(evidence):
    evidence["artifact_evidence"] = [
        a for a in evidence["artifact_evidence"] if a["kind"] != "checkpoint_chk"
    ]
    package = assemble(evidence)
    assert package.qualification_gate.status == GateStatus.PASS
    assert (
        package.assembly.evidence_package.claim_eligibility_ceiling
        == ClaimEligibility.INTERNAL_REVIEW
    )
    document = finalize_gaussian_thermochemistry_evidence_document(
        package, provenance_graph_ref=_provenance_ref()
    )
    assert len(document.log_refs) == 2


def test_failed_run_even_with_normal_output(evidence):
    evidence["terminal_status"]["state"] = RunnerQueueState.FAILED
    blocked(evidence, "runner_not_completed")


@pytest.mark.parametrize("key", ["parser_quality_gate", "thermochemistry_gate", "frequency_gate"])
def test_nonpassing_gate(evidence, key):
    evidence[key]["status"] = GateStatus.FAIL
    blocked(evidence, key + "_failed")


def test_missing_parser(evidence):
    evidence["parsed_result"] = None
    blocked(evidence, "parsed_result_required")


def test_gate_refers_to_another_parse(evidence):
    evidence["frequency_gate"]["evidence_refs"] = ["other"]
    blocked(evidence, "frequency_gate_parsed_result_ref_missing")


def test_no_matching_log(evidence):
    evidence["parsed_result"]["artifact_refs"] = ["other"]
    blocked(evidence, "parsed_result_log_artifact_ref_required")


def test_checkpoint_alone_cannot_replace_collected_log(evidence):
    bundle = evidence["collection_result"]["artifact_bundle"]
    bundle["artifacts"] = [
        a for a in bundle["artifacts"]
        if a["artifact_id"] not in evidence["parsed_result"]["artifact_refs"]
    ]
    blocked(evidence, "collected_artifact_missing:log_file")


def test_reference_requires_same_method(evidence):
    evidence["method_profile_ref"]["profile_id"] = "method.other"
    blocked(evidence, "method_profile_reference_mismatch")


def test_collection_authorization_must_match(evidence):
    evidence["collection_result"]["authorization_receipt_ref"] = DomainRef(
        ref_type="authorization_receipt", ref_id="authorization.receipt.v1." + "a" * 64
    )
    blocked(evidence, "authorization_receipt_mismatch:collection")


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("frequency_count", -1, "frequency_data_required_for_thermochemistry"),
        ("frequency_count", True, "frequency_data_required_for_thermochemistry"),
        ("thermochemistry_available", "no", "thermochemistry_data_not_available"),
        ("normal_termination", "false", "gaussian_normal_termination_required"),
        ("failure_class", "partial_log", "gaussian_failure_marker:partial_log"),
    ],
)
def test_invalid_parser_data(evidence, field, value, reason):
    evidence["parsed_result"]["data"][field] = value
    blocked(evidence, reason)


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("frequency_count", True, "frequency_data_required_for_thermochemistry"),
    ("thermochemistry_available", False, "thermochemistry_data_not_available"),
    ("invalid_frequency_count", 1, "frequency_values_invalid_or_nonfinite"),
    ("rotational_temperature_overflow", True, "gaussian_rotational_temperature_overflow"),
    ("invalid_thermal_fields", ["rotational_symmetry_number"], "gaussian_invalid_thermal_record"),
    ("truncated", True, "incomplete_log_evidence"),
    ("source_unchanged", False, "incomplete_log_evidence"),
    ("error_termination", True, "gaussian_error_termination"),
])
def test_gate_receipts_cannot_override_bad_parser_data(evidence, tmp_path, field, value, reason):
    source = _context(tmp_path / "product").request
    data = {**source.parsed_result.data, field: value}
    parsed = source.parsed_result.model_copy(update={"data": data})
    result = assemble_gaussian_product_evidence(source.model_copy(update={"parsed_result": parsed}))
    assert reason in result.blockers and result.provenance_graph is None
    evidence["parsed_result"]["data"][field] = value
    blocked(evidence, reason)


def test_unlinked_analysis_cannot_upgrade_thermochemistry(evidence):
    evidence["analysis_result_ref"] = DomainRef(ref_type="analysis_result", ref_id="unknown")
    blocked(evidence, "analysis_result_and_ref_required_together")


def test_analysis_evidence_with_failed_gate(evidence):
    evidence["analysis_result_ref"] = DomainRef(ref_type="analysis_result", ref_id="fixture")
    evidence["analysis_result"] = {
        "task_id": evidence["task_id"],
        "analyzer_id": "fixture",
        "summary": {},
        "gate_results": [{"gate_id": "review", "message": "fixture", "status": "blocked"}],
    }
    blocked(evidence, "analysis_gate_failed")


@pytest.mark.parametrize("level", [EvidenceLevel.PARSER_REPLAY, EvidenceLevel.FIXTURE])
def test_product_does_not_promote_replayed_parser(tmp_path, level):
    source = _context(tmp_path).request.model_copy(update={"parser_evidence_level": level})
    package = assemble_gaussian_product_evidence(source)
    assert package.claim_eligibility_ceiling == ClaimEligibility.ENGINEERING_VALIDATION
    assert package.result_package.result_state == "science_blocked"
    assert package.provenance_graph is None


def test_gate_with_explicit_blockers(evidence):
    evidence["thermochemistry_gate"]["blockers"] = ["missing_term"]
    blocked(evidence, "thermochemistry_gate_failed")
