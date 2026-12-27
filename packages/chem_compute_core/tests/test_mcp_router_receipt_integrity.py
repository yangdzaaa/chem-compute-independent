"""Receipt invariants across public projections. Submission cases use a recording executor."""
import json

import pytest
from _mcp_router_helpers import load_mcp_module
from _submission_lifecycle_cases import _handler_submit
from _submission_lifecycle_cases import submission_case as submission_case
from chem_compute_ops.ssh_slurm_runner import RemoteCommandResult
from jsonschema import Draft202012Validator


def test_unconfirmed_submit_is_partial_even_when_the_transport_completed(submission_case, monkeypatch):
    case = submission_case
    router = load_mcp_module("mcp_router_call")
    call = router.chem_compute_call_tool
    receipts = []

    def observe(arguments):
        response = call(arguments)
        receipts.append(response)
        return response

    monkeypatch.setattr(router, "chem_compute_call_tool", observe)
    case.executor.responses[:] = [RemoteCommandResult(1, "", stderr="fixture", timed_out=True)]
    outer = _handler_submit(case)
    delegated, = receipts
    assert case.delegated_results[0]["result_status"] == delegated["result_status"]
    assert len(case.executor.calls) == 1
    assert delegated["handler_executed"] and delegated["call_status"] == "ok"
    result = delegated["result"]
    assert result["status"] == "submission_result_unknown"
    assert result["submission_attempted"] and not result["submission_performed"]
    assert result["scheduler_job_id"] is None and result["resubmission_permitted"] is False
    assert not outer["scheduler_submit_outcome_known"] and not outer["scheduler_submission_confirmed"]
    assert delegated["status"] == delegated["result_status"] == "partial"
    assert not delegated["can_promote_to_success"]
    assert case.server.mcp_business_result_status(outer) in {"partial", "blocked"}


@pytest.mark.parametrize("receipt, expected", [
    ({"status": "submission_result_unknown"}, "partial"),
    ({"status": "failed_after_submit", "scheduler_job_id": "123"}, "failed"),
    ({"status": "REVIEW", "scheduler_submit_outcome_known": False}, "partial"),
    ({"status": "REVIEW", "action": "submit", "target_result_status": "failed_after_submit"}, "failed"),
    ({"status": "REVIEW", "action": "submit", "target_result_status": "submission_result_unknown"}, "partial"),
    ({"status": "BLOCK", "scheduler_submit_outcome_known": False}, "blocked"),
    ({"status": "unknown"}, "unknown"),
    ({"status": "evidence_recorded", "submission_performed": True}, "ok"),
    ({"status": "ok", "optional": {"status": "unknown"}}, "ok"),
])
def test_submission_state_is_not_a_transport_success_flag(receipt, expected):
    assert load_mcp_module("mcp_results").mcp_business_result_status(receipt) == expected


def _facade(action, **kwargs):
    return dict(
        contract_version=load_mcp_module("mcp_results").PROJECT_FACADE_CONTRACT_VERSION,
        engine="vasp", action=action, task_id="sample", execution_mode="assist",
        run_id="run.synthetic", execution_allowed=True, execute_requested=True,
        can_promote_to_success=False, **kwargs,
    )


def test_submission_digest_and_preparation_facts_survive_receipt_projection():
    render = load_mcp_module("mcp_results").mcp_success_call_result
    hashes = {"input_sha256": "a" * 64, "script_sha256": "b" * 64, "submitted_script_sha256": "c" * 64}
    large = "synthetic input\n" * 2500
    submission = {
        "status": "ok", **hashes,
        "input_set": {"structure": {
            "selective_flags_ok": True, "atom_count": 3,
            "selective_flags": [[False] * 3, [True] * 3, [False, True, False]],
        }},
        "jobsub": {"profile": "fixture", "script_filename": "job.sh", "content": large},
        "adsorption_centering": {
            "original_periodic_representation": large, "shift": [0.01, 0, 0],
            "files": {"POSCAR": {"sha256": "d" * 64, "content": large}},
        },
    }
    prepare = _facade("prepare", status="prepared", prepare_stages={"submission_preflight": submission})
    compact = render(prepare).structuredContent["prepare_stages"]["submission_preflight"]
    assert compact["structure"] == {"atom_count": 3, "fixed_atom_count": 1}
    assert compact["jobsub"] == {"profile": "fixture", "script_filename": "job.sh"}
    assert compact["adsorption_centering"] == {
        "files": {"POSCAR": {"sha256": "d" * 64}}, "shift": [0.01, 0, 0],
    }
    full = render(prepare, full_receipt=True).structuredContent
    assert full["prepare_stages"]["submission_preflight"] == submission
    assert len(json.dumps(compact)) < len(json.dumps(submission)) / 20
    submit = _facade("submit", status="submitted", job_id="123", details={"submission": submission})
    receipt = render(submit)
    assert all(receipt.structuredContent[k] == v for k, v in hashes.items())
    assert json.loads(receipt.content[0].text) == receipt.structuredContent
    schema = load_mcp_module("mcp_schemas").project_facade_output_schema(compact_submit=True)
    Draft202012Validator(schema).validate(receipt.structuredContent)


def test_compact_submit_keeps_evidence_after_submission_failure():
    render = load_mcp_module("mcp_results").mcp_success_call_result
    details = {"submission": {
        "status": "failed_after_submit", "scheduler_job_id": "123", "failure_reason": "readback",
        "submission_attempted": True, "submission_performed": True, "resubmission_permitted": False,
        "submitted_script_sha256": "a" * 64,
    }}
    payload = _facade("submit", status="failed", details=details)
    short = render(payload).structuredContent
    assert short["details"]["submission"] == details["submission"]
    assert render(payload, full_receipt=True).structuredContent["details"] == details


def test_collected_image_count_without_scientific_qualification():
    render = load_mcp_module("mcp_results").mcp_success_call_result
    payload = _facade(
        "collect", status="ok", output_collected=True, output_parsed=True, parse_requested=True,
        scientific_qualification_passed=False, parser_parameters={"analysis_kind": "neb"},
        analysis_result={"images": [{"energy_ev": -1}, {"energy_ev": -2}], "convergence": {"status": "unknown"}},
    )
    short = render(payload).structuredContent
    assert short["analysis_result"] == {"analysis_kind": "neb", "image_count": 2, "convergence": "unknown"}
    assert short["stage_response"]["output_parsed"] and not short["stage_response"]["scientific_qualification_passed"]
    assert len(render(payload, full_receipt=True).structuredContent["analysis_result"]["images"]) == 2


def test_invalid_rich_content_does_not_appear_as_a_text_only_success():
    render = load_mcp_module("mcp_results").mcp_success_call_result
    with pytest.raises(TypeError, match="objects"):
        render({"__mcp_content__": ["missing type"]})
    with pytest.raises(ValueError, match="unsupported"):
        render({"result": {"__mcp_content__": [{"type": "unknown"}]}})
    assert render({"status": "ok"}).structuredContent == {"status": "ok"}


def test_invalid_result_version_does_not_omit_any_item_or_reuse_failed_results():
    version = load_mcp_module("mcp_results").project_local_batch_versions
    opts = {"binding": "scope", "known": {"bad": "a" * 64}, "project_roots": {}}
    assert version({"result": None}, **opts) == {"result": None}
    bad = {"id": "bad", "handler_executed": True, "status": "ok", "result": {"x": float("nan")}}
    valid = dict(bad, id="good", result={"x": 1})
    failed = dict(valid, id="failed", result_status="failed")
    items = [bad, valid, failed]
    out = version({"result": {"items": items}}, **opts)["result"]["items"]
    assert out[0] is bad and out[2] is failed
    assert len(out[1]["result_version"]) == 64 and out[1]["result"] == valid["result"]


def test_partial_single_request_in_summary_mode_keeps_diagnostics():
    results = load_mcp_module("mcp_results")
    result = {"status": "partial", "missing_evidence": ["last_step"]}
    response = results.mcp_invocation_envelope({
        "requested_tool": "vasp_parse_oszicar", "canonical_tool": "vasp_parse_oszicar",
        "handler_executed": True, "compatibility_alias_used": False, "payload": result,
        "call_status": "ok", "result_status": "partial", "error": None,
    })
    reply = results.mcp_success_call_result(response, summarize_local_read_text=True)
    assert json.loads(reply.content[0].text) == reply.structuredContent
    assert reply.structuredContent["result"] == result
