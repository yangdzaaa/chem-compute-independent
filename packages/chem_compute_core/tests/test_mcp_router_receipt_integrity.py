"""Receipt invariants across public projections. Submission cases use a recording executor."""
import json

import pytest
from _mcp_router_helpers import load_mcp_module
from _submission_lifecycle_cases import _handler_submit
from _submission_lifecycle_cases import submission_case as submission_case
from chem_compute_core.execution_mode import execution_mode_scope
from chem_compute_ops.ssh_slurm_runner import RemoteCommandResult
from jsonschema import Draft202012Validator


def test_unconfirmed_submit_is_partial_even_when_the_transport_completed(submission_case, monkeypatch, tmp_path):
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
    with execution_mode_scope("assist"):
        project = load_mcp_module("mcp_project_context")._project_facade_projection(
            action="submit", project_root=tmp_path, task_id="fixture", engine="vasp",
            workdir=tmp_path, backend="remote", execution_allowed=True, delegated=outer,
        )
    compact = case.server.mcp_success_call_result(project).structuredContent
    assert compact["status"] == "uncertain" and compact["retry_permitted"] is False
    assert compact["next_action"] == "reconcile"
    submitted = compact["details"]["submission"]
    assert submitted["request"] == case.request.model_dump(mode="json")
    assert submitted["failure_reason"] == result["failure_reason"]
    assert submitted["resubmission_permitted"] is False
    assert "saga" not in submitted and "runner_result" not in submitted
    # Stress the bounded response path without a second submission.
    large = dict(project, warnings=["fixture " * 5000])
    delivery = load_mcp_module("mcp_delivery")
    preview = delivery.bounded_reply(case.server.mcp_success_call_result(large)).structuredContent
    assert preview["status"] == "uncertain" and preview["submission_uncertain"]
    assert preview["next_action"] == "reconcile" and preview["retry_permitted"] is False
    ref = preview["delivery"]["next_call"]["arguments"]
    read = call(dict(ref, result_path=["details", "submission"]))
    assert read["result"]["source_status"] == "uncertain" and read["result"]["value"] == submitted
    assert read["result"]["can_promote_to_success"] is False
    assert len(case.executor.calls) == 1


@pytest.mark.parametrize("receipt, expected", [
    ({"status": "submission_result_unknown"}, "partial"),
    ({"status": "failed_after_submit", "scheduler_job_id": "123"}, "failed"),
    ({"status": "REVIEW", "scheduler_submit_outcome_known": False}, "partial"),
    ({"status": "REVIEW", "action": "submit", "target_result_status": "failed_after_submit"}, "failed"),
    ({"status": "REVIEW", "action": "submit", "target_result_status": "submission_result_unknown"}, "partial"),
    ({"status": "REVIEW", "action": "submit", "result": {"scheduler_submit_outcome_known": False}}, "partial"),
    ({"status": "ok", "action": "submit", "result": {"submission_uncertain": True}}, "partial"),
    ({"status": "cancelled", "action": "cancel"}, "ok"),
    ({"status": "ok", "gate_status": "BLOCK"}, "ok"),
    ({"status": "BLOCK", "scheduler_submit_outcome_known": False}, "blocked"),
    ({"status": "unknown"}, "unknown"),
    ({"status": "evidence_recorded", "submission_performed": True}, "ok"),
    ({"status": "ok", "optional": {"status": "unknown"}}, "ok"),
])
def test_submission_state_is_not_a_transport_success_flag(receipt, expected):
    assert load_mcp_module("mcp_results").mcp_business_result_status(receipt) == expected


@pytest.mark.parametrize("available,blocked,expected", [(0, 2, "blocked"), (1, 1, "partial"), (2, 0, "ok")])
def test_molecular_summary_uses_current_page_even_when_rows_are_filtered_or_saved(available, blocked, expected):
    classify = load_mcp_module("mcp_results").mcp_business_result_status
    summary = dict(schema_version="molecular.summary.v1", source_counts=dict(available=available, blocked=blocked))
    assert classify(dict(status="ok", result=dict(summary, rows=[]))) == expected
    assert classify(dict(status="saved", **summary)) == expected
    assert classify(dict(status="error", result=summary)) == "failed"
    assert classify(dict(status="ok", result=dict(summary, schema_version="different"))) == "ok"


def test_state_review_preserves_failed_pair_diagnostics_in_short_receipts():
    results = load_mcp_module("mcp_results")
    summary = dict(contract_version="molecular.electronic_state_review.v1",
                   candidates=[{"blockers": ["checkpoint_state_mismatch"]}], status="review",
                   pairs=[{"reason": "incompatible"}], comparable_pairs=0)
    assert results.mcp_business_result_status(summary) == "partial"
    pair = {"delta_e_hartree": 0.001}
    mixed = dict(summary, status="ok", comparable_pairs=1, pairs=[pair, *summary["pairs"]])
    assert results.mcp_business_result_status(mixed) == "partial"
    assert results.mcp_business_result_status(dict(mixed, pairs=[pair])) == "ok"
    assert results.mcp_business_result_status(dict(summary, status="BLOCK")) == "blocked"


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
    stages = {
        "submission_preflight": submission,
        "local_check": {"status": "ok", "readback_verified": True, "raw": large},
        "neb_review": {"status": "review", "path_sha256": "c" * 64, "warnings": ["check_images"], "raw": large},
    }
    prepare = _facade("prepare", status="prepared", prepare_stages=stages)
    prepared = render(prepare).structuredContent["prepare_stages"]
    assert prepared["local_check"] == {"status": "ok", "readback_verified": True}
    assert prepared["neb_review"] == {"status": "review", "path_sha256": "c" * 64, "warnings": ["check_images"]}
    compact = prepared["submission_preflight"]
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


@pytest.mark.parametrize("status", ["failed", "cancelled", "uncertain", "submission_result_unknown"])
def test_reused_non_success_job_keeps_reconciliation_evidence(status):
    results = load_mcp_module("mcp_results")
    details = {"submission": {
        "status": status, "scheduler_job_id": "123", "resubmission_permitted": False,
        "failure_reason": "readback", "submitted_script_sha256": "a" * 64,
        "scheduler_submit_outcome_known": status in {"failed", "cancelled"},
    }}
    payload = _facade(
        "submit", status=status, submission_reused=True, job_id="123",
        retry_permitted=False, next_action="reconcile", blockers=["check_job"],
        details=details,
    )
    expected = "failed" if status in {"failed", "cancelled"} else "partial"
    assert results.mcp_business_result_status(payload) == expected
    for full in (False, True):
        reply = results.mcp_success_call_result(payload, full_receipt=full)
        data = reply.structuredContent
        assert data["job_id"] == "123" and data["submission_reused"] is True
        assert data["blockers"] == ["check_job"] and data["next_action"] == "reconcile"
        assert data["retry_permitted"] is False and data["details"] == details
        assert json.loads(reply.content[0].text) == data
        schema = load_mcp_module("mcp_schemas").project_facade_output_schema(compact_submit=True)
        Draft202012Validator(schema).validate(data)


def test_fields_do_not_hide_scheduler_only_identity_or_reconciliation_instructions():
    router = load_mcp_module("mcp_router_call")
    payload = {"status": "evidence_recorded", "scheduler_job_id": "521",
               "submitted_script_sha256": "a" * 64, "resubmission_permitted": False}
    response = {"status": "ok", "result_status": "ok", "result": payload}
    router._select_fields(response, ["status"])
    assert response["result"] == payload and "selection" not in response


def test_gaussian_unconfirmed_local_fixture_keeps_diagnostics_at_every_layer(tmp_path):
    from types import SimpleNamespace

    module = load_mcp_module("mcp_gaussian_submission")
    admission = SimpleNamespace(raw_workdir=tmp_path, script_name="run.sh", provenance_name="run.json")
    result = module._submit_local_canonical_gaussian(
        {"fixture_sbatch_stdout": "warning: 2 cpus"}, admission, None, None,
    )
    assert result["status"] == "REVIEW" and not list(tmp_path.iterdir())
    lifecycle = {"action": "submit", "status": "REVIEW", "result": result, "target_result_status": "REVIEW"}
    project = _facade("submit", status="review", details={"submission": result})
    results = load_mcp_module("mcp_results")
    for layer in (result, lifecycle, project):
        assert results.mcp_business_result_status(layer) == "partial"
    short = results.mcp_success_call_result(project).structuredContent["details"]["submission"]
    assert short["next_step"] == result["next_step"]
    assert short["workdir"] == str(tmp_path) and short["resubmission_permitted"] is False
    assert short["blockers"] == ["scheduler_receipt_unconfirmed"]


def test_accepted_job_does_not_hide_a_failed_readback():
    results = load_mcp_module("mcp_results")
    details = {"submission": {"status": "failed_after_submit", "scheduler_job_id": "987",
                              "submission_performed": True, "failure_reason": "invalid_job_start",
                              "resubmission_permitted": False, "evidence_ref": "fixture/record"}}
    project = _facade("submit", status="submitted", job_id="987", scheduler_accepted=True, details=details)
    assert results.mcp_business_result_status(project) == "failed"
    receipt = results.mcp_success_call_result(project).structuredContent
    assert receipt["scheduler_accepted"] and receipt["job_id"] == "987"
    assert receipt["details"] == details and not receipt["can_promote_to_success"]


def test_failed_status_distinguishes_incomplete_log_scan_from_confirmed_cause():
    render = load_mcp_module("mcp_results").mcp_success_call_result
    diagnosis = {
        "status": "review", "scheduler_exit_code": "1:0", "phase": "startup",
        "root_cause_confirmed": False, "signal_scan_complete": False,
        "signal_count_unit": "ranks", "signal_rank_conflict": False,
        "signal_multiple_launches": True, "main_loop_observed": True,
        "signal_source": "slurm-123.out", "signal_counts": {"11": 2, "9": 1},
        "next_action": "inspect_log", "retry_performed": False,
    }
    payload = _facade(
        "status", status="failed", job_id="123", job_summary={"status": "failed"},
        details={"failure_diagnosis": dict(diagnosis, stderr_tail="large" * 3000)},
    )
    short = render(payload).structuredContent
    assert short["failure_diagnosis"] == diagnosis
    assert short["job_id"] == "123" and short["can_promote_to_success"] is False
    full = render(payload, full_receipt=True).structuredContent
    assert full["details"]["failure_diagnosis"]["stderr_tail"] == "large" * 3000
