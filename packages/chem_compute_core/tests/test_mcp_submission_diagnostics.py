"""Exercise only submission receipts. No live scheduler or credentials."""

import hashlib
import json

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    initialize_mcp,
    instrumented_router,
    mcp_request,
    router_stdio_parameters,
    skill_example,
)
from _submission_lifecycle_cases import _invoke
from _submission_lifecycle_cases import submission_case as submission_case
from chem_compute_core.execution_mode import execution_mode_scope
from chem_compute_ops.project_authorization_records import record_scheduler_outcome
from jsonschema import Draft202012Validator
from test_mcp_router_receipt_integrity import _facade


@pytest.mark.parametrize(("inner", "expected"), [
    ({"status": "failed"}, "failed"),
    ({"status": " BLOCK "}, "blocked"),
    ({"status": "denied"}, "blocked"),
    ({"status": "cancelled"}, "failed"),
    ({"status": "partial"}, "partial"),
    ({"status": "unknown"}, "partial"),
    ({"status": "completed", "exit_code": 1}, "failed"),
    ({"status": "completed", "scheduler_accepted": False}, "failed"),
    ({"status": "completed", "scheduler_request_sent": False}, "blocked"),
    ({"status": "completed", "call_status": "error"}, "failed"),
    ({"status": "completed", "persistence_status": "failed"}, "partial"),
    ({"status": "submitted", "execution_record": {"status": "ok"}}, "ok"),
    ({"status": "completed", "exit_code": True}, "partial"),
    ({"status": "completed", "submission_uncertain": True, "exit_code": 1}, "partial"),
    ({"status": "submitted", "job_id": "72", "scheduler_accepted": False}, "partial"),
    ({"status": "submitted", "job_id": "72", "scheduler_job_id": "73"}, "partial"),
    ({"status": "completed", "job_id": "72", "stdout": "Submitted batch job 73\n"}, "partial"),
    ({"status": "completed", "job_id": "72", "stdout": "Submitted batch job 72\n"}, "ok"),
    ({"status": "submitted", "job_id": "72", "persistence_status": "unknown"}, "partial"),
    ({"status": "submitted", "job_id": "72", "execution": {"stderr": "sbatch: error: rejected"}}, "partial"),
    ({"status": "submitted", "job_id": "72", "execution": {"stdout": "73\n"}}, "partial"),
    ({"status": "submitted", "job_id": "72", "execution": {"stderr": "sbatch: warning: test"}}, "ok"),
    ({"status": "submitted", "job_id": "72", "target": "one.invalid", "execution": {
        "status": "completed", "transport_receipt": {"target": "two.invalid", "status": "completed"},
    }}, "partial"),
    ({"status": "submitted", "submission": {"execution_summary": {"exit_code": 1}}}, "failed"),
    ({"status": "submitted", "submission": {"execution": {"status": "failed"}}}, "failed"),
    ({"status": "submitted", "execution": {"status": "completed", "exit_code": 0}}, "ok"),
    ({"status": "evidence_recorded", "submission_performed": True,
      "result": {"status": "failed_after_submit"}}, "failed"),
])
def test_lifecycle_and_project_have_the_same_business_outcome(inner, expected):
    classify = load_mcp_module("mcp_results").mcp_business_result_status
    for route in (dict(result=inner), dict(details={"submission": inner})):
        assert classify(dict(status="completed", action="submit", **route)) == expected


@pytest.mark.parametrize(("payload", "expected"), [
    (dict(status="submitted", scheduler_accepted=False), "partial"),
    (dict(status="submitted", job_id="8", scheduler_accepted=True, persistence_status="failed"), "partial"),
    (dict(status="submitted", execution={"status": "completed", "exit_code": 1}), "failed"),
    (dict(status="submitted", submission={"execution_summary": {"exit_code": 0}}), "ok"),
    (dict(status="submitted", scheduler_submission_confirmed=False, scheduler_submit_attempted=True), "partial"),
    (dict(status="completed", action="submit", target_call_status="error"), "failed"),
    (dict(status="completed", action="submit", target_result_status="cancelled"), "failed"),
    (dict(status="submitted", action="submit", target_result_status="failed", result={"status": "ok"}), "failed"),
    (dict(status="submitted", action="submit", details={"target_status": "BLOCK"}), "blocked"),
    (dict(status="submitted", action="submit", details={"target_call_status": "error"}), "failed"),
    (dict(status="planned", action="submit", scheduler_accepted=False, scheduler_request_sent=False), "ok"),
    (dict(status="ok", source_mode="preview", action="submit", scheduler_request_sent=False), "ok"),
    (dict(status="ok", action="submit", details={}, execution={"exit_code": 1}), "failed"),
    (dict(status="ok", action="submit", details={"target_result_status": "blocked"}), "blocked"),
    (dict(status="submitted", execution={"status": "timeout"}), "partial"),
    (dict(status="dry_run", action="submit", result={"status": "planned"}, scheduler_accepted=False), "ok"),
    (dict(status="already_running", action="submit", submission_reused=True, scheduler_request_sent=False), "ok"),
    (dict(status="completed", action="submit", execution_site="local", scheduler_accepted=False), "ok"),
    (dict(status="ok", action="status", scheduler_accepted=False, details={"submission": {"status": "failed"}}), "ok"),
    (dict(status="ok", jobs=[{"exit_code": 1}], scheduler_accepted=False), "ok"),
    (dict(status="ok", items=[{"status": "failed"}], execution={"exit_code": 1}), "ok"),
    (dict(status="submitted", background_monitor={"status": "failed"}), "ok"),
    (dict(status="completed", action="cancel", scheduler_request_sent=False), "ok"),
    (dict(status="completed", action="submit", details={"status": "failed"}, result={"status": "BLOCK"}), "blocked"),
    (dict(status="ok", action="submit", details={"status": "failed", "progress": {}}), "ok"),
    (dict(status="completed", action="submit", submission_uncertain=True,
          result={"status": "REVIEW", "submission": {"execution": {"status": "failed", "exit_code": 1}}}), "partial"),
    (dict(status="submitted", scheduler_submission_confirmed=False), "partial"),
    (dict(status="submitted", scheduler_accepted=True, scheduler_submit_outcome_known=False), "partial"),
    (dict(status="ok", action="submit", target_result_status="submission_result_unknown"), "partial"),
    (dict(status="completed", action="submit", result={"status": "submitted", "job_id": True}), "partial"),
    (dict(status="completed", action="submit", result={"status": "submitted", "job_id": "71 72"}), "partial"),
    (dict(status="submitted", job_id="123_4", job_ids=["123_4"]), "ok"),
    (dict(status="submitted", job_id="123", submission_performed=True, job_ids=["124"]), "partial"),
    (dict(status="submitted", batch_is_native_slurm_array=True, job_ids=["123_1", "123_2"]), "ok"),
    (dict(status="submitted", action="submit", engine="vasp", job_id="17",
          details={"submission": {"status": "submitted", "job_id": "17", "job_ids": ["17", "18"]}}), "partial"),
    (dict(status="submitted", action="submit", engine="vasp", job_id="17", batch_is_native_slurm_array=True,
          details={"submission": {"status": "submitted", "job_id": "17", "job_ids": ["17_1"]}}), "ok"),
    (dict(status="submitted", action="submit", engine="vasp", job_id="17", job_ids=["17", "17"]), "ok"),
    (dict(status="ok", action="status", execution_record={"status": "denied"}), "ok"),
    (dict(status="submitted", job_id="17", result={"status": "failed"}, action="status"), "ok"),
    (dict(status="submission_not_dispatched", action="reconcile", scheduler_request_sent=False), "ok"),
    (dict(status="submitted", action="submit", details={"submission": {"status": "completed",
          "scheduler_submit_outcome_known": False, "exit_code": 1}}), "partial"),
])
def test_only_explicit_submit_evidence_affects_the_result(payload, expected):
    assert load_mcp_module("mcp_results").mcp_business_result_status(payload) == expected


@pytest.mark.parametrize("facts", [
    dict(target_result_status="submission_result_unknown"),
    dict(details={"submission": {"execution": {"status": "timeout"}}}),
])
def test_unknown_target_requires_reconciliation(facts):
    results = load_mcp_module("mcp_results")
    diagnostic = results.submission_diagnostics(dict(status="completed", action="submit", **facts))
    assert diagnostic["result_status"] == "partial"
    assert diagnostic["next_action"] == "reconcile" and diagnostic["retry_permitted"] is False


@pytest.mark.parametrize(("process", "status", "blocker"), [
    ({"status": "failed", "exit_code": 69, "stderr": "CHEM_COMPUTE_SUBMIT_BLOCKED:workdir_conflict\n"},
     "blocked", "workdir_conflict"),
    ({"status": "failed", "exit_code": 1, "timed_out": True}, "partial", "scheduler_receipt_unconfirmed"),
])
def test_direct_gaussian_process_replay_preserves_no_retry_in_cache(process, status, blocker, tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    gaussian = load_mcp_module("mcp_gaussian_submission")
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    facts = gaussian._failed_submission(process)
    body = dict(status="REVIEW" if facts["submission_uncertain"] else "BLOCK",
                submission={"execution": process}, **facts, notes="x" * 30000)
    preview = delivery.bounded_reply(results.mcp_success_call_result(body))
    for channel in preview.structuredContent, json.loads(preview.content[0].text):
        assert channel["result_status"] == status
        summary = channel["submission_diagnostics"]
        assert summary["blockers"] == [blocker] and not summary["resubmission_permitted"]
        assert summary["exit_code"] == process["exit_code"]
    cached = delivery.read_result(preview.structuredContent["delivery"]["next_call"]["arguments"])
    assert cached["source_result_status"] == status
    assert cached["source_diagnostics"]["submission_diagnostics"] == summary


def test_delegated_summary_does_not_override_a_no_retry_or_leak_raw_errors():
    results = load_mcp_module("mcp_results")
    data = dict(status="completed", action="submit", resubmission_permitted=False,
                details={"submission": {"status": "failed", "blockers": ["not_ready", "private /home/name"],
                                        "failure_reason": "cannot_dispatch", "resubmission_permitted": True}})
    diag = results.submission_diagnostics(data)
    assert diag["failure_reason"] == "cannot_dispatch" and diag["resubmission_permitted"] is False
    assert diag["blockers"] == ["not_ready"] and diag["blockers_count"] == 2
    assert "private" not in str(diag)


@pytest.mark.parametrize(("facts", "expected"), [
    ({"status": "failed"}, "failed"),
    ({"status": "BLOCK"}, "blocked"),
    ({"status": "completed", "exit_code": 1}, "failed"),
    ({"status": "completed", "scheduler_accepted": False}, "failed"),
])
def test_failed_request_with_scheduler_output_retains_an_unconfirmed_id_for_reconciliation(facts, expected):
    results = load_mcp_module("mcp_results")
    submission = dict(**facts, stdout="private\nSubmitted batch job 17\n")
    body = _facade("submit", status="completed", details={"submission": submission})
    receipt = results.mcp_success_call_result(body).structuredContent
    assert receipt["result_status"] == expected and "private" not in str(receipt)
    assert not receipt.get("job_id") and not receipt.get("scheduler_accepted")
    diag = results.submission_diagnostics(receipt)
    assert diag["reported_job_ids"] == ["17"] and diag["next_action"] == "reconcile"
    assert diag["retry_permitted"] is False


@pytest.mark.parametrize(("problem", "key"), [
    (dict(exit_code=1), "exit_code"),
    (dict(scheduler_accepted=False), "scheduler_accepted"),
    (dict(scheduler_request_sent=False), "scheduler_request_sent"),
    (dict(persistence_status="failed"), "persistence_status"),
])
def test_successful_process_cannot_overwrite_an_adverse_submit_fact(problem, key):
    results = load_mcp_module("mcp_results")
    child = dict(status="completed", **problem, execution=dict(
        status="completed", exit_code=0, scheduler_accepted=True, scheduler_request_sent=True,
        persistence_status="ok",
    ))
    body = dict(status="submitted", action="submit", scheduler_accepted=True, details={"submission": child})
    rendered = results.mcp_success_call_result(body).structuredContent
    assert rendered["submission_diagnostics"][key] == problem[key]
    assert rendered["stage_response"]["scheduler_accepted"] is (key == "persistence_status")


def test_lifecycle_metadata_does_not_hide_truncated_submission_process():
    results = load_mcp_module("mcp_results")
    body = dict(status="submitted", action="submit", details={"target_status": "submitted"},
                execution={"status": "completed", "exit_code": 0, "stdout_truncated": True})
    diag = results.submission_diagnostics(body)
    assert diag["result_status"] == "partial" and diag["stdout_truncated"]
    assert diag["retry_permitted"] is False


def test_legacy_reused_job_retains_its_previous_acceptance_on_record_failure():
    results = load_mcp_module("mcp_results")
    body = _facade("submit", status="already_running", submission_reused=True, job_id="71",
                   scheduler_accepted=True, scheduler_request_sent=False, persistence_status="failed")
    receipt = results.mcp_success_call_result(body).structuredContent
    assert receipt["result_status"] == "partial"
    assert receipt["stage_response"]["scheduler_accepted"] is True and receipt["job_id"] == "71"


def test_controlled_lifecycle_write_error_preserves_possible_side_effects(submission_case, monkeypatch):
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    invocation = load_mcp_module("mcp_invocation")
    original = invocation._record_execution_lifecycle

    def write(state, *, payload, **kwargs):
        if isinstance(payload, dict) and payload.get("action") == "submit":
            raise OSError("fixture write error")
        return original(state, payload=payload, **kwargs)

    monkeypatch.setattr(invocation, "_record_execution_lifecycle", write)
    outcome = _invoke(submission_case)
    assert outcome["call_status"] == "error" and outcome["handler_executed"]
    assert outcome["error"]["code"] == "execution_lifecycle_persist_failed"
    assert outcome["error"]["details"]["side_effects_may_have_occurred"] is True
    for size in (0, 30000):
        error = dict(outcome["error"], details={**outcome["error"]["details"], "log": "x" * size})
        wire = delivery.bounded_reply(results.mcp_error_call_result(dict(outcome, error=error)))
        for channel in wire.structuredContent, json.loads(wire.content[0].text):
            assert channel["status"] == "error" and channel["result_status"] == "failed"
            assert not channel["error"]["retryable"] and channel["handler_executed"]
            assert channel["error"]["details"]["side_effects_may_have_occurred"] is True
        if size:
            ref = wire.structuredContent["delivery"]["next_call"]["arguments"]
            cached = delivery.read_result(dict(ref, result_path=["error"], fields=["code"]))
            assert cached["source_status"] == "error" and cached["source_result_status"] == "failed"
            assert cached["source_diagnostics"]["error"]["details"]["side_effects_may_have_occurred"] is True
    assert len(submission_case.executor.calls) == 1


@pytest.mark.parametrize("engine", ["vasp", "gaussian"])
@pytest.mark.parametrize("record_status", ["failed", "denied"])
def test_scheduler_record_failure_keeps_accepted_job_without_promoting_persistence(engine, record_status):
    def write(_):
        if record_status == "denied":
            return {"status": "denied", "blockers": ["project_execution_log_write_failed"]}
        raise OSError("private")

    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    recorded = record_scheduler_outcome(write, dict(job_id="71", run_id="submit.fixture"))
    assert recorded["status"] == record_status
    submission = dict(status="submitted", job_id="71", submission_performed=True, execution_record=recorded)
    body = _facade("submit", status="submitted", scheduler_accepted=True, job_id="71",
                   details={"submission": submission}, notes="x" * 1900)
    body["engine"] = engine
    for payload in submission, body, dict(status="submitted", action="submit", result=submission):
        assert results.mcp_business_result_status(payload) == "partial"
    for full in True, False:
        wire = delivery.bounded_reply(results.mcp_success_call_result(body, full_receipt=full))
        assert wire.structuredContent["stage_response"]["scheduler_accepted"] is True
        for channel in wire.structuredContent, json.loads(wire.content[0].text):
            assert channel["job_id"] == "71" and channel["result_status"] == "partial"
            diag = channel["submission_diagnostics"]
            assert diag["execution_record_status"] == record_status
            assert diag["next_action"] == "reconcile" and not diag["retry_permitted"]
            assert "private" not in str(channel)


def test_compact_conflict_survives_output_removal_and_cache_read(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    body = _facade("submit", status="submitted", job_id="17", notes="x" * 29000,
                   details={"submission": {"status": "submitted", "job_id": "17",
                                           "stdout": "private\nSubmitted batch job 18\n"}})
    compact = results.mcp_success_call_result(body)
    assert "private" not in str(compact.structuredContent)
    assert results.mcp_business_result_status(compact.structuredContent) == "partial"
    preview = delivery.bounded_reply(compact)
    for channel in preview.structuredContent, json.loads(preview.content[0].text):
        assert channel["result_status"] == "partial"
        assert channel["submission_diagnostics"]["reported_job_ids"] == ["17", "18"]
    read = delivery.read_result(dict(preview.structuredContent["delivery"]["next_call"]["arguments"],
                                     fields=["status"]))
    assert read["source_result_status"] == "partial"
    assert read["source_diagnostics"]["submission_diagnostics"]["reported_job_ids"] == ["17", "18"]


def test_compacted_process_failure_survives_another_projection_and_cache_read(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    execution = dict(status="completed", exit_code=1, stdout="private diagnostic text" * 1800)
    body = _facade("submit", status="submitted", job_id="321", notes="x" * 29000,
                   details={"submission": {"status": "submitted", "submission": {"execution": execution}}})
    body["engine"] = "gaussian"
    compact = results.mcp_success_call_result(body)
    assert "private diagnostic text" not in str(compact.structuredContent)
    assert results.mcp_business_result_status(compact.structuredContent) == "failed"
    preview = delivery.bounded_reply(compact)
    for channel in preview.structuredContent, json.loads(preview.content[0].text):
        assert channel["result_status"] == "failed"
        assert channel["submission_diagnostics"]["exit_code"] == 1
    ref = preview.structuredContent["delivery"]["next_call"]["arguments"]
    read = delivery.read_result(dict(ref, fields=["status"]))
    assert read["source_result_status"] == "failed"
    assert read["source_diagnostics"]["submission_diagnostics"]["exit_code"] == 1


def test_conflicting_job_ids_stay_visible_without_copying_command_output():
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    body = dict(status="submitted", job_id="17", action="submit", result={
        "job_id": "17", "status": "submitted", "submission": {"execution": {
            "stdout": "private\nSubmitted batch job 18\n", "exit_code": 0,
        }},
    }, notes="x" * 2800)
    reply = delivery.bounded_reply(results.mcp_success_call_result(body))
    text = json.loads(reply.content[0].text)
    assert "private" not in str(text)
    for channel in reply.structuredContent, text:
        assert channel["result_status"] == "partial"
        diag = channel["submission_diagnostics"]
        assert diag["reported_job_ids"] == ["17", "18"]
        assert diag["next_action"] == "reconcile" and not diag["retry_permitted"]


@pytest.mark.parametrize(("facts", "expected"), [
    ({"scheduler_request_sent": False}, False),
    ({"scheduler_accepted": False}, False),
    ({"scheduler_submit_outcome_known": False}, False),
    ({"submission_uncertain": True}, False),
    ({"status": "submission_result_unknown"}, False),
    ({"execution": {"status": "completed", "stdout_truncated": True}}, False),
    ({"submission": {"execution_summary": {"status": "timeout"}}}, False),
    ({"status": "REVIEW", "blockers": ["scheduler_receipt_unconfirmed"]}, False),
    ({"status": "REVIEW", "blockers": ["post_submit_verification_failed"]}, True),
    ({"status": "BLOCK", "scheduler_request_sent": False}, False),
    ({"status": "failed", "exit_code": 1}, False),
    ({"exit_code": 1}, False),
    ({"scheduler_accepted": True, "persistence_status": "failed"}, True),
    ({"status": "failed_after_submit", "scheduler_accepted": True}, True),
])
def test_stage_does_not_promote_conflicting_acceptance(facts, expected):
    results = load_mcp_module("mcp_results")
    project = _facade("submit", status="submitted", scheduler_accepted=True, job_id="72",
                      source_mode="mcp.handler", details={"submission": {"status": "completed", **facts}})
    projected = results.mcp_success_call_result(project).structuredContent
    assert projected["stage_response"]["scheduler_accepted"] is expected
    assert (projected["stage_response"]["stage"] == "scheduler_accepted") is expected
    assert projected["job_id"] == project["job_id"] and project["scheduler_accepted"] is True


def test_routed_fields_and_reopened_cache_preserve_failed_submission(tmp_path):
    name = "chem_compute_call_tool"
    example = skill_example("chem-gaussian-real-compute-runbook", "remote_submit_gaussian_slurm",
                            case="unbound_node")
    assert example["arguments"]["dry_run"] and example["arguments"]["backend"] == "local"
    example["arguments"].update(workdir=str(tmp_path), authorization_ticket_path=str(tmp_path / "absent"))
    params = router_stdio_parameters(tmp_path, HOME=str(tmp_path), CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
                                     CHEM_COMPUTE_COMMAND_SSH="/usr/bin/false")
    setup = """
import mcp_invocation as inv
original = inv._execute_invocation_handler
def fixture(request, *args, **kwargs):
    if request.canonical_tool == 'remote_submit_gaussian_slurm':
        assert request.arguments['dry_run'] and request.arguments['backend'] == 'local'
        return dict(status='completed', action='submit', details=dict(submission=dict(
            status='completed', exit_code=1, scheduler_job_id='71', resubmission_permitted=False,
        )), notes='x' * 31000)
    return original(request, *args, **kwargs)
inv._execute_invocation_handler = fixture
"""

    def invoke(proc, args):
        initialize_mcp(proc, client_name="codex")
        raw = mcp_request(proc, dict(jsonrpc="2.0", id=2, method="tools/call",
                                     params=dict(name=name, arguments=args)))["result"]
        assert not raw["isError"]
        return raw["structuredContent"], json.loads(raw["content"][0]["text"])

    with instrumented_router(params, setup) as server:
        response, text = invoke(server, dict(example, fields=["status"]))
        server.stdin.close()
    for channel in response, text:
        assert channel["status"] == channel["result_status"] == "failed" and channel["call_status"] == "ok"
        assert channel["result"]["submission_diagnostics"]["exit_code"] == 1
    ref = response["delivery"]["next_call"]["arguments"]
    with instrumented_router(params, "") as reopened:
        cached, text = invoke(reopened, dict(ref, result_path=["result"], fields=["status"]))
        reopened.stdin.close()
    for channel in cached, text:
        assert channel["result_status"] == "ok" and channel["result"]["source_status"] == "failed"
        diag = channel["result"]["source_diagnostics"]["submission_diagnostics"]
        assert diag["scheduler_job_id"] == "71" and not diag["resubmission_permitted"]


@pytest.mark.parametrize("mode", ["assist", "reproducible", "controlled"])
def test_lifecycle_to_project_keeps_the_accepted_job_on_write_failure(mode, tmp_path, monkeypatch):
    lifecycle = load_mcp_module("mcp_lifecycle_submit")
    results = load_mcp_module("mcp_results")
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    delegated = dict(status="submitted", job_id="321", scheduler_accepted=True, persistence_status="failed",
                     retry_permitted=False, next_action="reconcile", exit_code=0)
    monkeypatch.setattr(lifecycle, "validate_project_lease_scope", lambda *a, **kw: {
        "status": "authorized", "lease_path": str(tmp_path / "lease"), "lease_id": "test",
    })
    monkeypatch.setattr(lifecycle, "lifecycle_delegate_tool", lambda **kw: {"call_status": "ok", "result": delegated})
    with execution_mode_scope(mode):
        outcome = lifecycle.chem_compute_real_run_submit(dict(
            engine="gaussian", project_root=str(tmp_path), execute=True, background_monitor=False,
            submit_arguments={"workdir": str(tmp_path)},
        ))
        project = load_mcp_module("mcp_project_context")._project_facade_projection(
            action="submit", project_root=tmp_path, task_id="fixture", engine="gaussian",
            workdir=tmp_path, backend="remote", execution_allowed=True, delegated=outcome,
        )
    for layer in delegated, outcome, project:
        assert results.mcp_business_result_status(layer) == "partial"
    schema = load_mcp_module("mcp_schemas").project_facade_output_schema(compact_submit=True)
    for full in False, True:
        wire = delivery.bounded_reply(results.mcp_success_call_result(project, full_receipt=full))
        data = wire.structuredContent
        Draft202012Validator(schema).validate(data)
        assert data["job_id"] == "321" and data["scheduler_accepted"] is True
        assert data["result_status"] == "partial" and data["details"]["submission"] == delegated
        summary = json.loads(wire.content[0].text)
        assert summary["result_status"] == "partial"
        assert summary["submission_diagnostics"]["persistence_status"] == "failed"
        assert summary["submission_diagnostics"]["retry_permitted"] is False


def test_legacy_cache_reassesses_submission_without_rewriting_bytes(tmp_path, monkeypatch):
    results = load_mcp_module("mcp_results")
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    receipt = dict(status="completed", exit_code=1, scheduler_job_id="72", resubmission_permitted=False)
    body = _facade("submit", status="submitted", job_id="72", details={"submission": receipt}, notes="x" * 31000)
    envelope = dict(contract_version="chem.mcp.invocation.v1", call_status="ok", status="ok",
                    result_status="ok", result=body)
    for source in envelope, body:
        raw = delivery._json(source).encode()
        key, _ = delivery._save(raw)
        base = ["result"] if source is envelope else []
        for path in (base, [*base, "details", "submission"]):
            page = delivery.read_result(dict(result_ref=key, result_path=path, fields=["status"]))
            assert page["source_status"] == source["status"] and page["source_result_status"] == "failed"
            details = page["source_diagnostics"]["submission_diagnostics"]
            assert details["exit_code"] == 1 and details["scheduler_job_id"] == "72"
            assert details["resubmission_permitted"] is False
        request = {"result_ref": key}
        chunks = []
        while request:
            page = delivery.read_result(request)
            chunks.append(page["json_chunk"])
            request = page.get("next_call", {}).get("arguments")
        assert "".join(chunks).encode() == raw and hashlib.sha256(raw).hexdigest() == page["value_sha256"]
    compact = results.mcp_success_call_result(body)
    assert compact.structuredContent["details"]["submission"] == receipt
    preview = delivery.bounded_reply(compact)
    for channel in preview.structuredContent, json.loads(preview.content[0].text):
        assert channel["result_status"] == "failed"
        assert channel["submission_diagnostics"]["exit_code"] == 1
        assert "notes" not in channel


def test_long_cached_diagnostics_preserve_reconciliation_and_chunk_cursor(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    body = dict(status="completed", action="submit", job_id="A" * 256, scheduler_job_id="B" * 256,
                blockers=["a" + "中" * 63] * 4, reason="w" * 376, retry_labels=["l" * 287],
                notes="x" * 32000, scheduler_accepted=True, scheduler_request_sent=True,
                scheduler_submit_outcome_known=True, scheduler_submission_confirmed=True,
                target_status="completed", target_result_status="completed", target_call_status="ok",
                resubmission_permitted=False, retry_permitted=False, failure_reason="f" * 96)
    wire = delivery.bounded_reply(results.mcp_success_call_result(body))
    request = wire.structuredContent["delivery"]["next_call"]["arguments"]
    value = delivery.read_result(request)
    envelope = dict(status="ok", result=value, call_status="ok", result_status="ok",
                    contract_version="chem.mcp.invocation.v1")
    page = delivery.bounded_reply(results.mcp_success_call_result(envelope))
    assert len(page.model_dump_json(by_alias=True).encode()) <= delivery.WIRE_LIMIT
    assert "delivery" not in page.structuredContent
    assert page.structuredContent["result"]["next_call"]["arguments"]["result_ref"] == request["result_ref"]
    for channel in page.structuredContent, json.loads(page.content[0].text):
        assert channel["result"]["source_result_status"] == "partial"
        diag = channel["result"]["source_diagnostics"]["submission_diagnostics"]
        assert diag["reported_job_ids"] == ["A" * 256, "B" * 256]
        assert diag["next_action"] == "reconcile" and not diag["retry_permitted"]
