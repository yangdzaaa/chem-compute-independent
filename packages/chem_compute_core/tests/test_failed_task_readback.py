"""A downloaded diagnostic output is not a successful scheduler exit."""
from pathlib import Path

import pytest
from chem_compute_ops.project_task_store import latest_task, save_task_event
from test_project_vasp_science_source import _public

pytest_plugins = ["test_project_execution_flow", "test_project_vasp_science_source"]


@pytest.mark.parametrize("science_source_case", [("assist", "outputs")], indirect=True)
def test_failure_survives_diagnostic_collection_and_recovery_preview(science_source_case):
    case = science_source_case
    identity = {key: case.arguments[key] for key in ("project_root", "task_id")}
    case.payloads["OUTCAR"] = case.payloads["OUTCAR"].split(b"reached required accuracy")[0]
    failure = dict(status="failed", job_id="123", scheduler_terminal_confirmed=True)
    diagnosis = dict(schema_version="chem.compute.vasp.failure-diagnosis.v1", job_id="123",
                     failure_domain="resource", observations=[{"code": "scheduler_out_of_memory"}])
    save_task_event(case.arguments, action="status", result=dict(failure, failure_diagnosis=diagnosis))

    def read():
        return _public(case, "tasks", {**identity, "view": "results"})["task"]

    before = read()
    collection = _public(case, "collect", {**identity, "artifact_names": ["OUTCAR", "CONTCAR"], "execute": True})
    assert collection["status"] == "collected", collection.get("blockers")
    calls = list(case.calls)
    after = read()
    summary = _public(case, "tasks", {"project_root": identity["project_root"], "task_ids": [identity["task_id"]]})
    assert summary["tasks"][0]["scheduler_failure_stage"] == "failed"
    review = _public(case, "vasp_assess", {**identity, "execute": True})
    assert review["status"] != "accepted"
    reviewed = read()
    assert before["stage"] == "failed" and after["stage"] == "collected"
    recovery = {**identity, "task_id": reviewed["task_id"], "new_task_id": "retry",
                "recovery_mode": "original"}
    preview = _public(case, "recover", recovery)
    assert preview["status"] == "planned", preview
    assert not Path(preview["new_workdir"]).exists() and not preview["submission_performed"]
    prepared = _public(case, "recover", {**recovery, "execute": True})
    assert prepared["status"] == "inputs_recovered" and not prepared["submission_performed"]
    assert (Path(prepared["workdir"]) / "POSCAR").read_bytes() == case.original_geometry
    child = _public(case, "tasks", {**identity, "task_id": "retry", "view": "results"})["task"]
    assert calls == case.calls
    assert not child["job_ids"] and "failure_codes" not in child
    for row in (before, after, reviewed, read()):
        assert row["failure_codes"] == ["scheduler_out_of_memory"]
        assert row["failure_domain"] == "resource"
        assert row["scheduler_failure_stage"] == "failed"
        assert not row["can_promote_to_success"]
    assert latest_task(identity)["failure_diagnosis"]["job_id"] == "123"
    save_task_event(case.arguments, action="status", result={**failure, "status": "completed"})
    corrected = read()
    assert "failure_codes" not in corrected and "scheduler_failure_stage" not in corrected
    history = _public(case, "tasks", {"project_root": identity["project_root"], "view": "results",
                                      "record_ref": after["task_record_ref"]})
    assert history["task"]["failure_codes"] == after["failure_codes"]


def test_verified_requeue_same_id_same_terminal_state_does_not_copy_diagnosis(project):
    from chem_compute_ops.project_task_store import recorded_result_card

    _, args, _ = project
    failure = dict(status="failed", job_id="123", scheduler_terminal_confirmed=True)
    diagnosis = dict(schema_version="chem.compute.vasp.failure-diagnosis.v1", job_id="123",
                     failure_domain="resource", observations=[{"code": "scheduler_out_of_memory"}])
    save_task_event(args, action="status", result=dict(failure, failure_diagnosis=diagnosis))
    save_task_event(args, action="status", result=failure)
    old = latest_task(args)
    assert recorded_result_card(old)["failure_codes"] == ["scheduler_out_of_memory"]
    stamp = "2026-12-17T11:05:01"
    save_task_event(args, action="reconcile", result={
        "status": "observed", "job_ids": ["123"], "scheduler_terminal_confirmed": True,
        "scheduler_identity": {"job_id": "123", "submit_time": stamp, "restarts": "1"},
        "accounting": {"123": {"state": "FAILED", "exit_code": "1:0"}},
        "verified_requeue_submit_times": {"123": stamp},
    })
    new = latest_task(args)
    assert old["calculation_id"] == new["calculation_id"]
    row = recorded_result_card(new)
    assert row["scheduler_failure_stage"] == "failed"
    assert "failure_domain" not in row and "failure_codes" not in row


def test_historical_completed_task_links_to_current_readback_not_collection(project):
    from types import SimpleNamespace

    server, args, _ = project
    case = SimpleNamespace(server=server, mode="assist")
    args = dict(args, task_family="relax")
    old = save_task_event(args, action="status", result={
        "status": "completed", "job_id": "123", "scheduler_terminal_confirmed": True,
    })
    query = {"project_root": args["project_root"], "record_ref": old}
    first = _public(case, "tasks", query)
    assert first["task"]["next_call"]["tool"] == "chem_compute_project_collect"
    assert first["task_record_ref"] == old
    save_task_event(args, action="status", result={
        "status": "running", "job_id": "124", "scheduler_terminal_confirmed": False,
    })
    pinned = _public(case, "tasks", {**query, "if_task_version": first["task_version"]})
    assert pinned["task_record_ref"] == old
    card = pinned["task"]
    assert card["historical"] and card["job_ids"] == ["123"] and card["stage"] == "completed"
    assert card["recorded_next_action"] == "collect" and card["next_action"] == "review"
    call = card["next_call"]
    assert call["tool"] == "chem_compute_project_tasks" and "execute" not in call["arguments"]
    current = _public(case, "tasks", call["arguments"])["task"]
    assert current["job_ids"] == ["124"] and current["next_action"] == "monitor"
    raw = _public(case, "tasks", dict(query, view="full"))
    assert raw["task_record_ref"] == old and raw["task"]["job_ids"] == ["123"]
    assert "historical" not in raw["task"]
