from __future__ import annotations

import json
from pathlib import Path

import pytest
from chem_compute_ops.project_task_store import latest_task, save_task_event, task_recovery_card
from test_job_automation import worker_state
from test_project_usability import tool
from test_project_vasp_science_source import _collect

pytest_plugins = ["test_project_execution_flow", "test_project_vasp_science_source"]


@pytest.mark.parametrize("science_source_case", [("assist", "full")], indirect=True)
@pytest.mark.parametrize("case", ["retained", "missing", "failed", "replacement", "conflict"])
def test_workflow_checkpoint_uses_only_current_allocation_collection(
    science_source_case, tmp_path, monkeypatch, case,
):
    from project_worker import tick

    source = science_source_case
    args = source.arguments
    path = args["remote_workdir"]
    stamp = "2026-12-16T10:05:01"
    save_task_event(args, action="submit", result={
        "status": "submitted", "job_id": "123", "scheduler_identity": {
            "owner": "fixture", "job_id": "123", "cluster": "fixture", "sluid": "s-1",
            "original_sluid": "s-1", "restarts": "0", "submit_time": stamp,
        },
    })
    with monkeypatch.context() as changes:
        _collect(source, changes)
    old = source.collected_directory
    historical = (old / "OUTCAR").read_bytes()
    state = worker_state(args)
    branch = state["branches"][0]
    branch["stages"] = branch["stages"][:1]
    branch.update(active_calculation_id=latest_task(args)["calculation_id"], source_dir=str(old))
    checkpoint = tmp_path / "state.json"
    checkpoint.write_text(json.dumps(state))
    status = {"failed": "FAILED|1:0", "conflict": "COMPLETED|0:9"}.get(case, "COMPLETED|0:0")
    output = (
        f"WORKDIR={path}\nACCOUNT_USER=fixture\n"
        "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID,OriginalSLUID,Restarts\n"
        f"ACCOUNT|123|COMPLETED|0:0|fixture|{path}|{stamp}|fixture|s-1|s-1|0\n"
        f"ACCOUNT|123|{status}|fixture|{path}|2026-12-17T11:05:01|fixture|s-2|s-1|1\n"
    )
    reconcile = tool("reconcile", lambda **_: {"status": "completed", "stdout": output})
    if case == "replacement":
        save_task_event(args, action="submit", result={"status": "submitted", "job_id": "124"})
        assert latest_task(args)["calculation_id"] != branch["active_calculation_id"]
    if case == "retained":
        result = reconcile({**args, "execute": True})
        assert result["verified_requeue_submit_times"] == {"123": "2026-12-17T11:05:01"}
        current = latest_task(args)
        assert current["calculation_id"] == branch["active_calculation_id"]
        assert task_recovery_card(current)["next_action"] == "collect"
        source.payloads["OUTCAR"] = historical.replace(b"-11.0", b"-13.0")
        source.collected_directory = old.parent / "Cu111_clean_relax_02"
        _collect(source, monkeypatch)
    calls = []

    def collect(values):
        calls.append("collect")
        assert Path(values["local_dir"]) != old
        return {"status": "blocked"}

    def assess(values):
        calls.append("assess")
        assert Path(values["source_dir"]) == source.collected_directory != old
        return tool("vasp_assess", None)(values)

    state = tick(tmp_path, json.loads(checkpoint.read_text()), {"collect": collect},
                 {"reconcile": reconcile, "vasp_assess": assess})
    branch = state["branches"][0]
    assert (old / "OUTCAR").read_bytes() == historical
    if case == "conflict":
        assert state["status"] == "running" and branch["status"] == "waiting"
        assert not calls and "source_dir" not in branch
        assert task_recovery_card(latest_task(args))["next_action"] == "reconcile"
        output = output.replace("COMPLETED|0:9", "COMPLETED|0:0")
        tick(tmp_path, state, {"collect": collect}, {"reconcile": reconcile, "vasp_assess": assess})
        assert calls == ["collect"] and branch["error"] == "stage_collection_failed"
        assert task_recovery_card(latest_task(args))["next_action"] == "collect"
    elif case == "retained":
        assert calls == ["assess"] and branch["status"] == "completed", branch.get("error")
        assert branch["result"]["scientific_qualification_passed"]
        assert branch["source_attempt"] != branch["active_calculation_id"]
        # Reopen the persisted pre-assessment checkpoint. The same allocation
        # should reuse the checked source without transferring it a second time.
        reopened = tick(tmp_path, json.loads(checkpoint.read_text()), {"collect": collect},
                        {"reconcile": reconcile, "vasp_assess": assess})
        assert reopened["status"] == "completed" and calls == ["assess", "assess"]
    else:
        assert branch["status"] == "blocked"
        assert calls == (["collect"] if case == "missing" else [])
        assert branch["error"] == {
            "missing": "stage_collection_failed", "failed": "upstream_scheduler_failed",
            "replacement": "workflow_stage_identity_requires_reconciliation",
        }[case]
        if case in {"failed", "missing"}:
            assert "source_dir" not in branch
            assert not latest_task(args).get("retained_vasp_collection")
        if case == "failed":
            assert task_recovery_card(latest_task(args))["next_action"] == "review"
        if case == "missing":
            assert task_recovery_card(latest_task(args))["next_action"] == "collect"
