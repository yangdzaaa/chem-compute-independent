"""Reopen synthetic native exit receipts; no processes are launched."""

import json
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from chem_compute_ops.project_task_store import save_task_event, task_directory


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    root = tmp_path / "project"
    evidence = tmp_path / "evidence"
    root.mkdir()
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    return root


def test_reopen_mixed_local_failures_after_collection_refused(project_root):
    root = project_root
    server = load_chem_mcp_server()
    tools = server.build_tools("compute")

    def call(action, **kwargs):
        result = server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + action, tools, dict(project_root=str(root), **kwargs),
            execution_mode="assist",
        )
        assert result["call_status"] == "ok", result
        return result["payload"]

    for i, (status, code) in enumerate([("failed", 42), ("timeout", -9), ("failed", 0), ("completed", 0)]):
        source = root / f"water{i}.inp"
        source.write_text("! HF STO-3G SP\n%maxcore 64\n* xyz 0 1\nO 0 0 0\nH 0 0 0.95\nH 0.9 0 -0.3\n*\n")
        task = f"batch-{i}"
        context = dict(task_id=task, engine="orca", backend="local", task_family="single_point")
        prep = call(
            "prepare", **context, execute=True, input_path=source.name, receipt_detail="full",
            resources=dict(nodes=1, ntasks=1, mem="256M", partition="local", walltime="00:00:10"),
        )
        assert prep["status"] == "prepared"
        wd = Path(prep["workdir"])
        args = dict(context, project_root=str(root), workdir=str(wd), input_file=source.name)
        run = str(i + 1) * 32
        save_task_event(args, action="submit", result=dict(
            status="submitted", local_process_status="starting", local_run_id=run,
        ))
        directory, _ = task_directory(args)
        output = f"water{i}.out"
        (directory / "local-run.json").write_text(json.dumps(dict(
            id=run, engine="orca", project=str(root), task_id=task, workdir=str(wd),
            workdir_identity=[wd.stat().st_dev, wd.stat().st_ino], input_file=source.name, outputs=[output],
        )))
        receipt = dict(id=run, status=status, exit_code=code)
        if i == 2:
            receipt["reason"] = "local_run_primary_output_missing_or_empty"
        if status == "completed":
            receipt["outputs"] = {output: {"bytes": 3, "sha256": "a" * 64}}
        (directory / "local-run-exit.json").write_text(json.dumps(receipt))
        assert call("status", task_id=task, execute=True, receipt_detail="full")["status"] == status
        if status != "completed":
            pinned = call("tasks", task_id=task, view="results")["task"]["task_record_ref"]
            blocked = call("collect", task_id=task, artifact_names=[output], execute=True, receipt_detail="full")
            assert "completed_local_run_required" in blocked["blockers"]
            old = call("tasks", record_ref=pinned, view="results")["task"]
            assert old["historical"] and old["exit_code"] == code and old["stage"] == status

    tools = server.build_tools("compute")
    summary = {row["task_id"]: row for row in call("tasks")["tasks"]}
    assert summary["batch-3"]["stage"] == "completed"
    assert summary["batch-3"]["next_action"] == "collect"
    findings = ["local_timeout", "local_failed"]
    page = call("tasks", view="results", review_filter={"findings": findings})
    assert page["selection"]["matched"] == 3
    stages = call("tasks", view="results", review_filter={"stage": ["timeout", "failed"]})
    assert stages["tasks"] == page["tasks"]
    for row in page["tasks"]:
        task = row["task_id"]
        full = call("tasks", view="full", task_id=task)["task"]
        original = full["last_observation"]
        assert row["stage"] == summary[task]["stage"] == original["status"] == full["lifecycle_stage"]
        assert row["exit_code"] == summary[task]["exit_code"] == original["exit_code"]
        assert row["next_action"] == "review" and row["blockers"] == ["completed_local_run_required"]
        assert row["analysis_status"] == "unavailable"
    assert summary["batch-2"]["failure_codes"] == ["local_run_primary_output_missing_or_empty"]


@pytest.mark.parametrize("terminal,code", [("timeout", -9), ("failed", 42), ("completed", 0)])
def test_local_exit_is_run_scoped(project_root, terminal, code):
    from chem_compute_ops.project_task_store import latest_task, recorded_result_card

    args = dict(project_root=str(project_root), task_id="same-name", engine="orca", backend="local",
                task_family="single_point", workdir=str(project_root / "work"))
    old = dict(status=terminal, local_process_status=terminal, local_terminal_confirmed=True,
               exit_code=code, local_run_id="a" * 32)
    save_task_event(args, action="status", result=old)
    previous = latest_task(args)
    if terminal != "completed":
        legacy = dict(previous, action="collect", lifecycle_stage="planned", status="blocked")
        legacy.pop("local_exit")
        assert recorded_result_card(legacy)["stage"] == terminal
        assert "exit_code" not in recorded_result_card(dict(legacy, local_run_id="b" * 32))
    save_task_event(args, action="submit", result=dict(
        status="submitted", local_run_id="b" * 32, local_process_status="starting",
    ))
    new = recorded_result_card(latest_task(args))
    assert new["stage"] == "submitted" and new["next_action"] == "monitor"
    assert not new.get("local_terminal_confirmed") and "exit_code" not in new
    assert recorded_result_card(previous)["exit_code"] == code


def test_local_exit_correction_keeps_distinct_pinned_version(project_root):
    from chem_compute_ops.project_task_store import (
        latest_task,
        read_task_record,
        recorded_result_card,
    )
    from chem_compute_ops.task_record_storage import task_record_ref

    args = dict(project_root=str(project_root), task_id="failed-run", engine="orca", backend="local")
    failure = dict(status="failed", local_process_status="failed", local_terminal_confirmed=True,
                   exit_code=7, local_run_id="b" * 32)
    save_task_event(args, action="status", result=failure)
    original = task_record_ref(latest_task(args))
    save_task_event(args, action="status", result=dict(failure, logs={"text": "not archived"}))
    assert original == task_record_ref(latest_task(args))
    save_task_event(args, action="status", result=dict(failure, exit_code=8))
    current = latest_task(args)
    assert original != task_record_ref(current) and recorded_result_card(current)["exit_code"] == 8
    prior = read_task_record(original, args)
    assert "last_observation" not in prior and "logs" not in prior["local_exit"]
    assert recorded_result_card(prior)["exit_code"] == 7
