"""A running task's downloaded diagnostics must not stand in for its final output."""
import hashlib
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from chem_compute_ops.project_task_store import latest_task, save_task_event

pytest_plugins = ["test_project_execution_flow"]


def test_active_snapshot_does_not_skip_final_collection_in_a_mixed_batch(project, monkeypatch):
    server, args, _ = project
    root = Path(args["project_root"])
    tools = server.build_tools("compute")

    def invoke(name, **query):
        response = server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + name, tools,
            {"project_root": str(root), **query}, execution_mode="assist",
        )
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    transfer = load_mcp_module("mcp_project_results")
    data = b"early"
    downloads = []

    def fetch(request):
        downloads.append(request["remote_path"])
        dest = Path(request["local_path"])
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
        return {"status": "completed", "local_path": str(dest), "resolved_remote_path": request["remote_path"]}

    def checksum(request):
        return {"status": "completed", "stdout": hashlib.sha256(data).hexdigest() + "  " + request["path"] + "\n"}

    monkeypatch.setattr(transfer, "remote_transfer_get", fetch)
    monkeypatch.setattr(transfer, "remote_checksum", checksum)
    monkeypatch.setattr(transfer, "resolve_remote_transfer_source", lambda _, path, **kw: dict(status="completed", path=path))
    jobs = {"401": "completed", "402": "running"}

    def observe(values):
        job, = values["job_ids"]
        state = jobs[job]
        assert values["remote_workdir"].endswith(job)
        return dict(status="ok", scheduler_terminal_confirmed=state == "completed",
                    scheduler_observation={"status": state, "job_id": job},
                    job_summary={"status": state, "identity": "matched", "next_step": "check"},
                    monitor_snapshot={"result": {"transport_receipt": {"transport": "fixture"}}})

    monkeypatch.setattr(load_mcp_module("mcp_project_observation"), "chem_compute_real_run_status", observe)

    def collect(task, dest):
        result = invoke("collect", task_id=task, artifact_names=["OUTCAR"], local_dir=dest, execute=True)
        assert result["status"] == "collected", result.get("blockers")
        return result["task_record_ref"]

    names = ["copper_static_" + job for job in jobs]
    early = {}
    for name, job in zip(names, jobs, strict=True):
        source = dict(args, task_id=name, remote_workdir=args["remote_root"] + "/calculations/" + name)
        save_task_event(source, action="submit", result=dict(status="submitted", job_id=job))
        invoke("status", task_id=name, include_progress=False)
        early[name] = collect(name, "03_计算/" + name)

    def read():
        return invoke("tasks", view="results", task_ids=names, fields=["review", "next_call"])["tasks"]

    done, active = read()
    assert done["stage"] == "collected"
    assert active["stage"] == "running" and active["next_action"] == "monitor"
    assert active["review"]["collection"]["expected_names"] == ["OUTCAR"]
    assert active["next_call"]["tool"] == "chem_compute_project_status"
    task = names[1]
    invoke("status", task_id=task, include_progress=False)
    assert read()[1]["stage"] == "running"
    jobs["402"] = "completed"
    invoke("status", task_id=task, include_progress=False)
    assert read()[1]["next_action"] == "collect"
    data = b"final"
    collect(task, "03_计算/copper_final")
    assert (root / "03_计算/copper_final/OUTCAR").read_bytes() == data
    assert (root / "03_计算" / task / "OUTCAR").read_bytes() == b"early"
    assert len(downloads) == 3
    assert read()[0] == done
    final = read()[1]
    assert final["stage"] == "collected" and final["next_action"] == "analyze"
    assert "partial_collection" not in final["review"]["findings"]
    # The successful transfer receipt survives, not the early retry scope.
    receipt = final["review"]["collection"]
    assert "expected_names" not in receipt and not receipt["missing"] and not receipt["unverified"]
    assert receipt["transfer_summary"]["files"] == 1
    old = invoke("tasks", view="full", record_ref=early[task], fields=["output_identity"])["task"]
    assert old["output_identity"]["OUTCAR"]["sha256"] == hashlib.sha256(b"early").hexdigest()
    assert latest_task(dict(args, task_id=task))["output_identity"]["OUTCAR"]["sha256"] == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("outcome", ["unknown", "failed", "cancelled", "requeue"])
@pytest.mark.parametrize("combined", [False, True])
def test_active_download_cannot_complete_or_cross_attempts(project, outcome, combined):
    server, args, _ = project
    from chem_compute_ops.project_task_store import task_recovery_card

    if combined:
        args = dict(args, engine="gaussian")
    save_task_event(args, action="status", result=dict(
        status="running", job_id="123", scheduler_terminal_confirmed=False,
    ))
    identity = {"input.log" if combined else "OUTCAR": {"bytes": 2, "sha256": "b" * 64}}
    receipt = dict(status="collected", collection_status="completed", output_origin="collected", output_identity=identity)
    if combined:
        receipt.update(status="analyzed", collect_executed=True, parser_contract="test.parser.v1",
                       analysis_result={"status": "ok"})
    save_task_event(args, action="analyze" if combined else "collect", result=receipt)
    if outcome == "requeue":
        save_task_event(args, action="reconcile", result=dict(
            status="observed", job_ids=["123"], scheduler_terminal_confirmed=False,
            scheduler_identity={"job_id": "123", "restarts": "1"},
            verified_requeue_submit_times={"123": "2026-02-03T01:10:00"},
        ))
        current = latest_task(args)
        assert not current["output_identity"] and not current["incomplete_collection"]
        assert task_recovery_card(current)["next_action"] == "monitor"
        return
    save_task_event(args, action="status", result=dict(
        status=outcome, job_id="123", scheduler_terminal_confirmed=outcome != "unknown",
    ))
    row = server.build_tools("compute")["chem_compute_project_tasks"].handler({
        "project_root": args["project_root"], "task_id": args["task_id"], "view": "results",
    })["task"]
    assert row["stage"] == ("running" if outcome == "unknown" else outcome)
    assert row["next_action"] not in {"analyze", "done"}
    assert row["can_promote_to_success"] is False
    if outcome != "unknown":
        assert row["scheduler_failure_stage"] == outcome


@pytest.mark.parametrize("engine", ["gaussian", "vasp"])
@pytest.mark.parametrize("terminal", ["completed", "failed", "cancelled"])
def test_temporary_progress_is_not_a_final_download(project, monkeypatch, engine, terminal):
    server, args, _ = project
    tools = server.build_tools("compute")
    args = dict(args, engine=engine)
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    module = load_mcp_module("mcp_project_observation")
    temporary = []
    name = "input.log" if engine == "gaussian" else "OUTCAR"
    identity = {name: {"sha256": "c" * 64, "bytes": 123}}

    def observe(values):
        assert values["job_ids"] == ["123"]
        return dict(status="observed", scheduler_terminal_confirmed=state != "running",
                    scheduler_observation=dict(status=state, terminal_confirmed=state != "running"))

    def parse(values, **kwargs):
        temporary.append(Path(values["local_dir"]))
        assert temporary[-1].is_dir()
        return dict(status="ok", analysis_result={"status": "running"}, output_origin="collected",
                    output_identity=identity, parser_contract="test.progress.v1")

    monkeypatch.setattr(module, "chem_compute_real_run_status", observe)
    monkeypatch.setattr(module, "_project_facade_" + engine + "_analyze", parse)
    monkeypatch.setattr(module, "resolve_remote_transfer_source", lambda _, path, **kw: {
        "status": "completed", "path": path,
    })

    def invoke(tool, **query):
        request = dict(project_root=args["project_root"], task_id=args["task_id"], **query)
        response = server.invoke_mcp_tool("compute", "chem_compute_project_" + tool, tools, request, execution_mode="assist")
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    state = "running"
    sample = invoke("status", include_intermediate=True, include_progress=False)
    assert sample["intermediate_observation"] and len(temporary) == 1 and not temporary[0].exists()
    state = terminal
    invoke("status", include_progress=False)
    row = invoke("tasks", view="results", fields=["next_call"])["task"]
    assert row["stage"] == terminal
    if terminal != "completed":
        assert row["scheduler_failure_stage"] == terminal
        return
    assert row["next_call"]["tool"] == "chem_compute_project_collect"
    # A real collection with identical bytes still requires a final parse.
    save_task_event(args, action="collect", result=dict(
        status="collected", output_origin="collected", output_identity=identity, collection_status="completed",
    ))
    assert not latest_task(args)["analysis_id"]
    invoke("status", include_progress=False)
    final = invoke("tasks", view="results")["task"]
    assert final["stage"] == "collected" and final["next_action"] == "analyze"
