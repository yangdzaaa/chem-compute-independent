"""Collection choices come only from the active adapter, never a remote listing."""
from __future__ import annotations

import hashlib

import pytest
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.workbench_api import create_workbench_app
from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService
from starlette.testclient import TestClient

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_workbench_collect_only_named_artifacts_and_report_which_were_observed(application, tmp_path, monkeypatch):
    app, runtime, root, evidence = application
    runtime.executor = app.executor = lambda **kw: pytest.fail("scheduler contacted")
    static = tmp_path / "static"
    static.mkdir()
    (static / "workbench.html").write_text("<!doctype html>")
    store = app.durable_store
    project = WorkbenchProject(root, ProjectFileStore(root, evidence, durable_store=store), app, dict(app.configuration))
    service = WorkbenchService([project], stores={project.id: store}, evidence_root=evidence, static_root=static)
    queue, requested = [], []
    monkeypatch.setattr(service, "start", lambda: None)
    monkeypatch.setattr(service._executor, "submit", lambda *args: queue.append(args))
    monkeypatch.setitem(app.actions, "submit", lambda args: {
        "status": "submitted", "job_id": "721", "submit_executed": True,
    })
    monkeypatch.setitem(app.actions, "status", lambda args: {
        "status": "completed", "scheduler_terminal_confirmed": True,
        "scheduler_identity_verified": True, "job_ids": ["721"],
    })

    def collect(arguments, names):
        requested.append(names)
        if not arguments["execute"]:
            return {"status": "planned", "collect_executed": False}
        return {"status": "collected", "output_origin": "collected", "collect_executed": True,
                "output_collected": True, "integrity_passed": True,
                "output_identity": {"water.log": {"sha256": hashlib.sha256(b"ok").hexdigest(), "bytes": 2}}}

    monkeypatch.setattr(runtime, "collect", collect)
    opts = {"execute": True, "task_id": "water", "background_monitor": False}
    assert app.call("prepare", {**opts, "engine": "gaussian", "input_file": "inputs/water.gjf"})["status"] == "prepared"
    assert app.call("submit", opts)["status"] == "submitted"
    assert app.call("status", opts)["status"] == "completed"
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        url = base + "water/collect"

        def run(**arguments):
            response = client.post(url, json={"arguments": arguments})
            assert response.status_code == 202
            worker, *args = queue.pop(0)
            worker(*args)
            return service.operations[project.id].get(response.json()["operation_id"])["result"]

        row = client.get(base).json()["tasks"][0]
        assert row["can_choose_artifacts"] and "collection_candidates" not in row
        names = client.get(base + "water").json()["task"]["collection_candidates"]
        assert names == ["water.log", "water.chk", "water.fchk", "water.721.out", "water.721.err"]
        assert not requested
        for invalid in ([], "", None, [""]):
            assert client.post(url, json={"arguments": {"artifact_names": invalid}}).status_code == 400
        assert not queue
        assert run(execute=False, artifact_names=["foreign.chk"])["blockers"] == ["artifact_not_in_engine_allowlist"]
        assert not requested
        assert run(execute=False)["status"] == "planned"
        assert requested == [names]
        selected = ["water.log", "water.721.err"]
        assert run(artifact_names=selected)["selected_artifacts"] == selected
        assert requested == [names, selected]
        refreshed = client.get(base).json()["tasks"][0]
        assert refreshed["selected_artifacts"] == selected
        assert list(refreshed["output_identity"]) == ["water.log"]
        assert not refreshed.get("can_choose_artifacts")
