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

        # A subsequent attempt is distinct from the receipt for the displayed
        # bytes. Opening a fresh application must still show one of two.
        identity = refreshed["output_identity"]
        for status in ("blocked", "failed"):
            monkeypatch.setattr(runtime, "collect", lambda *args, state=status: {
                "status": state, "blockers": ["fixture_retry_failed"],
            })
            assert run()["status"] == status
            reopened = type(app)(root, configuration=app.configuration, engines=app.engines)
            restored = reopened.call("tasks", {"view": "full"})["tasks"][0]
            assert restored["selected_artifacts"] == selected
            assert restored["output_identity"] == identity
            assert client.get(base).json()["tasks"][0]["selected_artifacts"] == selected

        # A default retry finding only the same optional file isn't enough.
        monkeypatch.setattr(runtime, "collect", collect)
        assert run()["status"] == "collected"
        assert client.get(base).json()["tasks"][0]["selected_artifacts"] == selected

        def complete(arguments, names):
            receipt = collect(arguments, names)
            receipt["output_identity"]["water.721.err"] = {"sha256": hashlib.sha256(b"").hexdigest(), "bytes": 0}
            return receipt

        monkeypatch.setattr(runtime, "collect", complete)
        assert run()["status"] == "collected"
        refreshed = client.get(base).json()["tasks"][0]
        assert not refreshed.get("selected_artifacts")
        assert set(refreshed["output_identity"]) == set(selected)
        assert refreshed["output_identity"]["water.log"] == identity["water.log"]

        # Same bytes, different explicit scope is still a meaningful change.
        assert run(artifact_names=selected)["status"] == "collected"
        assert client.get(base).json()["tasks"][0]["selected_artifacts"] == selected
        assert run()["status"] == "collected"
        assert not client.get(base).json()["tasks"][0].get("selected_artifacts")


def test_selection_legacy_receipt_requires_matching_bytes_and_attempt():
    from chem_compute_ops.project_task_events import _analysis_values
    from chem_compute_ops.task_record_storage import collection_selection

    names = ["water.log", "water.chk"]
    identity = {"water.log": {"sha256": "a" * 64, "bytes": 2}}
    receipt = {"output_identity": identity, "selected_artifacts": names}
    previous = {"output_identity": identity, "operation_results": {"collect": receipt}, "output_origin": "collected"}
    assert collection_selection(previous) == names
    other = {"water.log": {"sha256": "b" * 64, "bytes": 2}}
    assert not collection_selection({**previous, "output_identity": other})
    for same, output in ((False, identity), (True, other), (True, identity)):
        record = {}
        _analysis_values(record, previous, {"output_origin": "collected", "output_identity": output},
                         action="status", same_calculation=same)
        assert record.get("selected_artifacts", []) == (names if same and output == identity else [])
