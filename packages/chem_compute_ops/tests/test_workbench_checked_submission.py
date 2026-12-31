"""Real checked plans, simulated request scheduling; never contact a scheduler."""

from __future__ import annotations

import pytest
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.workbench_api import create_workbench_app
from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService
from starlette.testclient import TestClient

from chem_compute_ops import project_task_tracking

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def _prepare(app, minutes):
    result = app.call("prepare", {
        "task_id": "water", "engine": "gaussian", "input_file": "inputs/water.gjf",
        "resources": {**app.configuration["resources"], "walltime": f"00:0{minutes}:00"}, "execute": True,
    })
    assert result["status"] == "prepared", result.get("blockers")
    return result["check_id"]


def test_queued_submission_is_bound_to_the_displayed_plan_even_when_only_resources_change(
    application, tmp_path, monkeypatch,
):
    app, runtime, root, evidence = application
    runtime.executor = app.executor = lambda **kw: pytest.fail("scheduler contacted")
    static = tmp_path / "static"
    static.mkdir()
    (static / "workbench.html").write_text("<!doctype html>")
    store = app.durable_store
    project = WorkbenchProject(root, ProjectFileStore(root, evidence, durable_store=store), app, dict(app.configuration))
    service = WorkbenchService([project], stores={project.id: store}, evidence_root=evidence, static_root=static)
    queue = []
    monkeypatch.setattr(service, "start", lambda: None)
    monkeypatch.setattr(service._executor, "submit", lambda *args: queue.append(args))
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        url = base + "water/submit"

        def finish():
            worker, *args = queue.pop(0)
            worker(*args)
            operation_id = args[-3]
            return client.get(f"/api/operations/{operation_id}?project_id={project.id}").json()["result"]

        first = _prepare(app, 1)
        old = client.get(base).json()["tasks"][0]
        assert old["checked_version"] == first and old["can_submit"]
        for bad in ({"checked_version": None}, {"checked_version": first, "arguments": {"expected_check_id": "other"}}):
            assert client.post(url, json=bad).status_code == 400
        assert not queue
        assert client.post(url, json={"checked_version": first, "arguments": {}}).status_code == 202
        second = _prepare(app, 2)
        new = client.get(base).json()["tasks"][0]
        assert first != second and new["checked_version"] == second and new["can_submit"]
        for key in ("calculation_id", "input_revision", "input_files"):
            assert new[key] == old[key]
        assert finish()["blockers"] == ["checked_version_changed"]
        assert not app.task("water").get("submission_uncertain")
        preview = {"arguments": {"execute": False, "dry_run": True}}
        assert client.post(url, json={**preview, "checked_version": first}).status_code == 202
        assert finish()["blockers"] == ["checked_version_changed"]
        for request in (preview, {**preview, "checked_version": second}):
            assert client.post(url, json=request).status_code == 202
            result = finish()
            assert result["status"] == "planned" and result["submit_executed"] is False
            assert "#SBATCH --time=00:02:00" in result["slurm_script"]

        dispatches = []

        def simulated_dispatch(arguments):
            dispatches.append(arguments["_project_preparation_plan"]["check_id"])
            return {"status": "submitted", "job_id": "510_1", "submit_executed": True}

        monkeypatch.setitem(app.actions, "submit", simulated_dispatch)
        assert client.post(url, json={"checked_version": second, "arguments": {}}).status_code == 202
        assert finish()["status"] == "submitted"
        assert dispatches == [second]


def test_recheck_after_hydration_cannot_cross_the_submission_intent_lock(application, monkeypatch):
    app, runtime, _, _ = application
    runtime.executor = app.executor = lambda **kw: pytest.fail("scheduler contacted")
    first = _prepare(app, 1)
    reserve = project_task_tracking._reserve_submission

    def interleave(hydrated, record, mode):
        assert _prepare(app, 2) != first
        return reserve(hydrated, record, mode)

    monkeypatch.setattr(project_task_tracking, "_reserve_submission", interleave)
    result = app.call("submit", {"task_id": "water", "expected_check_id": first, "execute": True})
    assert "task_context_changed_during_operation" in result["blockers"]
    assert not app.task("water").get("submission_uncertain")
