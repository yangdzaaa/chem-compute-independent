"""Real checked plans, simulated request scheduling; never contact a scheduler."""

from __future__ import annotations

import hashlib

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


@pytest.fixture
def checked_workbench(application, tmp_path, monkeypatch):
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

        def finish():
            worker, *args = queue.pop(0)
            worker(*args)
            operation_id = args[-3]
            return client.get(f"/api/operations/{operation_id}?project_id={project.id}").json()["result"]

        yield app, client, base, queue, finish


def test_saved_input_check_defaults_to_preview_without_replacing_a_plan_or_reopening_a_run(
    checked_workbench, monkeypatch,
):
    app, client, base, _, finish = checked_workbench
    source = app.project_root / "inputs/water.gjf"
    original = source.read_bytes()
    _prepare(app, 1)

    def run(action, **arguments):
        assert client.post(base + "water/" + action, json={"arguments": arguments}).status_code == 202
        return finish()

    def preview():
        before = app.task("water")
        result = run("check")
        assert result["status"] == "planned" and result["source_mode"] == "preview"
        assert not result["prepare_executed"] and not result["can_submit"]
        assert result["input_identity"]["water.gjf"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        after = app.task("water")
        assert before["event_id"] == after["event_id"]
        assert before["preparation_plan"] == after["preparation_plan"]

    preview()
    source.write_bytes(original.replace(b"0.95", b"1.05"))
    assert source.read_bytes() != original
    preview()
    source.write_bytes(original)
    assert run("prepare")["prepare_executed"]
    assert run("check", execute=True)["prepare_executed"]
    monkeypatch.setitem(app.actions, "submit", lambda args: {
        "status": "submitted", "job_id": "721", "submit_executed": True,
    })
    monkeypatch.setitem(app.actions, "status", lambda args: {
        "status": "completed", "scheduler_terminal_confirmed": True,
        "scheduler_identity_verified": True, "job_ids": ["721"],
    })
    opts = {"execute": True, "task_id": "water", "background_monitor": False}
    assert app.call("submit", opts)["status"] == "submitted"
    assert app.call("status", opts)["status"] == "completed"
    preview()
    assert app.task("water")["scheduler_terminal_confirmed"]


def test_queued_submission_is_bound_to_the_displayed_plan_even_when_only_resources_change(
    checked_workbench, monkeypatch,
):
    app, client, base, queue, finish = checked_workbench
    url = base + "water/submit"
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


def test_task_list_conditional_read_rechecks_files_and_preserves_detail_scope(checked_workbench):
    app, client, base, queue, _ = checked_workbench
    version = _prepare(app, 1)
    source = app.project_root / "inputs/water.gjf"
    original = source.read_bytes()
    first = client.get(base)
    assert first.json()["tasks"][0]["can_submit"]
    assert "no-store" in first.headers["cache-control"]
    headers = {"If-None-Match": first.headers["etag"]}
    unchanged = client.get(base, headers=headers)
    assert unchanged.status_code == 304 and not unchanged.content
    assert unchanged.headers["etag"] == headers["If-None-Match"]
    assert client.get(base + "water", headers=headers).status_code == 200
    assert client.get(base + "?engine=gaussian", headers=headers).status_code == 200
    alternate = client.get(base, headers={**headers, "Cookie": "profile=another"})
    assert alternate.status_code == 200 and "etag" not in alternate.headers

    source.write_bytes(original.replace(b"0.95", b"1.05"))
    assert original != source.read_bytes() and len(original) == source.stat().st_size
    changed = client.get(base, headers=headers)
    assert changed.status_code == 200
    row = changed.json()["tasks"][0]
    assert row["check_stale"] and not row["can_submit"]
    assert row["checked_version"] == version
    assert changed.headers["etag"] != headers["If-None-Match"]
    assert not queue
