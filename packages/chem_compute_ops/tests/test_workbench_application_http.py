from __future__ import annotations

import hashlib
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest
from chem_compute_ops.project_field_store import ProjectFieldStore
from chem_compute_ops.project_file_store import ProjectFileStore
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
from chem_compute_ops.workbench_api import create_workbench_app
from chem_compute_ops.workbench_service import OperationStore, WorkbenchProject, WorkbenchService
from starlette.testclient import TestClient


class Application:
    def __init__(self):
        self.calls = []
        self.gate = threading.Event()

    def call(self, action, arguments):
        self.calls.append((action, arguments))
        if action == "tasks":
            return {"status": "ok", "tasks": [], "view": arguments["view"]}
        if action == "submit":
            self.gate.wait(3)
        return {"status": "ok", "action": action, "task_id": arguments["task_id"]}


def test_analysis_http_uses_same_portable_documents_as_agent(setup):
    from chem_compute_ops.project_analysis import ProjectAnalysisService

    service, project, _ = setup
    project.analysis = ProjectAnalysisService(project.files)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/analysis"
        cap = client.post(url, json={"operation": "capabilities"})
        assert cap.status_code == 200 and "vibration" in cap.json()["operations"]
        document = {"schema_version": "chem.compute.molecular-scene.v1", "scene_id": "shared",
            "atomnos": [1], "frames": [[[0, 0, 0]]]}
        saved = client.post(url, json={"operation": "save", "path": "scene.json", "document": document})
        assert saved.status_code == 200
        readback = project.analysis.execute({"operation": "load", "path": "scene.json"})
        assert readback["sha256"] == saved.json()["sha256"]
        assert readback["document"]["scene_id"] == "shared"


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "INCAR").write_text("ENCUT = 400\n")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    static = tmp_path / "static"
    static.mkdir()
    (static / "workbench.html").write_text("<!doctype html><title>workbench</title>")
    backend = SqliteDurableStateStore(database_path=evidence / "authority.sqlite3")
    files = ProjectFileStore(root, evidence, durable_store=backend)
    application = Application()
    project = WorkbenchProject(root, files, application)
    service = WorkbenchService(
        [project],
        stores={project.id: backend},
        evidence_root=evidence,
        static_root=static,
        poll_seconds=0.2,
    )
    return service, project, application


def test_http_cas_uses_loaded_hash_and_rejects_cross_site(setup):
    service, project, _ = setup
    url = f"/api/projects/{project.id}/contents/INCAR"
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        original = client.get(url).json()
        result = client.put(
            url,
            json={
                "type": "file",
                "format": "text",
                "content": "ENCUT=500\n",
                "base_sha256": original["hash"],
            },
        )
        assert result.status_code == 200
        assert (project.root / "INCAR").read_text() == "ENCUT=500\n"
        # A metadata GET between edits must not authorize replacing the new disk version.
        client.get(url + "?content=0")
        stale = client.put(
            url,
            json={
                "type": "file",
                "format": "text",
                "content": "ENCUT=600\n",
                "base_sha256": original["hash"],
            },
        )
        assert stale.status_code == 409
        assert (project.root / "INCAR").read_text() == "ENCUT=500\n"
        assert (
            client.put(url, headers={"Origin": "https://unrelated.example"}, json={}).status_code
            == 403
        )
        assert client.get("/api/projects", headers={"Host": "unrelated.example"}).status_code == 403
        assert client.get("/api/projects/unknown/contents/INCAR").status_code == 404
        assert client.get("/").status_code == 200
        assert client.get(f"/api/projects/{project.id}/tasks/").status_code == 200
        assert client.get(f"/api/projects/{project.id}/config/").status_code == 200


@pytest.mark.parametrize("age_seconds, expected_stale", [(0, False), (600, True)])
def test_scheduler_sample_freshness_is_not_identity_or_monitor_success(setup, age_seconds, expected_stale):
    service, project, application = setup
    observed_at = (datetime.now(UTC) - timedelta(seconds=age_seconds)).isoformat()
    task = {"task_id": "historical", "scheduler": {
        "state": "OUT_OF_MEMORY", "query_status": "unverified", "identity_verified": False,
        "observed_at": observed_at, "stale": True,
        "diagnostics": [{"failure_class": "scheduler_submission_identity_not_bound"}],
    }}
    application.call = lambda action, arguments: {"tasks": [task]} if action == "tasks" else {}
    store = service.operations[project.id].store
    store.compare_and_set(DurableStateWriteRequest(
        key=DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":historical"),
        schema_ref="chem_compute.workbench.monitor.v1", expected_revision=0,
        payload={"stale": True, "status": "observing", "last_attempt_at": observed_at,
                 "error": ["scheduler_submission_identity_not_bound"]},
        recorded_at=datetime.now(UTC),
    ))
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        response = client.get(f"/api/projects/{project.id}/tasks/")
    returned = response.json()["tasks"][0]
    assert returned["scheduler"]["stale"] is expected_stale
    assert returned["scheduler"]["query_status"] == "unverified"
    assert returned["scheduler"]["identity_verified"] is False
    assert returned["monitor"]["stale"] is True


def test_field_route_is_derived_read_only_and_does_not_use_contents_limit(setup):
    service, project, _ = setup
    raw = b"field data larger than the text limit"
    (project.root / "density.cube").write_bytes(raw)
    project.files.max_file_bytes = 8

    class Registry:
        def read_field(self, path, stream, **options):
            import hashlib

            data = stream.read()
            return {"source_sha256": hashlib.sha256(data).hexdigest(), "values": [1.0]}

    project.fields = ProjectFieldStore(project.files, Registry())
    url = f"/api/projects/{project.id}/fields/density.cube"
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        assert client.get(url).status_code == 405
        response = client.post(url, json={"max_points": 1})
        assert response.status_code == 200 and response.json()["values"] == [1.0]
        assert response.json()["cache"]["hit"] is False
        assert client.post(url, json={"max_points": 1}).json()["cache"]["hit"] is True
    assert (project.root / "density.cube").read_bytes() == raw
    assert project.files.list_revisions("density.cube") == []


def test_operations_outlive_request_and_survive_store_reopen(setup):
    service, project, application = setup
    prefix = f"/api/projects/{project.id}"
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        for action in ("prepare", "submit", "cancel", "collect", "analyze", "recover", "check"):
            assert client.get(prefix + "/tasks/example/" + action).status_code == 405
        assert not any(action == "submit" for action, _ in application.calls)
        response = client.post(
            prefix + "/tasks/example/submit", json={"arguments": {"engine": "vasp"}}
        )
        assert response.status_code == 202
        operation_id = response.json()["operation_id"]
        assert client.get("/api/operations/" + operation_id).json()["status"] in {
            "accepted",
            "running",
        }
        application.gate.set()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            payload = client.get("/api/operations/" + operation_id).json()
            if payload["status"] == "completed":
                break
            time.sleep(0.01)
        assert payload["status"] == "completed"
        assert payload["result"]["task_id"] == "example"
        assert (
            next(args for action, args in application.calls if action == "submit")["execute"]
            is True
        )
        reopened = OperationStore(service.operations[project.id].store, project.id)
        assert reopened.get(operation_id)["result"] == payload["result"]
        assert client.get(prefix + "/tasks/example/history").json()["view"] == "history"
        assert (
            client.post(
                prefix + "/tasks/example/prepare",
                json={
                    "arguments": {
                        "project_root": "/tmp/other-project",
                    }
                },
            ).status_code
            == 400
        )
        assert (
            client.post(
                prefix + "/tasks/example/prepare",
                json={
                    "arguments": {
                        "input_file": "/tmp/outside.gjf",
                    }
                },
            ).status_code
            == 400
        )


@pytest.mark.parametrize("action", ["submit", "cancel"])
def test_lost_mutation_receipt_remains_uncertain(setup, action):
    service, project, application = setup
    store = service.operations[project.id]

    def uncertain(*args):
        if action == "cancel":
            raise ConnectionError("missing cancel reply")
        return {"status": "submitted", "submission_uncertain": True}

    application.call = uncertain
    receipt = service.enqueue(project, "lost", action, {})
    service.close()
    assert store.get(receipt["operation_id"])["status"] == "uncertain"
    store.update("f" * 32, action=action, status="running")
    store.recover()
    assert store.get("f" * 32)["error"]["reconcile_required"]


def test_monitor_rebinds_new_run_and_notifies_after_persisting(setup):
    from chem_compute_ops.workbench_monitor import observe_projects

    service, project, application = setup
    store = service.operations[project.id]
    events = []
    task = {"backend": "local", "local_run_id": "run1", "task_id": "same", "status": "running"}

    def call(action, args):
        if action == "tasks":
            return {"tasks": [task]}
        if task["local_run_id"] == "run2":
            raise OSError("status unavailable")
        return {"status": "ok"}

    def emit(kind, data):
        current = store.monitor_records(["same"]).get("same")
        events.append((kind, current.payload if current else None))

    application.call = call
    service.emit = emit
    observe_projects(service)
    assert events[0][0] == "task.updated"
    assert events[0][1] and events[0][1]["last_success_at"]
    task["local_run_id"] = "run2"
    observe_projects(service)
    assert len(events) == 2
    assert events[-1][0] == "monitor.error"
    assert "last_success_at" not in events[-1][1]
    assert events[-1][1]["error"] == "status unavailable"
    service.close()


def test_restart_marks_unknown_submit_and_does_not_resubmit(setup):
    service, project, application = setup
    operation_id = "a" * 32
    store = service.operations[project.id]
    store.update(operation_id, status="running", action="submit", task_id="uncertain")
    store.recover()
    payload = store.get(operation_id)
    assert payload["status"] == "uncertain"
    assert payload["error"]["reconcile_required"] is True
    assert not application.calls
    service.close()


def test_history_over_one_thousand_recovers_only_interrupted_work(setup):
    service, project, _ = setup
    store = service.operations[project.id]
    for n in range(1001):
        store.update(f"{n:032x}", status="completed", action="status")
    store.update("f" * 32, status="accepted", action="cancel")
    store.recover()
    assert store.get("f" * 32)["status"] == "uncertain"
    assert store.get("0" * 32)["status"] == "completed"
    service.close()


def test_second_workbench_preserves_live_submission(setup):
    service, project, application = setup
    store = service.operations[project.id]
    try:
        receipt = service.enqueue(project, "live", "submit", {})
        OperationStore(store.store, project.id).recover()
        assert store.get(receipt["operation_id"])["status"] in {"accepted", "running"}
    finally:
        application.gate.set()
        service.close()


def test_task_list_batches_monitor_reads_by_project(setup, monkeypatch):
    service, project, app = setup
    backend = service.operations[project.id].store
    batches = []
    read_page = backend.read_scope_recent_page

    def read(scope, **options):
        if scope == "workbench_monitor":
            batches.append(len(options["entity_ids"]))
            assert not options["include_total"]
        return read_page(scope, **options)

    def listing(action, arguments):
        return {"tasks": [{"task_id": str(n)} for n in range(205)]}

    backend.compare_and_set(DurableStateWriteRequest(
        key=DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":144"),
        schema_ref="chem_compute.workbench.monitor.v1", expected_revision=0,
        payload={"task_id": "144", "stale": True}, recorded_at=datetime.now(UTC),
    ))
    monkeypatch.setattr(backend, "read_scope_recent_page", read)
    monkeypatch.setattr(app, "call", listing)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        result = client.get(f"/api/projects/{project.id}/tasks/").json()
        assert result["tasks"][144]["monitor"]["task_id"] == "144"
        assert "monitor" not in result["tasks"][143]
    assert batches == [100, 100, 5]


def test_task_monitor_preserves_last_failed_observation_on_list_and_detail(setup, monkeypatch):
    service, project, app = setup
    now = datetime.now(UTC)
    backend = service.operations[project.id].store
    backend.compare_and_set(DurableStateWriteRequest(
        key=DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":one"),
        schema_ref="chem_compute.workbench.monitor.v1", expected_revision=0,
        payload={"task_id": "one", "stale": True, "last_attempt_at": now.isoformat()}, recorded_at=now,
    ))

    def listing(action, arguments):
        row = {"task_id": "one", "scheduler": {
            "observed_at": now.isoformat(), "query_status": "failed", "stale": True,
        }}
        return {"task": row} if arguments.get("task_id") else {"tasks": [row]}

    monkeypatch.setattr(app, "call", listing)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        detail = client.get(base + "one").json()["task"]
        row = client.get(base).json()["tasks"][0]
        assert detail["monitor"] == row["monitor"]
        assert detail["scheduler"] == row["scheduler"]
        assert row["scheduler"]["stale"] is True


def test_sse_cursor_gap_requests_snapshot_and_keeps_project_identity(setup):
    service, project, _ = setup
    initial = service.event_snapshot(None)[0]
    service.emit("file.changed", {"project_id": project.id, "path": "INCAR", "hash": "new"})
    event = service.event_snapshot(initial["id"])[0]
    assert event["data"]["project_id"] == project.id
    assert event["event"] == "file.changed"
    assert service.event_snapshot(event["id"]) == []
    service.emit("task.updated", {"project_id": project.id})
    assert [item["event"] for item in service.event_snapshot(initial["id"])] == [
        "file.changed", "task.updated",
    ]
    for _ in range(513):
        service.emit("task.updated", {"project_id": project.id})
    assert service.event_snapshot(initial["id"])[0]["event"] == "snapshot"
    assert service.event_snapshot("previous-instance:1")[0]["event"] == "snapshot"
    service.close()


def test_monitor_outage_does_not_hide_authoritative_tasks(setup, monkeypatch):
    service, project, app = setup

    def listing(action, arguments):
        row = {"task_id": "one", "stage": "running", "scheduler": {"job_id": "35"}}
        return {"task": row} if arguments.get("task_id") else {"tasks": [row]}

    def unavailable(ids):
        raise OSError("database offline")

    monkeypatch.setattr(app, "call", listing)
    monkeypatch.setattr(service.operations[project.id], "monitor_records", unavailable)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        detail = client.get(base + "one").json()["task"]
        assert client.get(base).json()["tasks"] == [detail]
        assert detail["task_id"] == "one"
        assert detail["stage"] == "running"
        assert detail["monitor"]["stale"] and detail["monitor"]["status"] == "unknown"


def test_task_cancel_never_expands_into_batch_and_retains_uncertain_receipt(setup):
    service, project, application = setup
    calls = []

    def call(action, arguments):
        if action == "tasks":
            return {"tasks": []}
        calls.append((action, arguments["task_id"], arguments["job_id"]))
        return {"status": "cancel_unconfirmed", "scheduler_accepted": None}

    application.call = call
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/chosen/cancel"
        body = {"job_id": "123_4", "request_id": "cancel-member"}
        expanded = {**body, "tasks": [{"task_id": "unrelated", "job_id": "123_7"}]}
        rejected = client.post(url, json={"arguments": expanded})
        assert rejected.status_code == 400
        assert not calls
        receipt = client.post(url, json={"arguments": body}).json()
        # The browser can reconstruct the read-only receipt URL if POST's response is lost.
        handle = hashlib.sha256(f"{project.id}:{body['request_id']}".encode()).hexdigest()[:32]
        lookup = client.get(f"/api/operations/{handle}?project_id={project.id}").json()
        assert lookup["operation_id"] == receipt["operation_id"]
        retry = client.post(url, json={"arguments": body}).json()
        assert retry["operation_id"] == receipt["operation_id"]
    assert calls == [("cancel", "chosen", "123_4")]
    reopened = OperationStore(service.operations[project.id].store, project.id)
    final = reopened.get(receipt["operation_id"])
    assert final["status"] == "uncertain"
    assert final["result"]["status"] == "cancel_unconfirmed"


@pytest.mark.parametrize("action", ["submit", "cancel", "collect", "recover"])
def test_reopened_task_reuses_inflight_operation_without_disabling_other_tasks(setup, action):
    service, project, application = setup
    store = OperationStore(service.operations[project.id].store, project.id)

    def listing(name, arguments):
        assert name == "tasks"
        rows = [{"task_id": task_id, "available_actions": [action, "status"], "can_submit": True,
                 "action_reasons": {"prepare": "already prepared"}} for task_id in ("first", "other")]
        return {"task": rows[0]} if arguments.get("task_id") else {"tasks": rows}

    application.call = listing
    # The browser closed after enqueue but before the POST response arrived.
    receipt, _ = store.accept(action, "first", {})
    handle = receipt["operation_id"]
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        first, other = client.get(base).json()["tasks"]
        assert first["pending_operations"][action] == {"operation_id": handle, "status": "accepted"}
        assert "重复" in first["action_reasons"][action]
        assert first["action_reasons"]["prepare"] == "already prepared"
        assert "status" not in first["action_reasons"]
        assert action not in other["action_reasons"] and "pending_operations" not in other
        assert store.transition_accepted(handle, status="running")
        detail = client.get(base + "first").json()["task"]
        assert detail["pending_operations"][action] == {"operation_id": handle, "status": "running"}
        store.update(handle, status="completed")
        refreshed = client.get(base + "first").json()["task"]
        assert action not in refreshed["action_reasons"] and "pending_operations" not in refreshed


def test_collection_preview_is_read_only_and_bound_to_current_task_output(setup):
    service, project, application = setup
    output = project.root / "calc" / "01" / "OUTCAR"
    output.parent.mkdir(parents=True)
    original = b"z" * 65535 + "跨块末行完成\n".encode()
    output.write_bytes(original)
    digest = hashlib.sha256(original).hexdigest()
    record = {"task_id": "one", "project_root": str(project.root), "calculation_id": "a",
              "context": {"workdir": str(project.root / "calc")},
              "output_origin": "collected", "output_identity": {
                  "01/OUTCAR": {"sha256": digest, "bytes": len(original)},
                  "POTCAR": {"sha256": digest, "bytes": len(original)},
              }}
    application.task = lambda task: record if task == "one" else None
    project.files.max_file_bytes = 32
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/one/outputs/01/OUTCAR"
        params = {"sha256": digest, "calculation_id": "a"}
        preview = client.get(url, params=params)
        assert preview.status_code == 200, preview.text
        data = preview.json()
        assert data["sha256"] == digest and data["bytes"] == len(original)
        assert data["truncated"] and data["text"].endswith("末行完成\n") and len(data["text"]) <= 16384
        assert client.post(url, params=params).status_code == 405
        assert client.get(url.replace("/one/", "/other/"), params=params).status_code == 404
        assert client.get(url.replace("01/OUTCAR", "POTCAR"), params=params).status_code == 403
        assert client.get(url.replace("01/OUTCAR", "unknown"), params=params).status_code == 404
        assert client.get(url, params={**params, "calculation_id": "b"}).status_code == 409
        assert client.get(url, params={**params, "sha256": "0" * 64}).status_code == 409
        output.write_bytes(b"secret!!" + original[8:])
        changed = client.get(url, params=params)
        assert changed.status_code == 409 and "secret" not in changed.text
        output.unlink()
        target = project.root / "other"
        target.write_bytes(original)
        output.symlink_to(target)
        assert client.get(url, params=params).status_code >= 400
        record["context"]["workdir"] = str(project.root.parent / "other")
        assert client.get(url, params=params).status_code >= 400
        assert all(name == "tasks" for name, _ in application.calls)


def test_output_preview_refuses_binary_and_revalidation_race(setup):
    service, project, application = setup
    path = project.root / "job.log"
    calls = 0
    record = {"task_id": "one", "project_root": str(project.root), "calculation_id": "first",
              "context": {"workdir": str(project.root)}, "output_origin": "collected"}

    def task(_task_id):
        nonlocal calls
        calls += 1
        return record if calls == 1 else {**record, "calculation_id": "next"}

    application.task = task
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/one/outputs/job.log"
        for content, code in ((b"not text\0", 400), (b"old calculation", 409)):
            calls = 0
            path.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            record["output_identity"] = {"job.log": {"sha256": digest, "bytes": len(content)}}
            response = client.get(url, params={"sha256": digest, "calculation_id": "first"})
            assert response.status_code == code
            assert content not in response.content


def test_recovery_policy_is_an_explicit_operation_not_a_parent_default(setup):
    service, project, application = setup
    application.task = lambda task_id: {"context": {"engine": "vasp",
        "selective_dynamics_policy": {"source": "parent"}}}
    base = {"recovery_mode": "final_geometry", "incar_overrides": {"NSW": 60},
            "new_task_id": "next", "request_id": "recovery"}
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/selected/recover"
        first = client.post(url, json={"arguments": base}).json()
        assert client.post(url, json={"arguments": base}).json()["operation_id"] == first["operation_id"]
        changed = {**base, "selective_dynamics_policy": None}
        assert client.post(url, json={"arguments": changed}).status_code == 400
        for key, policy in (("null", None), ("new", {"source": "explicit"})):
            args = {**base, "selective_dynamics_policy": policy, "request_id": key}
            assert client.post(url, json={"arguments": args}).status_code == 202
    by_id = {args["request_id"]: args for action, args in application.calls if action == "recover"}
    assert set(by_id) == {"recovery", "null", "new"}
    assert "selective_dynamics_policy" not in by_id["recovery"]
    assert by_id["null"]["selective_dynamics_policy"] is None
    assert by_id["new"]["selective_dynamics_policy"] == {"source": "explicit"}
    for arguments in by_id.values():
        assert arguments["incar_overrides"] == {"NSW": 60}
        assert arguments["new_task_id"] == "next"


@pytest.mark.parametrize("source", [{"task_id": "same"}, {"source_path": "run.out"}])
def test_analysis_views_rebind_current_project_and_orca_without_array_upload(setup, source):
    from chem_compute_ops.project_analysis import ProjectAnalysisService

    service, project, _ = setup
    path = project.root / "run.out"
    path.write_bytes(b"A")
    atoms = {"atomnos": [1], "atomcoords": [[[0, 0, 0]]]}
    record = {"task_id": "same", "context": {"engine": "orca"}, "analysis_id": "A",
              "operation_results": {"analyze": {"analysis_result": {"cclib": {"data": atoms}}}}}
    calls = []

    def reader(name, raw):
        calls.append((name, raw))
        return {"data": atoms, "source": {}}

    project.analysis = ProjectAnalysisService(project.files, readers={"orca": ("1", reader)},
                                              read_task=lambda key: record if key == "same" else None)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/analysis"
        imported = "source_path" in source
        request = {"operation": "import", "engine": "orca"} if imported else {"operation": "from_task"}
        result = client.post(url, json={**request, **source}).json()
        binding = result["analysis_binding"]
        assert binding["engine"] == "orca"
        body = {"operation": "scene", "analysis_binding": binding}
        scene = client.post(url, json=body)
        assert scene.json()["result"]["frames"] == atoms["atomcoords"]
        assert len(calls) == int(imported)
        for conflict in ({"analysis_binding": {**binding, "project_id": "another"}},
                         {"path": "other"}, {"engine": "gaussian"}, {"document": {"data": atoms}}):
            assert client.post(url, json={**body, **conflict}).status_code == 400
        record["analysis_id"] = "B"
        path.write_bytes(b"B")
        drift = client.post(url, json={**body, "output_path": "new.json"})
        assert drift.status_code == 400 and not (project.root / "new.json").exists()


def test_interrupted_recovery_remains_visible_for_exact_parent_and_child(setup, monkeypatch):
    service, project, application = setup
    record = {"task_id": "one", "calculation_id": "calc.first", "project_root": str(project.root),
              "available_actions": ["recover"], "engine": "orca", "context": {"engine": "orca"}}
    rows = [record, {**record, "task_id": "peer"}]
    application.task = lambda key: record if key == "one" else None
    application.call = lambda action, args: {"tasks": [dict(row) for row in rows]}
    queued = []
    monkeypatch.setattr(service, "start", lambda: None)
    monkeypatch.setattr(service._executor, "submit", lambda *args: queued.append(args))
    store = service.operations[project.id]
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        url = base + "one/recover"
        request = {"parent_calculation_id": "calc.first",
                   "arguments": {"recovery_mode": "original", "request_id": "one-recovery"}}
        receipt = client.post(url, json=request).json()
        handle = receipt["operation_id"]
        child = "workbench-" + handle[:16]
        assert queued[0][-1]["new_task_id"] == child
        store.update(handle, status="running", owner_pid=None)
        store.recover()
        assert store.get(handle)["status"] == "uncertain"
        refreshed, peer = client.get(base).json()["tasks"]
        assert "pending_operations" not in refreshed
        assert "uncertain_recoveries" not in peer
        assert refreshed.get("uncertain_recoveries") == [
            {"operation_id": handle, "status": "uncertain", "new_task_id": child}]
        assert client.post(url, json=request).json()["operation_id"] == handle
        assert len(queued) == 1
        record["calculation_id"] = "calc.changed"
        assert "uncertain_recoveries" not in client.get(base).json()["tasks"][0]
        assert client.post(url, json={**request, "arguments": {"request_id": "later"}}).status_code == 400
        record["calculation_id"] = "calc.first"
        separate = {"request_id": "explicit", "new_task_id": "manual-child", "recovery_mode": "original"}
        explicit = client.post(url, json={**request, "arguments": separate})
        assert explicit.status_code == 202 and len(queued) == 2
        assert explicit.json()["new_task_id"] == "manual-child"
        record["calculation_id"] = "changed-in-queue"
        worker, *args = queued[1]
        application.call = lambda *a: pytest.fail("queued work retargeted to a different parent")
        worker(*args)
        assert store.get(explicit.json()["operation_id"])["result"]["blockers"] == ["recovery_parent_changed"]


def test_recovery_rechecks_each_scheduler_member_when_work_leaves_queue(setup, monkeypatch):
    service, project, application = setup
    jobs = ["510_1", "510_2"]
    rows = {job: {"JobId": job, "JobState": "COMPLETED"} for job in jobs}
    sample = {"job_ids": jobs, "scheduler_states": ["COMPLETED", "COMPLETED"], "scheduler_identity_verified": True,
              "scheduler": {"jobs": {"lookup_by_job": rows}}}
    record = {"task_id": "one", "calculation_id": "calc.first", "context": {"engine": "orca"},
              "job_ids": jobs, "scheduler_terminal_confirmed": True, "last_observation": sample}
    application.task = lambda key: record
    application.call = lambda *a: pytest.fail("member resumed during queue wait")
    queued = []
    monkeypatch.setattr(service, "start", lambda: None)
    monkeypatch.setattr(service._executor, "submit", lambda *args: queued.append(args))
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/one/recover"
        request = {"parent_calculation_id": "calc.first", "arguments": {"request_id": "one-recovery"}}
        receipt = client.post(url, json=request).json()
        sample["scheduler_states"][1] = rows["510_2"]["JobState"] = "RUNNING"
        assert client.post(url, json={"arguments": {"request_id": "other"}}).status_code == 400
        assert len(queued) == 1
        worker, *args = queued[0]
        worker(*args)
        result = service.operations[project.id].get(receipt["operation_id"])["result"]
        assert result["blockers"] == ["scheduler_members_not_terminal_confirmed"]


def test_preparation_explicit_request_reuses_only_matching_submission(setup, monkeypatch):
    service, project, application = setup
    queued = []
    monkeypatch.setattr(service, "start", lambda: None)
    monkeypatch.setattr(service._executor, "submit", lambda *args: queued.append(args))
    args = {"input_path": "INCAR", "request_id": "prepare-once", "settings": {"a": 1, "b": 2}}
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/"
        request = {"engine": "vasp", "arguments": args}
        first = client.post(url, json=request)
        assert first.status_code == 202
        receipt = first.json()
        same = client.post(url, json={**request, "arguments": {**args, "settings": {"b": 2, "a": 1}}})
        assert same.status_code == 202 and same.json() == receipt
        top = {**request, "request_id": args["request_id"],
               "arguments": {key: value for key, value in args.items() if key != "request_id"}}
        assert client.post(url, json=top).json() == receipt
        project.defaults["engine"] = "vasp"
        assert client.post(url, json={"arguments": args}).json() == receipt
        project.defaults["engine"] = "orca"
        assert client.post(url, json={"arguments": args}).status_code == 409
        assert client.post(url, json={**request, "request_id": "different"}).status_code == 400
        another = OperationStore(service.operations[project.id].store, "other-project")
        other, accepted = another.accept("prepare", receipt["task_id"], {**args, "engine": "vasp"})
        assert accepted and other["operation_id"] != receipt["operation_id"]
        for change in ({"engine": "orca"}, {"task_id": "explicit"},
                       {"arguments": {**args, "input_path": "other/INCAR"}},
                       {"arguments": {**args, "settings": {"a": 2, "b": 1}}}):
            conflict = client.post(url, json={**request, **change})
            assert conflict.status_code == 409 and conflict.json()["error"] == "request_identity_conflict"
        assert len(queued) == 1 and not application.calls
        worker, *values = queued[0]
        worker(*values)
        replay = client.post(url, json=request).json()
        assert replay["operation_id"] == receipt["operation_id"] and replay["status"] == "completed"
        assert replay["task_id"] == receipt["task_id"] and len(queued) == 1
        assert [action for action, _ in application.calls] == ["prepare"]
        plain = {"engine": "vasp", "arguments": {"input_path": "INCAR"}}
        a, b = (client.post(url, json=plain).json() for _ in range(2))
        assert a["operation_id"] != b["operation_id"] and a["task_id"] != b["task_id"]
        assert len(queued) == 3


def test_recent_preparations_are_bounded_read_only_and_exclude_private_arguments(setup, monkeypatch):
    service, project, app = setup
    # Isolate endpoint calls from the independent background monitor.
    monkeypatch.setattr(service, "start", lambda: None)
    owner = service.operations[project.id]
    other = OperationStore(owner.store, "another-project")
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        for index in range(14):
            receipt, _ = owner.accept("prepare", f"task-{index}", {"request_id": f"private-{index}"})
            owner.update(receipt["operation_id"], status="completed", result={
                "status": "prepared", "task_id": f"task-{index}", "check_id": f"check-{index}",
                "calculation_id": f"calc-{index}", "resources": {"note": "private-args"},
            })
        owner.accept("check", "check-only", {})
        owner.accept("prepare", "still-pending", {})
        other.accept("prepare", "foreign", {})
        response = client.get(f"/api/projects/{project.id}/preparations/")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        data = response.json()
        assert data["project_root"] == str(project.root) and data["project_id"] == project.id
        rows = data["receipts"]
        assert len(rows) == 12 and rows[0]["status"] == "accepted"
        assert [row["task_id"] for row in rows[1:]] == [f"task-{i}" for i in range(13, 2, -1)]
        assert rows[1]["result"]["check_id"] == "check-13"
        for marker in ("private", "operation_id", "request_id", "owner_pid", "foreign", "check-only"):
            assert marker not in response.text
        assert not app.calls


def test_loaded_document_views_use_only_the_version_opened_in_this_project(setup):
    from chem_compute_ops.project_analysis import ProjectAnalysisService

    service, project, _ = setup
    project.analysis = ProjectAnalysisService(project.files)
    path = project.root / "history.json"
    path.write_text('{"sample": "A"}')
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/analysis"
        loaded = client.post(url, json={"operation": "load", "path": path.name}).json()
        binding = {"project_id": project.id, "path": path.name, "sha256": loaded["sha256"]}
        body = {"operation": "export_data", "path": path.name, "output_path": "copy.json"}
        for bad in ({"project_id": "other"}, {"path": "other.json"}):
            response = client.post(url, json={**body, "document_binding": {**binding, **bad}})
            assert response.status_code == 400
        path.write_text('{"sample": "B"}')
        stale = client.post(url, json={**body, "document_binding": binding})
        assert stale.status_code == 400 and stale.json()["error"] == "analysis_document_changed_reopen"
        assert not (project.root / "copy.json").exists()
        current = client.post(url, json={"operation": "load", "path": path.name}).json()
        binding["sha256"] = current["sha256"]
        assert client.post(url, json={**body, "document_binding": binding}).status_code == 200
        assert project.analysis.execute({"operation": "load", "path": "copy.json"})["document"] == {"sample": "B"}
        assert client.post(url, json={**body, "output_path": "classic.json"}).status_code == 200


def test_task_download_checks_whole_file_membership_and_limits(setup):
    service, project, application = setup
    data = b"header\x00" + b"-" * 20000 + b"end"
    file = project.root / "01" / "OUTCAR"
    file.parent.mkdir()
    file.write_bytes(data)
    fact = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    record = {"task_id": "one", "project_root": str(project.root), "calculation_id": "current",
              "context": {"workdir": str(project.root)}, "output_origin": "local_import",
              "output_identity": {"01/OUTCAR": fact, "POTCAR": fact}}
    application.task = lambda task: record if task == "one" else None
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/one/outputs/01/OUTCAR"
        params = {"sha256": fact["sha256"], "calculation_id": "current", "download": "1"}
        response = client.get(url, params=params)
        assert response.content == data
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["content-disposition"].endswith("OUTCAR")
        assert client.get(url, params={**params, "download": "0"}).status_code == 400
        assert client.get(url.replace("01/OUTCAR", "POTCAR"), params=params).status_code == 403
        assert client.get(url, params={**params, "calculation_id": "old"}).status_code == 409
        file.write_bytes(b"drift!" + data[6:])
        changed = client.get(url, params=params)
        assert changed.status_code == 409 and b"drift!" not in changed.content
        file.write_bytes(data)
        project.files.max_file_bytes = len(data) - 1
        assert client.get(url, params=params).status_code == 413
        project.files.max_file_bytes = len(data)
        calls = iter((record, {**record, "calculation_id": "next"}))
        application.task = lambda task: next(calls)
        assert client.get(url, params=params).status_code == 409


def test_plot_revision_reads_original_bytes_without_restoring(setup):
    import json

    service, project, _ = setup
    path = "one.json"
    plot = {"schema_version": "chem.compute.scientific-plot.v1", "figure_id": "test", "title": "First",
            "kind": "line", "x_axis": {"label": "Step"}, "y_axis": {"label": "Energy", "unit": "eV"},
            "datasets": [{"dataset_id": "a", "label": "Curve A", "points": [{"x": 1, "y": -2}],
                          "y_unit": "eV", "source": {"task_id": "old"}}]}
    raw = json.dumps(plot, indent=3).encode() + b"\n"
    (project.root / path).write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/plots"
        assert client.post(url, json={"operation": "save", "path": path, "base_sha256": sha,
                                      "document": {**plot, "title": "New"}}).status_code == 200
        versions = project.files.list_revisions(path)
        current = (project.root / path).read_bytes()
        old = next(item for item in versions if item["sha256"] == sha)
        request = {"operation": "read_revision", "path": path, "revision_id": old["id"], "sha256": sha}
        response = client.post(url, json=request)
        assert response.status_code == 200 and response.content == raw
        assert client.post(url, json={**request, "sha256": "f" * 64}).status_code == 409
        assert client.post(url, json={**request, "path": "unrelated.json"}).status_code == 404
        assert client.post(url, json={**request, "revision_id": "missing"}).status_code == 404
        assert project.files.list_revisions(path) == versions
        assert (project.root / path).read_bytes() == current
