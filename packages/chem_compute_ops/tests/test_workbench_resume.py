"""Restart and observation boundaries. No scheduler or solver is contacted."""

import hashlib
import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest
from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
from chem_compute_ops.workbench_monitor import observe_projects
from chem_compute_ops.workbench_service import TASK_SCOPE, WorkbenchProject, WorkbenchService


@pytest.fixture
def bench(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    monitor = tmp_path / "background-monitors" / "m1"
    monitor.mkdir(parents=True)
    store = SqliteDurableStateStore(database_path=tmp_path / "test.sqlite3")
    calls = []
    context = {"target": "fixture", "engine": "vasp", "backend": "remote", "remote_workdir": "/jobs/a"}
    task = {"task_id": "relax", "stage": "running", "job_ids": ["41"], **context, "context": context}

    def call(action, arguments):
        if action == "tasks":
            return {"tasks": [task]}
        calls.append(action)
        return {"status": "ok"}

    app = SimpleNamespace(call=call, authority_context={"evidence_root": str(tmp_path)})
    project = WorkbenchProject(root, None, app)
    services = []

    def start(**options):
        service = WorkbenchService([project], stores={project.id: store}, evidence_root=tmp_path,
                                   static_root=root, **options)
        services.append(service)
        return service

    def save(key, payload):
        old = store.read(key)
        store.compare_and_set(DurableStateWriteRequest(
            key=key, schema_ref=old.schema_ref if old else "fixture.v1", payload=payload,
            expected_revision=old.revision if old else 0, recorded_at=datetime.now(UTC),
        ))

    def component(name, data):
        task["background_monitor"] = {"monitor_id": "m1", "status": "registered"}
        prefix = hashlib.sha256(str(monitor.resolve()).encode()).hexdigest() + ":"
        save(DurableStateKey(scope="background_monitor", entity_id=prefix + name), data)

    key = DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":relax")
    yield SimpleNamespace(root=root, monitor=monitor, store=store, task=task, calls=calls, project=project,
                          start=start, save=save, component=component, key=key)
    for service in services:
        service.close()


@pytest.mark.parametrize("seconds", [None, 1, 86400])
def test_restart_after_two_days_respects_explicit_limit(bench, monkeypatch, seconds):
    import chem_compute_ops.workbench_monitor as observer

    first = bench.start(**({"monitor_deadline_seconds": seconds} if seconds else {}))
    observe_projects(first)
    previous = bench.store.read(bench.key)
    first.close()

    class Tomorrow(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=2)

    monkeypatch.setattr(observer, "datetime", Tomorrow)
    restarted = bench.start()
    observe_projects(restarted)
    row = bench.store.read(bench.key).payload
    assert row["started_at"] == previous.payload["started_at"]
    assert row["run"] == previous.payload["run"]
    assert row["status"] == ("paused_deadline" if seconds else "observing")
    assert bench.calls == ["status"] * (1 if seconds else 2)


@pytest.mark.parametrize("source", ["state", "settings", "stop", "heartbeat", "receipt", "task"])
def test_restart_respects_worker_and_stop_signals(bench, source):
    now = datetime.now(UTC).isoformat()
    bench.component("state.json", {"monitor_id": "m1", "status": "stopped" if source == "state" else "monitoring"})
    if source == "settings":
        bench.component("settings.json", {"revision": 2, "stop_requested": True})
    elif source == "stop":
        (bench.monitor / "stop").touch()
    elif source == "heartbeat":
        bench.component("process.json", {"pid": os.getpid()})
        bench.component("heartbeat.json", {"monitor_id": "m1", "heartbeat_at": now, "pid": os.getpid()})
    elif source == "receipt":
        bench.save(bench.key, {"status": "stopped", "run": {"job_ids": ["41"], "target": "fixture"}})
    elif source == "task":
        bench.task["background_monitor"]["status"] = "stop_requested"
    observe_projects(bench.start())
    assert not bench.calls
    if source == "heartbeat":
        assert bench.store.read(bench.key).payload["status"] == "external_worker_active"
    if source == "receipt":
        assert bench.store.read(bench.key).payload["status"] == "stopped"


def test_worker_deadline_can_resume_only_after_worker_state_renewal(bench):
    now = datetime.now(UTC)
    state = {"monitor_id": "m1", "project_root": str(bench.root), "status": "expired",
             "deadline": (now - timedelta(days=1)).timestamp(), "settings": {"poll_seconds": 180}}
    bench.component("state.json", state)
    service = bench.start()
    observe_projects(service)
    assert not bench.calls
    assert bench.store.read(bench.key).payload["status"] == "paused_deadline"
    bench.component("state.json", dict(state, status="starting", deadline=(now + timedelta(hours=1)).timestamp()))
    bench.component("heartbeat.json", {"monitor_id": "m1", "heartbeat_at": now.isoformat(), "pid": os.getpid()})
    bench.component("process.json", {"pid": os.getpid() + 1})
    observe_projects(bench.start())
    assert bench.calls == ["status"]
    assert bench.store.read(bench.key).payload["status"] == "observing"


def test_reregistered_job_does_not_inherit_stale_monitor(bench):
    service = bench.start()
    bench.project.application.task = lambda task_id: dict(bench.task, job_ids=["42"])
    observe_projects(service)
    assert not bench.calls and not bench.store.read(bench.key)
    bench.task["job_ids"] = ["42"]
    observe_projects(service)
    assert bench.calls == ["status"]
    assert bench.store.read(bench.key).payload["run"]["job_ids"] == ["42"]


@pytest.mark.parametrize("failure", ["state_link", "directory_link", "array", "deadline", "rebound"])
def test_untrusted_or_rebound_worker_record_cannot_resume_a_task(bench, failure):
    bench.task["background_monitor"] = {"monitor_id": "m1", "status": "registered"}
    state = bench.monitor / "state.json"
    if failure == "state_link":
        state.symlink_to(bench.root / "missing")
    elif failure == "directory_link":
        bench.monitor.rmdir()
        bench.monitor.symlink_to(bench.root, target_is_directory=True)
    elif failure == "array":
        state.write_text("[]")
    elif failure == "deadline":
        state.write_text(json.dumps({"monitor_id": "m1", "deadline": "invalid"}))
    else:
        bench.project.application.task = lambda task_id: dict(bench.task, background_monitor={"monitor_id": "m2"})
    service = bench.start()
    observe_projects(service)
    assert not bench.calls and not bench.store.read(bench.key)
    if failure != "rebound":
        assert service.events[-1]["event"] == "monitor.error"


@pytest.mark.parametrize("action", ["submit", "cancel", "prepare"])
def test_same_request_has_one_operation_across_two_instances(bench, action):
    services = [bench.start(), bench.start()]

    def enqueue(i):
        return services[i % 2].enqueue(bench.project, "relax", action, {"request_id": "same"})

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(enqueue, range(20)))
    for service in services:
        service.close()
    assert len({row["operation_id"] for row in receipts}) == 1
    assert bench.calls == [action]
    with pytest.raises(ValueError, match="request_identity_conflict"):
        bench.start().enqueue(bench.project, "relax", action, {"request_id": "same", "input": "new"})
    with pytest.raises(ValueError, match="invalid_request_id"):
        bench.start().enqueue(bench.project, "relax", action, {"request_id": "  "})


@pytest.mark.parametrize("drift", [{"task_id": "other"}, {"project_root": "foreign"},
                                    {"event_id": "other"}, {"project_root_sha256": "f" * 64}])
def test_overview_keeps_valid_rows_without_cross_project_or_event_rebinding(bench, drift):
    prefix = hashlib.sha256(str(bench.root).encode()).hexdigest()
    for task_id, fields in [("a", drift), ("b", {})]:
        key = DurableStateKey(scope=TASK_SCOPE, entity_id=prefix + ":" + task_id)
        record = {**bench.task, "task_id": task_id, "project_root": str(bench.root),
                  "event_id": "original", **fields}
        bench.save(key, {"record": record, "event_id": "original"})
    overview = bench.start().task_overview()
    assert [row["task_id"] for row in overview["tasks"]] == ["b"]
    assert overview["project_errors"][0]["error"] in {
        "task_record_project_mismatch", "task_authority_event_identity_invalid",
    }


def test_shared_monitor_list_reads_once_but_checks_each_job_and_refreshes(bench, monkeypatch):
    import chem_compute_ops.workbench_monitor as observer

    jobs = ["41", "42", "43"]
    paths = ["/jobs/a", "/jobs/b", "/jobs/c"]
    points = [dict(job_id=job, workdir=path, allocation_epoch="first", max_force_ev_per_ang=index + 0.1)
              for index, (job, path) in enumerate(zip(jobs, paths, strict=True))]
    state = dict(monitor_id="m1", project_root=str(bench.root),
                 settings=dict(monitor_kind="vasp", target="fixture", job_ids=jobs, workdirs=paths),
                 last_summary=dict(status="completed", observed_at=datetime.now(UTC).isoformat(),
                                   scientific_progress=points))
    bench.component("state.json", state)
    tasks = [dict(bench.task, task_id="run" + job, job_ids=[job], remote_workdir=path,
                  context=dict(bench.task["context"], remote_workdir=path),
                  scheduler=dict(job_id=job, allocation_epoch="first"))
             for job, path in zip(jobs, paths, strict=True)]
    tasks[1]["scheduler"]["allocation_epoch"] = "second"
    bench.project.application.call = lambda *_: {"tasks": tasks}
    service = bench.start()
    reads = []
    component = observer._component

    def observe(store, directory, name):
        reads.append(name)
        if unavailable:
            raise OSError("test monitor interrupted")
        return component(store, directory, name)

    monkeypatch.setattr(observer, "_component", observe)

    def page():
        reads.clear()
        rows = service.call(bench.project, "tasks", {"view": "full"})["tasks"]
        assert reads == ["state.json", "settings.json"]
        assert "scientific_progress" not in rows[1]
        return [rows[i]["scientific_progress"] for i in (0, 2)]

    unavailable = True
    rows = service.call(bench.project, "tasks", {"view": "full"})["tasks"]
    assert len(rows) == 3 and all("scientific_progress" not in row for row in rows)
    assert reads == ["state.json"]
    unavailable = False
    previous = page()
    assert [item["max_force_ev_per_ang"] for item in previous] == [0.1, 2.1]
    points[0]["max_force_ev_per_ang"] = 0.7
    bench.component("state.json", state)
    assert page()[0]["max_force_ev_per_ang"] == 0.7
    assert previous[0]["max_force_ev_per_ang"] == 0.1
    bench.component("settings.json", {"stop_requested": True})
    assert all(item["stale"] for item in page())


def test_progress_only_for_exact_workdir_job_and_project(bench):
    point = {"job_id": "41", "workdir": "/jobs/a", "max_force_ev_per_ang": 0.52,
             "active_max_force_ev_per_ang": 0.036, "active_max_force_atom_1based": 3,
             "latest_force_block_complete": True, "force_criterion_status": "above",
             "active_force_trend": {"label": "falling", "recent_ev_per_ang": [6, 5, 4, 3, 2, 1]},
             "log": "private"}
    state = {"monitor_id": "m1", "project_root": str(bench.root),
             "settings": {"monitor_kind": "vasp", "target": "fixture", "job_ids": ["41"],
                          "workdirs": ["/jobs/a"]},
             "last_summary": {"scientific_progress": [dict(point, job_id="42"), point]}}
    bench.component("state.json", state)
    prefix = hashlib.sha256(str(bench.root).encode()).hexdigest()
    bench.save(DurableStateKey(scope=TASK_SCOPE, entity_id=prefix + ":relax"), {"record": bench.task})
    service = bench.start()
    row, = service.task_overview()["tasks"]
    progress = row["scientific_progress"]
    assert progress == service.call(bench.project, "tasks", {"view": "full"})["tasks"][0]["scientific_progress"]
    assert "scientific_progress" not in bench.task and "private" not in json.dumps(progress)
    assert progress["active_max_force_ev_per_ang"] == 0.036
    assert progress["max_force_ev_per_ang"] == 0.52
    assert progress["active_force_trend"]["recent_ev_per_ang"] == [5, 4, 3, 2, 1]
    assert not row["scientific_qualification_passed"]
    for raw in ({"WorkDir": "/jobs/b"}, {"StartTime": "new"}):
        bench.task["last_observation"] = {"scheduler": {"jobs": {"lookup_by_job": {"41": raw}}}}
        bench.component("state.json", dict(state, last_summary={"scientific_progress": [
            dict(point, allocation_epoch="old"),
        ]}))
        assert "scientific_progress" not in service.call(bench.project, "tasks", {"view": "full"})["tasks"][0]
    del bench.task["last_observation"]
    bench.component("state.json", state)
    bench.task["background_monitor"]["monitor_id"] = "../outside"
    assert "scientific_progress" not in service.call(bench.project, "tasks", {"view": "full"})["tasks"][0]
    bench.component("settings.json", {"revision": 2, "settings": dict(state["settings"], job_ids=["42"])})
    assert "scientific_progress" not in service.task_overview()["tasks"][0]
    bench.component("settings.json", {"revision": 0})
    for mismatch in (
        {"project_root": str(bench.root.parent)},
        {"settings": dict(state["settings"], target="other")},
        {"last_summary": {"scientific_progress": [dict(point, workdir="/jobs/b")]}},
        {"last_summary": {"scientific_progress": [dict(point, job_id="141")]}},
        {"last_summary": {"scientific_progress": [point, point]}},
    ):
        bench.component("state.json", {**state, **mismatch})
        row, = service.task_overview()["tasks"]
        assert not row.get("scientific_progress")


def _sample(
    bench: SimpleNamespace, point: Mapping[str, object], *, status: str = "completed",
    stamp: str | None = None, **state: object,
) -> dict[str, Any]:
    stamp = stamp if stamp is not None else datetime.now(UTC).isoformat()
    bench.component("state.json", {
        "monitor_id": "m1", "project_root": str(bench.root),
        "settings": {"monitor_kind": "vasp", "target": "fixture", "job_ids": ["41"],
                     "workdirs": ["/jobs/a"], "poll_seconds": 60},
        "last_summary": {"status": status, "observed_at": stamp, "scientific_progress": [{
            "job_id": "41", "workdir": "/jobs/a", "max_force_ev_per_ang": 3,
            "active_max_force_ev_per_ang": .3, "active_max_force_atom_1based": 2,
            "force_threshold_ev_per_ang": .01, "force_to_threshold_ratio": .02,
            "force_criterion_status": "met", "latest_force_block_complete": True, **point}]},
        **state,
    })
    prefix = hashlib.sha256(str(bench.root).encode()).hexdigest()
    bench.save(DurableStateKey(scope=TASK_SCOPE, entity_id=prefix + ":relax"), {"record": bench.task})
    service = bench.start()
    hub, = service.task_overview()["tasks"]
    listed, = service.call(bench.project, "tasks", {"view": "full"})["tasks"]
    assert listed.get("scientific_progress") == hub.get("scientific_progress")
    progress: dict[str, Any] = hub.get("scientific_progress", {})
    return progress


def test_band_progress_requires_ordered_bound_images_and_preserves_unknowns(bench: SimpleNamespace) -> None:
    rows: list[dict[str, object]] = [
        {"image_id": f"{i:02d}", "started": True, "errors": [], "ionic_step": 1,
         "electronic_step": 3 + i % 2, "completed_ionic_steps": 0, "local_path": "/private"}
        for i in range(1, 9)
    ]
    band = {"scope": "directory_snapshot", "image_sequence_verified": True, "images": rows,
            "intermediate_count": 8, "started_count": 90}
    item: dict[str, object] = {"neb_progress": band}
    sample = _sample(bench, item)["neb_progress"]
    assert len(sample["images"]) == 8 and "local_path" not in str(sample)
    assert sample["images"][0]["completed_ionic_steps"] == 0
    assert not sample["images"][0]["abnormal"]
    rows[-1] = {"image_id": "08", "started": None, "errors": []}
    latest = _sample(bench, item)["neb_progress"]["images"][-1]
    assert latest.get("started") is latest.get("abnormal") is latest.get("completed_ionic_steps") is None
    for broken in ({"images": [*rows[:-1], rows[0]]}, {"intermediate_count": 7},
                   {"image_sequence_verified": False}):
        partial = _sample(bench, {"neb_progress": {**band, **broken}})
        assert "neb_progress" not in partial and partial["max_force_ev_per_ang"] == 3
    assert not _sample(bench, {**item, "workdir": "/jobs/other"})


def test_unavailable_constraint_never_carries_active_reading_or_pass(bench):
    missing = _sample(bench, {"max_force_ev_per_ang": None, "force_mask_warning": "unavailable",
                              "latest_force_block_complete": False})
    assert missing["force_scope"] == "unavailable"
    assert missing["force_criterion_status"] == "unknown" and missing["force_threshold_ev_per_ang"] == .01
    assert not missing.keys() & {"active_max_force_ev_per_ang", "max_force_ev_per_ang", "force_to_threshold_ratio"}
    result = _sample(bench, {"force_mask_warning": "unavailable", "latest_force_block_complete": False,
                             "active_force_trend": {"label": "down", "recent_ev_per_ang": [.7, .3]}})
    assert result["max_force_ev_per_ang"] == 3 and result["force_threshold_ev_per_ang"] == .01
    assert result["force_criterion_status"] == "last_complete_step_only"
    assert not result.keys() & {"active_max_force_ev_per_ang", "active_max_force_atom_1based",
                               "force_to_threshold_ratio", "active_force_trend"}
    fresh = _sample(bench, {})
    assert fresh["force_to_threshold_ratio"] == 30
    assert fresh["force_criterion_status"] == "at_or_above_threshold"
    restored = _sample(bench, {"active_max_force_ev_per_ang": 0})
    assert restored["force_to_threshold_ratio"] == 0
    assert restored["force_criterion_status"] == "below_threshold"


def test_old_failed_and_unclocked_force_windows_are_not_current(bench):
    old = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    for options in ({"stamp": old}, {"stamp":"garbage"}, {"stamp": "2026-01-01"},
                    {"status":"failed"}, {"status":"partial"}, {"stop_requested":True},
                    {"stamp":(datetime.now(UTC) + timedelta(minutes=1)).isoformat()}):
        observed = _sample(bench, {}, **options)
        assert observed["stale"] and observed["force_criterion_status"] == "unknown"
        assert observed["max_force_ev_per_ang"] == 3 and "force_to_threshold_ratio" not in observed
    assert _sample(bench, {}, stamp=old, last_sampled_at=datetime.now(UTC).isoformat())["sampled_at"] == old
    assert not _sample(bench, {})["stale"]


def test_job_reallocation_requires_matching_epoch_even_after_projection_loss(bench):
    bench.task["last_observation"] = {"scheduler": {"jobs": {"lookup_by_job": {"41": {"StartTime": "new"}}}}}
    assert not _sample(bench, {})
    assert not _sample(bench, {"allocation_epoch": "old"})
    assert _sample(bench, {"allocation_epoch":"new"})["active_max_force_ev_per_ang"] == .3


def test_monitor_uses_strict_threshold_and_latest_complete_window(bench):
    equal = _sample(bench, {"active_max_force_ev_per_ang": .01})
    assert equal["force_to_threshold_ratio"] == 1
    assert equal["force_criterion_status"] == "at_or_above_threshold"
    for point in ({"force_threshold_ev_per_ang": False}, {"active_force_available": False},
                  {"active_max_force_ev_per_ang": 3.1}, {"active_max_force_atom_1based": -2},
                  {"active_degrees_of_freedom": 0}, {"latest_force_block_complete": False},
                  {"latest_force_block_complete": None}, {"force_criterion_status": "not_applicable"}):
        observation = _sample(bench, point)
        assert observation["max_force_ev_per_ang"] == 3
        assert "force_to_threshold_ratio" not in observation
        assert observation["force_criterion_status"] not in {"below_threshold", "at_or_above_threshold"}
    scalar = _sample(bench, {"latest_force_block_complete": None, "active_max_force_ev_per_ang": None})
    assert scalar["force_scope"] == "summary_only"
    assert _sample(bench, {}, stamp="no timezone")["sampled_at"] is None


def test_monitor_rejects_unverified_pending_or_stale_project_rows(bench):
    from chem_compute_ops.workbench_monitor import with_scientific_progress

    _sample(bench, {})
    for observation in ({"scheduler_identity_verified": False},
                        {"scheduler": {"jobs": {"lookup_by_job": {"41": {"JobState": "PENDING"}}}}}):
        task = dict(bench.task, last_observation=observation)
        row = {"scientific_progress": {"private": True}, "task_id": "relax"}
        assert with_scientific_progress(bench.project, bench.store, task, row) == {"task_id": "relax"}
        assert "scientific_progress" in row
    assert not _sample(bench, {"target": "elsewhere"})
    assert not _sample(bench, {"scheduler_state": "CONFIGURING"})
    assert _sample(bench, {})["force_to_threshold_ratio"] == 30
    for mismatch in ({"project_root": str(bench.root.parent / "another")},
                     {"scheduler": {"identity_verified": False}},
                     {"scheduler": {"workdir": "/other"}},
                     {"scheduler": {"job_id": "42"}},
                     {"scheduler": {"state": "PENDING"}},
                     {"scheduler": {"allocation_epoch": "new"}},
                     {"last_observation": {"scheduler": {"jobs": {"lookup_by_job": {"41": {"JobId": 42}}}}}}):
        assert not with_scientific_progress(bench.project, bench.store, dict(bench.task, **mismatch), {})


def test_verified_requeue_restarts_sampling_same_job_without_reusing_terminal_receipt(bench):
    from chem_compute_ops.workbench_service import monitor_run

    bench.task.update(calculation_id="same", scheduler_terminal_confirmed=False)
    first = bench.start()
    original = monitor_run(bench.task)
    bench.save(bench.key, {"run": original, "status": "terminal_observed", "error": "previous-attempt"})
    terminal = bench.store.read(bench.key)
    bench.task["scheduler_identity"] = {"job_id": "41", "submit_time": "2025-04-03T15:00:00"}
    observe_projects(first)
    assert not bench.calls  # Late metadata is not a requeue.
    identity = bench.task["scheduler_identity"]
    identity["requeue_verified"] = True
    for mismatch in ({"submit_time": "Unknown"}, {"job_id": "42"}, {"target": "elsewhere"}):
        assert monitor_run({**bench.task, "scheduler_identity": {**identity, **mismatch}}) == original
    first.close()
    restarted = bench.start()
    bench.project.application.task = lambda task_id: bench.task
    observe_projects(restarted)
    current = bench.store.read(bench.key).payload
    assert bench.calls == ["status"]
    assert current["status"] == "observing" and current["run"] != original and not current.get("error")
    assert bench.store.read_revision(bench.key, terminal.revision).payload == terminal.payload
    observe_projects(restarted)
    assert bench.calls == ["status"]  # Do not resample at every tick.
    bench.task["scheduler_identity"]["submit_time"] = "2025-04-04T15:00:00"
    observe_projects(restarted)
    assert bench.calls == ["status", "status"]


@pytest.mark.parametrize("stopped", [True, False])
def test_verified_requeue_cannot_reset_stop_or_extend_requested_deadline(bench, stopped):
    from chem_compute_ops.workbench_service import monitor_run

    expired = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    bench.save(bench.key, {"run": monitor_run(bench.task), "status": "stopped" if stopped else "terminal_observed",
                           "deadline": None if stopped else expired})
    bench.task["scheduler_identity"] = {"job_id": "41", "requeue_verified": True, "submit_time": "2025-04-03T15:00:00"}
    observe_projects(bench.start())
    assert not bench.calls
    assert bench.store.read(bench.key).payload["status"] == ("stopped" if stopped else "paused_deadline")
