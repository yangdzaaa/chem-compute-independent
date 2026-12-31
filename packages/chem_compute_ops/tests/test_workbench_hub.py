from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from chem_compute_cli.workbench import build_service
from chem_compute_core.durable_state import DurableStateKey, DurableStateWriteRequest
from chem_compute_ops.workbench_api import create_workbench_app
from starlette.testclient import TestClient


@pytest.fixture
def hub(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    static = tmp_path / "static"
    static.mkdir()
    (static / "workbench.html").write_text("<!doctype html><title>Hub</title>")
    for key in ("CHEM_COMPUTE_TASK_AUTHORITY_DSN", "CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT",
                "CHEM_COMPUTE_PROJECT_ROOT", "CHEM_COMPUTE_AUTHORITY_DB"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    config = {"evidence_root": str(evidence), "static_root": str(static),
              "projects": [], "instance_id": "hub-test", "runtime_identity": "hub-test"}
    service = build_service(config)
    return service, config


def _seed_record(project, *, target, cpu, task_id="same-task", extra=None):
    prefix = hashlib.sha256(str(project.root).encode()).hexdigest()
    store = project.application.durable_store
    store.compare_and_set(DurableStateWriteRequest(
        key=DurableStateKey(scope="daily_task", entity_id=prefix + ":" + task_id),
        schema_ref="chem_compute.task-authority.v1", expected_revision=0,
        payload={"task_id": task_id, "record": {"task_id": task_id,
            "project_root_sha256": prefix, "project_root": str(project.root), "status": "prepared", "lifecycle_stage": "prepared",
            "context": {"display_name": project.root.name, "backend": "remote", "target": target,
                "engine": "vasp", "resources": {"ntasks": cpu}},
            "operation_results": {"analyze": {"huge_grid": [1] * 1000}}, **(extra or {})}},
        recorded_at=datetime.now(UTC)))


def test_empty_hub_adds_projects_without_restart_and_rejects_cross_site(hub, tmp_path):
    service, _ = hub
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        initial = client.get("/api/projects").json()
        assert initial["projects"] == [] and initial["default_project"] is None
        assert client.get("/api/tasks").json()["tasks"] == []
        assert client.get("/projection.json").status_code == 404
        assert service.event_snapshot(None)[0]["event"] == "snapshot"
        roots = [tmp_path / name for name in ["first", "second"]]
        for root in roots:
            root.mkdir()
            response = client.post("/api/projects", json={"path": str(root)})
            assert response.status_code == 201, response.text
            assert response.json()["project"]["root"] == str(root)
        listing = client.get("/api/projects").json()
        assert len(listing["projects"]) == 2
        assert len(service.project_snapshot()) == 2
        assert client.post("/api/projects", json={"path": str(roots[0])}).json()["status"] == "already_mounted"
        third = tmp_path / "not-mounted"
        third.mkdir()
        assert client.post("/api/projects", json={"path": str(third)},
            headers={"Origin": "https://other.example"}).status_code == 403
        assert len(service.project_snapshot()) == 2


def test_global_tasks_are_authority_only_and_same_task_ids_stay_project_scoped(hub, tmp_path, monkeypatch):
    service, _ = hub
    roots = [tmp_path / name for name in ["first", "second"]]
    for index, root in enumerate(roots):
        root.mkdir()
        result = service.add_project(str(root))
        project = service.project(result["project_id"])
        _seed_record(project, target=f"cluster-{index}", cpu=index + 1)
        monkeypatch.setattr(project.application, "call", lambda *a, **k: pytest.fail("overview hydrated or queried application"))
    result = service.task_overview()
    assert result["project_errors"] == []
    assert len(result["tasks"]) == 2
    assert {row["task_id"] for row in result["tasks"]} == {"same-task"}
    assert {row["project_root"] for row in result["tasks"]} == set(map(str, roots))
    assert len({row["project_id"] for row in result["tasks"]}) == 2
    assert all(row["stale"] and row["scheduler"]["state"] == "Not provided" for row in result["tasks"])
    assert "huge_grid" not in str(result)
    assert {row["scheduler"]["requested"]["ntasks"] for row in result["tasks"]} == {1, 2}
    service.close()


def test_overview_batches_observations_and_preserves_tasks_during_monitor_failure(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "project"
    root.mkdir()
    project_id = service.add_project(str(root))["project_id"]
    project = service.project(project_id)
    store = service.operations[project_id].store
    for i in range(102):
        _seed_record(project, target="compute", cpu=2, task_id=f"task-{i:03}")
    store.compare_and_set(DurableStateWriteRequest(
        key=DurableStateKey(scope="workbench_monitor", entity_id=project_id + ":task-001"),
        schema_ref="chem_compute.workbench.monitor.v1", expected_revision=0,
        payload={"task_id": "task-001"}, recorded_at=datetime.now(UTC),
    ))
    batches = []
    read_page = store.read_scope_recent_page

    def read(scope, **options):
        if scope == "workbench_monitor":
            batches.append(len(options["entity_ids"]))
        return read_page(scope, **options)

    monkeypatch.setattr(store, "read_scope_recent_page", read)
    overview = service.task_overview()
    assert batches == [100, 2]
    assert not overview["project_errors"]
    assert [t["task_id"] for t in overview["tasks"] if t.get("monitor")] == ["task-001"]
    partial = service.task_overview(limit_per_project=2)
    assert len(partial["tasks"]) == 2
    assert partial["project_errors"]
    assert any(t.get("monitor") for t in partial["tasks"])

    def fail(*args, **kwargs):
        raise OSError("monitor temporarily unavailable")

    monkeypatch.setattr(store, "read_scope_recent_page", fail)
    overview = service.task_overview()
    assert len(overview["tasks"]) == 102
    assert all(row["monitor"]["stale"] for row in overview["tasks"])
    assert overview["project_errors"][0]["error"] == "monitor temporarily unavailable"
    service.close()


def test_factory_only_fetches_latest_matching_task_for_defaults(hub, tmp_path, monkeypatch):
    from chem_compute_cli.workbench import build_project

    service, config = hub
    root = tmp_path / "large-history"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    _seed_record(project, target="old", cpu=1, task_id="z")
    _seed_record(project, target="new", cpu=2, task_id="a")
    store = project.application.durable_store
    monkeypatch.setattr("chem_compute_ops.project_application._task_authority_store", lambda *a, **k: store)
    monkeypatch.setattr(store, "read_scope_page", lambda *a, **k: pytest.fail("loaded all task payloads"))
    rebuilt = build_project(root, configuration=config,
        catalog_entry={"evidence_root": project.application.authority_context["evidence_root"]})
    assert rebuilt.defaults["target"] == "new"
    service.close()


def test_discovery_retains_original_evidence_and_missing_project_does_not_break_hub(hub, tmp_path):
    service, config = hub
    root = tmp_path / "existing"
    root.mkdir()
    project_id = service.add_project(str(root))["project_id"]
    project = service.project(project_id)
    original_evidence = project.application.authority_context["evidence_root"]
    _seed_record(project, target="old-cluster", cpu=3)
    service.close()
    # Catalog discovery reads the existing original authority and reconstructs
    # this root's defaults without importing defaults from another project.
    restarted = build_service(config)
    restored = restarted.project(project_id)
    assert restored.application.authority_context["evidence_root"] == original_evidence
    assert restored.defaults["target"] == "old-cluster" and restored.defaults["resources"] == {"ntasks": 3}
    root.rename(tmp_path / "moved-existing")
    restarted.discover_projects()
    listing = restarted.project_summaries()
    assert listing[0]["availability"] == "unavailable"
    assert restarted.default_project_id() is None
    assert restarted.task_overview()["project_errors"][0]["project_id"] == project_id
    assert not root.exists()
    restarted.close()


def test_retired_development_rows_no_longer_pollute_live_hub_errors(hub, tmp_path, monkeypatch):
    from chem_compute_ops import workbench_catalog

    service, _ = hub
    temporary = tmp_path / "system-temp"
    temporary.mkdir()
    monkeypatch.setattr(workbench_catalog.tempfile, "gettempdir", lambda: str(temporary))
    stale = temporary / "pytest-of-user" / "pytest-10" / "test_removed" / "project"
    stale_development = service.evidence_root / "weas-upgrade-retired" / "project"
    missing_user_project = tmp_path / "research" / "unmounted"
    for index, root in enumerate([stale, stale_development, missing_user_project]):
        identifier = f"project.{index}"
        service._catalog_rows[identifier] = {
            "id": identifier, "project_id": identifier, "root": str(root), "name": root.name,
            "availability": "unavailable", "error": "project_directory_missing",
        }
    assert [row["root"] for row in service.project_summaries()] == [str(missing_user_project)]
    overview = service.task_overview()
    assert overview["tasks"] == []
    assert overview["project_errors"] == [{
        "project_id": "project.2", "project_root": str(missing_user_project),
        "error": "project_directory_missing",
    }]
    assert len(service._catalog_rows) == 3
    service.close()


def test_catalog_registration_from_another_client_is_discovered_live(hub, tmp_path):
    from chem_compute_cli.workbench import build_project
    from chem_compute_ops.workbench_catalog import register_project

    service, config = hub
    root = tmp_path / "agent-project"
    root.mkdir()
    external = build_project(root, configuration=config)
    register_project(external.application.durable_store, root, Path(external.application.authority_context["evidence_root"]))
    service.discover_projects()
    assert service.project(external.id).root == root
    assert any(event["event"] == "projects.updated" for event in service.events)
    service.close()


@pytest.mark.parametrize("fail_restore", [False, True])
def test_discovery_publishes_only_fully_mounted_projects(hub, tmp_path, monkeypatch, fail_restore):
    from chem_compute_cli.workbench import build_project
    from chem_compute_ops.workbench_catalog import register_project

    from chem_compute_ops import workbench_configuration

    service, config = hub
    root = tmp_path / "new-project"
    root.mkdir()
    external = build_project(root, configuration=config)
    register_project(external.application.durable_store, root, Path(external.application.authority_context["evidence_root"]))
    factory = service.project_factory
    restore = workbench_configuration.restore_profile
    snapshots = []

    def observe():
        snapshots.append((service.project_summaries(), service.project_snapshot(), service.operation_snapshot()))

    def build(row):
        observe()
        return factory(row)

    def restore_before_publish(*args, **kwargs):
        observe()
        if fail_restore:
            raise ValueError("invalid_profile")
        restore(*args, **kwargs)

    monkeypatch.setattr(service, "project_factory", build)
    monkeypatch.setattr(workbench_configuration, "restore_profile", restore_before_publish)
    try:
        service.discover_projects()
        assert snapshots == [([], (), ()), ([], (), ())]
        summary = service.project_summary(external.id)
        if fail_restore:
            assert summary["availability"] == "unavailable" and summary["error"] == "invalid_profile"
            assert not service.project_snapshot() and not service.operation_snapshot()
        else:
            assert summary["availability"] == "available"
            assert service.project(external.id).root == root
            assert len(service.operation_snapshot()) == 1
    finally:
        service.close()


def test_factory_mounts_more_than_a_thousand_tasks_using_project_bound_pages(hub, tmp_path, monkeypatch):
    from chem_compute_cli.workbench import build_project

    service, config = hub
    root = tmp_path / "large-history"
    root.mkdir()
    project_id = service.add_project(str(root))["project_id"]
    project = service.project(project_id)
    original = project.application.durable_store
    prefix = hashlib.sha256(str(root).encode()).hexdigest() + ":"
    records = [SimpleNamespace(key=DurableStateKey(scope="daily_task", entity_id=prefix + f"task-{index:05}"),
        payload={"task_id": f"task-{index}", "record": {"context": {"target": f"target-{index}"}}},
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC).replace(microsecond=index)) for index in range(1005)]

    class Store:
        def read_scope_page(self, scope, *, after_entity_id, limit):
            assert scope == "daily_task"
            return [record for record in records if record.key.entity_id > after_entity_id][:limit]

        def read(self, key):
            return original.read(key)

        def compare_and_set(self, *args, **kwargs):
            return original.compare_and_set(*args, **kwargs)

    monkeypatch.setattr("chem_compute_ops.project_application._task_authority_store", lambda *a, **k: Store())
    rebuilt = build_project(root, configuration=config,
        catalog_entry={"evidence_root": project.application.authority_context["evidence_root"]})
    assert rebuilt.defaults["target"] == "target-1004"
    assert "target" not in rebuilt.application.configuration
    service.close()


def test_overview_pages_beyond_one_thousand_and_reports_a_bounded_partial_result(hub, tmp_path):
    service, _ = hub
    root = tmp_path / "large-project"
    root.mkdir()
    project_id = service.add_project(str(root))["project_id"]
    prefix = hashlib.sha256(str(root).encode()).hexdigest() + ":"
    records = [SimpleNamespace(key=DurableStateKey(scope="daily_task", entity_id=prefix + f"task-{index:05}"),
        payload={"task_id": f"task-{index:05}", "status": "prepared"}, recorded_at=datetime.now(UTC)) for index in range(1005)]

    class Pages:
        def read_scope_page(self, scope, *, after_entity_id, limit):
            assert scope == "daily_task"
            return [record for record in records if record.key.entity_id > after_entity_id][:limit]

        def read_scope(self, *args, **kwargs):
            pytest.fail("overview used capped whole-project reader")

        def read(self, _key):
            return None

    service.operations[project_id].store = Pages()
    overview = service.task_overview()
    assert len(overview["tasks"]) == 1005 and overview["project_errors"] == []
    assert {row["task_id"] for row in overview["tasks"]} == {f"task-{i:05}" for i in range(1005)}
    bounded = service.task_overview(limit_per_project=10)
    assert len(bounded["tasks"]) == 10
    assert bounded["project_errors"][0]["error"] == "project_task_overview_truncated_at_10"
    service.close()


@pytest.mark.parametrize("action", ["status", "collect", "cancel"])
def test_existing_task_binding_wins_over_later_project_defaults(hub, tmp_path, monkeypatch, action):
    from chem_compute_ops.project_task_store import hydrate_task

    service, _ = hub
    root = tmp_path / "many-targets"
    root.mkdir()
    project_id = service.add_project(str(root))["project_id"]
    project = service.project(project_id)
    _seed_record(project, target="old-task-target", cpu=2)
    project.defaults.update(target="new-task-target", resources={"ntasks": 32},
                            project_lease_path="/new-project-profile.lease.yaml")
    # restore_profile may populate application configuration as well. Those
    # values must never route an older recorded task to another cluster/lease.
    project.application.configuration.update(project.defaults)
    observed = []

    def invoke(current_action, arguments):
        assert current_action == action
        hydrated, _ = hydrate_task({**project.application.configuration, **arguments})
        observed.append(hydrated)
        return {"status": "ok"}

    monkeypatch.setattr(project.application, "call", invoke)
    service.call(project, action, {"task_id": "same-task"})
    assert observed[0]["target"] == "old-task-target"
    assert observed[0]["resources"] == {"ntasks": 2}
    assert observed[0]["project_lease_path"] is None
    assert service.arguments(project, {"task_id": "brand-new"})["target"] == "new-task-target"
    service.close()


def test_recheck_routes_input_using_original_engine_after_project_profile_changes(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "mixed"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    project.defaults.update(engine="gaussian")
    monkeypatch.setattr(project.application, "task", lambda _: {"context": {"engine": "md"}})
    args = service.arguments(project, {"task_id": "first", "input_path": "system.tpr"})
    assert args["engine"] == "md"
    assert args["tpr_path"] == str(root / "system.tpr")
    assert not args.get("input_file")
    service.close()


def test_prepared_task_listing_keeps_checked_context_after_project_profile_changes(hub, tmp_path):
    service, _ = hub
    root = tmp_path / "prepared-project"
    root.mkdir()
    (root / "h2.gjf").write_text("%nprocshared=1\n%mem=1GB\n#p hf/sto-3g sp\n\nH2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.8\n\n")
    project_id = service.add_project(str(root))["project_id"]
    project = service.project(project_id)
    project.defaults.update(backend="remote", target="old-target", remote_root="/fixture/old",
        resources={"ntasks": 1, "nodes": 1, "mem": "1GB", "partition": "test", "walltime": "00:01:00"})
    prepared = service.call(project, "prepare", {"task_id": "h2", "engine": "gaussian",
        "input_file": "h2.gjf", "execute": True})
    assert prepared["status"] == "prepared", prepared.get("blockers")
    assert prepared["can_submit"] is True
    before = project.application.task("h2")
    project.defaults.update(target="new-target", resources={"ntasks": 32, "mem": "64GB"})
    project.application.configuration.update(project.defaults)
    listing = service.call(project, "tasks", {"view": "full"})
    row = listing["tasks"][0]
    assert row["can_submit"] is True and row["check_stale"] is False
    assert row["context"]["target"] == "old-target"
    assert project.application.task("h2") == before
    service.close()


def test_factory_preserves_flat_original_evidence_and_ignores_other_host_ticket_root(hub, tmp_path, monkeypatch):
    from chem_compute_cli.workbench import build_project
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.workbench_catalog import register_project

    service, config = hub
    root = tmp_path / "legacy-project"
    root.mkdir()
    legacy = tmp_path / "flat-original-evidence"
    legacy.mkdir()
    application = ProjectApplication(root, configuration={"evidence_root": str(legacy),
        "ticket_root": str(legacy / "authorization_tickets")})
    project = SimpleNamespace(root=root, application=application)
    _seed_record(project, target="legacy-target", cpu=2)
    row = register_project(application.durable_store, root, legacy)
    old_task = application.task("same-task")
    other_ticket_root = tmp_path / "another-project-tickets"
    other_ticket_root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", str(other_ticket_root))
    mounted = build_project(root, configuration=config, catalog_entry=row)
    assert Path(mounted.application.authority_context["evidence_root"]) == legacy
    assert mounted.application.durable_store.database_path == legacy / "daily-tasks/authority.sqlite3"
    assert mounted.application.task("same-task") == old_task
    assert mounted.defaults["ticket_root"] == str(legacy / "authorization_tickets")
    assert list(other_ticket_root.iterdir()) == []
    service.close()


@pytest.mark.parametrize("retry_trigger", ["backoff_expired", "evidence_path_changed"])
def test_discovery_retries_transient_factory_failure_without_service_restart(hub, tmp_path, monkeypatch, retry_trigger):
    service, config = hub
    root = tmp_path / "temporarily-unavailable"
    root.mkdir()
    digest = hashlib.sha256(str(root).encode()).hexdigest()
    evidence = Path(config["evidence_root"]) / "projects" / digest[:16]
    evidence.mkdir(parents=True)
    project_id = "project." + digest[:24]
    row = {"id": project_id, "project_id": project_id, "root": str(root), "project_root": str(root),
           "name": root.name, "evidence_root": str(evidence), "availability": "available", "error": None}
    clock, attempts = [100.0], []
    original_factory = service.project_factory

    def factory(entry):
        attempts.append(entry["root"])
        if len(attempts) == 1:
            raise RuntimeError("temporary_authority_connection_failure")
        return original_factory(entry)

    monkeypatch.setattr("chem_compute_ops.workbench_service.time.monotonic", lambda: clock[0])
    service.project_factory = factory
    service.project_discovery = lambda: [dict(row)]
    service.discover_projects()
    assert len(attempts) == 1
    assert service.project_summary(project_id)["error"] == "temporary_authority_connection_failure"
    assert service.project_snapshot() == ()
    clock[0] = 129.9
    service.discover_projects()
    assert len(attempts) == 1
    assert service.project_summary(project_id)["availability"] == "unavailable"
    if retry_trigger == "backoff_expired":
        clock[0] = 130.0
    else:
        changed = tmp_path / "restored-evidence"
        changed.mkdir()
        row["evidence_root"] = str(changed)
    service.discover_projects()
    assert len(attempts) == 2
    assert service.project(project_id).root == root
    assert service.project_summary(project_id)["availability"] == "available"
    assert service.project_summary(project_id)["error"] is None
    assert project_id not in service._mount_failures
    service.close()


def test_mounts_view_skips_results_without_changing_default_catalog(hub, tmp_path, monkeypatch):
    from chem_compute_ops.workbench_api import ProjectionFileStore

    service, _ = hub
    root = tmp_path / "existing"
    root.mkdir()
    service.add_project(str(root))
    monkeypatch.setattr(service, "start", lambda: None)
    reads = []

    def missing_projection(store):
        reads.append(store)
        raise FileNotFoundError

    monkeypatch.setattr(ProjectionFileStore, "read", missing_projection)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        compact = client.get("/api/projects?view=mounts").json()
        assert not reads
        assert compact["projects"] == service.project_summaries()
        full = client.get("/api/projects").json()
        assert len(reads) == 1
        assert full["default_project"] == compact["default_project"]
        assert full["projects"][0]["title"] == "existing"


def test_overview_revalidates_authority_and_monitor_before_304(hub, monkeypatch):
    service, _ = hub
    monkeypatch.setattr(service, "start", lambda: None)
    task = {"task_id": "same", "project_id": "first", "monitor": {"stale": False}}
    data = {"tasks": [task], "observed_at": "first", "project_errors": []}
    monkeypatch.setattr(service, "task_overview", lambda: data)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        response = client.get("/api/tasks")
        assert response.json() == data
        assert "no-store" in response.headers["cache-control"]
        headers = {"If-None-Match": response.headers["etag"]}
        data["observed_at"] = "second"
        same = client.get("/api/tasks", headers=headers)
        assert same.status_code == 304 and not same.content
        assert same.headers["x-workbench-observed-at"] == "second"
        task["monitor"]["stale"] = True
        assert client.get("/api/tasks", headers=headers).json() == data
        task["monitor"]["stale"] = False
        task["project_id"] = "second"
        assert client.get("/api/tasks", headers=headers).json() == data
        task["project_id"] = "first"
        data["project_errors"] = [{"project_id": "first", "error": "permission_denied"}]
        error = client.get("/api/tasks", headers=headers)
        assert "etag" not in error.headers and error.json() == data


def test_recorded_members_are_scoped_to_one_sample_and_not_first_job(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "multi"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    jobs = ["510_1", "510_2", "510_3"]
    lookup = {key: {"JobId": key, "JobState": state}
              for key, state in zip(jobs, ["COMPLETED", "RUNNING", "TIMEOUT"], strict=True)}
    lookup["510_1"].update(Reason="Healthy", ExitCode="0:0")
    lookup["510_2"].update(Reason="Waiting", ExitCode="1:3")
    lookup["510_3"].update(Reason="TimeLimit", ExitCode="0:9", stderr="private logs")
    lookup["510_4"] = {"JobState": "NODE_FAIL", "Reason": "HardwareFailure", "ExitCode": "2:7"}
    sample = {"job_ids": jobs[::-1], "scheduler_states": ["TIMEOUT", "RUNNING", "COMPLETED"],
              "scheduler_identity_verified": True, "scheduler": {"jobs": {"lookup_by_job": lookup}}}
    _seed_record(project, target="offline", cpu=1, extra={"job_ids": jobs, "last_observation": sample})
    monkeypatch.setattr(service, "start", lambda: None)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        for url in ("/api/tasks", f"/api/projects/{project.id}/tasks/"):
            response = client.get(url)
            assert response.status_code == 200, response.text
            members = response.json()["tasks"][0]["scheduler"]["members"]
            assert [row["job_id"] for row in members] == jobs
            assert [row["state"] for row in members] == ["COMPLETED", "RUNNING", "TIMEOUT"]
            assert [row["terminal"] for row in members] == [True, False, True]
            assert members[2] == {"job_id": "510_3", "state": "TIMEOUT", "observation": "confirmed",
                                  "terminal": True, "reason": "TimeLimit", "exit_code": "0:9"}
            assert not any("reason" in item or "exit_code" in item for item in members[:2])


def test_unverified_member_cannot_become_a_failure_or_confirm_termination():
    from chem_compute_ops.task_record_storage import scheduler_member_fields

    jobs = ["510_1", "510_2", "510_3"]
    rows = {"510_1": {"JobState": "COMPLETED"},
            "510_2": {"JobState": "NODE_FAIL", "Reason": "HardwareFailure", "ExitCode": "3:6"}}
    errors = {"510_2": {"failure_class": "scheduler_job_identity_mismatch"}}
    sample = {"job_ids": jobs, "scheduler_states": ["COMPLETED", "UNKNOWN", "UNKNOWN"],
              "scheduler_identity_verified": False,
              "scheduler": {"jobs": {"lookup_by_job": rows, "errors_by_job": errors}}}
    members = scheduler_member_fields(jobs, sample)["members"]
    assert [row["observation"] for row in members] == ["confirmed", "unverified", "unobserved"]
    assert [row["state"] for row in members] == ["COMPLETED", "UNKNOWN", "UNKNOWN"]
    assert "reason" not in members[1] and "exit_code" not in members[1]
    assert scheduler_member_fields(jobs[:1], sample) == {}
    for order in (jobs[1:], [*jobs[:2], "510_4"], [*jobs[:2], "510_1"]):
        assert not any(row["terminal"] for row in scheduler_member_fields(jobs, {**sample, "job_ids": order})["members"])
    for row in ({"JobState": "RUNNING"}, {"JobId": "510_3", "JobState": "COMPLETED"}):
        rows["510_1"] = row
        assert scheduler_member_fields(jobs, sample)["members"][0]["state"] == "UNKNOWN"


def test_hub_and_task_detail_exclude_the_previous_requeue_attempt(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "requeued"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    store = service.operations[project.id].store
    stamp = "2025-04-03T15:00:00"
    identity = {"job_id": "51", "target": "offline", "submit_time": stamp, "requeue_verified": True}
    _seed_record(project, target="offline", cpu=1, extra={"job_ids": ["51"], "scheduler_identity": identity})
    monkeypatch.setattr(service, "start", lambda: None)
    run = {"job_ids": ["51"], "target": "offline"}
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        for revision, attempt in enumerate([None, run, {**run, "requeue_submit_time": stamp}]):
            payload = {"task_id": "same-task", "status": "observing" if revision == 2 else "terminal_observed"}
            if attempt:
                payload["run"] = attempt
            store.compare_and_set(DurableStateWriteRequest(
                key=DurableStateKey(scope="workbench_monitor", entity_id=project.id + ":same-task"),
                schema_ref="chem_compute.workbench.monitor.v1", expected_revision=revision,
                payload=payload, recorded_at=datetime.now(UTC),
            ))
            for url in ("/api/tasks", f"/api/projects/{project.id}/tasks/"):
                task = client.get(url).json()["tasks"][0]
                assert task.get("monitor") == (payload if revision == 2 else None)


def test_overview_shows_only_current_bound_diagnostics_without_analyzing_outputs(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "project"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    monkeypatch.setattr(project.application, "call", lambda *a, **k: pytest.fail("overview must not run a tool"))
    monkeypatch.setattr("chem_compute_ops.workbench_msd.verified_msd_fit",
                        lambda *a, **k: pytest.fail("no fit recomputation on overview refresh"))
    for name in ("match", "unknown", "old", "other_calc", "source", "clean", "fit", "broken"):
        identity = {"OUTCAR": {"sha256": "a" * 64, "bytes": 17}}
        binding = {"analysis_id": "analysis." + name, "output_identity": identity,
                   "output_origin": "collected", "parser_contract": "historical.v1"}
        status = {"unknown": "unknown", "clean": "converged"}.get(name, "not_converged")
        data = {"convergence": {"status": status}, "normal_termination": True, "private_grid": [0] * 512}
        receipt = {**binding, "task_id": name, "status": "ok", "analysis_result": data}
        if name == "old":
            receipt["analysis_id"] = "another"
        if name == "other_calc":
            receipt["calculation_id"] = "another"
        if name == "source":
            data["outcar_summary"] = {"sha256": "b" * 64}
        if name == "fit":
            data.update(analysis_kind="msd", msd_fit_diagnostics={})
        if name == "broken":
            data["diagnostic_summary"] = "invalid"
        _seed_record(project, target="test", cpu=1, task_id=name, extra={
            **binding, "status": "analyzed", "lifecycle_stage": "analyzed", "calculation_id": "calc." + name,
            "job_ids": ["990001"], "last_observation": {"scheduler": {
                "jobs": {"lookup_by_job": {"990001": {"JobState": "COMPLETED", "ExitCode": "0:0"}}}}},
            "operation_results": {"analyze": receipt},
        })
    response = service.task_overview()
    assert not response["project_errors"]
    rows = {task["task_id"]: task for task in response["tasks"]}
    assert rows["match"]["scheduler"]["state"] == "COMPLETED"
    assert rows["match"]["review"] == {"findings": ["not_converged"]}
    assert rows["unknown"]["review"] == {"findings": ["convergence_unverified"]}
    for name in ("old", "other_calc", "clean", "fit"):
        assert "review" not in rows[name]
    for name in ("source", "broken"):
        assert rows[name]["review"]["source_issue"] and not rows[name]["review"].get("findings")
    assert "private_grid" not in str(response)
    assert not any(row["scientific_qualification_passed"] for row in rows.values())
    service.close()


def test_warning_only_receipts_require_matching_source_on_both_task_lists(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "legacy"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    monkeypatch.setattr(service, "start", lambda: None)
    for name, digest in (("same", "a"), ("different", "b")):
        binding = {"analysis_id": "analysis." + name, "parser_contract": "historical.v1",
                   "output_origin": "collected", "output_identity": {"OUTCAR": {"bytes": 17, "sha256": "a" * 64}}}
        receipt = {**binding, "status": "ok", "task_id": name, "scientific_warnings": ["vasp_not_converged"],
                   "analysis_result": {"outcar_summary": {"sha256": digest * 64}}}
        _seed_record(project, target="test", cpu=1, task_id=name, extra={
            **binding, "event_id": "event." + name, "action": "analyze", "status": "analyzed",
            "lifecycle_stage": "analyzed", "calculation_id": "calc." + name,
            "supplements": {"note": {"label_binding": "calc." + name, "labels": {"series": "water"}}},
            "operation_results": {"analyze": receipt},
        })
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        for url in ("/api/tasks", f"/api/projects/{project.id}/tasks/"):
            response = client.get(url)
            assert response.status_code == 200
            rows = {task["task_id"]: task["review"] for task in response.json()["tasks"]}
            assert rows["same"]["findings"] == ["not_converged"]
            assert "not_converged" not in rows["different"].get("findings", [])
            assert rows["different"]["source_issue"] == "OUTCAR 来源不一致。"
            if url != "/api/tasks":
                assert rows["different"]["labels"] == {"series": "water"}


def test_single_job_identity_is_visible_on_hub_and_task_lists(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "sample"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    monkeypatch.setattr(service, "start", lambda: None)
    for name, verified in (("conflict", False), ("bound", True), ("legacy", None), ("job-error", True)):
        job = "990021"
        snapshot = {"lookup_by_job": {job: {"JobId": job, "JobState": "OUT_OF_MEMORY"}}}
        if name in {"conflict", "job-error"}:
            snapshot["errors_by_job"] = {job: {
                "failure_class": "scheduler_job_identity_mismatch", "stderr": "private diagnostic",
            }}
        sample = {"job_ids": [job], "observed_at": datetime.now(UTC).isoformat(),
                  "scheduler": {"jobs": snapshot}}
        if verified is not None:
            sample["scheduler_identity_verified"] = verified
        _seed_record(project, target="offline", cpu=1, task_id=name, extra={
            "job_ids": [job], "status": "submitted", "lifecycle_stage": "submitted",
            "last_observation": sample,
        })
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        for url in (f"/api/projects/{project.id}/tasks/", "/api/tasks"):
            response = client.get(url)
            assert response.status_code == 200
            rows = {task["task_id"]: task["scheduler"] for task in response.json()["tasks"]}
            for name in ("conflict", "legacy", "job-error"):
                assert rows[name]["query_status"] == "unverified"
                assert rows[name]["state"] == "OUT_OF_MEMORY"
            assert rows["bound"]["query_status"] == "available"
            if url == "/api/tasks":
                assert "private diagnostic" not in response.text


def test_overview_proposes_only_pending_outputs_for_one_confirmed_terminal_run(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "sample"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    monkeypatch.setattr(service, "start", lambda: None)
    monkeypatch.setattr("chem_compute_ops.project_execution.source_observations_current",
                        lambda *a: pytest.fail("overview must not re-read preparation sources"))
    stamp = datetime.now(UTC).isoformat()
    sample = {"scheduler_identity_verified": True, "job_ids": ["71"], "observed_at": stamp,
              "scheduler": {"jobs": {"lookup_by_job": {"71": {"JobId": "71", "JobState": "COMPLETED"}}}}}
    completed = {"last_observation": sample, "job_ids": ["71"], "status": "completed",
                 "lifecycle_stage": "completed", "scheduler_terminal_confirmed": True,
                 "preparation_plan": {"source_input_observations": {"sensitive": "never send"}}}
    collected = {"output_identity": {"private.log": {"bytes": 20, "sha256": "a"*64}},
                 "output_origin": "collected", "status": "collected", "lifecycle_stage": "collected"}
    group = {**sample, "job_ids": ["71", "72"], "scheduler": {"jobs": {"lookup_by_job": {
        "71": {"JobId": "71", "JobState": "COMPLETED"}, "72": {"JobId": "72", "JobState": "RUNNING"}}}}}
    finished_group = {**group, "scheduler": {"jobs": {"lookup_by_job": {
        job: {"JobId": job, "JobState": "COMPLETED"} for job in group["job_ids"]}}}}
    for name, patch in {
        "complete_batch": {"job_ids": ["71", "72"], "last_observation": finished_group},
        "incomplete_batch": {"job_ids": ["71", "72"], "last_observation": sample},
        "local_done": {"context": {"engine": "gaussian", "backend": "local"},
                       "local_run_id": "local.1", "local_process_status": "completed",
                       "local_terminal_confirmed": True, "job_ids": [], "last_observation": {}},
        "ready": {}, "running": {"job_ids": ["71", "72"], "last_observation": group},
        "unconfirmed": {"scheduler_terminal_confirmed": False},
        "wrong": {"last_observation": {**sample, "scheduler_identity_verified": False}},
        "other": {"last_observation": {**sample, "job_ids": ["80"]}},
        "stopped": {"task_intent": {"goal": "halt here", "stop_after": "completed"}},
        "uncertain": {"submission_uncertain": True}, "busy": {}, "saved": collected,
        "partial": {**collected, "incomplete_collection": ["private.log", "missing.xyz"]},
        "analyzed": {**collected, "analysis_id": "old", "parser_contract": "analysis"},
        "parsing": collected, "blocked": {"status": "blocked", "action": "collect"},
    }.items():
        _seed_record(project, target="fixture", cpu=1, task_id=name, extra={
            **completed, "calculation_id": "calculation."+name, **patch,
        })
    store = service.operations[project.id]
    handles = [store.accept(action, name, {})[0]["operation_id"]
               for action, name in [("collect", "busy"), ("analyze", "parsing")]]
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        response = client.get("/api/tasks")
        assert response.status_code == 200
        assert "private.log" not in response.text and "never send" not in response.text
        rows = response.json()["tasks"]
        assert len(rows) == 16
        assert {row["task_id"]: row["result_step"] for row in rows if row.get("result_step")} == {
            "local_done": "collect", "complete_batch": "collect",
            "ready": "collect", "saved": "analyze", "partial": "collect_missing",
            "busy": "collecting", "parsing": "analyzing", "blocked": "review_collection",
        }
        # When an operation fails before changing the task, the receipt alone must
        # invalidate the overview cache; the recorded result still needs attention.
        headers = {"If-None-Match": response.headers["etag"]}
        assert client.get("/api/tasks", headers=headers).status_code == 304
        for handle in handles:
            store.update(handle, status="failed")
        refreshed = client.get("/api/tasks", headers=headers)
        assert refreshed.status_code == 200
        steps = {row["task_id"]: row.get("result_step") for row in refreshed.json()["tasks"]}
        assert steps["busy"] == "collect" and steps["parsing"] == "analyze"


def test_project_task_list_never_reuses_another_root_or_an_incomplete_monitor_read(hub, tmp_path, monkeypatch):
    service, _ = hub
    monkeypatch.setattr(service, "start", lambda: None)
    projects = []
    for name in ("left", "right"):
        root = tmp_path / name / "same"
        root.mkdir(parents=True)
        projects.append(service.add_project(str(root))["project_id"])
    first, second = [f"/api/projects/{pid}/tasks/" for pid in projects]
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        left = client.get(first)
        headers = {"If-None-Match": left.headers["etag"]}
        right = client.get(second, headers=headers)
        assert right.status_code == 200 and right.headers["etag"] != left.headers["etag"]
        assert right.json()["tasks"] == left.json()["tasks"] == []

        def unavailable(_):
            raise OSError("unavailable")

        monkeypatch.setattr(service.operations[projects[0]], "monitor_records", unavailable)
        incomplete = client.get(first, headers=headers)
        assert incomplete.status_code == 200 and incomplete.json()["monitor_error"] == "OSError"
        assert "etag" not in incomplete.headers


def test_reconciled_accounting_is_distinct_from_live_sampling_and_scientific_approval(hub, tmp_path):
    service, _ = hub
    root = tmp_path / "accounted"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    conflicts = {"801": {"reason": "completed_exit_not_zero", "exit_code": "1:0"}}
    clean = {"job_ids": ["801"], "status": "observed", "scheduler_terminal_confirmed": True}
    base = {**clean, "scheduler_identity": {"job_id": "801"}, "action": "reconcile",
            "lifecycle_stage": "completed", "last_observation": clean}
    for name, overrides in {
        "ok": {}, "timeout": {"lifecycle_stage": "timeout"},
        "other": {"last_observation": {**clean, "job_ids": ["802"]}},
        "unbound": {"scheduler_identity": {}}, "unknown": {"scheduler_terminal_confirmed": False},
        "unresolved": {"scheduler_exit_conflicts": conflicts, "scheduler_terminal_confirmed": False,
                       "lifecycle_stage": "submitted"},
        "sibling": {"scheduler_exit_conflicts": {"802": conflicts["801"]}},
    }.items():
        _seed_record(project, target="fixture", cpu=1, task_id=name,
                     extra={**base, "calculation_id": "calc." + name, **overrides})
    result = service.task_overview()
    assert not result["project_errors"]
    rows = {task["task_id"]: task for task in result["tasks"]}
    assert len(rows) == 7
    assert {k: r["accounting_stage"] for k, r in rows.items() if "accounting_stage" in r} == {
        "timeout": "timeout", "ok": "completed",
    }
    assert {k: r["result_step"] for k, r in rows.items() if "result_step" in r} == {"ok": "collect"}
    assert rows["unresolved"]["scheduler_exit_conflicts"] == conflicts
    assert "scheduler_exit_conflicts" not in rows["sibling"]
    assert all(not r["scientific_qualification_passed"] for r in rows.values())
    assert all(r["scheduler"]["state"] == "Not provided" for r in rows.values())
    service.close()


def test_exit_conflict_follows_the_matching_reconcile_card_on_list_and_detail(hub, tmp_path, monkeypatch):
    service, _ = hub
    root = tmp_path / "exit"
    root.mkdir()
    project = service.project(service.add_project(str(root))["project_id"])
    conflicts = {"801": {"reason": "completed_exit_unverified", "exit_code": ""}}
    row = {"task_id": "one", "job_ids": ["801"], "scheduler_exit_conflicts": conflicts, "backend": "remote",
           "task_card": {"next_action": "reconcile", "scheduler_exit_conflicts": conflicts},
           "available_actions": ["cancel", "status"], "action_reasons": {"reconcile": "not available"}}
    monkeypatch.setattr(project.application, "call", lambda *_: {"task": row, "tasks": [row]})
    result = service.call(project, "tasks", {"view": "full"})
    for task in (result["task"], result["tasks"][0]):
        assert task["available_actions"] == ["status", "reconcile"]
        assert "reconcile" not in task["action_reasons"] and "cancel" in task["action_reasons"]
    row["job_ids"] = ["802"]
    assert "reconcile" not in service.call(project, "tasks", {"view": "full"})["task"]["available_actions"]
    service.close()
