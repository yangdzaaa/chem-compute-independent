from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from chem_compute_campaign.project_workbench import build_project_engines
from chem_compute_core.stage_response import stage_response_from_payload
from chem_compute_ops.project_application import ProjectApplication
from chem_compute_ops.project_authorization import authorization_create_project_lease
from chem_compute_ops.project_execution import (
    ProjectExecutionRuntime,
    file_identity,
    project_files_lock,
)
from chem_compute_ops.project_task_store import (
    TaskIntegrations,
    latest_task,
    task_integrations_scope,
)
from chem_compute_ops.task_record_storage import task_event


@pytest.fixture
def application(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", raising=False)
    sources = root / "inputs"
    sources.mkdir()
    (sources / "water.gjf").write_text(
        "%nprocshared=1\n%mem=1GB\n#p hf/sto-3g sp\n\nwater\n\n0 1\n"
        "O 0.0 0.0 0.0\nH 0.0 0.0 0.95\nH 0.9 0.0 -0.3\n\n"
    )
    config = {"backend": "remote", "target": "fixture", "remote_root": "/fixture/project",
              "resources": {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test", "walltime": "00:01:00"}}
    runtime = ProjectExecutionRuntime()
    app = ProjectApplication(root, configuration=config, engines=build_project_engines(runtime))
    return app, runtime, root, evidence


def prepare_gaussian(app, **overrides):
    return app.call("prepare", {"task_id": "water", "engine": "gaussian", "input_file": "inputs/water.gjf",
        "display_name": "水分子_单点", "remote_name": "water_sp", "execute": True, **overrides})


def test_native_prepare_snapshot_history_and_stale_check(application):
    app, _runtime, root, _ = application
    result = prepare_gaussian(app)
    assert result["status"] == "prepared", result
    stage = stage_response_from_payload(result)
    assert stage["source_mode"] == "real.remote"
    assert stage["files_written"] and not stage["scheduler_accepted"]
    assert result["can_submit"] is True
    record = app.task("water")
    bundle = Path(record["preparation_plan"]["local_bundle_dir"])
    assert bundle.parent.name == "03_计算"
    assert (bundle / "water.gjf").read_bytes() == (root / "inputs/water.gjf").read_bytes()
    assert record["input_identity"]["water.gjf"]["sha256"] == file_identity(bundle / "water.gjf")["sha256"]
    assert app.is_protected(str(bundle.relative_to(root)))
    assert not app.is_protected("inputs/water.gjf")
    listing = app.call("tasks", {"view": "full"})
    assert listing["tasks"][0]["can_submit"] is True, listing
    history = app.call("history", {"task_id": "water"})
    assert history["events"] and history["total"] == 1
    (root / "inputs/water.gjf").write_text((root / "inputs/water.gjf").read_text().replace("0.95", "0.96"))
    listing = app.call("tasks", {"view": "full"})
    assert listing["tasks"][0]["check_stale"] is True
    rejected = app.call("submit", {"task_id": "water", "execute": True})
    assert "source_inputs_changed_check_stale" in rejected["blockers"], rejected
    assert not app.task("water").get("submission_uncertain")


def test_changed_source_cannot_reopen_a_submitted_task(application):
    from chem_compute_ops.project_task_store import save_task_event

    app, _, root, _ = application
    assert prepare_gaussian(app)["can_submit"]
    key = {"project_root": str(root), "task_id": "water"}
    assert app.call("submit", {**key, "execute": False})["can_submit"]
    save_task_event(key, action="submit", result={"status": "submitted", "job_id": "732"})
    (root / "inputs/water.gjf").write_text("next research question")
    row = app.call("tasks", {"view": "full"})["tasks"][0]
    assert row["check_stale"] and not row["can_submit"]
    assert not {"prepare", "submit"}.intersection(row["available_actions"])
    assert row["task_card"]["next_action"] == "monitor"
    assert "不能重复提交" in row["action_reasons"]["submit"]
    preview = app.call("submit", {**key, "execute": False})
    assert preview["status"] == "already_running" and preview["job_id"] == "732"
    assert preview["can_submit"] is False


def test_pending_reservation_needs_reconciliation_before_a_new_submit(application):
    from chem_compute_ops.project_task_store import task_directory
    from chem_compute_ops.project_task_tracking import SUBMIT_NOT_DISPATCHED

    app, _, root, _ = application
    assert prepare_gaussian(app)["can_submit"]
    key = {"project_root": str(root), "task_id": "water"}
    marker = task_directory(key)[0] / "submit-reservation"
    marker.write_bytes(SUBMIT_NOT_DISPATCHED)
    row = app.call("tasks", {"view": "full"})["tasks"][0]
    assert not row["can_submit"] and row["submission_uncertain"]
    assert "reconcile" in row["available_actions"] and "submit" not in row["available_actions"]
    assert row["task_card"]["next_action"] == "reconcile"
    assert row["task_card"]["next_call"] == {"tool": "chem_compute_project_reconcile", "arguments": key}
    assert marker.read_bytes() == SUBMIT_NOT_DISPATCHED
    assert app.call("reconcile", {**key, "execute": True})["status"] == "submission_not_dispatched"
    assert app.call("tasks", {"view": "full"})["tasks"][0]["can_submit"]


def test_submit_checks_explicit_input_pin_before_first_dispatch(application):
    app, runtime, _, _ = application
    expected = prepare_gaussian(app)["input_identity"]
    name, = expected
    request = {"task_id": "water", "execute": False}
    runtime.executor = lambda **_: pytest.fail("a mismatched input pin contacted the cluster")
    for invalid in (
        {}, {name: {"sha256": "0" * 64}}, {name: {**expected[name], "bytes": 1}},
        {**expected, "foreign.chk": {}}, {name: {**expected[name], "remote_sha256": "f" * 64}},
    ):
        for execute in (False, True):
            result = app.call("submit", {**request, "execute": execute, "expected_input_identity": invalid})
            assert "expected_input_identity_mismatch" in result["blockers"], result
            assert result["can_submit"] is False and not result.get("submit_executed")
            assert not app.task("water").get("submission_uncertain")
    for pin in (expected, {name: {"sha256": expected[name]["sha256"].upper()}}):
        assert app.call("submit", {**request, "expected_input_identity": pin})["can_submit"]
    for top, nested in ((expected, {}), ({}, expected)):
        conflict = {**request, "expected_input_identity": top, "submit_arguments": {"expected_input_identity": nested}}
        assert "expected_input_identity_mismatch" in app.call("submit", conflict)["blockers"]
    assert runtime.check_prepared({**request, "project_root": str(app.project_root),
                                   "expected_input_identity": {}})[0]["blockers"] == ["expected_input_identity_mismatch"]


def test_protection_snapshot_replays_history_once_and_retains_old_input_paths(application, monkeypatch):
    import chem_compute_ops.project_application as module

    app, _, root, _ = application
    old = {
        "task_id": "water", "event_id": "a" * 32, "recorded_at_ns": 1,
        "action": "prepare", "status": "prepared",
        "input_identity": {"water.gjf": {"sha256": "a" * 64}},
        "context": {"local_bundle_dir": str(root / "03_计算/old")},
    }
    current = {**old, "event_id": "b" * 32, "recorded_at_ns": 2,
        "context": {"local_bundle_dir": str(root / "03_计算/current")}}
    entries = [{"payload": {"task_id": "water", "record": current}}]
    events = [SimpleNamespace(payload=task_event(old, {})),
              SimpleNamespace(payload=task_event(current, old))]
    history_reads = []

    def history(key):
        history_reads.append(key)
        return events

    def forbidden(*args, **kwargs):
        pytest.fail("native history must be replayed once, not fetched again for each event")

    monkeypatch.setattr(module, "read_task_authority_scope", lambda *args, **kwargs: entries)
    monkeypatch.setattr(module, "read_task_record", forbidden)
    monkeypatch.setattr(module, "latest_task", forbidden)
    monkeypatch.setattr(app.durable_store, "read_history", history)
    snapshot = app.protection_snapshot()
    assert len(history_reads) == 1
    for path in ("", "03_计算", "03_计算/old/water.gjf", "03_计算/current"):
        assert snapshot(path), path
    assert not snapshot("inputs/water.gjf")
    assert not snapshot("new.txt")
    assert snapshot("../outside")
    assert len(history_reads) == 1

    entries[0]["payload"]["record"] = {
        **current, "context": {"local_bundle_dir": str(root / "03_计算/new")}}
    assert not snapshot("03_计算/new")
    assert app.is_protected("03_计算/new")
    assert len(history_reads) == 2


def test_protection_snapshot_imports_hash_checked_legacy_event_from_task_directory(application, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    import chem_compute_ops.project_application as app_module
    import chem_compute_ops.project_task_store as task_store
    import chem_compute_ops.task_record_migration as migration
    from chem_compute_ops.project_task_store import (
        _task_authority_key,
        latest_task,
        save_task_event,
    )

    app, _runtime, root, _evidence = application
    bundle = root / "03_计算" / "legacy-bundle"
    bundle.mkdir(parents=True)
    (bundle / "INCAR").write_text("ENCUT = 400\n")
    arguments = {**app.configuration, "task_id": "legacy-event", "local_bundle_dir": str(bundle)}
    save_task_event(
        arguments,
        action="prepare",
        result={
            "status": "prepared",
            "input_identity": {"INCAR": {"sha256": "a" * 64, "bytes": 12}},
        },
    )
    current = latest_task(arguments)
    assert current is not None
    legacy = deepcopy(current)
    legacy["event_id"] = "c" * 32
    legacy["recorded_at_ns"] -= 1
    legacy["context"] = {**legacy["context"], "local_bundle_dir": str(bundle)}
    task_directory = Path(app.authority_context["evidence_root"]) / "daily-tasks" / "legacy-event"
    task_directory.mkdir(parents=True, exist_ok=True)
    legacy_path = task_directory / f"{legacy['recorded_at_ns']:020d}-{legacy['event_id']}.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")

    compact_event = task_event(current, legacy)
    calls = 0

    def history(_key):
        nonlocal calls
        calls += 1
        return [SimpleNamespace(payload=compact_event)] if calls == 1 else []

    migration_calls = []
    import_task_events = migration.import_task_events
    def migration_spy(*args, **kwargs):
        try:
            result = import_task_events(*args, **kwargs)
        except Exception as exc:
            migration_calls.append(type(exc).__name__ + ":" + str(exc))
            raise
        migration_calls.append(result)
        return result
    monkeypatch.setattr(migration, "import_task_events", migration_spy)
    monkeypatch.setattr(app.durable_store, "read_history", history)
    monkeypatch.setattr(app_module, "_task_authority_store", lambda *_args, **_kwargs: app.durable_store)
    monkeypatch.setattr(task_store, "_task_authority_store", lambda *_args, **_kwargs: app.durable_store)
    monkeypatch.setattr(
        app_module,
        "read_task_authority_scope",
        lambda *_args, **_kwargs: [{"payload": {"task_id": "legacy-event", "record": {**current, "input_identity": {}}}}],
    )

    snapshot = app.protection_snapshot()

    assert migration_calls, (calls, legacy_path, app.authority_context)
    assert snapshot("03_计算/legacy-bundle")
    assert snapshot("03_计算/legacy-bundle/INCAR")
    assert calls >= 2
    assert legacy_path.is_file()
    from chem_compute_core.durable_state import DurableStateKey
    authority_key = _task_authority_key(arguments)
    imported = app.durable_store.read(
        DurableStateKey(scope="daily_task_legacy_event", entity_id=authority_key.entity_id + ":" + legacy["event_id"])
    )
    assert imported is not None
    from chem_compute_ops.project_task_store import read_task_record

    reference = f"chem-task://{legacy['project_root_sha256']}/legacy-event/{legacy['event_id']}"
    assert read_task_record(reference, arguments)["event_id"] == legacy["event_id"]


def test_missing_legacy_event_keeps_listing_readable_and_reports_exact_task_event(application, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    import chem_compute_ops.project_application as app_module
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    app, _runtime, root, _evidence = application
    bundle = root / "03_计算" / "uncertain-bundle"
    bundle.mkdir(parents=True)
    arguments = {**app.configuration, "task_id": "missing-event", "local_bundle_dir": str(bundle)}
    save_task_event(
        arguments,
        action="prepare",
        result={"status": "prepared", "input_identity": {"INCAR": {"sha256": "a" * 64, "bytes": 1}}},
    )
    current = latest_task(arguments)
    assert current is not None
    missing_id = "d" * 32
    previous = deepcopy(current)
    previous["event_id"] = missing_id
    previous["recorded_at_ns"] -= 1
    event = task_event(current, previous)
    calls = 0

    def history(_key):
        nonlocal calls
        calls += 1
        return [SimpleNamespace(payload=event)] if calls == 1 else []

    monkeypatch.setattr(app.durable_store, "read_history", history)
    monkeypatch.setattr(
        app_module,
        "read_task_authority_scope",
        lambda *_args, **_kwargs: [{"payload": {"task_id": "missing-event", "record": {**current, "input_identity": {}}}}],
    )
    snapshot = app.protection_snapshot()
    assert snapshot("") is True
    assert snapshot("03_计算/uncertain-bundle") is True
    assert snapshot.protection_warnings == [
        {"code": "task_record_missing", "task_id": "missing-event", "event_id": missing_id}
    ]
    calls = 0
    from chem_compute_ops.project_file_store import ProjectFileStore

    files = ProjectFileStore(
        root,
        Path(app.authority_context["evidence_root"]),
        durable_store=app.durable_store,
        is_protected=app.is_protected,
        protection_snapshot=app.protection_snapshot,
    )
    listing = files.get("")
    assert listing["writable"] is False
    assert listing["protection_warnings"] == snapshot.protection_warnings


def test_native_workbench_never_runs_controlled_without_its_existing_gates(application):
    app, _, root, _ = application
    result = prepare_gaussian(app, execution_mode="controlled")
    assert result["status"] == "blocked"
    assert result["blockers"] == ["native_project_workbench_requires_assist_or_reproducible"]
    assert not (root / "03_计算").exists()


@pytest.fixture
def mcp_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))


def test_mcp_uses_same_native_service_and_history(application, mcp_modules):
    app, _, root, _ = application
    import chem_mcp_server
    import project_tasks

    assert project_tasks.latest_task is latest_task
    result = chem_mcp_server.chem_compute_project_prepare({**app.configuration,
        "task_id": "water", "engine": "gaussian", "input_path": "inputs/water.gjf",
        "input_file": "inputs/water.gjf", "display_name": "水分子_单点", "remote_name": "water_sp", "execute": True})
    assert result["status"] == "prepared", result
    assert app.task("water")["event_id"] == result["event_id"]
    history = app.call("history", {"task_id": "water"})
    assert history["total"] == 1
    status = chem_mcp_server.chem_compute_project_status({"project_root": str(root), "task_id": "water", "execute": False})
    assert "indexed_scheduler_job_required" in status["blockers"]


def test_agent_draft_human_parameter_edit_and_agent_analysis_share_one_task(application, mcp_modules):
    import time

    import chem_mcp_server
    from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter
    from chem_compute_ops.project_file_store import ProjectFileStore
    from chem_compute_ops.workbench_api import create_workbench_app
    from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService
    from starlette.testclient import TestClient

    app, _, root, evidence = application
    (root / "inputs/water.gjf").write_text(
        "%nprocshared=1\n%mem=1GB\n#p HF/STO-3G SP\n\nH2\n\n0 1\n"
        "H 0.0 0.0 0.0\nH 0.0 0.0 0.8\n\n"
    )
    common = {**app.configuration, "task_id": "water", "engine": "gaussian",
              "input_path": "inputs/water.gjf", "input_file": "water.gjf",
              "display_name": "分子频率", "remote_name": "molecule_freq"}
    draft = chem_mcp_server.chem_compute_project_prepare({**common, "execute": False})
    assert draft["status"] == "planned", draft
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store,
        adapters=[GaussianWorkbenchAdapter()], is_protected=app.is_protected)
    project = WorkbenchProject(root, files, app)
    static = evidence / "static"
    static.mkdir()
    service = WorkbenchService([project], stores={project.id: app.durable_store},
        evidence_root=evidence, static_root=static)
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        prefix = f"/api/projects/{project.id}"
        parameters = client.get(prefix + "/parameters/inputs/water.gjf").json()
        edited = client.put(prefix + "/parameters/inputs/water.gjf", json={
            "base_sha256": parameters["source_sha256"],
            "updates": {"route": "#p HF/STO-3G Opt Freq"},
        })
        assert edited.status_code == 200, edited.text
        prepared = chem_mcp_server.chem_compute_project_prepare({**common, "execute": True})
        assert prepared["status"] == "prepared", (prepared.get("blockers"), prepared.get("details"))
        bundle = Path(prepared["workdir"])
        assert b"#p HF/STO-3G Opt Freq" in (bundle / "water.gjf").read_bytes()
        assert app.task("water")["event_id"] == prepared["event_id"]
        archive = Path(__file__).resolve().parents[2] / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
        (bundle / "water.log").write_bytes(archive.read_bytes())
        # A human imports an existing calculation; no scheduler is involved.
        response = client.post(prefix + "/tasks/water/collect", json={
            "arguments": {"backend": "local", "artifact_names": ["water.log"]}})
        assert response.status_code == 202, response.text
        operation_id = response.json()["operation_id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            operation = client.get("/api/operations/" + operation_id).json()
            if operation["status"] in {"completed", "failed"}:
                break
            time.sleep(0.01)
        assert operation["result"]["status"] == "collected", operation
        analyzed = chem_mcp_server.chem_compute_project_analyze({
            "project_root": str(root), "task_id": "water", "execute": True})
        assert analyzed["status"] == "analyzed", analyzed
        assert analyzed["analysis_result"]["ir_spectrum"]["status"] == "available"
        assert app.task("water")["event_id"] == analyzed["event_id"]
        projection = client.get("/projection.json", params={"project": project.id}).json()
        spectrum = next(item for item in projection["figures"] if item["figure_type"] == "spectrum")
        assert spectrum["analysis_id"] == analyzed["analysis_id"]
        assert spectrum["output_identity"] == analyzed["output_identity"]
        assert len(spectrum["series"][0]["points"]) == 1001
        tasks = client.get(prefix + "/tasks/").json()["tasks"]
        assert [task["task_id"] for task in tasks] == ["water"]
        history = app.call("history", {"task_id": "water"})
        assert history["events"][-1]["task_id"] == "water"


def test_orca_agent_draft_human_edit_and_agent_analysis_share_one_task(application, mcp_modules):
    repo = Path(__file__).resolve().parents[3]
    import chem_mcp_server
    from chem_compute_ops.project_file_store import ProjectFileStore
    from chem_compute_ops.workbench_api import create_workbench_app
    from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService
    from chem_compute_orca.workbench_adapter import OrcaWorkbenchAdapter
    from starlette.testclient import TestClient

    app, _, root, evidence = application
    (root / "inputs/water.inp").write_text(
        "! HF STO-3G SP\n%maxcore 256\n%scf MaxIter 200 end\n"
        "* xyz 0 1\nO 0 0 0\nH 0 0 .95\nH .9 0 -.3\n*\n")
    common = {**app.configuration, "task_id": "water-orca", "engine": "orca",
              "input_path": "inputs/water.inp", "input_file": "water.inp",
              "display_name": "ORCA 水分子", "remote_name": "water_orca"}
    draft = chem_mcp_server.chem_compute_project_prepare({**common, "execute": False})
    assert draft["status"] == "planned", draft
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store,
                            adapters=[OrcaWorkbenchAdapter()], is_protected=app.is_protected)
    project = WorkbenchProject(root=root, files=files, application=app)
    service = WorkbenchService([project], evidence_root=evidence, stores={project.id: app.durable_store},
                               static_root=repo / "apps/research_workbench")
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        prefix = "/api/projects/" + project.id
        response = client.put(prefix + "/parameters/inputs/water.inp", json={"engine": "orca",
            "base_sha256": file_identity(root / "inputs/water.inp")["sha256"],
            "updates": {"keywords": "HF STO-3G Opt Freq"}})
        assert response.status_code == 200, response.text
        prepared = chem_mcp_server.chem_compute_project_prepare({**common, "execute": True})
        assert prepared["status"] == "prepared", prepared
        bundle = Path(prepared["preparation_plan"]["local_bundle_dir"])
        assert b"%scf MaxIter 200 end" in (bundle / "water.inp").read_bytes()
        # Synthetic output exercises handoff and projection; it is not real ORCA evidence.
        (bundle / "water.out").write_text(
            "Program Version 6.1.0\nFINAL SINGLE POINT ENERGY -75.0\n"
            "THE OPTIMIZATION HAS CONVERGED\nVIBRATIONAL FREQUENCIES\n"
            "6: 1000.00 cm**-1\n7: 2000.00 cm**-1\n8: 3000.00 cm**-1\n"
            "IR SPECTRUM\nMode freq eps Int T**2 TX TY TZ\ncm**-1 L/(mol*cm) km/mol a.u.\n"
            "6: 1000.00 0.01 42.0 0.1 ( 0 0 0 )\n7: 2000.00 0 0.0 0 ( 0 0 0 )\n"
            "8: 3000.00 0.02 84.0 0.2 ( 0 0 0 )\n****ORCA TERMINATED NORMALLY****\n")
        collected = app.call("collect", {"task_id": "water-orca", "backend": "local", "execute": True,
                                          "artifact_names": ["water.out"]})
        assert collected["status"] == "collected", collected
        analyzed = chem_mcp_server.chem_compute_project_analyze({
            "project_root": str(root), "task_id": "water-orca", "engine": "orca", "execute": True})
        assert analyzed["status"] == "analyzed", analyzed
        parsed = analyzed["analysis_result"]
        assert parsed["vibrations"]["vibirs"] == [42.0, 0.0, 84.0]
        assert parsed["quality"]["status"] == "pass"
        projection = client.get("/projection.json", params={"project": project.id}).json()
        spectrum = next(item for item in projection["figures"] if item["figure_type"] == "spectrum")
        assert spectrum["analysis_id"] == analyzed["analysis_id"]
        assert spectrum["output_identity"] == analyzed["output_identity"]
        assert len(spectrum["series"][0]["points"]) == 1001


def test_independent_scheduler_resources_and_unknown_identity(application, monkeypatch):
    app, runtime, _, _ = application
    prepare = prepare_gaussian(app)
    assert prepare["status"] == "prepared", prepare
    from chem_compute_ops.project_task_store import save_task_event

    args = {**app.configuration, "task_id": "water"}
    hydrated, _ = app.hydrate(args)
    save_task_event(hydrated, action="submit", result={"status": "submitted", "job_id": "123",
        "scheduler_identity": {"owner": "fixture", "workdir": hydrated["remote_workdir"],
                               "submit_time": "2026-11-27T12:00:00"}})
    workdir = hydrated["remote_workdir"]

    def executor(**values):
        if values["tool_id"].startswith("slurm-scontrol:"):
            return {"status": "completed", "exit_code": 0, "stdout": f"JobId=123 JobState=RUNNING UserId=fixture(1000) WorkDir={workdir} NumCPUs=2 NumNodes=1 RunTime=00:00:04 TimeLimit=00:01:00 Partition=test SubmitTime=2026-11-27T12:00:00"}
        return {"status": "completed", "exit_code": 0, "stdout":
            "JobID|JobIDRaw|State|WorkDir|User|ReqCPUS|AllocCPUS|ReqMem|Partition|Elapsed|Timelimit|Submit|\n"
            f"123|123|RUNNING|{workdir}|fixture|1|2|1Gn|test|00:00:04|00:01:00|2026-11-27T12:00:00|\n"}

    runtime.executor = executor
    observed = app.call("status", {"task_id": "water"})
    assert observed["status"] == "running", observed
    allocated = observed["scheduler_resources"]["123"]["allocated"]
    assert allocated["cpus"] == "2"
    assert observed["scheduler_resources"]["123"]["observed_usage"]["max_rss"] == "Not provided"
    task = app.call("tasks", {"view": "full"})["tasks"][0]
    assert task["scheduler"]["state"] == "RUNNING"
    assert task["scheduler"]["allocated"]["cpus"] == "2"
    runtime.executor = lambda **values: {"status": "failed", "exit_code": 255, "stdout": ""}
    failed = app.call("status", {"task_id": "water"})
    assert failed["status"] == "unknown"
    assert not failed["scheduler_terminal_confirmed"]
    failed_task = app.call("tasks", {"view": "full"})["tasks"][0]
    assert failed_task["scheduler"]["query_status"] == "failed"
    assert failed_task["scheduler"]["diagnostics"]
    assert failed_task["action_reasons"]["submit"]


@pytest.mark.parametrize("stamp", [None, "2026-01-01T00:00:00Z"])
def test_monitor_batch_keeps_history_without_reusing_a_failed_refresh(application, stamp):
    from chem_compute_ops.project_task_store import save_task_event

    app, _, _, _ = application
    assert prepare_gaussian(app)["status"] == "prepared"
    args, _ = app.hydrate({**app.configuration, "task_id": "water"})
    saved = {"status": "failed", "observed_at": stamp, "monitor": {"lifecycle": "failed"},
             "next_action": "recover", "recovery": {"source_preserved": True}}
    save_task_event(args, action="monitor", result=saved)
    batch = {"task_ids": ["water"]}
    before = app.call("monitor", batch)["tasks"][0]
    assert before["recovery"] and not before["stale"]
    save_task_event(args, action="monitor", result={
        "status": "unknown", "observed_at": stamp, "blockers": ["transport_failed"],
        "monitor": {"lifecycle": "blocked"},
    })
    result = app.call("monitor", batch)
    row, = result["tasks"]
    assert row["monitor"] == saved["monitor"]
    assert row["last_attempt"]["blockers"] == ["transport_failed"]
    assert row["last_attempt"]["retained_previous"] is True
    assert row["stale"] and result["status"] == "partial"
    assert row["next_action"] == "monitor" and not row["recovery"]


@pytest.mark.parametrize("status", ["blocked", "unknown", "error"])
def test_live_monitor_rejection_cannot_offer_a_recovery_action(application, monkeypatch, status):
    app, _, _, _ = application
    assert prepare_gaussian(app, backend="local")["status"] == "prepared"
    monkeypatch.setattr(app, "_engine_action", lambda *_: {
        "status": status, "blockers": ["observation_failed"], "receipt_sha256": "a" * 64,
    })
    row, = app.call("monitor", {"task_ids": ["water"], "execute": True})["tasks"]
    assert row["monitor"]["failure"]["blockers"] == ["observation_failed"]
    assert row["stale"] and not row["recovery"] and not row["receipt_sha256"]
    assert not row["task_record_ref"] and row["next_action"] == "monitor"


def test_one_shot_monitor_returns_lifecycle_progress_and_recovery_card(application):
    app, runtime, _, _ = application
    prepared = prepare_gaussian(app)
    assert prepared["status"] == "prepared", prepared
    hydrated, _ = app.hydrate({**app.configuration, "task_id": "water"})
    from chem_compute_ops.project_task_store import save_task_event

    save_task_event(hydrated, action="submit", result={
        "status": "submitted", "job_id": "123",
        "scheduler_identity": {"owner": "fixture", "workdir": hydrated["remote_workdir"],
                               "submit_time": "2026-11-27T12:00:00"},
    })
    workdir = hydrated["remote_workdir"]

    def running_executor(**values):
        if values["tool_id"].startswith("slurm-scontrol:"):
            return {"status": "completed", "exit_code": 0, "stdout":
                    f"JobId=123 JobState=RUNNING UserId=fixture(1000) WorkDir={workdir} "
                    "NumCPUs=2 NumNodes=1 RunTime=00:00:04 TimeLimit=00:01:00 "
                    "Partition=test SubmitTime=2026-11-27T12:00:00"}
        return {"status": "completed", "exit_code": 0, "stdout":
                "JobID|JobIDRaw|State|WorkDir|User|ReqCPUS|AllocCPUS|ReqMem|Partition|Elapsed|Timelimit|Submit|\n"
                f"123|123|RUNNING|{workdir}|fixture|1|2|1Gn|test|00:00:04|00:01:00|2026-11-27T12:00:00|\n"}

    runtime.executor = running_executor
    running = app.call("monitor", {"task_id": "water", "include_progress": False})
    assert running["monitor"]["lifecycle"] == "running", running
    assert running["monitor"]["scheduler"]["states"] == ["RUNNING"]
    assert running["next_action"] == "monitor"
    assert running["recovery"]["requires_explicit_new_task_id"] is True
    assert running["task_engine"] == "gaussian"

    def completed_executor(**values):
        if values["tool_id"].startswith("slurm-scontrol:"):
            return {"status": "completed", "exit_code": 0, "stdout":
                    f"JobId=123 JobState=COMPLETED UserId=fixture(1000) WorkDir={workdir} "
                    "NumCPUs=2 NumNodes=1 RunTime=00:00:04 TimeLimit=00:01:00 "
                    "Partition=test SubmitTime=2026-11-27T12:00:00"}
        return {"status": "completed", "exit_code": 0, "stdout":
                "JobID|JobIDRaw|State|WorkDir|User|ReqCPUS|AllocCPUS|ReqMem|Partition|Elapsed|Timelimit|Submit|End|\n"
                f"123|123|COMPLETED|{workdir}|fixture|1|2|1Gn|test|00:00:04|00:01:00|2026-11-27T12:00:00|2026-11-27T12:00:04|\n"}

    runtime.executor = completed_executor
    finished = app.call("monitor", {"task_id": "water", "include_progress": False})
    assert finished["monitor"]["lifecycle"] == "completed", finished
    assert finished["monitor"]["collection"]["status"] == "ready"
    assert finished["next_action"] == "collect"


def test_one_shot_monitor_normalizes_local_cp2k_snapshot_and_recovery(application):
    app, _runtime, root, _ = application
    from chem_compute_ops.project_task_store import save_task_event

    arguments = {"project_root": str(root), "task_id": "cp2k-md", "engine": "md",
                 "backend": "local", "aimd_run_id": "cp2k-md", "execute": True}
    save_task_event(arguments, action="submit", result={
        "status": "submitted", "aimd_run_id": "cp2k-md", "job_ids": [],
    })
    snapshot = {"status": "partial", "state": "exit_unconfirmed", "input_sha256": "c" * 64,
                "last_reported_tail_step": 7, "receipt_sha256": None}
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _args: snapshot)):
        observed = app.call("monitor", {**arguments, "include_progress": True})
    assert observed["monitor"]["lifecycle"] == "unknown", observed
    assert observed["monitor"]["latest_valid_step"] == {"name": "latest_valid_step", "value": 7, "unit": "step"}
    assert observed["next_action"] == "monitor"
    assert observed["recovery"]["tool"] == "md_engine_aimd_run"
    assert observed["recovery"]["requires_new_run_id"] is True
    assert "continuation" not in observed["recovery"]
    persisted = app.task("cp2k-md")
    assert persisted["last_observation"]["monitor_snapshot"]["state"] == "exit_unconfirmed"
    assert persisted["last_observation"]["recovery"]["tool"] == "md_engine_aimd_run"
    for state, status, lifecycle in (("finished", "ok", "completed"), ("stopped", "partial", "stopped")):
        snapshot = {"status": status, "state": state, "engine": "qe", "task": "md",
                    "input_sha256": "c" * 64,
                    "parsed_trajectory": {"last_native_step": 0}, "receipt_sha256": "a" * 64,
                    "checkpoint": {"sha256": "b" * 64}}
        with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _args, data=snapshot: data)):
            observed = app.call("monitor", {**arguments, "aimd_attempt": 2})
        assert observed["monitor"]["lifecycle"] == lifecycle
        assert observed["monitor"]["latest_valid_step"]["value"] == 0
        assert observed["monitor_snapshot"]["convergence"] == observed["monitor"]["convergence"]
        assert observed["monitor"]["convergence"]["status"] == "unknown"
        assert observed["recovery"]["continuation"] == {
            "run_id": "cp2k-md", "attempt": 2, "receipt_sha256": "a" * 64}
        assert observed["monitor"]["process"]["terminal_confirmed"] is True
        persisted = app.task("cp2k-md")
        assert persisted["last_observation"]["receipt_sha256"] == "a" * 64
    snapshot["checkpoint"] = None
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _args: snapshot)):
        old_attempt = app.call("monitor", {**arguments, "aimd_attempt": 1})
        observed = app.call("monitor", {**arguments, "aimd_attempt": 2})
    assert old_attempt["blockers"] == ["aimd_newer_attempt_already_recorded"]
    assert "continuation" not in observed["recovery"]


def test_reopen_verified_native_snapshot_offers_only_bound_status(application):
    _, runtime, root, _ = application
    app = ProjectApplication(root, engines=build_project_engines(runtime))
    args = {"task_id": "surface", "engine": "md", "backend": "local", "aimd_run_id": "slab",
            "aimd_attempt": 2, "execute": True}
    snapshot = {"status": "ok", "state": "finished", "engine": "qe", "task": "single_point",
                "input_sha256": "c" * 64, "receipt_sha256": "a" * 64, "ingest_segment": {"path": "stdout.log"}}
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _: snapshot)):
        assert app.call("monitor", args)["next_action"] == "collect"
    reopened = ProjectApplication(root, engines=build_project_engines(runtime))
    query = {"task_id": "surface"}
    card = reopened.call("tasks", query)["task"]
    assert card["next_call"] == {
        "tool": "chem_compute_call_tool", "compare_receipt_sha256": snapshot["receipt_sha256"],
        "arguments": {"server": "md-engine", "tool": "md_engine_aimd_run",
                      "arguments": {"operation": "status", "project_root": str(root),
                                    "run_id": "slab", "attempt": 2}},
    }
    assert reopened.call("tasks", {**query, "view": "results", "fields": ["next_call"]})["task"][
        "next_call"] == card["next_call"]
    snapshot["output_artifacts"] = {"stdout.log": {"path": str(root / "stdout.log"), "bytes": 20, "sha256": "e" * 64}}
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _: snapshot)):
        collected = reopened.call("collect", {**args, "artifact_names": ["stdout.log"]})
        assert collected.get("collect_executed"), collected.get("blockers")
    bound = reopened.call("tasks", query)["task"]
    assert bound["next_action"] == "analyze" and bound["next_call"] == card["next_call"]
    snapshot.update(status="partial", state="evidence_changed", blockers=["aimd_artifact_changed"])
    snapshot.pop("ingest_segment")
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _: snapshot)):
        assert app.call("monitor", args)["monitor"]["lifecycle"] == "evidence_changed"
    assert reopened.call("tasks", query)["task"].get("next_call") != card["next_call"]


def test_reopen_step_limited_optimization_reviews_evaluated_frames_before_retry(application):
    _, runtime, root, _ = application
    app = ProjectApplication(root, engines=build_project_engines(runtime))
    args = {"task_id": "surface", "engine": "md", "backend": "local", "aimd_run_id": "relax",
            "execute": True}
    snapshot = {"status": "failed", "state": "failed", "engine": "qe", "task": "optimization",
                "input_sha256": "b" * 64, "receipt_sha256": "a" * 64, "exit_code": 3,
                "inspection": {"log": {"optimization_termination": "step_limit"}},
                "ingest_segment": {"path": "stdout.log"},
                "parsed_trajectory": {"last_native_step": 0, "scf": {"converged": 1}, "force_frames": 1}}
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _: snapshot)):
        observed = app.call("monitor", args)
    monitor = observed["monitor"]
    assert monitor["lifecycle"] == "failed"
    assert monitor["latest_valid_step"]["value"] == 0
    assert monitor["convergence"]["status"] == "not_converged"
    assert monitor["collection"]["status"] == "partial_optimization"
    reopened = ProjectApplication(root, engines=build_project_engines(runtime))
    query = {"task_id": "surface"}
    card = reopened.call("tasks", query)["task"]
    assert card["stage"] == "failed" and card["next_action"] == "review"
    assert card["next_call"]["arguments"]["arguments"] == {
        "operation": "status", "project_root": str(root), "run_id": "relax", "attempt": 1,
    }
    assert card["next_call"]["compare_receipt_sha256"] == snapshot["receipt_sha256"]
    snapshot.pop("ingest_segment")
    snapshot.pop("inspection")
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _: snapshot)):
        unknown = app.call("monitor", args)
    assert unknown["monitor"]["convergence"]["status"] == "unknown"
    assert unknown["next_action"] == "recover"
    assert "next_call" not in reopened.call("tasks", query)["task"]


def test_unindexed_aimd_snapshot_is_bound_once_and_rejects_cross_task_reuse(application):
    app, _runtime, root, _ = application
    snapshot = {"status": "partial", "state": "exit_unconfirmed", "engine": "cp2k", "input_sha256": "c" * 64,
                "task": "md", "last_reported_tail_step": 4}
    arguments = {"project_root": str(root), "task_id": "unindexed-cp2k", "engine": "md",
                 "backend": "local", "aimd_run_id": "native-cp2k", "execute": True}
    with task_integrations_scope(TaskIntegrations(monitor_engine=lambda _args: snapshot)):
        first = app.call("monitor", arguments)
    assert first["monitor"]["lifecycle"] == "unknown", first
    assert app.task("unindexed-cp2k")["context"]["aimd_run_id"] == "native-cp2k"

    called = []
    with task_integrations_scope(TaskIntegrations(
        monitor_engine=lambda _args: called.append(True) or snapshot
    )):
        conflict = app.call("monitor", {**arguments, "task_id": "wrong-task"})
    assert conflict["blockers"] == ["aimd_run_id_bound_to_other_task"], conflict
    assert conflict["bound_task_id"] == "unindexed-cp2k"
    assert not called
    assert app.task("wrong-task") is None


def test_local_classical_md_monitor_reuses_persisted_receipt(application):
    app, _runtime, root, _ = application
    from chem_compute_ops.project_task_store import save_task_event

    arguments = {"project_root": str(root), "task_id": "openmm-md", "engine": "md",
                 "backend": "local", "execute": True}
    save_task_event(arguments, action="submit", result={
        "status": "completed", "run_id": "openmm-md-1", "complete": True,
        "last_step": 120, "checkpoint_chain": {
            "status": "verified_parents", "last_checkpoint_sha256": "a" * 64,
        }, "segments": [{"start_step": 0, "end_step": 120}],
    })
    observed = app.call("monitor", arguments)
    assert observed["monitor"]["lifecycle"] == "completed", observed
    assert observed["monitor"]["latest_valid_step"] == {"name": "latest_valid_step", "value": 120, "unit": "step"}
    assert observed["next_action"] == "review_checkpoint"
    assert observed["monitor"]["process"]["terminal_confirmed"] is False
    assert observed["recovery"]["checkpoint_status"] == "recorded_unverified"


def test_monitor_requires_explicit_convergence_markers():
    summary = ProjectApplication._convergence_summary
    assert summary({"normal_termination": True})["status"] == "unknown"
    assert summary({"normal_termination": True, "optimization_converged": False})["status"] == "not_converged"
    assert summary({"parsed": {"irc_converged": True}})["status"] == "converged"


def test_historical_unbound_job_keeps_observed_facts_without_mutation_actions(application):
    app, runtime, _, _ = application
    prepare_gaussian(app)
    from chem_compute_ops.project_task_store import save_task_event

    hydrated, _ = app.hydrate({**app.configuration, "task_id": "water"})
    save_task_event(hydrated, action="submit", result={"status": "submitted", "job_id": "123"})
    workdir = hydrated["remote_workdir"]

    def executor(**values):
        if values["tool_id"].startswith("slurm-scontrol:"):
            return {"status": "failed", "exit_code": 1, "stdout": "", "stderr": "Invalid job id specified"}
        return {"status": "completed", "exit_code": 0, "stdout":
            "JobID|JobIDRaw|JobName|State|ExitCode|WorkDir|User|AllocCPUS|Elapsed|Submit|End|\n"
            f"123|123|water|OUT_OF_MEMORY|0:125|{workdir}|fixture|52|00:02:06|2026-11-25T14:32:43|2026-11-25T14:34:49|\n"}

    runtime.executor = executor
    observed = app.call("status", {"task_id": "water"})
    assert observed["status"] == "unknown"
    assert observed["scheduler_identity_verified"] is False
    assert observed["scheduler_terminal_confirmed"] is False
    task = app.call("tasks", {"view": "full"})["tasks"][0]
    assert task["scheduler"]["state"] == "OUT_OF_MEMORY"
    assert task["scheduler"]["query_status"] == "unverified"
    assert task["scheduler"]["identity_verified"] is False
    assert task["scheduler"]["allocated"]["cpus"] == "52"
    assert task["scheduler"]["elapsed"] == "00:02:06"
    assert task["scheduler"]["exit_code"] == "0:125"
    assert not set(task["available_actions"]) & {"cancel", "collect", "recover"}
    for action in ("cancel", "collect", "recover"):
        assert "历史记录" in task["action_reasons"][action]


def test_task_listing_formats_native_log_array_for_the_log_view(application):
    app, _, _, _ = application
    prepare_gaussian(app)
    from chem_compute_ops.project_task_store import save_task_event

    hydrated, _ = app.hydrate({**app.configuration, "task_id": "water"})
    files = [{"name": "gaussian.log", "status": "observed", "text": "SCF Done: -75.0\n", "truncated": True},
             {"name": "stderr.log", "status": "missing"}]
    save_task_event(hydrated, action="status", result={"status": "running", "logs": files,
                    "observed_at": "2026-11-28T01:00:00+00:00"})
    logs = app.call("tasks", {"view": "full"})["tasks"][0]["logs"]
    assert "SCF Done: -75.0" in logs["text"]
    assert "stderr.log" in logs["text"] and "文件不存在" in logs["text"]
    assert logs["truncated"] is True
    assert logs["files"] == files
    assert logs["observed_at"] == "2026-11-28T01:00:00+00:00"


def test_large_native_log_frame_uses_bounded_snapshot_without_display_truncation(tmp_path, monkeypatch):
    import shlex
    import subprocess

    from chem_compute_ops.remote_log_tail import build_remote_log_tail_command

    from chem_compute_core import runtime_support
    from chem_compute_ops import project_execution

    root = tmp_path / "run"
    root.mkdir()
    (root / "OUTCAR").write_text("readable output line\n" * 4000)
    names = ["OSZICAR", "OUTCAR", "vasp.out", "vasp.err"]
    command = build_remote_log_tail_command(workdir=str(root), names=names, remote_root=str(tmp_path))
    frame = subprocess.run(shlex.split(command), capture_output=True, text=True, check=True).stdout
    assert len(frame) > 20000
    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        return {"status": "completed", "exit_code": 0, "stdout": frame, "stderr": ""}

    def display_runner(**kwargs):
        return {"status": "completed", "exit_code": 0, "stdout": frame[-20000:],
                "stderr": "", "workdir": str(root)}

    monkeypatch.setattr(runtime_support, "run_process", display_runner)
    monkeypatch.setattr(project_execution, "run_remote_snapshot_process", snapshot)
    monkeypatch.setattr(project_execution, "remote_slurm_monitor_snapshot", lambda args: {
        "jobs": {"lookup_by_job": {}, "errors_by_job": {}, "accounting_by_job": {}}})
    monkeypatch.setattr(project_execution, "latest_task", lambda args: {})
    runtime = ProjectExecutionRuntime()
    result = runtime.observe({"target": "fixture", "job_ids": ["123"], "execute": True,
        "include_logs": True, "remote_workdir": str(root), "remote_root": str(tmp_path)}, names)
    assert len(calls) == 1 and calls[0]["tool_id"] == "project-log-tail"
    outcar = result["logs"][1]
    assert outcar["status"] == "observed" and outcar["truncated"] is True
    assert len(outcar["text"].encode()) == 32768
    assert "readable output line" in outcar["text"]
    assert result["logs"][0]["status"] == "missing"


def test_vasp_logs_survive_empty_progress_and_reach_authority_and_listing(application):
    from chem_compute_ops.project_task_store import save_task_event
    from chem_compute_vasp.project_engine import VaspProjectEngine

    app, runtime, root, evidence = application
    args = {**app.configuration, "engine": "vasp", "task_id": "vasp-log",
            "remote_workdir": "/fixture/project/vasp-log", "workdir": str(root / "03_计算/vasp-log")}
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123"})
    text = "OUTCAR real diagnostic line\n" * 1500
    logs = [{"name": "OSZICAR", "status": "observed", "text": "", "truncated": False},
            {"name": "OUTCAR", "status": "observed", "text": text, "truncated": True},
            {"name": "vasp.out", "status": "missing"}, {"name": "vasp.err", "status": "missing"}]
    runtime.observe = lambda arguments, names: {
        "status": "unknown", "scheduler_terminal_confirmed": False,
        "blockers": ["scheduler_submission_identity_not_bound"], "logs": logs,
        "observed_at": "2026-11-28T02:00:00+00:00"}
    app.engines["vasp"] = VaspProjectEngine(runtime)
    result = app.call("logs", {"task_id": "vasp-log"})
    assert result["status"] == "unknown" and result["event_id"]
    assert result["progress"]["electronic_history"] == {
        "status": "unavailable", "reason": "oszicar_empty"}
    task = next(task for task in app.call("tasks", {"view": "full"})["tasks"]
                if task["task_id"] == "vasp-log")
    assert len(task["logs"]["text"]) > 1000
    assert text in task["logs"]["text"]
    assert task["logs"]["source"] == "remote_file_tail"
    assert task["logs"]["files"] == logs
    assert not list(evidence.glob("vasp-log-observation-*"))


def test_submit_uses_existing_stage_and_project_reservation_once(application):
    app, runtime, _root, _ = application
    lease = authorization_create_project_lease({**app.configuration, "lease_id": "lease.test.native",
        "ttl_seconds": 3600, "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB", "walltime_budget": "00:01:00"})
    app.configuration["project_lease_path"] = lease["lease_path"]
    result = prepare_gaussian(app)
    assert result["status"] == "prepared", result
    record = app.task("water")
    identity = record["input_identity"]
    calls = []

    def executor(**values):
        calls.append(values["tool_id"])
        if values["tool_id"] == "project-owner":
            stdout = "fixture\n"
        elif values["tool_id"] == "sbatch":
            stdout = "123\n"
        else:
            stdout = "\n".join(f"__CHEM_INPUT__\t{name}\t{item['bytes']}\t{item['sha256']}" for name, item in identity.items())
        return {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""}

    runtime.executor = executor
    first = app.call("submit", {"task_id": "water", "execute": True})
    assert first["status"] == "submitted", json.dumps(first, ensure_ascii=False, indent=2)
    assert first["job_id"] == "123"
    stage = stage_response_from_payload(first)
    assert stage["source_mode"] == "real.remote" and stage["scheduler_accepted"]
    assert not stage["execution_completed"] and not stage["scientific_qualification_passed"]
    second = app.call("submit", {"task_id": "water", "execute": True})
    assert second["submission_reused"] is True, second
    assert calls.count("sbatch") == 1
    assert app.task("water")["scheduler_identity"]["owner"] == "fixture"


def test_snapshot_lock_is_same_as_file_store(application):
    app, _, root, _ = application
    expected = Path(app.authority_context["evidence_root"]) / "project-file-revisions" / hashlib.sha256(str(root).encode()).hexdigest() / "project-files"
    assert project_files_lock(app.configuration) == expected


def test_scheduler_job_reuse_is_not_a_completion(application):
    app, runtime, _, _ = application
    prepare_gaussian(app)
    from chem_compute_ops.project_task_store import save_task_event

    args, _ = app.hydrate({"task_id": "water"})
    workdir = args["remote_workdir"]
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123",
        "scheduler_identity": {"owner": "fixture", "workdir": workdir, "target": "fixture",
                               "submit_time": "2026-11-27T12:00:00"}})
    runtime.executor = lambda **values: {"status": "completed", "exit_code": 0, "stderr": "", "stdout": (
        f"JobId=123 JobState=COMPLETED UserId=fixture(1000) WorkDir={workdir} SubmitTime=2026-11-27T13:00:00"
        if values["tool_id"].startswith("slurm-scontrol:") else
        f"JobID|State|WorkDir|User|Submit|\n123|COMPLETED|{workdir}|fixture|2026-11-27T13:00:00|\n")}
    status = app.call("status", {"task_id": "water"})
    assert status["status"] == "unknown"
    assert not status["scheduler_terminal_confirmed"]
    assert status["scheduler"]["jobs"]["errors_by_job"]["123"]["failure_class"] == "scheduler_job_identity_mismatch"


def test_prepare_without_resources_is_saved_but_not_submit_ready(application):
    app, _, _, _ = application
    app.configuration.pop("resources")
    prepared = prepare_gaussian(app)
    assert prepared["status"] == "prepared" and prepared["can_submit"] is False
    task = app.call("tasks", {"view": "full"})["tasks"][0]
    assert task["engine"] == "gaussian" and task["title"] == "水分子_单点"
    assert task["check_status"] == "configuration_required"
    assert task["task_card"]["next_action"] == "configure"
    assert "submit" not in task["available_actions"]


def test_mcp_native_submit_reuses_service_without_creating_codex_worker(application, monkeypatch, mcp_modules):
    app, _, root, _ = application
    lease = authorization_create_project_lease({**app.configuration, "lease_id": "lease.test.mcp-native",
        "ttl_seconds": 3600, "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB", "walltime_budget": "00:01:00"})
    app.configuration["project_lease_path"] = lease["lease_path"]
    prepared = prepare_gaussian(app)
    assert prepared["status"] == "prepared"
    import chem_mcp_server

    record = app.task("water")
    identity = record["input_identity"]

    def executor(*, target, remote_command, timeout_seconds, expected_outputs, tool_id, side_effect_level, **kwargs):
        if tool_id == "project-owner":
            stdout = "fixture\n"
        elif tool_id == "sbatch":
            stdout = "123\n"
        elif tool_id.startswith("slurm-"):
            stdout = ""
        else:
            stdout = "\n".join(f"__CHEM_INPUT__\t{name}\t{item['bytes']}\t{item['sha256']}" for name, item in identity.items())
        return {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""}

    import mcp_project_adapters

    monkeypatch.setattr(mcp_project_adapters, "run_remote_process", executor)
    monkeypatch.setattr(__import__("project_background"), "register_submission_monitor",
        lambda *args, **kwargs: pytest.fail("native workbench task must not create a Codex worker"))
    submitted = chem_mcp_server.chem_compute_project_submit({"project_root": str(root), "task_id": "water", "execute": True})
    assert submitted["status"] == "submitted", submitted
    assert submitted["background_monitor"]["reason"] == "independent_service_owns_monitoring"
    assert app.task("water")["job_ids"] == ["123"]


def test_large_stage_script_uses_stdin_and_same_lease_receipt(application):
    app, _, _, _ = application
    from chem_compute_ops.project_remote_inputs import mutation

    lease = authorization_create_project_lease({**app.configuration, "lease_id": "lease.test.streaming",
        "ttl_seconds": 3600, "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB", "walltime_budget": "00:01:00"})
    values = {**app.configuration, "project_lease_path": lease["lease_path"],
              "remote_workdir": "/fixture/project/calculations/native_01"}
    calls = []
    result = mutation(values, lambda **kwargs: calls.append(kwargs) or {
        "status": "completed", "exit_code": 0, "stdout": ""}, "#" + "x" * 70_000,
        paths=[values["remote_workdir"]], engine="gaussian")
    assert result["execution_record"]["status"] == "ok"
    assert calls[0]["remote_command"] == "bash -s"
    assert len(calls[0]["stdin_text"]) > 64 * 1024


def test_native_mlip_manifest_binds_remote_inputs_and_reuses_completed_batch(application, monkeypatch):
    app, runtime, root, _ = application
    from chem_compute_ml import mlip_runtime

    remote_manifest = "/fixture/project/calculations/ml_batch_01/batch.json"
    structure = "/fixture/project/structures/a.cif"
    weight = "/fixture/runtime/models/mock.pth"
    manifest = {"schema_version": "chem_mlip_batch_manifest.v1", "operation": "score",
        "model": "sevennet", "weight_ref": "known", "structures": [structure],
        "results_path": remote_manifest + ".results.jsonl", "summary_path": remote_manifest + ".summary.json"}
    (root / "inputs/batch.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(mlip_runtime, "REMOTE_RUNTIME_ROOT", "/fixture/runtime")
    monkeypatch.setattr(mlip_runtime, "REMOTE_MLIP_ROOT", "/fixture/project")
    monkeypatch.setattr(mlip_runtime, "REMOTE_DEFAULT_TARGET", "fixture")
    monkeypatch.setattr(mlip_runtime, "WEIGHTS", {"sevennet": {"known": {"status": "ready", "path": weight}}})
    monkeypatch.setattr(runtime, "inspect_dependencies", lambda args, paths, roots: {
        name: {"sha256": hashlib.sha256(name.encode()).hexdigest(), "bytes": 100} for name in paths})
    lease = authorization_create_project_lease({**app.configuration, "lease_id": "lease.test.mlip-native",
        "ttl_seconds": 3600, "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB", "walltime_budget": "00:01:00"})
    app.configuration["project_lease_path"] = lease["lease_path"]
    prepared = app.call("prepare", {"task_id": "batch", "engine": "ml", "manifest_path": "inputs/batch.json",
        "display_name": "ML_预筛选", "remote_name": "ml_batch", "execute": True})
    assert prepared["status"] == "prepared" and prepared["can_submit"], prepared
    plan = app.task("batch")["preparation_plan"]
    assert set(plan["check"]["remote_input_identity"]) == {structure, weight}
    identity = app.task("batch")["input_identity"]
    calls = []

    def executor(**values):
        calls.append(values["tool_id"])
        stdout = (json.dumps({"status": "completed", "manifest_path": remote_manifest,
            "task_count": 1, "status_counts": {"completed": 1}, "model": "sevennet"})
            if values["tool_id"] == "mlip_submit_batch" else
            "\n".join(f"__CHEM_INPUT__\t{name}\t{item['bytes']}\t{item['sha256']}" for name, item in identity.items()))
        return {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""}

    runtime.executor = executor
    first = app.call("submit", {"task_id": "batch", "execute": True})
    assert first["status"] == "completed", json.dumps(first, ensure_ascii=False, indent=2)
    assert first["mlip_batch_completed"] is True
    assert first["result_summary"]["remote_manifest_path"] == remote_manifest
    row = app.call("tasks", {"view": "full"})["tasks"][0]
    assert not row["can_submit"]
    assert not {"prepare", "submit"}.intersection(row["available_actions"])
    preview = app.call("submit", {"task_id": "batch", "execute": False})
    assert preview["submission_reused"] and preview["can_submit"] is False
    assert preview["next_action"] == "collect"
    second = app.call("submit", {"task_id": "batch", "execute": True})
    assert second["submission_reused"] is True, second
    assert calls.count("mlip_submit_batch") == 1


def test_prepared_tpr_uses_existing_gromacs_route_and_bound_resources(application, monkeypatch):
    app, runtime, root, _ = application
    from chem_compute_md import gromacs_request_plan

    (root / "inputs/run.tpr").write_bytes(b"prepared-tpr-fixture\0")
    monkeypatch.setattr(gromacs_request_plan, "_declared_ssh_hosts", lambda: {"fixture"})
    lease = authorization_create_project_lease({**app.configuration, "lease_id": "lease.test.native-md",
        "ttl_seconds": 3600, "resource_budget": "nodes<=1; ntasks<=1; memory<=1GB", "walltime_budget": "00:01:00"})
    app.configuration["project_lease_path"] = lease["lease_path"]
    prepared = app.call("prepare", {"task_id": "md", "engine": "md", "tpr_path": "inputs/run.tpr",
        "display_name": "MD_运行", "remote_name": "md_run", "execute": True})
    assert prepared["status"] == "prepared" and prepared["can_submit"], prepared
    identity = app.task("md")["input_identity"]
    commands = []

    def executor(**values):
        commands.append(values)
        if values["tool_id"] == "md-gromacs-submit":
            assert "#SBATCH --mem=1G" in values["remote_command"]
            assert identity["run.tpr"]["sha256"] in values["remote_command"]
            stdout = "JOB_ID=123\n"
        elif values["tool_id"] == "project-owner":
            stdout = "fixture\n"
        elif values["tool_id"].startswith("slurm-"):
            stdout = ""
        else:
            stdout = "\n".join(f"__CHEM_INPUT__\t{name}\t{item['bytes']}\t{item['sha256']}" for name, item in identity.items())
        return {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""}

    runtime.executor = executor
    submitted = app.call("submit", {"task_id": "md", "execute": True})
    assert submitted["status"] == "submitted", submitted
    assert submitted["job_id"] == "123"
    assert submitted["scheduler_identity"]["owner"] == "fixture"


def collect_fixture_outputs(app, runtime, outputs, task_id, *, collect=True):
    from chem_compute_ops.project_task_store import save_task_event
    args, _ = app.hydrate({"task_id": task_id})
    workdir = args["remote_workdir"]
    save_task_event(args, action="submit", result={"status": "submitted", "job_id": "123",
        "scheduler_identity": {"owner": "fixture", "workdir": workdir, "target": "fixture",
                               "submit_time": "2026-11-27T12:00:00"}})

    def executor(**values):
        tool = values["tool_id"]
        if tool.startswith("slurm-scontrol:"):
            stdout = f"JobId=123 JobState=COMPLETED UserId=fixture(1000) WorkDir={workdir} SubmitTime=2026-11-27T12:00:00 ExitCode=0:0"
        elif tool.startswith("slurm-sacct:"):
            stdout = f"JobID|State|WorkDir|User|Submit|\n123|COMPLETED|{workdir}|fixture|2026-11-27T12:00:00|\n"
        elif tool == "project-artifact-list":
            stdout = "\n".join(outputs)
        elif tool == "project-artifact-manifest":
            stdout = json.dumps({"schema_version": "chem.compute.remote-artifact-manifest.v1",
                "artifacts": [{"filename": name, "sha256": hashlib.sha256(content).hexdigest(),
                               "byte_size": len(content)} for name, content in outputs.items()]})
        else:
            raise AssertionError(tool)
        return {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""}

    def transfer(*, expected_outputs, **values):
        assert len(expected_outputs) == len(values["command"][2:-1])
        for path in expected_outputs:
            Path(path).write_bytes(outputs[Path(path).name])
        return {"status": "completed", "exit_code": 0}

    runtime.executor, runtime.transfer = executor, transfer
    if not collect:
        return None
    collected = app.call("collect", {"task_id": task_id, "execute": True})
    return collected


@pytest.mark.parametrize("engine", ["orca", "gaussian"])
def test_native_mcp_collect_parse_binds_first_download_and_rechecks_bytes(application, monkeypatch, engine, mcp_modules):
    import chem_mcp_server
    import mcp_project_adapters

    app, runtime, root, _ = application
    if engine == "orca":
        (root / "inputs/water.inp").write_text(
            "! HF STO-3G SP\n%maxcore 256\n* xyz 0 1\nO 0 0 0\nH 0 0 .95\nH .9 0 -.3\n*\n"
        )
        prepared = app.call("prepare", {"task_id": "water", "engine": engine, "execute": True,
            "input_path": "inputs/water.inp", "input_file": "water.inp",
            "display_name": "ORCA water", "remote_name": "water_orca"})
        name, output = "water.out", b"FINAL SINGLE POINT ENERGY -75.0\n****ORCA TERMINATED NORMALLY****\n"
    else:
        prepared = prepare_gaussian(app)
        name, output = "water.log", b"SCF Done: E(RHF) = -75.0\nNormal termination of Gaussian\n"
    assert prepared["status"] == "prepared", prepared
    collect_fixture_outputs(app, runtime, {name: output}, "water", collect=False)
    calls = []
    monkeypatch.setattr(mcp_project_adapters, "run_remote_process", lambda **kw:
        calls.append(kw["tool_id"]) or runtime.executor(**kw))
    monkeypatch.setattr(mcp_project_adapters, "run_process", lambda **kw:
        calls.append("transfer") or runtime.transfer(**kw))
    args = {"project_root": str(root), "task_id": "water", "engine": engine,
            "parse": True, "execute": True, "receipt_detail": "full"}
    if engine == "orca":
        from packages.chem_compute_core.tests._mcp_test_helpers import (
            call_mcp_tool,
            initialize_mcp,
            skill_example,
            start_mcp_server,
        )

        tool = "chem_compute_project_collect"
        example = skill_example("chem-real-compute-orchestration", tool, case="native_orca_outputs")
        example.pop("project_lease_path")
        args = {**example, "task_id": "water", "project_root": str(root)}
        from chem_compute_ops.project_task_store import task_recovery_card

        submitted = app.task("water")
        assert task_recovery_card(submitted)["next_call"]["tool"] == "chem_compute_project_status"
        finished = {**submitted, "lifecycle_stage": "completed", "scheduler_terminal_confirmed": True}
        assert "next_call" not in task_recovery_card({**finished, "scheduler_terminal_confirmed": False})
        assert "next_call" not in task_recovery_card({**finished, "preparation_plan": {}})
        collect_call = task_recovery_card(finished)["next_call"]
        assert collect_call["tool"] == tool
        assert collect_call["arguments"] == {k: args[k] for k in ("project_root", "task_id", "execute", "parse")}
        stopped = {**finished, "task_intent": {"goal": "save files", "stop_after": "collected"}}
        assert not task_recovery_card(stopped)["next_call"]["arguments"].get("parse")
        assert "next_call" not in task_recovery_card({**finished, "incomplete_collection": ["water.hess"]})
        with start_mcp_server("compute", env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(root),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(application[3]),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        }) as process:
            initialize_mcp(process)
            preview = call_mcp_tool(process, tool, {**args, "execute": False}, 2)
            assert preview["status"] == "planned" and not preview["collect_executed"]
        args = {**collect_call["arguments"], "receipt_detail": "full"}
    collect = chem_mcp_server.chem_compute_project_collect
    assert collect({**args, "execute": False})["status"] == "planned"
    assert not calls
    first = collect(args)
    assert first["status"] == "analyzed", first
    assert first["output_collected"] and first["output_parsed"] and first["files_written"]
    assert first["output_identity"][name]["sha256"] == hashlib.sha256(output).hexdigest()
    assert app.task("water")["output_identity"] == first["output_identity"]
    assert not first["scientific_qualification_passed"]
    from chem_compute_ops.project_task_store import recorded_result_card

    record = app.task("water")
    card = recorded_result_card(record)
    assert card["analysis_status"] == "recorded" and card["analysis_id"] == first["analysis_id"]
    assert card["metrics"]["last_scf_energy_hartree"] == -75.0
    if engine == "orca":
        quality = first["analysis_result"]["quality"]
        only_files = {**record, "operation_results": {}, "action": "collect", "status": "collected"}
        analysis = task_recovery_card(only_files)["next_call"]
        assert analysis["tool"] == "chem_compute_project_analyze"
        before = list(calls)
        reread = chem_mcp_server.chem_compute_project_analyze({**analysis["arguments"], "receipt_detail": "full"})
        assert reread["status"] == "analyzed" and reread["action"] == "analyze"
        assert reread["analysis_reused"] and reread["analysis_id"] == first["analysis_id"]
        assert reread["analysis_result"] == first["analysis_result"]
        assert not reread.get("collect_executed") and not reread.get("files_written")
        assert not {"remote_collection_observation", "transfer", "collection", "artifacts"} & reread.keys()
        assert calls == before
        assert "next_call" not in task_recovery_card({**only_files, "output_identity": {}})
        assert "next_call" not in task_recovery_card({**only_files, "output_origin": "local_import"})
        assert card["metrics"]["quality"]["method_species_binding"] == quality["method_species_binding"]
        assert card["metrics"]["quality"]["blockers"] == quality["blockers"]
    assert (card["stage"], card["next_action"]) == ("collected", "review")
    assert not card["can_promote_to_success"]
    assert "metrics" not in recorded_result_card({**record, "calculation_id": "other"})
    assert "metrics" not in recorded_result_card({**record, "analysis_id": "analysis.stale"})
    assert "metrics" not in recorded_result_card({**record, "parser_parameters": {"changed": True}})
    interrupted = recorded_result_card({**record, "incomplete_collection": ["missing"]})
    assert interrupted["next_action"] == "collect"
    # A saved analysis alone cannot prove a later local process has stopped.
    running = {**record, "lifecycle_stage": None, "action": "monitor", "status": "running",
               "job_ids": [], "scheduler_terminal_confirmed": False,
               "local_run_id": "local-water", "local_process_status": "running",
               "local_terminal_confirmed": False}
    progress = recorded_result_card(running)
    assert (progress["stage"], progress["next_action"]) == ("running", "monitor")
    saved = record["operation_results"]["analyze"]
    for changed in ({"analysis_signature": "1" * 64}, {"analysis_id": "analysis.stale"},
                    {"output_parsed": False}, {"integrity_passed": False}, {"status": "failed"}):
        altered = {**record, "operation_results": {"analyze": {**saved, **changed}}}
        assert "metrics" not in recorded_result_card(altered)
    second = collect(args)
    assert second["analysis_id"] == first["analysis_id"] and second["analysis_reused"]
    assert second["action"] == "collect" and second["run_id"] != first["run_id"]
    assert not second["files_written"] and calls.count("transfer") == 1
    assert all(item["reused"] for item in second["artifacts"])
    (Path(app.task("water")["context"]["workdir"]) / name).write_bytes(b"changed")
    blocked = collect(args)
    assert blocked["status"] == "blocked" and not blocked.get("output_parsed")
    assert "collected_output_conflict:" + name in blocked["blockers"]
    assert calls.count("transfer") == 1


@pytest.mark.parametrize("engine", ["gaussian", "vasp"])
@pytest.mark.parametrize("recovery_mode", ["original", "final_geometry"])
def test_native_collect_parse_and_new_run_preserve_parent(application, engine, recovery_mode, monkeypatch):
    app, runtime, root, _ = application
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "tools" / "mcp"))
    if engine == "vasp":
        fixtures = repo / "packages/chem_compute_vasp/tests/fixtures"
        source = root / "vasp-inputs"
        source.mkdir()
        (source / "POSCAR").write_bytes((fixtures / "contcar_minimal_converged.txt").read_bytes().replace(b"0.500000 0.500000", b"0.400000 0.500000"))
        (source / "INCAR").write_text("ENCUT=400\nNSW=0\nIBRION=-1\nEDIFF=1E-6\n")
        (source / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
        (source / "POTCAR").write_text("\n".join(f"TITEL = PAW_PBE {symbol}\nVRHFIN ={symbol}:\nEnd of Dataset" for symbol in ["Pt", "C", "O"]))
        outputs = {name: (fixtures / filename).read_bytes() for name, filename in {
            "OUTCAR": "outcar_minimal_converged.txt", "vasprun.xml": "vasprun_minimal_converged.xml",
            "CONTCAR": "contcar_minimal_converged.txt"}.items()}
        prepared = app.call("prepare", {"task_id": "native", "engine": engine,
            "source_directory": "vasp-inputs", "display_name": "模拟_单点", "remote_name": "native_sp", "execute": True})
    else:
        outputs = {"water.log": b"SCF Done: E(RHF) = -75.0\nNormal termination of Gaussian\n"}
        if recovery_mode == "final_geometry":
            source = root / "inputs"
            (source / "water.gjf").write_text(
                "%nprocshared=1\n%mem=1GB\n#p hf/sto-3g sp\n\nH2 original title\n\n0 1\n"
                "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
            )
            outputs = {"water.log": (repo / "packages/chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log").read_bytes()}
        prepared = prepare_gaussian(app, task_id="native")
    assert prepared["status"] == "prepared", prepared
    collected = collect_fixture_outputs(app, runtime, outputs, "native")
    assert collected["status"] == "collected", collected
    stage = stage_response_from_payload(collected)
    assert stage["source_mode"] == "real.remote"
    assert stage["output_collected"] and stage["integrity_passed"]
    assert stage["files_written"] and not stage["scientific_qualification_passed"]
    assert set(collected["output_identity"]) == set(outputs)
    assert not collected["remote_collection_observation"]["source_issuance_authenticated"]
    second = app.call("collect", {"task_id": "native", "execute": True})
    assert second["status"] == "collected" and all(item["reused"] for item in second["artifacts"])
    assert not stage_response_from_payload(second)["files_written"]
    analyzed = app.call("analyze", {"task_id": "native", "execute": True})
    assert analyzed["status"] == "analyzed", analyzed
    stage = stage_response_from_payload(analyzed)
    assert stage["output_parsed"] and stage["output_collected"] and stage["integrity_passed"]
    assert not stage["scientific_qualification_passed"]
    assert analyzed["output_parsed"] is True
    assert analyzed["analysis_id"].startswith("analysis.")
    assert analyzed["scientific_qualification_passed"] is False
    assert analyzed["analysis_result"].get("energy_ev" if engine == "vasp" else "last_scf_energy_hartree") is not None
    parent = app.task("native")
    old_bundle = Path(parent["context"]["workdir"])
    before = {path.name: file_identity(path) for path in old_bundle.iterdir() if path.is_file()}
    arguments = {"task_id": "native", "new_task_id": "next", "recovery_mode": recovery_mode}
    if engine == "vasp" and recovery_mode == "final_geometry":
        arguments.update(incar_overrides={"IBRION": 2, "NSW": 80},
                         parameter_reasons={"IBRION": "改用共轭梯度", "NSW": "本轮最多八十步"})
    else:
        invalid = app.call("recover", {**arguments, "incar_overrides": {"NSW": 80}})
        assert "incar_overrides_require_vasp_final_geometry" in invalid["blockers"]
    preview = app.call("recover", {**arguments, "execute": False})
    assert preview["status"] == "planned", preview
    assert not Path(preview["new_workdir"]).exists()
    assert app.task("next") is None
    if recovery_mode == "final_geometry":
        if engine == "gaussian":
            from project_host import _recover_geometry

            source, event = app.hydrate({"task_id": "native"})
            generated = {k: v for k, v in event.items() if k != "preparation_plan"}
            recovered = _recover_geometry(
                {**arguments, "_recovery_workdir": preview["new_workdir"],
                 "new_remote_workdir": preview["new_remote_workdir"], "execute": False},
                source, generated, runtime.executor,
            )
            assert recovered["status"] == "planned", recovered
            assert recovered["input_identity"] == preview["input_identity"]
            assert not recovered["submission_performed"]
        artifact = "CONTCAR" if engine == "vasp" else "water.log"
        (old_bundle / artifact).write_bytes(outputs[artifact] + b"\ntampered\n")
        changed = app.call("recover", {**arguments, "execute": True})
        assert "recovery_output_identity_changed" in changed["blockers"], changed
        assert app.task("next") is None
        (old_bundle / artifact).write_bytes(outputs[artifact])
        sealed_input = "POSCAR" if engine == "vasp" else "water.gjf"
        original_bytes = (old_bundle / sealed_input).read_bytes()
        (old_bundle / sealed_input).write_bytes(original_bytes + b"\nparent input changed\n")
        changed = app.call("recover", {**arguments, "execute": True})
        assert "recovery_original_input_identity_changed" in changed["blockers"], changed
        (old_bundle / sealed_input).write_bytes(original_bytes)
    if recovery_mode == "final_geometry":
        # The MCP host uses the same native recovery port and authority, even
        # though it still retains its specialized legacy VASP recovery hook.
        from project_host import project_task_tools

        handler = next(tool.handler for tool in project_task_tools(runtime.executor)
                       if tool.name == "chem_compute_project_recover")
        recovered = handler({**arguments, "project_root": str(root), "execute": True})
    else:
        recovered = app.call("recover", {**arguments, "execute": True})
    assert recovered["status"] == ("prepared" if recovery_mode == "final_geometry" else "inputs_recovered"), recovered
    child = app.task("next")
    child_bundle = Path(child["context"]["workdir"])
    assert child_bundle != old_bundle
    assert child["lineage"]["parent_calculation_id"] == parent["calculation_id"]
    assert child["lineage"]["parent_task_id"] == "native"
    assert child["lineage"]["recovery_mode"] == recovery_mode
    name = "POSCAR" if engine == "vasp" else "water.gjf"
    child_bytes = (child_bundle / name).read_bytes()
    assert child["context"]["input_path"] == str(child_bundle / name)
    if recovery_mode == "final_geometry":
        assert child["lineage"]["source_artifact"]["sha256"] == before[artifact]["sha256"]
        assert child_bytes != (old_bundle / name).read_bytes()
        if engine == "vasp":
            assert child_bytes == outputs["CONTCAR"]
            report = child["lineage"]["recovery_report"]
            assert recovered["recovery_report"] == report
            assert report["incar_changes"] == preview["recovery_report"]["incar_changes"]
            assert report["incar_changes"]["IBRION"]["before"] == -1
            assert report["incar_changes"]["NSW"]["after"] == 80
            assert report["incar_changes"]["IBRION"]["reason"] == "改用共轭梯度"
            assert (child_bundle / "INCAR").read_text() == "ENCUT=400\nNSW=80\nIBRION=2\nEDIFF=1E-6\n"
            assert report["child_sha256"]["INCAR"] == file_identity(child_bundle / "INCAR")["sha256"]
            assert report["parent_sha256"]["INCAR"] == before["INCAR"]["sha256"]
            assert not recovered["submission_performed"]
        else:
            from chem_compute_core.project_structure_io import read_xyz_structure
            from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter

            geometry = analyzed["analysis_result"]["cclib"]["geometry_xyz"]
            observed = read_xyz_structure("gaussian", "observed.xyz", geometry.encode())
            result_geometry = GaussianWorkbenchAdapter().read_structure(name, child_bytes)
            assert result_geometry["symbols"] == observed["symbols"]
            assert result_geometry["positions"] == observed["positions"]
            assert b"H2 original title" in child_bytes
    else:
        assert child_bytes == (old_bundle / name).read_bytes()
    # Editing the parent draft must have no effect on a recovered child's
    # subsequent prepare/check. Its context is bound to the child's own bytes.
    draft = root / "vasp-inputs/POSCAR" if engine == "vasp" else root / "inputs/water.gjf"
    draft.write_bytes(draft.read_bytes() + b"\nparent draft changed\n")
    checked = app.call("prepare", {"task_id": "next", "execute": True})
    assert checked["status"] == "prepared", checked
    assert (child_bundle / name).read_bytes() == child_bytes
    assert set(checked["source_input_identity"]) == {
        (child_bundle / item).relative_to(root).as_posix() for item in child["input_identity"]}
    child_event_before_retry = app.task("next")["event_id"]
    duplicate = app.call("recover", {**arguments, "execute": True})
    assert duplicate["recovery_reused"] is True, duplicate
    if recovery_mode == "final_geometry":
        refreshed = app.call("recover", {**arguments, "execute": False,
            "project_lease_path": str(root / "renewed.lease.yaml")})
        assert refreshed["check_stale"] and refreshed["next_action"] == "prepare", refreshed
        assert not refreshed["can_submit"] and not refreshed["submission_performed"]
        assert refreshed["task_card"]["next_action"] == "prepare"
        assert not refreshed["task_card"].get("next_call")
    if recovery_mode == "final_geometry" and engine == "vasp":
        assert duplicate["recovery_report"] == recovered["recovery_report"]
        conflict = app.call("recover", {
            **arguments, "incar_overrides": {"IBRION": 2, "NSW": 81}, "execute": True,
        })
        assert "recovery_child_task_already_exists" in conflict["blockers"], conflict
    assert app.task("next")["event_id"] == child_event_before_retry
    (child_bundle / name).write_bytes(child_bytes + b"\nexternally changed sealed input\n")
    if recovery_mode == "final_geometry":
        duplicate = app.call("recover", {**arguments, "execute": True})
        assert "recovery_destination_content_mismatch" in duplicate["blockers"], duplicate
    blocked = app.call("check", {"task_id": "next", "execute": True})
    assert "sealed_bundle_changed_create_next_run" in blocked["blockers"], blocked
    assert before == {path.name: file_identity(path) for path in old_bundle.iterdir() if path.is_file()}
    assert app.is_protected(str(old_bundle.relative_to(root)))
    if engine == "vasp":
        # Selecting an observed CONTCAR must never silently reuse this run's
        # original POSCAR just because both files live in the same directory.
        from chem_compute_vasp.project_engine import VaspProjectEngine
        source_args = {"project_root": str(root), "input_path": str(old_bundle / "CONTCAR")}
        selected = VaspProjectEngine(runtime).sources(source_args)
        assert selected["POSCAR"] == old_bundle / "CONTCAR"


def test_final_geometry_recovery_requires_collected_artifact_identity(application):
    app, _, _, _ = application
    prepare_gaussian(app)
    recovered = app.call("recover", {"task_id": "water", "new_task_id": "next",
        "recovery_mode": "final_geometry", "execute": True})
    assert "collected_final_geometry_identity_required:water.log" in recovered["blockers"], recovered
    assert app.task("next") is None


@pytest.mark.parametrize("geometry,blocker", [
    ("O 0 0 0\nH 0 0 0.8", "gaussian_final_geometry_site_mapping_mismatch"),
    ("H\nH 1 0.8", "gaussian_final_geometry_original_input_not_editable"),
])
def test_gaussian_final_geometry_rejects_lossy_mapping(application, geometry, blocker):
    app, _, _, _ = application
    repo = Path(__file__).resolve().parents[3]
    output = repo / "packages/chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
    native = f"%nprocshared=1\n%mem=1GB\n#p hf/sto-3g sp\n\nH2\n\n0 1\n{geometry}\n\n".encode()
    with pytest.raises(ValueError, match=blocker):
        app.engines["gaussian"].final_geometry_inputs({"h2.gjf": native}, output, {"input_file": "h2.gjf"})


def test_gaussian_final_geometry_requires_complete_cclib_geometry(application, tmp_path):
    app, _, root, _ = application
    output = tmp_path / "water.log"
    output.write_text("SCF Done: E(RHF) = -75.0\nNormal termination of Gaussian\n")
    with pytest.raises(ValueError, match="gaussian_complete_final_geometry_unavailable"):
        app.engines["gaussian"].final_geometry_inputs(
            {"water.gjf": (root / "inputs/water.gjf").read_bytes()}, output, {"input_file": "water.gjf"})


def test_vasp_final_geometry_preserves_constraints_and_blocks_electronic_restart(application, tmp_path):
    app, _, _, _ = application
    repo = Path(__file__).resolve().parents[3]
    geometry = (repo / "packages/chem_compute_vasp/tests/fixtures/contcar_minimal_converged.txt").read_bytes()
    output = tmp_path / "CONTCAR"
    inputs = {"POSCAR": geometry, "INCAR": b"ISTART=0\nICHARG=2\n"}
    output.write_bytes(geometry.replace(b"T T F", b"T T T"))
    with pytest.raises(ValueError, match="vasp_final_geometry_constraints_changed"):
        app.engines["vasp"].final_geometry_inputs(inputs, output, {})
    output.write_bytes(geometry)
    inputs["INCAR"] = b"ISTART=1\n"
    with pytest.raises(ValueError, match="vasp_final_geometry_electronic_restart_requires_specialized_route"):
        app.engines["vasp"].final_geometry_inputs(inputs, output, {})


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_workbench_recovery_replays_one_child_across_mcp(application, engine):
    import time

    from chem_compute_ops.project_file_store import ProjectFileStore
    from chem_compute_ops.project_task_store import save_task_event
    from chem_compute_ops.workbench_api import create_workbench_app
    from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        start_mcp_server,
    )
    from starlette.testclient import TestClient

    app, runtime, root, evidence = application

    def denied(*args, **kwargs):
        pytest.fail("Recovery must not execute or stage remote jobs")

    runtime.executor = runtime.transfer = runtime.snapshot_executor = denied
    draft = root / "inputs/water.gjf"
    if engine == "orca":
        draft = root / "inputs/water.inp"
        draft.write_text("! HF STO-3G SP\n%maxcore 256\n* xyz 0 1\nO 0 0 0\nH 0 0 .95\nH .9 0 -.3\n*\n")
    original = draft.read_bytes()
    for task_id, job, status in (("stable", "123", "completed"), ("timed", "124", "timeout")):
        result = app.call("prepare", {"task_id": task_id, "engine": engine, "execute": True,
            "input_path": "inputs/" + draft.name, "input_file": draft.name,
            "display_name": "water", "remote_name": "water_" + task_id})
        assert result["status"] == "prepared", result
        key, _ = app.hydrate({"task_id": task_id})
        save_task_event(key, action="submit", result={"status": "submitted", "job_id": job})
        save_task_event(key, action="status", result={"status": status, "job_id": job,
            "scheduler_terminal_confirmed": True})
        (Path(app.task(task_id)["context"]["workdir"]) / "progress.log").write_text(status)

    def snapshots():
        return {key: (app.task(key)["event_id"], {p.name: file_identity(p) for p in
            Path(app.task(key)["context"]["workdir"]).iterdir() if p.is_file()}) for key in ("stable", "timed")}

    before = snapshots()
    draft.write_text("edited after submission")
    files = ProjectFileStore(root, evidence, durable_store=app.durable_store)
    project = WorkbenchProject(root, files, app)
    service = WorkbenchService([project], evidence_root=evidence, stores={project.id: app.durable_store},
        static_root=Path(__file__).resolve().parents[3] / "apps/research_workbench")
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        url = f"/api/projects/{project.id}/tasks/"

        def action(suffix, **arguments):
            handle = client.post(url + suffix, json={"arguments": arguments}).json()
            for _ in range(500):
                receipt = client.get("/api/operations/" + handle["operation_id"]).json()
                if receipt["status"] not in {"accepted", "running"}:
                    assert receipt["status"] == "completed", receipt
                    return receipt["result"]
                time.sleep(0.01)
            pytest.fail("workbench operation did not finish")

        request = {"recovery_mode": "original", "request_id": "one-click"}
        first = action("timed/recover", **request)
        assert first["status"] == "inputs_recovered" and first["submission_performed"] is False
        assert action("timed/recover", **request) == first
        child = first["task_id"]
        assert (Path(first["workdir"]) / draft.name).read_bytes() == original
        event = app.task(child)["event_id"]
        with start_mcp_server("compute", env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
            "CHEM_COMPUTE_EXECUTION_MODE": "assist",
        }) as process:
            initialize_mcp(process)
            replay = call_mcp_tool(process, "chem_compute_project_recover", {
                "project_root": str(root), "task_id": "timed", "new_task_id": child,
                "recovery_mode": "original", "execute": True,
            }, 2)
        assert replay["status"] == "inputs_recovered" and not replay["submission_performed"], replay
        assert app.task(child)["event_id"] == event
        recovered = app.task(child)
        assert not (recovered.get("preparation_plan") or {}).get("check_id")
        preview = action(f"{child}/check")
        assert preview["status"] == "planned" and preview["source_mode"] == "preview", preview
        assert not preview["prepare_executed"] and not preview["can_submit"]
        assert preview["input_identity"][draft.name]["sha256"] == hashlib.sha256(original).hexdigest()
        checked = app.task(child)
        assert checked["event_id"] == event
        assert checked.get("preparation_plan") == recovered.get("preparation_plan")
        assert (Path(first["workdir"]) / draft.name).read_bytes() == original
        prepared = action(f"{child}/prepare")
        assert prepared["status"] == "prepared" and prepared["prepare_executed"], prepared
        saved = app.task(child)
        assert saved["event_id"] != event
        assert saved["calculation_id"] == recovered["calculation_id"]
        rows = {row["task_id"]: row for row in client.get(url).json()["tasks"]}
        assert rows[child]["checked_version"] == saved["preparation_plan"]["check_id"]
        assert rows[child]["checked_version"]
        assert set(rows) == {"stable", "timed", child}
        assert rows[child]["lineage"]["parent_calculation_id"] == rows["timed"]["calculation_id"]
        assert rows[child]["can_submit"] and not rows[child].get("job_ids")
        assert snapshots() == before


def test_native_mlip_analysis_refreshes_only_bound_historical_review(application, monkeypatch):
    app, _, root, _ = application
    args = {
        "project_root": str(root), "workdir": str(root), "remote_workdir": "/fixture",
        "engine": "ml", "input_file": "batch.json", "task_id": "mock", "execution_mode": "assist",
        "mlip_collection_review": {"structure_file_review": {"status": "matched"}},
        "structure_file_review": {"status": "matched"}, "historical_status": "fake",
    }
    files = {
        "batch.json.results.jsonl": {"status": "completed", "candidate_id": "A", "energy_ev": 0},
        "batch.json.summary.json": {"status": "completed", "task_count": 1, "status_counts": {"completed": 1}},
    }
    identity = {}
    for name, document in files.items():
        (root / name).write_text(json.dumps(document))
        identity[name] = file_identity(root / name)
    operations = {}
    record = {"output_origin": "collected", "output_identity": identity, "operation_results": operations}
    monkeypatch.setattr("chem_compute_ops.project_execution.latest_task", lambda _: record)

    def reopen():
        result = app.execute_action("analyze", args)
        assert result["analysis_reused"] == ("analyze" in operations)
        assert result["scientific_qualification_passed"] is False
        assert result["result"]["archive_review"]["structure_file_review"] == "not_checked"
        operations["analyze"] = result
        return result["mlip_collection_review"]

    missing = reopen()
    assert missing == {"scope": "historical_collection", "binding": "unavailable"}
    changed = {"status": "unverified", "failure_class": "mlip_batch_structure_digest_mismatch",
               "structure_index_zero_based": 0}
    receipt = {"status": "partial", "historical_status": "completed", "structure_file_review": changed,
               "output_origin": "collected", "output_identity": identity}
    operations["collect"] = receipt
    old = reopen()
    assert old["binding"] == "bound" and old["scope"] == "historical_collection"
    assert old["structure_file_review"] == changed and old["historical_status"] == "completed"
    assert old["status"] == "partial"
    operations["collect"] = {**receipt, "status": "collected", "structure_file_review": {"status": "matched"}}
    del operations["collect"]["historical_status"]
    current = reopen()
    assert current["structure_file_review"] == {"status": "matched"} and "historical_status" not in current
    for mismatch in ({"output_origin": "local_import"}, {"output_identity": {}},
                     {"output_identity": {**identity, "extra.xyz": {"sha256": "b" * 64}}}):
        operations["collect"] = {**receipt, **mismatch}
        assert reopen() == missing
    operations["collect"] = receipt
    record["output_origin"] = "local_import"
    assert reopen() == missing
    record["output_origin"] = "collected"
    del operations["collect"]
    assert reopen() == missing
