"""Persist through the source router, then consume the result in a fresh process."""

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


@pytest.fixture(params=["sqlite", "postgresql"])
def authority(request):
    if request.param == "sqlite":
        yield {"CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
        return
    dsn = os.environ.get("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN")
    if not dsn:
        pytest.skip("requires isolated PostgreSQL test database")
    psycopg = pytest.importorskip("psycopg")
    schema = "test_storage_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        try:
            yield {
                "CHEM_COMPUTE_TASK_AUTHORITY_DSN": dsn,
                "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA": schema,
            }
            assert conn.execute(f"SELECT count(*) FROM {schema}.durable_state_records").fetchone()[0] > 0
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@contextmanager
def _router(project, authority):
    process = start_mcp_server("compute", env_overrides={
        **authority,
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(project.parent / "evidence"),
    })
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)["status"] == "ok"
        yield process
    finally:
        process.terminate()
        process.wait(timeout=10)


def _example(process, project, name, case):
    query = skill_example(
        "chem-real-compute-orchestration", name, case=case, reference="storage.md",
    )
    query["project_root"] = str(project)
    catalog = call_mcp_tool(process, "chem_compute_list_tools", {
        "server": "chem-compute", "tool": name, "detail": "input",
    }, 3)
    tool, = catalog["tools"]
    assert tool["name"] == name
    assert query.keys() <= tool["inputSchema"]["properties"].keys()
    return query


def _workbench(root):
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore
    from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService

    app = ProjectApplication(root)
    evidence = root.parent / "evidence"
    project = WorkbenchProject(root, ProjectFileStore(root, evidence, durable_store=app.durable_store), app)
    return project, WorkbenchService([project], stores={project.id: app.durable_store},
                                     evidence_root=evidence, static_root=root)


def _lost_receipt(root):
    project, service = _workbench(root)

    def accept_then_disconnect(action, arguments):
        assert action == "submit" and arguments["task_id"] == "interrupted"
        with (root.parent / "deliveries").open("a") as marker:
            marker.write("accepted\n")
        os._exit(79)  # durable operation is running, no completion response

    project.application.call = accept_then_disconnect
    service.enqueue(project, "interrupted", "submit", {"request_id": "delivery-1"})
    service.close()


if __name__ == "__main__":
    _lost_receipt(Path(sys.argv[1]))


def test_native_workbench_reads_mcp_after_lost_receipt(tmp_path, authority, monkeypatch):
    from chem_compute_ops.project_task_store import analysis_metrics
    from chem_compute_ops.workbench_api import create_workbench_app
    from starlette.testclient import TestClient

    root = tmp_path / "project"
    output = root / "relax-1" / "OUTCAR"
    output.parent.mkdir(parents=True)
    copyfile(Path(__file__).resolve().parents[2] / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt",
             output)
    with _router(root, authority) as process:
        name = "chem_compute_project_analyze"
        result = call_mcp_tool(process, name, _example(process, root, name, "store_local_result"), 4)
        assert result["status"] == "ok"
        saved, = result["results"]
        assert saved["metrics"]["energy_ev"] == pytest.approx(-12.3456)
    output.write_text("new file, same name")
    for key, value in authority.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    child = subprocess.run([sys.executable, __file__, str(root)], timeout=30,
                           env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert child.returncode == 79
    project, service = _workbench(root)
    native_call = project.application.call
    unexpected = []

    def read_only(action, arguments):
        if action != "tasks":
            unexpected.append(action)
            raise AssertionError(action)
        return native_call(action, arguments)

    monkeypatch.setattr(project.application, "call", read_only)
    before = project.application.task("relax-1")
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        base = f"/api/projects/{project.id}/tasks/"
        replay = client.post(base + "interrupted/submit", json={"request_id": "delivery-1"}).json()
        assert replay["status"] == "uncertain"
        assert replay["error"]["reconcile_required"]
        assert client.get("/api/operations/" + replay["operation_id"]).json() == replay
        row, = client.get("/api/tasks").json()["tasks"]
        assert row["task_id"] == "relax-1" and not row["scientific_qualification_passed"]
        detail = client.get(base + "relax-1").json()["task"]
        assert detail["analysis_id"] == saved["analysis_id"]
        analysis = detail["operation_results"]["analyze"]
        assert analysis_metrics(analysis)["energy_ev"] == saved["metrics"]["energy_ev"]
    assert not unexpected
    assert project.application.task("relax-1") == before
    assert (tmp_path / "deliveries").read_text() == "accepted\n"
    with _router(root, authority) as process:
        name = "chem_compute_project_tasks"
        query = _example(process, root, name, "reopen_results")
        reopened = call_mcp_tool(process, name, query, 4)
        row, = reopened["tasks"]
        assert reopened["missing_task_ids"] == ["unconfirmed"]
        assert row["analysis_id"] == detail["analysis_id"]
        assert row["metrics"]["energy_ev"] == saved["metrics"]["energy_ev"]


def test_replay_completed_move_through_fresh_router(tmp_path, authority):
    project = tmp_path / "project"
    source = project / "legacy"
    source.mkdir(parents=True)
    (source / "energy.txt").write_bytes(b"-12.3456 eV\n")
    (source / "report.md").write_text(f"See {source}/energy.txt\n")
    destination = project / "04_分析/recovered"
    name = "chem_compute_project_tasks"
    with _router(project, authority) as process:
        preview = _example(process, project, name, "preview_analysis_move")
        apply = _example(process, project, name, "resume_analysis_move")
        assert apply == {**preview, "execute": True}
        plan = call_mcp_tool(process, name, preview, 4)
        assert plan["status"] == "planned" and source.exists() and not destination.exists()
        assert plan["moves"][0]["destination"] == str(destination)
        result = call_mcp_tool(process, name, apply, 5)
        assert result["status"] == "organized" and result["takeover_complete"]
        assert result["moves"][0]["state"] == "done" and not source.exists()
        assert (destination / "report.md").read_text() == f"See {destination}/energy.txt\n"
    source.mkdir()
    (source / "energy.txt").write_bytes(b"new input")
    report = destination.parent / "new.md"
    report.write_text(f"See {source}/energy.txt\n")
    with _router(project, authority) as process:
        resumed = call_mcp_tool(process, name, apply, 6)
        assert resumed["migration_ref"] == result["migration_ref"]
        assert resumed["moves"] == result["moves"]
        assert resumed["status"] == "migration_pending" and not resumed["takeover_complete"]
        assert "legacy" in resumed["inventory"]["unassigned"]
        assert (destination / "energy.txt").read_bytes() == b"-12.3456 eV\n"
        assert report.read_text() == f"See {source}/energy.txt\n"
        assert (source / "energy.txt").read_bytes() == b"new input"


def test_reopen_stored_result_after_router_restart(tmp_path, authority):
    project = tmp_path / "project"
    output = project / "relax-1" / "OUTCAR"
    output.parent.mkdir(parents=True)
    copyfile(
        Path(__file__).resolve().parents[2] / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt",
        output,
    )
    with _router(project, authority) as process:
        name = "chem_compute_project_analyze"
        query = _example(process, project, name, "store_local_result")
        result = call_mcp_tool(process, name, query, 4)
        assert result["status"] == "ok", result
        assert result["recorded_count"] == 1
        saved, = result["results"]
        assert saved["metrics"]["energy_ev"] == pytest.approx(-12.3456)
    output.unlink()
    with _router(project, authority) as process:
        name = "chem_compute_project_tasks"
        query = _example(process, project, name, "reopen_results")
        page = call_mcp_tool(process, name, query, 4)
        assert page["status"] == "partial", page
        assert page["missing_task_ids"] == ["unconfirmed"]
        row, = page["tasks"]
        assert row["task_id"] == "relax-1"
        assert row["analysis_id"] == saved["analysis_id"]
        assert row["metrics"]["energy_ev"] == saved["metrics"]["energy_ev"]
        assert row["assessment_status"] == "not_evaluated"
        query["if_task_version"] = page["task_version"]
        assert call_mcp_tool(process, name, query, 5)["not_modified"]
        if authority["CHEM_COMPUTE_TASK_AUTHORITY_DSN"]:
            import psycopg
            from chem_compute_ops.project_task_store import TASK_AUTHORITY_SCOPE

            table = authority["CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA"] + ".durable_state_records"
            with psycopg.connect(authority["CHEM_COMPUTE_TASK_AUTHORITY_DSN"], autocommit=True) as conn:
                identity, digest = conn.execute(
                    f"SELECT entity_id, payload_sha256 FROM {table} WHERE scope = %s",
                    (TASK_AUTHORITY_SCOPE,),
                ).fetchone()
                assert identity.endswith(":relax-1")
                statement = f"UPDATE {table} SET payload_sha256 = %s WHERE scope = %s AND entity_id = %s"
                conn.execute(statement, ("0" * 64, TASK_AUTHORITY_SCOPE, identity))
                damaged = call_mcp_tool(process, name, query, 6)
                assert damaged["status"] == "blocked", damaged
                assert not damaged.get("not_modified") and not damaged.get("tasks")
                conn.execute(statement, (digest, TASK_AUTHORITY_SCOPE, identity))
                assert call_mcp_tool(process, name, query, 7)["not_modified"]
