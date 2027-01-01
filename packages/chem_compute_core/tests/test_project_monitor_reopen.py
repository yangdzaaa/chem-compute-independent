"""Project-scoped recovery must not restart a different project's monitors."""

import time

import pytest
from _mcp_router_helpers import load_chem_mcp_server


@pytest.fixture
def reopen(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(evidence))
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    server = load_chem_mcp_server()
    import project_background as bg
    import project_monitor_control as control
    import project_monitor_registration as registration
    from project_monitor_config import _monitor_directory

    started, running = [], set()

    def spawn(directory):
        started.append(directory)
        running.add(directory)
        return 7400 + len(started)

    for module in (registration, control):
        monkeypatch.setattr(module, "_spawn_worker", spawn)
        monkeypatch.setattr(module, "_worker_is_alive", running.__contains__)

    def bind(project, monitor_id="same", *, status="monitoring", saved_root=None):
        directory = _monitor_directory({"project_root": str(project)}, monitor_id)
        directory.mkdir(parents=True)
        state = dict(project_root=str(saved_root or project), monitor_id=monitor_id, schema_version=bg.MONITOR_SCHEMA,
                     status=status, deadline=time.time()+1800, poll_count=0,
                     settings=dict(target="fixture", monitor_kind="slurm", job_ids=["491", "492"], poll_seconds=30))
        bg._atomic_json(directory / "state.json", state)
        return directory

    tools = server.build_tools("compute")

    def recover(**kwargs):
        response = server.invoke_mcp_tool(
            "compute", "chem_compute_background_monitor", tools,
            {"action": "recover_all", **kwargs}, execution_mode="assist",
        )
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    return bind, recover, started, running


def test_recover_project_preserves_partial_batch_and_does_not_wake_other_projects(reopen, tmp_path):
    import project_background as bg

    bind, recover, started, running = reopen
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    active = bind(a)
    other = bind(b)
    for project in (a, b):
        bind(project, "done", status="completed")
        bind(project, "stop", status="stopped")
        running.add(bind(project, "live"))

    def sample(directory, last):
        state = bg._read_state(directory)

        def poll(arguments):
            assert arguments["job_ids"] == ["491", "492"]
            return {
                "status": "completed", "transport_receipt": {"status": "completed"},
                "jobs": {"lookup_by_job": {
                    "491": {"JobId": "491", "JobState": "COMPLETED"},
                    "492": {"JobId": "492", "JobState": last},
                }},
            }

        bg.monitor_tick(directory, state, poll)
        bg._atomic_json(directory / "state.json", state)
        return state

    first = sample(active, "RUNNING")
    assert first["terminal_jobs"] == {"491": "COMPLETED"}
    prior = bg._read_state(other)
    assert recover(project_root=str(a)) == {"status": "ok", "scanned": 4, "restarted": 1}
    assert started == [active]
    assert bg._read_state(other) == prior
    assert recover(project_root=str(a))["restarted"] == 0
    second = sample(active, "FAILED")
    assert second["poll_count"] == 2 and second["completion_reason"] == "all_jobs_terminal"
    assert second["terminal_jobs"] == {"491": "COMPLETED", "492": "FAILED"}
    events = [row["details"]["job_id"] for row in bg._load_events(active) if row["event_type"] == "terminal"]
    assert sorted(events) == ["491", "492"]
    assert recover() == {"status": "ok", "scanned": 8, "restarted": 1}
    assert started == [active, other]


def test_moved_project_does_not_claim_an_old_monitor(reopen, tmp_path):
    import project_background as bg

    bind, recover, started, _ = reopen
    before, after = tmp_path / "old", tmp_path / "new"
    before.mkdir()
    bind(before)
    before.rename(after)
    assert recover(project_root=str(after)) == {"status": "ok", "scanned": 0, "restarted": 0}
    assert recover(project_root="")["status"] == "blocked"
    copied = bind(after, saved_root=before)
    prior = bg._read_state(copied)
    assert recover(project_root=str(after))["errors"] == ["same:monitor_recovery_binding_mismatch"]
    assert recover(action="recover", project_root=str(after), monitor_id="same")["status"] == "blocked"
    assert not started and bg._read_state(copied) == prior
