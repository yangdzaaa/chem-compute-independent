"""Exercise the same bounded tail reader on isolated engine output files."""

import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.fixture
def logs(monkeypatch, tmp_path):
    module = load_mcp_module("project_status_overview_logs")

    def transport(*, remote_command, target, **kwargs):
        assert target == "fixture"
        command = shlex.split(remote_command)
        assert command[:2] == ["python3", "-c"] and command[3] == "/calc/one"
        command[0], command[3] = sys.executable, str(tmp_path)
        stdout = subprocess.check_output(command, cwd=tmp_path, text=True)
        return dict(status="completed", exit_code=0, stdout=stdout)

    monkeypatch.setattr(module, "run_remote_snapshot_process", transport)
    return module


def allocation(**fields):
    return dict(
        job_id="73", workdir="/calc/one", status="completed",
        allocation_start_time="2025-03-01T12:00:00Z", allocation_epoch="one",
    ) | fields


def observe(logs, row, *, backend="lammps", prior=None, deadline=None):
    return logs.read_engine_logs(
        [row], "md", {"73": {"md_backend": backend, "deffnm": "water"}},
        "fixture", "/calc", deadline=deadline if deadline is not None else time.monotonic() + 20,
        previous_jobs={"73": prior} if prior else None,
    )


def test_mpi_failure_survives_scheduler_success_and_cache_refresh(logs, tmp_path):
    path = tmp_path / "log.lammps"
    path.write_text("Step Temp\n123 295\nERROR on proc 8: Bond atoms missing\nTotal wall time: 1\n")
    row = allocation()
    reads, pending, size = observe(logs, row)
    assert (reads, pending, size) == (1, [], path.stat().st_size)
    assert row["progress"]["step"] == 123
    assert row["progress"]["error_observed"]
    assert not row["progress"]["termination_observed"]
    assert row["anomalies"] == ["scheduler_completed_engine_error_observed"]
    next_row = allocation()
    assert observe(logs, next_row, prior=row) == (1, [], 0)
    assert next_row["progress"] == row["progress"]
    path.write_text("run 30\nStep Temp\n20 340\nTotal wall time: 1\n")
    observe(logs, next_row)
    assert not next_row["progress"]["error_observed"]
    assert not next_row.get("anomalies")


def test_log_cache_requires_matching_allocation_start(logs, tmp_path):
    (tmp_path / "log.lammps").write_text("Step Temp\n24 311\n")
    row = allocation()
    observe(logs, row)
    row["progress"]["step"] = 888
    restarted = allocation(allocation_start_time="2025-03-02T12:00:00Z")
    assert observe(logs, restarted, prior=row)[2] > 0
    assert restarted["progress"]["step"] == 24


def test_thermo_new_step_header_and_incomplete_tail(logs, tmp_path):
    (tmp_path / "log.lammps").write_text(
        "Step Temp\n30 299\nERROR: Lost atoms\nReading restart file ...\n"
        "Step Temp\n60 302\n70 nan\n80 313"
    )
    row = allocation()
    observe(logs, row)
    assert row["progress"]["step"] == 60
    assert not row["progress"]["error_observed"]
    assert row["progress"]["restart_marker_observed"]


def test_checkpoint_changes_independently_of_log(logs, tmp_path):
    path = tmp_path / "water.log"
    path.write_text(
        "Step Time\n70 1.4\nFinished mdrun\nRestarting from checkpoint\nStep Time\n80 1.6\n"
    )
    first = allocation()
    observe(logs, first, backend="gromacs")
    assert first["progress"]["checkpoint_present"] is False
    assert not first["progress"]["termination_observed"]
    (tmp_path / "water.cpt").write_bytes(b"checkpoint")
    second = allocation()
    assert observe(logs, second, backend="gromacs", prior=first) == (1, [], 10)
    assert second["progress"]["checkpoint_present"] is True
    assert second["progress"]["time_ps"] == 1.6
    assert second["engine_evidence"]["files_unchanged"] == 1


def test_expired_deadline_after_command_build_never_contacts_transport(logs, monkeypatch):
    ticks = iter((1.0, 1.5, 2.5))
    monkeypatch.setattr(logs, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(logs, "run_remote_snapshot_process", lambda **_: pytest.fail("late probe"))
    row = allocation()
    assert observe(logs, row, deadline=2.0) == (0, ["73"], 0)
    assert row["engine_evidence"]["status"] == "deadline_exceeded"


@pytest.mark.parametrize("payload", [None, [], 12, b"bad", "{"])
def test_transport_corruption_is_retryable_per_job(logs, monkeypatch, payload):
    monkeypatch.setattr(logs, "run_remote_snapshot_process",
                        lambda **_: dict(status="completed", exit_code=0, stdout=payload))
    row = allocation(progress={"step": 14})
    assert observe(logs, row) == (1, ["73"], 0)
    assert row["engine_evidence"]["status"] == "invalid_log_frame"
    assert "progress" not in row
