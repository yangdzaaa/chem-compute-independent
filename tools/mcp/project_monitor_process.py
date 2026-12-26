"""Detached worker process identity, version compatibility and liveness observation."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import uuid
from pathlib import Path

from chem_compute_core.local_process import windows_pid_is_alive as _windows_pid_is_alive
from chem_mcp_shared import JsonDict
from project_monitor_delivery import _dispatch_pending_wakeups
from project_monitor_store import _append_event, _atomic_json, _file_lock, _read_state, _stored_json
from project_monitor_values import RECOVERY_ACTIVE_STATES, _json_bytes, _utc_now


def _source_fingerprint() -> str:
    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    paths = [
        root / "project_background.py",
        root / "project_monitor_values.py",
        root / "project_monitor_config.py",
        root / "project_monitor_store.py",
        root / "project_monitor_process.py",
        root / "project_monitor_delivery.py",
        root / "project_monitor_events.py",
        root / "project_monitor_observation.py",
        root / "project_monitor_worker.py",
        root / "project_monitor_registration.py",
        root / "project_monitor_control.py",
        root / "project_monitor_catalog.py",
        root / "monitor_storage.py",
        root / "monitor_notifications.py",
        root / "quantum_job_status.py",
        root / "chem_mcp_shared.py",
        root / "servers" / "authorization.py",
        root / "servers" / "remote_monitor_snapshot.py",
        root / "servers" / "remote_slurm_monitor.py",
        root / "servers" / "remote_cluster.py",
        repo / "packages/chem_compute_core/src/chem_compute_core/monitor_trend.py",
        repo / "packages/chem_compute_ops/src/chem_compute_ops/remote_slurm_monitor.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/scientific_monitor.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/custodian_vasp_signatures.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/walltime_monitor.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/monitor_convergence.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/text_output.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/force_metrics.py",
        repo / "packages/chem_compute_vasp/src/chem_compute_vasp/calculation_analysis.py",
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(repo)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _spawn_worker(directory: Path) -> int:
    """Start one detached worker for an already persisted monitor state."""
    log_path = directory / "worker.log"
    if log_path.is_file() and log_path.stat().st_size > 1_048_576:
        os.replace(log_path, directory / "worker.log.1")
    with log_path.open("ab", buffering=0) as log:
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("project_background.py").resolve()), str(directory)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            cwd=directory,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            **options,
        )
    _atomic_json(
        directory / "process.json",
        {
            "pid": child.pid,
            "started_at": _utc_now(),
            "command": str(Path(__file__).with_name("project_background.py").resolve()),
            "directory": str(directory.resolve()),
        },
    )
    return int(child.pid)


def _worker_is_alive(directory: Path) -> bool | None:
    # Popen and the durable PID receipt are separate operations. The worker
    # may already hold its lifetime lock when the parent exits between them.
    worker_lock = directory / "worker.lock"
    if worker_lock.is_file() and not worker_lock.is_symlink():
        try:
            with _file_lock(worker_lock, blocking=False):
                pass
        except BlockingIOError:
            return True
    process_path = directory / "process.json"
    process = _stored_json(process_path)
    if process is None or process_path.is_symlink():
        return None
    pid = process.get("pid") if isinstance(process, dict) else None
    if isinstance(pid, str) and pid.isascii() and pid.isdecimal() and len(pid) <= 10:
        pid = int(pid)
    if type(pid) is not int or not 0 < pid < 2**31:
        return None
    if os.name == "nt":
        return _windows_pid_is_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    expected_command = str(process.get("command") or "").strip()
    expected_directory = str(process.get("directory") or "").strip()
    if not expected_command and not expected_directory:
        # Legacy records only had a PID; preserve their compatibility.
        return True
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return False
    command_line = (result.stdout or "").strip()
    # _spawn_worker appends these two arguments in order. A recycled PID
    # serving monitor.12 must not hide an interruption of monitor.1.
    suffix = " ".join(item for item in (expected_command, expected_directory) if item)
    return command_line == suffix or command_line.endswith(" " + suffix)


def _refresh_worker_state(directory: Path, state: JsonDict) -> JsonDict:
    if state.get("status") not in RECOVERY_ACTIVE_STATES:
        return state
    with _file_lock(directory / "recovery.lock"):
        if _worker_is_alive(directory) is not False:
            return state
        # The worker may have published its terminal receipt during the PID probe.
        return _record_interruption(directory, _read_state(directory))


def _worker_failure_key(state: JsonDict, error: str) -> str:
    # Repeated probes of one exit share a receipt. A replacement worker can
    # fail in the same way after that receipt has already been acknowledged.
    key = f"{state['monitor_id']}|worker_failed|{error}"
    if attempt := state.get("recovery_count"):
        key += f"|recovery:{attempt}"
    return hashlib.sha256(key.encode()).hexdigest()


def _record_interruption(directory: Path, state: JsonDict) -> JsonDict:
    if state.get("status") not in RECOVERY_ACTIVE_STATES:
        return state
    if _finalize_requested_stop(directory, state):
        return state
    error = "worker_exited_without_terminal_receipt"
    event = {
        "event_id": uuid.uuid4().hex,
        "monitor_id": str(state["monitor_id"]),
        "event_type": "worker_failed",
        "severity": "error",
        "observed_at": _utc_now(),
        "dedupe_key": _worker_failure_key(state, error),
        "snapshot_sha256": state.get("last_snapshot_sha256"),
        "snapshot_path": "latest_snapshot.json",
        "details": {"failure_class": error},
        "handled": False,
    }
    latest_path = directory / "latest_snapshot.json"
    latest_snapshot = _stored_json(latest_path)
    if latest_snapshot is not None:
        event["snapshot_sha256"] = hashlib.sha256(_json_bytes(latest_snapshot)).hexdigest()
        _append_event(directory, event, latest_snapshot)
    else:
        _append_event(directory, event)
    state.update(
        interrupted_monitor_status=state["status"],
        calculation_status="unknown",
        status="failed",
        error=error,
        last_event_id=event["event_id"],
        updated_at=_utc_now(),
    )
    wakeup = _dispatch_pending_wakeups(directory, state)
    if wakeup is not None:
        state["last_wakeup"] = wakeup
    _atomic_json(directory / "state.json", state)
    return state


def _finalize_requested_stop(directory: Path, state: JsonDict) -> bool:
    """The caller holds recovery.lock and has ruled out an active worker."""
    if not (state.get("stop_requested") or state.get("status") == "stop_requested"
            or (directory / "stop").exists()):
        return False
    state.update(status="stopped", stop_requested=True, updated_at=_utc_now())
    _atomic_json(directory / "state.json", state)
    return True


def _block_changed_worker(directory: Path, state: JsonDict) -> None:
    error = "worker_source_changed"
    latest_path = directory / "latest_snapshot.json"
    latest_snapshot = _stored_json(latest_path)
    event = {
        "event_id": uuid.uuid4().hex,
        "monitor_id": str(state["monitor_id"]),
        "event_type": "monitor_blocked",
        "severity": "error",
        "observed_at": _utc_now(),
        "dedupe_key": hashlib.sha256(
            f"{state['monitor_id']}|monitor_blocked|{error}".encode()
        ).hexdigest(),
        "snapshot_sha256": hashlib.sha256(_json_bytes(latest_snapshot)).hexdigest()
        if latest_snapshot is not None
        else None,
        "snapshot_path": "latest_snapshot.json",
        "details": {"failure_class": error},
        "handled": False,
    }
    _append_event(directory, event, latest_snapshot)
    state.update(status="blocked", error=error, last_event_id=event["event_id"], updated_at=_utc_now())
    # Neither a legacy recipient nor an incompatible delivery queue is reusable.
    _atomic_json(directory / "state.json", state)
