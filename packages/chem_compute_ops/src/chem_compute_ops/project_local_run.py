"""Process receipts for checked local project runs, independent of the client."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import publish_new_bytes
from chem_compute_core.local_process import local_science_environment

from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.project_authorization import assert_no_reparse_path
from chem_compute_ops.project_task_store import task_directory

_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}")
_WALLTIME = re.compile(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)")


def _publish(path: Path, payload: dict[str, Any]) -> None:
    publish_new_bytes(path, json.dumps(payload, sort_keys=True).encode())


def _read(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("local_run_receipt_invalid")
    try:
        with path.open("rb") as stream:
            data = stream.read(1024 * 1024 + 1)
    except FileNotFoundError:
        return None
    result = json.loads(data) if len(data) <= 1024 * 1024 else None
    if not isinstance(result, dict):
        raise ValueError("local_run_receipt_invalid")
    return result


def _paths(arguments: dict[str, Any]) -> tuple[Path, Path]:
    directory, project = task_directory(arguments)
    workdir = Path(arguments["workdir"])
    assert_no_reparse_path(project, workdir)
    if workdir == project or not workdir.resolve().is_relative_to(project):
        raise ValueError("local_run_directory_outside_project")
    return directory, workdir


def _walltime(arguments: dict[str, Any]) -> int:
    match = _WALLTIME.fullmatch(str((arguments.get("resources") or {}).get("walltime") or ""))
    if not match:
        raise ValueError("local_run_walltime_required")
    days, hours, minutes, seconds = (int(value or 0) for value in match.groups())
    duration = days * 86400 + hours * 3600 + minutes * 60 + seconds
    if duration < 1:
        raise ValueError("local_run_walltime_required")
    return duration


def _orca_command(arguments: dict[str, Any], workdir: Path, record: dict[str, Any]) -> tuple[Path, str]:
    configured = os.environ.get("CHEM_COMPUTE_LOCAL_ORCA_EXECUTABLE")
    if arguments["engine"] != "orca" or os.name != "posix" or not configured:
        raise ValueError("local_engine_execution_not_configured")
    executable = Path(configured)
    requested = arguments.get("executable")
    if (
        not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK)
        or (requested and requested not in {"orca", configured})
        or arguments.get("module") or arguments.get("launcher")
        or arguments.get("scheduler_dependency")
    ):
        raise ValueError("local_orca_execution_configuration_invalid")
    plan = record["preparation_plan"]
    name = plan.get("input_file")
    if (
        not isinstance(name, str) or not _NAME.fullmatch(name) or not name.lower().endswith(".inp")
        or name not in record["input_identity"]
        or Path(plan["local_bundle_dir"]) != workdir
    ):
        raise ValueError("local_run_requires_matching_prepared_bundle")
    return executable.resolve(strict=True), name


def _uncertain(code: str, **fields: Any) -> dict[str, Any]:
    return {"status": "uncertain", "blockers": [code], "submission_uncertain": True,
            "retry_permitted": False, "next_action": "reconcile", **fields}


def submit_local_run(arguments: dict[str, Any], record: dict[str, Any], outputs: list[str]) -> dict[str, Any]:
    from chem_compute_ops.project_execution import file_identity

    if arguments.get("engine") != "orca":
        return {"status": "blocked", "blockers": ["local_engine_execution_not_implemented"],
                "can_submit": False, "submit_executed": False}
    directory, workdir = _paths(arguments)
    executable, name = _orca_command(arguments, workdir, record)
    timeout = _walltime(arguments)
    if any(not _NAME.fullmatch(item) or item in record["input_identity"] for item in outputs):
        raise ValueError("local_run_output_names_invalid")
    if any((workdir / item).exists() or (workdir / item).is_symlink() for item in outputs):
        raise ValueError("local_run_existing_output")
    if arguments.get("execute") is not True or arguments.get("dry_run") is True:
        return {"status": "planned", "can_submit": True, "submit_executed": False,
                "local_runtime": "orca", "walltime_seconds": timeout}
    spec_path = directory / "local-run.json"
    spec = {
        "id": uuid.uuid4().hex,
        "project": str(Path(arguments["project_root"]).resolve()),
        "workdir": str(workdir),
        "workdir_identity": [workdir.stat().st_dev, workdir.stat().st_ino],
        "executable": str(executable),
        "executable_identity": file_identity(executable),
        "input_file": name,
        "inputs": {key: {k: item[k] for k in ("bytes", "sha256")}
                   for key, item in record["input_identity"].items()},
        "outputs": outputs,
        "timeout_seconds": timeout,
    }
    try:
        _publish(spec_path, spec)
    except FileExistsError:
        return _uncertain("local_run_intent_already_exists")
    # Keep wrapper diagnostics with its evidence and keep MCP stdio detached.
    # Import from the same source paths as this server, including editable roots.
    import_root = str(Path(__file__).resolve().parents[1])
    environment = local_science_environment(1)
    environment["PYTHONPATH"] = os.pathsep.join(
        dict.fromkeys([import_root, *(str(Path(path).resolve()) for path in sys.path if path)])
    )
    try:
        with (directory / "local-worker.log").open("xb") as log:
            child = subprocess.Popen(
                [sys.executable, "-c",
                 "from chem_compute_ops.project_local_run import run_worker; import sys; run_worker(sys.argv[1])",
                 str(spec_path)],
                cwd=directory, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=log, start_new_session=True,
            )
    except OSError:
        return _uncertain("local_run_worker_launch_unconfirmed", local_run_id=spec["id"])
    threading.Thread(target=child.wait, daemon=True).start()
    return {"status": "submitted", "submit_executed": True, "local_run_id": spec["id"],
            "local_process_status": "starting", "submission_uncertain": False,
            "retry_permitted": False, "next_action": "status", "input_identity": record["input_identity"]}


def run_worker(spec_file: str) -> None:
    """Open a single sealed run, hold its process lease and publish exit evidence."""
    spec_path = Path(spec_file)
    directory = spec_path.parent
    with project_file_lock(spec_path):
        spec = _read(spec_path)
        if not spec:
            raise ValueError("local_run_intent_missing")
        _publish(directory / "local-worker-start.json", {"id": spec["id"], "pid": os.getpid()})
        result = _run_engine(spec, directory)
        _publish(directory / "local-run-exit.json", {"id": spec["id"], **result})


def _run_engine(spec: dict[str, Any], directory: Path) -> dict[str, Any]:
    from chem_compute_ops.project_execution import file_identity

    workdir = Path(spec["workdir"])
    assert_no_reparse_path(Path(spec["project"]), workdir)
    workdir_stat = workdir.stat()
    if [workdir_stat.st_dev, workdir_stat.st_ino] != spec["workdir_identity"]:
        return {"status": "failed", "reason": "local_run_directory_changed", "exit_code": None}
    executable = Path(spec["executable"])
    name = spec["input_file"]
    for leaf, expected in spec["inputs"].items():
        path = workdir / leaf
        if not _NAME.fullmatch(leaf) or path.is_symlink() or file_identity(path) != expected:
            return {"status": "failed", "reason": "local_run_input_identity_changed", "exit_code": None}
    if file_identity(executable) != spec["executable_identity"]:
        return {"status": "failed", "reason": "local_run_executable_changed", "exit_code": None}
    if any((workdir / item).exists() or (workdir / item).is_symlink() for item in spec["outputs"]):
        return {"status": "failed", "reason": "local_run_existing_output", "exit_code": None}
    stdout_path = workdir / (Path(name).stem + ".out")
    stderr_path = workdir / "stderr"
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr, subprocess.Popen(
            [str(executable), name], cwd=workdir, stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, start_new_session=True,
        ) as process:
            # Failure to write the live receipt cannot remove the walltime
            # bound or postpone reaping this exact child.
            with suppress(OSError):
                _publish(directory / "local-engine-start.json", {"id": spec["id"], "pid": process.pid})
            try:
                exit_code = process.wait(timeout=spec["timeout_seconds"])
            except subprocess.TimeoutExpired:
                # The worker owns this unreaped direct child and its session.
                # Readers never signal a PID recovered from on-disk evidence.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                return {"status": "timeout", "exit_code": process.wait()}
    except OSError:
        if "process" in locals():
            raise
        return {"status": "failed", "reason": "local_run_engine_launch_failed", "exit_code": None}
    if exit_code != 0:
        return {"status": "failed", "exit_code": exit_code}
    identities = {}
    for item in spec["outputs"]:
        path = workdir / item
        if path.is_symlink() or (path.exists() and not path.is_file()):
            return {"status": "failed", "reason": "local_run_output_path_invalid", "exit_code": 0}
        if path.is_file():
            identities[item] = file_identity(path)
    if not identities.get(stdout_path.name, {}).get("bytes"):
        return {"status": "failed", "reason": "local_run_primary_output_missing_or_empty", "exit_code": 0}
    return {"status": "completed", "exit_code": 0, "outputs": identities}


def observe_local_run(arguments: dict[str, Any]) -> dict[str, Any] | None:
    directory, _ = task_directory(arguments)
    path = directory / "local-run.json"
    try:
        spec = _read(path)
        if spec is None:
            return None
        _, workdir = _paths(arguments)
        identifier = spec["id"]
        if spec["workdir"] != str(workdir) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("local_run_receipt_invalid")
        exit_receipt = _read(directory / "local-run-exit.json")
        if exit_receipt is not None:
            if exit_receipt["id"] != identifier or exit_receipt["status"] not in {"completed", "failed", "timeout"}:
                raise ValueError("local_run_receipt_invalid")
            return {"status": exit_receipt["status"], "local_run_id": identifier,
                    "local_process_status": exit_receipt["status"], "local_terminal_confirmed": True,
                    "exit_code": exit_receipt["exit_code"], "local_output_receipt": exit_receipt.get("outputs", {}),
                    "blockers": [exit_receipt["reason"]] if exit_receipt.get("reason") else [],
                    "submission_uncertain": False, "retry_permitted": False,
                    "next_action": "collect" if exit_receipt["status"] == "completed" else "review"}
        try:
            with project_file_lock(path, blocking=False):
                # Publication can race a read taken just before worker exit.
                terminal_published = (directory / "local-run-exit.json").exists()
            if terminal_published:
                return observe_local_run(arguments)
        except BlockingIOError:
            started = _read(directory / "local-engine-start.json")
            if started and started["id"] != identifier:
                raise ValueError("local_run_receipt_invalid") from None
            return {"status": "running" if started else "submitted", "local_run_id": identifier,
                    "local_process_status": "running" if started else "starting",
                    **({"local_pid": started["pid"]} if started else {}),
                    "submission_uncertain": False, "retry_permitted": False, "next_action": "status"}
        return _uncertain("local_run_no_live_worker_or_exit_receipt", local_run_id=identifier)
    except (OSError, ValueError, KeyError, TypeError):
        return _uncertain("local_run_receipt_invalid")
