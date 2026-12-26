"""Process receipts for checked local project runs, independent of the client."""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import publish_new_bytes
from chem_compute_core.local_process import local_science_environment
from chem_compute_core.project_engine import clock_duration_seconds

from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.project_authorization import assert_no_reparse_path
from chem_compute_ops.project_task_store import task_directory
from chem_compute_ops.remote_artifact_manifest import _reject_constant, _unique_object

_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}")
_LOG_TAIL_BYTES = 32 * 1024


def local_log_tail(workdir: Path, name: str) -> dict[str, Any]:
    """Read bounded engine progress from a regular task-local log."""
    if not _NAME.fullmatch(name):
        return {"name": name, "status": "unsafe"}
    path = workdir / name
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                return {"name": name, "status": "unsafe"}
            offset = max(0, before.st_size - _LOG_TAIL_BYTES)
            stream.seek(max(0, offset - 1))
            aligned = not offset or stream.read(1) == b"\n"
            raw = stream.read(before.st_size - offset)
            current = path.stat(follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino) or len(raw) != before.st_size - offset:
                return {"name": name, "status": "changed"}
    except FileNotFoundError:
        return {"name": name, "status": "missing"}
    except OSError:
        return {"name": name, "status": "unavailable"}
    if not aligned:
        raw = raw.partition(b"\n")[2]
    return {"name": name, "status": "observed", "text": raw.decode("utf-8", errors="replace"),
            "bytes_read": before.st_size - offset, "boundary_probe_bytes": int(bool(offset)),
            "mtime_ns": before.st_mtime_ns,
            "truncated": bool(offset), "last_line_complete": raw.endswith(b"\n")}


def _publish(path: Path, payload: dict[str, Any]) -> None:
    publish_new_bytes(path, json.dumps(payload, sort_keys=True).encode())


def _read(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any] | None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("local_run_receipt_invalid")
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("local_run_receipt_invalid")
            data = stream.read(1024 * 1024 + 1)
    except FileNotFoundError:
        return None
    after = path.stat(follow_symlinks=False)
    if (
        len(data) > 1024 * 1024 or len(data) != before.st_size
        or (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_ctime_ns)
        != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_ctime_ns)
        or (expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256)
    ):
        raise ValueError("local_run_receipt_invalid")
    try:
        result = json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("local_run_receipt_invalid") from exc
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
    duration = clock_duration_seconds((arguments.get("resources") or {}).get("walltime"))
    if not duration:
        raise ValueError("local_run_walltime_required")
    return duration


def _engine_command(arguments: dict[str, Any], workdir: Path, record: dict[str, Any]) -> tuple[Path, str, str]:
    engine = str(arguments.get("engine") or "").lower()
    configured = {
        "orca": os.environ.get("CHEM_COMPUTE_LOCAL_ORCA_EXECUTABLE"),
        "gaussian": os.environ.get("CHEM_COMPUTE_LOCAL_GAUSSIAN_EXECUTABLE"),
    }.get(engine)
    if engine not in {"orca", "gaussian"} or os.name != "posix" or not configured:
        raise ValueError("local_engine_execution_not_configured")
    executable = Path(configured)
    requested = arguments.get("executable")
    if (
        not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK)
        or (requested and requested not in {"g16" if engine == "gaussian" else engine, configured})
        or arguments.get("module") or arguments.get("launcher")
        or arguments.get("scheduler_dependency")
    ):
        raise ValueError("local_" + engine + "_execution_configuration_invalid")
    plan = record["preparation_plan"]
    name = plan.get("input_file")
    if (
        not isinstance(name, str) or not _NAME.fullmatch(name)
        or not name.lower().endswith((".gjf", ".com") if engine == "gaussian" else (".inp",))
        or name not in record["input_identity"]
        or Path(plan["local_bundle_dir"]) != workdir
    ):
        raise ValueError("local_run_requires_matching_prepared_bundle")
    return executable.resolve(strict=True), name, engine


def _uncertain(code: str, **fields: Any) -> dict[str, Any]:
    return {"status": "uncertain", "blockers": [code], "submission_uncertain": True,
            "retry_permitted": False, "next_action": "reconcile", **fields}


def submit_local_run(arguments: dict[str, Any], record: dict[str, Any], outputs: list[str]) -> dict[str, Any]:
    from chem_compute_ops.project_execution import file_identity

    if arguments.get("engine") not in {"orca", "gaussian"}:
        return {"status": "blocked", "blockers": ["local_engine_execution_not_implemented"],
                "can_submit": False, "submit_executed": False}
    directory, workdir = _paths(arguments)
    executable, name, engine = _engine_command(arguments, workdir, record)
    timeout = _walltime(arguments)
    input_names = {item.casefold() for item in record["input_identity"]}
    if any(not _NAME.fullmatch(item) or item.casefold() in input_names for item in outputs):
        raise ValueError("local_run_output_names_invalid")
    if engine == "gaussian":
        deck = record["_prepared_contents"][name].decode("utf-8")
        checkpoints = re.findall(r"(?im)^[ \t]*%chk\s*=\s*([^\r\n]+)", deck)
        if checkpoints and checkpoints != [Path(name).stem + ".chk"]:
            raise ValueError("gaussian_new_checkpoint_must_match_input_stem")
    if any((workdir / item).exists() or (workdir / item).is_symlink() for item in outputs):
        raise ValueError("local_run_existing_output")
    if arguments.get("execute") is not True or arguments.get("dry_run") is True:
        return {"status": "planned", "can_submit": True, "submit_executed": False,
                "local_runtime": engine, "walltime_seconds": timeout}
    spec_path = directory / "local-run.json"
    observed_directory = workdir.stat()
    claim_path = workdir / ".chem-compute-local-run"
    spec = {
        "id": uuid.uuid4().hex,
        "task_id": directory.name,
        "project": str(Path(arguments["project_root"]).resolve()),
        "workdir": str(workdir),
        "workdir_identity": [observed_directory.st_dev, observed_directory.st_ino],
        "directory_claim": True,
        "executable": str(executable),
        "executable_identity": file_identity(executable),
        "input_file": name,
        "engine": engine,
        "inputs": {key: {k: item[k] for k in ("bytes", "sha256")}
                   for key, item in record["input_identity"].items()},
        "outputs": outputs,
        "timeout_seconds": timeout,
    }
    try:
        _publish(claim_path, {"id": spec["id"]})
    except FileExistsError:
        return {"status": "blocked", "blockers": ["local_run_directory_already_claimed"],
                "submit_executed": False, "can_submit": False}
    except OSError:
        return _uncertain("local_run_directory_claim_unconfirmed", local_run_id=spec["id"])
    try:
        _publish(spec_path, spec)
    except OSError:
        return _uncertain("local_run_intent_publication_unconfirmed", local_run_id=spec["id"])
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
                 "from chem_compute_ops.project_local_run import run_worker; import sys; run_worker(*sys.argv[1:])",
                 str(spec_path), hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()],
                cwd=directory, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=log, start_new_session=True,
            )
    except OSError:
        return _uncertain("local_run_worker_launch_unconfirmed", local_run_id=spec["id"])
    threading.Thread(target=child.wait, daemon=True).start()
    return {"status": "submitted", "submit_executed": True, "local_run_id": spec["id"],
            "local_process_status": "starting", "submission_uncertain": False,
            "retry_permitted": False, "next_action": "status", "input_identity": record["input_identity"]}


def run_worker(spec_file: str, expected_sha256: str) -> None:
    """Open a single sealed run, hold its process lease and publish exit evidence."""
    spec_path = Path(spec_file)
    directory = spec_path.parent
    with project_file_lock(spec_path):
        spec = _read(spec_path, expected_sha256=expected_sha256)
        if not spec:
            raise ValueError("local_run_intent_missing")
        _publish(directory / "local-worker-start.json", {"id": spec["id"], "pid": os.getpid()})
        result = _run_engine(spec, directory)
        _publish(directory / "local-run-exit.json", {"id": spec["id"], **result})


def _run_engine(spec: dict[str, Any], directory: Path) -> dict[str, Any]:
    from chem_compute_ops.project_execution import file_identity

    workdir = Path(spec["workdir"])
    if not _workdir_matches(spec, workdir):
        return {"status": "failed", "reason": "local_run_directory_changed", "exit_code": None}
    executable = Path(spec["executable"])
    name = spec["input_file"]
    engine = spec.get("engine", "orca")
    for leaf, expected in spec["inputs"].items():
        path = workdir / leaf
        if not _NAME.fullmatch(leaf) or path.is_symlink() or not path.is_file() or file_identity(path) != expected:
            return {"status": "failed", "reason": "local_run_input_identity_changed", "exit_code": None}
    if file_identity(executable) != spec["executable_identity"]:
        return {"status": "failed", "reason": "local_run_executable_changed", "exit_code": None}
    if any((workdir / item).exists() or (workdir / item).is_symlink() for item in spec["outputs"]):
        return {"status": "failed", "reason": "local_run_existing_output", "exit_code": None}
    output_name = Path(name).stem + (".log" if engine == "gaussian" else ".out")
    stdout_path = workdir / output_name
    stderr_path = workdir / "stderr"
    try:
        with ExitStack() as resources:
            env = None
            stdin = subprocess.DEVNULL
            if engine == "gaussian":
                scratch = directory / "gaussian-scratch"
                scratch.mkdir(mode=0o700)
                env = {**os.environ, "GAUSS_SCRDIR": str(scratch)}
                stdin = resources.enter_context((workdir / name).open("rb"))
            stdout = resources.enter_context(stdout_path.open("xb"))
            stderr = resources.enter_context(stderr_path.open("xb"))
            process = resources.enter_context(subprocess.Popen(
                [str(executable)] if engine == "gaussian" else [str(executable), name],
                cwd=workdir, stdin=stdin, stdout=stdout, stderr=stderr, env=env, start_new_session=True,
            ))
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
    if not _workdir_matches(spec, workdir):
        return {"status": "failed", "reason": "local_run_directory_changed", "exit_code": 0}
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


def _workdir_matches(spec: dict[str, Any], workdir: Path) -> bool:
    assert_no_reparse_path(Path(spec["project"]), workdir)
    current = workdir.stat()
    return [current.st_dev, current.st_ino] == spec["workdir_identity"] and (
        not spec.get("directory_claim")
        or _read(workdir / ".chem-compute-local-run") == {"id": spec["id"]}
    )


def observe_local_run(arguments: dict[str, Any]) -> dict[str, Any] | None:
    try:
        directory, _ = task_directory(arguments)
        path = directory / "local-run.json"
        spec = _read(path)
        if spec is None:
            return None
        _, workdir = _paths(arguments)
        identifier = spec["id"]
        expected = arguments.get("_project_local_run_id")
        engine = spec.get("engine", "orca")
        name = spec["input_file"]
        if (
            spec["workdir"] != str(workdir) or spec["project"] != str(Path(arguments["project_root"]).resolve())
            or spec.get("task_id", directory.name) != directory.name
            or engine not in {"orca", "gaussian"} or arguments.get("engine", engine) != engine
            or not _NAME.fullmatch(name)
            or not isinstance(spec["outputs"], list) or any(not _NAME.fullmatch(item) for item in spec["outputs"])
            or not re.fullmatch(r"[a-f0-9]{32}", identifier) or (expected and expected != identifier)
            or not _workdir_matches(spec, workdir)
        ):
            raise ValueError("local_run_receipt_invalid")
        exit_receipt = _read(directory / "local-run-exit.json")
        if exit_receipt is not None:
            status = exit_receipt["status"]
            outputs = exit_receipt.get("outputs", {})
            code = exit_receipt["exit_code"]
            primary = Path(name).stem + (".log" if engine == "gaussian" else ".out")
            if (
                exit_receipt["id"] != identifier or status not in {"completed", "failed", "timeout"}
                or (code is not None and type(code) is not int)
                or not isinstance(outputs, dict) or outputs.keys() - set(spec["outputs"])
                or any(not isinstance(row, dict) or type(row.get("bytes")) is not int
                       or row["bytes"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256"))
                       for row in outputs.values())
                or (status == "completed" and (code != 0 or not outputs.get(primary, {}).get("bytes")))
            ):
                raise ValueError("local_run_receipt_invalid")
            return {"status": exit_receipt["status"], "local_run_id": identifier,
                    "local_process_status": exit_receipt["status"], "local_terminal_confirmed": True,
                    "exit_code": exit_receipt["exit_code"], "local_output_receipt": outputs,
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
            if started is not None and (
                started["id"] != identifier or type(started["pid"]) is not int or started["pid"] <= 0
            ):
                raise ValueError("local_run_receipt_invalid") from None
            return {"status": "running" if started else "submitted", "local_run_id": identifier,
                    "local_process_status": "running" if started else "starting",
                    **({"local_pid": started["pid"]} if started else {}),
                    "submission_uncertain": False, "retry_permitted": False, "next_action": "status"}
        return _uncertain("local_run_no_live_worker_or_exit_receipt", local_run_id=identifier)
    except (OSError, ValueError, KeyError, TypeError):
        return _uncertain("local_run_receipt_invalid")
