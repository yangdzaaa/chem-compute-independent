"""Idempotent local AIMD attempts and handoffs through the project runtime port."""

import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from ase import units
from ase.geometry import find_mic
from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
)
from chem_compute_core.project_engine import project_source
from chem_compute_core.project_runtime_ports import run_process
from pydantic import Field, TypeAdapter, ValidationError

from .aimd_engine_run import _log, inspect_engine_run
from .aimd_local_input import (
    Digest,
    Parameters,
    PathText,
    Protocol,
    RunId,
    render,
    validate_artifact,
)
from .aimd_models import Segment, TrajectorySourceError
from .aimd_trajectory import _fingerprint, _receipt
from .aimd_trajectory_logs import cp2k_log
from .aimd_trajectory_sources import read_frames

_ENGINE = {"cp2k": ("cp2k.psmp", "cp2k.ssmp", "cp2k"), "qe": ("pw.x",)}
_LOG = "stdout.log"
_DECK = "aimd.in"
_LIMIT = 16 * 1024**2  # Keep stdout within the existing QE replay limit.
_SCHEMA = "chem.compute.md.local-aimd.v1"
_CHECKPOINT = "aimd-1.restart"
_CHECKPOINT_POSITION_TOLERANCE = 3e-5
_RESTART_INPUT = (
    "&EXT_RESTART\n  RESTART_FILE_NAME parent.restart\n  RESTART_DEFAULT .FALSE.\n"
    "  RESTART_POS .TRUE.\n  RESTART_VEL .TRUE.\n  RESTART_COUNTERS .TRUE.\n&END EXT_RESTART\n"
)
_PROBE_VERSION = {
    "cp2k": re.compile(r"\bCP2K version\s+(\S+)"),
    "qe": re.compile(r"\bProgram PWSCF\s+v[.\s]*(\S+)"),
}
_WORKER = """
import os, resource, signal, sys
executable, limit, cpu_seconds, basename, *args = sys.argv[1:]
resource.setrlimit(resource.RLIMIT_FSIZE, (int(limit), int(limit)))
resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_seconds), int(cpu_seconds)))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
signal.alarm(int(cpu_seconds))
for number, suffix in [(1, ".log"), (2, ".err")]:
    fd = os.open(basename + suffix, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.dup2(fd, number)
    os.close(fd)
env = { "PATH": os.defpath, "HOME": os.getcwd(), "TMPDIR": os.getcwd(), "LC_ALL": "C",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1" }
if sys.platform == "darwin" and os.path.basename(executable) == "pw.x":
    # A single rank needs no native affinity discovery. hwloc's Darwin backend can hang in MPI_Init.
    env["HWLOC_COMPONENTS"] = "-darwin"
os.execve(executable, [executable, *args], env)
"""


class Status(Parameters):
    operation: Literal["status"]
    project_root: PathText
    run_id: RunId
    attempt: int = Field(default=1, ge=1, le=3)


class Continuation(Parameters):
    run_id: RunId
    attempt: int = Field(default=1, ge=1, le=3)
    receipt_sha256: Digest


class PreparedInput(Parameters):
    project_root: PathText
    protocol: Protocol
    continuation: Continuation | None = Field(
        default=None, description="Resume a verified local CP2K NVE MD checkpoint in a new run ID."
    )


class Prepare(PreparedInput):
    operation: Literal["prepare"]


class Run(PreparedInput):
    operation: Literal["run"]
    run_id: RunId
    attempt: int = Field(default=1, ge=1, le=3)
    previous_receipt_sha256: Digest | None = None
    expected_input_sha256: Digest
    execute: Literal[True]


REQUEST = TypeAdapter(Annotated[Prepare | Run | Status, Field(discriminator="operation")])


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def _regular(path):
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        raise ValueError(f"{path.name} must be a regular, unlinked file")


def _read(path, limit):
    _regular(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        meta = os.fstat(handle.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > limit:
            raise ValueError(f"{path.name} is not a supported bounded file")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds {limit} bytes")
    return data


def _write(path, data):
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path, result):
    staged = path.with_name("." + path.name)
    raw = _json(result)
    _write(staged, raw)
    os.replace(staged, path)
    return _digest(raw)


def _plan(project, request, check_path):
    protocol = request.protocol
    deck, sources = render(protocol)
    artifacts = {}
    total_bytes = 0
    for name, source in sources.items():
        path = project_source({"project_root": project}, source.path)
        check_path(path)
        data = _read(path, _LIMIT - total_bytes)
        total_bytes += len(data)
        if _digest(data) != source.sha256:
            raise ValueError(f"input SHA-256 disagrees for {name}")
        validate_artifact(protocol.method, name, data)
        artifacts[name] = data
    parent = None
    if request.continuation is not None:
        parent, artifacts["parent.restart"] = _continuation(project, request)
        deck += _RESTART_INPUT
    identity = dict(
        schema_version=_SCHEMA,
        protocol=protocol.model_dump(mode="json"),
        deck_sha256=_digest(deck.encode()),
        artifacts={name: _digest(data) for name, data in artifacts.items()},
        continuation=parent,
    )
    return deck, artifacts, _digest(_json(identity)), parent


def _executable(engine):
    # Only the operator's PATH is used. The request supplies neither an executable nor arguments.
    search = os.pathsep.join(path for path in os.get_exec_path() if Path(path).is_absolute())
    for name in _ENGINE[engine]:
        if executable := shutil.which(name, path=search):
            return Path(executable).resolve(strict=True)
    return None


def _root(project):
    configured = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not configured or not Path(configured).is_absolute():
        raise ValueError("set CHEM_COMPUTE_EVIDENCE_ROOT to an existing absolute directory")
    root = Path(configured).resolve(strict=True)
    source_tree = os.getenv("CHEM_COMPUTE_REPO_ROOT")
    if (
        not root.is_dir()
        or (root / ".git").exists()
        or (source_tree and root.is_relative_to(Path(source_tree).resolve()))
        or any((parent / ".git").exists() for parent in root.parents)
    ):
        raise ValueError("AIMD evidence must be outside a source checkout")
    return root / ("aimd-" + _digest(str(project).encode())[:24])


def _child(parent, name, *, create=False):
    path = parent / name
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if (path.exists() or path.is_symlink()) and not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("AIMD evidence directories must be real directories")
    return path


def _attempt(project, request, *, create=False):
    namespace = _root(project)
    if create:
        _child(namespace.parent, namespace.name, create=True)
    elif not namespace.exists() and not namespace.is_symlink():
        return namespace / request.run_id / f"attempt-{request.attempt}"
    else:
        _child(namespace.parent, namespace.name)
    run = _child(namespace, request.run_id, create=create)
    return _child(run, f"attempt-{request.attempt}")


def _state(path, expected=None, request_hash=None):
    if not path.exists():
        return {"status": "blocked", "blockers": ["aimd_attempt_not_found"]}
    if not (path / "started.json").exists():
        return {"status": "partial", "state": "start_unconfirmed", "attempt_path": str(path)}
    started = json.loads(_read(path / "started.json", 65536))
    if (expected is not None and expected != started["input_sha256"]) or (
        request_hash is not None and request_hash != started["request_sha256"]
    ):
        raise ValueError("AIMD attempt ID already binds different input")
    receipt = path / "receipt.json"
    if receipt.exists() or receipt.is_symlink():
        raw = _read(receipt, 262144)
        recorded = json.loads(raw) | {"receipt_sha256": _digest(raw)}
        if recorded["input_sha256"] != started["input_sha256"]:
            raise ValueError("AIMD receipt disagrees with its start identity")
        if not _artifacts_unchanged(path, recorded):
            recorded.pop("ingest_segment", None)
            recorded.pop("inspect_request", None)
            recorded.update(
                status="partial", state="evidence_changed", blockers=["aimd_artifact_changed"]
            )
        return recorded
    engine, log = started["engine"], path / _LOG
    progress = None
    if log.exists():
        try:
            _regular(log)
            progress = _log(engine, log, "excerpt")["last_reported_tail_step"]
        except (OSError, ValueError):
            pass
    return {
        "status": "partial",
        "state": "exit_unconfirmed",
        "last_reported_tail_step": progress,
        "attempt_path": str(path),
        "input_sha256": started["input_sha256"],
    }


def _physics_identity(protocol):
    method = protocol.method.model_dump(mode="json")
    for key in ("basis", "potential"):
        if key in method:
            method[key] = method[key]["sha256"]
    return _digest(
        _json(
            dict(
                method=method,
                geometry=protocol.geometry.model_dump(mode="json"),
                version=protocol.expected_version,
                method_ref=protocol.method_ref,
                timestep_fs=protocol.timestep_fs,
            )
        )
    )


def _continuation(project, request):
    protocol, reference = request.protocol, request.continuation
    if protocol.method.engine != "cp2k" or protocol.task != "md":
        raise ValueError("only CP2K NVE MD continuation is supported")
    if isinstance(request, Run) and reference.run_id == request.run_id:
        raise ValueError("CP2K continuation requires a new run ID")
    path = _attempt(project, reference)
    prior = _state(path)
    checkpoint = prior.get("checkpoint")
    if (
        prior.get("state") != "finished"
        or prior.get("receipt_sha256") != reference.receipt_sha256
        or checkpoint is None
        or prior.get("physics_sha256") != _physics_identity(protocol)
    ):
        raise ValueError(
            "CP2K continuation requires a pinned checkpoint and the same physical protocol"
        )
    data = _read(path / _CHECKPOINT, _LIMIT)
    if _digest(data) != checkpoint["sha256"]:
        raise ValueError("CP2K checkpoint changed")
    return (
        reference.model_dump(mode="json")
        | checkpoint
        | {
            "trajectory_id": prior["ingest_segment"]["trajectory_id"],
            "executable_sha256": prior["executable"]["sha256"],
        }
    ), data


def _artifacts_unchanged(path, result):
    try:
        for name, receipt in result.get("output_artifacts", {}).items():
            if name != Path(name).name:
                return False
            artifact = path / name
            _regular(artifact)
            if artifact.stat().st_size != receipt["bytes"] or _receipt(artifact)[0] != receipt:
                return False
    except (OSError, ValueError):
        return False
    return True


def _process(executable, path, args, timeout, basename, limit):
    result = run_process(
        command=[
            sys.executable,
            "-I",
            "-c",
            _WORKER,
            str(executable),
            str(limit),
            str(timeout + 2),
            basename,
            *args,
        ],
        workdir=str(path),
        timeout_seconds=timeout,
        tool_id="local-aimd",
        env_id="local",
        side_effect_level="P2_local_science_tool",
        qualification_boundary="native executable process only",
    )
    # The fixed native argv is the useful evidence. Do not return the Python launcher body.
    result.pop("command_preview", None)
    return result


def _handoff(path, protocol, input_artifacts, parent):
    engine = protocol.method.engine
    inspection = inspect_engine_run(
        engine,
        path / _DECK,
        path / _LOG,
        input_artifacts,
        protocol.expected_version,
        log_mode="full",
    )
    inspect_request = dict(
        operation="inspect_engine_run",
        engine=engine,
        input_path=_DECK,
        output_path=_LOG,
        artifacts={name: name for name in input_artifacts},
        expected_version=protocol.expected_version,
        log_mode="full",
    )
    if inspection["blockers"] or inspection["log"]["state"] != "termination_seen":
        return inspection, inspect_request, None
    if engine == "qe":
        segment = dict(format="qe_pw_output", path=_LOG, input_path=_DECK)
        if protocol.timestep_fs is not None:
            segment["timestep_fs"] = protocol.timestep_fs
        if protocol.task == "single_point":
            _write(path / "time-origin.csv", b"step,time_fs\n0,0\n")
            segment["time_path"] = "time-origin.csv"
        return inspection, inspect_request, segment
    if protocol.task == "single_point":
        xyz = "initial.xyz"
        forces = None
        observed = list(cp2k_log(path / _LOG, initial_step=0))
        if len(observed) != 1:
            return inspection, inspect_request, None
        energy = observed[0][1]["potential_hartree"]
        geometry = protocol.geometry
        rows = [
            f"{symbol} {' '.join(map(str, position))}"
            for symbol, position in zip(geometry.symbols, geometry.positions_angstrom, strict=True)
        ]
        _write(
            path / xyz,
            (
                "\n".join(
                    [
                        str(len(rows)),
                        f"i = 0, time = 0, E = {energy:.16g}",
                        *rows,
                    ]
                )
                + "\n"
            ).encode(),
        )
    else:
        xyz = "aimd-pos-1.xyz"
        forces = "aimd-frc-1.xyz"
    if not (path / xyz).is_file():
        return inspection, inspect_request, None
    segment = dict(
        format="cp2k_xyz",
        path=xyz,
        fixed_cell_angstrom=protocol.geometry.cell_angstrom,
        log_path=_LOG,
        input_path=_DECK,
    )
    if protocol.timestep_fs is not None:
        segment["timestep_fs"] = protocol.timestep_fs
    if parent is not None:
        segment["expected_last_step"] = parent["native_step"] + protocol.steps
    if forces is not None and (path / forces).is_file():
        segment["force_path"] = forces
    return inspection, inspect_request, segment


def _readback(path, segment, protocol, parent):
    source = Segment.model_validate(
        {
            key: path / value if key == "path" or key.endswith("_path") else value
            for key, value in segment.items()
        }
    )
    artifacts = {}
    for artifact in source.paths().values():
        _regular(artifact)
        if artifact.stat().st_size > _LIMIT:
            raise ValueError("engine output exceeds the replay budget")
        artifacts[artifact.name] = _receipt(artifact)[0]
    counts = Counter()
    first = last = None
    for frame in read_frames(source, {}):
        if frame.symbols != tuple(protocol.geometry.symbols):
            raise ValueError("output atom order differs from the execution input")
        first = frame if first is None else first
        last = frame
        counts[frame.scf_status] += 1
        if frame.forces is not None:
            counts["force_frames"] += 1
        if frame.stress is not None:
            counts["stress_frames"] += 1
    if last is None:
        raise ValueError("no complete frames parsed")
    if source.expected_last_step is not None and last.native_step != source.expected_last_step:
        raise ValueError("native trajectory ended before reaching the requested step")
    if parent is not None:
        if first.native_step == parent["native_step"]:
            distance = find_mic(
                first.positions - np.asarray(parent["positions_angstrom"]), first.cell
            )[1]
            if np.any(distance > _CHECKPOINT_POSITION_TOLERANCE):
                raise ValueError("first restarted geometry disagrees with the checkpoint")
        elif first.native_step != parent["native_step"] + 1 or not _restart_initial_matches(
            path / _LOG, parent
        ):
            raise ValueError("native restart did not verify the checkpoint boundary")
    summary = dict(
        first_native_step=first.native_step,
        last_native_step=last.native_step,
        frame_count=sum(counts[key] for key in ("converged", "failed", "unknown")),
        scf={key: counts[key] for key in ("converged", "failed", "unknown")},
        force_frames=counts["force_frames"],
        stress_frames=counts["stress_frames"],
    )
    return summary, artifacts, last


def _restart_initial_matches(log, parent):
    # Older CP2K versions omit the restart geometry from the XYZ. Check the native
    # restore report and the initial electronic energy calculated at the staged coordinates.
    with log.open(encoding="utf-8") as handle:
        prefix = handle.read(8192).split("DBCSR|", 1)[0]
    restored = ("RESTART FILE NAME: parent.restart", "COORDINATES", "VELOCITIES", "MD COUNTERS")
    if not all(marker in prefix for marker in restored):
        return False
    initial = next(cp2k_log(log, parent["native_step"]), None)
    return (
        initial is not None
        and initial[0] == parent["native_step"]
        and math.isclose(
            initial[1]["potential_hartree"] * units.Hartree,
            parent["potential_ev"],
            abs_tol=3e-5,
            rel_tol=0,
        )
    )


def _checkpoint(path, protocol, last):
    if protocol.method.engine != "cp2k" or protocol.task != "md" or not path.exists():
        return None
    data = _read(path, _LIMIT)
    text = data.decode("utf-8")
    if re.search(r"^[ \t]*@", text, re.M):
        raise ValueError("CP2K checkpoint contains an unresolved preprocessor directive")
    steps = re.findall(r"^\s*STEP_START_VAL\s+(\d+)\s*$", text, re.M | re.I)
    times = re.findall(
        r"^[ \t]*TIME_START_VAL[ \t]+(?:\[fs\][ \t]+)?(\S+)[ \t]*$", text, re.M | re.I
    )
    sections = {
        name.upper(): body
        for name, body in re.findall(
            r"^[ \t]*&(VELOCITY|COORD)[ \t]*\n(.*?)^[ \t]*&END(?:[ \t]+(?:VELOCITY|COORD))?[ \t]*$",
            text,
            re.M | re.S | re.I,
        )
    }
    if (
        steps != [str(last.native_step)]
        or len(times) != 1
        or last.time_fs is None
        or last.scf_status != "converged"
        or "potential_ev" not in last.thermo
        or sections.keys() != {"VELOCITY", "COORD"}
    ):
        return None
    time = float(times[0].replace("D", "E").replace("d", "e"))
    if not math.isclose(time, last.time_fs, abs_tol=0.001, rel_tol=0):
        return None
    symbols, coords = _checkpoint_rows(sections["COORD"])
    _, velocity = _checkpoint_rows(sections["VELOCITY"])
    if symbols != list(last.symbols) or velocity.shape != last.positions.shape:
        return None
    if np.any(find_mic(coords - last.positions, last.cell)[1] > _CHECKPOINT_POSITION_TOLERANCE):
        return None
    return dict(
        sha256=_digest(data),
        native_step=last.native_step,
        time_fs=last.time_fs,
        filename=path.name,
        positions_angstrom=last.positions.tolist(),
        potential_ev=last.thermo["potential_ev"],
    )


def _checkpoint_rows(section):
    labels, rows = [], []
    for line in section.splitlines():
        tokens = line.split("!", 1)[0].split()
        if not tokens:
            continue
        if [token.upper() for token in tokens] in (["UNIT", "ANGSTROM"], ["SCALED", "F"]):
            continue
        if len(tokens) == 4:
            labels.append(tokens.pop(0))
        if len(tokens) != 3:
            raise ValueError("unsupported CP2K checkpoint coordinate or velocity row")
        rows.append([float(token.replace("D", "E").replace("d", "e")) for token in tokens])
    array = np.asarray(rows)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite CP2K checkpoint")
    return labels, array


def _publish(path, result):
    log_artifacts = {}
    for name in ("version.log", "version.err", _LOG, "stdout.err"):
        artifact = path / name
        if artifact.exists():
            _regular(artifact)
            if artifact.stat().st_size <= _LIMIT:
                log_artifacts[name] = _receipt(artifact)[0]
    result["output_artifacts"] = result.get("output_artifacts", {}) | log_artifacts
    digest = _write_json(path / "receipt.json", result)
    return result | {"receipt_sha256": digest, "reused": False}


def _execute(path, request, executable, deck, artifacts, input_hash, parent, request_hash):
    protocol = request.protocol
    engine = protocol.method.engine
    executable_receipt, executable_stamp, _ = _receipt(executable)
    base = dict(
        schema_version=_SCHEMA,
        engine=engine,
        task=protocol.task,
        run_id=request.run_id,
        attempt=request.attempt,
        attempt_path=str(path),
        input_sha256=input_hash,
        request_sha256=request_hash,
        previous_receipt_sha256=request.previous_receipt_sha256,
        executable=executable_receipt,
        scientific_qualification="not_evaluated",
        physics_sha256=_physics_identity(protocol),
        continuation=parent,
    )
    _write_json(path / "started.json", base)
    if parent is not None and executable_receipt["sha256"] != parent["executable_sha256"]:
        return _publish(
            path,
            base
            | dict(
                status="failed",
                state="failed",
                failure="checkpoint_executable_changed",
                exit_code=None,
                execution_performed=False,
            ),
        )
    _write(path / _DECK, deck.encode())
    mapped = {}
    for name, data in artifacts.items():
        mapped[name] = path / name
        _write(mapped[name], data)
    if engine == "qe":
        (path / "scratch").mkdir(mode=0o700)
    probe_args = ["--version"] if engine == "cp2k" else ["-help"]
    probe = _process(executable, path, probe_args, 8, "version", _LIMIT)
    probe_log = path / "version.log"
    version = None
    if probe_log.exists():
        raw = _read(probe_log, _LIMIT).decode("utf-8", errors="replace")
        if match := _PROBE_VERSION[engine].search(raw):
            version = match[1]
    if version != protocol.expected_version or probe["exit_code"] is None:
        return _publish(
            path,
            base
            | dict(
                status="failed",
                state="failed",
                failure="engine_version_unverified_or_conflicting",
                reported_version=version,
                exit_code=None,
                execution_performed=False,
                version_probe=probe,
            ),
        )

    if _fingerprint(executable) != executable_stamp:
        return _publish(
            path,
            base
            | dict(
                status="failed",
                state="failed",
                failure="engine_executable_changed_after_probe",
                exit_code=None,
                execution_performed=False,
            ),
        )
    args = ["-i", _DECK] if engine == "cp2k" else ["-in", _DECK]
    process = _process(executable, path, args, protocol.timeout_seconds, "stdout", _LIMIT)
    outcome = base | dict(
        process=process,
        exit_code=process["exit_code"],
        argv=[str(executable), *args],
        reported_version=version,
        execution_performed=process.get("failure_class") != "launch_error",
    )
    if process["exit_code"] != 0:
        return _publish(
            path,
            outcome | dict(status="failed", state="failed", failure=process.get("failure_class")),
        )
    try:
        inspection, inspect_request, segment = _handoff(path, protocol, mapped, parent)
    except (OSError, ValueError, KeyError) as exc:
        return _publish(
            path, outcome | dict(status="partial", state="output_unverified", diagnostic=str(exc))
        )
    result = outcome | dict(inspection=inspection, inspect_request=inspect_request)
    if segment is None:
        return _publish(path, result | dict(status="partial", state="output_unverified"))
    try:
        summary, output_artifacts, last_frame = _readback(path, segment, protocol, parent)
    except (OSError, ValueError, TrajectorySourceError) as exc:
        return _publish(
            path, result | dict(status="partial", state="output_unverified", diagnostic=str(exc))
        )
    output_artifacts |= {name: _receipt(artifact)[0] for name, artifact in mapped.items()}
    checkpoint = None
    checkpoint_diagnostic = None
    try:
        checkpoint = _checkpoint(path / _CHECKPOINT, protocol, last_frame)
    except (OSError, ValueError) as exc:
        checkpoint_diagnostic = str(exc)
    if checkpoint is not None:
        output_artifacts[_CHECKPOINT] = _receipt(path / _CHECKPOINT)[0]
        if output_artifacts[_CHECKPOINT]["sha256"] != checkpoint["sha256"]:
            raise ValueError("CP2K checkpoint changed during verification")
    task_scope = f"{path.parent.parent.name}/{request.run_id}"
    segment.update(
        source_kind="native_output",
        task_ref=f"{task_scope}/{request.attempt}",
        method_ref=protocol.method_ref,
        trajectory_id=parent["trajectory_id"] if parent else task_scope,
    )
    return _publish(
        path,
        result
        | dict(
            status="ok",
            state="finished",
            ingest_segment=segment,
            output_artifacts=output_artifacts,
            parsed_trajectory=summary,
            checkpoint=checkpoint,
            checkpoint_diagnostic=checkpoint_diagnostic,
        ),
    )


def local_aimd_run(arguments, *, check_path):
    """Prepare, start once, or observe one fixed-input attempt."""
    try:
        request = REQUEST.validate_python(arguments)
        project = Path(request.project_root).resolve(strict=True)
        if not Path(request.project_root).is_absolute() or not project.is_dir():
            raise ValueError("project_root must name an existing directory")
        if isinstance(request, Status):
            return _state(_attempt(project, request))
        request_hash = _digest(
            _json(request.model_dump(mode="json", include={"protocol", "continuation"}))
        )
        if isinstance(request, Run):
            if arguments.get("execute") is not True:
                raise ValueError("local AIMD run requires execute=true")
            if (
                active_execution_mode() == ExecutionMode.CONTROLLED
                or configured_execution_mode() == ExecutionMode.CONTROLLED
            ):
                raise ValueError("local AIMD execution is unavailable in controlled mode")
            path = _attempt(project, request)
            if path.exists():
                return _state(path, request.expected_input_sha256, request_hash) | {"reused": True}
        deck, artifacts, input_hash, parent = _plan(project, request, check_path)
        executable = _executable(request.protocol.method.engine)
        if isinstance(request, Prepare):
            return dict(
                status="ok",
                state="prepared",
                input_sha256=input_hash,
                input_text=deck,
                executable_available=executable is not None,
                execution_performed=False,
                continuation=parent,
            )
        if input_hash != request.expected_input_sha256:
            raise ValueError("AIMD input changed after preparation")
        if executable is None:
            return {"status": "blocked", "blockers": ["local_aimd_executable_not_found"]}
        if request.attempt > 1:
            previous = _state(path.with_name(f"attempt-{request.attempt - 1}"), input_hash)
            if (
                previous.get("state") != "failed"
                or previous.get("receipt_sha256") != request.previous_receipt_sha256
            ):
                raise ValueError(
                    "retry requires the original input and a verified failed attempt receipt"
                )
        elif request.previous_receipt_sha256 is not None:
            raise ValueError("the first attempt has no previous receipt")
        path = _attempt(project, request, create=True)
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            return _state(_child(path.parent, path.name), input_hash, request_hash) | {
                "reused": True
            }
        return _execute(
            path, request, executable, deck, artifacts, input_hash, parent, request_hash
        )
    except (OSError, ValueError, ValidationError) as exc:
        return {
            "status": "blocked",
            "blockers": ["local_aimd_request_blocked"],
            "diagnostic": str(exc),
        }
