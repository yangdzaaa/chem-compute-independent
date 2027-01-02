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
from ase import Atoms, units
from ase.geometry import find_mic
from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
)
from chem_compute_core.project_engine import project_source
from chem_compute_core.project_runtime_ports import run_process
from pydantic import Field, TypeAdapter, ValidationError

from .aimd_cp2k_input import thermostat_matches
from .aimd_engine_run import _log, inspect_engine_run
from .aimd_local_input import (
    Digest,
    Mesh,
    Parameters,
    PathText,
    Protocol,
    RunId,
    render,
    validate_artifact,
)
from .aimd_models import Segment, TrajectorySourceError
from .aimd_qe_checkpoint import (
    NATIVE_XML,
    SAVE,
    STOP_FILE,
    VERLET,
    md_xml,
    structure,
    verlet_geometry,
)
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
_QE_CHECKPOINT_BUDGET = 64 * 1024**2
_QE_SAVE_FILES = frozenset(
    f"{SAVE}/{stem}.{extension}"
    for extension in ("hdf5", "dat")
    for stem in ("charge-density", "wfc1")
)
_QE_WORK_FILES = frozenset(
    f"scratch/aimd.{suffix}" for suffix in ("wfc1", "restart_scf", "mix1", "update")
)
_QE_RESTART_FILES = _QE_SAVE_FILES | _QE_WORK_FILES | {NATIVE_XML, VERLET}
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
if os.path.basename(executable) == "pw.x":
    env["GFORTRAN_UNBUFFERED_ALL"] = "1"
    if sys.platform == "darwin":
        # A single rank needs no native affinity discovery.
        env["HWLOC_COMPONENTS"] = "-darwin"
os.execve(executable, [executable, *args], env)
"""


class Attempt(Parameters):
    project_root: PathText
    run_id: RunId
    attempt: int = Field(default=1, ge=1, le=3)


class Stop(Attempt):
    operation: Literal["stop"]
    expected_input_sha256: Digest
    execute: Literal[True]


class Continuation(Parameters):
    run_id: RunId
    attempt: int = Field(default=1, ge=1, le=3)
    receipt_sha256: Digest


class QeReference(Continuation):
    kind: Literal["mesh", "configuration"] = "mesh"


class QeGapPair(Parameters):
    current: Continuation
    reference: Continuation


class QePairPreview(Parameters):
    upf_paths: dict[str, PathText] = Field(
        max_length=16, description="Map every staged name (e.g. B.upf) to a project UPF matching the sealed hash.",
    )


class QeMeshPreview(QePairPreview):
    mesh: Mesh


class QeCutoffPreview(QePairPreview):
    cutoff_ry: float = Field(strict=True, gt=0, description="Target ecutwfc (Ry), explicit even if unchanged.")
    density_cutoff_ry: float = Field(strict=True, gt=0, description="Target ecutrho (Ry), explicit even if unchanged.")


class QeGapScan(Parameters):
    preview: QeMeshPreview | QeCutoffPreview | None = Field(
        default=None, description="Read-only paired prepare preview from the final verified row. Provide project "
        "UPF paths and either one denser common mesh with unchanged offsets or both cutoff values on the "
        "original mesh. No execution.",
    )
    pairs: list[QeGapPair] = Field(
        min_length=1, max_length=32,
        description="Coarse to fine, pinned same-grid current minus reference, fixed poses across grids. "
        "The last current must be the status attempt. Requires sealed QE XML and fixed occupations.",
    )
    tolerance_mev_per_cell: float = Field(gt=0, strict=True)


class QeCutoffContrast(Parameters):
    axis: Literal["cutoff"]
    pairs: list[QeGapPair] = Field(
        min_length=2, max_length=2,
        description="Baseline then contrast. Same current and reference poses and grid, only cutoffs vary. "
        "Pin four QE XML-verified fixed-occupation attempts. Query the second current attempt.",
    )


class Status(Attempt):
    operation: Literal["status"]
    qe_gap_scan: QeGapScan | QeCutoffContrast | None = Field(
        default=None, description="Default: local mesh check of the last three signed gaps against a tolerance. "
        "Alternatively axis=cutoff: change between two signed gaps, not a convergence test.",
    )
    compare_qe_to: QeReference | None = Field(
        default=None,
        description="Pinned QE single point. Use kind=mesh for two grids at one geometry or "
        "kind=configuration for different positions at the same composition, cell and settings. "
        "Reports current minus reference, not an adsorption energy or stability verdict.",
    )


class PreparedInput(Parameters):
    project_root: PathText
    protocol: Protocol
    continuation: Continuation | None = Field(
        default=None,
        description=(
            "Resume a verified local fixed-cell CP2K or QE MD checkpoint in a new run ID. "
            "NVE and CP2K CSVR/Nose-Hoover require native integrator state. QE thermostat state is not resumable."
        ),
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


REQUEST = TypeAdapter(Annotated[Prepare | Run | Status | Stop, Field(discriminator="operation")])


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def _regular(path: Path) -> None:
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        raise ValueError(f"{path.name} must be a regular, unlinked file")


def _read(path: Path, limit: int) -> bytes:
    _regular(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        meta = os.fstat(handle.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > limit:
            raise ValueError(f"{path.name} is not a supported bounded file")
        # Size the allocation from the opened descriptor rather than the upper budget.
        data = handle.read(meta.st_size + 1)
        current = os.fstat(handle.fileno())
        if len(data) != meta.st_size or (current.st_mtime_ns, current.st_ctime_ns) != (
            meta.st_mtime_ns, meta.st_ctime_ns
        ):
            raise ValueError(f"{path.name} changed while reading")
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


def _plan(project, request, check_path, *, qe_source_mobility=None):
    protocol = request.protocol
    deck, sources = render(
        protocol, qe_restart=protocol.method.engine == "qe" and request.continuation is not None
    )
    artifacts, digests = {}, {}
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
        digests[name] = source.sha256
    parent = None
    if request.continuation is not None:
        parent, restart_artifacts = _continuation(project, request)
        artifacts.update(restart_artifacts)
        if protocol.method.engine == "cp2k":
            restart_input = _RESTART_INPUT
            if protocol.thermostat in {"csvr", "nose_hoover"}:
                restart_input = restart_input.replace(
                    "  RESTART_COUNTERS .TRUE.\n",
                    "  RESTART_COUNTERS .TRUE.\n  RESTART_THERMOSTAT .TRUE.\n",
                )
            deck += restart_input
            digests["parent.restart"] = parent["sha256"]
        else:
            digests.update({name: receipt["sha256"] for name, receipt in parent["files"].items()})
    identity = dict(
        schema_version=_SCHEMA,
        protocol=protocol.model_dump(mode="json"),
        deck_sha256=_digest(deck.encode()),
        artifacts=digests,
        continuation=parent,
    )
    if qe_source_mobility:
        identity["qe_source_mobility"] = qe_source_mobility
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


def _complete_cp2k_clock(record: dict[str, object]) -> bool:
    """Recheck pre-gap-detection receipts before handing off a restart."""
    frames = record.get("parsed_trajectory")
    segment = record.get("ingest_segment")
    parent = record.get("continuation")
    if not isinstance(frames, dict) or not isinstance(segment, dict):
        return False
    start, end = frames.get("first_native_step"), frames.get("last_native_step")
    if type(start) is not int or type(end) is not int or end < start:
        return False
    if parent is None:
        if start != 0:
            return False
    elif (
        not isinstance(parent, dict)
        or type(parent.get("native_step")) is not int
        or start - parent["native_step"] not in (0, 1)
    ):
        return False
    return (
        end == segment.get("expected_last_step")
        and frames.get("frame_count") == end - start + 1
    )


def _qe_boundary_view(record):
    """Expose analysis axes on verified handoffs, without editing an old receipt or store."""
    if (record.get("engine") != "qe" or record.get("task") != "single_point"
            or record.get("state") != "finished" or not record.get("ingest_segment")):
        return record
    segment = record["ingest_segment"]
    point = (record.get("parsed_trajectory") or {}).get("qe_single_point")
    flags = point.get("periodic_boundary_flags") if isinstance(point, dict) else None
    if flags is None:
        return record  # Neither the mesh nor the cell aspect ratio establishes a vacuum axis.
    review = dict(pwscf_supercell_pbc=[True, True, True], source="parsed_trajectory.qe_single_point.periodic_boundary_flags")
    if (not isinstance(flags, list) or len(flags) != 3 or any(type(x) is not bool for x in flags)
            or ("pbc" in segment and segment["pbc"] != flags)):
        view = dict(record, qe_boundary_review=dict(review, status="conflict"))
        view.pop("ingest_segment")
        return view
    if "pbc" in segment:
        review.update(status="sealed", analysis_pbc=flags)
    elif all(flags):
        # Old receipts also stored all-true for an unspecified physical mask.
        return record
    else:
        segment = dict(segment, pbc=list(flags))
        review.update(
            status="restored_for_ingest", analysis_pbc=flags,
            next_check="Reimport this segment into a new store if an earlier import used 3D PBC. "
                       "The original receipt and existing stores are unchanged.",
        )
    return dict(record, ingest_segment=segment, qe_boundary_review=review)


def _state(path, expected=None, request_hash=None, *, verify_checkpoint=True, retention=False):
    if not path.exists():
        return {"status": "blocked", "blockers": ["aimd_attempt_not_found"]}
    if not (path / "started.json").exists():
        return {"status": "partial", "state": "start_unconfirmed", "attempt_path": str(path)}
    started = json.loads(_read(path / "started.json", 65536))
    if (
        not isinstance(started, dict)
        or started.get("schema_version") != _SCHEMA
        or started.get("attempt_path") != str(path)
        or started.get("run_id") != path.parent.name
        or path.name != f"attempt-{started.get('attempt')}"
        or not isinstance(started.get("engine"), str)
        or started["engine"] not in _ENGINE
        or not all(started.get(k) for k in ("task", "input_sha256", "request_sha256"))
    ):
        raise ValueError("invalid AIMD start identity")
    if (expected is not None and expected != started["input_sha256"]) or (
        request_hash is not None and request_hash != started["request_sha256"]
    ):
        raise ValueError("AIMD attempt ID already binds different input")
    receipt = path / "receipt.json"
    if receipt.exists() or receipt.is_symlink():
        raw = _read(receipt, 262144)
        recorded = json.loads(raw)
        if not isinstance(recorded, dict) or not started.items() <= recorded.items():
            raise ValueError("AIMD receipt disagrees with its start identity")
        recorded["receipt_sha256"] = _digest(raw)
        # A returned inventory is a fresh observation, never a declaration read from disk.
        recorded.pop("qe_retention", None)
        report = None
        artifacts = recorded.get("output_artifacts")
        if (retention and recorded["engine"] == "qe" and recorded["task"] in ("single_point", "optimization")
                and isinstance(artifacts, dict)
                and all(name == NATIVE_XML or (name not in ("", "..") and name == Path(name).name)
                        for name in artifacts)):
            report = dict(
                required=["started.json", "receipt.json", *sorted(artifacts)],
                matched=[], missing=[], changed=[], unverified=sorted(artifacts),
                recorded_state=recorded.get("state"),
                scope="Read-only status inventory relative to the original attempt_path. Restore at that "
                      "same path and project root. Keep all listed files, including empty logs. Only "
                      "output_artifacts are checked against recorded hashes. Not a portable archive, "
                      "checkpoint or convergence verdict.",
            )
        unchanged = _artifacts_unchanged(path, recorded, report=report)
        if not unchanged:
            recorded.pop("ingest_segment", None)
            recorded.pop("inspect_request", None)
            point = (recorded.get("parsed_trajectory") or {}).get("qe_single_point")
            if point:
                point["verification"] = "evidence_changed"
            recorded.update(
                status="partial",
                state="evidence_changed",
                checkpoint=None,
                blockers=["aimd_artifact_changed"],
            )
        if (
            recorded["engine"] == "cp2k"
            and recorded["task"] == "md"
            and recorded.get("state") == "finished"
            and not _complete_cp2k_clock(recorded)
        ):
            recorded.pop("ingest_segment", None)
            recorded.update(
                status="partial",
                state="output_unverified",
                checkpoint=None,
                diagnostic="incomplete CP2K MD clock in the recorded trajectory",
            )
        if verify_checkpoint and recorded.get("checkpoint"):
            try:
                if recorded["engine"] == "qe":
                    _read_qe_restart(path, recorded["checkpoint"], stage=False)
                else:
                    _checkpoint_sections(_read(path / _CHECKPOINT, _LIMIT).decode("utf-8"))
            except (OSError, ValueError) as exc:
                recorded.update(checkpoint=None, checkpoint_diagnostic=str(exc))
        if report is not None:
            recorded["qe_retention"] = report | dict(
                integrity="verified" if unchanged else "evidence_changed", attempt_state=recorded["state"],
            )
        return _qe_boundary_view(recorded)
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


def _stop(path, request):
    observed = _state(path, request.expected_input_sha256)
    if "receipt_sha256" in observed:
        return observed | {"stop_requested": False}
    if observed.get("state") != "exit_unconfirmed" or not (path / _LOG).is_file():
        raise ValueError("PWscf stop requires an attempt with native stdout")
    started = json.loads(_read(path / "started.json", 65536))
    if started["engine"] != "qe" or started["task"] != "md":
        raise ValueError("controlled stop is supported for local PWscf MD")
    signal = _child(path, "scratch") / STOP_FILE
    try:
        _write(signal, b"")
    except FileExistsError:
        _regular(signal)
    return observed | {"stop_requested": True}


def _physics_identity(protocol, *, mesh_series=False):
    method = protocol.method.model_dump(mode="json")
    if mesh_series:
        method.pop("kpoints", None)
        method.pop("kpoints_strategy", None)
        if method.pop("vasp_kpoints", None) is not None:
            method["nosym"] = True
    for key in ("basis", "potential"):
        if key in method:
            method[key] = method[key]["sha256"]
    if method["engine"] == "qe":
        for kind in method["kinds"].values():
            kind["potential"] = kind["potential"]["sha256"]
    return _digest(
        _json(
            dict(
                method=method,
                geometry=protocol.geometry.model_dump(mode="json"),
                version=protocol.expected_version,
                method_ref=None if mesh_series else protocol.method_ref,
                timestep_fs=protocol.timestep_fs,
                ensemble=protocol.ensemble,
                thermostat=protocol.thermostat,
                thermostat_tau_fs=protocol.thermostat_tau_fs,
                **(
                    {"initial_velocities_angstrom_fs": protocol.initial_velocities_angstrom_fs}
                    if protocol.initial_velocities_angstrom_fs is not None
                    else {}
                ),
            )
        )
    )


def _continuation(project, request):
    protocol, reference = request.protocol, request.continuation
    engine = protocol.method.engine
    if protocol.task != "md":
        raise ValueError("only fixed-cell MD continuation is supported")
    if isinstance(request, Run) and reference.run_id == request.run_id:
        raise ValueError("AIMD continuation requires a new run ID")
    path = _attempt(project, reference)
    prior = _state(path, verify_checkpoint=False)
    checkpoint = prior.get("checkpoint")
    if (
        prior.get("engine") != engine
        or prior.get("state") not in {"finished", "stopped"}
        or prior.get("receipt_sha256") != reference.receipt_sha256
        or checkpoint is None
        or prior.get("physics_sha256") != _physics_identity(protocol)
    ):
        raise ValueError(
            "AIMD continuation requires a pinned checkpoint and the same physical protocol"
        )
    if engine == "qe":
        if protocol.ensemble != "NVE":
            raise ValueError("QE thermostat state is unavailable in the native restart evidence")
        artifacts = _read_qe_restart(path, checkpoint, stage=isinstance(request, Run))
    else:
        data = _read(path / _CHECKPOINT, _LIMIT)
        if _digest(data) != checkpoint["sha256"]:
            raise ValueError("CP2K checkpoint changed")
        _checkpoint_sections(data.decode("utf-8"))
        # Recheck even previously issued receipts. Older physics hashes omitted
        # the NVT target and a RESTART_THERMOSTAT flag alone was accepted.
        if protocol.ensemble == "NVT" and (
            checkpoint.get("thermostat_state") != "exact"
            or not _thermostat_matches(data.decode("utf-8"), protocol)
        ):
            raise ValueError("CP2K thermostat state or temperature differs from native evidence")
        artifacts = {"parent.restart": data}
    return (
        reference.model_dump(mode="json")
        | checkpoint
        | {
            "trajectory_id": prior["ingest_segment"]["trajectory_id"],
            "executable_sha256": prior["executable"]["sha256"],
        }
    ), artifacts


def _qe_path(path, name):
    if name not in _QE_RESTART_FILES:
        raise ValueError("unrecognized PWscf checkpoint path")
    parts = Path(name).parts
    for part in parts[:-1]:
        path = _child(path, part)
    return path / parts[-1]


def _read_qe_restart(path, checkpoint, *, stage=True):
    artifacts = {}
    remaining = _QE_CHECKPOINT_BUDGET
    for name, receipt in checkpoint["files"].items():
        try:
            artifact = _qe_path(path, name)
            budget = min(remaining, _LIMIT)
            if stage:
                data = _read(artifact, budget)
                size, digest = len(data), _digest(data)
                artifacts[name] = data
            else:
                _regular(artifact)
                if artifact.stat().st_size > budget:
                    raise ValueError(f"PWscf checkpoint file over budget: {name}")
                current, _, _ = _receipt(artifact)
                size, digest = current["bytes"], current["sha256"]
        except FileNotFoundError as exc:
            raise ValueError(f"PWscf checkpoint file missing: {name}") from exc
        if size != receipt["bytes"] or digest != receipt["sha256"]:
            raise ValueError(f"PWscf checkpoint file changed: {name}")
        remaining -= size
    return artifacts


def _artifacts_unchanged(path, result, *, report=None):
    artifacts = result.get("output_artifacts")
    if not isinstance(artifacts, dict):
        return False
    if result.get("state") in ("finished", "stopped"):
        segment = result.get("ingest_segment")
        inspection = result.get("inspect_request")
        if (
            not isinstance(segment, dict)
            or not segment.get("path")
            or not isinstance(inspection, dict)
            or inspection.get("engine") != result["engine"]
            or inspection.get("input_path") != _DECK
            or inspection.get("output_path") != _LOG
            or not isinstance(inspection.get("artifacts"), dict)
        ):
            return False
        if "qe_upf_paths" in segment or "qe_expected_sha256" in segment:
            if result["engine"] != "qe" or segment.get("qe_upf_paths") != inspection["artifacts"]:
                return False
            try:
                source = Segment.model_validate(segment)
                if not source.qe_expected_sha256 or any(
                    source.qe_expected_sha256[role] != artifacts[name.as_posix()]["sha256"]
                    for role, name in source.paths().items()
                ):
                    return False
            except (KeyError, TypeError, ValidationError):
                return False
        required = [_LOG, _DECK, *inspection["artifacts"].values()]
        required.extend(v for k, v in segment.items() if k == "path" or k.endswith("_path"))
        if result["engine"] == "cp2k" and result.get("checkpoint"):
            required.append(_CHECKPOINT)
        if not all(isinstance(name, str) and name in artifacts for name in required):
            return False
    if report is not None:
        # If receipt consistency failed above, no recorded artifact was rechecked.
        report["unverified"].clear()
    unchanged = True
    for name, receipt in artifacts.items():
        try:
            if name != Path(name).name and name != NATIVE_XML:
                raise ValueError("unexpected artifact path")
            artifact = _qe_path(path, name) if name == NATIVE_XML else path / name
            _regular(artifact)
            match = (
                isinstance(receipt, dict)
                and artifact.stat().st_size == receipt.get("bytes")
                and _receipt(artifact)[0] == receipt
            )
            outcome = "matched" if match else "changed"
        except FileNotFoundError:
            outcome = "missing"
        except (OSError, ValueError):
            outcome = "unverified"
        if outcome != "matched":
            if report is None:
                return False
            unchanged = False
        if report is not None:
            report[outcome].append(name)
    return unchanged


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


def _handoff(path, protocol, input_artifacts, parent, *, qe_status):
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
        if qe_status is not None:
            first = parent["native_step"] if parent is not None else 0
            segment.update(qe_xml_path=NATIVE_XML, first_native_step=first)
            if qe_status == 0:
                segment["expected_last_step"] = first + protocol.steps - 1
        elif protocol.task == "md" and (
            parent is not None or inspection["log"]["last_reported_tail_step"] != protocol.steps
        ):
            return inspection, inspect_request, None
        if protocol.task == "single_point":
            _write(path / "time-origin.csv", b"step,time_fs\n0,0\n")
            segment["time_path"] = "time-origin.csv"
            segment["qe_upf_paths"] = inspect_request["artifacts"].copy()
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
    if protocol.task == "md":
        first = parent["native_step"] if parent is not None else 0
        segment["expected_last_step"] = first + protocol.steps
        if (path / "aimd-1.ener").is_file():
            segment["thermo_path"] = "aimd-1.ener"
    if forces is not None and (path / forces).is_file():
        segment["force_path"] = forces
    return inspection, inspect_request, segment


def _readback(path, segment, protocol, parent):
    source = Segment.model_validate(segment).resolved(lambda value: path / value)
    artifacts, stamps = {}, {}
    for artifact in source.paths().values():
        _regular(artifact)
        if artifact.stat().st_size > _LIMIT:
            raise ValueError("engine output exceeds the replay budget")
        name = artifact.relative_to(path).as_posix()
        artifacts[name], stamps[artifact], _ = _receipt(artifact)
    counts = Counter()
    first = last = None
    for frame in read_frames(source, {}):
        if frame.symbols != tuple(protocol.geometry.symbols):
            raise ValueError("output atom order differs from the execution input")
        # Local MD decks emit every integration step. A valid final step
        # alone does not exclude a hole shared by XYZ and all companions.
        if protocol.task == "md" and (
            (last is not None and frame.native_step != last.native_step + 1)
            or (last is None and parent is None and frame.native_step != 0)
        ):
            raise ValueError(f"local MD clock missing a step before {frame.native_step}")
        first = frame if first is None else first
        last = frame
        counts[frame.scf_status] += 1
        if frame.forces is not None:
            counts["force_frames"] += 1
        if frame.stress is not None:
            counts["stress_frames"] += 1
    if last is None:
        raise ValueError("no complete frames parsed")
    if any(_fingerprint(artifact) != stamp for artifact, stamp in stamps.items()):
        raise ValueError("engine output changed during trajectory readback")
    if source.expected_last_step is not None and last.native_step != source.expected_last_step:
        raise ValueError("native trajectory ended before reaching the requested step")
    if parent is not None and protocol.method.engine == "qe":
        if first.native_step != parent["native_step"] or np.any(
            np.linalg.norm(first.positions - np.asarray(parent["positions_angstrom"]), axis=1)
            > _CHECKPOINT_POSITION_TOLERANCE
        ):
            raise ValueError("first PWscf evaluation disagrees with the verified checkpoint")
        log = _read(path / _LOG, _LIMIT)
        if (
            b"The initial density is read from file" not in log
            or b"Starting wfcs from file" not in log
        ):
            raise ValueError("PWscf did not confirm restoring charge density and wavefunctions")
    elif parent is not None:
        if protocol.ensemble == "NVT" and "PARTICLE THERMOSTAT" not in _restart_report(path / _LOG):
            raise ValueError("CP2K did not confirm restoring the particle thermostat")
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
    if protocol.method.engine == "qe" and protocol.task == "single_point":
        from .aimd_qe_mesh import mesh_evidence

        xml_issue = None
        try:
            xml = _qe_path(path, NATIVE_XML)
            raw = _read(xml, _LIMIT)
            receipt = _receipt(xml)[0]
            if receipt["sha256"] != _digest(raw):
                raise ValueError("QE XML changed during readback")
            artifacts[NATIVE_XML] = receipt
        except (OSError, ValueError) as exc:
            # The optional cross-check must not suppress the verified stdout replay.
            raw = None
            xml_issue = str(exc)
        point = mesh_evidence(protocol, last, raw, _physics_identity(protocol, mesh_series=True))
        if xml_issue:
            point["diagnostic"] = xml_issue
        summary["qe_single_point"] = point
    return summary, artifacts, last


def _restart_report(log):
    with log.open(encoding="utf-8") as handle:
        return handle.read(8192).split("DBCSR|", 1)[0]


def _restart_initial_matches(log, parent):
    # Older CP2K versions omit the restart geometry from the XYZ. Check the native
    # restore report and the initial electronic energy calculated at the staged coordinates.
    prefix = _restart_report(log)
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


def _thermostat_matches(text, protocol):
    """Check the single global thermostat in a generated CP2K MD restart."""

    def section(parent, name):
        sections = re.findall(
            rf"^[ \t]*&{name}[ \t]*\n(.*?)^[ \t]*&END[ \t]+{name}[ \t]*$",
            parent,
            re.M | re.S | re.I,
        )
        if len(sections) != 1:
            raise ValueError("missing or ambiguous thermostat section")
        return sections[0]

    def keyword(parent, key, default=None):
        matches = re.findall(rf"^[ \t]*{key}[ \t]+(.+?)\s*$", parent, re.M | re.I)
        if not matches and default is not None:
            return default
        (value,) = matches
        return value.upper()

    def numbers(line):
        values = [float(x.replace("D", "E").replace("d", "e")) for x in line.split()]
        if not values or not all(map(math.isfinite, values)):
            raise ValueError("missing or nonfinite thermostat values")
        return values

    try:
        md = section(text, "MD")
        thermostat = section(md, "THERMOSTAT")
        kind = "CSVR" if protocol.thermostat == "csvr" else "NOSE"
        if keyword(md, "ENSEMBLE") != "NVT" or keyword(thermostat, "TYPE", "NOSE") != kind:
            return False
        state = section(thermostat, kind)
        (target,) = numbers(keyword(md, "TEMPERATURE").removeprefix("[K]"))
        (tau,) = numbers(keyword(state, "TIMECON").removeprefix("[FS]"))
        if not math.isclose(target, protocol.temperature_k) or not math.isclose(
            tau, protocol.thermostat_tau_fs or 100, rel_tol=1e-6, abs_tol=1e-6
        ):
            return False
        if kind == "NOSE":
            length = int(keyword(state, "LENGTH", "3"))
            arrays = [
                numbers(section(state, key)) for key in ("COORD", "VELOCITY", "FORCE", "MASS")
            ]
            return all(len(values) == length for values in arrays) and min(arrays[-1]) > 0
        # CP2K CSVR saves one Wiener stream and one thermostat energy per region.
        # The local protocol uses exactly one global region.
        rng = section(state, "RNG_INIT").strip()
        stream = re.fullmatch(
            r"Wiener process for Thermostat\s*#\s*1\s+\d+\s+[FT]\s+[FT]\s+[FT]\s+(.+)",
            rng,
            re.I,
        )
        return (
            stream is not None
            and len(numbers(stream[1])) == 19
            and len(numbers(section(state, "THERMOSTAT_ENERGY"))) == 1
        )
    except ValueError:
        return False


def _checkpoint_sections(text: str) -> dict[str, str]:
    # Nose-Hoover chains also store COORD and VELOCITY, inside MOTION/MD.
    # Only the particle records outside MD can define the restart geometry.
    particles = re.sub(
        r"^[ \t]*&MD[ \t]*\n.*?^[ \t]*&END[ \t]+MD[ \t]*$", "", text, flags=re.M | re.S | re.I
    )
    sections: dict[str, str] = {}
    for name, body in re.findall(
        r"^[ \t]*&(VELOCITY|COORD)[ \t]*\n(.*?)^[ \t]*&END(?:[ \t]+\1)?[ \t]*$",
        particles,
        re.M | re.S | re.I,
    ):
        if name.upper() in sections:
            raise ValueError(f"duplicate CP2K checkpoint section {name}")
        sections[name.upper()] = body
    if sections.keys() != {"VELOCITY", "COORD"}:
        raise ValueError("incomplete CP2K checkpoint sections")
    return sections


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
    sections = _checkpoint_sections(text)
    thermostat_state = "not_applicable"
    if protocol.thermostat in {"csvr", "nose_hoover"}:
        if not _thermostat_matches(text, protocol):
            raise ValueError("CP2K thermostat restart fields are missing or inconsistent")
        thermostat_state = "exact"
    elif protocol.ensemble == "NVT":
        return None
    if (
        steps != [str(last.native_step)]
        or len(times) != 1
        or last.time_fs is None
        or last.scf_status != "converged"
        or "potential_ev" not in last.thermo
    ):
        return None
    time = float(times[0].replace("D", "E").replace("d", "e"))
    if not math.isclose(time, last.time_fs, abs_tol=0.001, rel_tol=0):
        return None
    symbols, coords = _checkpoint_rows(sections["COORD"])
    labels, velocity = _checkpoint_rows(sections["VELOCITY"])
    if (
        symbols != list(last.symbols)
        or coords.shape != last.positions.shape
        or velocity.shape != last.positions.shape
        or (labels and labels != symbols)
    ):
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
        thermostat_state=thermostat_state,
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


def _qe_checkpoint(path, protocol, last, status, parent):
    root, confirmed = md_xml(_qe_path(path, NATIVE_XML))
    if confirmed != status or status not in {0, 255}:
        raise ValueError("PWscf checkpoint lacks a supported native termination status")
    output = root.find("output")
    if output is None:
        raise ValueError("PWscf checkpoint lacks the output geometry")
    geometry, alat = structure(output)
    if tuple(geometry.symbols) != last.symbols or not np.allclose(
        geometry.cell, last.cell, atol=_CHECKPOINT_POSITION_TOLERANCE, rtol=0
    ):
        raise ValueError("PWscf checkpoint atom order or cell changed")
    start = parent["native_step"] if parent is not None else 0
    step = last.native_step + 1
    if step <= start or step > start + protocol.steps:
        raise ValueError("PWscf checkpoint exceeded its bounded integration segment")
    masses = np.array([protocol.method.kinds[symbol].mass_amu for symbol in last.symbols])
    data = _read(_qe_path(path, VERLET), _LIMIT)
    next_positions = verlet_geometry(
        data,
        step=step,
        dt=protocol.timestep_fs,
        last=Atoms(last.symbols, positions=last.positions, cell=last.cell),
        output=geometry,
        alat=alat,
        masses=masses,
    )
    files = _qe_checkpoint_files(path, status)
    if files[VERLET]["sha256"] != _digest(data):
        raise ValueError("PWscf Verlet history changed during verification")
    return dict(
        kind="qe_position_verlet",
        native_status=status,
        evaluated_last_native_step=last.native_step,
        native_step=step,
        time_fs=step * protocol.timestep_fs,
        positions_angstrom=next_positions.tolist(),
        velocity_state="two_native_position_verlet_levels",
        thermostat_state="unavailable" if protocol.thermostat != "none" else "not_applicable",
        files=files,
    )


def _qe_checkpoint_files(path, status):
    def pick(*names):
        for name in names:
            artifact = _qe_path(path, name)
            if artifact.exists() or artifact.is_symlink():
                return name
        raise ValueError(f"PWscf checkpoint file missing: {names[0]}")

    charge = pick(f"{SAVE}/charge-density.hdf5", f"{SAVE}/charge-density.dat")
    wave = (
        pick("scratch/aimd.wfc1")
        if status == 255
        else pick(f"{SAVE}/wfc1.hdf5", f"{SAVE}/wfc1.dat")
    )
    names = {NATIVE_XML, VERLET, charge, wave}
    names.update(name for name in _QE_WORK_FILES if _qe_path(path, name).exists())
    if status == 255 and b"Calculation stopped in scf loop" in _read(path / _LOG, _LIMIT):
        names.add(pick("scratch/aimd.restart_scf"))
    files = {}
    remaining = _QE_CHECKPOINT_BUDGET
    for name in sorted(names):
        artifact = _qe_path(path, name)
        _regular(artifact)
        receipt, _, _ = _receipt(artifact)
        size = receipt["bytes"]
        if size > min(remaining, _LIMIT) or (size == 0 and not name.endswith(".mix1")):
            raise ValueError(f"PWscf checkpoint file is empty or over budget: {name}")
        files[name] = {key: receipt[key] for key in ("bytes", "sha256")}
        remaining -= size
    return files


def _publish(path, result):
    entries = result.get("output_artifacts", {})
    for name in ("version.log", "version.err", _LOG, "stdout.err"):
        artifact = path / name
        if name not in entries and artifact.exists():
            _regular(artifact)
            if artifact.stat().st_size <= _LIMIT:
                entries[name] = _receipt(artifact)[0]
    result["output_artifacts"] = entries
    digest = _write_json(path / "receipt.json", result)
    return _qe_boundary_view(result | {"receipt_sha256": digest, "reused": False})


def _execute(
    path, request, executable, deck, artifacts, input_hash, parent, request_hash, *, qe_source_mobility=None
):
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
    if qe_source_mobility:
        base["qe_source_mobility"] = qe_source_mobility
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
    if engine == "qe":
        _child(path, "scratch", create=True)
    mapped = {}
    for name, data in artifacts.items():
        if name in _QE_RESTART_FILES:
            if name.startswith(SAVE + "/"):
                _child(path / "scratch", "aimd.save", create=True)
            _write(_qe_path(path, name), data)
        else:
            mapped[name] = path / name
            _write(mapped[name], data)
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
    qe_status = None
    checkpoint_diagnostic = None
    if engine == "qe" and protocol.task == "md" and process["exit_code"] in {0, 255}:
        try:
            xml = _qe_path(path, NATIVE_XML)
            _regular(xml)
            _, qe_status = md_xml(xml)
        except FileNotFoundError as exc:
            checkpoint_diagnostic = f"PWscf MD XML unavailable: {exc}"
        except (OSError, ValueError) as exc:
            return _publish(
                path,
                outcome
                | dict(
                    status="partial",
                    state="output_unverified",
                    diagnostic=f"PWscf MD XML could not be verified: {exc}",
                ),
            )
    # PWscf can close a complete relax log at nstep with exit 3.
    # Preserve the failed attempt, but let verified evaluations reach frame replay.
    qe_relax_exit = engine == "qe" and protocol.task == "optimization" and process["exit_code"] == 3
    if process["exit_code"] != 0 and not (process["exit_code"] == 255 and qe_status == 255):
        outcome.update(status="failed", state="failed", failure=process.get("failure_class"))
        if not qe_relax_exit:
            return _publish(path, outcome)
    try:
        inspection, inspect_request, segment = _handoff(
            path, protocol, mapped, parent, qe_status=qe_status
        )
    except (OSError, ValueError, KeyError) as exc:
        if qe_relax_exit:
            return _publish(path, outcome | dict(diagnostic=str(exc)))
        return _publish(
            path, outcome | dict(status="partial", state="output_unverified", diagnostic=str(exc))
        )
    if qe_relax_exit and (segment is None or inspection["log"]["optimization_termination"] != "step_limit"):
        return _publish(path, outcome)
    result = outcome | dict(inspection=inspection, inspect_request=inspect_request)
    if qe_status is not None:
        result["native_exit_status"] = qe_status
    if engine == "cp2k" and protocol.thermostat in {"csvr", "nose_hoover"}:
        reported = (inspection.get("log") or {}).get("thermostat_type")
        kind = "CSVR" if protocol.thermostat == "csvr" else "NOSE"
        if not thermostat_matches(kind, reported):
            return _publish(
                path,
                result
                | dict(
                    status="partial",
                    state="output_unverified",
                    diagnostic=f"CP2K requested {protocol.thermostat}, native log reported {reported}",
                ),
            )
    if segment is None:
        return _publish(
            path,
            result
            | dict(status="partial", state="output_unverified", diagnostic=checkpoint_diagnostic),
        )
    try:
        summary, output_artifacts, last_frame = _readback(path, segment, protocol, parent)
        if engine == "qe" and protocol.geometry.periodic_boundary_flags is not None:
            # Native PWscf readback uses the 3D supercell. Preserve any explicitly
            # requested physical axes for subsequent trajectory analysis only.
            segment["pbc"] = list(protocol.geometry.periodic_boundary_flags)
        if "qe_upf_paths" in segment:
            # Seal the exact readback, not a later directory snapshot. PWscf may not print MD5.
            if (
                output_artifacts[_DECK]["sha256"] != _digest(deck.encode())
                or output_artifacts[_DECK] != inspection["input_artifact"]
                or output_artifacts[_LOG]["sha256"] != inspection["log"]["whole_file_sha256"]
                or any(
                    output_artifacts[name] != inspection["mapped_artifacts"][name]
                    or output_artifacts[name]["sha256"] != _digest(artifacts[name])
                    for name in mapped
                )
            ):
                raise ValueError("PWscf inputs or output changed before sealing the handoff")
            segment["qe_expected_sha256"] = {
                role: output_artifacts[name.as_posix()]["sha256"]
                for role, name in Segment.model_validate(segment).paths().items()
            }
    except (OSError, ValueError, TrajectorySourceError) as exc:
        if qe_relax_exit:
            return _publish(path, result | dict(diagnostic=str(exc)))
        return _publish(
            path, result | dict(status="partial", state="output_unverified", diagnostic=str(exc))
        )
    if "qe_upf_paths" not in segment:
        output_artifacts |= {name: _receipt(artifact)[0] for name, artifact in mapped.items()}
    checkpoint = None
    try:
        if qe_status is not None:
            checkpoint = _qe_checkpoint(path, protocol, last_frame, qe_status, parent)
        elif engine == "cp2k":
            checkpoint = _checkpoint(path / _CHECKPOINT, protocol, last_frame)
    except (OSError, ValueError) as exc:
        checkpoint_diagnostic = str(exc)
    if checkpoint is not None and engine == "cp2k":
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
    if qe_relax_exit:
        return _publish(path, result | dict(
            ingest_segment=segment, output_artifacts=output_artifacts, parsed_trajectory=summary,
            diagnostic="PWscf relax reached the step limit. Inspect the last evaluated frame, not the "
                       "trailing trial positions. These are not converged geometry results.",
        ))
    return _publish(
        path,
        result
        | dict(
            status="partial" if qe_status == 255 else "ok",
            state="stopped" if qe_status == 255 else "finished",
            ingest_segment=segment,
            output_artifacts=output_artifacts,
            parsed_trajectory=summary,
            checkpoint=checkpoint,
            checkpoint_diagnostic=checkpoint_diagnostic,
        ),
    )


def _gap_preview(project, scan, report, read_attempt, check_path):
    from .aimd_qe_mesh import refinement_protocol

    unavailable = dict(status="unavailable", execution_performed=False)
    if "mesh_followup" not in report:
        return unavailable | dict(reason="review_gap_scan_evidence_first")
    row = report["rows"][-1]
    base = row["mesh"]
    targets = None
    if isinstance(scan.preview, QeCutoffPreview):
        mesh = base
        targets = dict(ecutwfc=scan.preview.cutoff_ry, ecutrho=scan.preview.density_cutoff_ry)
        initial = row["input_cutoffs_ry"]
        if targets.keys() != initial.keys():
            return unavailable | dict(reason="original_cutoffs_unverified")
        changed = [key for key in targets if targets[key] != initial[key]]
        if not changed:
            return unavailable | dict(reason="unchanged_cutoffs")
        results = dict(
            baseline_cutoffs_ry=initial, target_cutoffs_ry=targets, changed_cutoffs=changed,
            offsets=row["offsets"], baseline_gap_mev_per_cell=row["gap_mev_per_cell"],
            sensitivity="not_evaluated", baseline_row_1based=len(report["rows"]),
            contrast="joint" if len(changed) == 2 else changed[0] + "_only",
            comparison="Subtract the baseline gap from the new current-minus-reference gap in meV/cell. "
                       "Changing both cutoffs tests their combined effect, not either cutoff independently.",
        )
    else:
        mesh = scan.preview.mesh
        if mesh == base or any(n < old for n, old in zip(mesh, base, strict=True)):
            return unavailable | dict(reason="not_strict_mesh_refinement")
        results = {}
    for role in ("current", "reference"):
        pin = getattr(scan.pairs[-1], role)
        try:
            record = read_attempt(pin)
            if record.get("receipt_sha256") != pin.receipt_sha256 or record.get("state") != "finished":
                raise ValueError("source_attempt_changed")
            raw = _read(Path(record["attempt_path"]) / _DECK, _LIMIT)
            protocol = refinement_protocol(record, raw, scan.preview.upf_paths, _physics_identity, mesh, targets)
            prepare = Prepare(project_root=str(project), operation="prepare", protocol=protocol)
            deck, _, digest, _ = _plan(project, prepare, check_path)
        except ValidationError as exc:
            return unavailable | dict(role=role, reason=exc.errors(include_input=False)[0]["msg"])
        except (ValueError, OSError, KeyError, IndexError, StopIteration, AssertionError) as exc:
            return unavailable | dict(role=role, reason=str(exc)[:400])
        results[role] = dict(
            source=pin.model_dump(mode="json"), input_sha256=digest, input_text=deck,
            prepare_arguments=prepare.model_dump(mode="json", exclude_none=True),
        )
    return dict(
        status="prepared", execution_performed=False, mesh=mesh, upf_binding="matched_both_attempts",
        scope=("One requested cutoff pair" if targets else "One requested mesh")
              + ", not a convergence prediction. Recheck each prepare_arguments with prepare "
                "and compare input_sha256. No executable or calculation verified by this preview.",
        **results,
    )


def local_aimd_run(arguments, *, check_path, qe_source_mobility=None):
    """Prepare, start once, or observe one fixed-input attempt."""
    try:
        request = REQUEST.validate_python(arguments)
        project = Path(request.project_root).resolve(strict=True)
        if not Path(request.project_root).is_absolute() or not project.is_dir():
            raise ValueError("project_root must name an existing directory")
        if isinstance(request, (Run, Stop)):
            if arguments.get("execute") is not True:
                raise ValueError("local AIMD write operations require execute=true")
            if (
                active_execution_mode() == ExecutionMode.CONTROLLED
                or configured_execution_mode() == ExecutionMode.CONTROLLED
            ):
                raise ValueError("local AIMD execution is unavailable in controlled mode")
        if isinstance(request, Stop):
            return _stop(_attempt(project, request), request)
        if isinstance(request, Status):
            path = _attempt(project, request)
            current = _state(path, retention=True)
            if (
                current.get("state") == "finished" and current["engine"] == "qe"
                and current["task"] == "single_point"
            ):
                from .aimd_pwscf import single_point_forces
                from .aimd_qe_mesh import force_validation_frame

                try:
                    segment = Segment(format="qe_pw_output", path=path / _LOG, input_path=path / _DECK)
                    xml = (
                        _read(_qe_path(path, NATIVE_XML), _LIMIT)
                        if NATIVE_XML in current["output_artifacts"] else None
                    )
                    review = single_point_forces(segment, xml, current.get("qe_source_mobility"))
                    if review.get("atoms"):
                        try:
                            review["validation_dft"] = force_validation_frame(
                                current, review, _read(path / _DECK, _LIMIT)
                            )
                        except (ValueError, KeyError, OSError) as exc:
                            review["validation_diagnostic"] = str(exc)
                    if not _artifacts_unchanged(path, current):
                        return _state(path, retention=True)
                    current["qe_force_review"] = review
                except (OSError, ValueError, TrajectorySourceError) as exc:
                    current["qe_force_review"] = dict(status="unavailable", diagnostic=str(exc))
            if scan := request.qe_gap_scan:
                from .aimd_qe_mesh import compare_cutoff_pairs, compare_gap_scan

                def read_attempt(pin):
                    if (pin.run_id, pin.attempt) == (request.run_id, request.attempt):
                        return current
                    return _state(_attempt(project, pin))

                def read_deck(record):
                    return _read(Path(record["attempt_path"]) / _DECK, _LIMIT)

                if isinstance(scan, QeCutoffContrast):
                    current["qe_gap_scan"] = compare_cutoff_pairs(
                        scan, request, read_attempt, read_deck,
                        lambda record: _read(_qe_path(Path(record["attempt_path"]), NATIVE_XML), _LIMIT),
                    )
                else:
                    current["qe_gap_scan"] = compare_gap_scan(scan, request, read_attempt, read_deck)
                if isinstance(scan, QeGapScan) and scan.preview:
                    key = "cutoff_preview" if isinstance(scan.preview, QeCutoffPreview) else "mesh_preview"
                    current["qe_gap_scan"][key] = _gap_preview(
                        project, scan, current["qe_gap_scan"], read_attempt, check_path
                    )
            if reference := request.compare_qe_to:
                from .aimd_qe_mesh import compare_configurations, compare_meshes

                prior = _state(_attempt(project, reference))
                if reference.kind == "configuration":
                    current["qe_configuration_comparison"] = compare_configurations(
                        current, prior, reference, lambda record: _read(Path(record["attempt_path"]) / _DECK, _LIMIT)
                    )
                else:
                    current["qe_mesh_comparison"] = compare_meshes(current, prior, reference)
            return current
        payload = request.model_dump(mode="json", include={"protocol", "continuation"})
        if qe_source_mobility:
            payload["qe_source_mobility"] = qe_source_mobility
        request_hash = _digest(_json(payload))
        if isinstance(request, Run):
            path = _attempt(project, request)
            if path.exists():
                return _state(path, request.expected_input_sha256, request_hash) | {"reused": True}
        deck, artifacts, input_hash, parent = _plan(
            project, request, check_path, qe_source_mobility=qe_source_mobility
        )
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
            path, request, executable, deck, artifacts, input_hash, parent, request_hash,
            qe_source_mobility=qe_source_mobility,
        )
    except (OSError, ValueError, ValidationError) as exc:
        return {
            "status": "blocked",
            "blockers": ["local_aimd_request_blocked"],
            "diagnostic": str(exc),
        }
