"""Existing NEB observations and scientific qualification service bridge."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from functools import partial
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from chem_compute_core.monitor_snapshot import MonitorLogObservation, MonitorSnapshotReceipt
from chem_compute_core.transport_observation import (
    TransportExecutionLocation,
    TransportKind,
    TransportMissingPolicy,
    TransportObservationError,
    TransportOperation,
    TransportPathDomain,
    TransportPathObservation,
    TransportPathStatus,
    TransportReceiptStatus,
)
from chem_compute_vasp.calculation_analysis import evaluate_outcar_spectrum, read_outcar_spectrum
from chem_compute_vasp.input_validation import (
    parse_potcar_metadata_bytes as parse_potcar_metadata_bytes,
)
from chem_compute_vasp.neb_band_reader import declared_image_count, image_role
from chem_compute_vasp.neb_barrier_qualification import (
    VaspNebBarrierQualificationRequest,
    qualify_vasp_neb_barrier,
)
from chem_compute_vasp.neb_observation import (
    NEB_OBSERVATION_MAX_IMAGES,
    LocalOutcarScan,
    RuntimeFatalState,
    VaspNebImageInput,
    VaspNebObservation,
    VaspNebObservationOperation,
    VaspNebObservationRequest,
    VaspNebObservationStatus,
    VaspNebParserFile,
    parse_neb_structure_fingerprint,
    parse_vasp_neb_observation,
    scan_local_outcar,
)
from chem_mcp_shared import (
    PROJECT_ROOT,
    JsonDict,
    normalize_remote_target,
    optional_string,
    project_transport_receipt,
)
from pydantic import ValidationError

from chem_compute_core import DomainRef

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_neb_project_qualification_runtime_factory: Callable[[Path], object] | None = None


VaspNebParserLogicalName = Literal["POSCAR", "CONTCAR", "OSZICAR", "OUTCAR"]


VASP_NEB_PARSER_FILE_LIMITS: dict[VaspNebParserLogicalName, int] = {
    "POSCAR": 64 * 1024,
    "CONTCAR": 64 * 1024,
    "OSZICAR": 64 * 1024,
    "OUTCAR": 256 * 1024,
}


def _resolve_vasp_neb_parser_input(
    arguments: JsonDict,
) -> tuple[str, Path | str, str | None]:
    local_workdir = optional_string(arguments.get("workdir"))
    remote_workdir = optional_string(arguments.get("remote_workdir"))
    if (local_workdir is None) == (remote_workdir is None):
        raise ValueError("exactly one of workdir or remote_workdir is required")
    backend = optional_string(arguments.get("backend"))
    normalized_backend = backend.strip().lower() if backend else None
    if normalized_backend not in {None, "local", "remote"}:
        raise ValueError("backend must be local or remote")
    if remote_workdir is not None:
        if normalized_backend == "local":
            raise ValueError("backend=local cannot be combined with remote_workdir")
        target = optional_string(arguments.get("target"))
        if target is None:
            raise ValueError("target is required with remote_workdir")
        remote_path = PurePosixPath(remote_workdir)
        if "\\" in remote_workdir or not remote_path.is_absolute() or ".." in remote_path.parts:
            raise ValueError("remote_workdir must be an absolute POSIX path without traversal")
        return "remote", str(remote_path), normalize_remote_target(target)
    if normalized_backend == "remote":
        raise ValueError("backend=remote requires remote_workdir")
    if arguments.get("remote_root") is not None:
        raise ValueError("remote_root is only valid with remote_workdir")
    if optional_string(arguments.get("target")) is not None:
        raise ValueError("target is only valid with remote_workdir")
    assert local_workdir is not None
    return "local", Path(local_workdir).resolve(), None


def _remote_vasp_neb_snapshot(
    arguments: JsonDict, *, remote_workdir: str, target: str
) -> MonitorSnapshotReceipt:
    from servers import remote_cluster as cluster

    snapshot_arguments: JsonDict = {
        "target": target,
        "workdirs": [remote_workdir],
        "include_parser_files": True,
    }
    if arguments.get("remote_root") is not None:
        snapshot_arguments["remote_root"] = arguments["remote_root"]
    if arguments.get("fixture_stdout") is not None:
        snapshot_arguments["fixture_stdout"] = str(arguments.get("fixture_stdout") or "")
    if arguments.get("timeout_seconds") is not None:
        snapshot_arguments["timeout_seconds"] = int(arguments["timeout_seconds"])
    raw = dict(cluster.remote_vasp_monitor_snapshot(snapshot_arguments))
    # Live progress is derived from the same frames, never input to qualification.
    raw.pop("neb_progress", None)
    snapshot = MonitorSnapshotReceipt.model_validate(raw)
    if snapshot.target != target:
        raise ValueError("remote NEB snapshot target does not match requested target")
    return snapshot


def _monitor_log_to_neb_parser_file(
    log: MonitorLogObservation,
    *,
    expected_workdir: str | None,
    expected_resolved_workdir: PurePosixPath | None,
) -> VaspNebParserFile:
    if not expected_workdir:
        raise ValueError("remote NEB image observation is missing its requested workdir")
    path_observation = log.path_observation
    expected_path = str(PurePosixPath(expected_workdir) / log.logical_name)
    if path_observation.requested_path != expected_path:
        raise ValueError("remote parser-file requested path does not match its NEB image")
    exists = (
        path_observation.status == TransportPathStatus.OBSERVED and path_observation.exists is True
    )
    if exists:
        assert path_observation.resolved_path is not None
        resolved_path = PurePosixPath(path_observation.resolved_path)
        if (
            not resolved_path.is_absolute()
            or resolved_path.name != log.logical_name
            or (
                expected_resolved_workdir is not None
                and resolved_path.parent != expected_resolved_workdir
            )
        ):
            raise ValueError("remote parser-file resolved path violates its NEB image binding")
    parser_file: VaspNebParserFile = VaspNebParserFile.model_validate(
        {
            "logical_name": log.logical_name,
            "source_ref": log.source_ref,
            "requested_path": path_observation.requested_path,
            "resolved_path": path_observation.resolved_path if exists else None,
            "exists": exists,
            "full_size_bytes": path_observation.byte_size if exists else None,
            "truncated": bool(log.truncated) if exists else False,
            "text": log.tail if exists else "",
        }
    )
    return parser_file


def _resolved_remote_neb_root(
    snapshot: MonitorSnapshotReceipt,
    *,
    remote_workdir: str,
) -> PurePosixPath:
    trusted_root = _trusted_remote_vasp_workdir(snapshot, remote_workdir=remote_workdir)
    root_logs = [log for log in snapshot.logs if log.source_ref.startswith("parser_file:")]
    for log in root_logs:
        expected_path = str(PurePosixPath(remote_workdir) / log.logical_name)
        if log.path_observation.requested_path != expected_path:
            raise ValueError("remote root parser-file requested path violates the NEB root binding")
        resolved_path = log.path_observation.resolved_path
        if resolved_path is not None:
            resolved = PurePosixPath(resolved_path)
            if resolved != trusted_root / log.logical_name:
                raise ValueError(
                    "remote root parser-file resolved path violates the trusted workdir"
                )
    return trusted_root


def _trusted_remote_vasp_workdir(
    snapshot: MonitorSnapshotReceipt,
    *,
    remote_workdir: str,
) -> PurePosixPath:
    matches = [
        observation
        for observation in snapshot.transport_receipt.observations
        if observation.logical_name == "vasp_workdir"
        and observation.requested_path == remote_workdir
    ]
    if len(matches) != 1:
        raise ValueError("remote snapshot must contain one trusted workdir observation")
    observation = matches[0]
    resolved_path = observation.resolved_path
    if (
        observation.status != TransportPathStatus.OBSERVED
        or resolved_path is None
        or not PurePosixPath(resolved_path).is_absolute()
    ):
        raise ValueError("remote snapshot trusted workdir observation is not observed and absolute")
    return PurePosixPath(resolved_path)


def _resolved_remote_image_workdirs(
    snapshot: MonitorSnapshotReceipt,
    *,
    remote_workdir: str,
    resolved_root: PurePosixPath,
) -> dict[str, PurePosixPath | None]:
    resolved_workdirs: dict[str, PurePosixPath | None] = {}
    for image in snapshot.images:
        expected_workdir = str(PurePosixPath(remote_workdir) / image.image_id)
        resolved_workdir: PurePosixPath | None = None
        for log in image.logs:
            expected_path = str(PurePosixPath(expected_workdir) / log.logical_name)
            if log.path_observation.requested_path != expected_path:
                raise ValueError("remote parser-file requested path does not match its NEB image")
            resolved_path = log.path_observation.resolved_path
            if resolved_path is None:
                continue
            expected_resolved_path = resolved_root / image.image_id / log.logical_name
            if PurePosixPath(resolved_path) != expected_resolved_path:
                raise ValueError("remote parser-file resolved path violates the NEB root binding")
            resolved_workdir = expected_resolved_path.parent
        resolved_workdirs[image.image_id] = resolved_workdir
    return resolved_workdirs


def _snapshot_runtime_fatal_evidence(
    snapshot: MonitorSnapshotReceipt,
) -> tuple[tuple[str, ...], RuntimeFatalState]:
    markers = tuple(
        dict.fromkeys(
            fatal.marker
            for fatal in snapshot.fatal_markers
            if any(not source_ref.startswith("image_file:") for source_ref in fatal.source_refs)
        )
    )
    if markers:
        return markers, "observed"
    stderr_logs = tuple(
        log
        for log in snapshot.logs
        if log.logical_name == "vasp.err" and log.source_ref.startswith("log:")
    )
    if any(
        log.path_observation.status == TransportPathStatus.OBSERVED and not log.truncated
        for log in stderr_logs
    ):
        return (), "none_observed"
    return (), "unknown"


def _remote_vasp_neb_observation(
    arguments: JsonDict,
    *,
    remote_workdir: str,
    target: str,
    operation: VaspNebObservationOperation,
) -> VaspNebObservation:
    snapshot = _remote_vasp_neb_snapshot(
        arguments,
        remote_workdir=remote_workdir,
        target=target,
    )
    snapshot_fatal_markers, snapshot_fatal_status = _snapshot_runtime_fatal_evidence(snapshot)
    request_id = f"vasp-neb:{operation.value}:{snapshot.snapshot_id}"
    if not snapshot.images:
        observation_status = (
            VaspNebObservationStatus.BLOCKED
            if snapshot.transport_receipt.status == TransportReceiptStatus.BLOCKED
            else VaspNebObservationStatus.FAILED
        )
        return VaspNebObservation(
            request_id=request_id,
            operation=operation,
            source_snapshot_id=snapshot.snapshot_id,
            observed_at=snapshot.observed_at,
            target=snapshot.target,
            requested_workdir=remote_workdir,
            path_domain=TransportPathDomain.REMOTE_POSIX,
            transport_receipt=snapshot.transport_receipt,
            status=observation_status,
            images=(),
            snapshot_runtime_fatal_markers=snapshot_fatal_markers,
            snapshot_runtime_fatal_status=snapshot_fatal_status,
            parser_blockers=tuple(
                [
                    f"snapshot_{snapshot.status.value}_without_images",
                    *(
                        ("snapshot_runtime_fatal_markers_observed",)
                        if snapshot_fatal_markers
                        else ()
                    ),
                ]
            ),
        )
    resolved_root = _resolved_remote_neb_root(
        snapshot,
        remote_workdir=remote_workdir,
    )
    resolved_workdirs = _resolved_remote_image_workdirs(
        snapshot,
        remote_workdir=remote_workdir,
        resolved_root=resolved_root,
    )
    from servers.vasp_incar_profiles import _observed_monitor_log_text, _snapshot_root_parser_log

    incar = _snapshot_root_parser_log(snapshot, remote_workdir, resolved_root, "INCAR")
    blockers = []
    count = None
    if incar and incar.truncated:
        blockers.append("incar_snapshot_truncated")
    else:
        try:
            count = declared_image_count(_observed_monitor_log_text(incar))
        except ValueError as exc:
            blockers.append(str(exc))
    images = snapshot.images
    if count is not None:
        expected = [f"{i:02d}" for i in range(count + 2)]
        present = {image.image_id for image in images}
        blockers.extend("missing_neb_image:" + name for name in expected if name not in present)
        blockers.extend("unexpected_neb_image:" + name for name in sorted(present.difference(expected)))
        # Preserve the actual directory identities, including on incomplete transfers.
        valid = tuple(image for image in images if image.image_id in expected)
        if valid:
            images = valid
    image_inputs = tuple(
        VaspNebImageInput.model_validate(
            {
                "image_id": image.image_id,
                "role": (
                    image_role(image.image_id, count + 1 if count is not None else None)
                    if count is not None or blockers else image.role
                ),
                "requested_workdir": image.workdir_observation.requested_path,
                "resolved_workdir": (
                    str(resolved_workdirs[image.image_id])
                    if resolved_workdirs[image.image_id] is not None
                    else image.workdir_observation.resolved_path
                ),
                "files": tuple(
                    _monitor_log_to_neb_parser_file(
                        log,
                        expected_workdir=image.workdir_observation.requested_path,
                        expected_resolved_workdir=resolved_workdirs[image.image_id],
                    )
                    for log in image.logs
                    if log.logical_name in VASP_NEB_PARSER_FILE_LIMITS
                ),
            }
        )
        for image in images
    )
    request = VaspNebObservationRequest(
        request_id=request_id,
        operation=operation,
        source_snapshot_id=snapshot.snapshot_id,
        observed_at=snapshot.observed_at,
        target=snapshot.target,
        requested_workdir=remote_workdir,
        path_domain=TransportPathDomain.REMOTE_POSIX,
        transport_receipt=snapshot.transport_receipt,
        images=image_inputs,
        snapshot_runtime_fatal_markers=snapshot_fatal_markers,
        snapshot_runtime_fatal_status=snapshot_fatal_status,
    )
    return _indexed_observation(request, blockers)


def _indexed_observation(
    request: VaspNebObservationRequest, path_blockers: Iterable[str] = (),
    *, local_scans: dict[str, LocalOutcarScan] | None = None,
) -> VaspNebObservation:
    """Check holes visible even without an INCAR, keeping individual image results."""
    observation = parse_vasp_neb_observation(request, local_scans=local_scans)
    blockers = list(path_blockers)
    indices = [int(image.image_id) for image in observation.images]
    if indices:
        if max(indices) >= NEB_OBSERVATION_MAX_IMAGES or len(indices) != len(set(indices)):
            blockers.append("neb_image_indices_invalid")
        else:
            blockers.extend(f"missing_neb_image:{i:02d}" for i in range(max(indices)) if i not in indices)
        if not any(image.role == "internal" for image in observation.images):
            blockers.append("neb_internal_image_required")
    if blockers:
        observation = observation.model_copy(update={
            "status": VaspNebObservationStatus.PARTIAL if indices else observation.status,
            "parser_blockers": tuple(dict.fromkeys((*observation.parser_blockers, *blockers))),
        })
    return observation


def _local_neb_parser_file(
    path: Path, logical_name: VaspNebParserLogicalName, *,
    scans: dict[str, LocalOutcarScan] | None = None, scan_budget: int = 0,
    review_endpoint: bool = False,
) -> tuple[VaspNebParserFile, TransportPathObservation]:
    requested_path = str(path)
    if path.is_symlink():
        parser_file = VaspNebParserFile(
            logical_name=logical_name,
            source_ref=f"local_file:{requested_path}",
            requested_path=requested_path,
            exists=False,
        )
        observation = TransportPathObservation(
            logical_name=logical_name,
            path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
            requested_path=requested_path,
            resolved_path=None,
            missing_policy=TransportMissingPolicy.REPORT,
            status=TransportPathStatus.FAILED,
            exists=None,
            error=TransportObservationError(
                failure_class="local_vasp_parser_file_symlink_rejected",
                message="local VASP parser files must not be symbolic links",
                retryable=False,
            ),
        )
        return parser_file, observation
    if not path.is_file():
        parser_file = VaspNebParserFile(
            logical_name=logical_name,
            source_ref=f"local_file:{requested_path}",
            requested_path=requested_path,
            exists=False,
        )
        observation = TransportPathObservation(
            logical_name=logical_name,
            path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
            requested_path=requested_path,
            resolved_path=None,
            missing_policy=TransportMissingPolicy.REPORT,
            status=TransportPathStatus.MISSING,
            exists=False,
        )
        return parser_file, observation
    full_size = path.stat().st_size
    limit = VASP_NEB_PARSER_FILE_LIMITS[logical_name]
    stream = logical_name == "OUTCAR" and scans is not None and limit < full_size <= scan_budget
    raw = None
    if not stream:
        with path.open("rb") as handle:
            if full_size > limit:
                handle.seek(full_size - limit)
            raw = handle.read(limit)
    text = (raw or b"").decode("utf-8", errors="ignore")
    if logical_name == "OUTCAR" and scans is not None and (stream or full_size <= limit):
        text, scan = scan_local_outcar(path, full_size, limit, contents=raw, review_endpoint=review_endpoint)
        if scan is not None:
            scans[path.parent.name] = scan
    observed_size = len(text.encode("utf-8"))
    parser_file = VaspNebParserFile(
        logical_name=logical_name,
        source_ref=f"local_file:{requested_path}",
        requested_path=requested_path,
        resolved_path=str(path.resolve()),
        exists=True,
        full_size_bytes=full_size,
        truncated=full_size > observed_size,
        text=text,
    )
    observation = TransportPathObservation(
        logical_name=logical_name,
        path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
        requested_path=requested_path,
        resolved_path=str(path.resolve()),
        missing_policy=TransportMissingPolicy.REPORT,
        status=TransportPathStatus.OBSERVED,
        exists=True,
        byte_size=full_size,
    )
    return parser_file, observation


def _local_vasp_stderr_evidence(
    path: Path,
) -> tuple[tuple[str, ...], RuntimeFatalState, TransportPathObservation]:
    from servers.vasp_campaign_snapshot import summarize_vasp_stderr_text

    requested_path = str(path)
    if path.is_symlink():
        return (
            (),
            "unknown",
            TransportPathObservation(
                logical_name="vasp.err",
                path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
                requested_path=requested_path,
                resolved_path=None,
                missing_policy=TransportMissingPolicy.REPORT,
                status=TransportPathStatus.FAILED,
                exists=None,
                error=TransportObservationError(
                    failure_class="local_vasp_stderr_symlink_rejected",
                    message="local VASP stderr must not be a symbolic link",
                    retryable=False,
                ),
            ),
        )
    if not path.is_file():
        return (
            (),
            "unknown",
            TransportPathObservation(
                logical_name="vasp.err",
                path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
                requested_path=requested_path,
                resolved_path=None,
                missing_policy=TransportMissingPolicy.REPORT,
                status=TransportPathStatus.MISSING,
                exists=False,
            ),
        )
    full_size = path.stat().st_size
    limit = 64 * 1024
    with path.open("rb") as handle:
        if full_size > limit:
            handle.seek(full_size - limit)
        raw = handle.read(limit)
    text = raw.decode("utf-8", errors="ignore")
    markers = tuple(str(marker) for marker in summarize_vasp_stderr_text(text)["markers"])
    status: RuntimeFatalState = (
        "observed" if markers else "unknown" if full_size > len(raw) else "none_observed"
    )
    return (
        markers,
        status,
        TransportPathObservation(
            logical_name="vasp.err",
            path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
            requested_path=requested_path,
            resolved_path=str(path.resolve()),
            missing_policy=TransportMissingPolicy.REPORT,
            status=TransportPathStatus.OBSERVED,
            exists=True,
            byte_size=full_size,
        ),
    )


def _local_vasp_neb_observation(
    workdir: Path, *, operation: VaspNebObservationOperation
) -> VaspNebObservation:
    from chem_compute_vasp.neb_image_review import image_sequence

    observed_at = datetime.now(UTC)
    path_blockers = []
    declared = None
    final_index = None
    incar_path = workdir / "INCAR"
    if incar_path.is_symlink():
        path_blockers.append("neb_incar_symlink_rejected")
    elif incar_path.is_file():
        with incar_path.open("rb") as stream:
            raw_incar = stream.read(65_537)
        if len(raw_incar) > 65_536:
            path_blockers.append("neb_incar_read_limit_exceeded")
        else:
            try:
                declared = declared_image_count(raw_incar.decode("utf-8", errors="replace"))
            except ValueError as exc:
                path_blockers.append(str(exc))
    image_dirs = (
        sorted(
            (child for child in workdir.iterdir()
             if child.is_dir() and not child.is_symlink() and re.fullmatch(r"[0-9]{1,3}", child.name)),
            key=lambda child: int(child.name),
        )
        if workdir.is_dir()
        else []
    )
    if declared is not None:
        try:
            indexed, missing, unexpected = image_sequence(workdir, str(declared))
            final_index = declared + 1
            image_dirs = list(indexed.values())
            path_blockers.extend(f"missing_neb_image:{index:02d}" for index in missing)
            path_blockers.extend("unexpected_neb_image:" + name for name in unexpected)
        except (OSError, ValueError) as exc:
            path_blockers.append(str(exc))
    if len(image_dirs) > NEB_OBSERVATION_MAX_IMAGES:
        raise ValueError(f"NEB parser supports at most {NEB_OBSERVATION_MAX_IMAGES} numeric image directories")
    path_observations: list[TransportPathObservation] = [
        TransportPathObservation(
            logical_name="neb_workdir",
            path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
            requested_path=str(workdir),
            resolved_path=str(workdir) if workdir.is_dir() else None,
            missing_policy=TransportMissingPolicy.REQUIRED,
            status=(
                TransportPathStatus.OBSERVED if workdir.is_dir() else TransportPathStatus.MISSING
            ),
            exists=workdir.is_dir(),
        )
    ]
    snapshot_fatal_markers, snapshot_fatal_status, stderr_observation = _local_vasp_stderr_evidence(
        workdir / "vasp.err"
    )
    path_observations.append(stderr_observation)
    image_inputs: list[VaspNebImageInput] = []
    scans: dict[str, LocalOutcarScan] = {}
    scan_budget = 128_000_000  # additional streaming budget for the entire local band
    if declared is None and not path_blockers and image_dirs:
        final_index = int(image_dirs[-1].name)
    for image_dir in image_dirs:
        path_observations.append(
            TransportPathObservation(
                logical_name="image_workdir",
                path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
                requested_path=str(image_dir),
                resolved_path=str(image_dir.resolve()),
                missing_policy=TransportMissingPolicy.REQUIRED,
                status=TransportPathStatus.OBSERVED,
                exists=True,
            )
        )
        files: list[VaspNebParserFile] = []
        for logical_name in VASP_NEB_PARSER_FILE_LIMITS:
            parser_file, path_observation = _local_neb_parser_file(
                image_dir / logical_name,
                logical_name,
                scans=scans, scan_budget=scan_budget,
                review_endpoint=(operation == VaspNebObservationOperation.PARSE
                                 and image_role(image_dir.name, final_index) != "internal"),
            )
            if (logical_name == "OUTCAR" and image_dir.name in scans
                    and (parser_file.full_size_bytes or 0) > VASP_NEB_PARSER_FILE_LIMITS[logical_name]):
                scan_budget -= parser_file.full_size_bytes or 0
            files.append(parser_file)
            path_observations.append(path_observation)
        image_inputs.append(
            VaspNebImageInput.model_validate(
                {
                    "image_id": image_dir.name,
                    "role": image_role(image_dir.name, final_index),
                    "requested_workdir": str(image_dir),
                    "resolved_workdir": str(image_dir.resolve()),
                    "files": tuple(files),
                }
            )
        )
    receipt_status = (
        TransportReceiptStatus.COMPLETED
        if workdir.is_dir() and image_inputs
        else TransportReceiptStatus.FAILED
    )
    receipt = project_transport_receipt(
        {},
        operation=TransportOperation.PARSER_INPUT,
        execution_location=TransportExecutionLocation.LOCAL_PROCESS,
        transport=TransportKind.LOCAL_FILESYSTEM,
        target=None,
        client_workdir=str(PROJECT_ROOT),
        observations=tuple(path_observations),
        observed_at=observed_at,
        receipt_status=receipt_status,
        limitations=("bounded_local_neb_parser_files",),
    )["transport_receipt"]
    request = VaspNebObservationRequest(
        request_id=f"vasp-neb:{operation.value}:local:{observed_at.isoformat()}",
        operation=operation,
        source_snapshot_id=f"local-neb-snapshot:{observed_at.isoformat()}",
        observed_at=observed_at,
        target=None,
        requested_workdir=str(workdir),
        path_domain=TransportPathDomain.LOCAL_FILESYSTEM,
        transport_receipt=receipt,
        images=tuple(image_inputs),
        snapshot_runtime_fatal_markers=snapshot_fatal_markers,
        snapshot_runtime_fatal_status=snapshot_fatal_status,
    )
    return _indexed_observation(request, path_blockers, local_scans=scans)


def vasp_parse_neb(arguments: JsonDict) -> JsonDict:
    location, workdir, target = _resolve_vasp_neb_parser_input(arguments)
    if location == "remote":
        assert isinstance(workdir, str) and target is not None
        return _remote_vasp_neb_observation(
            arguments,
            remote_workdir=workdir,
            target=target,
            operation=VaspNebObservationOperation.PARSE,
        ).model_dump(mode="json")
    assert isinstance(workdir, Path)
    observation = _local_vasp_neb_observation(
        workdir,
        operation=VaspNebObservationOperation.PARSE,
    )
    return observation.model_dump(mode="json")


def vasp_neb_check(arguments: JsonDict) -> JsonDict:
    location, workdir, target = _resolve_vasp_neb_parser_input(arguments)
    if location == "remote":
        assert isinstance(workdir, str) and target is not None
        return _remote_vasp_neb_observation(
            arguments,
            remote_workdir=workdir,
            target=target,
            operation=VaspNebObservationOperation.CHECK,
        ).model_dump(mode="json")
    assert isinstance(workdir, Path)
    observation = _local_vasp_neb_observation(
        workdir,
        operation=VaspNebObservationOperation.CHECK,
    )
    return observation.model_dump(mode="json")


def vasp_neb_qualify_barrier(arguments: JsonDict) -> JsonDict:
    request = VaspNebBarrierQualificationRequest.model_validate(arguments["request"])
    result = qualify_vasp_neb_barrier(request).model_dump(mode="json")
    if settings := arguments.get("prepare_ts_frequency"):
        try:
            result["ts_frequency_input"] = prepare_neb_ts_frequency(request, result, settings)
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            result["ts_frequency_input"] = {"status": "unavailable", "reason": str(exc)}
    if corrections := arguments.get("harmonic_correction"):
        try:
            result["harmonic_barriers"] = _neb_harmonic_barriers(result, corrections)
            if result["harmonic_barriers"]["status"] != "review":
                return result
            if "frequency_structures" in corrections:
                failures = _bind_frequency_structures(request, result, corrections["frequency_structures"])
                if failures:
                    result["harmonic_barriers"] = _frequency_artifact_recovery(result["harmonic_barriers"], failures)
                    return result
            if "frequency_input_sha256" in corrections:
                failures = _check_frequency_inputs(result["harmonic_barriers"], corrections["frequency_input_sha256"])
                if failures:
                    result["harmonic_barriers"] = _frequency_artifact_recovery(result["harmonic_barriers"], failures)
                    return result
            if "fixed_cell_enthalpy" in corrections:
                _bind_neb_enthalpy(result, corrections)
            if "direction" in corrections:
                try:
                    result["harmonic_barriers"]["direction"] = _direction(request, result, corrections)
                except (ValueError, KeyError, IndexError, OSError, StopIteration, RuntimeError) as exc:
                    result["harmonic_barriers"]["direction"] = {"status":"blocked","reason":str(exc)}
            if "endpoint_comparison" in corrections:
                result["endpoint_comparison"] = _compare_endpoints(
                    request, result, corrections["endpoint_comparison"]
                )
        except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
            result["harmonic_barriers"] = {"status": "unavailable", "reason": str(exc)}
    return result


def _bind_frequency_structures(request, result, locations):
    from io import StringIO

    from ase.io.vasp import read_vasp
    from chem_compute_vasp.force_metrics import check_hessian_subspace, poscar_mask_text

    peak = next(image for image in request.observation.images if image.image_id == result["transition_image_id"])
    candidates = {"initial": request.observation.images[0], "transition": peak,
                  "final": request.observation.images[-1]}
    harmonic = result["harmonic_barriers"]
    failures = {}
    for state, image in candidates.items():
        raw_path = locations.get(state)
        path = Path(raw_path) if raw_path else Path("<missing-frequency-geometry>")
        try:
            if path.is_symlink() or image.structure is None:
                raise OSError("missing frequency geometry")
            raw = path.read_bytes()
            fingerprint = parse_neb_structure_fingerprint(raw.decode("utf-8"), source_file=image.structure.source_file)
            if fingerprint != image.structure:
                raise ValueError("frequency_geometry_mismatch")
            # A detached copy may confirm, but never override, the collected input.
            collected = Path(harmonic["states"][state]["outcar"]).with_name("POSCAR")
            if collected != path and (collected.exists() or collected.is_symlink()):
                path = collected
                if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
                    raise ValueError("frequency_collected_poscar_conflict")
            text = raw.decode("utf-8")
            mask = poscar_mask_text(text, project_lattice=True)
            if any(not all(row) for row in mask):
                from servers.vasp_family_checks import parse_incar

                tags = parse_incar(Path(harmonic["states"][state]["outcar"]).with_name("INCAR"))
                check_hessian_subspace(mask, read_vasp(StringIO(text)).cell, tags.get("IBRION"))
        except (OSError, ValueError) as exc:
            reason = "frequency_geometry_missing" if isinstance(exc, OSError) else "frequency_geometry_mismatch"
            if str(exc) in {"frequency_collected_poscar_conflict", "cartesian_hessian_differs_from_relaxation_subspace",
                            "selective_displacements_require_ibrion5"}:
                reason = str(exc)
            failures[state] = [{"reason": reason + ":" + state, "path": str(path), "artifact": "POSCAR"}]
        else:
            harmonic["states"][state]["frequency_poscar_sha256"] = hashlib.sha256(raw).hexdigest()
    if not failures:
        harmonic["state_frequency_binding"] = "observed_frequency_poscar"
    return failures


def _check_frequency_inputs(harmonic, expected):
    if harmonic["state_frequency_binding"] != "observed_frequency_poscar":
        raise ValueError("frequency_inputs_require_bound_geometry")
    failures = {}
    for role, state in harmonic["states"].items():
        declared = expected.get(role)
        if not isinstance(declared, dict):
            failures[role] = [{
                "reason": f"frequency_input_expectation_missing:{role}",
                "artifact": "INCAR/KPOINTS/POTCAR",
            }]
            continue
        missing_digests = {"INCAR", "KPOINTS", "POTCAR"} - declared.keys()
        if missing_digests:
            failures[role] = [{
                "reason": f"frequency_input_expectation_missing:{role}:{name}",
                "artifact": name,
            } for name in sorted(missing_digests)]
        for name, digest in {**declared, "POSCAR": state["frequency_poscar_sha256"]}.items():
            path = Path(state["outcar"]).with_name(name)
            try:
                if path.is_symlink() or not path.is_file():
                    raise OSError("missing frequency input")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError("frequency_input_mismatch")
            except (OSError, ValueError) as exc:
                reason = "frequency_input_missing" if isinstance(exc, OSError) else "frequency_input_mismatch"
                failures.setdefault(role, []).append({"reason": f"{reason}:{role}:{name}",
                                                      "path": str(path), "artifact": name,
                                                      "expected_sha256": digest})
    if not failures:
        harmonic["frequency_input_binding"] = "collected_files_match_declared_sha256"
    return failures


def _frequency_artifact_recovery(harmonic, failures):
    return {
        "status": "unavailable", "reason": next(iter(failures.values()))[0]["reason"],
        "ready_frequency_states": [role for role in harmonic["states"] if role not in failures],
        "retry_frequency_artifacts": failures,
        **({"frequency_replay": harmonic["frequency_replay"]} if "frequency_replay" in harmonic else {}),
    }


def _frequency_replay(
    path: Path, reuse: bool | None, identity: str | list[object], compute: Callable[[], JsonDict],
) -> tuple[JsonDict, bool, int]:
    from importlib.metadata import version

    from chem_compute_vasp.modeling.specialized import replay_observation

    from chem_compute_vasp import calculation_analysis, neb_image_review, text_output

    cache = None
    if reuse and (root := os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")):
        folder = Path(root) / "vasp-neb-frequency"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not folder.is_symlink():
                digest = hashlib.sha256()
                for module in (calculation_analysis, neb_image_review, text_output):
                    if not module.__file__:
                        raise OSError("frequency_cache_source_unavailable")
                    digest.update(Path(module.__file__).read_bytes())
                digest.update(version("scipy").encode())
                cache = folder, digest.hexdigest()
        except OSError:
            pass
    stamps, devices = {}, {}
    for file in (path, path.with_name("POSCAR")):
        try:
            stat = file.stat()
        except FileNotFoundError:
            if file == path:
                raise
            continue
        stamps[file.name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        devices[file.name] = stat.st_dev
    data, reused = replay_observation(path.parent, [str(path), identity, devices, stamps], cache, stamps, compute)
    if path.name != "POSCAR" and "POSCAR" not in stamps and path.with_name("POSCAR").exists():
        raise ValueError("frequency_poscar_appeared_during_review")
    return data, reused, 0 if reused else stamps[path.name][1]


def _transition_mode(
    path: Path, count: int, expected: str, reuse: bool | None,
) -> tuple[NDArray[np.float64], dict[str, bool | int]]:
    import numpy as np
    from chem_compute_vasp.neb_image_review import read_imaginary_mode

    observed, reused, bytes_read = _frequency_replay(
        path, reuse, ["mode_vector", count, expected],
        lambda: {"vector": read_imaginary_mode(path, count, expected_sha256=expected).tolist()},
    )
    return np.asarray(observed["vector"], dtype=float), {"reused": reused, "outcar_bytes_read": bytes_read}


def _direction(request, result, corrections):
    from io import StringIO

    import numpy as np
    from ase.geometry import find_mic
    from ase.io.vasp import read_vasp
    from chem_compute_vasp.force_metrics import poscar_mask_text
    from chem_compute_vasp.neb_image_review import assert_periodic_atom_mapping

    spec = corrections["direction"]
    geometries = []
    masks = []
    image_bindings = []
    retry = {}
    image_ids = [image.image_id for image in request.observation.images]
    if len(spec["image_structures"]) != len(image_ids):
        return {"status": "blocked", "reason": "direction_requires_one_geometry_per_image",
                "expected_image_ids": image_ids}
    for image, name in zip(request.observation.images, spec["image_structures"], strict=True):
        path = Path(name)
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("direction_geometry_missing_or_invalid")
            text = path.read_text()
        except (OSError, ValueError) as exc:
            retry[image.image_id] = {"geometry": name, "reason": str(exc)}
            continue
        if image.structure is None or parse_neb_structure_fingerprint(
            text, source_file=image.structure.source_file
        ) != image.structure:
            retry[image.image_id] = {"geometry": name, "reason": "direction_structure_mismatch"}
            continue
        atoms = read_vasp(StringIO(text))
        masks.append(poscar_mask_text(text, project_lattice=True))
        if masks[-1] != masks[0]:
            raise ValueError("direction_fixed_dof_mismatch")
        if geometries and (not np.array_equal(geometries[0].numbers, atoms.numbers)
                           or not np.allclose(geometries[0].cell, atoms.cell, rtol=0, atol=1e-6)):
            raise ValueError("direction_cell_or_species_mismatch")
        geometries.append(atoms)
        image_bindings.append({"image_id": image.image_id,
                               "structure_representation_sha256": image.structure.structure_representation_sha256})
    if retry:
        first = next(iter(retry))
        return {"status": "blocked", "reason": retry[first]["reason"] + ":" + first,
                "retry_images": retry, "expected_image_ids": image_ids}
    for left, right in pairwise(geometries):
        assert_periodic_atom_mapping(left.positions, right.positions, left.cell, left.numbers)
    peak = [im.image_id for im in request.observation.images].index(result["transition_image_id"])
    ts = geometries[peak]
    path = Path(corrections["transition_outcar"]).resolve()
    harmonic = result["harmonic_barriers"]
    expected = harmonic["states"]["transition"]["outcar_sha256"]
    values, mode_replay = _transition_mode(path, len(ts), expected, corrections.get("reuse_frequency_observations"))
    if "frequency_replay" in harmonic:
        harmonic["frequency_replay"]["transition_mode"] = mode_replay
    if (values.shape != (len(ts),6) or not np.isfinite(values).all()
            or max(find_mic(values[:,:3]-ts.positions, ts.cell)[1]) > 1e-4):
        raise ValueError("mode_position_mismatch")
    mode = values[:,3:]
    fixed = ~np.asarray(masks[0])
    if np.any(np.abs(ts.cell.scaled_positions(mode)[fixed]) > 1e-7):
        raise ValueError("imaginary_mode_moves_fixed_dof")
    for atoms in geometries:
        change = (atoms.get_scaled_positions()-ts.get_scaled_positions())[fixed]
        if np.any(abs(change-np.rint(change)) > 1e-7):
            raise ValueError("path_moves_fixed_dof")
    if not 0 < np.linalg.norm(mode) < math.inf:
        raise ValueError("invalid_mode_norm")
    mode /= np.linalg.norm(mode)
    projections = []
    for sign in (-1,1):
        delta = sign*find_mic(geometries[peak+sign].positions-ts.positions, ts.cell)[0]
        length = np.linalg.norm(delta)
        if not 0 < length < math.inf:
            raise ValueError("degenerate_neighbor")
        projections.append(float(np.sum(delta*mode)/length))
    if projections[0]*projections[1] <= 0 or min(map(abs,projections)) < spec["min_overlap"]:
        raise ValueError("imaginary_mode_does_not_connect_neighbors")
    step = mode * math.copysign(spec["displacement_angstrom"], projections[1])
    report = dict(status="review", signed_projections=projections, forward_displacement_angstrom=step.tolist(),
                  reverse_displacement_angstrom=(-step).tolist(), downhill_relaxations_verified=False,
                  image_bindings=image_bindings, transition_image_id=result["transition_image_id"])
    if "downhill" in spec:
        # Downhill evidence uses TOTEN even when the path backend uses E0.
        energies = [image.final_energy_ev for image in request.observation.images]
        if any(value is None for value in energies):
            raise ValueError("downhill_toten_reference_missing")
        _downhill(report, spec["downhill"], geometries, peak, masks[0], energies)
    return report


def _parse_relaxation(out, ts, check_frame):
    import numpy as np
    from chem_compute_core.log_stream import scan_text_log
    from chem_compute_vasp.calculation_analysis import collect_outcar_method
    from chem_compute_vasp.neb_image_review import assert_periodic_atom_mapping
    from chem_compute_vasp.text_output import ElectronicCycleTracker, outcar_collector

    collect_summary, snapshot = outcar_collector(out.parent / "POSCAR", history_limit=1)
    atom_count = len(ts)
    rows = []
    lattice_rows = None
    lattice_count = 0
    start = last = values = None
    initial = energy = None
    cycles = frames = 0
    reading_force = converged = terminated = False
    effective_settings = {}

    def finish_frame():
        nonlocal start, last, values, initial, frames
        if len(rows) != atom_count:
            raise ValueError("incomplete_force_table")
        if energy is None:
            raise ValueError("invalid_frame_energy")
        values = np.asarray(rows)
        xyz = values[:, :3]
        check_frame(xyz, xyz)
        if last is None:
            start, initial = xyz.tolist(), energy
        else:
            assert_periodic_atom_mapping(last, xyz, ts.cell, ts.numbers)
        last = xyz
        frames += 1

    def consume(text):
        nonlocal cycles, rows, reading_force, energy, converged, terminated
        nonlocal lattice_rows, lattice_count
        collect_summary(text)
        lines = text.splitlines()
        collect_outcar_method(lines, effective_settings)
        for line in lines:
            if re.match(r"^\s*vasp\.\d", line, re.I) and (cycles or rows):
                raise ValueError("changed_or_concatenated_outcar")
            if lattice_rows is not None:
                tokens = line.split()[:3]
                if len(tokens) != 3:
                    raise ValueError("downhill_executed_cell_incomplete")
                lattice_rows.append([float(token) for token in tokens])
                if len(lattice_rows) == 3:
                    if not np.allclose(lattice_rows, ts.cell, rtol=0, atol=2e-5):
                        raise ValueError("downhill_executed_cell_mismatch")
                    lattice_rows = None
                    lattice_count += 1
                continue
            if "direct lattice vectors" in line.lower() and "reciprocal lattice vectors" in line.lower():
                lattice_rows = []
                continue
            if (iteration := ElectronicCycleTracker.ITERATION.search(line)) and int(iteration[2]) == 1:
                if int(iteration[1]) != cycles + 1:
                    raise ValueError("nonconsecutive_ionic_iterations")
                if cycles:
                    finish_frame()
                cycles += 1
                rows = []
                energy = None
                reading_force = converged = terminated = False
            if re.search(r"POSITION\s+TOTAL-FORCE", line):
                if not cycles or reading_force or rows:
                    raise ValueError("ambiguous_force_table")
                reading_force = True
                continue
            if reading_force:
                if not rows and line.strip() and set(line.strip()) == {"-"}:
                    continue
                tokens = line.split()
                if len(tokens) == 6:
                    row = [float(value) for value in tokens]
                    if not np.isfinite(row).all():
                        raise ValueError("incomplete_force_table")
                    rows.append(row)
                    if len(rows) > atom_count:
                        raise ValueError("incomplete_force_table")
                    continue
                reading_force = False
                if len(rows) != atom_count:
                    raise ValueError("incomplete_force_table")
            if rows and (match := re.search(r"free\s+energy\s+TOTEN\s*=\s*(\S+)", line)):
                if len(rows) != atom_count or energy is not None or not math.isfinite(float(match[1])):
                    raise ValueError("invalid_frame_energy")
                energy = float(match[1])
            if energy is not None and "reached required accuracy" in line.lower():
                converged = True
            if energy is not None and re.search(
                r"general timing and accounting informations|voluntary context switches", line, re.I
            ):
                terminated = True

    source = scan_text_log(out, consume)
    summary = snapshot()
    if lattice_rows is not None:
        raise ValueError("downhill_executed_cell_incomplete")
    if not source["source_unchanged"] or summary["run_header_count"] > 1:
        raise ValueError("changed_or_concatenated_outcar")
    if (not terminated or source["truncated"] or summary["error_markers"]
            or not summary["electronic_cycles"]["all_cycles_converged"]):
        raise ValueError("incomplete_relaxation")
    if not cycles:
        raise ValueError("missing_ionic_frame")
    finish_frame()
    return dict(start=start, end=last.tolist(), initial=initial, final=energy,
                forces=values[:, 3:].tolist(), frames=frames, converged=converged,
                effective_settings=effective_settings, observed_lattice_count=lattice_count,
                outcar_sha256=source["source_sha256"],
                outcar_size_bytes=source["consumed_bytes"])


def _downhill(report, spec, images, peak, mask, energies):
    import os

    import numpy as np
    from ase.geometry import find_mic
    from ase.io.vasp import read_vasp
    from chem_compute_vasp.calculation_analysis import incar_values, outcar_method_setting_matches
    from chem_compute_vasp.force_metrics import max_mobile_force, poscar_free_mask
    from chem_compute_vasp.modeling.specialized import replay_observation

    cache = None
    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if spec.get("reuse_observations") and root:
        folder = Path(root)/"neb-relaxations"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not folder.is_symlink():
                cache = folder, "downhill-v7"
        except OSError:
            pass

    ts = images[peak]
    tol = spec["distance_tolerance_angstrom"]
    etol = spec["energy_tolerance_ev"]
    fixed = ~np.asarray(mask)
    seen = set()
    seen_logs = set()
    signature = None

    def distance(a, b):
        return float(max(find_mic(a-b, ts.cell)[1]))

    def check_frame(coords, reference):
        if not np.isfinite(coords).all() or distance(coords, reference) > tol:
            raise ValueError("geometry_or_index_mismatch")
        delta = ts.cell.scaled_positions(coords-ts.positions)[fixed]
        if np.any(abs(delta-np.rint(delta)) > 1e-7):
            raise ValueError("fixed_coordinate_moved")

    if distance(images[0].positions, images[-1].positions) <= 2*tol:
        raise ValueError("endpoints_indistinguishable_within_tolerance")
    results = {}
    for side, endpoint in (("forward",-1),("reverse",0)):
        rows = []
        results[side] = dict(segments=rows, status="blocked")
        step = np.asarray(report[side+"_displacement_angstrom"])
        previous = ts.positions+step
        previous_energy = None
        try:
            if distance(previous, ts.positions) <= tol:
                raise ValueError("perturbation_below_geometry_resolution")
            for index, name in enumerate(spec[side]):
                directory = Path(name).resolve()
                if directory in seen:
                    raise ValueError("repeated_relaxation_directory")
                seen.add(directory)
                tags = incar_values((directory/"INCAR").read_text())
                if tags.get("IBRION") not in ("1","2","3") or int(tags.get("NSW","0")) <= 0:
                    raise ValueError("ionic_relaxation_required")
                if tags.get("ISIF", "2") not in {"0", "1", "2"}:
                    raise ValueError("downhill_requires_fixed_cell")
                if tags.get("ICHARG", "2") not in {"0", "1", "2"}:
                    raise ValueError("downhill_requires_self_consistent_charge")
                threshold = -float(tags.get("EDIFFG","0"))
                if not 0 < threshold < math.inf:
                    raise ValueError("negative_force_threshold_required")
                method = {k:v for k,v in tags.items() if k not in {"SYSTEM","NSW","ISTART","ICHARG"}}
                current = (method, *(hashlib.sha256((directory/k).read_bytes()).hexdigest()
                                     for k in ("POTCAR","KPOINTS")))
                if signature is not None and signature != current:
                    raise ValueError("relaxation_method_mismatch")
                signature = current
                for file in ("POSCAR","CONTCAR"):
                    atoms = read_vasp(directory/file)
                    if (not np.array_equal(atoms.numbers, ts.numbers)
                            or not np.allclose(atoms.cell, ts.cell, rtol=0, atol=1e-6)
                            or poscar_free_mask(directory/file, project_lattice=True) != mask):
                        raise ValueError("cell_species_or_mask_mismatch")
                    if file == "POSCAR":
                        check_frame(atoms.positions, previous)
                out = directory/"OUTCAR"
                if out.is_symlink() or not out.is_file():
                    raise ValueError("missing_or_invalid:OUTCAR")
                stat = out.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity in seen_logs:
                    raise ValueError("repeated_relaxation_outcar")
                seen_logs.add(identity)
                stamps = {"OUTCAR": (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)}
                key = [str(out), stat.st_dev, stamps, ts.numbers.tolist(),
                       ts.positions.tolist(), ts.cell.array.tolist(), mask]
                data, reused = replay_observation(
                    directory, key, cache, stamps,
                    partial(_parse_relaxation, out, ts, check_frame))
                for tag, actual in data["effective_settings"].items():
                    expected = tags.get(tag, "2" if tag == "ISIF" else None)
                    if tag == "ICHARG" and int(actual) not in {0, 1, 2}:
                        raise ValueError("downhill_requires_self_consistent_charge")
                    if expected is not None and not outcar_method_setting_matches(tag, expected, actual):
                        raise ValueError("downhill_executed_setting_mismatch:" + tag)
                check_frame(np.asarray(data["start"]), previous)
                check_frame(np.asarray(data["end"]), atoms.positions)
                if index and abs(data["initial"]-previous_energy) > etol:
                    raise ValueError("restart_energy_mismatch")
                if not index and data["initial"] > energies[peak]+etol:
                    raise ValueError("initial_energy_above_saddle")
                energy = data["final"]
                previous, previous_energy = atoms.positions, energy
                force = max_mobile_force(data["forces"], mask, ts.cell)
                rows.append(dict(outcar_sha256=data["outcar_sha256"], frames=data["frames"], reused=reused,
                                 outcar_bytes_read=0 if reused else data["outcar_size_bytes"],
                                 observed_lattice_count=data["observed_lattice_count"],
                                 initial_toten_ev=data["initial"], final_toten_ev=energy,
                                 effective_settings=data["effective_settings"], max_force_ev_ang=force,
                                 threshold_ev_ang=threshold))
            if force >= threshold or not data["converged"]:
                raise ValueError("final_force_unconverged")
            check_frame(previous, images[endpoint].positions)
            if energy >= energies[peak] or abs(energy-energies[endpoint]) > etol:
                raise ValueError("endpoint_energy_zero_mismatch")
            results[side].update(status="review", encut_ev=float(tags.get("ENCUT", 0)),
                                 barrier_ev=energies[peak]-energy,
                                 residual_ev=energy-energies[endpoint])
        except (ValueError, OSError, IndexError, StopIteration, RuntimeError) as exc:
            failed_index = min(len(rows), len(spec[side]) - 1)
            failed_directory = Path(spec[side][failed_index]).resolve()
            reason = str(exc) or "missing_frame"
            filenames = ["POSCAR", "CONTCAR", "OUTCAR"]
            if isinstance(exc, FileNotFoundError) and exc.filename:
                filename = Path(exc.filename)
                if filename.parent == failed_directory:
                    reason = "missing_or_invalid:" + filename.name
            if reason.startswith("missing_or_invalid:"):
                filenames = [reason.partition(":")[2]]
            elif reason == "relaxation_method_mismatch" or reason.startswith("downhill_executed_setting_mismatch:"):
                filenames = ["INCAR", "KPOINTS", "POTCAR", "OUTCAR"]
            results[side].update(
                reason=reason, retry_from_segment=failed_index, segment_index_base=0,
                retry_directory=str(failed_directory),
                review_artifacts=[str(failed_directory / filename) for filename in filenames],
            )
    report["downhill"] = results
    failed = [side for side,row in results.items() if row["status"] != "review"]
    if failed:
        report.update(status="blocked", reason="downhill_failed:"+",".join(failed))
    else:
        report["downhill_relaxations_verified"] = True


def _compare_endpoints(request: VaspNebBarrierQualificationRequest, result: JsonDict,
                       comparison: JsonDict) -> JsonDict:
    """Check same-composition paths. CHE reference shifts must cancel between endpoints."""
    harmonic = result["harmonic_barriers"]
    direction_check = harmonic.get("direction")
    if direction_check and direction_check["status"] != "review":
        return {"status":"blocked","blockers":[direction_check["reason"]]}
    initial, final = comparison["initial"], comparison["final"]
    tolerance = comparison["tolerance_ev"]
    blockers = []
    try:
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("positive_endpoint_tolerance_required")
        for field in ("conditions", "fixed_settings", "clean_reference", "reference_states"):
            if not initial[field] or initial[field] != final[field]:
                blockers.append("endpoint_mismatch:" + field)
        energy_convention = initial.get("energy_convention")
        if energy_convention != final.get("energy_convention"):
            blockers.append("endpoint_mismatch:energy_convention")
        for name, endpoint, index in (("initial", initial, 0), ("final", final, -1)):
            if direction_check and direction_check.get("downhill_relaxations_verified"):
                side = "reverse" if index == 0 else "forward"
                cutoff = direction_check["downhill"][side]["encut_ev"]
                if not 0 < cutoff < math.inf or cutoff != float(endpoint["fixed_settings"].get("ENCUT", 0)):
                    blockers.append("downhill_encut_mismatch:" + name)
            image = request.observation.images[index]
            if image.structure is None or image.structure.structure_representation_sha256 != endpoint["structure_representation_sha256"]:
                blockers.append("endpoint_structure_mismatch:" + name)
            if endpoint["frequency_sha256"] != harmonic["states"][name]["outcar_sha256"]:
                blockers.append("endpoint_frequency_mismatch:" + name)
            if ("frequency_poscar_sha256" in endpoint
                    and endpoint["frequency_poscar_sha256"] != harmonic["states"][name].get("frequency_poscar_sha256")):
                blockers.append("endpoint_frequency_geometry_mismatch:" + name)
            if endpoint["conditions"]["temperature_k"] != harmonic["temperature_k"]:
                blockers.append("endpoint_temperature_mismatch:" + name)
            convention = result.get("energy_convention") or "toten"
            reference = (endpoint if endpoint.get("energy_convention") == convention
                         else endpoint.get("neb_reference", endpoint))
            if reference.get("energy_convention", "toten") != convention:
                blockers.append("endpoint_energy_convention_mismatch:" + name)
            elif not math.isclose(reference["energy_ev"], result["absolute_energies_ev"][index],
                                  abs_tol=tolerance, rel_tol=0):
                blockers.append("endpoint_energy_mismatch:" + name)
        delta = final["adsorption_free_energy_ev_per_cell"] - initial["adsorption_free_energy_ev_per_cell"]
        residual = harmonic["reaction_harmonic_free_energy_ev"] - delta
        if not math.isfinite(residual) or abs(residual) > tolerance:
            blockers.append("reaction_barriers_do_not_close")
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        blockers.append("endpoint_evidence_invalid:" + str(exc))
    if blockers:
        return {"status": "blocked", "blockers": blockers}
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotStyle,
        ScientificPlot,
    )

    levels = [0.0, harmonic["forward"]["harmonic_free_energy_barrier_ev"], delta]
    figure = ScientificPlot(
        figure_id="vasp-neb-reaction", title=f"Harmonic profile at {harmonic['temperature_k']:g} K",
        x_axis=PlotAxis(label="Reaction coordinate", tick_labels={0: "Initial", 1: "TS", 2: "Final"}),
        y_axis=PlotAxis(label="Relative free energy", unit="eV"),
        style=PlotStyle(show_legend=False),
        datasets=[PlotDataset(dataset_id="relative", label="Harmonic", y_unit="eV",
                              points=[PlotPoint(x=i + offset, y=value) for i, value in enumerate(levels)
                                      for offset in (-.21, .21)])],
    )
    from scipy.constants import Boltzmann, electron_volt, h

    kt = Boltzmann * harmonic["temperature_k"]
    tst = {"status": "review", "transmission_coefficient": 1.0, "scope": "unimolecular_harmonic",
           "mode_direction_verified": bool(direction_check), "direction": direction_check}
    tst["temperature_k"] = harmonic["temperature_k"]
    if not direction_check or not direction_check.get("downhill_relaxations_verified"):
        tst["downhill_evidence_status"] = "unavailable"
    elif all(segment["observed_lattice_count"] for side in direction_check["downhill"].values()
             for segment in side["segments"]):
        tst["downhill_evidence_status"] = "verified_with_executed_cell"
    else:
        tst["downhill_evidence_status"] = "verified_geometry_and_energy_executed_cell_unknown"
    for direction in ("forward", "reverse"):
        barrier = harmonic[direction]["harmonic_free_energy_barrier_ev"]
        if barrier < 0 or not math.isfinite(barrier):
            tst = {"status": "unavailable", "reason": "invalid_or_negative_harmonic_barrier"}
            break
        log_rate = math.log(kt/h) - barrier * electron_volt / kt
        tst[direction + "_log_s_inv"] = log_rate
        tst[direction + "_s_inv"] = math.exp(log_rate)
    return {"status": "review", "closure_error_ev": residual, "reaction_free_energy_ev": delta, "tst": tst,
            "scientific_plot": figure.model_dump(mode="json"), "relative_energies_ev": levels,
            "binding": "caller_supplied_endpoint_records", "constant_potential_barrier": False,
            "conditions": initial["conditions"]}


def prepare_neb_ts_frequency(
    request: VaspNebBarrierQualificationRequest,
    result: JsonDict,
    settings: JsonDict,
) -> JsonDict:
    from chem_compute_vasp.force_metrics import displacement_review, poscar_mask_text
    from pymatgen.io.vasp.inputs import Incar

    from servers.structure_poscar import strip_poscar_velocity_block
    from servers.vasp_charge_post import publish_new_vasp_bundle
    from servers.vasp_input_compiler import apply_selective_dynamics_policy_to_poscar

    if result["qualification_ceiling"] != "internal_review_candidate":
        for blocker in result["gate"]["blockers"]:
            if blocker.endswith((":contcar_force_frame_mismatch", ":poscar_force_frame_mismatch")):
                raise ValueError(blocker)
        raise ValueError("neb_barrier_review_required_before_ts_frequency")
    image_id = result["transition_image_id"]
    image = next(
        (image for image in request.observation.images if image.image_id == image_id), None
    )
    if (
        image is None
        or image.role != "internal"
        or image.structure is None
        or image.structure.source_file != "CONTCAR"
        or not re.fullmatch(r"\d+", image_id)
    ):
        raise ValueError("qualified_internal_contcar_required")
    root = Path(settings["neb_workdir"]).resolve()
    source = (root / image_id / "CONTCAR").resolve()
    if not source.is_relative_to(root):
        raise ValueError("ts_contcar_required_under_neb_workdir")
    poscar = source.read_bytes()
    if parse_neb_structure_fingerprint(poscar.decode(), source_file="CONTCAR") != image.structure:
        raise ValueError("ts_contcar_differs_from_qualified_image")
    source_sha256 = hashlib.sha256(poscar).hexdigest()
    poscar = strip_poscar_velocity_block(poscar)
    incar_path = (root / "INCAR").resolve()
    if not incar_path.is_relative_to(root):
        raise ValueError("neb_incar_required_under_workdir")
    incar_bytes = incar_path.read_bytes()
    if hashlib.sha256(incar_bytes).hexdigest() != request.input_evidence.incar_sha256:
        raise ValueError("neb_incar_differs_from_qualified_input")
    incar = Incar.from_str(incar_bytes.decode())
    for tag in ("IMAGES", "SPRING", "LCLIMB", "ICHAIN", "IOPT", "LNEBCELL", "EDIFFG"):
        incar.pop(tag, None)
    potim = settings["potim_angstrom"]
    if not math.isfinite(potim) or potim <= 0:
        raise ValueError("positive_finite_displacement_required")
    incar.update(IBRION=5, ISIF=2, NFREE=2, NSW=1, POTIM=potim, ISTART=0, ICHARG=2)
    files = {"INCAR": str(incar).encode()}
    for name in ("KPOINTS", "POTCAR"):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"ts_frequency_reference_input_outside_workdir:{name}")
        files[name] = path.read_bytes()
        if not files[name]:
            raise ValueError(f"ts_frequency_reference_input_empty:{name}")
    potcar = parse_potcar_metadata_bytes(files["POTCAR"])
    if potcar["symbols"] != list(image.structure.species) or potcar["dataset_end_count"] != len(
        image.structure.species
    ):
        raise ValueError("ts_frequency_potcar_order_mismatch")
    path = root / settings["output_directory"]
    destination = path.parent.resolve() / path.name
    if destination == root or not destination.is_relative_to(root):
        raise ValueError("ts_frequency_destination_required_under_neb_workdir")
    if destination.exists() or destination.is_symlink():
        raise ValueError("ts_frequency_destination_exists")
    selection: JsonDict = {}
    if "selective_dynamics_policy" in settings:
        policy = settings["selective_dynamics_policy"]
        # Preview returns *unchanged* source bytes. Resolve the intersection
        # with inherited flags before asking 402 to write any new constraints.
        _, plan = apply_selective_dynamics_policy_to_poscar(poscar, policy)
        fixed = plan["planned_fixed_indices_0based"]
        preview = displacement_review(poscar.decode(), "5", planned_fixed_indices=fixed)
        if preview["blockers"]:
            raise ValueError(preview["blockers"][0])
        inherited = poscar_mask_text(poscar.decode(), project_lattice=True)
        if any(any(inherited[index]) for index in fixed):
            poscar, applied = apply_selective_dynamics_policy_to_poscar(poscar, policy, execute_vaspkit=True)
            selection["generation_source"] = applied["generation_source"]
            selection["vaspkit_runs"] = applied["vaspkit_runs"]
        else:
            selection["generation_source"] = "inherited_constraints"
        selection["fixed_indices_0based"] = fixed
    review = displacement_review(poscar.decode(), "5")
    if review["blockers"]:
        raise ValueError(review["blockers"][0])
    modes = review["requested_components"]
    files["POSCAR"] = poscar
    publish_new_vasp_bundle(destination, {".": files})
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    spec: JsonDict = {"expected_frequency_modes": modes}
    if hashes["POSCAR"] == source_sha256:
        spec["vasp_parent_geometry"] = {"sha256": source_sha256, "bytes": len(poscar)}
    return {
        "status": "inputs_prepared",
        "task_family": "ts_frequency",
        "method_profile": "vasp.neb_transition_finite_difference.v1",
        "displacement_review": review,
        **({"selective_dynamics_policy": selection} if selection else {}),
        "saddle_verified": False,
        "workdir": str(destination),
        "transition_image_id": image_id,
        "source_contcar": str(source),
        "source_contcar_sha256": source_sha256,
        "input_sha256": hashes,
        "project_prepare_arguments": {
            "engine": "vasp", "backend": "local", "execute": False,
            "task_family": "ts_frequency", "source_directory": str(destination),
            "scientific_spec": spec,
        },
        "frequency_readback": {
            "server": "vasp", "tool": "vasp_parse_phonon",
            "arguments": {
                "workdir": str(destination), "frequency_outcar": "OUTCAR",
                "transition_state": True, "expected_mode_count": modes,
            },
        },
        "submission_performed": False,
    }


def _neb_harmonic_barriers(result: JsonDict, settings: JsonDict) -> JsonDict:
    if result.get("qualification_ceiling") != "internal_review_candidate":
        raise ValueError("neb_barrier_review_required_before_harmonic_correction")
    if result["forward_barrier_ev"] is None or result["reverse_barrier_ev"] is None:
        raise ValueError("electronic_neb_barriers_required")
    return _evaluate_harmonic_profile(result, settings)


def _evaluate_harmonic_profile(result: JsonDict, settings: JsonDict) -> JsonDict:
    """Fixed-geometry partition-function differences, independent of qualification."""
    paths = {
        state: Path(settings[f"{state}_outcar"]).resolve()
        for state in ("initial", "transition", "final")
    }
    identities, failures = {}, {}
    for state, path in paths.items():
        try:
            observed = path.stat()
            identities[state] = observed.st_dev, observed.st_ino
        except OSError:
            failures[state] = {"reason": "frequency_outcar_missing_or_unreadable", "outcar": str(path)}
    if len(set(identities.values())) != len(identities):
        raise ValueError("distinct_state_frequency_outcars_required")
    states, replay = {}, {}
    for state, path in paths.items():
        if state in failures:
            continue
        try:
            spectrum, reused, bytes_read = _frequency_replay(
                path, settings.get("reuse_frequency_observations"), "spectrum", partial(read_outcar_spectrum, path),
            )
            replay[state] = {"reused": reused, "outcar_bytes_read": bytes_read}
            states[state] = evaluate_outcar_spectrum(
                spectrum,
                temperature=settings["temperature_k"],
                expected_mode_count=settings["expected_mode_count"],
                transition_state=(state == "transition"),
                temperatures=settings.get("temperatures_k"),
                minimum_frequency_cm1=settings.get("minimum_frequency_cm1"),
            )
        except (OSError, ValueError) as exc:
            failures[state] = {"reason": str(exc) if isinstance(exc, ValueError)
                               else "frequency_outcar_missing_or_unreadable", "outcar": str(path)}
    if failures:
        blocked = {
            "status": "unavailable", "reason": next(iter(failures.values()))["reason"],
            "ready_frequency_states": list(states), "retry_frequency_states": failures,
        }
        if settings.get("reuse_frequency_observations"):
            blocked["frequency_replay"] = replay
        return blocked
    barriers = {}
    for direction, endpoint in (("forward", "initial"), ("reverse", "final")):
        electronic = result[f"{direction}_barrier_ev"]
        du = states["transition"]["vibrational_internal_energy_ev"] - states[endpoint]["vibrational_internal_energy_ev"]
        ds = states["transition"]["vibrational_entropy_ev_per_k"] - states[endpoint]["vibrational_entropy_ev_per_k"]
        residual = du - settings["temperature_k"]*ds - (
            states["transition"]["frequency_correction_ev"] - states[endpoint]["frequency_correction_ev"])
        if not math.isfinite(residual) or abs(residual) > 1e-9:
            raise ValueError("thermal_barrier_closure_failed")
        barriers[direction] = {
            "delta_vibrational_energy_ev": du, "delta_entropy_ev_per_k": ds, "closure_error_ev": residual,
            "electronic_barrier_ev": electronic,
            "zero_point_corrected_barrier_ev": (
                electronic
                + states["transition"]["zero_point_energy_ev"]
                - states[endpoint]["zero_point_energy_ev"]
            ),
            "harmonic_free_energy_barrier_ev": (
                electronic
                + states["transition"]["frequency_correction_ev"]
                - states[endpoint]["frequency_correction_ev"]
            ),
        }
    result_payload = {
        "status": "review",
        "temperature_k": settings["temperature_k"],
        "state_frequency_binding": "caller_supplied",
        "transition_image_id": result.get("transition_image_id"),
        "reaction_harmonic_free_energy_ev": (
            barriers["forward"]["harmonic_free_energy_barrier_ev"]
            - barriers["reverse"]["harmonic_free_energy_barrier_ev"]
        ),
        "states": states,
        **barriers,
    }
    if settings.get("reuse_frequency_observations"):
        result_payload["frequency_replay"] = replay
    if "temperatures_k" in settings:
        rows = []
        for i, t in enumerate(settings["temperatures_k"]):
            state = {name: data["temperature_rows"][i] for name, data in states.items()}
            terms = {}
            for direction, endpoint in (("forward", "initial"), ("reverse", "final")):
                ts, end = state["transition"], state[endpoint]
                du = ts["vibrational_internal_energy_ev"] - end["vibrational_internal_energy_ev"]
                ds = ts["vibrational_entropy_ev_per_k"] - end["vibrational_entropy_ev_per_k"]
                terms[direction] = {
                    "delta_vibrational_internal_energy_ev": du, "delta_entropy_ev_per_k": ds,
                    "harmonic_free_energy_barrier_ev": result[f"{direction}_barrier_ev"] + du - t * ds,
                }
            rows.append({"temperature_k": t, **terms,
                         "reaction_harmonic_free_energy_ev": terms["forward"]["harmonic_free_energy_barrier_ev"]
                         - terms["reverse"]["harmonic_free_energy_barrier_ev"]})
        result_payload["temperature_rows"] = rows
    return result_payload


def _bind_neb_enthalpy(result: JsonDict, correction: JsonDict) -> None:
    """Export absolute fixed-cell E + U_vib + pV on the bound NEB energy zero."""
    import numpy as np
    from pymatgen.io.vasp.inputs import Poscar
    from scipy.constants import electron_volt

    harmonic = result["harmonic_barriers"]
    if harmonic["state_frequency_binding"] != "observed_frequency_poscar":
        raise ValueError("enthalpy_requires_bound_frequency_geometries")
    settings = correction["fixed_cell_enthalpy"]
    reference = settings["reference_state"]
    pressure = settings["pressure_gpa"]
    if not reference.strip() or not math.isfinite(pressure) or pressure < 0:
        raise ValueError("enthalpy_requires_reference_and_finite_nonnegative_pressure")
    states = harmonic["states"]
    cells = []
    for role, state in states.items():
        path = Path(correction["frequency_structures"][role])
        collected = Path(state["outcar"]).with_name("POSCAR")
        if (collected.is_symlink() or not collected.is_file()
                or not collected.samefile(path)):
            raise ValueError("enthalpy_requires_frequency_poscar_beside_outcar:" + role)
        raw = collected.read_bytes()
        if hashlib.sha256(raw).hexdigest() != state["frequency_poscar_sha256"]:
            raise ValueError("enthalpy_frequency_poscar_changed:" + role)
        cells.append(Poscar.from_str(raw.decode("utf-8")).structure.lattice.matrix)
    if not all(np.allclose(cells[0], cell, atol=1e-6, rtol=0) for cell in cells[1:]):
        raise ValueError("enthalpy_requires_common_cell")
    pv = pressure * abs(float(np.linalg.det(cells[0]))) * 1e-21 / electron_volt
    energies = result["absolute_energies_ev"]
    electronic = {"initial": energies[0], "transition": energies[0] + result["forward_barrier_ev"],
                  "final": energies[-1]}

    def evaluate(output, t, terms):
        values = {role: electronic[role] + terms[role]["vibrational_internal_energy_ev"] + pv for role in states}
        if not all(map(math.isfinite, values.values())):
            raise ValueError("nonfinite_fixed_cell_enthalpy")
        output["enthalpy_evidence"] = {
            role: {"kind": "standard_enthalpy", "temperature_k": t, "reference_state": reference,
                   "source_sha256": state["outcar_sha256"], "unit": "eV", "value": values[role],
                   "evidence_ref": (
                       f"vasp-neb:{result['qualification_id']}:{role}:{state['outcar_sha256']}:{t:g}K:{pressure:g}GPa"
                   )}
            for role, state in states.items()
        }
        output["forward"]["fixed_cell_activation_enthalpy_ev"] = values["transition"] - values["initial"]
        output["reverse"]["fixed_cell_activation_enthalpy_ev"] = values["transition"] - values["final"]
        output["fixed_cell_reaction_enthalpy_ev"] = values["final"] - values["initial"]

    evaluate(harmonic, harmonic["temperature_k"], states)
    for index, row in enumerate(harmonic.get("temperature_rows", [])):
        evaluate(row, row["temperature_k"], {role: state["temperature_rows"][index] for role, state in states.items()})
    convention = result.get("energy_convention") or "toten"
    harmonic["fixed_cell_enthalpy_conditions"] = {
        "scope": f"absolute_neb_{convention}_plus_vibrational_internal_energy_and_common_pv",
        "reference_state": reference, "pressure_gpa": pressure, "pressure_volume_ev": pv,
    }


def vasp_neb_qualify_project(arguments: JsonDict) -> JsonDict:
    try:
        project_root = Path(str(arguments["project_root"]))
        if project_root.is_symlink() or not project_root.is_dir():
            raise ValueError("project root is not a real directory")
        project_root = project_root.resolve(strict=True)
        task_ref = DomainRef.model_validate(arguments["task_ref"])
        if task_ref.ref_type != "calculation_task":
            raise ValueError("task ref type mismatch")
    except (OSError, ValidationError, ValueError):
        return _blocked_neb_project_qualification(
            arguments.get("task_ref"),
            "neb_project_qualification_input_invalid",
        )
    try:
        factory = (
            _neb_project_qualification_runtime_factory
            or _neb_project_runtime_factory_from_environment()
        )
        runtime = factory(project_root)
        qualify = getattr(runtime, "qualify_neb_project", None)
        if not callable(qualify):
            raise TypeError("runtime qualifier is unavailable")
        result = qualify(task_ref)
        if not hasattr(result, "model_dump"):
            raise TypeError("runtime qualifier returned an untyped result")
        return result.model_dump(mode="json")
    except Exception as exc:
        blocker = getattr(exc, "blocker", "neb_project_qualification_runtime_failed")
        return _blocked_neb_project_qualification(task_ref, str(blocker))


def _neb_project_runtime_factory_from_environment() -> Callable[[Path], object]:
    factory_path = os.environ.get(
        "CHEM_COMPUTE_STRUCTURE_REVIEW_SERVICE_FACTORY",
        "structure_review_factory:build_structure_review_service",
    ).strip()
    module_name, separator, attribute_name = factory_path.partition(":")
    if not separator or not module_name or not attribute_name:
        raise RuntimeError("NEB project qualification runtime factory is invalid")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute_name, None)
    if not callable(factory):
        raise TypeError("NEB project qualification runtime factory is unavailable")
    return factory


def _blocked_neb_project_qualification(
    task_ref: object,
    blocker: str,
) -> JsonDict:
    return {
        "status": "blocked",
        "task_ref": (
            task_ref.model_dump(mode="json")
            if isinstance(task_ref, DomainRef)
            else task_ref
            if isinstance(task_ref, dict)
            else None
        ),
        "blockers": [blocker],
        "full_artifact_readback_verified": False,
        "scientific_success": False,
        "claim_release_performed": False,
        "capability_promotion_performed": False,
    }
