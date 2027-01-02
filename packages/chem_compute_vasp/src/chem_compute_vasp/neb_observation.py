"""Bounded VASP/NEB parser observations for local or snapshot text."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from enum import StrEnum
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple

from chem_compute_core.transport_observation import (
    TransportObservationReceipt,
    TransportPathDomain,
    TransportReceiptStatus,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_vasp.checkpoint_probe import scaled_lattice
from chem_compute_vasp.neb_band_reader import (
    _ITER,
    frame_energy,
    ionic_footer,
    optimizer_summary,
    oszicar_matches,
    tangent_projection,
)
from chem_compute_vasp.neb_progress import ElectronicStop, electronic_stop
from chem_compute_vasp.neb_review import (
    ContcarForceFrame,
    compare_force_positions,
    endpoint_geometry_review,
)

NEB_OBSERVATION_CONTRACT_VERSION = "chem_compute_vasp.neb_observation.v1"
NEB_OBSERVATION_MAX_IMAGES = 34
NEB_PARSER_FILE_MAX_CHARS = 256 * 1024

RequiredAccuracyState = Literal["reached", "not_reached", "unknown"]
RuntimeFatalState = Literal["observed", "none_observed", "unknown"]
LocalMomentsState = Literal["observed", "missing", "incomplete", "unknown"]

_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_NUMBER_PATTERN = re.compile(_FLOAT)
_FRAME_MARKERS = re.compile(_ITER.pattern + r"|\bTOTAL-FORCE\b")

# Each ASCII marker must contain one of its literal hints. Avoid a dozen
# case-insensitive regex scans of long numeric tables on the common clean path.
_OUTCAR_FATAL_PATTERNS: tuple[tuple[str, tuple[str, ...], re.Pattern[str]], ...] = (
    ("zbrent_fatal_error", ("zbrent",), re.compile(r"\bZBRENT:\s*fatal error\b", re.IGNORECASE)),
    ("edddav_error", ("edddav",), re.compile(r"\bERROR\s+EDDDAV\b", re.IGNORECASE)),
    ("eddrmm_error", ("eddrmm",), re.compile(r"\bERROR\s+EDDRMM\b", re.IGNORECASE)),
    ("very_bad_news", ("very bad news!",), re.compile(r"\bVERY BAD NEWS!", re.IGNORECASE)),
    (
        "brmix_serious",
        ("brmix",),
        re.compile(r"\bBRMIX:\s+very serious problems\b", re.IGNORECASE),
    ),
    ("zhegv_failed", ("zhegv",), re.compile(r"\b(?:call to\s+)?ZHEGV\s+failed\b", re.IGNORECASE)),
    (
        "internal_error",
        ("internal error",),
        re.compile(r"\binternal error in subroutine\b", re.IGNORECASE),
    ),
    (
        "segmentation_fault",
        ("segmentation fault", "sigsegv"),
        re.compile(r"\bsegmentation fault\b|\bSIGSEGV\b", re.IGNORECASE),
    ),
    (
        "walltime_stop",
        ("exceeded", "time limit"),
        re.compile(r"\bwall\s*time\b.*\bexceeded\b|\btime limit\b", re.IGNORECASE),
    ),
    (
        "out_of_memory",
        ("memory", "oom"),
        re.compile(
            r"\bout of memory\b|\bOOM\b|\bcannot allocate memory\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mpi_abort",
        ("mpi_abort", "mpirun noticed"),
        re.compile(r"\bMPI_Abort\b|\bMPI_ABORT\b|\bmpirun noticed\b", re.IGNORECASE),
    ),
    (
        "forrtl_error",
        ("forrtl",),
        re.compile(r"\bforrtl:\s*(?:severe|error)\b", re.IGNORECASE),
    ),
)


def _fatal_markers(text: str) -> tuple[str, ...]:
    lower = text.lower() if text.isascii() else None
    return tuple(
        name for name, hints, pattern in _OUTCAR_FATAL_PATTERNS
        if (lower is None or any(hint in lower for hint in hints)) and pattern.search(text)
    )


class LocalOutcarScan(NamedTuple):
    """Private cache key for a local stream, never accepted in the transport schema."""

    sha256: str
    complete: bool
    multiple_runs: bool
    fatal_markers: tuple[str, ...]
    duplicate_force_table: bool = False
    last_ionic_step: int | None = None
    last_electronic_stop: ElectronicStop = "unconfirmed"
    endpoint_header: str | None = None


def scan_local_outcar(
    path: Path, size: int, limit: int, *, contents: bytes | None = None, review_endpoint: bool = False,
) -> tuple[str, LocalOutcarScan | None]:
    """Scan the whole immutable local log and retain bounded terminal evidence."""
    if contents is not None and size <= limit and not re.search(rb"(?im)^[ \t]*executed on\s+", contents):
        # Preserve compact exports lacking the native timing footer convention.
        return contents.decode("utf-8", errors="ignore"), None
    try:
        return _scan_outcar(path, size, limit, contents, review_endpoint)
    except (ValueError, OSError):
        # A changing file or unbounded line must not suppress other images.
        return "", LocalOutcarScan("", False, False, ())


def _scan_outcar(
    path: Path, size: int, limit: int, contents: bytes | None, review_endpoint: bool,
) -> tuple[str, LocalOutcarScan]:
    from chem_compute_core.log_stream import scan_text_log

    markers: set[str] = set()
    headers = previous = electronic = consumed = tables = 0
    reset = False
    head = ""
    tail = ""
    carry = ""
    clean = True
    stop: ElectronicStop = "unconfirmed"

    def consume(block: str) -> None:
        nonlocal head, headers, previous, electronic, reset, tail, consumed, clean, carry, tables, stop
        consumed += len(block)
        if consumed > size:
            raise ValueError("neb_outcar_changed_during_scan")
        if "\ufffd" in block or "\0" in block:
            # Preserve token boundaries and byte limits without allowing a
            # replacement character (three UTF-8 bytes) to expand the receipt.
            clean = False
            block = block.replace("\ufffd", "?").replace("\0", "?")
        headers += len(re.findall(r"(?im)^[ \t]*vasp\.\d", block))
        if review_endpoint and not previous and len(head) < limit:
            # Only the native input header, at most one additional bounded window per endpoint.
            first = _ITER.search(block)
            head += block[:min(limit - len(head), first.start() if first else len(block))]
        cycle_start = 0
        for match in _FRAME_MARKERS.finditer(block):
            if match[1] is None:
                tables += 1
                continue
            step, scf = int(match[1]), int(match[2])
            if step != previous:
                tables = 0
            if step < previous or (step == previous and (scf == 1 or scf < electronic)):
                reset = True
            previous, electronic = step, scf
            cycle_start, stop = match.start(), "unconfirmed"
        # A failure in the last electronic cycle may also precede the tail.
        if stop != "failure_reported" and any(key in block for key in ("EDIFF", "NELM", "self-consistency")):
            observed = electronic_stop(block[cycle_start:].splitlines())
            if observed != "unconfirmed":
                stop = observed
        # Some fatal patterns allow whitespace across a line boundary.
        markers.update(_fatal_markers(carry + block))
        if stripped := block.rstrip():
            carry = stripped.rpartition("\n")[2] + "\n"
        tail = (tail + block)[-limit:]

    identity = scan_text_log(path, consume, buffer_bytes=limit, contents=contents)
    if not identity["source_unchanged"] or identity["source_bytes"] != size or path.is_symlink():
        raise ValueError("neb_outcar_changed_during_scan")
    # Ignore any partial line at the head of the bounded tail, including
    # the suffix of a number or a marker split by the byte limit.
    text = tail.encode()[-limit:].partition(b"\n")[2].decode("utf-8") if size > limit else tail
    iteration = None
    for match in _ITER.finditer(text):
        iteration = match
    # Dense band tables can put the final electronic iteration marker far
    # before the retained tail. Only a stable single-run scan proves the
    # entire tail then belongs to that iteration, not an earlier ionic step.
    last_step = previous if clean and headers == 1 and not reset and previous > 0 else None
    last = text[iteration.end():] if iteration else text if last_step and size > limit else ""
    if size > limit and iteration:
        # Already truncated: the immutable image cache only needs the final
        # cycle, not 256 KiB of earlier cycles per image. Keep the marker
        # itself (and any later restart header) for _parse_image. Never
        # shorten a complete file: truncation controls local-moment status.
        text = text[iteration.start():]
    complete = bool(
        clean and headers == 1 and not reset and previous > 0
        and re.search(r"(?im)^[ \t]*General timing and accounting\b", last)
        and re.search(r"(?im)^[ \t]*Voluntary context switches:\s*\d+[ \t]*\r?\n\s*\Z", last)
    )
    return text, LocalOutcarScan(
        identity["source_sha256"], complete, headers > 1 or reset,
        tuple(name for name, _, _ in _OUTCAR_FATAL_PATTERNS if name in markers), tables > 1, last_step, stop,
        head.rpartition("\n")[0] if review_endpoint and last_step and tables == 1 else None,
    )


class VaspNebObservationStatus(StrEnum):
    BLOCKED = "blocked"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class VaspNebObservationOperation(StrEnum):
    PARSE = "parse"
    CHECK = "check"


class VaspNebParserFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    logical_name: Literal["POSCAR", "CONTCAR", "OSZICAR", "OUTCAR"]
    source_ref: str = Field(min_length=1)
    requested_path: str = Field(min_length=1)
    resolved_path: str | None = None
    exists: bool
    full_size_bytes: int | None = Field(default=None, ge=0)
    truncated: bool = False
    text: str = Field(default="", max_length=NEB_PARSER_FILE_MAX_CHARS)

    @model_validator(mode="after")
    def validate_file_observation(self) -> VaspNebParserFile:
        observed_bytes = len(self.text.encode("utf-8"))
        if not self.exists:
            if self.resolved_path is not None or self.full_size_bytes is not None:
                raise ValueError("missing parser files cannot have resolved path or size")
            if self.truncated or self.text:
                raise ValueError("missing parser files cannot carry text or truncation")
            return self
        if not self.resolved_path:
            raise ValueError("observed parser files require a resolved path")
        if self.full_size_bytes is None or self.full_size_bytes < observed_bytes:
            raise ValueError("parser file size cannot be smaller than observed text")
        expected_truncated = self.full_size_bytes > observed_bytes
        if self.truncated != expected_truncated:
            raise ValueError("parser file truncation must match full and observed sizes")
        return self


class VaspNebImageInput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    image_id: str = Field(min_length=1, pattern=r"^\d+$")
    role: Literal["initial", "internal", "final"]
    requested_workdir: str = Field(min_length=1)
    resolved_workdir: str | None = None
    files: tuple[VaspNebParserFile, ...] = Field(max_length=4)

    @model_validator(mode="after")
    def validate_file_coverage(self) -> VaspNebImageInput:
        names = [item.logical_name for item in self.files]
        if len(names) != len(set(names)):
            raise ValueError("file logical names must be unique within one image")
        return self


class VaspNebObservationRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1)
    operation: VaspNebObservationOperation = VaspNebObservationOperation.PARSE
    source_snapshot_id: str = Field(min_length=1)
    observed_at: datetime
    target: str | None = None
    requested_workdir: str = Field(min_length=1)
    path_domain: TransportPathDomain
    transport_receipt: TransportObservationReceipt
    images: tuple[VaspNebImageInput, ...] = Field(
        max_length=NEB_OBSERVATION_MAX_IMAGES,
    )
    snapshot_runtime_fatal_markers: tuple[str, ...] = ()
    snapshot_runtime_fatal_status: RuntimeFatalState = "unknown"
    limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_source_binding(self) -> VaspNebObservationRequest:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("NEB observations require timezone-aware observed_at")
        if self.observed_at != self.transport_receipt.observed_at:
            raise ValueError("NEB observation and transport timestamps must match")
        if (
            self.transport_receipt.target is not None
            and self.target != self.transport_receipt.target
        ):
            raise ValueError("NEB observation target must match the transport receipt")
        if not self.images and self.transport_receipt.status not in {
            TransportReceiptStatus.BLOCKED,
            TransportReceiptStatus.FAILED,
        }:
            raise ValueError("empty NEB image observations require blocked or failed transport")
        image_ids = [image.image_id for image in self.images]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("NEB image IDs must be unique")
        if (self.snapshot_runtime_fatal_status == "observed") != bool(
            self.snapshot_runtime_fatal_markers
        ):
            raise ValueError("snapshot fatal status must match observed fatal markers")
        if self.path_domain == TransportPathDomain.REMOTE_POSIX:
            root = PurePosixPath(self.requested_workdir)
            if not root.is_absolute():
                raise ValueError("remote NEB workdir must be an absolute POSIX path")
            for image in self.images:
                if PurePosixPath(image.requested_workdir) != root / image.image_id:
                    raise ValueError(
                        "remote image workdirs must be direct children of the NEB root"
                    )
        return self


class VaspStructureFingerprint(BaseModel):
    """Text-representation fingerprints, not canonical physical-equivalence hashes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_file: Literal["POSCAR", "CONTCAR"]
    atom_count: int = Field(gt=0)
    species: tuple[str, ...]
    counts: tuple[int, ...]
    coordinate_mode: Literal["direct", "cartesian"]
    selective_dynamics: bool
    cell_representation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 of the parsed cell representation; not a physical-equivalence "
            "canonical hash and not a scientific gate."
        ),
    )
    species_order_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of parsed species order; observation evidence only.",
    )
    structure_representation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 of the parsed structure representation; not a physical-equivalence "
            "canonical hash and not a scientific gate."
        ),
    )


class VaspLocalMoment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    atom_index: int = Field(gt=0)
    species: str | None = None
    s: float
    p: float
    d: float
    total: float


class VaspNebImageObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    image_id: str = Field(min_length=1)
    role: Literal["initial", "internal", "final"]
    requested_workdir: str = Field(min_length=1)
    resolved_workdir: str | None = None
    ionic_step: int | float | None = None
    outcar_ionic_step: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    final_energy_ev: float | None = None
    energy_sigma0_ev: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None,
    )
    max_force_ev_per_ang: float | None = None
    neb_optimizer_max_force_ev_per_ang: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, exclude_if=lambda value: value is None,
    )
    tangent_force_ev_per_ang: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None,
    )
    required_accuracy: Literal["reached", "not_reached", "unknown"]
    electronic_stop: ElectronicStop | None = Field(default=None, exclude_if=lambda value: value is None)
    contcar_force_frame: ContcarForceFrame | None = Field(default=None, exclude_if=lambda value: value is None)
    endpoint_geometry_review: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    poscar_force_frame: ContcarForceFrame | None = Field(default=None, exclude_if=lambda value: value is None)
    runtime_fatal_markers: tuple[str, ...] = ()
    runtime_fatal_status: Literal["observed", "none_observed", "unknown"]
    structure: VaspStructureFingerprint | None = None
    local_moments: tuple[VaspLocalMoment, ...] = ()
    local_moments_status: Literal["observed", "missing", "incomplete", "unknown"]
    parser_blockers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_runtime_fatal_evidence(self) -> VaspNebImageObservation:
        if self.runtime_fatal_markers and self.runtime_fatal_status != "observed":
            raise ValueError("image runtime fatal markers require observed status")
        return self


class VaspNebObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: str = Field(
        default=NEB_OBSERVATION_CONTRACT_VERSION,
        pattern=r"^chem_compute_vasp\.neb_observation\.v1$",
    )
    request_id: str = Field(min_length=1)
    operation: VaspNebObservationOperation
    source_snapshot_id: str = Field(min_length=1)
    observed_at: datetime
    target: str | None = None
    requested_workdir: str = Field(min_length=1)
    path_domain: TransportPathDomain
    transport_receipt: TransportObservationReceipt
    status: VaspNebObservationStatus
    images: tuple[VaspNebImageObservation, ...]
    snapshot_runtime_fatal_markers: tuple[str, ...] = ()
    snapshot_runtime_fatal_status: RuntimeFatalState = "unknown"
    parser_blockers: tuple[str, ...] = ()
    limitations: tuple[str, ...] = (
        "bounded_parser_text_is_not_complete_artifact_validation",
        "parser_observation_is_not_scientific_convergence",
        "parser_observation_is_not_neb_path_or_barrier_qualification",
        "representation_hashes_are_not_physical_equivalence_or_scientific_gates",
    )
    scientific_qualification_performed: Literal[False] = False
    claim_release_performed: Literal[False] = False
    can_promote_to_success: Literal[False] = False


def parse_vasp_neb_observation(
    request: VaspNebObservationRequest, *, local_scans: dict[str, LocalOutcarScan] | None = None,
) -> VaspNebObservation:
    if request.transport_receipt.status in {
        TransportReceiptStatus.BLOCKED,
        TransportReceiptStatus.FAILED,
    }:
        return VaspNebObservation(
            request_id=request.request_id,
            operation=request.operation,
            source_snapshot_id=request.source_snapshot_id,
            observed_at=request.observed_at,
            target=request.target,
            requested_workdir=request.requested_workdir,
            path_domain=request.path_domain,
            transport_receipt=request.transport_receipt,
            status=(
                VaspNebObservationStatus.BLOCKED
                if request.transport_receipt.status == TransportReceiptStatus.BLOCKED
                else VaspNebObservationStatus.FAILED
            ),
            images=(),
            snapshot_runtime_fatal_markers=request.snapshot_runtime_fatal_markers,
            snapshot_runtime_fatal_status=request.snapshot_runtime_fatal_status,
            parser_blockers=tuple(
                [
                    f"transport_{request.transport_receipt.status}",
                    *(
                        ("snapshot_runtime_fatal_markers_observed",)
                        if request.snapshot_runtime_fatal_markers
                        else ()
                    ),
                ]
            ),
            limitations=tuple(
                dict.fromkeys(
                    [
                        *VaspNebObservation.model_fields["limitations"].default,
                        *request.limitations,
                    ]
                )
            ),
        )
    scans = local_scans if request.path_domain == TransportPathDomain.LOCAL_FILESYSTEM else None
    images = tuple(_cached_image(image, (scans or {}).get(image.image_id)) for image in request.images)
    if request.snapshot_runtime_fatal_markers:
        images = tuple(
            image
            if image.runtime_fatal_markers
            else image.model_copy(
                update={
                    "runtime_fatal_status": "unknown",
                    "parser_blockers": tuple(
                        dict.fromkeys(
                            [
                                *image.parser_blockers,
                                "snapshot_runtime_fatal_not_attributable_to_image",
                            ]
                        )
                    ),
                }
            )
            for image in images
        )
    blockers = tuple(
        f"image:{image.image_id}:{blocker}" for image in images for blocker in image.parser_blockers
    )
    steps = {image.ionic_step for image in images if image.role == "internal" and image.ionic_step}
    outcar_steps = {image.outcar_ionic_step for image in images if image.role == "internal" and image.outcar_ionic_step}
    if len(steps) > 1 or len(outcar_steps) > 1:
        blockers = (*blockers, "internal_ionic_step_mismatch")
    if request.snapshot_runtime_fatal_markers:
        blockers = (*blockers, "snapshot_runtime_fatal_markers_observed")
    return VaspNebObservation(
        request_id=request.request_id,
        operation=request.operation,
        source_snapshot_id=request.source_snapshot_id,
        observed_at=request.observed_at,
        target=request.target,
        requested_workdir=request.requested_workdir,
        path_domain=request.path_domain,
        transport_receipt=request.transport_receipt,
        status=VaspNebObservationStatus.COMPLETED
        if not blockers
        else VaspNebObservationStatus.PARTIAL,
        images=images,
        snapshot_runtime_fatal_markers=request.snapshot_runtime_fatal_markers,
        snapshot_runtime_fatal_status=request.snapshot_runtime_fatal_status,
        parser_blockers=blockers,
        limitations=tuple(
            dict.fromkeys(
                [
                    *VaspNebObservation.model_fields["limitations"].default,
                    *request.limitations,
                ]
            )
        ),
    )


@lru_cache(maxsize=32)
def _cached_image(image: VaspNebImageInput, scan: LocalOutcarScan | None = None) -> VaspNebImageObservation:
    """Reuse only immutable file observations. Snapshot failures are applied separately."""
    return _parse_image(image, scan) if scan else _parse_image(image)


def _parse_image(image: VaspNebImageInput, scan: LocalOutcarScan | None = None) -> VaspNebImageObservation:
    files: dict[str, VaspNebParserFile] = {item.logical_name: item for item in image.files}
    oszicar = files.get("OSZICAR")
    outcar = files.get("OUTCAR")
    oszicar_text = oszicar.text if oszicar is not None and oszicar.exists else ""
    outcar_text = outcar.text if outcar is not None and outcar.exists else ""
    # Old runs and prior ionic cycles cannot supply a restarted image's final forces.
    boundaries = list(re.finditer(r"(?im)^[ \t]*vasp\.\d|" + _ITER.pattern, outcar_text))
    final_cycle = outcar_text[boundaries[-1].start():] if boundaries else outcar_text
    ionic_step, oszicar_energy, oszicar_e0, pending = _parse_latest_oszicar(oszicar_text)
    # The final SCF iteration often has exactly the same energy as the ionic
    # footer. It cannot repair a damaged or missing final ionic record.
    _, force_heading, tail = final_cycle.rpartition("TOTAL-FORCE")
    iterations = re.findall(r"\bIteration\s+(\d+)\s*\(\s*\d+\s*\)", final_cycle)
    outcar_step = scan.last_ionic_step if scan else None
    if outcar_step and not boundaries:
        iterations = [str(outcar_step)]
    ionic_output = tail if force_heading or not iterations else ""
    outcar_energy, sigma, sigma0 = frame_energy(ionic_output)
    final_energy = outcar_energy
    if not boundaries and not iterations and not force_heading and "TOTEN" not in tail:
        final_energy = oszicar_energy
    structure = _select_structure(files, endpoint=image.role != "internal")
    positions: list[tuple[float, ...]] = []
    max_force = _parse_last_complete_force(
        final_cycle,
        expected_atom_count=structure.atom_count if structure is not None else None,
        positions=positions,
    )
    comparison = review = None
    # Compare the selected structure, including a fallback internal POSCAR:
    # the starting guess need not represent the final evaluated image.
    source = structure.source_file if structure else None
    if source and max_force is not None and iterations:
        try:
            from chem_compute_vasp.calculation_analysis import _read_endpoint

            atoms = _read_endpoint(files[source].text)
            if atoms is not None and len(atoms) == len(positions):
                comparison = compare_force_positions(atoms, positions)
                if source == "POSCAR" and image.role != "internal" and scan and scan.endpoint_header is not None:
                    review = endpoint_geometry_review(
                        atoms, positions, scan.endpoint_header, final_cycle, comparison,
                    )
        except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError, IndexError):
            pass  # Optional geometry dependencies must not hide independent energy records.
    if scan:
        fatal_markers = scan.fatal_markers
        fatal_status = "observed" if fatal_markers else "none_observed" if scan.complete else "unknown"
        if scan.complete:
            required_accuracy = "reached" if _accuracy_marker(final_cycle) else "not_reached"
        else:
            required_accuracy = "unknown"
    else:
        required_accuracy = _required_accuracy(outcar, final_cycle)
        fatal_markers, fatal_status = _runtime_fatals(outcar)
    local_moments, local_moments_status = _parse_local_moments(
        outcar,
        structure,
        final_cycle,
    )
    blockers: list[str] = []
    if scan and not scan.sha256:
        blockers.append("outcar_stream_unreadable_or_changed")
    if scan and scan.multiple_runs:
        blockers.append("outcar_contains_multiple_runs")
    if ionic_step is None:
        blockers.append("oszicar_has_no_ionic_step")
    elif oszicar_energy is None or oszicar_e0 is None:
        blockers.append("oszicar_last_ionic_step_invalid")
    if iterations and ionic_step is not None and iterations[-1].lstrip("0") != str(ionic_step):
        blockers.append("oszicar_outcar_step_mismatch")
    if pending:
        blockers.append("oszicar_newer_electronic_cycle_pending")
    # Ionic stopping criteria and a complete timing footer cannot clear a
    # failed SCF. final_cycle starts at the last observed electronic iteration.
    # In compact unnumbered logs the SCF stop precedes its force table.
    # Exclude markers preceding the previous table, not the final one.
    scf_scope = final_cycle
    if not iterations and final_cycle.count("TOTAL-FORCE") > 1:
        scf_scope = "TOTAL-FORCE".join(final_cycle.rsplit("TOTAL-FORCE", 2)[1:])
    stop = scan.last_electronic_stop if scan and outcar_step else electronic_stop(scf_scope.splitlines())
    if stop == "failure_reported":
        blockers.append("outcar_final_electronic_failure")
    if final_energy is None:
        blockers.append("no_final_energy_observed")
    if max_force is None:
        blockers.append("outcar_tail_has_no_complete_force_block")
    if required_accuracy == "unknown":
        blockers.append("outcar_truncated_before_required_accuracy_evidence")
    elif image.role == "internal" and required_accuracy != "reached":
        blockers.append("internal_image_accuracy_not_reached")
    if (boundaries or force_heading or "TOTEN" in tail) and outcar_energy is None:
        blockers.append("latest_cycle_energy_missing")
    # OSZICAR F is free energy (TOTEN). E0 is a separate extrapolation.
    if outcar_energy is not None and oszicar_energy is not None and not oszicar_matches(outcar_energy, oszicar_energy):
        blockers.append("oszicar_outcar_energy_mismatch")
    if sigma and (sigma0 is None or (oszicar_e0 is not None and not oszicar_matches(sigma0, oszicar_e0))):
        blockers.append("oszicar_outcar_sigma0_mismatch")
    if fatal_status == "unknown":
        blockers.append("outcar_truncated_before_runtime_fatal_evidence")
    if fatal_markers:
        blockers.append("runtime_fatal_markers_observed")
    if structure is None:
        blockers.append("no_complete_poscar_or_contcar_structure")
    if image.role != "internal" and not outcar_text and not oszicar_text and structure is not None:
        blockers = ["endpoint_output_missing"]
    optimizer_max = None
    tangent = None
    if image.role == "internal" and iterations and (
        final_cycle.count("TOTAL-FORCE") > 1 or (scan and scan.duplicate_force_table)
    ):
        blockers.append("duplicate_ionic_force_table")
    if image.role == "internal" and scan and scan.complete and "NEB:" not in tail:
        blockers.append("neb_optimizer_summary_missing")
    if image.role == "internal" and max_force is not None and "NEB:" in tail:
        summary = optimizer_summary(tail)
        if summary is not None:
            optimizer_max = summary[1]
        elif re.search(r"(?m)^[ \t]*FORCES:[ \t]*max atom\b", tail):
            blockers.append("neb_optimizer_summary_invalid")
        elif iterations:
            blockers.append("neb_optimizer_summary_missing")
        if projection := tangent_projection(tail):
            tangent = projection[1]
        elif "projections on to tangent" in tail:
            blockers.append("neb_tangent_projection_invalid")
        elif scan and scan.complete:
            blockers.append("neb_tangent_projection_missing")
        # A missing file is not a contradictory footer. Preserve independent
        # printed OUTCAR forces only for a numbered single-run observation;
        # the missing-OSZICAR blocker and its null ionic_step remain intact.
        standalone = outcar_step is not None and not (oszicar and oszicar.exists)
        if any(b.startswith("oszicar_") or b in {"duplicate_ionic_force_table", "latest_cycle_energy_missing"}
               for b in blockers if not (standalone and b == "oszicar_has_no_ionic_step")):
            optimizer_max = tangent = None
    return VaspNebImageObservation(
        image_id=image.image_id,
        role=image.role,
        requested_workdir=image.requested_workdir,
        resolved_workdir=image.resolved_workdir,
        ionic_step=ionic_step,
        outcar_ionic_step=outcar_step,
        final_energy_ev=final_energy,
        energy_sigma0_ev=sigma0,
        max_force_ev_per_ang=max_force,
        neb_optimizer_max_force_ev_per_ang=optimizer_max,
        tangent_force_ev_per_ang=tangent,
        required_accuracy=required_accuracy,
        electronic_stop=stop,
        contcar_force_frame=comparison if source == "CONTCAR" else None,
        endpoint_geometry_review=review,
        poscar_force_frame=comparison if source == "POSCAR" else None,
        runtime_fatal_markers=fatal_markers,
        runtime_fatal_status=fatal_status,
        structure=structure,
        local_moments=local_moments,
        local_moments_status=local_moments_status,
        parser_blockers=tuple(blockers),
    )


def _parse_latest_oszicar(text: str) -> tuple[int | None, float | None, float | None, bool]:
    """Retain the last observed step but never fall back past a torn ionic footer."""
    pending = False
    for line in reversed(text.splitlines(keepends=True)):
        if re.match(r"^\s*(DAV|RMM|CG|CGA)\s*:", line):
            pending = True
        else:
            try:
                footer = ionic_footer(line)
            except ValueError:
                return None, None, None, pending
            if footer is not None:
                if not line.endswith("\n"):
                    return footer[0], None, None, pending
                return *footer, pending
    return None, None, None, pending


def _parse_last_complete_force(
    text: str,
    *,
    expected_atom_count: int | None,
    positions: list[tuple[float, ...]],
) -> float | None:
    if expected_atom_count is None:
        return None
    last_block: list[float] | None = None
    current: list[float] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "TOTAL-FORCE" in line.upper():
            last_block = None
            positions.clear()
            current = []
            continue
        if current is None:
            continue
        if not line or not line.strip("-"):
            continue
        if line.lower().startswith("total drift"):
            if len(current) == expected_atom_count:
                last_block = current
            current = None
            continue
        fields = line.split()
        if len(fields) != 6 or not all(_NUMBER_PATTERN.fullmatch(field) for field in fields):
            current = None
            continue
        values = [float(field) for field in fields]
        norm = math.hypot(*values[-3:])
        if not math.isfinite(norm) or not all(map(math.isfinite, values)):
            current = None
            continue
        current.append(norm)
        positions.append(tuple(values[:3]))
    if last_block:
        return max(last_block)
    return None


def _accuracy_marker(text: str) -> bool:
    return bool(re.search(r"(?im)^[ \t]*reached required accuracy\b", text))


def _required_accuracy(outcar: VaspNebParserFile | None, final_cycle: str) -> RequiredAccuracyState:
    if outcar is None or not outcar.exists:
        return "unknown"
    if _accuracy_marker(final_cycle):
        return "reached"
    return "unknown" if outcar.truncated else "not_reached"


def _runtime_fatals(
    outcar: VaspNebParserFile | None,
) -> tuple[tuple[str, ...], RuntimeFatalState]:
    if outcar is None or not outcar.exists:
        return (), "unknown"
    markers = _fatal_markers(outcar.text)
    if markers:
        return markers, "observed"
    if outcar.truncated:
        return (), "unknown"
    return (), "none_observed"


def _select_structure(
    files: dict[str, VaspNebParserFile], *, endpoint: bool,
) -> VaspStructureFingerprint | None:
    # The fixed path and project receipts use endpoint POSCARs. A nearby
    # CONTCAR may come from an unrelated endpoint optimization.
    order: tuple[Literal["POSCAR", "CONTCAR"], ...] = ("POSCAR", "CONTCAR") if endpoint else ("CONTCAR", "POSCAR")
    for name in order:
        item = files.get(name)
        if item is None or not item.exists or item.truncated:
            continue
        parsed = parse_neb_structure_fingerprint(item.text, source_file=name)
        if parsed is not None:
            return parsed
    return None


def parse_neb_structure_fingerprint(
    text: str,
    *,
    source_file: Literal["POSCAR", "CONTCAR"],
) -> VaspStructureFingerprint | None:
    lines = [line.strip() for line in text.splitlines()]
    try:
        scaled_lattice(lines[1], lines[2:5])
        scale = _float_row(lines[1])
        lattice = tuple(_float_row(lines[index])[:3] for index in range(2, 5))
        if len(scale) not in {1, 3} or any(len(row) != 3 for row in lattice):
            return None
        species = tuple(lines[5].split())
        counts = tuple(int(value) for value in lines[6].split())
        if not species or len(species) != len(counts) or any(count <= 0 for count in counts):
            return None
        cursor = 7
        selective_dynamics = lines[cursor].casefold().startswith("s")
        if selective_dynamics:
            cursor += 1
        raw_mode = lines[cursor].casefold().split()[0]
        if raw_mode not in ("d", "direct", "c", "cartesian", "k", "kartesian"):
            return None
        coordinate_mode: Literal["direct", "cartesian"] = (
            "direct" if raw_mode.startswith("d") else "cartesian"
        )
        cursor += 1
        atom_count = sum(counts)
        coordinate_lines = lines[cursor : cursor + atom_count]
        if len(coordinate_lines) != atom_count:
            return None
        coordinates = []
        selective_flags = []
        for line in coordinate_lines:
            parts = line.split()
            if len(parts) < 3:
                return None
            position = tuple(float(value) for value in parts[:3])
            if not all(math.isfinite(value) for value in position):
                return None
            coordinates.append(position)
            if selective_dynamics:
                if len(parts) < 6 or any(flag.upper() not in ("T", "F") for flag in parts[3:6]):
                    return None
                selective_flags.append(tuple(value.upper() for value in parts[3:6]))
        species_order = tuple(
            symbol for symbol, count in zip(species, counts, strict=True) for _ in range(count)
        )
    except (IndexError, ValueError):
        return None
    cell_payload = {"scale": scale, "lattice": lattice}
    species_payload = {"species_order": species_order}
    structure_payload = {
        "cell": cell_payload,
        "species_order": species_order,
        "coordinate_mode": coordinate_mode,
        "coordinates": coordinates,
        "selective_dynamics": selective_dynamics,
        "selective_flags": selective_flags,
    }
    return VaspStructureFingerprint(
        source_file=source_file,
        atom_count=atom_count,
        species=species,
        counts=counts,
        coordinate_mode=coordinate_mode,
        selective_dynamics=selective_dynamics,
        cell_representation_sha256=_sha256_json(cell_payload),
        species_order_sha256=_sha256_json(species_payload),
        structure_representation_sha256=_sha256_json(structure_payload),
    )


def _parse_local_moments(
    outcar: VaspNebParserFile | None,
    structure: VaspStructureFingerprint | None,
    final_cycle: str,
) -> tuple[tuple[VaspLocalMoment, ...], LocalMomentsState]:
    if outcar is None or not outcar.exists:
        return (), "unknown"
    tables: list[tuple[list[tuple[int, float, float, float, float]], bool]] = []
    lines = final_cycle.splitlines()
    for index, line in enumerate(lines):
        if "magnetization (x)" not in line.casefold():
            continue
        rows: list[tuple[int, float, float, float, float]] = []
        terminated = False
        for candidate in lines[index + 1 :]:
            stripped = candidate.strip()
            terminator = re.fullmatch(
                rf"tot\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})",
                stripped,
                flags=re.IGNORECASE,
            )
            if rows and terminator:
                terminated = all(
                    math.isfinite(float(terminator.group(item))) for item in range(1, 5)
                )
                break
            if rows and stripped.casefold().startswith("tot"):
                break
            match = re.match(
                rf"^\s*(\d+)\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s*$",
                candidate,
            )
            if match:
                s_value, p_value, d_value, total = (
                    float(match.group(item)) for item in range(2, 6)
                )
                values = (s_value, p_value, d_value, total)
                if all(math.isfinite(value) for value in values):
                    rows.append((int(match.group(1)), s_value, p_value, d_value, total))
            elif rows and stripped and set(stripped) != {"-"}:
                break
        if rows:
            tables.append((rows, terminated))
    if not tables:
        return (
            (),
            "unknown" if outcar.truncated else "missing",
        )
    rows, terminated = tables[-1]
    species_order = (
        tuple(
            symbol
            for symbol, count in zip(structure.species, structure.counts, strict=True)
            for _ in range(count)
        )
        if structure is not None
        else ()
    )
    moments = tuple(
        VaspLocalMoment(
            atom_index=atom_index,
            species=species_order[atom_index - 1] if 0 < atom_index <= len(species_order) else None,
            s=s_value,
            p=p_value,
            d=d_value,
            total=total,
        )
        for atom_index, s_value, p_value, d_value, total in rows
    )
    expected_count = structure.atom_count if structure is not None else None
    complete = (
        terminated
        and expected_count is not None
        and len(moments) == expected_count
        and all(moment.atom_index == index for index, moment in enumerate(moments, start=1))
    )
    return moments, ("observed" if complete else "incomplete")


def _float_row(line: str) -> tuple[float, ...]:
    values = tuple(float(value) for value in line.split())
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite or empty numeric row")
    return values


def _finite_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _sha256_json(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
