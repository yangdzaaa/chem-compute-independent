"""Source-bound electronic observations through the existing optional VASP I/O library."""

from __future__ import annotations

import math
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from chem_compute_core.contracts import ArtifactReceipt
from chem_compute_core.local_engine_files import local_reference_path, verify_artifact_file
from chem_compute_core.log_stream import scan_text_log

OSZICAR_ELECTRONIC_CONTRACT = "chem.compute.vasp.oszicar-electronic.v1"
_FIELDS = ("E", "dE", "deps", "ncg", "rms", "rms(c)")


def _load_oszicar(path: Path) -> Any:
    from pymatgen.io.vasp.outputs import Oszicar

    return Oszicar(path)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def parse_oszicar_electronic_history(artifact: ArtifactReceipt) -> dict[str, Any]:
    """Preserve original electronic N and signed values; never infer convergence.

    Iteration groups are upstream observation groups, not certified ionic steps.
    Unsupported/incomplete headers or rows may be unavailable until the next read.
    No repaired file, synthesized header or alternate parser is used.
    """
    _check_capacity(artifact)
    groups, count = _observations(artifact, verify_artifact_file(artifact))
    return _history(artifact, groups, count)


def _history(
    artifact: ArtifactReceipt, groups: list[list[dict[str, Any]]], count: int
) -> dict[str, Any]:
    cycles = []
    for index, group in enumerate(groups, start=1):
        rows = []
        for record in group:
            rows.append(
                {
                    "N": _iteration(record),
                    **{key: _finite(record.get(key)) for key in _FIELDS},
                }
            )
        cycles.append({"record_index": index, "steps": rows})
    upstream_versions = {}
    for package in ("pymatgen", "pymatgen-core"):
        try:
            upstream_versions[package] = version(package)
        except PackageNotFoundError:
            upstream_versions[package] = "unknown"
    return {
        "schema_version": OSZICAR_ELECTRONIC_CONTRACT,
        "status": "available",
        "source_sha256": artifact.sha256.lower(),
        "upstream_versions": upstream_versions,
        "cycle_count": len(cycles),
        "electronic_step_count": count,
        "cycles": cycles,
        "scientific_qualification": "not_evaluated",
    }


def _iteration(record: dict[str, Any]) -> int | None:
    step = record.get("N")
    return step if type(step) is int and step > 0 else None


def _check_capacity(artifact: ArtifactReceipt) -> None:
    if not 0 < artifact.byte_size <= 8_000_000:
        raise ValueError("vasp_electronic_size_limit")
    if Path(artifact.uri).suffix.lower() in {".gz", ".bz2", ".xz", ".zip"}:
        raise ValueError("vasp_electronic_uncompressed_input_required")


def _observations(artifact: ArtifactReceipt, path: Path) -> tuple[list[list[dict[str, Any]]], int]:
    try:
        run = _load_oszicar(path)
    except ImportError as exc:
        raise ValueError("vasp_electronic_modeling_dependency_required") from exc
    except Exception as exc:
        raise ValueError("vasp_electronic_parse_failed") from exc
    verify_artifact_file(artifact)
    groups = run.electronic_steps
    if not groups or not any(groups):
        raise ValueError("vasp_electronic_records_missing")
    count = sum(len(group) for group in groups)
    if count > 100_000:
        raise ValueError("vasp_electronic_record_limit")
    return groups, count


def scan_cycle_ends(path: Path, consume: Callable[[str], None]) -> dict[str, Any]:
    """Compact recovery needs only the final printed N in each upstream group."""
    return scan_oszicar_history(path, consume, cycle_ends_only=True)


def scan_oszicar_history(
    path: Path, consume: Callable[[str], None], *, cycle_ends_only: bool = False,
    source_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the local ionic summary and form its electronic source receipt together.

    The initial scan both feeds the ordinary step reader and verifies the
    source while hashing. Keep the independent check after pymatgen reopens
    the file. Never reuse pre-append group boundaries or infer a missing N.
    """
    path = local_reference_path(str(path))
    source = scan_text_log(path, consume, buffer_bytes=131_072)
    if source_info is not None:
        source_info.update(source)
    if not source["source_unchanged"]:
        return {"reason": "artifact_hash_mismatch_or_source_changed"}
    artifact = ArtifactReceipt(
        artifact_id="vasp.oszicar.electronic", uri=str(path), sha256=source["source_sha256"],
        byte_size=source["source_bytes"], media_type="text/plain", role="output",
    )
    try:
        _check_capacity(artifact)
        groups, count = _observations(artifact, path)
    except (ValueError, OSError) as exc:
        return {"reason": str(exc)}
    if not cycle_ends_only:
        return _history(artifact, groups, count)
    return {
        "source_sha256": artifact.sha256,
        "_cycle_ends": [_iteration(group[-1]) for group in groups if group],
    }
