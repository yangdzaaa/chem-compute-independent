"""Deterministic local staging for an already-authorized NEB continuation.

This module deliberately stops before submission authority, remote staging, or
runner dispatch.  It converts a continuation topology into the canonical NEB
input layout that those later, separately-gated stages consume.
"""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from chem_compute_core.submission_gate import SubmissionHashBinding, SubmissionInputManifest

from chem_compute_vasp.input_compile import VaspPotcarPolicyManifest


class VaspNebContinuationStagingError(ValueError):
    """Raised when a continuation cannot be transformed without ambiguity."""

    geometry_review: dict[str, Any] | None = None


@dataclass(frozen=True)
class VaspNebContinuationStagingRequest:
    source_root: Path
    staging_root: Path
    task_id: str
    neb_images: int
    submit_script_name: str


@dataclass(frozen=True)
class VaspNebContinuationImageLineage:
    image_id: str
    source_relative_path: str
    target_relative_path: str
    sha256: str


@dataclass(frozen=True)
class VaspNebContinuationStagingPlan:
    request: VaspNebContinuationStagingRequest
    staged_locator: Path
    input_manifest: SubmissionInputManifest
    image_lineage: tuple[VaspNebContinuationImageLineage, ...]
    incar_settings: dict[str, str]
    lineage_manifest: dict[str, Any]


@dataclass(frozen=True)
class VaspNebContinuationStagingReceipt:
    staged_locator: Path
    input_manifest: SubmissionInputManifest
    image_lineage: tuple[VaspNebContinuationImageLineage, ...]
    lineage_manifest_sha256: str
    already_materialized: bool


@dataclass(frozen=True)
class _PoscarFingerprint:
    symbols: tuple[str, ...]
    counts: tuple[int, ...]
    lattice: tuple[str, ...]
    selective_dynamics: tuple[tuple[bool, bool, bool], ...]
    fractional: tuple[tuple[float, ...], ...]


class VaspNebContinuationStagingService:
    """Create a content-addressed local NEB continuation input directory."""

    def plan(
        self,
        request: VaspNebContinuationStagingRequest,
    ) -> VaspNebContinuationStagingPlan:
        checked = _validate_request(request)
        source_root = _resolve_directory(checked.source_root, "continuation source root")
        staging_root = _resolve_or_prepare_staging_root(checked.staging_root)
        source_files, lineage = _collect_topology(source_root, checked.neb_images)
        incar_settings = _parse_incar(_require_scoped_file(source_root, "INCAR"))
        _validate_neb_incar(incar_settings, checked.neb_images)
        _validate_geometry_compatibility(source_files, checked.neb_images)
        step = _checkpoint_step(source_root, checked.neb_images)

        lineage_manifest = {
            "schema_version": "chem_compute_vasp.neb_continuation_staging.v1",
            "task_id": checked.task_id,
            "neb_images": checked.neb_images,
            **({"checkpoint_step": step} if step is not None else {}),
            "incar_settings": incar_settings,
            "images": [
                {
                    "image_id": item.image_id,
                    "source_relative_path": item.source_relative_path,
                    "target_relative_path": item.target_relative_path,
                    "sha256": item.sha256,
                }
                for item in lineage
            ],
            "qualification_boundary": (
                "Local continuation staging does not issue submission authority, "
                "perform remote staging, submit a scheduler job, or qualify science."
            ),
        }
        try:
            root_files = _collect_root_inputs(source_root, checked.submit_script_name)
            _validate_potcar_policy_manifest(root_files["POTCAR.manifest.json"])
        except VaspNebContinuationStagingError as exc:
            # Remote-only POTCARs need not be copied locally to review geometry.
            exc.geometry_review = {"status": "review", "images": lineage_manifest["images"],
                                   "checkpoint_step": step}
            raise
        bindings = [
            SubmissionHashBinding(label=label, sha256=_sha256_file(path))
            for label, path in root_files.items()
        ]
        bindings.extend(SubmissionHashBinding(label=item.target_relative_path, sha256=item.sha256)
                        for item in lineage)
        bindings.append(
            SubmissionHashBinding(
                label="NEB_IMAGES.manifest.json",
                sha256=sha256(_lineage_manifest_bytes(lineage_manifest)).hexdigest(),
            )
        )
        sorted_bindings = tuple(sorted(bindings, key=lambda binding: binding.label))
        by_label = {binding.label: binding.sha256 for binding in sorted_bindings}
        script_sha256 = by_label["submit.sh"]
        manifest = SubmissionInputManifest.issue(
            namespace=f"vasp-neb-continuation/{checked.task_id}",
            files=sorted_bindings,
            structure_sha256=by_label["NEB_IMAGES.manifest.json"],
            script_sha256=script_sha256,
            # Internal CONTCAR lineage becomes NN/POSCAR input, not one root restart file.
            restart_sha256=None,
        )
        staged_locator = staging_root / manifest.content_sha256
        return VaspNebContinuationStagingPlan(
            request=checked,
            staged_locator=staged_locator,
            input_manifest=manifest,
            image_lineage=lineage,
            incar_settings=incar_settings,
            lineage_manifest=lineage_manifest,
        )

    def materialize(
        self,
        plan: VaspNebContinuationStagingPlan,
    ) -> VaspNebContinuationStagingReceipt:
        target = plan.staged_locator
        if target.exists():
            _validate_staged_readback(plan, target)
            return _receipt(plan, already_materialized=True)

        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.is_symlink():
            raise VaspNebContinuationStagingError("staging_root_symlink_forbidden")
        temporary = target.parent / f".{target.name}.tmp-{uuid4().hex}"
        temporary.mkdir()
        try:
            source_root = _resolve_directory(plan.request.source_root, "continuation source root")
            root_files = _collect_root_inputs(source_root, plan.request.submit_script_name)
            source_files, _lineage = _collect_topology(source_root, plan.request.neb_images)
            if _checkpoint_step(source_root, plan.request.neb_images) != plan.lineage_manifest.get("checkpoint_step"):
                raise VaspNebContinuationStagingError("continuation_checkpoint_changed")
            for label, source in sorted({**root_files, **source_files}.items()):
                destination = temporary.joinpath(*PurePosixPath(label).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                _copy_exact(source, destination)
            manifest_path = temporary / "NEB_IMAGES.manifest.json"
            manifest_path.write_bytes(_lineage_manifest_bytes(plan.lineage_manifest))
            _validate_staged_readback(plan, temporary)
            try:
                os.rename(temporary, target)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                _validate_staged_readback(plan, target)
                return _receipt(plan, already_materialized=True)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return _receipt(plan, already_materialized=False)


def _validate_request(
    request: VaspNebContinuationStagingRequest,
) -> VaspNebContinuationStagingRequest:
    if not request.task_id.strip():
        raise VaspNebContinuationStagingError("continuation_task_id_missing")
    if type(request.neb_images) is not int or not 1 <= request.neb_images <= 32:
        raise VaspNebContinuationStagingError("continuation_neb_images_invalid")
    script = PurePosixPath(request.submit_script_name)
    if (
        script.is_absolute()
        or len(script.parts) != 1
        or script.name in {"", ".", ".."}
        or "\\" in request.submit_script_name
    ):
        raise VaspNebContinuationStagingError("continuation_submit_script_invalid")
    return VaspNebContinuationStagingRequest(
        source_root=Path(request.source_root),
        staging_root=Path(request.staging_root),
        task_id=request.task_id.strip(),
        neb_images=request.neb_images,
        submit_script_name=script.name,
    )


def _resolve_directory(path: Path, label: str) -> Path:
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise VaspNebContinuationStagingError(f"{label.replace(' ', '_')}_invalid")
    return path.resolve(strict=True)


def _resolve_or_prepare_staging_root(path: Path) -> Path:
    if not path.is_absolute() or path.is_symlink():
        raise VaspNebContinuationStagingError("staging_root_invalid")
    if path.exists() and not path.is_dir():
        raise VaspNebContinuationStagingError("staging_root_not_directory")
    return path.resolve(strict=False)


def _reject_extra_images(root: Path, count: int) -> None:
    expected = {f"{i:02d}" for i in range(count+2)}
    if any(p.name.isdigit() and p.name not in expected for p in root.iterdir()):
        raise VaspNebContinuationStagingError("continuation_image_sequence_invalid")


def _collect_topology(
    source_root: Path,
    neb_images: int,
) -> tuple[dict[str, Path], tuple[VaspNebContinuationImageLineage, ...]]:
    source_files: dict[str, Path] = {}
    lineage: list[VaspNebContinuationImageLineage] = []
    final_index = neb_images + 1
    _reject_extra_images(source_root, neb_images)
    for image_index in range(final_index + 1):
        image_id = f"{image_index:02d}"
        source_name = "POSCAR" if image_index in {0, final_index} else "CONTCAR"
        source_relative = f"{image_id}/{source_name}"
        target_relative = f"{image_id}/POSCAR"
        source = _require_scoped_file(source_root, source_relative)
        digest = _sha256_file(source)
        source_files[target_relative] = source
        lineage.append(
            VaspNebContinuationImageLineage(
                image_id=image_id,
                source_relative_path=source_relative,
                target_relative_path=target_relative,
                sha256=digest,
            )
        )
    return source_files, tuple(lineage)


def _checkpoint_step(root: Path, count: int) -> int | None:
    """Geometry-only staging is distinct from a parent with ionic logs."""
    from chem_compute_vasp.neb_band import _structure, check_terminal_geometry
    from chem_compute_vasp.neb_band_reader import read_band

    ids = [f"{i:02d}" for i in range(1, count+1)]
    if not any(os.path.lexists(root / i / name) for i in ids for name in ("OSZICAR", "OUTCAR")):
        return None
    try:
        rows = read_band(root, restart=True, history_steps=1, staging=True)["images"]
        steps = {rows[i]["history"][-1]["step"] for i in ids}
        if len(steps) != 1:
            raise ValueError("ionic_step_mismatch")
        for image in ids:
            row = rows[image]
            if row.get("terminal_positions") is not None:
                check_terminal_geometry(image, row, _structure(row["contcar"])[0])
        return int(steps.pop())
    except (OSError, ValueError, IndexError, KeyError, RuntimeError) as exc:
        raise VaspNebContinuationStagingError("continuation_checkpoint_invalid:"+str(exc)) from exc


def _collect_root_inputs(source_root: Path, submit_script_name: str) -> dict[str, Path]:
    root_inputs = {
        name: _require_scoped_file(source_root, name)
        for name in ("INCAR", "KPOINTS", "POTCAR", "POTCAR.manifest.json")
    }
    root_inputs["submit.sh"] = _require_scoped_file(source_root, submit_script_name)
    return root_inputs


def _validate_potcar_policy_manifest(path: Path) -> None:
    try:
        VaspPotcarPolicyManifest.model_validate_json(path.read_bytes())
    except (TypeError, ValueError) as exc:
        raise VaspNebContinuationStagingError(
            "continuation_potcar_policy_manifest_invalid"
        ) from exc


def _require_scoped_file(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative).parts
    candidate = root.joinpath(*parts)
    if candidate.is_symlink() or not candidate.is_file():
        raise VaspNebContinuationStagingError(f"continuation_required_file_missing:{relative}")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise VaspNebContinuationStagingError(f"continuation_path_escape:{relative}")
    if resolved != candidate:
        raise VaspNebContinuationStagingError(f"continuation_path_alias:{relative}")
    return resolved


def _parse_incar(path: Path) -> dict[str, str]:
    from chem_compute_vasp.calculation_analysis import incar_values
    from chem_compute_vasp.neb_band_reader import declared_image_count

    text = path.read_text(encoding="utf-8")
    try:
        declared_image_count(text)
    except ValueError as exc:
        raise VaspNebContinuationStagingError("continuation_incar_images_invalid") from exc
    return incar_values(text)


def _validate_neb_incar(incar: dict[str, str], neb_images: int) -> None:
    try:
        observed_images = int(incar["IMAGES"])
    except (KeyError, ValueError) as exc:
        raise VaspNebContinuationStagingError("continuation_incar_images_missing") from exc
    if observed_images != neb_images:
        raise VaspNebContinuationStagingError("continuation_incar_images_mismatch")
    required = ("SPRING", "IBRION", "POTIM", "EDIFFG", "NSW", "LWAVE", "LCHARG")
    # IOPT is a VTST extension, not a native VASP NEB parameter.
    if incar.get("IBRION") == "3" and "POTIM" in incar:
        try:
            if float(incar["POTIM"]) == 0:
                required += ("IOPT",)
        except ValueError as exc:
            raise VaspNebContinuationStagingError("continuation_invalid_potim") from exc
    missing = [key for key in required if key not in incar]
    if missing:
        raise VaspNebContinuationStagingError(
            "continuation_incar_required_setting_missing:" + ",".join(missing)
        )


def _validate_geometry_compatibility(source_files: dict[str, Path], neb_images: int) -> None:
    fingerprints = {label: _parse_poscar_fingerprint(path) for label, path in source_files.items()}
    reference = fingerprints["00/POSCAR"]
    final_label = f"{neb_images + 1:02d}/POSCAR"
    for label, fingerprint in fingerprints.items():
        if fingerprint.symbols != reference.symbols or fingerprint.counts != reference.counts:
            raise VaspNebContinuationStagingError(
                f"continuation_species_or_atom_count_mismatch:{label}"
            )
        if fingerprint.lattice != reference.lattice:
            raise VaspNebContinuationStagingError(f"continuation_lattice_mismatch:{label}")
        if fingerprint.selective_dynamics != reference.selective_dynamics:
            raise VaspNebContinuationStagingError(
                f"continuation_selective_dynamics_mismatch:{label}"
            )
        for flags, start, current in zip(
            reference.selective_dynamics, reference.fractional, fingerprint.fractional, strict=True
        ):
            if any(not free and abs(math.remainder(x - x0, 1.0)) > 2e-6
                   for free, x0, x in zip(flags, start, current, strict=True)):
                raise VaspNebContinuationStagingError(f"continuation_fixed_coordinates_changed:{label}")
    if final_label not in fingerprints:
        raise VaspNebContinuationStagingError("continuation_final_endpoint_missing")


def _parse_poscar_fingerprint(path: Path) -> _PoscarFingerprint:
    from ase.io.vasp import read_vasp

    from chem_compute_vasp.force_metrics import poscar_mask_text

    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    if len(lines) < 8:
        raise VaspNebContinuationStagingError(f"continuation_poscar_unparseable:{path.name}")
    symbols = tuple(lines[5].split())
    try:
        counts = tuple(int(value) for value in lines[6].split())
    except ValueError as exc:
        raise VaspNebContinuationStagingError(
            f"continuation_poscar_unparseable:{path.name}"
        ) from exc
    if not symbols or len(symbols) != len(counts) or any(count < 1 for count in counts):
        raise VaspNebContinuationStagingError(f"continuation_poscar_unparseable:{path.name}")
    cursor = 7
    selective_dynamics = lines[cursor].lower().startswith("s")
    if selective_dynamics:
        cursor += 1
    if cursor >= len(lines) or not lines[cursor].lower().startswith(("d", "c", "k")):
        raise VaspNebContinuationStagingError(f"continuation_poscar_unparseable:{path.name}")
    coordinate_lines = lines[cursor + 1 : cursor + 1 + sum(counts)]
    if len(coordinate_lines) != sum(counts):
        raise VaspNebContinuationStagingError(f"continuation_poscar_atom_count_invalid:{path.name}")
    try:
        atoms = read_vasp(StringIO(text))
        if not math.isfinite(atoms.cell.volume) or atoms.cell.volume <= 0:
            raise ValueError("invalid_cell")
        lattice_values = tuple(f"{v:.12g}" for v in atoms.cell.array.flat)
        fractional = tuple(tuple(row) for row in atoms.get_scaled_positions(wrap=False))
        if not all(math.isfinite(v) for row in fractional for v in row):
            raise ValueError("nonfinite_coordinates")
        flags = poscar_mask_text(text, project_lattice=True)
    except (ValueError, IndexError, KeyError, RuntimeError, TypeError, AssertionError) as exc:
        raise VaspNebContinuationStagingError(f"continuation_poscar_unparseable:{path.name}") from exc
    return _PoscarFingerprint(
        symbols=symbols,
        counts=counts,
        lattice=lattice_values,
        selective_dynamics=flags,
        fractional=fractional,
    )


def _validate_staged_readback(plan: VaspNebContinuationStagingPlan, root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise VaspNebContinuationStagingError("staged_locator_invalid")
    _reject_extra_images(root, plan.request.neb_images)
    for binding in plan.input_manifest.files:
        path = _require_scoped_file(root.resolve(strict=True), binding.label)
        if _sha256_file(path) != binding.sha256:
            raise VaspNebContinuationStagingError(f"staged_manifest_hash_mismatch:{binding.label}")
    manifest_path = _require_scoped_file(root.resolve(strict=True), "NEB_IMAGES.manifest.json")
    if (
        _sha256_file(manifest_path)
        != sha256(_lineage_manifest_bytes(plan.lineage_manifest)).hexdigest()
    ):
        raise VaspNebContinuationStagingError("staged_lineage_manifest_hash_mismatch")


def _copy_exact(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise VaspNebContinuationStagingError("staged_destination_already_exists")
    # The readback immediately before publication checks every planned hash.
    shutil.copyfile(source, destination)


def _receipt(
    plan: VaspNebContinuationStagingPlan,
    *,
    already_materialized: bool,
) -> VaspNebContinuationStagingReceipt:
    return VaspNebContinuationStagingReceipt(
        staged_locator=plan.staged_locator,
        input_manifest=plan.input_manifest,
        image_lineage=plan.image_lineage,
        lineage_manifest_sha256=sha256(_lineage_manifest_bytes(plan.lineage_manifest)).hexdigest(),
        already_materialized=already_materialized,
    )


def _sha256_file(path: Path) -> str:
    hasher = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(payload).hexdigest()


def _lineage_manifest_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"


__all__ = [
    "VaspNebContinuationImageLineage",
    "VaspNebContinuationStagingError",
    "VaspNebContinuationStagingPlan",
    "VaspNebContinuationStagingReceipt",
    "VaspNebContinuationStagingRequest",
    "VaspNebContinuationStagingService",
]
