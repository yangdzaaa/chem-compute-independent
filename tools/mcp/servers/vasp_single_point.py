"""Bridge a project VASP structure to the existing fixed-cell single-point protocol."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chem_compute_core.project_engine import project_source
from pydantic import BaseModel, ConfigDict, Field

Json = dict[str, Any]


class VaspGeometry(BaseModel):
    """Explicit confirmation of three periodic axes, not inferred from a vacuum gap."""

    model_config = ConfigDict(extra="forbid", strict=True)
    vasp_path: str = Field(min_length=1, max_length=4096, description="Project POSCAR or CONTCAR.")
    periodic_boundary_flags: list[bool] = Field(min_length=3, max_length=3)
    sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


class VaspSnapshotGeometry(BaseModel):
    """Reuse the reviewed inline geometry without reading the original directory."""

    model_config = ConfigDict(extra="forbid", strict=True)
    poscar_content: str = Field(min_length=1, max_length=1024 * 1024)
    expected_structure_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    recovery_frame: Json
    periodic_boundary_flags: list[bool] = Field(min_length=3, max_length=3)


def with_vasp_geometry(schema: Json) -> Json:
    """Extend only prepare/run at the MCP boundary. Keep ordinary Protocol unchanged."""
    from servers.vasp_force_identity import recovery_frame_schema

    defs = schema["$defs"]
    reference = VaspGeometry.model_json_schema()
    reference["properties"]["periodic_boundary_flags"]["items"] = {"const": True}
    defs["VaspGeometry"] = reference
    snapshot = VaspSnapshotGeometry.model_json_schema()
    snapshot["properties"]["periodic_boundary_flags"]["items"] = {"const": True}
    snapshot["properties"]["recovery_frame"] = recovery_frame_schema()
    defs["VaspSnapshotGeometry"] = snapshot
    inline = {"$ref": "#/$defs/VaspSnapshotGeometry"}
    protocol = defs["Protocol"]
    single = {"type": "string", "const": "single_point"}
    defs["VaspSinglePoint"] = {
        **protocol, "title": "VaspSinglePoint",
        "properties": {
            **protocol["properties"], "task": single,
            "geometry": {"anyOf": [
                {"$ref": "#/$defs/VaspGeometry", "required": ["sha256"],
                 "properties": {"sha256": {"type": "string"}}},
                inline,
            ]},
        },
    }
    defs["VaspGeometryPreview"] = {
        "type": "object", "additionalProperties": False, "required": ["task", "geometry", "method"],
        "description": "Geometry-only preview. Supply just the engine. No input hash or run.",
        "properties": {
            "task": single, "geometry": {"anyOf": [{"$ref": "#/$defs/VaspGeometry"}, inline]},
            "method": {"type": "object", "additionalProperties": False, "required": ["engine"],
                       "properties": {"engine": {"enum": ["qe", "cp2k"]}}},
        },
    }
    for name in ("Prepare", "Run"):
        props = defs[name]["properties"]
        variants = [props["protocol"], {"$ref": "#/$defs/VaspSinglePoint"}]
        if name == "Prepare":
            variants.append({"$ref": "#/$defs/VaspGeometryPreview"})
        props["protocol"] = {"anyOf": variants}
    return schema


def _prepare_review(engine: str, symbols: list[str]) -> Json:
    """Fields relative to protocol, not a runnable request or a guessed method."""
    fields = ["expected_version", "method_ref", "method.cutoff_ry"]
    if engine == "qe":
        fields += ["method.density_cutoff_ry"]
        per_kind = ["mass_amu", "potential.path", "potential.sha256"]
    else:
        fields += [
            "method.relative_cutoff_ry", "method.basis.path", "method.basis.sha256",
            "method.potential.path", "method.potential.sha256",
        ]
        per_kind = ["basis", "potential"]
    fields.extend(f"method.kinds.{s}.{key}" for s in dict.fromkeys(symbols) for key in per_kind)
    return {
        "operation": "prepare", "task": "single_point", "engine": engine,
        "geometry_from": "geometry_source.geometry",
        "required_protocol_fields_to_supply": fields,
        "units": {"cell_and_positions": "angstrom", "cutoffs": "Ry", **({"mass": "amu"} if engine == "qe" else {})},
        "confirm_applicability": ["three_periodic_axes", "fixed_cell", "closed_shell", "PBE", "Gamma_only"],
    }


def resolve_single_point(
    arguments: Json, root: Path, check_path: Callable[[Path], None],
) -> tuple[Json | None, Json]:
    from ase import Atoms
    from chem_compute_md.aimd_local_input import Geometry
    from chem_compute_md.aimd_local_run import _read

    from servers.structure_poscar import _parse_poscar_bytes

    protocol = arguments["protocol"]
    method = protocol.get("method")
    if (arguments.get("operation") not in ("prepare", "run") or protocol.get("task") != "single_point"
            or arguments.get("continuation") is not None or not isinstance(method, dict)
            or method.get("engine") not in ("qe", "cp2k")):
        raise ValueError("VASP structure references are for fresh QE or CP2K single points only")
    raw = protocol["geometry"]
    snapshot = "recovery_frame" in raw
    ref = VaspSnapshotGeometry.model_validate(raw) if snapshot else VaspGeometry.model_validate(raw)
    if not all(ref.periodic_boundary_flags):
        raise ValueError("local single points require three explicitly confirmed periodic axes")
    preview = arguments["operation"] == "prepare" and set(method) == {"engine"}
    if preview and (
        set(arguments) - {"project_root", "operation", "protocol", "continuation"}
        or set(protocol) != {"geometry", "task", "method"}
    ):
        raise ValueError("geometry-only preview expects only task, geometry and method.engine")
    if isinstance(ref, VaspSnapshotGeometry):
        from servers.vasp_force_identity import matches_recovery_frame

        data = ref.poscar_content.encode()
        selection = ref.model_dump()
        if len(data) > 1024 * 1024 or not matches_recovery_frame(selection, hashlib.sha256(data).hexdigest()):
            raise ValueError("recovery_frame_mismatch")
        parsed = _parse_poscar_bytes(data)
    else:
        if not preview and not ref.sha256:
            raise ValueError("pin geometry.sha256 from a geometry preview before preparing or running")
        source = project_source({"project_root": root}, ref.vasp_path)
        check_path(source)
        data = _read(source, 1024 * 1024)
        parsed = _parse_poscar_bytes(data, allow_velocity_block=source.name.upper() == "CONTCAR")
        digest = parsed["source_poscar_sha256"]
        if ref.sha256 and ref.sha256 != digest:
            raise ValueError("VASP source SHA-256 changed; review the geometry again")
        selection = {**ref.model_dump(), "sha256": digest}
    geometry = Geometry(symbols=parsed["atom_symbols"], cell_angstrom=parsed["lattice"],
                        positions_angstrom=parsed["cartesian"])
    build_atoms: Callable[[], Atoms] = geometry.atoms
    atoms = build_atoms()
    receipt = {
        "geometry": selection,
        **({"source_files_rechecked": False, "selected_ionic_convergence": "not_assessed"} if snapshot else {}),
        "source_coordinate_mode": parsed["coordinate_mode"],
        "symbols": geometry.symbols, "atom_order": "same_as_source",
        "cell_angstrom": atoms.cell.array.tolist(),
        "selective_free_direct": parsed["selective_flags"],
        "scope": (
            "Single point only. No ionic constraints or velocities transferred; forces are not "
            "projected. No VASP convergence, spin, charge, sampling or potential is inherited. "
            "Review periodic Gamma-only closed-shell PBE applicability. Do not compare absolute "
            "total energies between engines."
        ),
    }
    if not preview:
        return {**arguments, "protocol": {**protocol, "geometry": geometry.model_dump(mode="json")}}, receipt

    if method["engine"] == "qe":
        from chem_compute_md.aimd_sampling_export import _qe_geometry_cards

        cards: Callable[[Atoms], str] = _qe_geometry_cards
        text = cards(atoms)
        required = ["QE UPF per element with SHA-256, masses, wavefunction and density cutoffs (Ry)"]
    else:
        from ase.io import write

        stream = io.StringIO()
        write(stream, atoms, format="xyz")
        text = stream.getvalue()
        required = ["CP2K basis and potential files with SHA-256, per-element kinds and cutoffs (Ry)"]
    return None, {
        "status": "ok", "state": "geometry_preview", "execution_performed": False,
        "geometry_source": receipt, "geometry_text": text,
        "format": "qe-cards" if method["engine"] == "qe" else "xyz",
        "next": "Repeat prepare with geometry_source.geometry, expected_version, method_ref and full method.",
        "missing_method_inputs": required,
        "prepare_review": _prepare_review(method["engine"], geometry.symbols),
    }
