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
    """Physical periodicity by lattice axis, not inferred from a vacuum gap."""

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
    defs["VaspGeometry"] = VaspGeometry.model_json_schema()
    snapshot = VaspSnapshotGeometry.model_json_schema()
    snapshot["properties"]["recovery_frame"] = recovery_frame_schema()
    defs["VaspSnapshotGeometry"] = snapshot
    inline = {"$ref": "#/$defs/VaspSnapshotGeometry"}
    protocol = defs["Protocol"]
    single = {"type": "string", "const": "single_point"}
    require_mesh = {
        "if": {"properties": {"geometry": {"properties": {
            "periodic_boundary_flags": {"contains": {"const": False}},
        }}}},
        "then": {"properties": {"method": {
            "properties": {"engine": {"const": "qe"}},
            "oneOf": [
                {"required": [key], "properties": {key: {"type": kind}}}
                for key, kind in (("kpoints", "array"), ("vasp_kpoints", "object"))
            ],
        }}},
    }
    defs["VaspSinglePoint"] = {
        **require_mesh,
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
        **require_mesh,
        "type": "object", "additionalProperties": False, "required": ["task", "geometry", "method"],
        "description": "Geometry-only preview. Supply the engine and optional QE sampling. No input hash or run.",
        "properties": {
            "task": single, "geometry": {"anyOf": [{"$ref": "#/$defs/VaspGeometry"}, inline]},
            "method": {"type": "object", "additionalProperties": False, "required": ["engine"],
                       "properties": {
                           "engine": {"enum": ["qe", "cp2k"]},
                           **{k: defs["Qe"]["properties"][k] for k in ("kpoints", "kpoints_strategy", "vasp_kpoints")},
                       },
                       "if": {"properties": {"engine": {"const": "cp2k"}}},
                       "then": {"maxProperties": 1}},
        },
    }
    for name in ("Prepare", "Run"):
        props = defs[name]["properties"]
        variants = [props["protocol"], {"$ref": "#/$defs/VaspSinglePoint"}]
        if name == "Prepare":
            variants.append({"$ref": "#/$defs/VaspGeometryPreview"})
        props["protocol"] = {"anyOf": variants}
    return schema


def _prepare_review(engine: str, symbols: list[str], sampling: Json | None) -> Json:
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
        **({"qe_sampling": sampling} if sampling else {}),
        "confirm_applicability": [
            "3D_periodic_supercell", "fixed_cell", "spin_unpolarized" if engine == "qe" else "closed_shell", "PBE",
            *(["fixed_occupations_or_explicit_gaussian_smearing_ry"] if engine == "qe" else []),
            "mesh_convergence" if sampling and sampling["card"] == "automatic" else "Gamma_only",
        ],
    }


def resolve_single_point(
    arguments: Json, root: Path, check_path: Callable[[Path], None],
) -> tuple[Json | None, Json]:
    from ase import Atoms
    from chem_compute_md.aimd_local_input import Geometry, QeSampling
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
    sampling = None
    preview_fields = {"engine"}
    if method["engine"] == "qe":
        options = {k: method[k] for k in QeSampling.model_fields if k in method}
        preview_fields.update(options)
        sampling = QeSampling.model_validate(options).sampling(ref.periodic_boundary_flags)
    elif not all(ref.periodic_boundary_flags):
        raise ValueError("local CP2K single points require three explicitly confirmed periodic axes")
    preview = arguments["operation"] == "prepare" and set(method) == preview_fields
    if preview and (
        set(arguments) - {"project_root", "operation", "protocol", "continuation"}
        or set(protocol) != {"geometry", "task", "method"}
    ):
        raise ValueError("geometry-only preview expects only task, geometry, engine and optional QE sampling")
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
    geometry_type = Geometry
    preview_only = False
    if preview and method["engine"] == "qe":
        local_limit = Geometry.model_json_schema()["properties"]["symbols"]["maxItems"]
        preview_only = len(parsed["atom_symbols"]) > local_limit
        if preview_only:
            from chem_compute_md.aimd_local_input import Species, Vector

            # Bound the quadratic minimum-image check (at most 32,640 pairs).
            # Inherit all element, coordinate, cell and collision checks. This
            # type is never used to create a local protocol or an input hash.
            class QeCardGeometry(Geometry):
                symbols: list[Species] = Field(min_length=1, max_length=256)
                positions_angstrom: list[Vector] = Field(min_length=1, max_length=256)

            geometry_type = QeCardGeometry

    geometry = geometry_type(
        periodic_boundary_flags=ref.periodic_boundary_flags if not all(ref.periodic_boundary_flags) else None,
        symbols=parsed["atom_symbols"], cell_angstrom=parsed["lattice"],
        positions_angstrom=parsed["cartesian"],
    )
    build_atoms: Callable[[], Atoms] = geometry.atoms
    atoms = build_atoms()
    receipt = {
        "geometry": selection,
        **({"qe_sampling": sampling} if sampling and len(preview_fields) > 1 else {}),
        **({"source_files_rechecked": False, "selected_ionic_convergence": "not_assessed"} if snapshot else {}),
        "source_coordinate_mode": parsed["coordinate_mode"],
        "symbols": geometry.symbols, "atom_order": "same_as_source",
        "cell_angstrom": atoms.cell.array.tolist(),
        "selective_free_direct": parsed["selective_flags"],
        "scope": (
            "Single point only. No ionic constraints or velocities transferred; forces are not "
            "projected. No VASP convergence, spin, charge, sampling or potential is automatically inherited. "
            "Review spin, occupations, PBE and sampling convergence. Physical axes restrict sampling only; "
            "electrostatics remain 3D periodic. Check image interactions. Do not compare absolute "
            "total energies between engines."
        ),
    }
    if sampling and parsed["selective_dynamics"]:
        # A POSCAR mask describes direct-lattice freedoms even for Cartesian
        # position rows. Never copy it into PWscf's Cartesian if_pos flags.
        receipt["qe_source_mobility"] = {
            "source_poscar_sha256": parsed["source_poscar_sha256"],
            "periodic_boundary_flags": ref.periodic_boundary_flags,
            "symbols": geometry.symbols,
            "selective_free_direct": parsed["selective_flags"],
            "applied_to_pwscf": False,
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
    review = _prepare_review(method["engine"], geometry.symbols, sampling)
    if preview_only:
        review["local_size_blocker"] = {
            "atom_count": len(geometry.symbols), "max_atoms": local_limit,
            "scope": "full_prepare_and_run",
        }
    return None, {
        "status": "ok", "state": "geometry_preview", "execution_performed": False,
        "geometry_source": receipt, "geometry_text": text,
        "format": "qe-cards" if method["engine"] == "qe" else "xyz",
        "next": (
            "Review geometry and sampling only. This system exceeds the local atom limit even with UPFs. "
            "Use a suitable larger-system workflow without dropping atoms."
            if preview_only else
            "Repeat prepare with geometry_source.geometry, expected_version, method_ref and full method. "
            "Retain method.vasp_kpoints or any supplied method.kpoints and method.kpoints_strategy."
        ),
        "missing_method_inputs": required,
        "prepare_review": review,
    }
