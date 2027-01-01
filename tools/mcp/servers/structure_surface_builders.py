"""Slab and adsorption site construction using existing scientific policies."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from chem_compute_core.file_output import write_new_text
from chem_compute_core.project_cif_io import CIF_ORDER_BLOCKER, CIF_SYMMETRY_CONFLICT
from chem_compute_core.project_structure_surface import (
    DEFAULT_LAYER_TOLERANCE_ANGSTROM,
    surface_frame,
)
from chem_mcp_shared import JsonDict

from servers.structure_candidate_identity import (
    structure_builder_candidate_payload,
    structure_candidate_selection_policy,
)
from servers.structure_geometry import adsorption_measurement_frame
from servers.structure_io import MAIN_PYTHON, ase_with_core
from servers.structure_poscar import (
    add_cartesian_atom,
    clone_structure,
    normalize_structure_order,
    parse_poscar,
    write_poscar,
)
from servers.structure_source_artifacts import file_sha256_ref, stable_json_hash
from servers.structure_surface_identity import (
    adsorption_poscar_identity_map,
    infer_slab_layers,
    normalize_adsorption_freeze_policy,
    placement_frame,
    verify_adsorption_poscar_roundtrip,
)
from servers.structure_values import safe_name


def _vacancy_placement(placement: JsonDict, slab_path: Path, slab_ref: str) -> JsonDict:
    """Replay the removal before using its parent position, never a renumbered slab row."""
    from servers.vasp_defect_source import bind

    directed = dict(placement)
    source = directed.pop("vacancy_source")
    receipt = source["builder_receipt"]
    if ({"site_indices", "local_frame"} & directed.keys()
            or receipt["operation"] != "build_defect_candidate"
            or receipt["tool_backend"] != "chem-structure.local-builder"
            or receipt["output_hash"] != slab_ref
            or not isinstance(receipt["operation_parameters"], dict)
            or receipt["operation_parameters"].get("defect_type") != "vacancy"):
        raise ValueError("placement_requires_matching_vacancy_receipt")
    bound = bind(Path.cwd(), source, slab_path.read_bytes())
    return dict(directed, site_indices=[], vacancy={
        "parent_sha256": bound["parent_sha256"], "builder_receipt_id": bound["builder_receipt_id"],
        "parent_site_index": bound["defect"]["site_index"], "removed_species": bound["defect"]["target_species"],
        "removed_position_angstrom": bound["removed_position_angstrom"],
        "bare_to_parent_indices": bound["source_indices"],
    })


def _directed_pose(
    slab: JsonDict, adsorbates: list, placement: JsonDict, surface: JsonDict, height: float
) -> tuple[str, list[list[float]], JsonDict]:
    import numpy as np
    from ase import Atoms
    from chem_compute_core.project_structure_candidates import orient_adsorbate, orient_local_pose

    indices = placement.get("site_indices")
    if (
        not isinstance(indices, list)
        or not ((indices == [] and "vacancy" in placement) or 1 <= len(indices) <= 4)
        or any(type(i) is not int or not 0 <= i < len(slab["cartesian"]) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("placement.site_indices must select 1-4 unique slab atoms")
    binding = placement.get("molecule_index")
    if type(binding) is not int or not 0 <= binding < len(adsorbates):
        raise ValueError("placement.molecule_index is outside the adsorbate")
    frame = placement_frame(
        slab["cartesian"],
        slab["lattice"],
        placement,
        height,
        surface["slab_projection_origin_angstrom"],
    )
    normal, anchor = frame["surface_normal"], frame["site_centroid"]
    symbols, positions = zip(*adsorbates, strict=True)
    molecule = Atoms(list(symbols), positions=positions)
    direction = placement.get("direction")
    if "azimuth_angles_deg" in placement:
        angle, = placement["azimuth_angles_deg"]
        orientation = orient_local_pose(molecule, binding, dict(placement, azimuth_degrees=angle), frame)
    else:
        orientation = orient_adsorbate(
            molecule,
            binding,
            placement.get("molecule_axis"),
            normal if direction == "surface_normal" else direction,
        )
    target = np.asarray(anchor) + height * np.asarray(normal)
    molecule.translate(target - molecule.positions[binding])
    site = {0: "vacancy", 1: "top", 2: "bridge", 3: "hollow", 4: "hollow"}[len(indices)]
    return (
        site,
        molecule.positions.tolist(),
        {
            "version": "chem.structure.directed_placement.v1",
            "source_site_indices": indices,
            **({"vacancy": placement["vacancy"]} if "vacancy" in placement else {}),
            "index_base": 0,
            **({"local_frame": frame} if "local_frame" in placement else {}),
            "site_centroid_angstrom": anchor,
            "binding_position_angstrom": target.tolist(),
            "height_reference": "binding_atom_above_site_centroid",
            "height_angstrom": height,
            "orientation": orientation,
        },
    )


def structure_build_slab(arguments: JsonDict, *, process_executor) -> JsonDict:
    input_path = Path(str(arguments["input_path"])).resolve()
    output_path = Path(str(arguments["output_path"])).absolute()
    miller = arguments.get("miller_index", [1, 1, 1])
    layers = arguments.get("layers", 3)
    vacuum = arguments.get("vacuum", 15.0)
    if (
        not isinstance(miller, list)
        or len(miller) != 3
        or any(type(index) is not int for index in miller)
        or not any(miller)
    ):
        raise ValueError("miller_index must be a nonzero integer triplet")
    if type(layers) is not int or layers < 1:
        raise ValueError("layers must be a positive integer")
    if type(vacuum) not in (float, int) or not math.isfinite(vacuum) or vacuum <= 0:
        raise ValueError("vacuum must be positive and finite in angstrom per side")
    frame = arguments.get("frame")
    if frame is not None and type(frame) is not int:
        raise ValueError("structure_frame_out_of_range")
    code = (
        ase_with_core()
        + """
from ase.io import read
from ase.build import surface
from ase.constraints import FixAtoms
import numpy as np
from chem_compute_core.project_constraints import constraints_from_ase, verify_constrained_export
inp, out, miller_text, layers_text, vacuum_text = sys.argv[1:6]
miller = tuple(int(part) for part in miller_text.split(","))
from ase.io.formats import filetype
import json
options = json.loads(sys.argv[6])
receipt = Path(sys.argv[7])
selection = {}
if filetype(inp) == "cif":
    from chem_compute_core.project_cif_io import select_ordered_cif
    try:
        atoms = select_ordered_cif(inp, options["frame"], options["expected_source_sha256"], selection)
    finally:
        receipt.write_text(json.dumps(selection), encoding="utf-8")
else:
    if any(option is not None for option in options.values()):
        raise ValueError("slab_frame_requires_cif")
    atoms = read(inp)
    require_ordered_ase_sites(atoms)
layers = int(layers_text)
constraints = constraints_from_ase(atoms, [str(i) for i in range(len(atoms))])
if any(not all(item["mask"]) for item in constraints):
    raise ValueError("slab_partial_constraints_require_remapping")
atoms.set_constraint()
atoms.new_array("_slab_source_index", np.arange(len(atoms)))
slab = surface(atoms, miller, layers, vacuum=float(vacuum_text))
parents = slab.arrays.pop("_slab_source_index")
if not np.array_equal(np.bincount(parents, minlength=len(atoms)), np.full(len(atoms), layers)):
    raise ValueError("slab_replication_order_mismatch")
if selection:
    if not np.array_equal(parents, np.tile(np.arange(len(atoms)), layers)):
        raise ValueError("slab_replication_order_mismatch")
    selection["output_order"] = "expanded_cell_repeated_in_order"
    receipt.write_text(json.dumps(selection), encoding="utf-8")
if constraints:
    fixed = np.flatnonzero(np.isin(parents, [int(item["site_id"]) for item in constraints]))
    slab.set_constraint(FixAtoms(indices=fixed))
slab.pbc = True  # POSCAR imposes three periodic axes, including the vacuum.
def verify(staged):
    verify_constrained_export(slab, read(staged, format="vasp"), "vasp")
write(out, slab, format="vasp", direct=True, sort=False, verify=verify)
print(f"slab atoms={len(slab)} miller={miller}")
"""
    )
    with tempfile.TemporaryDirectory(prefix="slab-cif-") as scratch:
        receipt = Path(scratch) / "selection.json"
        result = process_executor(
            command=[
                MAIN_PYTHON,
                "-c",
                code,
                str(input_path),
                str(output_path),
                ",".join(str(v) for v in miller),
                str(layers),
                str(vacuum),
                json.dumps({"frame": frame, "expected_source_sha256": arguments.get("expected_source_sha256")}),
                str(receipt),
            ],
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=[str(output_path)],
            workdir=str(output_path.parent),
            tool_id="ase-surface",
            env_id="main-python",
            side_effect_level="P2_local_file_write",
            qualification_boundary="slab candidate generation result only",
        )
        if receipt.is_file():
            result["cif_selection"] = json.loads(receipt.read_text(encoding="utf-8"))
    if result["status"] == "completed":
        result.update(
            {
                "output_path": str(output_path),
                "miller_index": miller,
                "layers": layers,
                "vacuum": vacuum,
                "vacuum_per_side_angstrom": vacuum,
                "constraint_round_trip": "verified",
            }
        )
        return result
    blockers = ["slab_generation_failed", "fallback_slab_disabled"]
    actions = [
        "retry with a verified pymatgen SlabGenerator or ASE surface configuration",
        "review Miller index, termination, layer count, and input cell before engine handoff",
    ]
    reason = result.get("stderr") or ""
    for code_name, action in {
        "multiple_structure_frames_require_explicit_frame_selection":
            "Choose a zero-based frame_index from cif_selection.frames. Retry with frame "
            "and expected_source_sha256 from cif_selection.source_sha256.",
        "structure_frame_out_of_range": "Choose a frame in cif_selection.frame_count.",
        "cif_selected_structure_invalid": "Repair the selected CIF block or select another frame.",
        "structure_has_no_frames": "Supply a CIF with atom sites and a conventional cell.",
        "cif_block_inventory_failed": "Check the CIF syntax and isolate the desired data block.",
        "cif_source_changed": "Review the changed CIF before selecting a frame again.",
        CIF_SYMMETRY_CONFLICT: "Distinct elements coincide under the supplied CIF symmetry. "
            "Review the original site rows, symmetry operations and ordering before cutting a slab.",
        "slab_frame_requires_cif": "Supply the original CIF or omit the CIF selection options.",
    }.items():
        if code_name in reason:
            blockers.append(code_name)
            actions = [action]
            break
    if CIF_ORDER_BLOCKER in reason:
        blockers.append(CIF_ORDER_BLOCKER)
        actions = ["Preserve the source CIF and supply an explicit ordered conventional cell."]
    elif "slab_partial_constraints_require_remapping" in (result.get("stderr") or ""):
        blockers.append("slab_partial_constraints_require_remapping")
        actions = [
            "Keep the constrained input. Use a separate conventional bulk reference, then "
            "define and check the intended frozen directions in the final slab basis."
        ]
    return {
        "status": "BLOCK",
        "output_path": str(output_path),
        "miller_index": miller,
        "layers": layers,
        "vacuum": vacuum,
        "blockers": blockers,
        "output_written": False,
        **({"cif_selection": result["cif_selection"]} if "cif_selection" in result else {}),
        "failure_reason": result.get("stderr") or result.get("failure_class"),
        "next_actions": actions,
        "qualification_boundary": "slab construction failed closed; no fallback slab candidate was written",
        "can_promote_to_success": False,
    }


def unique_site_requests(
    requested: list[str], *, finite: bool = False
) -> tuple[list[str], list[int]]:
    """Coalesce only aliases for the same deterministic seed within this call."""
    ranks: dict[str, int] = {}
    mapping = []
    for site in requested:
        key = site.lower()
        if finite and key == "ontop":
            key = "top"
        mapping.append(ranks.setdefault(key, len(ranks)))
    return list(ranks), mapping


def check_species_blocks(structure: JsonDict) -> None:
    # Native VASP blocks can denote different potentials even for identical symbols.
    symbols = structure["symbols"]
    if len(set(symbols)) != len(symbols) or 0 in structure["counts"]:
        raise ValueError("adsorption_requires_explicit_potential_block_mapping")


def adsorbate_input(
    path: Path, frame: int | None
) -> tuple[list[tuple[str, list[float]]], JsonDict]:
    from chem_compute_core.project_structure_io import molecular_adsorbate, selected_frame

    fmt = path.suffix.lower().lstrip(".")
    if fmt in {"xyz", "extxyz", "sdf", "mol"}:
        return molecular_adsorbate(path.read_bytes(), fmt, frame)
    selected_frame(1, frame, "single_poscar_required")
    structure = parse_poscar(path)
    check_species_blocks(structure)
    if any(not all(flags) for flags in structure["selective_flags"]):
        raise ValueError("constrained adsorbate requires explicit constraint mapping")
    atoms = list(zip(structure["atom_symbols"], structure["cartesian"], strict=True))
    return atoms, {
        "input_format": "vasp",
        "frame_index": 0,
        "frame_count": 1,
        "source_sha256": "sha256:" + structure["source_poscar_sha256"],
    }


def automatic_offsets(
    atoms: list[tuple[str, list[float]]], record: JsonDict, *, finite: bool = False
) -> list[tuple[str, list[float]]]:
    if record["input_format"] in {"xyz", "vasp"}:
        return atoms
    # Unlike a hand-positioned XYZ, an SD conformer's file origin is arbitrary.
    x, y, z = atoms[0][1]
    if finite:
        z = min(p[2] for _, p in atoms)
    return [(s, [p[0] - x, p[1] - y, p[2] - z]) for s, p in atoms]


@contextmanager
def candidate_stage(paths: list[Path], manifest: Path) -> Iterator[Path]:
    """Publish complete files exclusively, manifest last. Roll back only our own links."""
    outputs = [*paths, manifest]
    for target in outputs:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"adsorption output already exists: {target}")
    with tempfile.TemporaryDirectory(dir=manifest.parent, prefix=".ads-") as tmp:
        stage = Path(tmp)
        yield stage
        linked: list[Path] = []
        try:
            for target in outputs:
                os.link(stage / target.name, target)
                linked.append(target)
        except BaseException:
            for target in reversed(linked):
                try:
                    if os.path.samestat((stage / target.name).stat(), target.lstat()):
                        target.unlink()
                except FileNotFoundError:
                    continue
            raise


def structure_build_adsorption_sites(arguments: JsonDict) -> JsonDict:
    with ExitStack() as stack:
        return _build_adsorption_sites(arguments, stack)


def _build_adsorption_sites(arguments: JsonDict, stack: ExitStack) -> JsonDict:
    slab_path = Path(str(arguments["slab_path"])).resolve()
    adsorbate_path = Path(str(arguments["adsorbate_path"])).resolve()
    output_dir = Path(str(arguments["output_dir"])).resolve()
    slab = parse_poscar(slab_path)
    check_species_blocks(slab)
    adsorbates, record = adsorbate_input(adsorbate_path, arguments.get("adsorbate_frame"))
    if not adsorbates:
        raise ValueError("adsorbate input must contain at least one atom")
    freeze_policy = normalize_adsorption_freeze_policy(arguments.get("freeze_policy"))
    slab_source_ref = "sha256:" + slab["source_poscar_sha256"]
    adsorbate_source_ref = record["source_sha256"]
    normalized_origin = record["input_format"] not in {"xyz", "vasp"}
    site_types = [str(site) for site in arguments.get("site_types") or ["top", "bridge", "hollow"]]
    if any(site.lower() not in {"top", "bridge", "hollow"} for site in site_types):
        raise ValueError("automatic_site_requires_top_bridge_or_hollow")
    height = float(arguments.get("height", 1.8))
    if not math.isfinite(height) or height <= 0:
        raise ValueError("height must be a positive finite number in angstrom")
    placement = arguments.get("placement")
    if placement is not None and ("site_types" in arguments or not isinstance(placement, dict)):
        raise ValueError("placement requires one explicit site instead of site_types")
    if placement is not None:
        if "vacancy" in placement:
            raise ValueError("use_vacancy_source_with_original_receipt")
        if "vacancy_source" in placement:
            placement = _vacancy_placement(placement, slab_path, slab_source_ref)
    slab_source_indices = list(range(len(slab["atom_symbols"])))
    surface = None
    fixed_source_indices: set[int] = set()
    normal, _ = surface_frame(slab["lattice"])
    tilted = math.dist(normal, [0.0, 0.0, 1.0]) > 1e-10
    if (
        freeze_policy["mode"] == "bottom_layers"
        or placement is not None
        or tilted
        or normalized_origin
    ):
        surface = infer_slab_layers(
            slab,
            slab_source_indices,
            tolerance_angstrom=float(
                freeze_policy.get("layer_tolerance_angstrom", DEFAULT_LAYER_TOLERANCE_ANGSTROM)
            ),
        )
    if freeze_policy["mode"] == "bottom_layers":
        layer_count = int(freeze_policy["layer_count"])
        if layer_count > len(surface["layers"]):
            raise ValueError(
                f"freeze_policy.layer_count={layer_count} exceeds detected slab layers "
                f"({len(surface['layers'])})"
            )
        fixed_source_indices = {
            atom_index
            for layer in surface["layers"][:layer_count]
            for atom_index in layer["source_atom_indices"]
        }
    pose = None
    angles = None
    if placement is not None and {"azimuth_angles_deg", "molecule_tangent"} & placement.keys():
        angles = placement.get("azimuth_angles_deg")
        if (
            not isinstance(angles, list) or not 1 <= len(angles) <= 72
            or any(type(a) not in (float, int) or not math.isfinite(a) for a in angles)
            or "local_frame" not in placement or "molecule_tangent" not in placement
        ):
            raise ValueError("local_azimuth_scan_requires_frame_tangent_and_1_to_72_finite_angles")
        placement = dict(placement, azimuth_angles_deg=angles[:1])
    if placement is not None:
        site, directed_positions, pose = _directed_pose(
            slab, adsorbates, placement, surface, height
        )
        site_types = [site]
    else:
        adsorbates = automatic_offsets(adsorbates, record)
    if angles:
        # Retain even coincident seeds. Geometry equivalence is evaluated after
        # independent constraint, contact and periodic clearance checks.
        site_types *= len(angles)
        request_to_candidate = list(range(len(angles)))
    else:
        site_types, request_to_candidate = unique_site_requests(site_types)
    record_hash = stable_json_hash(record)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "adsorption_candidates.json"
    paths = [
        output_dir / f"POSCAR.ads_{i:02d}_{safe_name(site)}" for i, site in enumerate(site_types)
    ]
    stage = stack.enter_context(candidate_stage(paths, manifest))
    candidates = []
    if surface is None:
        horizontal, _ = adsorption_measurement_frame(slab)
    for index, site in enumerate(site_types):
        if angles and index:
            placement = dict(placement, azimuth_angles_deg=[angles[index]])
            _, directed_positions, pose = _directed_pose(slab, adsorbates, placement, surface, height)
        candidate = clone_structure(slab)
        candidate["atom_identity"] = [
            {
                "role": "substrate",
                "source_name": "slab",
                "source_sha256": slab_source_ref,
                "source_atom_index": source_index,
                "source_atom_count": len(slab_source_indices),
                "source_element": slab["atom_symbols"][source_index],
            }
            for source_index in slab_source_indices
        ]
        if surface is not None:
            for identity in candidate["atom_identity"]:
                source_index = int(identity["source_atom_index"])
                layer_id = surface["layer_by_source_index"][source_index]
                identity["layer_id"] = layer_id
                if source_index in fixed_source_indices:
                    identity["freeze_policy_layer"] = layer_id
        if pose is not None:
            shifted_adsorbates = directed_positions
        elif surface is None:
            anchor = adsorption_site_anchor(horizontal, site)
            z = max(coord[2] for coord in horizontal["cartesian"]) + height
            shifted_adsorbates = [
                [anchor[0] + coord[0], anchor[1] + coord[1], z + coord[2]]
                for _symbol, coord in adsorbates
            ]
        else:
            top_indices = surface["layers"][-1]["source_atom_indices"]
            normal = surface["surface_normal"]
            anchor = adsorption_site_anchor(
                candidate,
                site,
                top_indices=top_indices,
                surface_normal=normal,
                surface=surface,
            )
            projection_origin = float(surface["slab_projection_origin_angstrom"])
            top_projection = projection_origin + max(surface["projection_by_source_index"].values())
            unshifted = [
                [anchor[axis] + coord[axis] for axis in range(3)] for _symbol, coord in adsorbates
            ]
            lowest_adsorbate_projection = min(
                sum(coord[axis] * normal[axis] for axis in range(3)) for coord in unshifted
            )
            normal_shift = top_projection + height - lowest_adsorbate_projection
            shifted_adsorbates = [
                [coord[axis] + normal_shift * normal[axis] for axis in range(3)]
                for coord in unshifted
            ]
        for adsorbate_index, ((symbol, _coord), shifted) in enumerate(
            zip(adsorbates, shifted_adsorbates, strict=True)
        ):
            add_cartesian_atom(candidate, symbol, shifted)
            candidate["atom_identity"].append(
                {
                    "role": "adsorbate",
                    "source_name": "adsorbate",
                    "source_frame": record["frame_index"],
                    "source_record_sha256": record_hash,
                    "source_sha256": adsorbate_source_ref,
                    "source_atom_index": adsorbate_index,
                    "source_atom_count": len(adsorbates),
                    "source_element": symbol,
                }
            )
        if freeze_policy["mode"] == "bottom_layers":
            candidate["selective_dynamics"] = True
            existing_flags = candidate.get("selective_flags") or []
            if existing_flags and len(existing_flags) != len(slab_source_indices) + len(adsorbates):
                raise ValueError(
                    "selective dynamics flags must match substrate and adsorbate atom count"
                )
            existing_flags = (
                [list(flags) for flags in existing_flags[: len(slab_source_indices)]]
                if existing_flags
                else [[True, True, True] for _ in slab_source_indices]
            )
            candidate["selective_flags"] = [list(flags) for flags in existing_flags]
            candidate["selective_flags"].extend([[True, True, True] for _ in adsorbates])
            for source_index in fixed_source_indices:
                candidate["selective_flags"][source_index] = [False, False, False]
        path = stage / paths[index].name
        # POSCAR hash binds the manifest even when a linear molecule is
        # unchanged by rotation, or two requests differ by a whole turn.
        tag = f" rotation {index}" if angles else ""
        write_poscar(path, candidate, f"adsorption candidate {site}{tag}")
        normalized = normalize_structure_order(candidate)
        parsed_output = parse_poscar(path)
        identity_map, output_adsorbate_indices, output_fixed_indices = (
            adsorption_poscar_identity_map(normalized)
        )
        verification = verify_adsorption_poscar_roundtrip(
            normalized=normalized,
            parsed=parsed_output,
            poscar_path=path,
            identity_map=identity_map,
            freeze_policy=freeze_policy,
            fixed_source_indices=fixed_source_indices,
            layer_by_source_index=(surface["layer_by_source_index"] if surface else {}),
        )
        if verification["status"] != "verified":
            raise ValueError(
                "generated adsorption POSCAR failed identity/constraint verification: "
                + ", ".join(verification["blockers"])
            )
        identity_map_sha256 = stable_json_hash(
            {"poscar_sha256": file_sha256_ref(path), "atom_identity_map": identity_map}
        )
        surface_summary = (
            {
                key: value
                for key, value in surface.items()
                if key not in {"projection_by_source_index", "layer_by_source_index"}
            }
            if surface
            else None
        )
        selection_policy = structure_candidate_selection_policy(
            policy="enumerate_requested_adsorption_sites",
            candidate_rank=index,
            candidate_path=paths[index],
        )
        pose_details = {} if pose is not None else {
            "automatic_placement": {
                "version": "chem.structure.automatic_placement.v4"
                if normalized_origin
                else "chem.structure.automatic_placement.v3",
                **({"lateral_origin": "first_atom"} if normalized_origin else {}),
                "anchor_method": {
                    "top": "highest_atom",
                    "bridge": "periodic_nearest_midpoint",
                    "hollow": "periodic_voronoi_vertex",
                }[site.lower()],
                "height_reference": (
                    "lowest_atom_above_surface_normal" if surface else "xyz_origin_above_max_z"
                ),
                "site_identity_requires_review": True,
            }
        }
        if pose is not None:
            binding_index = next(
                row["poscar_index"]
                for row in identity_map
                if row["role"] == "adsorbate"
                and row["source_atom_index"] == pose["orientation"]["molecule_index"]
            )
            pose_details = {"placement": {**pose, "binding_poscar_index": binding_index}}
        candidates.append(
            structure_builder_candidate_payload(
                output_path=path,
                output_structure=candidate,
                operation="build_adsorption_candidate",
                parent_paths=[slab_path, adsorbate_path],
                parameters={
                    "site_type": site,
                    "adsorbate_record_sha256": record_hash,
                    "adsorbate_frame": record["frame_index"],
                    "height": height,
                    "freeze_policy": freeze_policy,
                    "placement": placement,
                    "automatic_placement": pose_details.get("automatic_placement"),
                },
                selection_policy=selection_policy,
                extra={
                    **pose_details,
                    "adsorbate_record": record,
                    "potcar_order": normalized["symbols"],
                    "requires_potential_and_incar_review": True,
                    "species_counts": normalized["counts"],
                    "site_type": site,
                    "path": str(paths[index]),
                    "adsorbate_indices": output_adsorbate_indices,
                    "adsorbate_indices_index_base": 0,
                    "substrate_indices": [
                        entry["poscar_index"]
                        for entry in identity_map
                        if entry["role"] == "substrate"
                    ],
                    "substrate_indices_index_base": 0,
                    "fixed_atom_indices": output_fixed_indices,
                    "fixed_atom_indices_index_base": 0,
                    "fully_fixed_atom_indices": [
                        i
                        for i in output_fixed_indices
                        if not any(parsed_output["selective_flags"][i])
                    ],
                    "partially_fixed_atom_indices": [
                        i for i in output_fixed_indices if any(parsed_output["selective_flags"][i])
                    ],
                    "freeze_policy": freeze_policy,
                    "surface_layer_analysis": surface_summary,
                    "atom_identity_map": identity_map,
                    "atom_identity_map_sha256": identity_map_sha256,
                    "constraint_verification": {
                        **verification,
                        "poscar_sha256": file_sha256_ref(path),
                        "atom_identity_map_sha256": identity_map_sha256,
                    },
                },
            )
        )
        receipt = candidates[-1]["builder_receipt"]
        receipt["output_path"] = str(paths[index])
        if receipt["parent_refs"] != [slab_source_ref, adsorbate_source_ref]:
            raise ValueError("adsorption_source_changed_during_build")
    write_new_text(
        stage / manifest.name,
        json.dumps(
            {
                "selection_policy": {
                    "policy": "enumerate_requested_adsorption_sites",
                    "dedupe_policy": "content_hash_and_operation_parameters",
                    "request_to_candidate": request_to_candidate,
                },
                "identity_schema": "chem_compute.atom_identity_map.v1",
                "candidates": candidates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "status": "ok",
        "slab_path": str(slab_path),
        "adsorbate_path": str(adsorbate_path),
        "output_dir": str(output_dir),
        "candidates": candidates,
        "manifest_path": str(manifest),
        "selection_policy": {
            "policy": "enumerate_requested_adsorption_sites",
            "dedupe_policy": "content_hash_and_operation_parameters",
            "candidate_count": len(candidates),
            "request_to_candidate": request_to_candidate,
        },
        "identity_schema": "chem_compute.atom_identity_map.v1",
        "freeze_policy": freeze_policy,
        "evidence_ceiling": "developer_tool_structure_builder_candidate_only",
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        "publication_ready": False,
    }


def read_adsorbate_atoms(path: Path) -> list[tuple[str, list[float]]]:
    return adsorbate_input(path, None)[0]


def adsorption_site_anchor(
    structure: JsonDict,
    site: str,
    *,
    top_indices: list[int] | None = None,
    surface_normal: list[float] | None = None,
    surface: JsonDict | None = None,
) -> list[float]:
    """Find one local geometric seed per requested kind, including periodic images."""
    import numpy as np
    from ase.geometry import minkowski_reduce
    from scipy.spatial import Voronoi

    lattice = np.asarray(structure["lattice"])
    normal = np.asarray(surface_normal or [0.0, 0.0, 1.0])
    xyz = np.asarray(structure["cartesian"])
    if top_indices:
        xyz = xyz[top_indices]
        if surface:
            # Unfold the entire c translation, including the lateral component.
            heights = np.array([surface["projection_by_source_index"][i] for i in top_indices])
            unfolded = heights + surface["slab_projection_origin_angstrom"]
            shifts = np.rint((unfolded - xyz @ normal) / (lattice[2] @ normal))
            xyz = xyz + shifts[:, None] * lattice[2]
    else:
        heights = xyz @ normal
        xyz = xyz[heights >= heights.max() - DEFAULT_LAYER_TOLERANCE_ANGSTROM]
    origin = xyz[np.argmax(xyz @ normal)].copy()
    if site.lower() != "top":
        # Project to the surface mesh as in pymatgen's AdsorbateSiteFinder.
        # The dual Voronoi vertex also handles fourfold square hollows without
        # choosing an arbitrary diagonal of a Delaunay face.
        reduced, _ = minkowski_reduce(lattice, pbc=[True, True, False])
        u = reduced[0] / np.linalg.norm(reduced[0])
        basis = np.array([u, np.cross(normal, u)])
        plane = reduced[:2] @ basis.T
        frac = ((xyz - origin) @ basis.T) @ np.linalg.inv(plane)
        frac -= np.rint(frac)
        shifts = np.indices((3, 3)).reshape(2, -1).T - 1
        images = (frac[:, None, :] + shifts).reshape(-1, 2) @ plane
        offsets = images[np.linalg.norm(images, axis=1) > 1e-9]
        if site.lower() == "bridge":
            choices = offsets / 2
        else:
            diagram = Voronoi(np.vstack(([0.0, 0.0], offsets)))
            region = diagram.regions[diagram.point_region[0]]
            if not region or -1 in region:
                raise ValueError("automatic_hollow_requires_bounded_surface_region")
            choices = diagram.vertices[region]
        # Resolve equal distances deterministically in the surface basis.
        xy = np.round(choices, 9)
        best = np.lexsort((xy[:, 1], xy[:, 0], np.round(np.linalg.norm(choices, axis=1), 9)))[0]
        origin += choices[best] @ basis
    if not top_indices:
        origin[2] = 0.0
    return origin.tolist()
