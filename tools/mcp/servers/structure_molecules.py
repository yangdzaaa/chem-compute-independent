"""Optional molecular tools and isolated RDKit bridge."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

from chem_compute_core.file_output import write_new_text
from chem_compute_core.project_structure_surface import DEFAULT_LAYER_TOLERANCE_ANGSTROM
from chem_mcp_shared import JsonDict

from servers.structure_io import MAIN_PYTHON
from servers.structure_poscar import parse_poscar
from servers.structure_surface_builders import (
    read_adsorbate_atoms,
    structure_build_adsorption_sites,
)
from servers.structure_values import (
    read_single_xyz,
    read_xyz_frames,
    safe_name,
    structure_boundary,
    write_xyz_frame,
)


def structure_from_smiles(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("from_smiles", arguments, process_executor=process_executor)


def structure_from_pubchem(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("from_pubchem", arguments, process_executor=process_executor)


def structure_conformer_search(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("conformer_search", arguments, process_executor=process_executor)


def structure_mmff_optimize(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("mmff_optimize", arguments, process_executor=process_executor)


def structure_check_bond_lengths(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("check_bond_lengths", arguments, process_executor=process_executor)


def structure_check_clashes(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("check_clashes", arguments, process_executor=process_executor)


def structure_check_connectivity(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("check_connectivity", arguments, process_executor=process_executor)


def structure_align_atom_order(arguments: JsonDict, *, process_executor) -> JsonDict:
    return run_rdkit_bridge("align_atom_order", arguments, process_executor=process_executor)


def structure_align_qst_endpoints(arguments: JsonDict, *, process_executor) -> JsonDict:
    output_dir = Path(str(arguments["output_dir"])).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for key, name, mapping_key in [
        ("reactant_path", "reactant.xyz", None),
        ("product_path", "product.xyz", "product_atom_mapping"),
        ("ts_guess_path", "ts_guess.xyz", "ts_guess_atom_mapping"),
    ]:
        if arguments.get(key):
            target = output_dir / name
            bridge_arguments = {
                "reference_path": arguments["reactant_path"],
                "target_path": arguments[key],
                "output_path": str(target),
            }
            if key == "reactant_path":
                bridge_arguments["atom_mapping"] = list(
                    range(len(read_single_xyz(Path(arguments[key]))))
                )
            elif mapping_key and arguments.get(mapping_key) is not None:
                bridge_arguments["atom_mapping"] = arguments[mapping_key]
            payload = run_rdkit_bridge(
                "align_atom_order", bridge_arguments, process_executor=process_executor
            )
            if key == "reactant_path":
                payload["mapping_basis"] = "same_reference_source_identity"
            outputs.append(payload)
    blockers = [item for item in outputs if item.get("status") == "BLOCK"]
    return structure_boundary(
        {"output_dir": str(output_dir), "outputs": outputs},
        status="BLOCK" if blockers else "ok",
        side_effect_level="P2_local_file_write",
    )


def structure_extract_scan_endpoint(arguments: JsonDict) -> JsonDict:
    trajectory = Path(str(arguments["trajectory_path"])).resolve()
    output = Path(str(arguments["output_path"])).absolute()
    frames = read_xyz_frames(trajectory)
    frame_index = arguments.get("frame_index", -1)
    if type(frame_index) is not int or not -len(frames) <= frame_index < len(frames):
        raise ValueError("frame_index outside XYZ trajectory")
    frame = frames[frame_index]
    write_xyz_frame(output, frame)
    return structure_boundary(
        {
            "trajectory_path": str(trajectory),
            "output_path": str(output),
            "frame_index": frame_index,
            "resolved_frame_index": frame_index % len(frames),
            "frame_count": len(frames),
        },
        status="ok",
        side_effect_level="P2_local_file_write",
    )


def structure_displace_along_imaginary_mode(arguments: JsonDict) -> JsonDict:
    structure_path = Path(str(arguments["structure_path"])).resolve()
    output_path = Path(str(arguments["output_path"])).absolute()
    atoms = read_single_xyz(structure_path)
    vectors = arguments.get("mode_vectors") or []
    amplitude = float(arguments.get("amplitude", 0.1))
    if not math.isfinite(amplitude) or any(
        len(vector) != 3 or not all(map(math.isfinite, vector)) for vector in vectors
    ):
        raise ValueError("expected finite amplitude and Cartesian XYZ triples")
    if len(vectors) != len(atoms):
        return structure_boundary(
            {
                "blockers": ["mode_vector_count_mismatch"],
                "atom_count": len(atoms),
                "vector_count": len(vectors),
            },
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    displaced = []
    for (symbol, coord), vector in zip(atoms, vectors, strict=True):
        displaced.append(
            (
                symbol,
                [
                    coord[0] + amplitude * float(vector[0]),
                    coord[1] + amplitude * float(vector[1]),
                    coord[2] + amplitude * float(vector[2]),
                ],
            )
        )
    write_xyz_frame(output_path, displaced)
    return structure_boundary(
        {"output_path": str(output_path), "atom_count": len(displaced), "amplitude": amplitude},
        status="ok",
        side_effect_level="P2_local_file_write",
    )


def structure_build_reaction_complex(arguments: JsonDict) -> JsonDict:
    fragments = [Path(str(path)).resolve() for path in arguments.get("fragment_paths") or []]
    if len(fragments) < 2:
        return structure_boundary(
            {"blockers": ["at_least_two_fragments_required"]},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    if "periodic_search" in arguments:
        try:
            return _periodic_complex(arguments, fragments)
        except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
            return structure_boundary({"blockers":[str(exc)]},status="BLOCK",side_effect_level="P0_readonly")
    separation = float(arguments.get("separation") or 3.0)
    output_path = Path(str(arguments["output_path"])).absolute()
    combined = []
    offset = 0.0
    for fragment in fragments:
        atoms = read_single_xyz(fragment)
        for symbol, coord in atoms:
            combined.append((symbol, [coord[0] + offset, coord[1], coord[2]]))
        offset += separation
    write_xyz_frame(output_path, combined)
    return structure_boundary(
        {
            "output_path": str(output_path),
            "atom_count": len(combined),
            "fragment_count": len(fragments),
        },
        status="ok",
        side_effect_level="P2_local_file_write",
    )


def _periodic_complex(arguments: JsonDict, fragments: list[Path]) -> JsonDict:
    from io import StringIO

    from ase.io import read, write
    from chem_compute_ml.adsorption_packing import search_cell

    if "separation" in arguments:
        raise ValueError("periodic_search_uses_explicit_heights_instead_of_separation")
    policy = arguments["periodic_search"]
    slab = read(policy["slab_path"], format="vasp")
    molecules = [read(path) for path in fragments]
    repeat = policy.get("repeat", [1, 1, 1])
    if len(repeat) != 3 or repeat[2] != 1 or any(type(n) is not int or n < 1 for n in repeat):
        raise ValueError("lateral_positive_repeat_required")
    report, candidate = search_cell(slab, molecules, policy)
    result = {"primary": report, "policy": policy, "reference_recalculation_required": False}
    if repeat != [1, 1, 1]:
        slab = slab.repeat(repeat)
        expanded, candidate = search_cell(slab, molecules, policy)
        result.update(
            expanded=expanded,
            reference_recalculation_required=True,
            reference_scope="recompute clean reference and check k mesh for the expanded cell",
        )
    if candidate is None:
        return structure_boundary(
            {**result, "blockers": ["no_sampled_pose_passed"]},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    # One contiguous POSCAR block per element, even for an oxide sharing
    # oxygen with both fragments. Map every role through the same permutation.
    symbols = candidate.get_chemical_symbols()
    order = [i for element in dict.fromkeys(symbols) for i, s in enumerate(symbols) if s == element]
    inverse = {source: dest for dest, source in enumerate(order)}
    candidate = candidate[order]
    result["slab_indices"] = [inverse[i] for i in range(len(slab))]
    split = len(slab) + len(molecules[0])
    result["fragments"] = [
        [inverse[i] for i in group]
        for group in (range(len(slab), split), range(split, len(candidate)))
    ]
    output = Path(arguments["output_path"]).absolute()
    buffer = StringIO()
    write(buffer, candidate, format="vasp", direct=True, sort=False)
    write_new_text(output, buffer.getvalue())
    return structure_boundary(
        {
            **result,
            "output_path": str(output),
            "atom_count": len(candidate),
            "output_format": "vasp",
            "fragment_count": 2,
        },
        status="ok",
        side_effect_level="P2_local_file_write",
    )


def structure_build_surface_adsorbate(arguments: JsonDict) -> JsonDict:
    slab_path = Path(str(arguments["slab_path"])).resolve()
    adsorbate_path = Path(str(arguments["adsorbate_path"])).resolve()
    output_dir = Path(str(arguments["output_dir"])).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if slab_path.suffix.lower() != ".xyz":
        return structure_build_adsorption_sites(arguments)

    slab_atoms = read_single_xyz(slab_path)
    adsorbate_atoms = read_adsorbate_atoms(adsorbate_path)
    site_types = [str(site) for site in arguments.get("site_types") or ["top"]]
    height = float(arguments.get("height", 1.8))
    if not math.isfinite(height) or height <= 0:
        raise ValueError("height must be finite and positive")
    top = max(range(len(slab_atoms)), key=lambda i: slab_atoms[i][1][2])
    x, y, top_z = slab_atoms[top][1]
    layer = sorted(
        (i for i, (_, point) in enumerate(slab_atoms) if top_z - point[2] <= DEFAULT_LAYER_TOLERANCE_ANGSTROM),
        key=lambda i: math.dist(slab_atoms[i][1][:2], (x,y)),
    )
    anchors = {"top": [top], "ontop": [top]}
    if len(layer) >= 2:
        bridge = layer[:2]
        anchors["bridge"] = bridge
        bx, by, _ = slab_atoms[bridge[1]][1]
        for i in layer[2:]:
            cx, cy, _ = slab_atoms[i][1]
            if abs((bx-x)*(cy-y) - (by-y)*(cx-x)) > 1e-8:
                anchors["hollow"] = [*bridge,i]
                break
    if any(site.lower() not in anchors for site in site_types):
        raise ValueError("unknown site or insufficient distinct non-collinear top-layer atoms")
    manifest = output_dir / "surface_adsorbate_candidates.json"
    paths = [output_dir / f"surface_adsorbate_{i:02d}_{safe_name(site)}.xyz" for i,site in enumerate(site_types)]
    for output in [manifest,*paths]:
        if output.exists() or output.is_symlink():
            raise FileExistsError(str(output))
    candidates = []
    for index, site in enumerate(site_types):
        selected = anchors[site.lower()]
        anchor = [sum(slab_atoms[i][1][axis] for i in selected)/len(selected) for axis in (0,1)]
        combined = [(symbol, list(coord)) for symbol, coord in slab_atoms]
        for symbol, coord in adsorbate_atoms:
            combined.append(
                (symbol, [anchor[0] + coord[0], anchor[1] + coord[1], top_z + height + coord[2]])
            )
        path = paths[index]
        write_xyz_frame(path, combined)
        candidates.append(
            {
                "site_type": site,
                "path": str(path),
                "format": "xyz",
                "site_indices": selected,
                "placement_policy": "xyz_top_layer_neighbours.v1",
                "height_reference": "xyz_origin_above_max_z",
                "adsorbate_indices": list(range(len(slab_atoms), len(combined))),
            }
        )
    write_new_text(manifest, json.dumps({"candidates": candidates}, indent=2), encoding="utf-8")
    return structure_boundary(
        {
            "slab_path": str(slab_path),
            "adsorbate_path": str(adsorbate_path),
            "output_dir": str(output_dir),
            "candidates": candidates,
            "manifest_path": str(manifest),
            "output_refs": [str(manifest), *[item["path"] for item in candidates]],
        },
        status="ok",
        side_effect_level="P2_local_file_write",
    )


def _bridge_structure(path: Path, input_format: str | None, action: str):
    fmt = (input_format or "").strip().lower()
    if not fmt:
        fmt = "vasp" if path.name.lower() in {"poscar", "contcar"} else "xyz"
    if fmt in {"poscar", "vasp", "contcar"}:
        if action == "align_atom_order":
            raise ValueError("periodic_atom_order_requires_lattice_and_constraints")
        parsed = parse_poscar(path)
        atoms = list(zip(parsed["atom_symbols"], parsed["cartesian"], strict=True))
        return atoms, {"input_format": "poscar", "periodic": True, "lattice": parsed["lattice"]}
    if fmt != "xyz":
        raise ValueError(f"unsupported_structure_format:{fmt}")
    return read_single_xyz(path), {"input_format": "xyz", "periodic": False, "lattice": None}


def run_rdkit_bridge(action: str, arguments: JsonDict, *, process_executor) -> JsonDict:
    payload = json.dumps({"action": action, "arguments": arguments}, ensure_ascii=False)
    code = r"""
import json
import math
import sys
from pathlib import Path

def boundary(payload, status="ok", side_effect_level="P2_local_file_write"):
    return {
        "status": status,
        "warnings": payload.pop("warnings", []),
        "blockers": payload.pop("blockers", []),
        "input_refs": payload.pop("input_refs", []),
        "output_refs": payload.pop("output_refs", []),
        "side_effect_level": side_effect_level,
        "publication_ready": False,
        "can_promote_to_success": False,
        "provenance": {"engine": "rdkit", "boundary": "structure helper result only"},
        **payload,
    }

request = json.load(sys.stdin)
sys.stdout = open(sys.argv[1], "x", encoding="utf-8")
action = request["action"]
args = request["arguments"]
try:
    from rdkit import Chem
    if action in {"check_bond_lengths", "check_clashes", "check_connectivity"}:
        atoms, structure_info = request["structures"][0]
        import numpy as np
        from ase.geometry import find_mic
        positions = np.array([coord for _, coord in atoms])
        periodic_table = Chem.GetPeriodicTable()
        covalent_radii = []
        for symbol, _coord in atoms:
            atomic_number = periodic_table.GetAtomicNumber(symbol)
            if not atomic_number:
                raise ValueError(f"unknown_element:{symbol}")
            radius = float(periodic_table.GetRcovalent(atomic_number))
            covalent_radii.append(radius if radius > 0 else 0.8)
        # Reduce a row at a time. Keep edges, not the dense N x N distances.
        min_distance = max_distance = None
        bond_pairs = []
        radii = np.asarray(covalent_radii)
        for i in range(len(atoms) - 1):
            delta = positions[i+1:] - positions[i]
            if structure_info["periodic"]:
                _, distances = find_mic(delta, structure_info["lattice"], pbc=True)
            else:
                distances = np.linalg.norm(delta, axis=1)
            low, high = float(distances.min()), float(distances.max())
            min_distance = low if min_distance is None else min(min_distance, low)
            max_distance = high if max_distance is None else max(max_distance, high)
            for offset in np.flatnonzero(distances <= radii[i] + radii[i+1:] + 0.45):
                bond_pairs.append((i, int(i + 1 + offset), float(distances[offset])))
        adjacency = {index: set() for index in range(len(atoms))}
        for i, j, _d in bond_pairs:
            adjacency[i].add(j)
            adjacency[j].add(i)
        component_indices = []
        unseen = set(adjacency)
        while unseen:
            root = min(unseen)
            pending = [root]
            component = []
            unseen.remove(root)
            while pending:
                current = pending.pop()
                component.append(current)
                for neighbor in adjacency[current] & unseen:
                    unseen.remove(neighbor)
                    pending.append(neighbor)
            component_indices.append(sorted(component))
        component_indices.sort(key=lambda item: (item[0], len(item)))
        component_by_index = {
            source_index: component_id
            for component_id, indices in enumerate(component_indices)
            for source_index in indices
        }
        component_records = []
        for component_id, indices in enumerate(component_indices):
            element_counts = {}
            for source_index in indices:
                symbol = atoms[source_index][0]
                element_counts[symbol] = element_counts.get(symbol, 0) + 1
            component_records.append(
                {
                    "component_id": component_id,
                    "source_indices": indices,
                    "element_counts": dict(sorted(element_counts.items())),
                }
            )
        source_atom_mapping = [
            {
                "source_index": source_index,
                "element": symbol,
                "coordinates_angstrom": coord,
                "component_id": component_by_index[source_index],
            }
            for source_index, (symbol, coord) in enumerate(atoms)
        ]
        blockers = []
        warnings = []
        if structure_info["periodic"]:
            warnings.extend(
                [
                    "periodic_minimum_image_used",
                    "periodic_cell_slab_or_bulk_morphology_not_inferred",
                ]
            )
        if action == "check_clashes":
            threshold = float(args.get("min_distance") or 0.55)
            if min_distance is not None and min_distance < threshold:
                blockers.append("short_contact_clash")
        if action == "check_bond_lengths":
            low = float(args.get("min_bond_length") or 0.5)
            high = float(args.get("max_bond_length") or 2.5)
            if any(d < low or d > high for _i, _j, d in bond_pairs):
                blockers.append("bond_length_outlier")
        print(json.dumps(boundary({
            "structure_path": args["structure_path"],
            "input_format": structure_info["input_format"],
            "periodic": structure_info["periodic"],
            "input_refs": [args["structure_path"]],
            "atom_count": len(atoms),
            "pair_count": len(atoms) * (len(atoms) - 1) // 2,
            "bond_count": len(bond_pairs),
            "min_distance": min_distance,
            "max_distance": max_distance,
            "component_count": len(component_indices),
            "identity_record": {
                "record_version": "chem.structure.connectivity_identity.v1",
                "scope": "all_input_atoms_distance_derived_connectivity_only",
                "structure_kind": (
                    "unclassified_periodic_cell"
                    if structure_info["periodic"]
                    else "finite_coordinate_structure"
                ),
                "chemical_identity_status": (
                    "not_assessed_for_periodic_cell"
                    if structure_info["periodic"]
                    else "connectivity_candidate_only"
                ),
                "source_atom_order": "input_record_order_zero_based",
                "source_atom_mapping": source_atom_mapping,
                "components": component_records,
                "adsorbate_scope": {
                    "status": "not_separated",
                    "reason": "this_tool_has_no_explicit_adsorbate_atom_map",
                },
                "candidate_bonds": [
                    {
                        "source_index_i": i,
                        "source_index_j": j,
                        "distance_angstrom": round(distance, 8),
                    }
                    for i, j, distance in bond_pairs
                ],
                "periodic_boundary": {
                    "periodic": structure_info["periodic"],
                    "minimum_image_applied": structure_info["periodic"],
                    "cell_angstrom": structure_info.get("lattice"),
                },
                "charge": {"value": None, "presence": "not_parsed_by_this_path"},
                "spin_multiplicity": {
                    "value": None,
                    "presence": "not_parsed_by_this_path",
                },
                "chemical_name": "not_assessed",
                "protonation_state": "not_assessed",
                "tautomer": "not_assessed",
                "confidence": {
                    "level": "low",
                    "basis": "element labels and distance-derived covalent-radius graph",
                },
                "human_review_required": True,
                "review_ceiling": "connectivity_candidate_only_manual_chemical_review_required",
            },
            "warnings": warnings,
            "blockers": blockers,
        }, status="ok" if not blockers else "REVIEW", side_effect_level="P0_readonly")))
        sys.exit(0)
    if action == "align_atom_order":
        (reference, _), (target, _) = request["structures"]
        ref_symbols = [symbol for symbol, _coord in reference]
        if len(target) != len(reference):
            print(json.dumps(boundary({"blockers": ["atom_count_mismatch"]}, status="BLOCK", side_effect_level="P0_readonly")))
            sys.exit(0)
        explicit_mapping = args.get("atom_mapping")
        if explicit_mapping is None:
            target_indices_by_element = {}
            for source_index, (symbol, _coord) in enumerate(target):
                target_indices_by_element.setdefault(symbol, []).append(source_index)
            if any(len(indices) != 1 for indices in target_indices_by_element.values()):
                print(json.dumps(boundary({"blockers": ["same_element_mapping_ambiguous_requires_explicit_atom_mapping"], "mapping_status": "unresolved"}, status="BLOCK", side_effect_level="P0_readonly")))
                sys.exit(0)
            if set(ref_symbols) != set(target_indices_by_element):
                print(json.dumps(boundary({"blockers": ["element_sequence_mismatch"]}, status="BLOCK", side_effect_level="P0_readonly")))
                sys.exit(0)
            mapping = [target_indices_by_element[symbol][0] for symbol in ref_symbols]
            mapping_basis = "unique_element_labels"
        else:
            if (
                not isinstance(explicit_mapping, list)
                or len(explicit_mapping) != len(reference)
                or any(type(index) is not int for index in explicit_mapping)
                or sorted(explicit_mapping) != list(range(len(target)))
            ):
                print(json.dumps(boundary({"blockers": ["explicit_atom_mapping_invalid"]}, status="BLOCK", side_effect_level="P0_readonly")))
                sys.exit(0)
            mapping = explicit_mapping
            if any(
                target[target_index][0] != ref_symbols[reference_index]
                for reference_index, target_index in enumerate(mapping)
            ):
                print(json.dumps(boundary({"blockers": ["explicit_atom_mapping_element_mismatch"]}, status="BLOCK", side_effect_level="P0_readonly")))
                sys.exit(0)
            mapping_basis = "caller_supplied_zero_based_atom_mapping"
        aligned = [target[target_index] for target_index in mapping]
        path = Path(args["output_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            print(len(aligned), "generated by Chem Compute RDKit bridge", sep="\n", file=output)
            for symbol, coord in aligned:
                print(f"{symbol} {coord[0]:.10f} {coord[1]:.10f} {coord[2]:.10f}", file=output)
        print(json.dumps(boundary({
            "output_path": args["output_path"],
            "atom_count": len(aligned),
            "output_refs": [args["output_path"]],
            "mapping_status": "mapped_for_ordering_only",
            "mapping_basis": mapping_basis,
            "atom_mapping": [
                {
                    "reference_index": reference_index,
                    "source_index": target_index,
                    "element": ref_symbols[reference_index],
                }
                for reference_index, target_index in enumerate(mapping)
            ],
            "identity_confidence": "low_requires_human_review",
            "review_ceiling": "atom_ordering_only_no_chemical_identity_claim",
        })))
        sys.exit(0)
    print(json.dumps(boundary({"blockers": ["unsupported_action"], "action": action}, status="BLOCK", side_effect_level="P0_readonly")))
except Exception as exc:
    print(json.dumps(boundary({"blockers": ["rdkit_bridge_exception"], "error": type(exc).__name__ + ": " + str(exc)}, status="BLOCK", side_effect_level="P0_readonly")))
"""
    molecular_actions = {
        "from_smiles",
        "from_pubchem",
        "conformer_search",
        "mmff_optimize",
        "inspect_xyz",
    }
    external = action in molecular_actions
    if not external:
        paths = ("reference_path", "target_path") if action == "align_atom_order" else ("structure_path",)
        try:
            structures = [
                _bridge_structure(Path(arguments[key]), arguments.get("input_format"), action)
                for key in paths
            ]
        except (OSError, ValueError) as exc:
            return structure_boundary(
                {"blockers": [str(exc)]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        payload = json.dumps({"action": action, "arguments": arguments, "structures": structures})
    # Process stdout is a bounded diagnostic tail. Keep structured results intact
    # even when a large periodic connectivity graph exceeds that tail.
    with tempfile.TemporaryDirectory(prefix="structure-bridge-") as scratch:
        response = Path(scratch) / "result.json"
        command = (
            [MAIN_PYTHON, str(Path(__file__).with_name("rdkit_molecules.py")), payload]
            if external
            else [MAIN_PYTHON, "-c", code, str(response)]
        )
        workfile = arguments.get("output_path") or arguments.get("target_path") or arguments.get("input_path")
        result = process_executor(
            command=command,
            workdir=str(Path(workfile).resolve().parent) if workfile else scratch,
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=[str(arguments["output_path"])] if arguments.get("output_path") else [],
            tool_id=f"rdkit-{action}",
            env_id="main-python",
            side_effect_level="P1_local_process" if action.startswith("check_") else "P2_local_file_write",
            qualification_boundary="RDKit structure helper result only",
            **({} if external else {"stdin_text": payload}),
        )
        stdout = str(result.get("stdout") or "").strip()
        if not external and response.is_file():
            stdout = response.read_text(encoding="utf-8").strip()
    try:
        payload_out = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except json.JSONDecodeError:
        payload_out = {
            "status": "BLOCK",
            "blockers": ["rdkit_bridge_invalid_json"],
            "stdout": stdout[-1000:],
        }
    if result.get("status") != "completed" or not payload_out:
        payload_out = structure_boundary(
            {
                "blockers": ["rdkit_bridge_process_failed"],
                "failure_class": result.get("failure_class"),
            },
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    # The inline helper and its JSON argument can dwarf the scientific result.
    # Keep the execution identity and byte digests without echoing the program.
    execution = dict(result)
    if action not in molecular_actions:
        execution["command_preview"] = [MAIN_PYTHON, "-c", f"<rdkit-{action}>"]
        execution["script_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        execution["request_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
        if payload_out.get("status") == "ok":
            execution.pop("stdout", None)
    payload_out["execution"] = execution
    return payload_out
