"""Interface, defect and candidate structure generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

from chem_compute_core.file_output import write_new_text
from chem_compute_core.project_constraints import transformed_mask
from chem_compute_core.project_structure_surface import surface_frame
from chem_mcp_shared import JsonDict

from servers.structure_adsorption_checks import structure_adsorption_preflight
from servers.structure_candidate_identity import (
    structure_builder_candidate_payload,
    structure_candidate_selection_policy,
)
from servers.structure_geometry import adsorption_measurement_frame, slab_vacuum_thickness
from servers.structure_poscar import (
    add_cartesian_atom,
    cart_to_frac,
    clone_structure,
    frac_to_cart,
    normalize_structure_order,
    parse_poscar,
    remove_atom,
    replace_atom,
    write_poscar,
)
from servers.structure_surface_builders import (
    structure_build_adsorption_sites,
    structure_build_slab,
)


def structure_build_interface(arguments: JsonDict) -> JsonDict:
    film = parse_poscar(Path(str(arguments["film_path"])).resolve())
    substrate = parse_poscar(Path(str(arguments["substrate_path"])).resolve())
    output_path = Path(str(arguments["output_path"])).absolute()
    gap = float(arguments.get("gap", 2.5))
    if not math.isfinite(gap) or gap <= 0:
        raise ValueError("interface_positive_gap_required")
    if any(math.dist(film["lattice"][i], substrate["lattice"][i]) > 1e-8 for i in (0, 1)):
        raise ValueError("interface_in_plane_cell_mismatch")
    normal, period = surface_frame(substrate["lattice"])
    film_normal, _ = surface_frame(film["lattice"])
    if math.sumprod(normal, film_normal) < 0:
        raise ValueError("interface_opposite_surface_normals")
    # Cut each input at its periodic vacuum gap, retaining the c-vector image shift.
    film, _ = adsorption_measurement_frame(film)
    substrate, _ = adsorption_measurement_frame(substrate)
    interface = clone_structure(substrate)
    heights = [math.sumprod(p, normal) for p in substrate["cartesian"]]
    film_heights = [math.sumprod(p, normal) for p in film["cartesian"]]
    shift = max(heights) + gap - min(film_heights)
    required = max(film_heights) + shift - min(heights) + gap
    # Scale c along itself so that the substrate's Direct masks stay valid.
    lattice = interface["lattice"]
    if required > period:
        lattice[2] = [value * required / period for value in lattice[2]]
    interface["fractional"] = [cart_to_frac(p, lattice) for p in interface["cartesian"]]
    if film["selective_dynamics"] and not interface["selective_dynamics"]:
        interface["selective_dynamics"] = True
        interface["selective_flags"] = [[True] * 3 for _ in heights]
    basis = [cart_to_frac(vector, lattice) for vector in film["lattice"]]
    for i, (symbol, coord) in enumerate(zip(film["atom_symbols"], film["cartesian"], strict=True)):
        shifted = [p + shift * n for p, n in zip(coord, normal, strict=True)]
        add_cartesian_atom(interface, symbol, shifted)
        if film["selective_dynamics"]:
            frozen = transformed_mask([not x for x in film["selective_flags"][i]], basis)
            if frozen is None:
                raise ValueError("interface_constraint_basis_mismatch")
            interface["selective_flags"][-1] = [not x for x in frozen]
    interface = normalize_structure_order(interface)
    write_poscar(output_path, interface, "interface candidate")
    boundary = structure_builder_candidate_payload(
        output_path=output_path,
        output_structure=interface,
        operation="build_interface_candidate",
        parent_paths=[
            Path(str(arguments["film_path"])).resolve(),
            Path(str(arguments["substrate_path"])).resolve(),
        ],
        parameters={"gap": gap},
        selection_policy=structure_candidate_selection_policy(
            policy="single_interface_candidate_requires_review",
            candidate_rank=0,
            candidate_path=output_path,
        ),
    )
    return {
        "status": "ok",
        "output_path": str(output_path),
        "film_atoms": len(film["cartesian"]),
        "substrate_atoms": len(substrate["cartesian"]),
        "gap": gap,
        "symbols": interface["symbols"],
        **boundary,
    }


def _defect_symbol(value: str) -> str:
    from ase.data import atomic_numbers

    if not atomic_numbers.get(value):
        raise ValueError("invalid_defect_element")
    return value


def _add_interstitial(structure: JsonDict, arguments: JsonDict) -> tuple[str, list[float]]:
    symbol = _defect_symbol(arguments.get("interstitial_symbol", "H"))
    frac = [float(value) for value in arguments.get("interstitial_frac", [0.5, 0.5, 0.5])]
    if len(frac) != 3 or not all(map(math.isfinite, frac)):
        raise ValueError("interstitial_requires_three_finite_fractional_coordinates")
    add_cartesian_atom(structure, symbol, frac_to_cart(frac, structure["lattice"]))
    return symbol, frac


def structure_build_defect(arguments: JsonDict) -> JsonDict:
    structure = parse_poscar(Path(str(arguments["structure_path"])).resolve())
    output_path = Path(str(arguments["output_path"])).absolute()
    defect_type = str(arguments["defect_type"]).lower().replace("-", "_")
    parameters: JsonDict = {"defect_type": defect_type}
    parent_indices: list[int | None] = list(range(len(structure["atom_symbols"])))
    site_index = None
    if defect_type == "vacancy":
        site_index = int(arguments.get("site_index") or 0)
        if len(parent_indices) == 1:
            raise ValueError("vacancy_requires_remaining_atoms")
        remove_atom(structure, site_index)
        parent_indices.pop(site_index)
        parameters["site_index"] = site_index
    elif defect_type in {"dopant", "substitution", "substitutional"}:
        site_index = int(arguments.get("site_index") or 0)
        symbol = _defect_symbol(arguments.get("dopant_symbol", ""))
        replace_atom(structure, site_index, symbol)
        parameters.update(site_index=site_index, dopant_symbol=symbol)
    elif defect_type == "interstitial":
        symbol, frac = _add_interstitial(structure, arguments)
        parent_indices.append(None)
        parameters.update(interstitial_symbol=symbol, interstitial_frac=frac)
    else:
        raise ValueError(f"unsupported defect_type: {defect_type}")
    structure = normalize_structure_order(structure)
    write_poscar(output_path, structure, f"{defect_type} defect candidate")
    boundary = structure_builder_candidate_payload(
        output_path=output_path,
        output_structure=structure,
        operation="build_defect_candidate",
        parent_paths=[Path(str(arguments["structure_path"])).resolve()],
        parameters=parameters,
        selection_policy=structure_candidate_selection_policy(
            policy="single_defect_candidate_requires_review",
            candidate_rank=0,
            candidate_path=output_path,
        ),
    )
    return {
        "status": "ok",
        "output_path": str(output_path),
        "symbols": structure["symbols"],
        "counts": structure["counts"],
        "defect": {"type": defect_type, "site_index": site_index},
        "output_to_parent_indices": [parent_indices[i] for i in structure["source_indices"]],
        **boundary,
    }


def structure_build_dopant(arguments: JsonDict) -> JsonDict:
    return structure_build_defect(
        {
            "structure_path": arguments["structure_path"],
            "output_path": arguments["output_path"],
            "defect_type": "dopant",
            "site_index": arguments["site_index"],
            "dopant_symbol": arguments["dopant_symbol"],
        }
    )


def structure_build_vacancy_interstitial(arguments: JsonDict) -> JsonDict:
    output_dir = Path(str(arguments["output_dir"])).resolve()
    vacancy_indices = [int(index) for index in arguments.get("vacancy_indices", [0])]
    if not vacancy_indices or len(vacancy_indices) != len(set(vacancy_indices)):
        raise ValueError("distinct_vacancy_indices_required")
    vacancy_path = output_dir / "POSCAR.vacancy"
    interstitial_path = output_dir / "POSCAR.interstitial"
    for destination in (vacancy_path, interstitial_path):
        if destination.is_symlink() or destination.exists():
            raise FileExistsError("defect_output_exists")
    interstitial = parse_poscar(Path(str(arguments["structure_path"])).resolve())
    vacancy = clone_structure(interstitial)
    if len(vacancy_indices) >= len(vacancy["atom_symbols"]):
        raise ValueError("vacancy_requires_remaining_atoms")
    for index in sorted(vacancy_indices, reverse=True):
        remove_atom(vacancy, index)
    symbol, frac = _add_interstitial(interstitial, arguments)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_poscar(vacancy_path, vacancy, "vacancy candidate")
    write_poscar(interstitial_path, interstitial, "interstitial candidate")
    return {
        "status": "ok",
        "output_dir": str(output_dir),
        "vacancy_path": str(vacancy_path),
        "interstitial_path": str(interstitial_path),
        "interstitial_frac": frac,
        "vacancy_indices": vacancy_indices,
        "interstitial_symbol": symbol,
    }


def structure_batch_generate_candidates(arguments: JsonDict, *, process_executor) -> JsonDict:
    output_dir = Path(str(arguments["output_dir"])).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "structure_candidate_manifest.json"
    if manifest.exists() or manifest.is_symlink():
        raise FileExistsError(f"candidate manifest already exists: {manifest}")
    family = str(arguments["task_family"]).lower().replace("-", "_")
    candidates: list[JsonDict] = []
    selection = {key: arguments[key] for key in ("frame", "expected_source_sha256") if key in arguments}
    if selection and family != "slab":
        raise ValueError("slab_frame_requires_cif")
    if family == "adsorption":
        if not arguments.get("adsorbate_path"):
            raise ValueError("adsorbate_path is required for adsorption candidate generation")
        sites = structure_build_adsorption_sites(
            {
                "slab_path": arguments["structure_path"],
                "adsorbate_path": arguments["adsorbate_path"],
                "output_dir": str(output_dir),
                "site_types": ["top", "bridge", "hollow"],
                "height": 1.8,
            }
        )
        candidates.extend(sites["candidates"])
    elif family in {"defect", "vacancy"}:
        result = structure_build_defect(
            {
                "structure_path": arguments["structure_path"],
                "output_path": str(output_dir / "POSCAR.vacancy_0"),
                "defect_type": "vacancy",
                "site_index": 0,
            }
        )
        candidates.append({"path": result["output_path"], "candidate_type": "vacancy"})
    elif family == "slab":
        result = structure_build_slab(
            {
                "input_path": arguments["structure_path"],
                "output_path": str(output_dir / "POSCAR.slab"),
                **selection,
            },
            process_executor=process_executor,
        )
        if result["status"] != "completed":
            return {
                **result,
                "task_family": family,
                "output_dir": str(output_dir),
                "candidates": [],
            }
        candidates.append({
            "path": result["output_path"], "candidate_type": "slab",
            **({"cif_selection": result["cif_selection"]} if "cif_selection" in result else {}),
        })
    else:
        source = Path(str(arguments["structure_path"])).resolve()
        target = output_dir / source.name
        write_new_text(
            target, source.read_text(encoding="utf-8", errors="replace"), encoding="utf-8"
        )
        candidates.append({"path": str(target), "candidate_type": family})
    write_new_text(
        manifest,
        json.dumps({"task_family": family, "candidates": candidates}, indent=2),
        encoding="utf-8",
    )
    return {
        "status": "ok",
        "task_family": family,
        "output_dir": str(output_dir),
        "candidates": candidates,
        "manifest_path": str(manifest),
    }


def structure_scientific_preflight_by_task_family(arguments: JsonDict) -> JsonDict:
    family = str(arguments["task_family"]).lower().replace("-", "_")
    structure_path = Path(str(arguments["structure_path"])).resolve()
    if family == "adsorption":
        # Retain the family-specific legacy vacuum default, including explicit zero overrides.
        preflight_args = dict(arguments)
        if preflight_args.get("min_vacuum_thickness") is None:
            preflight_args["min_vacuum_thickness"] = 10.0
        preflight = structure_adsorption_preflight(preflight_args)
    else:
        structure = parse_poscar(structure_path)
        problems = []
        if sum(structure["counts"]) != len(structure["cartesian"]):
            problems.append("atom_count_mismatch")
        vacuum = slab_vacuum_thickness(structure)
        if family in {"slab", "interface"} and "min_vacuum_thickness" in arguments:
            minimum = float(arguments["min_vacuum_thickness"])
            if not math.isfinite(minimum) or minimum < 0:
                raise ValueError("invalid_min_vacuum_thickness")
            if vacuum is None or vacuum < minimum:
                problems.append("vacuum_too_thin")
        preflight = {
            "status": "ok" if not problems else "invalid",
            "structure_path": str(structure_path),
            "atom_count": len(structure["cartesian"]),
            "symbols": structure["symbols"],
            "counts": structure["counts"],
            "vacuum_thickness": vacuum,
            "problems": problems,
        }
    return {"status": preflight["status"], "task_family": family, "preflight": preflight}
