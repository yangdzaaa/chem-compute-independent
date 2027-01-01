"""Pair clean and adsorbed sites using a declared, geometry-checked bijection."""

import csv
import hashlib
import io
import json
import math
from urllib.parse import quote

from servers.electronic_dataset import bond_key, local_potential_definition

MAPPING_ANALYSIS_ATOM_LIMIT = 512
PAIR_DUPLICATE_REL_TOL = 1e-10
PAIR_DUPLICATE_ABS_TOL = 1e-8

FEATURE_FAMILIES = {
    "dos": "density_of_states", "occupied": "density_of_states",
    "bands": "band_edges", "locpot": "local_potential", "moments": "magnetism",
    "cohp": "bonding", "coop": "bonding", "bader": "charge_partition",
    "ddec": "charge_partition", "chgdiff": "charge_density", "elf": "localization",
    "spin_chgdiff": "magnetism",
}


def cell_geometry(ads, clean, allow_rotation):
    import numpy as np

    a, b = (np.asarray(s["lattice_angstrom"], dtype=float) for s in (ads, clean))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("invalid_pair_cell")
    if not np.allclose(a, b, atol=1e-5, rtol=0):
        if not allow_rotation or not np.allclose(a @ a.T, b @ b.T, atol=1e-5, rtol=1e-8):
            raise ValueError("clean_lattice_mismatch")
        if np.linalg.det(a) * np.linalg.det(b) <= 0:
            raise ValueError("improper_cell_rotation")
    areas = [float(np.linalg.norm(np.cross(*cell[:2]))) for cell in (b, a)]
    if min(areas) <= 0 or min(abs(np.linalg.det(cell)) for cell in (b, a)) <= 0:
        raise ValueError("invalid_pair_cell")
    return areas


def registered_coordinates(ads, pair):
    import numpy as np

    shift = np.asarray(pair.get("adsorbed_origin_shift_fractional", [0, 0, 0]), dtype=float)
    if shift.shape != (3,) or not np.isfinite(shift).all() or np.any(np.abs(shift) > 1):
        raise ValueError("invalid_adsorbed_origin_shift")
    return np.asarray(ads["fractional"]) + shift


def mapping(ads, clean, atoms, pair):
    import numpy as np
    from pymatgen.core import Lattice

    ids = pair["clean_to_adsorbed"]
    if len(ids) != len(clean["symbols"]) or sorted(ids) != sorted(
        set(range(1, len(ads["symbols"]) + 1)) - set(atoms)
    ):
        raise ValueError("substrate_mapping_not_bijective")
    cell_geometry(ads, clean, pair.get("allow_rigid_rotation", False))
    lattice = Lattice(clean["lattice_angstrom"])
    registered = registered_coordinates(ads, pair)
    shifts = []
    images = []
    for i, j in enumerate(ids):
        if clean["symbols"][i] != ads["symbols"][j - 1]:
            raise ValueError("mapped_species_mismatch")
        dist, image = lattice.get_distance_and_image(
            clean["fractional"][i], registered[j - 1]
        )
        if not np.isfinite(dist) or dist > pair["max_shift_angstrom"]:
            raise ValueError("mapped_displacement_exceeded")
        shifts.append(float(dist))
        images.append(image.tolist())
    return shifts, images


def pair_method(source):
    method = dict(source["method"])
    radii = method.get("RWIGS")
    # VASP prints inactive negative radii for every species even without projections.
    # These entries do not define the total DOS basis.
    if (
        method.get("LORBIT") == 0
        and isinstance(radii, list)
        and radii
        and all(isinstance(value, (int, float)) and value < 0 for value in radii)
    ):
        method.pop("RWIGS")
        if not method.get("LDAU"):
            method.pop("species_order", None)
    return method


def mapping_analysis(ads, clean, ids, before, shifts, pair, surface, *, clean_surface=None):
    """Find alternative complete mappings inside the declared displacement envelope."""
    from collections import Counter

    import numpy as np
    from pymatgen.core import Lattice, Structure
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    # Even without a coordination request, a complete same-species assignment
    # no farther for *any* row makes an individual site attribution conditional.
    options = pair.get("mapping_analysis", {"ambiguity_angstrom": 0.0})
    tolerance = options["ambiguity_angstrom"]
    cutoff = options.get("neighbor_cutoff_angstrom")
    if not math.isfinite(tolerance) or tolerance < 0 or (cutoff is not None and not 0 < cutoff <= 10):
        raise ValueError("invalid_mapping_analysis")
    if len(ids) > MAPPING_ANALYSIS_ATOM_LIMIT:
        raise ValueError("mapping_analysis_atom_limit")
    targets = np.asarray(ids) - 1
    symbols = np.asarray(clean["symbols"])
    lattice = Lattice(clean["lattice_angstrom"])
    distances = lattice.get_all_distances(clean["fractional"], registered_coordinates(ads, pair)[targets])
    envelope = np.minimum(pair["max_shift_angstrom"], np.asarray(shifts) + tolerance)
    allowed = (distances <= envelope[:, None] + 1e-9) & (symbols[:, None] == symbols[None, :])
    # Relative to the declared bijection, a different edge belongs to another
    # complete assignment exactly when it lies on an alternating cycle.
    _, classes = connected_components(csr_matrix(allowed), directed=True, connection="strong")
    feasible = allowed & (classes[:, None] == classes[None, :])
    selected = np.isin(np.asarray(ids), [ids[i - 1] for i in before])
    environments = []
    for source, indices, frame in (
        (clean, before, clean_surface if clean_surface is not None else surface),
        (ads, [ids[i - 1] for i in before], surface),
    ):
        if cutoff is None:
            break
        structure = Structure(source["lattice_angstrom"], source["symbols"], source["fractional"])
        neighbors = (
            structure.get_all_neighbors(cutoff, sites=[structure[i - 1] for i in indices])
            if indices else []
        )
        environments.append([
            {
                "atom": i,
                "element": source["symbols"][i - 1],
                "fractional_c": float(structure[i - 1].frac_coords[2] % 1),
                "surface_height_fraction": (
                    None if not frame else float(
                        ((structure[i - 1].frac_coords[2] - frame["origin_c"]) * frame["axis_sign"]) % 1
                    )
                ),
                "neighbor_counts": dict(sorted(Counter(n.specie.symbol for n in shell).items())),
                "coordination_number": len(shell),
            }
            for i, shell in zip(indices, neighbors, strict=True)
        ])
    ambiguous = {
        str(i + 1): sorted(ids[j] for j in np.flatnonzero(row))
        for i, row in enumerate(feasible) if row.sum() > 1
    }
    return {
        **options,
        "status": "ambiguous" if ambiguous else "unique_within_envelope",
        "alternatives_by_clean_atom": ambiguous,
        "equivalence_classes": [
            {"clean_atoms": (members + 1).tolist(), "adsorbed_atoms": sorted(ids[i] for i in members)}
            for label in np.unique(classes)
            if len(members := np.flatnonzero(classes == label)) > 1
        ],
        "site_membership_invariant": not bool(feasible[selected][:, ~selected].any()),
        **({"coordination": dict(zip(("clean", "adsorbed"), environments, strict=True))}
           if cutoff is not None else {"scope": "automatic_no_larger_displacement_per_atom"}),
    }


def projection_frame_status(frames, rotated):
    import numpy as np

    status = {}
    for name in ("orbital_axes", "spin_axis"):
        sides = [frame.get(name) for frame in (frames.get("clean", {}), frames.get("adsorbed", {}))]
        for axes in sides:
            if axes is None:
                continue
            axes = np.asarray(axes, dtype=float)
            expected = (3, 3) if name == "orbital_axes" else (3,)
            if axes.shape != expected or not np.isfinite(axes).all():
                raise ValueError("invalid_projection_frame:" + name)
            if name == "orbital_axes":
                valid = np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0) and np.linalg.det(axes) > 0
            else:
                valid = np.isclose(np.linalg.norm(axes), 1, atol=1e-6, rtol=0)
            if not valid:
                raise ValueError("invalid_projection_frame:" + name)
        if all(axes is None for axes in sides):
            status[name] = "cell_rotated" if name == "orbital_axes" and rotated else "undeclared"
        elif any(axes is None for axes in sides):
            status[name] = "one_side_undeclared"
        else:
            status[name] = "matched" if np.allclose(*sides, atol=1e-6, rtol=0) else "mismatch"
    return status


def oriented_normal(source, surface):
    import numpy as np

    a, b, c = np.asarray(source["lattice_angstrom"], dtype=float)
    normal = np.cross(a, b)
    direction = surface["axis_sign"] * (1 if normal @ c > 0 else -1)
    return normal * direction / np.linalg.norm(normal)


def surface_pair_reason(clean, ads, clean_surface, ads_surface, ids, images):
    import numpy as np

    if not (clean_surface and ads_surface):
        return "pair_surface_orientation_unchecked" if clean_surface or ads_surface else None
    if not np.allclose(
        oriented_normal(clean, clean_surface), oriented_normal(ads, ads_surface), atol=1e-6, rtol=0
    ):
        return "pair_surface_normal_mismatch"
    if clean_surface["axis_sign"] != ads_surface["axis_sign"]:
        return "pair_surface_branch_mismatch"
    sign = clean_surface["axis_sign"]
    relative_clean = (np.asarray(clean["fractional"])[:, 2] - clean_surface["origin_c"]) * sign
    relative_ads = (
        np.asarray(ads["fractional"])[np.asarray(ids) - 1, 2] - ads_surface["origin_c"]
    ) * sign
    # All mapped atoms must be unwrapped into the same periodic slab copy.
    # Their image differences include the shifts already chosen by atom mapping.
    copies = np.floor(relative_ads + 1e-10) - np.floor(relative_clean + 1e-10)
    copies += np.asarray(images)[:, 2] * sign
    return "pair_surface_branch_mismatch" if np.ptp(copies) else None


def spin_dependent(name, component):
    tokens = name.split(".")
    if component in {"dos", "occupied"}:
        return tokens[-2] in {"up", "down"}
    if component in {"cohp", "coop"}:
        return tokens[-2 if tokens[0] == "bond_set" else -1] in {"up", "down"}
    return component in {"moments", "spin_chgdiff"}


def bond_set_basis(members, ids=None, images=None):
    basis = {}
    for member in members:
        indices = member["indices"]
        image = member["translation"]
        if ids is not None:
            a, b = indices
            indices = [ids[a - 1], ids[b - 1]]
            image = [t + j - i for t, i, j in zip(image, images[a - 1], images[b - 1], strict=True)]
        key = bond_key(indices, image)
        orbitals = member["orbital_pairs"]
        if key != (*indices, *image):
            orbitals = sorted("-".join(pair.split("-")[::-1]) for pair in orbitals)
        basis[key] = orbitals
    return basis


def paired_bond_set(clean, adsorbed, ids, images, geometry, orbital_mismatch):
    before = clean.get("members", ())
    previous = bond_set_basis(before, ids, images)
    current = bond_set_basis(adsorbed.get("members", ()))
    if not previous or previous.keys() != current.keys():
        return "bond_set_identity_mismatch", {}
    ambiguous = geometry["alternatives_by_clean_atom"] if geometry else {}
    if any(str(atom) in ambiguous for member in before for atom in member["indices"]):
        return "ambiguous_bond_set_mapping", {}
    if previous != current:
        return "bond_set_orbital_basis_mismatch", {}
    if orbital_mismatch and any(previous.values()):
        return "bond_set_orbital_frame_rotated", {}
    if clean["endpoint_basis"] != adsorbed["endpoint_basis"]:
        return "bond_set_lobster_basis_mismatch", {}
    return None, {
        "reference": "lobster_fermi",
        "member_count": len(previous),
        "orbital_pairs": sorted(previous.values()),
        "endpoint_basis": clean["endpoint_basis"],
    }


def spectrum_geometry(source, role):
    """Never substitute finalpos or a later SCF result for the DOS calculation."""
    frame = source.get("dos_frame", {})
    if "fractional" not in frame:
        raise ValueError(role + "_dos_structure_unavailable")
    return {**source, "fractional": frame["fractional"], "lattice_angstrom": frame["lattice_angstrom"]}


def one(
    root, batch, config, cache, ads, row, audit, units, components, render, ads_survey, ads_missing, ads_structure
):
    import numpy as np

    key = ads["id"]
    spec = config["files"][key]
    pair = spec["pair"]
    energy = spec.get("energy", {})
    if "clean" in pair and "clean" in energy and pair["clean"] != energy["clean"]:
        raise ValueError("conflicting_clean_sources")
    sample = pair.get("clean") or energy.get("clean")
    material_id = pair.get("material_id") or energy.get("material_id")
    if not sample or not material_id:
        raise ValueError("clean_source_and_material_required")
    if energy.get("material_id", material_id) != material_id:
        raise ValueError("conflicting_pair_material_id")
    meta = spec["adsorption"]
    if (
        audit["issues"].get("adsorption") not in (None, "site_label_unresolved")
        or "mapping" in audit["issues"]
    ):
        raise ValueError("adsorbed_site_conflict")
    if "static_evidence" in audit["issues"]:
        raise ValueError("adsorbed_static_evidence_unverified")
    if ads_structure and ads_structure.get("status") != "matched":
        raise ValueError("adsorbed_structure_evidence_mismatch")
    ads = spectrum_geometry(ads, "adsorbed")
    ids = pair["clean_to_adsorbed"]
    site = pair["site"]
    if sorted(ids) != sorted(set(range(1, len(ads["symbols"]) + 1)) - set(meta["atoms"])):
        raise ValueError("substrate_mapping_not_bijective")
    declared = [s for s in batch["selections"] if s["site"] == site and s["orbital"] != "total"]
    site_ids = []
    selections = [dict(s) for s in batch["selections"] if s["orbital"] == "total"]
    cell_sites = {s["site"] for s in selections}
    for selection in declared:
        selected = selection.get("atoms")
        if selection.get("mapped"):
            selected = ads.get("site_atoms", {}).get(site)
        if selected is None and "element" in selection:
            selected = [
                i for i, symbol in enumerate(ads["symbols"], 1) if symbol == selection["element"]
            ]
        if selected is None:
            selected = list(range(1, len(ads["symbols"]) + 1))
        if not selected or any(i not in ids for i in selected):
            continue
        if selection.get("element") and any(
            ads["symbols"][i - 1] != selection["element"] for i in selected
        ):
            continue
        selected = sorted(selected)
        site_ids.append(selected)
        selections.append(
            dict(
                site=site, atoms=[ids.index(i) + 1 for i in selected], orbital=selection["orbital"]
            )
        )
    if site_ids and any(items != site_ids[0] for items in site_ids):
        raise ValueError("inconsistent_orbital_site_mapping")
    adsorbed_atoms = site_ids[0] if site_ids else []
    before = [ids.index(j) + 1 for j in adsorbed_atoms]
    if not selections:
        raise ValueError("missing_or_unmapped_projection")
    cid = sample["id"]
    if sample["source_sha256"].lower() == ads["source_sha256"].lower():
        raise ValueError("duplicate_pair_source")
    options = {k: v for k, v in config.items() if k not in ("study", "files", "paired_training")}
    clean_spec = dict(pair)
    if "band_projection" in spec and spec["band_projection"]["atom"] in ids:
        projection = spec["band_projection"]
        clean_spec["band_projection"] = dict(projection, atom=ids.index(projection["atom"]) + 1)
    options.update(detail=True, files={cid: clean_spec})
    if "clean_surface" in pair:
        options["surface"] = pair["clean_surface"]
    attachment = {"structure": pair["structure"]} if "structure" in pair else {}
    result = render(
        root,
        dict(
            batch,
            samples=[dict(sample, task_id=pair.get("clean_task_id", cid), evidence=attachment)],
            selections=selections,
        ),
        options,
        cache=cache,
        clean_run=True,
    )
    if not result["sources"]:
        raise ValueError(result["errors"][0]["reason"])
    data = result["dataset"]
    clean_structure = data["source_checks"].get(cid, {}).get("structure", {})
    if "structure" in pair and clean_structure.get("status") != "matched":
        raise ValueError("clean_structure_evidence_mismatch")
    clean = spectrum_geometry(result["sources"][0], "clean")
    unaligned = {
        role: src["dos_energy_alignment"]["reason"]
        for role, src in (("clean", clean), ("adsorbed", ads))
        if src["dos_energy_alignment"]["status"] != "matched"
    }
    shifts, images = mapping(ads, clean, meta["atoms"], pair)
    geometry = (
        mapping_analysis(
            ads, clean, ids, before, shifts, pair, config.get("surface"), clean_surface=options.get("surface"),
        )
        if "mapping_analysis" in pair or (before and len(ids) <= MAPPING_ANALYSIS_ATOM_LIMIT) else None
    )
    areas = cell_geometry(ads, clean, pair.get("allow_rigid_rotation", False))
    rotated = not np.allclose(ads["lattice_angstrom"], clean["lattice_angstrom"], atol=1e-5, rtol=0)
    frames = pair.get("projection_frames", {})
    frame_status = projection_frame_status(frames, rotated)
    orbital_mismatch = frame_status["orbital_axes"] in {"mismatch", "one_side_undeclared", "cell_rotated"}
    clean_surface, ads_surface = options.get("surface"), config.get("surface")
    surface_reason = surface_pair_reason(clean, ads, clean_surface, ads_surface, ids, images)
    normalize = config.get("cell_dos_normalization", "per_cell")
    if any(
        s["method_issues"] or not s["dos_frame"]["electronic_converged"]
        or (s["dos_frame"]["is_last_calculation"] and not s["ionic_converged"])
        for s in (ads, clean)
    ):
        raise ValueError("method_or_convergence_unconfirmed")
    if (
        pair_method(ads) != pair_method(clean)
        or ads["corrections"] != clean["corrections"]
        or any(ads["potential_titles"].get(el) != t for el, t in clean["potential_titles"].items())
    ):
        raise ValueError("pair_method_mismatch")
    old = data["sources"][cid]
    if "static_evidence" in old["issues"]:
        raise ValueError("clean_static_evidence_unverified")
    clean_static, ads_static = old.get("static_evidence"), audit.get("static_evidence")
    if bool(clean_static) != bool(ads_static):
        raise ValueError("incomplete_pair_static_evidence")
    potential_types = [local_potential_definition(source["output_parameters"]) for source in (clean, ads)]
    vacuum_conflict = potential_types[0] != potential_types[1]
    if clean_static:
        vacuum_conflict |= clean_static["local_potential"] != ads_static["local_potential"]
    axis_check = "unobserved" if unaligned else spin_alignment(
        old.get("moments_mu_b"),
        audit.get("moments_mu_b"),
        ids,
        config.get("moment_threshold_mu_b", 0.001),
    )
    checks = {}
    for label, src, entry in (("clean", clean, old), ("adsorbed", ads, audit)):
        checks[label] = dict(
            bader=entry["bader_total_e"] - src["electrons"]
            if "bader_total_e" in entry and src["electrons"] is not None
            else None,
            ddec=entry.get("ddec_residual_e", entry.get("ddec_sum_e")),
        )
    changes = {}
    prefix = quote(site, safe="").replace(".", "%2E") + "."
    cell_prefixes = tuple(
        "dos." + quote(s, safe="").replace(".", "%2E") + ".total." for s in cell_sites
    )
    clean_missing = dict(zip(data["feature_columns"], data["missing_reasons"][0], strict=True))
    for name, unit in units.items():
        kind = components[name]
        cell_dos = name.startswith(cell_prefixes)
        if (
            not cell_dos
            and not name.startswith((prefix, "dos." + prefix))
            and not name.startswith("charge_difference.")
            and kind
            not in (
                "cohp",
                "coop",
                "locpot",
                "bands",
            )
        ):
            continue
        value = row.get(name)
        original = data["rows"][0].get(name)
        clean_reason = clean_missing.get(name) or old["issues"].get(kind)
        ads_reason = ads_missing.get(name) or audit["issues"].get(kind)
        reason = ads_reason or clean_reason
        feature_reference = {}
        if name.startswith("charge_difference."):
            feature_reference = {"reference": "surface_oriented_charge_integration"}
        is_side_quantity = name.startswith(("charge_difference.", "work_function."))
        if surface_reason and is_side_quantity:
            reason = reason or surface_reason
        if name.startswith("charge_difference."):
            feature_reference["surface_frames"] = [clean_surface, ads_surface]
            if name.endswith((".lower", ".upper")) and clean_surface and ads_surface:
                shift_c = pair.get("adsorbed_origin_shift_fractional", [0, 0, 0])[2]
                offset = ads_surface["origin_c"] + shift_c - clean_surface["origin_c"]
                if abs(offset - round(offset)) > 1e-6:
                    reason = reason or "pair_side_charge_origin_mismatch"
        if kind in {"dos", "occupied"}:
            orbital = name.split(".")[2]
            feature_reference = {
                "reference": "fermi",
                "window_ev": (
                    [-batch["near_fermi_ev"], batch["near_fermi_ev"]]
                    if name.endswith(".near_fermi_states")
                    else [batch["window_ev"][0], 0]
                    if kind == "occupied"
                    else batch["window_ev"]
                ),
            }
            if orbital_mismatch and orbital not in {"total", "s", "p", "d", "f"}:
                reason = reason or "orbital_frame_rotated"
        if name in data["feature_units"] and data["feature_units"][name] != unit:
            reason = reason or "unit_mismatch"
        elif value is None or original is None:
            reason = reason or (
                "missing_orbital_or_spin_projection"
                if kind in {"dos", "occupied"} and name.startswith(("dos." + prefix, prefix))
                else "unavailable_side"
            )
        elif kind in ("bader", "ddec"):
            if clean_static and clean_static["charge_reference"] != ads_static["charge_reference"]:
                reason = "pair_charge_reference_mismatch"
            if any(
                v[kind] is None or abs(v[kind]) > pair["charge_tolerance_e"]
                for v in checks.values()
            ):
                reason = "charge_balance_unconfirmed"
            if (
                kind == "bader"
                and name.endswith("_net")
                and any(
                    pair["valence_e"][i - 1] != spec["valence_e"][ids[i - 1] - 1] for i in before
                )
            ):
                reason = "valence_mismatch"
        elif kind == "spin_chgdiff":
            if axis_check != "mapped_signs_observed":
                reason = "spin_density_pair_alignment_unverified"
            feature_reference["reference"] = "collinear_up_minus_down"
        elif kind == "locpot" and "surface" not in config:
            reason = "surface_orientation_unchecked"
        elif kind == "locpot" and vacuum_conflict:
            reason = "pair_potential_definition_mismatch"
        elif name.startswith("bond_set."):
            reason, feature_reference = paired_bond_set(
                old[kind], audit[kind], ids, images, geometry, orbital_mismatch
            )
            if "_window." in name:
                feature_reference["window_ev"] = config.get("bond_window_ev")
        elif kind in ("cohp", "coop"):
            prev = old[kind]
            current = audit[kind]
            a, b = prev["indices"]
            if geometry and any(str(i) in geometry["alternatives_by_clean_atom"] for i in (a, b)):
                reason = "ambiguous_bond_mapping"
            image = [
                t + ib - ia
                for t, ia, ib in zip(prev["translation"], images[a - 1], images[b - 1], strict=True)
            ]
            endpoints = [ids[a - 1], ids[b - 1]]
            actual = [current["indices"], current["translation"]]
            reverse = actual == [endpoints[::-1], [-value for value in image]]
            if actual != [endpoints, image] and not reverse:
                reason = "bond_identity_mismatch"
            orbitals = current["orbital_pairs"]
            if reverse and actual != [endpoints, image]:
                orbitals = sorted("-".join(pair.split("-")[::-1]) for pair in orbitals)
            if not reason and prev["orbital_pairs"] != orbitals:
                reason = "bond_orbital_basis_mismatch"
            elif not reason and orbital_mismatch and prev["orbital_pairs"]:
                reason = "bond_orbital_frame_rotated"
            elif not reason and prev["endpoint_basis"] != current["endpoint_basis"]:
                reason = "bond_lobster_basis_mismatch"
            feature_reference = {
                "reference": "lobster_fermi",
                "orbital_pairs": prev["orbital_pairs"],
                "endpoint_basis": prev["endpoint_basis"],
            }
            if "_window." in name:
                feature_reference["window_ev"] = config.get("bond_window_ev")
        if cell_dos and unit == "states" and normalize == "per_area":
            original = None if original is None else original / areas[0]
            value = None if value is None else value / areas[1]
            unit = "states/angstrom^2"
        changes[name] = dict(
            clean=original,
            adsorbed=value,
            unit=unit,
            family=FEATURE_FAMILIES[kind],
            source_component=kind,
            delta=None if reason else value - original,
            reason=reason,
            clean_reason=clean_reason,
            adsorbed_reason=ads_reason,
            **feature_reference,
        )
    for name, change in window_changes(
        site,
        config.get("dos_windows", ()),
        ads_survey,
        result.get("survey", {}).get("records", {}).get(cid, {}),
        expected=[(s["orbital"], channel) for s in declared for channel in ads["spin_channels"]],
        vacuum_conflict=vacuum_conflict,
        rotated=orbital_mismatch,
        surface_reason=surface_reason,
        diagnostics=config.get("dos_window_diagnostics", False),
    ).items():
        changes[name] = change
    for cell_site in sorted(cell_sites):
        changes.update(
            window_changes(
                cell_site,
                config.get("dos_windows", ()),
                ads_survey,
                result.get("survey", {}).get("records", {}).get(cid, {}),
                expected=[("total", channel) for channel in ads["spin_channels"]],
                areas=areas if normalize == "per_area" else None,
                vacuum_conflict=vacuum_conflict,
                surface_reason=surface_reason,
                diagnostics=config.get("dos_window_diagnostics", False),
            )
        )
    if axis_check in {"mapped_sign_reversal", "mixed_mapped_sign_changes"}:
        for name, change in changes.items():
            spin_resolved = ".up." in name or ".down." in name or name.endswith((".up", ".down"))
            if spin_resolved and not change["reason"]:
                change.update(delta=None, reason="spin_channel_sign_alignment_unverified")
    for name, change in changes.items():
        component = change["source_component"]
        if unaligned and not change["reason"] and (
            component not in {"dos", "occupied"} or change.get("reference") != "fermi"
        ):
            change.update(delta=None, reason="dos_companion_frame_unverified")
        if spin_dependent(name, component):
            if not change["reason"] and frame_status["spin_axis"] in {"mismatch", "one_side_undeclared"}:
                change.update(delta=None, reason="spin_axis_incompatible")
            if frame_status["spin_axis"] == "matched":
                change["spin_axis"] = frames["clean"]["spin_axis"]
        if frame_status["orbital_axes"] == "matched":
            if component in {"dos", "occupied"}:
                directional = name.split(".")[-3] not in {"total", "s", "p", "d", "f"}
            else:
                directional = any(change.get("orbital_pairs", []))
            if directional:
                change["orbital_axes"] = frames["clean"]["orbital_axes"]
        if uses_local_potential(name, change) and not name.endswith(".potential_minus_ef"):
            change["surface_frames"] = [clean_surface, ads_surface]
    if geometry and not geometry["site_membership_invariant"]:
        site_windows = tuple(f"pdos_window.{i}.{prefix}" for i in range(1, len(config.get("dos_windows", ())) + 1))
        for name, change in changes.items():
            site_scoped = (
                name.startswith(prefix)
                or (name.startswith(("dos." + prefix, *site_windows)) and ".total." not in name)
            )
            if site_scoped and not change["reason"]:
                change.update(declared_mapping_delta=change["delta"], delta=None, reason="ambiguous_site_membership")
    if geometry and geometry["status"] == "ambiguous" and "up" in ads["spin_channels"]:
        for name, change in changes.items():
            if not change["reason"] and spin_dependent(name, change["source_component"]):
                change.update(delta=None, reason="ambiguous_spin_mapping")
    return dict(
        dos_calculations_1based={k: s["dos_frame"]["calculation_1based"] for k, s in (("clean", clean), ("adsorbed", ads))},
        dos_frame_issues=unaligned,
        material_id=material_id,
        parent_id=meta["parent_id"],
        facet=pair["facet"],
        site=site,
        adsorbate=meta["species"],
        clean_atoms=before,
        adsorbed_atoms=adsorbed_atoms,
        surface_area_angstrom2=areas,
        cell_dos_normalization=normalize,
        clean_to_adsorbed=ids,
        **({"adsorbed_origin_shift_fractional": pair["adsorbed_origin_shift_fractional"]}
           if "adsorbed_origin_shift_fractional" in pair else {}),
        shifts_angstrom=shifts,
        images=images,
        **({"mapping_analysis": geometry} if geometry is not None else (
            {"mapping_analysis": {"status": "not_checked_atom_limit"}} if before else {}
        )),
        charge_residual_e=checks,
        changes=changes,
        available_features=[
            name for name, change in changes.items() if change["delta"] is not None
        ],
        clean_sha256=clean["source_sha256"],
        adsorbed_sha256=ads["source_sha256"],
        clean_xml_path=clean["path"],
        adsorbed_xml_path=ads["path"],
        clean_task_id=clean.get("task_id"),
        adsorbed_task_id=ads.get("task_id"),
        clean_structure_status=clean_structure.get("status"),
        clean_structure_sha256=clean_structure.get("sha256"),
        static_evidence=[clean_static, ads_static],
        clean_hashes=old["hashes"],
        adsorbed_hashes=audit["hashes"],
        companion_directories={"clean": old["directory"], "adsorbed": audit["directory"]},
        expected_files={
            "clean": old.get("component_files", {}),
            "adsorbed": audit.get("component_files", {}),
        },
        sampled_edges=[r.get("sampled_edges") for r in (old, audit)],
        fermi_ev=[clean["fermi_ev"], ads["fermi_ev"]],
        spin_alignment=axis_check,
        **({"projection_frames": frames, "projection_frame_status": frame_status} if frames else {}),
        potential_definitions=potential_types,
        method_sha256=pair_digest([pair_method(ads), ads["corrections"]]),
    )


def spin_alignment(clean, adsorbed, mapping, threshold):
    if clean is None or adsorbed is None:
        return "unobserved"
    products = [
        a * adsorbed[j - 1]
        for a, j in zip(clean, mapping, strict=True)
        if abs(a) > threshold and abs(adsorbed[j - 1]) > threshold
    ]
    if any(product < 0 for product in products):
        return "mapped_sign_reversal" if max(products) < 0 else "mixed_mapped_sign_changes"
    return "mapped_signs_observed" if products else "no_resolved_mapped_moments"


def window_changes(
    site, windows, adsorbed, clean, *, expected, vacuum_conflict, areas=None, rotated=False,
    diagnostics=False, surface_reason=None,
):
    def index(record):
        return {
            (value["reference"], tuple(value["window_ev"]), value["orbital"], value["spin"]): value
            for value in record.get("moments", ())
            if value["site"] == site
        }

    a, b = index(clean), index(adsorbed)
    changes = {}
    prefix = quote(site, safe="").replace(".", "%2E")
    for i, request in enumerate(windows, 1):
        selected = request["reference"], tuple(request["window_ev"])
        for orbital, spin in sorted(set(expected)):
            key = (*selected, orbital, spin)
            missing_spin = (*selected, orbital, None)
            clean_value = a.get(key, a.get(missing_spin, {}))
            ads_value = b.get(key, b.get(missing_spin, {}))
            clean_reason = clean_value.get("reason") or (
                None if clean_value else "missing_orbital_or_spin_projection"
            )
            ads_reason = ads_value.get("reason") or (
                None if ads_value else "missing_orbital_or_spin_projection"
            )
            reason = clean_reason or ads_reason
            if not reason and rotated and orbital not in {"total", "s", "p", "d", "f"}:
                reason = "orbital_frame_rotated"
            if not reason and request["reference"] != "fermi" and vacuum_conflict:
                reason = "pair_potential_definition_mismatch"
            if not reason and request["reference"] != "fermi":
                reason = surface_reason
            metrics = [("states", "states"), ("center_ev", "eV"), ("width_ev", "eV")]
            if diagnostics:
                metrics.extend((("occupied_states", "states"), ("near_fermi_states", "states")))
            for metric, unit in metrics:
                old, new = clean_value.get(metric), ads_value.get(metric)
                metric_reason = reason
                if reason in {"nonpositive_weight", "negative_variance"} and unit == "states":
                    metric_reason = None
                missing = metric_reason or (
                    None if old is not None and new is not None else "unavailable_side"
                )
                if areas and unit == "states":
                    old = None if old is None else old / areas[0]
                    new = None if new is None else new / areas[1]
                    unit = "states/angstrom^2"
                changes[f"pdos_window.{i}.{prefix}.{orbital}.{spin}.{metric}"] = {
                    "clean": old,
                    "adsorbed": new,
                    "delta": None if missing else new - old,
                    "unit": unit,
                    "family": FEATURE_FAMILIES["dos"],
                    "source_component": "dos",
                    "reason": missing,
                    "clean_reason": clean_reason,
                    "adsorbed_reason": ads_reason,
                    **request,
                    "zero_ev": [clean_value.get("zero_ev"), ads_value.get("zero_ev")],
                    **({
                        "integration_windows_ev": [
                            value.get("metric_windows_ev", {}).get(metric)
                            for value in (clean_value, ads_value)
                        ],
                    } if diagnostics and metric.endswith("_states") else {}),
                }
    return changes


def compare(
    root, batch, config, cache, sources, rows, audit, units, components, render, survey, source_checks, missing
):
    records = {}
    errors = {}
    out = io.StringIO(newline="") if config.get("detail") else None
    writer = csv.writer(out) if out is not None else None
    fields = [
        "material_id",
        "parent_id",
        "facet",
        "site",
        "adsorbate",
        "clean_atoms",
        "adsorbed_atoms",
        "clean_sha256",
        "adsorbed_sha256",
        "clean_task_id",
        "adsorbed_task_id",
    ]
    if writer:
        writer.writerow([
            "sample_id",
            *fields,
            "feature",
            "clean",
            "adsorbed",
            "delta",
            "unit",
            "reason",
            "reference",
            "window_ev",
            "zero_ev",
            "clean_hashes",
            "adsorbed_hashes",
            "clean_reason",
            "adsorbed_reason",
            "surface_area_angstrom2",
            "family",
            "source_component",
            "integration_windows_ev",
        ])
    for item, row in zip(batch["samples"], rows, strict=True):
        key = item["id"]
        if "pair" not in config["files"].get(key, {}):
            continue
        try:
            record = one(
                root,
                batch,
                config,
                cache,
                sources[key],
                row,
                audit[key],
                units,
                components,
                render,
                (survey or {}).get("records", {}).get(key, {}),
                missing[key],
                source_checks.get(key, {}).get("structure"),
            )
            records[key] = record
            if writer is None:
                continue
            clean_hashes = json.dumps(record["clean_hashes"], sort_keys=True)
            adsorbed_hashes = json.dumps(record["adsorbed_hashes"], sort_keys=True)
            areas = json.dumps(record["surface_area_angstrom2"])
            for name, change in record["changes"].items():
                writer.writerow(
                    [
                        key,
                        *(record[k] for k in fields),
                        name,
                        *(change[k] for k in ("clean", "adsorbed", "delta", "unit", "reason")),
                        change.get("reference"),
                        json.dumps(change.get("window_ev")),
                        json.dumps(change.get("zero_ev")),
                        clean_hashes,
                        adsorbed_hashes,
                        change.get("clean_reason"),
                        change.get("adsorbed_reason"),
                        areas,
                        change["family"],
                        change["source_component"],
                        json.dumps(change.get("integration_windows_ev")),
                    ]
                )
        except Exception as exc:
            errors[key] = str(exc)[:160]
            if writer:
                writer.writerow([key, *([None] * (len(fields) + 5)), errors[key], *([None] * 11)])
    content = out.getvalue() if out is not None else None
    incomplete = len(errors) + sum(
        any(c["reason"] for c in r["changes"].values()) for r in records.values()
    )
    return dict(
        records=records,
        errors=errors,
        summary=dict(
            paired=len(records),
            incomplete=incomplete,
            errors=errors,
            available_features={
                key: len(record["available_features"]) for key, record in records.items()
            },
        ),
        csv=content,
        sha256=hashlib.sha256(content.encode()).hexdigest() if content is not None else None,
        reference="adsorbed minus clean; DOS windows use the declared origin in each state",
        identity_verified=False,
    )


def pair_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def uses_local_potential(name, change):
    return (
        name.startswith("work_function.")
        or name.endswith(".potential_minus_ef")
        or change.get("reference", "").startswith("vacuum_")
    )


def pair_columns(records):
    """Describe per-column availability without changing the strict ML matrix."""
    columns = {}
    for sample, record in records.items():
        for name, change in record["changes"].items():
            column = columns.setdefault(name, {
                "family": change["family"], "unit": change["unit"],
                "source_component": change["source_component"],
                "reference": change.get("reference"), "window_ev": change.get("window_ev"),
                "comparable_samples": [], "unavailable": {},
            })
            if change["reason"]:
                column["unavailable"][sample] = change["reason"]
            else:
                column["comparable_samples"].append(sample)
    return columns


def grouped_exports(records, config, batch):
    """Export each complete feature set with its own method and reference."""
    grouped = {}
    excluded = {}
    for sample_id, record in records.items():
        changes = record["changes"]
        features = list(record["available_features"])
        if not features:
            excluded[sample_id] = "no_comparable_features"
            continue
        static = record["static_evidence"][0] or {}
        recipe = {
            "method_sha256": record["method_sha256"],
            "facet": record["facet"],
            "site": record["site"],
            "adsorbate": record["adsorbate"],
            "cell_dos_normalization": record["cell_dos_normalization"],
            "dos_window_ev": batch["window_ev"],
            "near_fermi_ev": batch["near_fermi_ev"],
            "features": [
                {
                    "name": name,
                    "unit": changes[name]["unit"],
                    **{
                        field: changes[name][field]
                        for field in (
                            "reference", "window_ev", "orbital_pairs", "surface_frames",
                            "member_count", "spin_axis", "orbital_axes", "endpoint_basis",
                        )
                        if field in changes[name]
                    },
                }
                for name in features
            ],
        }
        if any(uses_local_potential(name, changes[name]) for name in features):
            recipe["potential_definitions"] = record["potential_definitions"]
            recipe["surface"] = config.get("surface")
            recipe["vacuum_windows"] = config.get("windows")
            if "vacuum_density_limit_e_per_angstrom3" in config:
                recipe["vacuum_density_limit_e_per_angstrom3"] = config["vacuum_density_limit_e_per_angstrom3"]
        if any(name.endswith((".bader_net", ".bader_basin", ".ddec_net")) for name in features):
            recipe["charge_reference"] = static.get("charge_reference", "unverified")
        if any(changes[name]["source_component"] in {"cohp", "coop"} for name in features):
            recipe["bond_window_ev"] = config.get("bond_window_ev")
        use_charge_frame = any(name.startswith("charge_difference.") for name in features)
        if use_charge_frame:
            recipe["charge_dipole"] = config["charge_dipole"]
            recipe["surface"] = config["surface"]
        if use_charge_frame or any(name.endswith(".chgdiff") for name in features):
            recipe["grid_policy"] = config.get("grid_policy", "exact")
        key = pair_digest(recipe)
        entry = grouped.setdefault(key, {"recipe": recipe, "samples": []})
        entry["samples"].append(sample_id)

    groups = []
    for key, entry in grouped.items():
        samples = entry["samples"]
        features = [feature["name"] for feature in entry["recipe"]["features"]]
        materials = list(dict.fromkeys(records[sample]["material_id"] for sample in samples))
        group = {"recipe_sha256": key, **entry, "materials": materials}
        if config.get("detail"):
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            writer.writerow(
                [
                    "sample_id",
                    "material_id",
                    "parent_id",
                    "clean_sha256",
                    "adsorbed_sha256",
                    *features,
                ]
            )
            for sample in samples:
                record = records[sample]
                writer.writerow(
                    [
                        sample,
                        *(
                            record[field]
                            for field in (
                                "material_id",
                                "parent_id",
                                "clean_sha256",
                                "adsorbed_sha256",
                            )
                        ),
                        *(record["changes"][name]["delta"] for name in features),
                    ]
                )
            group["csv"] = output.getvalue()
            group["sha256"] = hashlib.sha256(group["csv"].encode()).hexdigest()
        groups.append(group)
    return groups, excluded


def training_handoff(paired, analysis, options, config, batch):
    """Create the existing grouped regression request from verified pair deltas."""
    requested = options["features"]
    labels = analysis["ml_handoff"]
    records = paired["records"]
    blockers = list(labels["blockers"])
    if len(labels["labels"]) < 2:
        blockers.append("paired_labels_unavailable")
    rows = []
    readback = {}
    observations = {}
    for obs in analysis["observations"]:
        sample_id = obs["sample_id"]
        if not obs["reason"]:
            observations[sample_id] = obs if sample_id not in observations else None
    conventions = {}
    contexts = set()
    methods = set()
    group_key = options.get("leave_out_by") or "parent_id"
    grouped_slab_sources = {}
    for label in labels["labels"]:
        key = label["sample_id"]
        pair = records.get(key)
        if not pair or pair["adsorbed_sha256"] != label["source_sha256"]:
            blockers.append(f"{key}:pair_source_unavailable")
            continue
        observation = observations.get(key)
        terms = observation.get("terms_ev") if observation else None
        if (
            not observation
            or not (observation.get("clean") or {}).get("source_sha256")
            or not (observation.get("isolated") or {}).get("source_sha256")
            or not isinstance(terms, (list, tuple))
            or len(terms) != 3
            or not all(type(v) in (float, int) and math.isfinite(v) for v in terms)
        ):
            blockers.append(f"{key}:pair_observation_unavailable")
            continue
        reference = "isolated:" + observation["isolated"]["source_sha256"].lower()
        if (
            pair["clean_sha256"].lower() != observation["clean"]["source_sha256"].lower()
            or observation.get("source_sha256", label["source_sha256"]) != label["source_sha256"]
            or label.get("reference") != reference
            or pair["material_id"] != label["material_id"]
            or pair["parent_id"] != label["parent_id"]
        ):
            blockers.append(f"{key}:pair_label_identity_mismatch")
            continue
        # The adsorption analysis uses these same full-precision eV terms.
        # Do not attach a label to a partial or stale readback.
        if math.fsum((terms[0], -terms[1], -terms[2])) != label.get("label"):
            blockers.append(f"{key}:pair_energy_mismatch")
            continue
        if pair["dos_frame_issues"]:
            blockers.append(f"{key}:pair_energy_frame_unverified")
        if pair["clean_structure_status"] != "matched":
            blockers.append(f"{key}:clean_structure_evidence_required")
        contexts.add((pair["facet"], tuple(pair["adsorbate"]), pair["site"]))
        methods.add(pair["method_sha256"])
        evidence = pair["static_evidence"][0] or {}
        values = []
        definitions = {}
        for name in requested:
            change = pair["changes"].get(name, {})
            delta = change.get("delta")
            if delta is None or not math.isfinite(delta):
                blockers.append(
                    f"{key}:{name}:{change.get('reason') or 'paired_feature_unavailable'}"
                )
                continue
            values.append(delta)
            definitions[name] = {
                k: change[k]
                for k in (
                    "unit", "reference", "window_ev", "orbital_pairs", "family",
                    "source_component", "surface_frames", "member_count", "spin_axis", "orbital_axes",
                    "endpoint_basis",
                )
                if k in change
            }
            if name.endswith((".bader_net", ".bader_basin", ".ddec_net")):
                definitions[name]["charge_reference"] = evidence.get("charge_reference")
            if change["source_component"] in {"cohp", "coop"}:
                basis = change.get("endpoint_basis", {})
                if not basis or any(value is None for value in basis.values()):
                    blockers.append(f"{key}:{name}:lobster_basis_unverified")
            if uses_local_potential(name, change):
                potentials = pair["potential_definitions"]
                definitions[name]["local_potential"] = potentials
                if "vacuum_density_limit_e_per_angstrom3" in config:
                    definitions[name]["vacuum_density_limit_e_per_angstrom3"] = config["vacuum_density_limit_e_per_angstrom3"]
                if None in potentials:
                    blockers.append(f"{key}:{name}:potential_definition_unverified")
        if len(values) != len(requested):
            continue
        if conventions and conventions != definitions:
            blockers.append(f"{key}:paired_feature_convention_mismatch")
        conventions = definitions
        binding = {
            "contract": "paired_electronic_source.v2",
            "clean": pair["clean_sha256"],
            "adsorbed": pair["adsorbed_sha256"],
            "clean_companions": pair["clean_hashes"],
            "adsorbed_companions": pair["adsorbed_hashes"],
            "values": dict(zip(requested, values, strict=True)),
            "ordered_features": requested,
            "definitions": definitions,
            "energy_zero_ev": {name: pair["changes"][name].get("zero_ev") for name in requested},
            "method_sha256": pair["method_sha256"],
            "pair_context": [pair["facet"], pair["adsorbate"], pair["site"]],
            "clean_structure": pair["clean_structure_sha256"],
            "clean_to_adsorbed": pair["clean_to_adsorbed"],
            "sites": [pair["clean_atoms"], pair["adsorbed_atoms"]],
            "fermi_ev": pair["fermi_ev"],
            "spin_alignment": pair["spin_alignment"],
        }
        if "adsorbed_origin_shift_fractional" in pair:
            binding["adsorbed_origin_shift_fractional"] = pair["adsorbed_origin_shift_fractional"]
        binding_sha256 = pair_digest(binding)
        group = label.get(group_key)
        for digest in (pair["clean_sha256"].lower(), pair["adsorbed_sha256"].lower()):
            prior_group, prior_sample = grouped_slab_sources.setdefault(digest, (group, key))
            if group != prior_group:
                blockers.append(f"{prior_sample}:{key}:cross_group_slab_source_reused")
        rows.append({**label, "values": values, "source_sha256": binding_sha256})
        readback[key] = {
            "feature_source_sha256": binding_sha256,
            "feature_source_basis": binding,
            "holdout_group": {"field": group_key, "value": group},
            "feature_sources": {name: records[key]["changes"][name]["source_component"] for name in requested},
            "adsorbed": {"path": pair["adsorbed_xml_path"], "source_sha256": pair["adsorbed_sha256"]},
            "clean": {"path": pair["clean_xml_path"], "source_sha256": pair["clean_sha256"]},
            "isolated": observation["isolated"],
            "energy_terms_ev": dict(zip(("adsorbed", "clean", "isolated"), terms, strict=True)),
            "companions": {
                side: {
                    "directory": pair["companion_directories"][side],
                    "files": pair["expected_files"][side],
                    "sha256": pair[side + "_hashes"],
                }
                for side in ("clean", "adsorbed")
            },
        }
    if len(contexts) > 1:
        blockers.append("mixed_pair_facet_adsorbate_or_site")
    if len(methods) > 1:
        blockers.append("mixed_pair_methods")
    materials = {row["material_id"] for row in rows}
    leave_out = options.get("leave_out_by")
    for i, row in enumerate(rows):
        for other in rows[:i]:
            if row.get(group_key) == other.get(group_key):
                continue
            if all(
                math.isclose(a, b, rel_tol=PAIR_DUPLICATE_REL_TOL, abs_tol=PAIR_DUPLICATE_ABS_TOL)
                for a, b in zip(row["values"], other["values"], strict=True)
            ):
                blockers.append(
                    f'{other["sample_id"]}:{row["sample_id"]}:cross_group_near_duplicate_features'
                )
    if leave_out == "material_id" and (len(materials) < 3 or len(materials) != options["folds"]):
        blockers.append("leave_material_out_requires_at_least_three_matching_folds")
    if leave_out == "element":
        from collections import defaultdict

        metals = defaultdict(set)
        for row in rows:
            metals[row.get("element")].add((row["material_id"], row["parent_id"]))
        if None in metals or len(metals) != options["folds"] or any(len(v) < 2 for v in metals.values()):
            blockers.append("leave_element_out_requires_verified_metals_and_two_groups_per_element")
    if len({tuple(row["values"]) for row in rows}) < 2 or len(materials) < options["folds"]:
        blockers.append("insufficient_paired_training_variation_or_groups")
    recipe = {
        "features": conventions,
        "request_order": requested,
        "change": "adsorbed_minus_clean",
        "surface": config.get("surface"),
        "bond_window_ev": config.get("bond_window_ev"),
        "grid_policy": config.get("grid_policy", "exact"),
        "charge_dipole": config.get("charge_dipole"),
        "cell_dos_normalization": config.get("cell_dos_normalization", "per_cell"),
        "dos_window_ev": batch["window_ev"],
        "near_fermi_ev": batch["near_fermi_ev"],
        "matrix_spin": batch.get("matrix_spin"),
        "moment_threshold_mu_b": config.get("moment_threshold_mu_b", 0.001),
        "paired_duplicate_tolerance": {"absolute": PAIR_DUPLICATE_ABS_TOL, "relative": PAIR_DUPLICATE_REL_TOL},
    }
    recipe_sha256 = pair_digest(recipe)
    target = labels["target"]
    return {
        "status": "blocked" if blockers else "ready",
        "blockers": sorted(set(blockers)),
        "paired_csv_sha256": paired["sha256"],
        "recipe": recipe,
        "recipe_sha256": recipe_sha256,
        "source_readback": readback if not blockers else {},
        "regression": None
        if blockers
        else {
            "operation": "grouped_regression_v1",
            "features": [
                {
                    "name": name,
                    "unit": conventions[name]["unit"],
                    "source": "paired_electronic:" + recipe_sha256,
                }
                for name in requested
            ],
            "target": target,
            "rows": rows,
            "seed": options["seed"],
            "folds": options["folds"],
            **({"leave_out_by": leave_out} if leave_out else {}),
            "export_model": True,
        },
    }
