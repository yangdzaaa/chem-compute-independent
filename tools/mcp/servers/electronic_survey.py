"""Explicit local frames and selectable energy origins for DOS observations."""

import math
from collections import defaultdict

from chem_compute_vasp.electronic_descriptors import moments


def grid_names(spec):
    parts = spec["density_parts"]
    names = ["CHGCAR", *(p["file"] for p in parts)]
    if len({name.removesuffix(".gz") for name in names}) != len(names) or any(
        "/" in n or "\\" in n or n.startswith(".") or n.upper().startswith("POTCAR") for n in names
    ):
        raise ValueError("invalid_fragment_names")
    return names


def subtract_fragments(combined, parts, directory, policy):
    from pymatgen.io.vasp.outputs import Chgcar
    from scipy.signal import resample

    validate_partition(combined.structure, parts)
    data = combined.data["total"].copy()
    info = []
    for spec in parts:
        part = Chgcar.from_file(str(directory / spec["file"]))
        validate_fragment(combined.structure, part.structure, spec["atoms"])
        grid = part.data["total"]
        before = float(grid.mean())
        shape = grid.shape
        if shape != data.shape:
            if policy != "periodic_fourier":
                raise ValueError("grid_shape_mismatch")
            # Downsample first so no intermediate is larger than both endpoint grids.
            for axis in sorted(range(3), key=lambda i: data.shape[i] / shape[i]):
                if grid.shape[axis] != data.shape[axis]:
                    grid = resample(grid, data.shape[axis], axis=axis)
        after = float(grid.mean())
        if not math.isclose(before, after, rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError("resampling_charge_mismatch")
        data -= grid
        info.append(
            dict(**spec, grid=list(shape), integral_e=before, interpolation_error_e=after - before)
        )
    return data, info


def validate_partition(structure, parts):
    indices = [i for p in parts for i in p["atoms"]]
    if sorted(indices) != list(range(1, len(structure) + 1)):
        raise ValueError("fragment_partition_mismatch")


def validate_fragment(combined, fragment, indices):
    import numpy as np

    lattice = combined.lattice
    if not np.allclose(lattice.matrix, fragment.lattice.matrix, rtol=0, atol=1e-5):
        raise ValueError("fragment_lattice_mismatch")
    if len(indices) != len(fragment):
        raise ValueError("fragment_atom_count_mismatch")
    for idx, site in zip(indices, fragment, strict=True):
        target = combined[idx - 1]
        if target.species != site.species:
            raise ValueError("fragment_species_mismatch")
        distance = lattice.get_distance_and_image(target.frac_coords, site.frac_coords)[0]
        if not math.isfinite(distance) or distance > 1e-4:
            raise ValueError("fragment_position_mismatch")


def local_pattern(state, values, threshold):
    if values is None or threshold is None:
        return "unverified", None
    signs = [0 if abs(v) <= threshold else 1 if v > 0 else -1 for v in values]
    active = set(signs) - {0}
    pattern = "mixed" if len(active) > 1 else "parallel" if active else "nonmagnetic"
    target = {
        "fm": "parallel",
        "afm": "mixed",
        "nm": "nonmagnetic",
        "nonmagnetic": "nonmagnetic",
    }.get(state.lower())
    return pattern, None if target is None else target == pattern


def dataset_groups(base, config, batch, survey, audit, missing):
    """Filter globally invalid identities before splitting methods by context."""
    by_id = {s["id"]: s for s in batch["samples"]}
    rejected = set()
    for key, reasons in zip(base["feature_matrix"]["samples"], missing, strict=True):
        if (
            any(reasons)
            or audit[key]["issues"]
            or base.get("source_checks", {}).get(key, {}).get("status") != "matched"
        ):
            rejected.add(key)
        if survey and survey["records"][key]["issues"]:
            rejected.add(key)
    for group in base["comparable_subsets"]:
        if group["issues"]:
            continue
        candidates = defaultdict(list)
        for key in group["feature_matrix"]["samples"]:
            if key in rejected:
                continue
            spec = config["files"].get(key, {})
            ctx = spec.get("context", {})
            context = (ctx.get("facet"), ctx.get("magnetic_state"))
            if "study" in config:
                energy = spec.get("energy", {})
                context += (
                    energy.get("isolated", {}).get("source_sha256"),
                    energy.get("coverage_ml"),
                    spec.get("adsorption", {}).get("site_label"),
                )
            candidates[context].append(by_id[key])
        for members in candidates.values():
            if len(members) > 1:
                yield members


def survey_windows(root, config, batch, base, sources, audit, files):
    import numpy as np

    from servers.electronic_dataset import grid_filename

    records = {}
    groups = defaultdict(list)
    blockers = []
    recovery = {}
    by_id = defaultdict(list)
    for row in base["rows"]:
        by_id[row["id"]].append(row)
    for sample in batch["samples"]:
        key = sample["id"]
        src = sources.get(key, {})
        spec = config["files"].get(key, {})
        context = spec.get("context", {})
        missing = []
        issues = []
        rec = records[key] = dict(
            context=context,
            missing_files=missing,
            issues=issues,
            moments=[],
            context_verified=False,
        )
        directory = (root / spec.get("directory", ".")).resolve()
        if directory.is_relative_to(root):
            for component in config["components"]:
                names = files.get(component, ())
                if component == "chgdiff" and "density_parts" in spec:
                    try:
                        names = grid_names(spec)
                    except ValueError:
                        issues.append("invalid_fragment_names")
                        continue
                for name in names:
                    path = directory / grid_filename(directory, name)
                    if not path.is_file():
                        missing.append(str(path.relative_to(root)))
        if not src:
            issues.append("check_xml_and_sha256")
            xml = (root / sample["path"]).resolve()
            if xml.is_relative_to(root) and not xml.is_file():
                missing.append(str(xml.relative_to(root)))
        if missing:
            issues.append("recover_matching_companion_files")
        spin = src.get("method", {}).get("ISPIN")
        state = context.get("magnetic_state", "").strip()
        facet = context.get("facet", "").strip()
        rec["ispin"] = spin
        if context:
            if not facet or not state or not context["material_id"].strip():
                issues.append("incomplete_context")
            if (spin == 1 and state.lower() not in {"unpolarized", "nonmagnetic", "nm"}) or (
                spin == 2 and state.lower() == "unpolarized"
            ):
                issues.append("magnetic_state_conflict")
            if (
                spec.get("energy", {}).get("material_id", context["material_id"])
                != context["material_id"]
            ):
                issues.append("material_id_conflict")
            if spin == 2:
                pattern, matched = local_pattern(
                    state, audit[key].get("moments_mu_b"), config.get("moment_threshold_mu_b")
                )
                rec["local_sign_pattern"] = pattern
                if matched is not True:
                    issues.append(
                        "magnetic_state_unverified"
                        if matched is None
                        else "magnetic_state_conflict"
                    )
        groups[(facet, state, spin)].append(key)
        x = np.asarray(src.get("energy_ev", []))
        fermi = src.get("fermi_ev")
        for row in by_id[key]:
            density = np.asarray(row.get("density_states_per_ev", []))
            for request in config.get("dos_windows", []):
                reference = request["reference"]
                window = request["window_ev"]
                zero = fermi
                reason = None
                area = center = width = None
                if reference != "fermi":
                    platform = (
                        audit[key].get("platforms", {}).get(reference.removeprefix("vacuum_"), {})
                    )
                    if not platform.get("surface_checked") or not platform.get("plateau_flat"):
                        reason = "vacuum_unverified"
                        zero = None
                    else:
                        zero = platform["vacuum_ev"]
                if row.get("projection_error") or not row["spin"]:
                    reason = row["missing"][0]
                if not all(map(math.isfinite, window)) or window[0] >= window[1]:
                    reason = "invalid_window"
                diagnostics = {}
                if config.get("dos_window_diagnostics"):
                    metric_windows = {"occupied_states": None, "near_fermi_states": None}
                    metric_values = dict.fromkeys(metric_windows)
                    diagnostics = dict(
                        **metric_values, metric_windows_ev=metric_windows,
                        grid_sensitivity=None,
                    )
                if not reason:
                    origin = fermi - zero
                    axis = x + origin
                    area, center, width = moments(axis, density, window)
                    if diagnostics and area is not None:
                        radius = batch["near_fermi_ev"]
                        for metric, bounds in (
                            ("occupied_states", [window[0], min(window[1], origin)]),
                            ("near_fermi_states", [
                                max(window[0], origin - radius), min(window[1], origin + radius)
                            ]),
                        ):
                            if bounds[0] < bounds[1]:
                                metric_windows[metric] = bounds
                                diagnostics[metric] = moments(axis, density, bounds)[0]
                            else:
                                diagnostics[metric] = 0.0
                        indices = np.unique(np.r_[np.arange(0, len(axis), 2), len(axis) - 1])
                        coarse = moments(axis[indices], density[indices], window)
                        diagnostics["grid_sensitivity"] = {
                            "points": len(axis),
                            "coarse_points": len(indices),
                            "full_minus_coarse": [
                                None if a is None or b is None or len(indices) == len(axis) else a - b
                                for a, b in zip((area, center, width), coarse, strict=True)
                            ],
                        }
                    if area is None:
                        reason = "window_outside_grid"
                    elif center is None:
                        reason = "nonpositive_weight"
                    elif width is None:
                        reason = "negative_variance"
                rec["moments"].append(
                    dict(
                        **request,
                        site=row["site"],
                        atoms=row.get("atoms"),
                        orbital=row["orbital"],
                        spin=row["spin"],
                        zero_ev=zero,
                        states=area,
                        center_ev=center,
                        width_ev=width,
                        reason=reason,
                        **diagnostics,
                    )
                )
            if not batch.get("curves"):
                row.pop("density_states_per_ev", None)
        if not batch.get("curves"):
            src.pop("energy_ev", None)
        if any(r.get("projection_error") or r["spin"] is None for r in by_id[key]):
            issues.append("check_site_indices_and_recover_xml_with_pdos")
        if issues:
            recovery[key] = dict(issues=issues, missing_files=missing)
            blockers.extend(key + ":" + reason for reason in issues)
    if len(groups) > 1:
        blockers.append("mixed_facet_or_magnetic_context")
    return dict(
        context_conflict=len(groups) > 1
        or any(
            any(
                "magnetic" in issue or "context" in issue or "material_id" in issue
                for issue in r["issues"]
            )
            for r in records.values()
        ),
        records=records,
        blockers=blockers,
        summary=dict(
            recovery=recovery,
            groups=[
                dict(facet=f, magnetic_state=m, ispin=s, samples=v)
                for (f, m, s), v in groups.items()
            ],
        ),
    )
