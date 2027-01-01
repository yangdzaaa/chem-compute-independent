"""Join periodic electronic observations without modifying the DOS training contract."""

import csv
import hashlib
import io
import json
import math
from functools import lru_cache
from urllib.parse import quote, unquote

from chem_compute_vasp.electronic_descriptors import (
    cache_activity,
    digest_at,
    dos_batch,
    field_observation,
    file_stamp,
    incremental_digest,
    ordered_map,
    selected_atom_indices,
    unchanged,
)

FILES = {
    "coop": ["COOPCAR.lobster", "ICOOPLIST.lobster", "lobsterout"],
    "elf": ["ELFCAR"],
    "chgdiff": ["CHGDIFF"],
    "spin_chgdiff": ["CHGDIFF"],
    "bader": ["ACF.dat"],
    "ddec": ["DDEC6_even_tempered_net_atomic_charges.xyz"],
    "locpot": ["LOCPOT"],
    "moments": ["OUTCAR"],
    "cohp": ["COHPCAR.lobster", "ICOHPLIST.lobster", "lobsterout"],
}
CHARGE_GRID_COMPONENTS = {"chgdiff", "spin_chgdiff"}


def sampled_sites(source, sites):
    """Evaluate only the unique atoms used by the requested site features."""
    indices = sorted({atom for atoms in (sites or {}).values() for atom in atoms})
    position = {atom: i for i, atom in enumerate(indices)}
    return (
        [source["fractional"][atom - 1] for atom in indices],
        {name: [position[atom] for atom in atoms] for name, atoms in (sites or {}).items()},
    )


def companion_sites(source, provenance, selections):
    """Resolve the geometry of a site independently of its projection availability."""
    observed = {(r["site"], r["orbital"]): r for r in provenance}
    sites, failures, ambiguous = {}, {}, set()
    if source is None:
        return sites, list(observed.values()), failures, ambiguous
    symbols = source["symbols"]
    for selection in selections:
        site, orbital = selection["site"], selection["orbital"]
        if orbital == "total":
            continue
        name = quote(site, safe="").replace(".", "%2E")
        try:
            if selection.get("mapped"):
                atoms = source.get("site_atoms", {}).get(site)
                if not atoms:
                    raise ValueError("site_map_missing")
                selection = dict(selection, atoms=atoms)
            atoms = selected_atom_indices(symbols, selection)
        except ValueError as exc:
            failures[name] = str(exc)
            continue
        observed.setdefault((site, orbital), {
            "site": site, "orbital": orbital, "atoms": atoms,
            "species": [symbols[atom - 1] for atom in atoms],
        })
        canonical = sorted(atoms)
        if sites.setdefault(name, canonical) != canonical:
            ambiguous.add(name)
            failures[name] = "ambiguous_site_atoms"
    for name in ambiguous:
        sites.pop(name)
    return sites, list(observed.values()), failures, ambiguous


COMPRESSED_GRIDS = {"CHGCAR", "AECCAR0", "AECCAR2", "CHGDIFF", "ELFCAR", "LOCPOT"}


def grid_filename(directory, name):
    path = directory / name
    gz = directory / (name + ".gz")
    if name in COMPRESSED_GRIDS and not (path.exists() or path.is_symlink()) and gz.is_file():
        return gz.name
    return name


def hashes(directory, names, incremental, *, verified=None):
    result = {}
    stamps = []
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 256_000_000:
            raise ValueError("file_missing_or_oversized")
        stamp = file_stamp(path)
        stamps.append((path, stamp))
        if verified and path in verified:
            old_stamp, digest = verified[path]
            if old_stamp != stamp:
                raise ValueError("source_changed_during_read")
            result[name] = digest
        else:
            result[name] = (incremental_digest if incremental else digest_at.__wrapped__)(path, stamp)
    return result, tuple(stamps)


def match_positions(source, coords):
    from pymatgen.core import Lattice

    lattice = Lattice(source["lattice_angstrom"])
    actual = lattice.get_fractional_coords(coords)
    for a, b in zip(source["fractional"], actual, strict=True):
        dist = lattice.get_distance_and_image(a, b)[0]
        if not math.isfinite(dist) or dist > 1e-4:
            raise ValueError("ordered_positions_mismatch")


def reduce_slab(path, source, coordinates):
    from chem_compute_vasp.electronic_field import open_grid, read_grid_header, reduce_grid

    with open_grid(path) as stream:
        structure, shape = read_grid_header(stream)
        verify_grid_structure(structure, source)
        reduced = reduce_grid([stream], shape, coordinates)
    if reduced["component_counts"] != [1]:
        raise ValueError("scalar_grid_required")
    return {
        "grid": list(shape),
        "profile": reduced["profile"].tolist(),
        "sites": reduced["sites"].tolist(),
        "lattice": structure.lattice.matrix.tolist(),
        "ion_c": structure.frac_coords[:, 2].tolist(),
    }


def local_potential_definition(parameters):
    if parameters.get("LVHAR") is True and parameters.get("LVTOT") is not True:
        return "ionic_hartree"
    if parameters.get("LVTOT") is True and parameters.get("LVHAR") is not True:
        return "total_local"
    return None


def vacuum_density_profile(path, source, stamp, digest, *, cache=None):
    from chem_compute_vasp.electronic_field import open_grid, read_grid_header, reduce_grid

    def read():
        with open_grid(path) as stream:
            structure, shape = read_grid_header(stream)
            verify_grid_structure(structure, source)
            reduced = reduce_grid([stream], shape)
        unchanged([(path, stamp)])
        return json.dumps([list(shape), (reduced["profile"] / structure.volume).tolist()], allow_nan=False)

    key = ["vacuum_density.v1", digest, source["source_sha256"]]
    result = json.loads(cache.get(key, read, count=False) if cache else read())
    unchanged([(path, stamp)])
    return result


def slab(path, source, options, sites=None, *, cache=None, stamp=None, density=None):
    import numpy as np

    params = source.get("output_parameters", {})
    if params.get("LVHAR") is True and params.get("LVTOT") is True:
        raise ValueError("conflicting_locpot_definition")
    coordinates, slots = sampled_sites(source, sites if options.get("local_potential") else None)
    if cache is None:
        reduced = reduce_slab(path, source, coordinates)
    else:
        def compute():
            result = reduce_slab(path, source, coordinates)
            unchanged([stamp])
            return json.dumps(result, allow_nan=False)

        reduced = json.loads(cache.get(
            ["locpot_grid.v2", stamp[0].name, options["grid_sha256"], source["source_sha256"], coordinates],
            compute, count=False,
        ))
    windows = options["windows"]
    a, b = windows["lower"]
    c, d = windows["upper"]
    if not 0 <= a < b <= c < d <= 1:
        raise ValueError("ordered_disjoint_windows_required")
    profile = np.asarray(reduced["profile"])
    surface = options.get("surface", {})
    origin = surface.get("origin_c", 0)
    sign = surface.get("axis_sign", 1)
    lattice = np.asarray(reduced["lattice"])
    normal = np.cross(*lattice[:2])
    normal /= np.linalg.norm(normal)
    if normal @ lattice[2] < 0:
        normal = -normal
    height = float(normal @ lattice[2])
    x = ((np.arange(len(profile)) / len(profile) - origin) * sign) % 1
    ions = ((np.asarray(reduced["ion_c"]) - origin) * sign) % 1
    clearances = {"lower": (float(ions.min()) - b) * height, "upper": (c - float(ions.max())) * height}
    dipole = {name: params.get(name) for name in ("LDIPOL", "IDIPOL", "DIPOL")}
    density_limit = options.get("vacuum_density_limit_e_per_angstrom3")
    density_profile = None
    if density_limit is not None:
        if not math.isfinite(density_limit) or density_limit < 0:
            raise ValueError("invalid_vacuum_density_limit")
        density_reason = "vacuum_density_missing" if density is None else density.get("reason")
        if not density_reason:
            if density["grid"] != reduced["grid"]:
                density_reason = "vacuum_density_grid_mismatch"
            else:
                density_profile = np.asarray(density["values"])
    values = {}
    details = {}
    for side, (lo, hi) in windows.items():
        mask = (x >= lo) & (x < hi)
        points = profile[mask]
        span = None
        vacuum = None
        density_max = None
        reason = None
        if surface and clearances[side] < surface["clearance_angstrom"] - 1e-8:
            reason = "surface_windows_overlap_or_too_close"
        elif dipole["LDIPOL"] is True and dipole["IDIPOL"] != 3:
            reason = "slab_dipole_axis_unverified"
        elif len(points) < 2 or not np.isfinite(points).all():
            reason = "insufficient_vacuum_planes"
        else:
            span = float(np.ptp(points))
            vacuum = float(points.mean())
            if span > options["max_range_ev"]:
                reason = "nonflat_vacuum_window"
        if density_profile is not None and mask.any():
            density_max = float(np.abs(density_profile[mask]).max())
        if reason is None and density_limit is not None:
            reason = density_reason or (
                "vacuum_charge_above_limit" if density_max is not None and density_max > density_limit else None
            )
        details[side] = {
            "normal": (normal * sign * (1 if side == "upper" else -1)).tolist(),
            "origin_c": origin,
            "axis_sign": sign,
            "surface_checked": bool(surface),
            "minimum_clearance_angstrom": min(clearances.values()),
            "side_clearance_angstrom": clearances[side],
            "normal_height_angstrom": height,
            "fermi_ev": source["fermi_ev"],
            "window": [lo, hi],
            "planes": len(points),
            "span_ev": span,
            "vacuum_ev": vacuum,
            "plateau_flat": reason is None,
            "reason": reason,
            "dipole_correction": dipole,
            "potential_definition": local_potential_definition(params),
        }
        if density_limit is not None:
            details[side]["density_check"] = {
                "peak_abs_e_per_angstrom3": density_max, "limit_e_per_angstrom3": density_limit,
                "source_sha256": density.get("sha256") if density else None,
            }
        values["work_function." + side] = (
            vacuum - source["fermi_ev"] if reason is None else None
        )
    if options.get("local_potential"):
        local = np.asarray(reduced["sites"])
        for site, ids in slots.items():
            values[site + ".potential_minus_ef"] = float(
                local[ids].mean() - source["fermi_ev"]
            )
    return values, details


def site_properties(component, path, source, spec, sites, details=None):
    from servers.electronic_post import parse_bader_acf

    if component == "ddec":
        data = field_observation(path, {})["atoms"]
        if [r["symbol"] for r in data] != source["symbols"]:
            raise ValueError("species_mismatch")
        match_positions(source, [r["xyz_angstrom"] for r in data])
        arrays = {"ddec_net": [r["net_charge_e"] for r in data]}
        if details is not None:
            details["ddec_sum_e"] = math.fsum(arrays["ddec_net"])
    elif component == "bader":
        data = parse_bader_acf(path)
        if data.get("reason"):
            raise ValueError(data["reason"])
        if data["atom_count"] != len(source["symbols"]):
            raise ValueError("atom_count_mismatch")
        if data["electron_balance_status"] == "inconsistent":
            raise ValueError("bader_electron_balance_mismatch")
        match_positions(source, data["xyz_angstrom"])
        arrays = {"bader_basin": data["basin_electrons"]}
        if details is not None and data["vacuum_e"] is not None:
            details["bader_total_e"] = math.fsum(data["basin_electrons"]) + data["vacuum_e"]
        valences = spec.get("valence_e")
        recorded = source.get("atom_valence_e")
        if valences is None:
            valence_issue = "bader_valence_not_declared"
        elif len(valences) != len(source["symbols"]):
            valence_issue = "bader_valence_atom_count_mismatch"
        elif any(v <= 0 or not math.isfinite(v) for v in valences):
            valence_issue = "invalid_valence"
        elif recorded is not None and any(
            abs(expected - actual) > 1e-5 for expected, actual in zip(recorded, valences, strict=True)
        ):
            valence_issue = "bader_valence_vasprun_mismatch"
        else:
            valence_issue = None
            arrays["bader_net"] = [
                v - q for v, q in zip(valences, data["basin_electrons"], strict=True)
            ]
        if details is not None:
            evidence = details["bader"] = {
                "valence_source": "vasprun.xml.atominfo" if recorded is not None else "declared",
                "valence_status": valence_issue or ("matched" if recorded is not None else "unverified"),
            }
            if valence_issue:
                evidence["feature_issues"] = {site + ".bader_net": valence_issue for site in sites}
            if source.get("atom_valence_issue"):
                evidence["source_issue"] = source["atom_valence_issue"]
    else:
        arrays = {"moment": moments(path, source, spec.get("outcar_sha256"))}
        if details is not None:
            details["moments_mu_b"] = arrays["moment"]
    return {
        f"{site}.{feature}": sum(array[i - 1] for i in ids)
        for site, ids in sites.items()
        for feature, array in arrays.items()
    }


def moments(path, source, expected_sha256=None):
    from chem_compute_vasp.electronic_moments import final_collinear_moments

    if source["method"]["ISPIN"] != 2:
        raise ValueError("collinear_spin_required")
    coords, fermi, values = final_collinear_moments(path, len(source["symbols"]), expected_sha256)
    if abs(fermi - source["fermi_ev"]) > 1e-3:
        raise ValueError("fermi_mismatch")
    match_positions(source, coords)
    return values


def bond_cumulative(grid, channel, energies):
    """Interpolate a cumulative curve consistently with linear raw values."""
    import numpy as np

    grid = np.asarray(grid)
    raw = np.asarray(channel["raw"])
    integral = np.asarray(channel["integrated_raw"])
    lower = np.clip(np.searchsorted(grid, energies, side="right") - 1, 0, len(grid) - 2)
    interval = grid[lower + 1] - grid[lower]
    offset = np.asarray(energies) - grid[lower]
    fraction = offset / interval
    left, right = raw[lower], raw[lower + 1]
    segment = offset * (left + fraction * (right - left) / 2)
    step_error = integral[lower + 1] - integral[lower] - interval * (left + right) / 2
    return integral[lower] + segment + fraction * step_error


def integrate_bond(energy, channel, window, kind):
    import numpy as np
    from scipy.integrate import trapezoid

    lo, hi = window
    grid = np.asarray(energy)
    if not grid[0] <= lo < hi <= grid[-1]:
        raise ValueError("bond_window_outside_grid")
    knots = np.r_[lo, grid[(grid > lo) & (grid < hi)], hi]
    raw = np.interp(knots, grid, channel["raw"])
    # Split linear segments at sign changes before integrating their positive parts.
    idx = np.flatnonzero(raw[:-1] * raw[1:] < 0)
    zeros = knots[idx] - raw[idx] * np.diff(knots)[idx] / np.diff(raw)[idx]
    x = np.sort(np.r_[knots, zeros])
    y = np.interp(x, knots, raw)
    signed = -y if kind == "cohp" else y
    integral = float(trapezoid(y, x))
    cumulative = bond_cumulative(grid, channel, [lo, hi])
    delta = float(cumulative[1] - cumulative[0])
    listed = channel["list_value_raw"]
    return dict(
        raw=integral,
        bonding=float(trapezoid(np.maximum(signed, 0), x)),
        antibonding=float(trapezoid(np.minimum(signed, 0), x)),
        cumulative_delta=delta,
        residual=integral - delta,
        list_residual=None if listed is None else float(bond_cumulative(grid, channel, 0) - listed),
    )


def bond(directory, source, spec, sites, kind="cohp", *, population=None, quality=None, spectrum=None, strict=True):
    import re

    import numpy as np
    from pymatgen.core import Lattice

    from servers.electronic_post import lobster_filename, parse_lobster_cohp, parse_lobster_output

    quality = quality or parse_lobster_output(directory / lobster_filename(directory, "lobsterout"))
    if not quality["finished"] or not quality["spilling_by_occurrence_percent"]:
        raise ValueError("lobster_quality_missing")
    if kind in quality.get("skipped_populations", []):
        raise ValueError("lobster_log_skipped_curve_output")
    spilling = quality["spilling_by_occurrence_percent"]
    if any(v < 0 or not math.isfinite(v) for v in spilling):
        raise ValueError("invalid_projection_spilling")
    if "max_spilling_percent" in spec and max(spilling) > spec["max_spilling_percent"]:
        raise ValueError("projection_insufficient")
    label = spec["bond_label"]
    result = spectrum if spectrum is not None else parse_lobster_cohp(directory, label, kind, population=population)
    if "fermi_ev" in source and abs(result["fermi_ev"] - source["fermi_ev"]) > 1e-3:
        raise ValueError("lobster_fermi_mismatch")
    if result["spin_polarized"] != (source["method"]["ISPIN"] == 2):
        raise ValueError("bond_spin_mismatch")
    if len(spilling) != (2 if result["spin_polarized"] else 1):
        raise ValueError("lobster_spilling_spin_count_mismatch")
    charge_spilling = quality.get("charge_spilling_by_occurrence_percent", [])
    if charge_spilling and (
        len(charge_spilling) != len(spilling) or any(v < 0 or not math.isfinite(v) for v in charge_spilling)
    ):
        raise ValueError("invalid_charge_spilling_evidence")
    record = result["list_record"]
    ids = result["sites_1based"]
    if record and record.get("multiplicity", 1) != 1:
        raise ValueError("aggregated_bond_multiplicity_requires_periodic_images")
    if (
        not record
        or record["translation"] is None
        or len(ids) != 2
        or not all(1 <= i <= len(source["symbols"]) for i in ids)
    ):
        raise ValueError("periodic_bond_required")
    if [re.sub(r"\d+$", "", s) for s in record["endpoints"]] != [
        source["symbols"][i - 1] for i in ids
    ]:
        raise ValueError("bond_species_mismatch")
    a, b = (np.array(source["fractional"][i - 1]) for i in ids)
    length = np.linalg.norm(
        Lattice(source["lattice_angstrom"]).get_cartesian_coords(b + record["translation"] - a)
    )
    if abs(length - result["length_angstrom"]) > 1e-3:
        raise ValueError("bond_image_mismatch")
    matched = [s for s, atoms in sites.items() if set(ids).intersection(atoms)]
    if not matched:
        raise ValueError("bond_outside_site")
    energies = result["energy_ev"]
    if len(energies) < 2 or not energies[0] <= 0 <= energies[-1] or not (np.diff(energies) > 0).all():
        raise ValueError("lobster_relative_grid_required")
    values = {}
    integrals = {}
    feature_issues = {}
    for channel, data in result["channels"].items():
        spin = channel if result["spin_polarized"] else "unpolarized"
        listed = data["list_value_raw"]
        issue = data.get("list_issue")
        if listed is not None:
            list_residual = float(bond_cumulative(energies, data, 0) - listed)
            if "integral_tolerance" in spec and abs(list_residual) > spec["integral_tolerance"]:
                issue = "integral_mismatch:" + spin
        if issue:
            if strict:
                raise ValueError(issue)
            feature_issues["i" + kind + "." + spin] = issue
        else:
            values["i" + kind + "." + spin] = listed
        values[kind + "_at_ef." + spin] = float(np.interp(0, energies, data["raw"]))
        if "bond_window_ev" in spec:
            lo, hi = spec["bond_window_ev"]
            if not strict and not energies[0] <= lo < hi <= energies[-1]:
                feature_issues[kind + "_window." + spin] = "bond_window_outside_grid"
                continue
            check = integrate_bond(energies, data, spec["bond_window_ev"], kind)
            integrals[spin] = check
            if (
                "integral_tolerance" in spec
                and abs(check["residual"]) > spec["integral_tolerance"]
            ):
                if strict:
                    raise ValueError("integral_mismatch:" + spin)
                feature_issues[kind + "_window." + spin] = "integral_mismatch:" + spin
            else:
                values[kind + "_window." + spin] = check["raw"]
    endpoint_species = {source["symbols"][i - 1] for i in ids}
    return values, {
        "label": label,
        "sites": matched,
        "indices": ids,
        "length_angstrom": float(length),
        "translation": record["translation"],
        "multiplicity": record.get("multiplicity", 1),
        "spilling_percent": quality["spilling_by_occurrence_percent"],
        "charge_spilling_percent": charge_spilling,
        **({"_spectrum": result} if spec.get("spectra") else {}),
        "reference": "LOBSTER Fermi",
        "fermi_ev": result["fermi_ev"],
        "integrals": integrals,
        "orbital_pairs": result["orbital_pairs"],
        "endpoint_basis": {
            symbol: quality.get("reported_basis", {}).get(symbol)
            for symbol in sorted(endpoint_species)
        },
        "window_ev": spec.get("bond_window_ev"),
        "bonding_convention": result["convention"],
        "sign": "raw",
        **({"feature_issues": feature_issues} if feature_issues else {}),
    }


def bond_key(indices, image):
    forward = (*indices, *image)
    reverse = (*indices[::-1], *(-coordinate for coordinate in image))
    return min(forward, reverse)


def bond_set(directory, source, spec, sites, kind, *, parsed=None, population=None, quality=None):
    from statistics import fmean, pstdev

    from servers.electronic_post import (
        lobster_filename,
        parse_lobster_output,
        read_lobster_population,
    )

    labels = spec["bond_labels"]
    if "bond_label" in spec:
        raise ValueError("choose_single_bond_or_bond_set")
    if parsed is None:
        population = population or read_lobster_population(directory, kind)
        quality = quality or parse_lobster_output(directory / lobster_filename(directory, "lobsterout"))
    else:
        quality = parsed["quality"]
    records, rows, errors, seen = [], [], {}, set()
    for label in labels:
        try:
            spectrum = None
            if parsed is not None:
                if label in parsed["errors"]:
                    raise ValueError(parsed["errors"][label])
                spectrum = parsed["curves"][label]
            row, info = bond(
                directory, source, dict(spec, bond_label=label), sites, kind,
                population=population, quality=quality, spectrum=spectrum, strict=False,
            )
            key = bond_key(info["indices"], info["translation"])
            if key in seen:
                raise ValueError("duplicate_periodic_bond")
            seen.add(key)
        except ValueError as exc:
            errors[label] = str(exc)
        else:
            rows.append(row)
            records.append(info)
    suffixes = ("up", "down") if source["method"]["ISPIN"] == 2 else ("unpolarized",)
    metrics = ["i" + kind, kind + "_at_ef"]
    if "bond_window_ev" in spec:
        metrics.append(kind + "_window")
    values, missing = {}, {}
    for metric in metrics:
        for spin in suffixes:
            key = f"{metric}.{spin}"
            column = [row[key] for row in rows if key in row]
            issues = errors | {
                member["label"]: member["feature_issues"][key]
                for member in records if key in member.get("feature_issues", {})
            }
            for stat, reduce in (("mean", fmean), ("std", pstdev)):
                name = f"bond_set.{key}.{stat}"
                if len(column) == len(labels):
                    values[name] = reduce(column)
                else:
                    missing[name] = "bond_set_incomplete:" + ",".join(
                        f"{label}={reason}" for label, reason in sorted(issues.items())
                    )
    return values, {
        "members": records, "errors": errors, "feature_issues": missing,
        "endpoint_basis": {
            symbol: basis for member in records
            for symbol, basis in member["endpoint_basis"].items()
        },
    }


def bond_component(directory, component, before, context, stamps, cache):
    from servers.electronic_post import (
        parse_lobster_cohp,
        parse_lobster_output,
        read_lobster_population,
    )

    source, sites, spec = json.loads(context)
    labels = sorted(spec["bond_labels"]) if "bond_labels" in spec else [spec["bond_label"]]
    curve, listing, log = [path for path, _ in stamps]

    def read_quality():
        return json.dumps(parse_lobster_output(log), allow_nan=False)

    def read():
        population = read_lobster_population(directory, component, filenames=(curve.name, listing.name))
        parsed = {"curves": {}, "errors": {}}
        for label in labels:
            try:
                parsed["curves"][label] = parse_lobster_cohp(directory, label, component, population=population)
            except ValueError as exc:
                parsed["errors"][label] = str(exc)
        unchanged(stamps[:2])
        return json.dumps(parsed, allow_nan=False)

    quality = json.loads(cache.get(["lobster_quality.v1", str(log), before[log.name]], read_quality, count=False))
    parsed = json.loads(cache.get([
        "lobster_curves.v6", str(directory), component, before[curve.name], before[listing.name],
        curve.name, listing.name, labels,
    ], read))
    parsed["quality"] = quality
    if "bond_labels" in spec:
        values, detail = bond_set(directory, source, spec, sites, component, parsed=parsed)
    else:
        label = labels[0]
        if label in parsed["errors"]:
            raise ValueError(parsed["errors"][label])
        values, detail = bond(
            directory, source, spec, sites, component,
            quality=parsed["quality"], spectrum=parsed["curves"][label], strict=False,
        )
    return json.dumps([values, {component: detail}], allow_nan=False)


def verify_grid_structure(structure, source):
    import numpy as np

    if [s.specie.symbol for s in structure] != source["symbols"] or not np.allclose(
        structure.lattice.matrix, source["lattice_angstrom"], atol=1e-5, rtol=0
    ):
        raise ValueError("grid_structure_mismatch")
    match_positions(source, structure.cart_coords)


def static_receipt(
    root, source, path, digest, receipts, *, raw_run=None, derived=False, input_hashes=None
):
    from chem_compute_core.artifact_provenance import ArtifactReceiptModel
    from chem_compute_core.local_engine_files import local_reference_path
    from chem_compute_vasp.electronic_descriptors import verified_file

    name = "vasprun.xml" if raw_run is None and not derived else path.name
    ref = receipts.get(name)
    if ref is None:
        raise ValueError("artifact_receipt_missing:" + name)
    receipt_path, stamp = verified_file(root, ref, 8_000_000, incremental=True)
    receipt = ArtifactReceiptModel.model_validate_json(receipt_path.read_bytes())
    unchanged([(receipt_path, stamp)])
    if (
        receipt.sha256 != digest.lower()
        or receipt.byte_size != path.stat().st_size
        or local_reference_path(receipt.uri).resolve() != path
        or receipt.metadata.get("task_id") != source.get("task_id")
        or not receipt.run_ref
        or receipt.artifact_role not in {"output", "raw_output", "derived_output"}
    ):
        raise ValueError("artifact_identity_mismatch:" + name)
    if derived and receipt.metadata.get("parent_xml_sha256") != source["source_sha256"].lower():
        raise ValueError("derived_parent_xml_mismatch:" + name)
    if raw_run is not None and not derived and receipt.run_ref != raw_run:
        raise ValueError("artifact_run_ref_mismatch:" + name)
    if input_hashes:
        observed = receipt.metadata.get("input_sha256")
        if not isinstance(observed, dict) or any(observed.get(k) != v for k, v in input_hashes.items()):
            raise ValueError("partition_input_digest_mismatch:" + name)
    return receipt.run_ref


@lru_cache(maxsize=16)
def static_grid_stats(path, stamp, digest):
    from chem_compute_vasp.electronic_field import open_grid, read_grid_header, reduce_grid

    with open_grid(path) as stream:
        structure, shape = read_grid_header(stream)
        result = reduce_grid([stream], shape, planar=False)
    unchanged([(path, stamp)])
    return structure, shape, result["component_counts"][0], result["input_means"][0]


def check_static_evidence(root, directory, source, evidence, components, incremental, cache):
    params = source["output_parameters"]
    if not source.get("task_id") or not (
        source["electronic_converged"] is True and source["ionic_converged"] is True
        and params["NSW"] == 0 and type(params["ICHARG"]) is int and 0 <= params["ICHARG"] < 10
    ):
        raise ValueError("converged_static_scf_required")
    if source.get("method_issues"):
        raise ValueError("static_method_incomplete_or_conflicting")
    receipts = evidence["receipts"]
    xml = (root / source["path"]).resolve()
    run = static_receipt(root, source, xml, source["source_sha256"], receipts)
    reference = evidence.get("charge_reference")
    names = ["CHGCAR"]
    if components.intersection({"bader", "ddec"}) and reference is None:
        raise ValueError("charge_partition_reference_required")
    if reference == "paw_all_electron":
        if params["LAECHG"] is not True:
            raise ValueError("all_electron_density_write_unverified")
        names.extend(["AECCAR0", "AECCAR2"])
    filenames = [grid_filename(directory, name) for name in names]
    digests, stamps = hashes(directory, filenames, incremental)
    grids = {}
    tolerance = evidence["electron_tolerance_e"]
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("positive_electron_tolerance_required")
    for name, (path, stamp) in zip(names, stamps, strict=True):
        digest = digests[path.name]
        static_receipt(root, source, path, digest, receipts, raw_run=run)

        def inspect(path=path, stamp=stamp, digest=digest):
            structure, shape, count, integral = static_grid_stats(path, stamp, digest)
            verify_grid_structure(structure, source)
            return json.dumps([shape, count, integral], allow_nan=False)

        shape, count, integral = json.loads(
            cache.get(["static_grid.v1", source["source_sha256"], name, digest], inspect)
            if cache else inspect()
        )
        if count != (source["method"]["ISPIN"] if name == "CHGCAR" else 1):
            raise ValueError("static_charge_spin_mismatch:" + name)
        if name != "CHGCAR" and list(shape) != grids["CHGCAR"]["shape"]:
            raise ValueError("all_electron_grid_mismatch:" + name)
        if name == "CHGCAR" and (
            source.get("electrons") is None or abs(source["electrons"] - integral) > tolerance
        ):
            raise ValueError("chgcar_electron_balance_mismatch")
        grids[name] = {"shape": list(shape), "components": count, "integral_e": integral, "sha256": digest}
        if path.name != name:
            grids[name]["file"] = path.name
    potential = local_potential_definition(params)
    # This returns consistency of the local evidence, not issuer authentication.
    unchanged(stamps)
    return {
        "status": "matched", "run_ref": run, "grids": grids,
        "charge_reference": reference, "local_potential": potential,
        "artifact_names": ["vasprun.xml", *filenames],
    }, stamps


CHARGE_DIPOLE = "charge_difference.dipole_normal"
CHARGE_SIDE_UNITS = {
    f"charge_difference.{quantity}.{side}": unit
    for quantity, unit in (("charge", "e"), ("dipole_normal", "e*angstrom"))
    for side in ("lower", "upper")
}


def charge_dipole(profile, lattice, ion_c, volume, surface, options, neutral):
    """First moment of physical charge difference on a declared slab branch."""
    import numpy as np

    normal = np.cross(*lattice[:2])
    normal /= np.linalg.norm(normal)
    if normal @ lattice[2] < 0:
        normal = -normal
    height = float(normal @ lattice[2])
    origin, sign = surface["origin_c"], surface["axis_sign"]
    n = len(profile)
    position = ((np.arange(n) / n - origin) * sign) % 1
    cut_density = float(np.max(np.abs(profile[[position.argmin(), position.argmax()]])) / volume)
    ion_height = ((np.asarray(ion_c) - origin) * sign) % 1
    clearance = float(min(ion_height.min(), 1 - ion_height.max()) * height)
    reason = None
    if neutral is not True:
        reason = "dipole_requires_neutral_charge_difference"
    elif n < 3:
        reason = "dipole_grid_too_coarse"
    elif (
        clearance < surface["clearance_angstrom"] - 1e-8
        or cut_density > options["cut_density_max_e_per_angstrom3"]
    ):
        reason = "dipole_cut_not_in_vacuum"
    split = options.get("side_split_fraction")
    side_features = {}
    side_reasons = {}
    if split is not None:
        lower = position < split
        for side, mask in (("lower", lower), ("upper", ~lower)):
            side_reason = reason or (None if mask.any() else "charge_side_has_no_planes")
            charge_name = f"charge_difference.charge.{side}"
            dipole_name = f"charge_difference.dipole_normal.{side}"
            if side_reason:
                side_reasons.update({charge_name: side_reason, dipole_name: side_reason})
            side_features.update({
                charge_name: (
                    None if side_reason else -float(profile[mask].sum()) / n
                ),
                dipole_name: (
                    None if side_reason else -float(profile[mask] @ position[mask]) * height / n
                ),
            })
    return {
        "value": None if reason else -float(np.mean(profile * position)) * height,
        "unit": "e*angstrom",
        "reason": reason,
        "normal": (normal * sign).tolist(),
        "origin_c": origin,
        "cut_density_e_per_angstrom3": cut_density,
        "ion_clearance_angstrom": clearance,
        "convention": "negative first moment of VASP electron population difference",
        **({
            "side_split_fraction": split, "side_features": side_features, "side_reasons": side_reasons,
        } if split is not None else {}),
    }


def reduce_site_grid(path, src, coordinates, component, parts, policy, planar):
    from contextlib import ExitStack

    from chem_compute_vasp.electronic_field import open_grid, read_grid_header, reduce_grid

    from servers.electronic_survey import validate_fragment, validate_partition

    with ExitStack() as stack:
        streams = [stack.enter_context(open_grid(path))]
        structure, shape = read_grid_header(streams[0])
        verify_grid_structure(structure, src)
        if parts:
            validate_partition(structure, parts)
        for part in parts:
            stream = stack.enter_context(open_grid(path.parent / part["file"]))
            fragment, grid = read_grid_header(stream)
            validate_fragment(structure, fragment, part["atoms"])
            if grid != shape:
                if component == "spin_chgdiff":
                    raise ValueError("spin_density_requires_exact_shape")
                if policy == "periodic_fourier":
                    if path.suffix.lower() == ".gz" or any(p["file"].lower().endswith(".gz") for p in parts):
                        raise ValueError("compressed_grid_requires_exact_shape")
                    return None
                raise ValueError("grid_shape_mismatch")
            streams.append(stream)
        reduced = reduce_grid(
            streams, shape, coordinates,
            difference=component in CHARGE_GRID_COMPONENTS, elf=component == "elf", planar=planar,
            collinear_spin=component == "spin_chgdiff",
        )
    counts = reduced["component_counts"]
    if component == "elf" and counts != [1]:
        raise ValueError("scalar_elf_required")
    reduced.update(
        grid=list(shape), volume=structure.volume, sites=reduced["sites"].tolist(),
        profile=reduced["profile"].tolist() if planar else None,
        lattice=structure.lattice.matrix.tolist() if planar else None,
        ion_c=structure.frac_coords[:, 2].tolist() if planar else None,
    )
    return reduced


def density_electron_balance(source, spec, combined_e, fragments):
    tolerance = spec.get("density_source_tolerance_e")
    if tolerance is None:
        return None
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("positive_density_source_tolerance_required")
    if not fragments:
        raise ValueError("density_source_balance_requires_fragments")
    expected = source.get("electrons")
    if expected is None:
        raise ValueError("combined_density_nelect_unavailable")
    residual = combined_e - expected
    if abs(residual) > tolerance:
        raise ValueError("combined_density_nelect_mismatch")
    for fragment in fragments:
        declared = fragment.get("expected_electrons")
        if declared is None or not math.isfinite(declared) or declared <= 0:
            raise ValueError("fragment_nelect_required:" + fragment["file"])
        delta = fragment["integral_e"] - declared
        if abs(delta) > tolerance:
            raise ValueError("fragment_density_nelect_mismatch:" + fragment["file"])
        fragment["electron_residual_e"] = delta
    return {
        "combined_nelect_e": expected, "combined_integral_e": combined_e,
        "combined_residual_e": residual, "tolerance_e": tolerance,
        "fragment_reference": "declared", "combined_reference": "vasprun.xml.parameters.NELECT",
    }


def site_grid(path, src, sites, component, tolerance=None, spec=None, *, cache=None, digests=(), stamps=()):
    import numpy as np

    spec = spec or {}
    dipole = spec.get("charge_dipole") if component == "chgdiff" else None
    if not sites and dipole is None:
        raise ValueError("site_selection_required")
    parts = spec.get("density_parts", [])
    policy = spec.get("grid_policy", "exact")
    if component == "spin_chgdiff" and src["method"]["ISPIN"] != 2:
        raise ValueError("collinear_spin_required")
    planar = component in CHARGE_GRID_COMPONENTS and bool(dipole or spec.get("grid_profiles"))
    coordinates, slots = sampled_sites(src, sites)
    if cache is None:
        reduced = reduce_site_grid(path, src, coordinates, component, parts, policy, planar)
    else:
        def compute():
            raw = reduce_site_grid(path, src, coordinates, component, parts, policy, planar)
            unchanged(stamps)
            return json.dumps(raw, allow_nan=False)

        fragment_mapping = [{k: part[k] for k in ("file", "atoms")} for part in parts]
        reduced = json.loads(cache.get(
            ["site_grid.v1", component, digests, src["source_sha256"], coordinates, fragment_mapping, policy, planar],
            compute, count=False,
        ))
    if reduced is None:
        return resampled_site_grid(path, src, sites, component, tolerance, spec)
    shape = reduced["grid"]
    samples = np.asarray(reduced["sites"], dtype=float)
    meta = {"grid": shape, "sampling": "periodic trilinear site mean", "reader": "streaming"}
    extra_values = {}
    if component == "spin_chgdiff":
        fragments = [
            dict(part, grid=shape, integral_e=charge, spin_integral_mu_b=spin)
            for part, charge, spin in zip(parts, reduced["charge_means_e"][1:], reduced["input_means"][1:], strict=True)
        ]
        meta.update(
            fragments=fragments, integral_mu_b=reduced["difference_integral"],
            positive_mu_b=reduced["accumulation"], negative_mu_b=reduced["depletion"],
            spin_convention="collinear_up_minus_down", derivation_verified=False,
        )
        balance = density_electron_balance(src, spec, reduced["charge_means_e"][0], fragments)
        if balance is not None:
            meta["source_electron_balance"] = balance
        if planar:
            meta["planar_average_mu_b_per_angstrom3"] = (np.asarray(reduced["profile"]) / reduced["volume"]).tolist()
        samples /= reduced["volume"]
    if component == "chgdiff":
        integral = reduced["difference_integral"]
        neutral = None if tolerance is None else abs(integral) <= tolerance
        meta.update(
            integral_e=integral, derivation_verified=False,
            fragments=[
                dict(**p, grid=list(shape), integral_e=mean, interpolation_error_e=0.0)
                for p, mean in zip(parts, reduced["input_means"][1:], strict=True)
            ],
            accumulation_e=reduced["accumulation"], depletion_e=reduced["depletion"],
            neutrality_tolerance_e=tolerance, neutral=neutral,
        )
        balance = density_electron_balance(src, spec, reduced["input_means"][0], meta["fragments"])
        if balance is not None:
            meta["source_electron_balance"] = balance
        if planar:
            profile = np.asarray(reduced["profile"], dtype=float)
        if spec.get("grid_profiles"):
            meta["planar_average_e_per_angstrom3"] = (profile / reduced["volume"]).tolist()
        if dipole is not None:
            meta["dipole"] = charge_dipole(
                profile, reduced["lattice"], reduced["ion_c"], reduced["volume"], spec["surface"], dipole, neutral
            )
            extra_values[CHARGE_DIPOLE] = meta["dipole"]["value"]
            extra_values.update(meta["dipole"].get("side_features", {}))
        if neutral is False:
            return {**extra_values, **{site + ".chgdiff": None for site in sites}}, meta
        samples /= reduced["volume"]
    extra_values.update({
        site + "." + component: float(samples[ids].mean())
        for site, ids in slots.items()
    })
    return extra_values, meta


def resampled_site_grid(path, src, sites, component, tolerance, spec):
    import numpy as np
    from pymatgen.io.vasp.outputs import Chgcar, Elfcar
    from scipy.ndimage import map_coordinates

    obj = (Elfcar if component == "elf" else Chgcar).from_file(str(path))
    if (
        (not sites and not (spec or {}).get("charge_dipole"))
        or [s.specie.symbol for s in obj.structure] != src["symbols"]
        or not np.allclose(obj.structure.lattice.matrix, src["lattice_angstrom"], atol=1e-5, rtol=0)
    ):
        raise ValueError("grid_structure_mismatch")
    match_positions(src, obj.structure.cart_coords)
    if component == "elf" and set(obj.data) != {"total"}:
        raise ValueError("scalar_elf_required")
    data = obj.data["total"]
    fragments = []
    if spec and "density_parts" in spec:
        from servers.electronic_survey import subtract_fragments

        data, fragments = subtract_fragments(
            obj, spec["density_parts"], path.parent, spec.get("grid_policy", "exact")
        )
    if not np.isfinite(data).all():
        raise ValueError("nonfinite_grid")
    if component == "elf" and (data.min() < -1e-6 or data.max() > 1 + 1e-6):
        raise ValueError("elf_outside_unit_interval")
    meta = {"grid": list(data.shape), "sampling": "periodic trilinear site mean", "reader": "periodic_fourier"}
    extra_values = {}
    if component == "chgdiff":
        balance = density_electron_balance(src, spec, float(obj.data["total"].mean()), fragments)
        if balance is not None:
            meta["source_electron_balance"] = balance
        meta.update(
            integral_e=float(data.mean()),
            derivation_verified=False,
            fragments=fragments,
            accumulation_e=float(np.maximum(data, 0).mean()),
            depletion_e=float(np.minimum(data, 0).mean()),
        )
        meta["neutrality_tolerance_e"] = tolerance
        meta["neutral"] = None if tolerance is None else abs(meta["integral_e"]) <= tolerance
        if dipole := spec.get("charge_dipole"):
            meta["dipole"] = charge_dipole(
                data.mean(axis=(0, 1)), obj.structure.lattice.matrix,
                obj.structure.frac_coords[:, 2], obj.structure.volume, spec["surface"],
                dipole, meta["neutral"],
            )
            extra_values[CHARGE_DIPOLE] = meta["dipole"]["value"]
            extra_values.update(meta["dipole"].get("side_features", {}))
        if meta["neutral"] is False:
            return {**extra_values, **{site + ".chgdiff": None for site in sites}}, meta
        data = data / obj.structure.volume
        if spec.get("grid_profiles"):
            meta["planar_average_e_per_angstrom3"] = data.mean(axis=(0, 1)).tolist()
    if sites:
        coordinates, slots = sampled_sites(src, sites)
        samples = map_coordinates(
            data, (np.asarray(coordinates) * data.shape).T, order=1, mode="grid-wrap"
        )
        extra_values.update({
            site + "." + component: float(samples[ids].mean())
            for site, ids in slots.items()
        })
    return extra_values, meta


@lru_cache(maxsize=160)
def component_result(directory, component, digests, context, stamps):
    cache_activity.component_hit = False
    src, sites, spec = json.loads(context)
    path = directory / digests[0][0]
    details = {}
    if component == "locpot":
        values, details["platforms"] = slab(path, src, spec, sites)
    elif component in ("cohp", "coop"):
        from servers.electronic_post import parse_lobster_output, read_lobster_population

        curve, listing, log = [file for file, _ in stamps]
        quality = parse_lobster_output(log)
        population = read_lobster_population(directory, component, filenames=(curve.name, listing.name))
        if "bond_labels" in spec:
            values, details[component] = bond_set(
                directory, src, spec, sites, component, population=population, quality=quality,
            )
        else:
            values, details[component] = bond(
                directory, src, spec, sites, component, population=population, quality=quality, strict=False,
            )
    elif component in ({"elf"} | CHARGE_GRID_COMPONENTS):
        values, details[component] = site_grid(
            path, src, sites, component, spec.get("neutrality_tolerance_e"), spec
        )
    else:
        if not sites:
            raise ValueError("site_selection_required")
        values = site_properties(component, path, src, spec, sites, details)
        if component == "bader":
            details["declared_valence_e"] = spec.get("valence_e")
    unchanged(stamps)
    return json.dumps([values, details], allow_nan=False)


def aligned_bands(bands, platforms):
    """Shift the same projected states to both measured vacuum references."""
    if bands.get("reference_warning") or bands.get("projection_error"):
        raise ValueError(bands.get("reference_warning") or bands["projection_error"])
    if not bands.get("channels"):
        raise ValueError("checked_surface_and_bands_required")
    alignment = {}
    for side, p in platforms.items():
        if not p["surface_checked"] or not p["plateau_flat"]:
            continue
        if not math.isclose(p["fermi_ev"], bands["fermi_ev"], abs_tol=1e-6, rel_tol=0):
            raise ValueError("band_fermi_mismatch")
        phi = p["vacuum_ev"] - bands["fermi_ev"]
        alignment[side] = {
            s: [[e - phi for e in row] for row in ch["energy_ev"]]
            for s, ch in bands["channels"].items()
        }
    if not alignment:
        raise ValueError("checked_surface_and_bands_required")
    return dict(
        reference="E-E_F",
        channels=bands["channels"],
        projection=bands["projection"],
        kpoints_fractional=bands["kpoints_fractional"],
        relative_to_vacuum_ev=alignment,
    )


_SHARD_MANIFEST_LIMIT = 16_000_000


@lru_cache(maxsize=1)
def _shard_manifest(path, stamp, expected_sha256):
    with path.open("rb") as stream:
        payload = stream.read(_SHARD_MANIFEST_LIMIT + 1)
    unchanged([(path, stamp)])
    if len(payload) > _SHARD_MANIFEST_LIMIT:
        raise ValueError("observation_shard_manifest_size_limit")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("source_hash_mismatch")
    try:
        samples = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("observation_shard_manifest_invalid_json") from exc
    if not isinstance(samples, list) or not samples:
        raise ValueError("observation_shard_manifest_sample_count")
    if any(
        not isinstance(sample, dict)
        or not isinstance(sample.get("id"), str) or not sample["id"]
        or not isinstance(sample.get("path"), str) or not sample["path"]
        for sample in samples
    ):
        raise ValueError("observation_shard_manifest_invalid_layout")
    return samples


def shard_layout(samples, size):
    ids = [sample["id"] for sample in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate_sample_in_shard_layout")
    return hashlib.sha256(json.dumps(
        ["electronic.shards.v1", size, [(sample["id"], sample["path"]) for sample in samples]],
        ensure_ascii=True, separators=(",", ":"),
    ).encode()).hexdigest()


@lru_cache(maxsize=32)
def manifest_layout(path, stamp, expected_sha256, size):
    return shard_layout(_shard_manifest(path, stamp, expected_sha256), size)


def read_shard_manifest(root, reference, shard, schema):
    from jsonschema import Draft202012Validator

    path = (root / reference["path"]).resolve()
    try:
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("missing_or_oversized_local_file")
        stamp = file_stamp(path)
        if not 0 < stamp[2] <= _SHARD_MANIFEST_LIMIT:
            raise ValueError("observation_shard_manifest_size_limit")
        digest = reference["source_sha256"].lower()
        samples = _shard_manifest(path, stamp, digest)
        if len(samples) > schema["maxItems"]:
            raise ValueError("observation_shard_manifest_sample_count")
        size = shard["size"]
        start = shard["index"] * size
        validator = Draft202012Validator(schema["items"])
        if any(not validator.is_valid(sample) for sample in samples[start:start + size]):
            raise ValueError("observation_shard_manifest_invalid_sample")
        layout = manifest_layout(path, stamp, digest, size)
        unchanged([(path, stamp)])
    except OSError as exc:
        raise ValueError("observation_shard_manifest_unreadable") from exc
    return samples, layout, (path, stamp)


def observation_shard(root, batch, config, shard, *, cache=None, layout=None, manifest_stamp=None):
    """Limit source evaluation to one slice of the ordered request."""
    samples = batch["samples"]
    index, size = shard["index"], shard["size"]
    start = index * size
    if "study" in config or "paired_training" in config:
        raise ValueError("observation_shards_require_separate_study_and_training")
    if layout is None:
        layout = shard_layout(samples, size)
    expected = shard.get("expected_layout_sha256")
    if expected and expected.lower() != layout:
        return {"status": "blocked", "reason": "observation_shard_layout_changed", "layout_sha256": layout}
    if start >= len(samples):
        raise ValueError("observation_shard_index_outside_layout")
    selected = samples[start:start + size]
    keys = [sample["id"] for sample in selected]
    files = config["files"]
    config = dict(config, files={key: files[key] for key in keys if key in files})
    page = config["observation_page"]
    if "samples" in page and set(page["samples"]).difference(keys):
        raise ValueError("observation_page_samples_outside_shard")
    result = material_dataset(root, dict(batch, samples=selected), config, cache=cache)
    if manifest_stamp is not None:
        try:
            unchanged([manifest_stamp])
        except (OSError, ValueError) as exc:
            raise ValueError("observation_shard_manifest_changed_during_read") from exc
    result["observation_shard"] = {
        "index": index, "size": size, "total_samples": len(samples),
        "samples": [sample["id"] for sample in selected],
        "next_index": index + 1 if start + size < len(samples) else None,
        "layout_sha256": layout,
    }
    return result


def material_dataset(root, batch, config, *, cache=None, clean_run=False):
    page = None if clean_run else config.get("observation_page")
    if page is not None and config.get("detail"):
        config = dict(config, detail=False)
    pairing = any("pair" in spec for spec in config["files"].values())
    spectral = "spectra" in config and not clean_run
    quantities = set()
    photon_quantities = set()
    if spectral:
        from servers.electronic_spectral_export import QUANTITIES_BY_REFERENCE, spectral_quantities

        quantities = spectral_quantities(config["spectra"])
        photon_quantities = QUANTITIES_BY_REFERENCE["photon"]
    spectral_bands = bool(quantities & {"projection", "occupation"})
    strict_static = config.get("require_static_evidence", False)
    has_static = any("static_evidence" in spec for spec in config["files"].values())
    reused = []
    base = dos_batch(
        root,
        {
            **batch,
            "feature_matrix": True,
            "occupied": "occupied" in config["components"],
            "workers": config.get("workers", 1),
            "chunk_size": config.get("chunk_size"),
            "incremental": config.get("incremental", False),
            "energy": (
                "study" in config or pairing or clean_run or "charge_tolerance_e" in config
                or "density_source_tolerance_e" in config
                or strict_static or has_static
            ),
            "survey": "dos" in quantities or bool(config.get("dos_windows")),
        },
        reuse=reused,
        cache=cache,
    )
    matrix = base["feature_matrix"]
    export = matrix["ml_export"]
    sources = {s["id"]: s for s in base["sources"]}
    units = dict(export["feature_units"])
    components = config["components"]
    feature_source = {name: "dos" for name in units}
    metadata = {}

    def register(name, component, unit):
        feature_source[name] = component
        units[name] = unit

    if "bands" in components:
        register("sampled_gap", "bands", "eV")
    if "charge_dipole" in config:
        if (
            "chgdiff" not in components or "surface" not in config
            or "neutrality_tolerance_e" not in config
            or not math.isfinite(config["neutrality_tolerance_e"])
            or not math.isfinite(config["charge_dipole"]["cut_density_max_e_per_angstrom3"])
        ):
            raise ValueError("charge_dipole_requires_grid_surface_and_neutrality_tolerance")
        register(CHARGE_DIPOLE, "chgdiff", "e*angstrom")
        if "side_split_fraction" in config["charge_dipole"]:
            for name, unit in CHARGE_SIDE_UNITS.items():
                register(name, "chgdiff", unit)
    if "locpot" in components:
        for side in ("lower", "upper"):
            register("work_function." + side, "locpot", "eV")
    if "occupied" in components:
        for name in export["feature_columns"]:
            if name.endswith(".states"):
                register(name.removesuffix("states") + "occupied_states", "occupied", "states")
    for selection in batch["selections"]:
        if selection["orbital"] == "total":
            continue
        prefix = quote(selection["site"], safe="").replace(".", "%2E") + "."
        if "bader" in components:
            register(prefix + "bader_basin", "bader", "e")
            if any("valence_e" in item for item in config["files"].values()):
                register(prefix + "bader_net", "bader", "e")
        if "ddec" in components:
            register(prefix + "ddec_net", "ddec", "e")
        if "moments" in components:
            register(prefix + "moment", "moments", "mu_B")
        if "elf" in components:
            register(prefix + "elf", "elf", "dimensionless")
        if "chgdiff" in components:
            register(prefix + "chgdiff", "chgdiff", "e/angstrom^3")
        if "spin_chgdiff" in components:
            register(prefix + "spin_chgdiff", "spin_chgdiff", "mu_B/angstrom^3")
        if "locpot" in components and config.get("local_potential"):
            register(prefix + "potential_minus_ef", "locpot", "eV")
    if "coop" in components:
        for spin in ("up", "down", "unpolarized"):
            if any(spin in s["spin_channels"] for s in sources.values()):
                register("coop_at_ef." + spin, "coop", "1/eV")
                register("icoop." + spin, "coop", "dimensionless")
    if "cohp" in components:
        for spin in ("up", "down", "unpolarized"):
            if any(spin in s["spin_channels"] for s in sources.values()):
                register("cohp_at_ef." + spin, "cohp", "eV/eV")
                register("icohp." + spin, "cohp", "eV")
    rows = []
    if "integral_tolerance" in config and "bond_window_ev" not in config:
        raise ValueError("bond_window_required")
    if "bond_window_ev" in config:
        for kind in ("cohp", "coop"):
            for spin in ("up", "down", "unpolarized"):
                if "i" + kind + "." + spin in units:
                    register(
                        kind + "_window." + spin, kind, "eV" if kind == "cohp" else "dimensionless"
                    )
    if any("bond_labels" in item for item in config["files"].values()):
        for name, unit in list(units.items()):
            if feature_source[name] in {"cohp", "coop"}:
                for stat in ("mean", "std"):
                    register(f"bond_set.{name}.{stat}", feature_source[name], unit)
                if all("bond_labels" in item for item in config["files"].values()):
                    units.pop(name)
                    feature_source.pop(name)
    audit = {}
    hits = 0

    def enrich(pair):
        prov, raw = pair
        hits = 0
        key = prov["id"]
        spec = config["files"].get(key, {})
        row = dict(zip(export["feature_columns"], raw, strict=True))
        source = sources.get(key)
        sites, resolved, site_issues, ambiguous = companion_sites(source, prov["resolved_sites"], batch["selections"])
        record = {
            "issues": {},
            "hashes": {},
            "directory": spec.get("directory"),
            "same_run_verified": False,
            "source_sha256": prov["source_sha256"],
            "task_id": prov.get("task_id"),
            "fermi_ev": prov["fermi_ev"],
            "resolved_sites": resolved,
        }
        if site_issues:
            record["site_issues"] = site_issues
        if ambiguous:
            record["issues"]["mapping"] = "ambiguous_site_atoms"
        static = None
        static_stamps = ()
        verified_grids = {}
        directory = (root / spec.get("directory", ".")).resolve()
        if strict_static or "static_evidence" in spec:
            try:
                if source is None or not directory.is_relative_to(root):
                    raise ValueError("static_source_unavailable")
                if "static_evidence" not in spec:
                    raise ValueError("static_evidence_required")
                static, static_stamps = check_static_evidence(
                    root, directory, source, spec["static_evidence"], set(components),
                    config.get("incremental", False), cache,
                )
                record["static_evidence"] = static
                record["hashes"].update(
                    {grid.get("file", name): grid["sha256"] for name, grid in static["grids"].items()}
                )
                verified_grids = {
                    path: (stamp, record["hashes"][path.name]) for path, stamp in static_stamps
                }
            except (KeyError, OSError, ValueError) as exc:
                record["issues"]["static_evidence"] = str(exc)[:120]
        projected = None
        if quantities & photon_quantities and "polarization" in config["spectra"] and key in sources:
            from chem_compute_vasp.electronic_bands import batch as band_batch

            job = {k: prov[k] for k in ("id", "path", "source_sha256")}
            job.update(
                {k: v for k, v in config["spectra"].items() if k in (
                    "polarization", "response", "photon_window_ev", "max_photon_step_ev",
                    "optical_regime", "optical_constants",
                )}
            )
            analysis = band_batch(
                root,
                dict(
                    samples=[dict(job, kind="optics")],
                    detail=True,
                    incremental=config.get("incremental", False),
                ),
                cache=cache,
            )
            if analysis["errors"]:
                record["_spectral_issues"] = {"optics": analysis["errors"][0]["reason"]}
            else:
                record["_optics"] = analysis["records"][0]
        ads = spec.get("adsorption", {})
        meta = {"task_id": prov.get("task_id"), **ads, "parent_verified": False}
        if ads:
            ids = ads["atoms"]
            symbols = sources.get(key, {}).get("symbols", [])
            observed = [symbols[i - 1] for i in ids if 1 <= i <= len(symbols)]
            meta["ordered_elements"] = observed
            if len(observed) != len(ids) or observed != ads["species"]:
                record["issues"]["adsorption"] = "adsorbate_element_order_mismatch"
            elif ads["site_label"] not in {s["site"] for s in resolved}:
                record["issues"]["adsorption"] = "site_label_unresolved"
        for component in components:
            try:
                if component == "bands":
                    from chem_compute_vasp.electronic_bands import batch as band_batch

                    item = {k: prov[k] for k in ("id", "path", "source_sha256")}
                    if "band_projection" in spec:
                        item["projection"] = spec["band_projection"]
                    if "band_scf" in spec:
                        item["scf"] = spec["band_scf"]
                    result = band_batch(
                        root,
                        {
                            "samples": [item],
                            "detail": "projection" in item or spectral_bands,
                            "incremental": config.get("incremental", False),
                        },
                        cache=cache,
                    )
                    if not result["records"]:
                        raise ValueError(result["errors"][0]["reason"] if result["errors"] else "bands_unavailable")
                    edges = result["records"][0]["edges"]
                    if spectral_bands:
                        record["_bands"] = result["records"][0]
                    if "projection" in item:
                        projected = result["records"][0]
                    record["sampled_edges"] = edges
                    if edges["gap_ev"] is None:
                        raise ValueError(edges["reason"])
                    row["sampled_gap"] = edges["gap_ev"]
                    continue
                if component == "occupied":
                    for r in base["rows"]:
                        if r["id"] != key or not r["spin"] or r.get("projection_error"):
                            continue
                        spin = r["spin"]
                        if batch.get("matrix_spin") == "combined":
                            if spin not in ("sum", "unpolarized"):
                                continue
                            spin = "combined"
                        name = "dos." + ".".join(
                            quote(v, safe="").replace(".", "%2E")
                            for v in (r["site"], r["orbital"], spin, "occupied_states")
                        )
                        row[name] = r["occupied_states"]
                    continue
                if key not in sources:
                    raise ValueError("source_unavailable")
                src = sources[key]
                if "directory" not in spec or not directory.is_relative_to(root):
                    raise ValueError("outside_workdir")
                if "static_evidence" in record["issues"]:
                    raise ValueError("static_evidence_unverified")
                density = None
                density_stamp = None
                if component == "locpot" and "vacuum_density_limit_e_per_angstrom3" in config:
                    filename = grid_filename(directory, "CHGCAR")
                    try:
                        density_hashes, density_stamps = hashes(
                            directory, [filename], config.get("incremental", False), verified=verified_grids,
                        )
                        density_digest = density_hashes[filename]
                        density_stamp = density_stamps[0]
                        record["hashes"].update(density_hashes)
                        if spec.get("sha256", {}).get(filename, density_digest).lower() != density_digest:
                            raise ValueError("vacuum_density_digest_mismatch")
                        density = {"sha256": density_digest}
                    except (OSError, ValueError) as exc:
                        reason = str(exc) if isinstance(exc, ValueError) else "vacuum_density_unreadable"
                        density = {"reason": "vacuum_density_missing" if reason == "file_missing_or_oversized" else reason}
                names = FILES[component]
                if component in CHARGE_GRID_COMPONENTS and "density_parts" in spec:
                    from servers.electronic_survey import grid_names

                    names = grid_names(spec)
                if component in ({"locpot", "elf"} | CHARGE_GRID_COMPONENTS):
                    names = [grid_filename(directory, name) for name in names]
                if component in {"cohp", "coop"}:
                    from servers.electronic_post import lobster_filename

                    names = [lobster_filename(directory, name) for name in names]
                if component in CHARGE_GRID_COMPONENTS and "density_parts" in spec:
                    record["density_files"] = names
                record.setdefault("component_files", {})[component] = names
                if density is not None:
                    record["component_files"][component] = [*names, filename]
                before, stamps = hashes(
                    directory, names, config.get("incremental", False), verified=verified_grids
                )
                record["hashes"].update(before)
                if any(spec.get("sha256", {}).get(n, v).lower() != v for n, v in before.items()):
                    raise ValueError("digest_mismatch")
                if static:
                    receipts = spec["static_evidence"]["receipts"]
                    if component == "locpot" and static["local_potential"] is None:
                        raise ValueError("locpot_definition_unverified")
                    if component == "elf" and src["output_parameters"]["LELF"] is not True:
                        raise ValueError("elf_write_unverified")
                    postprocess_runs = set()
                    for path, _ in stamps:
                        derived = component in ({"bader", "ddec", "cohp", "coop"} | CHARGE_GRID_COMPONENTS)
                        if path.name.removesuffix(".gz") == "CHGCAR":
                            derived = False
                        partition_inputs = (
                            {
                                grid.get("file", name): grid["sha256"]
                                for name, grid in static["grids"].items()
                            }
                            if component in {"bader", "ddec"} else None
                        )
                        run = static_receipt(
                            root, src, path, before[path.name], receipts,
                            raw_run=static["run_ref"], derived=derived, input_hashes=partition_inputs,
                        )
                        if derived:
                            postprocess_runs.add(run)
                    if component in {"cohp", "coop"} and len(postprocess_runs) != 1:
                        raise ValueError("lobster_companion_run_mismatch")
                inputs = {
                    "locpot": ("windows", "max_range_ev", "surface", "local_potential", "vacuum_density_limit_e_per_angstrom3"),
                    "chgdiff": ("neutrality_tolerance_e", "grid_policy", "grid_profiles", "charge_dipole", "density_source_tolerance_e"),
                    "spin_chgdiff": ("grid_profiles", "density_source_tolerance_e"),
                    "bader": ("valence_e",),
                    "cohp": ("bond_label", "bond_labels"),
                    "coop": ("bond_label", "bond_labels"),
                }.get(component, ())
                params = config if component == "locpot" or component in CHARGE_GRID_COMPONENTS else spec
                subset = {k: params[k] for k in inputs if k in params}
                if component == "chgdiff" and "charge_dipole" in subset:
                    subset["surface"] = config["surface"]
                if component == "moments":
                    subset["outcar_sha256"] = before["OUTCAR"]
                if component in CHARGE_GRID_COMPONENTS and "density_parts" in spec:
                    subset["density_parts"] = spec["density_parts"]
                if component in ("cohp", "coop"):
                    if quantities & {component, "i" + component}:
                        subset["spectra"] = True
                    subset.update(
                        {
                            k: config[k]
                            for k in (
                                "bond_window_ev",
                                "max_spilling_percent",
                                "integral_tolerance",
                            )
                            if k in config
                        }
                    )
                context = json.dumps(
                    [
                        {
                            k: src.get(k)
                            for k in (
                                "symbols",
                                "fractional",
                                "lattice_angstrom",
                                "fermi_ev",
                                "source_sha256",
                                "method",
                                "output_parameters",
                            )
                        }
                        | ({"atom_valence_e": src.get("atom_valence_e"), "atom_valence_issue": src.get("atom_valence_issue")} if component == "bader" else {})
                        | ({"electrons": src.get("electrons")} if "density_source_tolerance_e" in subset else {}),
                        sites,
                        subset,
                    ],
                    sort_keys=True,
                )
                cache_activity.component_hit = True

                def compute(
                    directory=directory,
                    component=component,
                    before=before,
                    context=context,
                    stamps=stamps,
                    density=density,
                    density_stamp=density_stamp,
                ):
                    if cache and component in {"cohp", "coop"}:
                        cache_activity.component_hit = False
                        return bond_component(directory, component, before, context, stamps, cache)
                    if component == "locpot" and (cache or density is not None):
                        cache_activity.component_hit = False
                        source_geometry, atom_sites, controls = json.loads(context)
                        controls["grid_sha256"] = next(iter(before.values()))
                        density_profile = density
                        if density and "sha256" in density:
                            try:
                                grid, profile = vacuum_density_profile(
                                    density_stamp[0], source_geometry, density_stamp[1],
                                    density["sha256"], cache=cache,
                                )
                                density_profile = dict(density, grid=grid, values=profile)
                            except ValueError as exc:
                                density_profile = dict(density, reason=str(exc))
                        values, platforms = slab(
                            stamps[0][0], source_geometry, controls, atom_sites,
                            cache=cache, stamp=stamps[0], density=density_profile,
                        )
                        return json.dumps([values, {"platforms": platforms}], allow_nan=False)
                    if cache and component in ({"elf"} | CHARGE_GRID_COMPONENTS):
                        cache_activity.component_hit = False
                        source_geometry, atom_sites, controls = json.loads(context)
                        values, field = site_grid(
                            stamps[0][0], source_geometry, atom_sites, component,
                            controls.get("neutrality_tolerance_e"), controls,
                            cache=cache, digests=list(before.items()), stamps=stamps,
                        )
                        unchanged(stamps)
                        return json.dumps([values, {component: field}], allow_nan=False)
                    return component_result(
                        directory, component, tuple(before.items()), context, stamps
                    )

                cache_version = (
                    "companion.v19" if component in {"cohp", "coop"} else
                    "companion.v18" if component == "bader" else "companion.v14"
                )
                if component == "locpot":
                    cache_version = "locpot_observation.v1"
                cache_key = [cache_version, component, before, context]
                if density is not None:
                    cache_key.append({key: density.get(key) for key in ("sha256", "reason")})
                values, extra = json.loads(
                    cache.get(cache_key, compute)
                    if cache
                    else compute()
                )
                unchanged(stamps)
                if density_stamp is not None:
                    unchanged([density_stamp])
                unchanged(static_stamps)
                hits += int(cache_activity.component_hit)
                record.update(extra)
                tolerance = (
                    spec["static_evidence"]["electron_tolerance_e"]
                    if static else config.get("charge_tolerance_e")
                )
                if component in ("bader", "ddec") and tolerance is not None:
                    if component == "bader":
                        if src.get("electrons") is None or "bader_total_e" not in extra:
                            raise ValueError("incomplete_electron_accounting")
                        residual = extra["bader_total_e"] - src["electrons"]
                    else:
                        expected = spec["static_evidence"].get("ddec_expected_charge_e") if static else None
                        valences = src.get("atom_valence_e")
                        electrons = src.get("electrons")
                        charge_reference = "declared" if expected is not None else "assumed_neutral"
                        if valences is not None and electrons is not None:
                            measured_reference = math.fsum(valences) - electrons
                            if expected is not None and abs(expected - measured_reference) > tolerance:
                                raise ValueError("ddec_expected_charge_vasprun_mismatch")
                            expected = measured_reference
                            charge_reference = "vasprun.xml.atominfo_and_NELECT"
                        elif expected is None and not static:
                            expected = 0
                        if expected is None or not math.isfinite(expected):
                            raise ValueError("ddec_expected_charge_unverified")
                        record["ddec_reference"] = {"expected_net_charge_e": expected, "source": charge_reference}
                        residual = extra["ddec_sum_e"] - expected
                    record[component + "_residual_e"] = residual
                    if abs(residual) > tolerance:
                        raise ValueError("charge_partition_residual_exceeded")
                if component == "locpot":
                    record["vacuum_issues"] = {
                        side: p["reason"] for side, p in extra["platforms"].items() if p["reason"]
                    }
                elif extra.get("chgdiff", {}).get("neutral") is False:
                    record["issues"][component] = "charge_residual_exceeds_tolerance"
                row.update(values)
            except Exception as exc:
                record["issues"][component] = (
                    str(exc)[:120] if isinstance(exc, ValueError) else type(exc).__name__
                )
        if projected is not None:
            try:
                if sites and not any(
                    spec["band_projection"]["atom"] in ids for ids in sites.values()
                ):
                    raise ValueError("projection_outside_site")
                aligned = aligned_bands(projected, record.get("platforms", {}))
                if config.get("detail"):
                    record["aligned_bands"] = aligned
            except ValueError as exc:
                record["issues"]["alignment"] = str(exc)
        return key, row, record, meta, hits

    pairs = zip(matrix["provenance"], matrix["values"], strict=True)
    if spectral:
        from servers.electronic_spectral_export import spectra

        consume, finish = spectra(config, base, sources)
    for key, row, record, meta, reused_components in ordered_map(
        enrich, pairs, config.get("workers", 1), config.get("chunk_size")
    ):
        if spectral:
            consume(key, record)
        rows.append(row)
        audit[key] = record
        metadata[key] = meta
        hits += reused_components
    blockers = list(export["blockers"])
    if has_static or strict_static:
        evidence = [record.get("static_evidence") for record in audit.values()]
        ns = len([e for e in evidence if e])
        if ns != len(evidence):
            blockers.append("incomplete_static_evidence")
        if len({
            (
                e["charge_reference"] if set(components) & {"bader", "ddec"} else None,
                e["local_potential"] if "locpot" in components else None,
            )
            for e in evidence if e
        }) > 1:
            blockers.append("incompatible_static_references")
    survey = None
    spectrum = finish() if spectral else None
    if (
        "dos_windows" in config
        or (not clean_run and (spectral or any("context" in f for f in config["files"].values())))
    ):
        from servers.electronic_survey import survey_windows

        survey = survey_windows(root, config, batch, base, sources, audit, FILES)
        blockers.extend(survey["blockers"])
        if survey["context_conflict"]:
            for m in [matrix, *(g["feature_matrix"] for g in base.get("comparable_subsets", []))]:
                m["ml_export"].update(csv=None, sha256=None, status="blocked")
                m["ml_export"]["blockers"].append("incompatible_sample_context")
    for key, record in audit.items():
        if record["issues"]:
            blockers.append(f"{key}:component_failure")
        if (
            base.get("source_checks", {}).get(key, {}).get("structure", {}).get("status")
            != "matched"
        ):
            blockers.append(f"{key}:structure_unchecked")
    missing = []
    for key, row, reasons in zip(matrix["samples"], rows, matrix["missing_reasons"], strict=True):
        cells = dict(zip(export["feature_columns"], reasons, strict=True))
        for feature in units:
            if row.setdefault(feature, None) is None:
                blockers.append("missing_features")
                if feature.startswith("charge_difference."):
                    dipole = audit[key].get("chgdiff", {}).get("dipole", {})
                    dipole_reason = dipole.get("side_reasons", {}).get(feature) or dipole.get("reason")
                    if dipole_reason:
                        cells[feature] = dipole_reason
                component = feature_source[feature]
                feature_issue = audit[key].get(component, {}).get("feature_issues", {}).get(feature)
                if component in ({"bader", "ddec", "moments", "elf", "locpot"} | CHARGE_GRID_COMPONENTS) and not feature_issue:
                    feature_issue = audit[key].get("site_issues", {}).get(feature.rsplit(".", 1)[0])
                if feature_issue:
                    cells[feature] = feature_issue
                cells.setdefault(
                    feature,
                    audit[key].get("vacuum_issues", {}).get(
                        feature.removeprefix("work_function."),
                        audit[key]["issues"].get(feature_source[feature], "not_available"),
                    ),
                )
        missing.append([cells.get(name) for name in units])
    content = None
    if not blockers:
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["sample_id", "task_id", "source_sha256", *units])
        for p, row in zip(matrix["provenance"], rows, strict=True):
            writer.writerow([p["id"], p["task_id"], p["source_sha256"], *(row[k] for k in units)])
        content = output.getvalue()
    status = "blocked" if not sources else "partial" if blockers else "ok"
    groups = {}
    for key, reasons in zip(matrix["samples"], missing, strict=True):
        group = groups.setdefault(
            metadata[key].get("parent_id", "unassigned"), {"samples": 0, "missing": {}, "issues": 0}
        )
        group["samples"] += 1
        group["issues"] += len(audit[key]["issues"])
        for reason in reasons:
            if reason:
                group["missing"][reason] = group["missing"].get(reason, 0) + 1
    summary = {
        "groups": groups,
        "samples": len(rows),
        "reused_dos": len(reused),
        "reused_components": hits,
        "disk_hits": cache.hits if cache else 0,
        "compatibility": base["compatibility"]["status"],
        "columns": len(units),
        "blockers": sorted(set(blockers)),
        "issues": {k: v["issues"] for k, v in audit.items() if v["issues"]},
        "training_ready": False,
        "csv_available": bool(content),
    }
    if page is not None:
        summary["recovery"] = {
            key: {
                "xml_path": provenance["path"],
                "xml_sha256": provenance["source_sha256"],
                "directory": record["directory"],
                "component_files": record.get("component_files", {}),
                "source_error": provenance.get("source_error"),
                "missing_features": {name: reason for name, reason in zip(units, reasons, strict=True) if reason},
                "issues": record["issues"],
            }
            for key, provenance, reasons in zip(
                matrix["samples"], matrix["provenance"], missing, strict=True
            )
            if (record := audit[key]) and (any(reasons) or record["issues"] or provenance.get("source_error"))
        }
    extra = {}
    if spectrum is not None:
        extra["spectra"] = spectrum
        summary["spectra"] = {k: spectrum[k] for k in ("issues", "total", "next_offset")}
        if spectrum["issues"] and status == "ok":
            status = "partial"
    if survey is not None:
        summary["survey"] = survey["summary"]
        extra["survey"] = survey
    if pairing:
        from servers.electronic_pairs import compare, grouped_exports, pair_columns

        paired = compare(
            root,
            batch,
            config,
            cache,
            sources,
            rows,
            audit,
            units,
            feature_source,
            material_dataset,
            survey,
            base.get("source_checks", {}),
            {
                key: dict(zip(units, reasons, strict=True))
                for key, reasons in zip(matrix["samples"], missing, strict=True)
            },
        )
        summary["pairs"] = paired["summary"]
        if page is not None and paired["errors"]:
            summary["pairs"]["recovery"] = {}
            for key in paired["errors"]:
                spec = config["files"][key]
                pair = spec["pair"]
                clean = pair.get("clean") or spec.get("energy", {}).get("clean") or {}
                summary["pairs"]["recovery"][key] = {
                    "clean_xml_path": clean.get("path"),
                    "clean_xml_sha256": clean.get("source_sha256"),
                    "clean_directory": pair.get("directory"),
                    "adsorbed_xml_path": next(
                        item["path"] for item in matrix["provenance"] if item["id"] == key
                    ),
                }
        if config.get("paired_groups"):
            groups, excluded = grouped_exports(paired["records"], config, batch)
            paired["groups"] = groups
            if config.get("detail"):
                paired["columns"] = pair_columns(paired["records"])
            summary["pairs"]["groups"] = [
                {key: group[key] for key in ("recipe_sha256", "samples", "materials")}
                for group in groups
            ]
            if page is not None:
                for entry, group in zip(summary["pairs"]["groups"], groups, strict=True):
                    entry["features"] = [feature["name"] for feature in group["recipe"]["features"]]
            summary["pairs"]["excluded"] = paired["errors"] | excluded
        summary["disk_hits"] = cache.hits if cache else 0
        extra["paired_changes"] = paired
        if paired["summary"]["incomplete"] and status == "ok":
            status = "partial"
    if "study" in config:
        from chem_compute_vasp.electronic_adsorption import study

        analysis = study(
            root, config, base, metadata, audit, rows, units, blockers,
            final_structures={
                s["id"]: s.get("evidence", {}).get("structure", {}) for s in batch["samples"]
            },
        )
        summary["study"] = analysis["summary"]
        extra["adsorption_study"] = analysis
        if analysis["summary"]["blockers"] and status == "ok":
            status = "partial"
        if pairing and "paired_training" in config:
            from servers.electronic_pairs import training_handoff

            handoff = training_handoff(paired, analysis, config["paired_training"], config, batch)
            paired["training_handoff"] = handoff
            summary["paired_training"] = {k: handoff[k] for k in ("status", "blockers")}
            if handoff["blockers"] and status == "ok":
                status = "partial"
    if "paired_training" in config and not (pairing and "study" in config):
        summary["paired_training"] = {"status": "blocked", "blockers": ["pair_and_study_required"]}
        if status == "ok":
            status = "partial"
    if not config.get("detail") and page is None:
        return {"status": status, "dataset_summary": summary}
    wanted_samples = set(matrix["samples"])
    wanted_features = set(units)
    offset, limit = 0, None
    if page is not None:
        wanted_samples = set(page.get("samples", wanted_samples))
        wanted_features = set(page.get("features", wanted_features))
        unavailable_samples = wanted_samples.difference(matrix["samples"])
        unavailable_features = wanted_features.difference(units)
        expected = page.get("expected_manifest_sha256")
        if unavailable_samples or unavailable_features:
            return {
                "status": "blocked",
                "reason": "observation_manifest_changed" if expected else "observation_page_unknown_sample_or_feature",
                "unavailable_samples": sorted(unavailable_samples),
                "unavailable_features": sorted(unavailable_features),
                "dataset_summary": summary,
            }
        offset, limit = page.get("offset", 0), page.get("limit", 500)
        # Hash one record at a time to bound temporary memory during pagination.
        digest = hashlib.sha256(json.dumps(
            ["electronic.observations.v1", [key for key in matrix["samples"] if key in wanted_samples],
             [(name, units[name], feature_source[name]) for name in units if name in wanted_features],
             export["recipe_sha256"]],
            sort_keys=True, allow_nan=False,
        ).encode())
        for source, row, reasons in zip(matrix["provenance"], rows, missing, strict=True):
            key = source["id"]
            digest.update(json.dumps(
                [source, audit[key], metadata[key], row, reasons], sort_keys=True, allow_nan=False,
            ).encode())
        manifest = digest.hexdigest()
        if expected and expected.lower() != manifest:
            return {
                "status": "blocked", "reason": "observation_manifest_changed",
                "observations_manifest_sha256": manifest, "dataset_summary": summary,
            }
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    columns = [
            "sample_id",
            "task_id",
            "parent_id",
            "substrate_id",
            "site_label",
            "adsorbate_atoms",
            "species",
            "feature",
            "unit",
            "value",
            "missing_reason",
            "source",
            "source_sha256",
            "issues",
            "resolved_sites",
            "atom_indices_1based",
            "orbital",
            "spin",
            "translation",
            "xml_sha256",
            "companion_hashes",
            "fermi_ev",
            "reference",
    ]
    json_columns = {
        "adsorbate_atoms", "issues", "resolved_sites", "atom_indices_1based", "translation",
        "companion_hashes",
    }
    json_records = [] if page is not None and page.get("encoding") == "json" else None
    if json_records is None:
        writer.writerow(columns)
    written = 0
    start = offset
    for key, row, reasons in zip(matrix["samples"], rows, missing, strict=True):
        if written == limit:
            break
        if key not in wanted_samples:
            continue
        if start >= len(wanted_features):
            start -= len(wanted_features)
            continue
        meta = metadata[key]
        for name, reason in zip(units, reasons, strict=True):
            if name not in wanted_features:
                continue
            if start:
                start -= 1
                continue
            if limit is not None and written >= limit:
                break
            component = feature_source[name]
            sites = audit[key]["resolved_sites"]
            parts = name.split(".")
            bond_data = audit[key].get(component, {}) if component in ("cohp", "coop") else {}
            dos_column = component in ("dos", "occupied")
            site = unquote(parts[1] if dos_column else parts[0])
            orbital = unquote(parts[2]) if dos_column else ""
            resolved = [
                r for r in sites if r["site"] == site and (not orbital or r["orbital"] == orbital)
            ]
            indices = sorted({i for r in resolved for i in r["atoms"]})
            resolved_sites = sorted({r["site"] for r in resolved})
            spin = parts[3] if dos_column else ""
            translation = None
            if bond_data:
                if name.startswith("bond_set."):
                    members = sorted(bond_data.get("members", []), key=lambda member: member["label"])
                    indices = sorted({atom for member in members for atom in member["indices"]})
                    resolved_sites = sorted({label for member in members for label in member["sites"]})
                    translation = [member["translation"] for member in members]
                    spin = parts[-2]
                else:
                    indices = bond_data.get("indices", indices)
                    resolved_sites = bond_data.get("sites", resolved_sites)
                    translation = bond_data.get("translation")
                    spin = parts[-1]
            source_hash = (
                audit[key]["source_sha256"]
                if component in ("dos", "bands", "occupied")
                else audit[key]["hashes"].get(
                    audit[key].get("component_files", {}).get(component, FILES[component])[0]
                )
            )
            values = [
                    key,
                    meta.get("task_id"),
                    meta.get("parent_id"),
                    meta.get("substrate_id"),
                    meta.get("site_label"),
                    meta.get("atoms", []),
                    ",".join(meta.get("species", [])),
                    name,
                    units[name],
                    row[name],
                    reason,
                    component,
                    source_hash,
                    audit[key]["issues"],
                    resolved_sites,
                    indices,
                    orbital,
                    spin,
                    translation,
                    audit[key]["source_sha256"],
                    {
                            f: audit[key]["hashes"].get(f)
                            for f in (
                                audit[key].get("density_files", FILES["chgdiff"])
                                if component == "chgdiff"
                                else audit[key].get("component_files", {}).get(component, FILES.get(component, ()))
                            )
                    },
                    audit[key]["fermi_ev"],
                    (
                        "E-E_F" if dos_column
                        else "E-E_F (LOBSTER)" if component in ("cohp", "coop")
                        else "vacuum_minus_fermi" if name.startswith("work_function.")
                        else "local_potential_minus_fermi" if name.endswith(".potential_minus_ef")
                        else None
                    ),
            ]
            if json_records is None:
                writer.writerow([
                    json.dumps(value, sort_keys=True) if column in json_columns else value
                    for column, value in zip(columns, values, strict=True)
                ])
            else:
                json_records.append(dict(zip(columns, values, strict=True)))
            written += 1
    if page is not None:
        if json_records is None:
            content_page = table.getvalue()
            payload = {"csv": content_page}
        else:
            content_page = json.dumps(json_records, sort_keys=True, separators=(",", ":"), allow_nan=False)
            payload = {"records": json_records}
        total = len(wanted_samples) * len(wanted_features)
        return {
            "status": status, "dataset_summary": summary,
            "observations_page": {
                "manifest_sha256": manifest, "offset": offset, "rows": written, "total": total,
                "next_offset": offset + written if offset + written < total else None,
                "sha256": hashlib.sha256(content_page.encode()).hexdigest(), **payload,
            },
        }
    dataset = {
        "observations_csv": table.getvalue(),
        "observations_sha256": hashlib.sha256(table.getvalue().encode()).hexdigest(),
        "schema_version": "vasp.electronic.dataset.v1",
        "training_ready": False,
        "dos_recipe_sha256": export["recipe_sha256"],
        "components": components,
        "max_range_ev": config.get("max_range_ev"),
        "missing_reasons": missing,
        "feature_source": feature_source,
        "source_checks": base.get("source_checks", {}),
        "sample_metadata": metadata,
        "compatibility": base["compatibility"],
        "dos_reference": matrix["reference"],
        "window_ev": matrix["window_ev"],
        "near_fermi_ev": matrix["near_fermi_ev"],
        "samples": matrix["samples"],
        "rows": rows,
        "sources": audit,
        "feature_units": units,
        "feature_columns": list(units),
        "csv": content,
        "sha256": hashlib.sha256(content.encode()).hexdigest() if content else None,
        "conventions": {
            "charge": "net positive for electron loss; basin is electron count",
            "moment": "signed collinear projection",
            "work_function": "scalar vacuum minus XML Fermi, fractional c windows",
            "icohp": "raw, negative bonding",
            "icoop": "raw, positive bonding",
            "bond_window_ev": config.get("bond_window_ev"),
            "max_spilling_percent": config.get("max_spilling_percent"),
            "integral_tolerance": config.get("integral_tolerance"),
            "occupied": "integral from window lower bound to E_F, zero-temperature step approximation",
            "surface": config.get("surface"),
            "grid_policy": config.get("grid_policy", "exact"),
            "charge_tolerance_e": config.get("charge_tolerance_e"),
            "moment_threshold_mu_b": config.get("moment_threshold_mu_b"),
            "neutrality_tolerance_e": config.get("neutrality_tolerance_e"),
        },
    }
    json.dumps(dataset, allow_nan=False)
    if batch.get("comparable_subsets") and not clean_run:
        from servers.electronic_survey import dataset_groups

        groups = []
        extra["dataset_subsets"] = groups
        if not content:
            for members in dataset_groups(base, config, batch, survey, audit, missing):
                if len(members) == len(batch["samples"]):
                    continue
                files = {
                    s["id"]: config["files"][s["id"]] for s in members if s["id"] in config["files"]
                }
                part = material_dataset(
                    root,
                    dict(batch, samples=members, comparable_subsets=False),
                    dict(config, files=files, incremental=True),
                    cache=cache,
                )
                if part["dataset"]["csv"]:
                    groups.append(
                        {
                            k: part[k]
                            for k in ("feature_matrix", "dataset", "adsorption_study")
                            if k in part
                        }
                    )
    return {**base, **extra, "status": status, "dataset_summary": summary, "dataset": dataset}
