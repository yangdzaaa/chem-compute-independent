"""Compare independent native observations against the same wavefunction."""

import math

import numpy as np
from ase.data import chemical_symbols
from ase.units import Bohr
from chem_compute_core.molecular_analysis import finite, identity
from chem_compute_core.molecular_irc import _rmsd


def _grid_measure(grid, *, orbital=False):
    """Validate the returned 3-D lattice before using its volume or sample count."""
    error = "invalid_orbital_grid" if orbital else "invalid_rdg_grid"
    dims = grid["dimensions"]
    origin = grid["originBohr" if orbital else "origin"]
    axes = grid["axesBohr" if orbital else "axes"]
    if (
        len(dims) != 3
        or any(type(n) is not int or n < 2 for n in dims)
        or len(axes) != 3
        or any(len(row) != 3 or not all(map(finite, row)) for row in (origin, *axes))
    ):
        raise ValueError(error)
    with np.errstate(over="ignore", invalid="ignore"):
        volume = abs(float(np.linalg.det(axes)))
    if not finite(volume) or volume == 0:
        raise ValueError(error)
    return math.prod(dims), volume


def _orbital_norms(data, requested):
    norms = {}
    for entry in data:
        orbital_id = entry["orbital"]["id"]
        if orbital_id in norms:
            raise ValueError("duplicate_orbital_result")
        grid = entry["grid"]
        size, volume = _grid_measure(grid, orbital=True)
        if any(grid[key] != requested[key] for key in ("originBohr", "axesBohr", "dimensions")):
            raise ValueError("orbital_grid_request_mismatch")
        v = np.asarray(entry["values"], float).ravel()
        if v.size != size or not np.isfinite(v).all():
            raise ValueError("invalid_orbital_grid")
        with np.errstate(over="ignore", invalid="ignore"):
            norm = float(v @ v * volume)
        if not finite(norm):
            raise ValueError("invalid_orbital_grid")
        norms[orbital_id] = norm
    return norms


def _charge_comparison(rows, spec, metadata):
    result = {"status": "blocked", "request": spec}
    try:
        left, right = spec["left"], spec["right"]
        if (
            type(left) is not int
            or type(right) is not int
            or left == right
            or not 0 <= left < len(rows)
            or not 0 <= right < len(rows)
        ):
            raise ValueError("two_distinct_wavefunction_cases_required")
        sources = [rows[left], rows[right]]
        hashes = [row["sha256"] for row in sources]
        if hashes[0] == hashes[1]:
            raise ValueError("distinct_wavefunction_revisions_required")
        a, b = [row["checks"][0] for row in sources]
        if any(
            check["family"] != "wavefunction" or check["status"] != "consistent" for check in (a, b)
        ):
            raise ValueError("both_charge_partitions_must_be_consistent")
        if a["method"] != b["method"]:
            raise ValueError("charge_partition_methods_differ")
        mapping = spec["right_atom_map"]
        first, second = a["atoms"], b["atoms"]
        if (
            len(first) != len(second)
            or any(type(index) is not int for index in mapping)
            or sorted(mapping) != list(range(len(first)))
        ):
            raise ValueError("charge_atom_map_not_bijective")
        lines = []
        for atom_a, index in zip(first, mapping, strict=True):
            atom_b = second[index]
            if atom_a["element"] != atom_b["element"]:
                raise ValueError("mapped_charge_elements_differ")
            lines.append(
                {
                    "left_atom": atom_a["sourceIndex"],
                    "right_atom": atom_b["sourceIndex"],
                    "element": atom_a["element"],
                    "left_e": atom_a["value"],
                    "right_e": atom_b["value"],
                    "delta_e": atom_b["value"] - atom_a["value"],
                }
            )
        if "max_geometry_rmsd_angstrom" in spec:
            limit = spec["max_geometry_rmsd_angstrom"]
            if not finite(limit) or limit <= 0:
                raise ValueError("positive_charge_geometry_limit_required")
            a_atoms, b_atoms = (metadata[row["path"]]["atoms"] for row in sources)
            b_atoms = [b_atoms[i] for i in mapping]
            numbers = [atom["atomicNumber"] for atom in a_atoms]
            if numbers != [atom["atomicNumber"] for atom in b_atoms]:
                raise ValueError("mapped_wavefunction_elements_differ")
            coords = [
                np.asarray([atom["positionBohr"] for atom in atoms]) * Bohr
                for atoms in (a_atoms, b_atoms)
            ]
            distance = _rmsd(numbers, *coords)
            if not finite(distance):
                raise ValueError("mapped_charge_geometry_mismatch")
            result["geometry_rmsd_angstrom"] = distance
            if distance > limit:
                raise ValueError("mapped_charge_geometry_mismatch")
        result.update(
            status="compared",
            source_sha256=hashes,
            method=a["method"],
            analysis_ids=[a["analysis_id"], b["analysis_id"]],
            delta_e=math.fsum(row["delta_e"] for row in lines),
            atoms=lines,
        )
    except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    return result


def _source_inventory(service, path, snapshot):
    document = service._wavefunction(
        dict(operation="wavefunction", source_path=path), source_snapshot=snapshot
    )["result"]
    if document["sourceSha256"] != snapshot[1]:
        raise ValueError("native_wavefunction_metadata_revision_mismatch")
    totals = {}
    for orbital in document["orbitals"]:
        totals.setdefault(orbital["spin"], []).append(orbital["occupation"])
    return {
        "atoms": document["atoms"],
        "charge": document.get("charge"),
        "occupations": {channel: math.fsum(values) for channel, values in totals.items()},
    }


def _geometry_dependency(snapshot, inventory, spec):
    from io import StringIO

    from ase.io import read

    raw, digest = snapshot
    if spec["sha256"] != digest:
        raise ValueError("native_geometry_revision_mismatch")
    atoms = read(StringIO(raw.decode()), format="xyz", index=":")
    source = inventory["atoms"]
    order = spec.get("atom_map", list(range(len(source))))
    limit = spec["max_rmsd_angstrom"]
    if not finite(limit) or limit <= 0:
        raise ValueError("positive_native_geometry_limit_required")
    if len(atoms) != 1 or any(type(i) is not int for i in order) or sorted(order) != list(range(len(source))):
        raise ValueError("one_ordered_native_geometry_required")
    geometry = atoms[0]
    numbers = [atom["atomicNumber"] for atom in source]
    if len(geometry) != len(source) or geometry.numbers[order].tolist() != numbers:
        raise ValueError("native_geometry_atom_order_mismatch")
    coords = np.asarray([atom["positionBohr"] for atom in source]) * Bohr
    if not np.isfinite(coords).all() or not np.isfinite(geometry.positions).all():
        raise ValueError("native_geometry_mismatch")
    distance = _rmsd(numbers, coords, geometry.positions[order])
    if not finite(distance) or distance > limit:
        raise ValueError("native_geometry_mismatch")
    return dict(path=spec["path"], sha256=digest, atom_map=order, rmsd_angstrom=distance)


def batch(service, request):
    detail = request["parameters"].get("detail", "full")
    if detail not in ("full", "compact"):
        raise ValueError("native_batch_detail_must_be_full_or_compact")
    rows = []
    sources = request["parameters"]["sources"]
    pairs = request["parameters"].get("charge_comparisons", [])
    geometry_cases = {
        pair[key] for pair in pairs if isinstance(pair, dict) and "max_geometry_rmsd_angstrom" in pair
        for key in ("left", "right") if type(pair.get(key)) is int
    }
    metadata = {}
    revisions = {}
    reused_checks = 0
    geometry_snapshots = {}
    for index, spec in enumerate(sources):
        row = dict(case=index, status="blocked")
        rows.append(row)
        try:
            path = spec["path"]
            row.update(path=path)
            charge = spec["charge"]
            if type(charge) is not int or not all(
                finite(spec[k]) and spec[k] > 0 for k in ("charge_tolerance", "norm_tolerance")
            ):
                raise ValueError("explicit_charge_and_tolerances_required")
            checks = []
            row["checks"] = checks
            snapshot = service._source(path)
            expected = snapshot[1]
            row["sha256"] = expected
            if "sha256" in spec and spec["sha256"] != expected:
                raise ValueError("native_wavefunction_revision_mismatch")
            if revisions.setdefault(path, expected) != expected:
                raise ValueError("native_wavefunction_changed_during_batch")
            if index in geometry_cases or {"represented_electron_count", "alpha_minus_beta", "geometry"} & spec.keys():
                if path not in metadata:
                    metadata[path] = _source_inventory(service, path, snapshot)
                inventory = metadata[path]
                if "geometry" in spec:
                    geometry = spec["geometry"]
                    geometry_path = geometry["path"]
                    if geometry_path not in geometry_snapshots:
                        geometry_snapshots[geometry_path] = service._source(geometry_path)
                    row["geometry"] = _geometry_dependency(geometry_snapshots[geometry_path], inventory, geometry)
                printed_charge = inventory["charge"]
                if printed_charge is not None and printed_charge != charge:
                    raise ValueError("wavefunction_printed_charge_mismatch")
                occupations = inventory["occupations"]
                total_electrons = math.fsum(occupations.values())
                if "represented_electron_count" in spec and not math.isclose(
                    spec["represented_electron_count"], total_electrons, rel_tol=0, abs_tol=1e-5
                ):
                    raise ValueError("represented_wavefunction_electron_count_mismatch")
                row["wavefunction_state"] = {
                    "represented_electron_count": total_electrons,
                    "channels": sorted(occupations),
                }
                if "alpha_minus_beta" in spec:
                    if occupations.keys() != {"alpha", "beta"}:
                        raise ValueError("independent_wavefunction_spin_channels_required")
                    spin = occupations["alpha"] - occupations["beta"]
                    row["wavefunction_state"]["alpha_minus_beta"] = spin
                    if not math.isclose(spec["alpha_minus_beta"], spin, rel_tol=0, abs_tol=1e-5):
                        raise ValueError("wavefunction_spin_electron_count_mismatch")
            method = spec["charge_method"]
            ids = spec["orbital_ids"]
            if not ids or len(ids) != len(set(ids)):
                raise ValueError("distinct_orbitals_required")
            for family, operation, parameters in [
                ("wavefunction", "run", dict(kind="charges", method=method)),
                ("orbitals", "generate", dict(grid=spec["grid"], orbital_ids=ids)),
                (
                    "interaction",
                    "generate",
                    dict(method="rdg", fragments=[], quality=spec["quality"]),
                ),
            ]:
                check = dict(family=family, status="blocked")
                checks.append(check)
                try:
                    response = service._wavefunction(
                        dict(
                            operation="multiwfn",
                            family=family,
                            native_operation=operation,
                            source_path=path,
                            resources=request["resources"],
                            parameters=parameters,
                        ),
                        source_snapshot=snapshot,
                    )
                    if response.get("status") != "ok":
                        raise ValueError(str(response.get("blockers")))
                    doc = response["result"]
                    if doc.get("family", family) != family or doc.get("status", "analyzed") != "analyzed":
                        raise ValueError("native_analysis_mismatch")
                    if doc["source_sha256"] != expected:
                        raise ValueError("source_changed")
                    reused_checks += int(response.get("analysis_reused") is True)
                    check.update(analysis_id=doc["analysis_id"], artifacts=doc.get("artifacts", []))
                    data = doc["result"]
                    if family == "wavefunction":
                        if data.get("sourceRevision", expected) != expected:
                            raise ValueError("source_changed")
                        if data.get("method", method) != method or data.get("kind", "charges") != "charges":
                            raise ValueError("charge_method_mismatch")
                        atoms = data["atoms"]
                        if any(not finite(atom["value"]) for atom in atoms):
                            raise ValueError("nonfinite_atomic_charge")
                        if [atom["sourceIndex"] for atom in atoms] != list(range(1, len(atoms) + 1)):
                            raise ValueError("charge_atom_indices_not_in_source_order")
                        if path in metadata and [atom["element"] for atom in atoms] != [
                            chemical_symbols[atom["atomicNumber"]] for atom in metadata[path]["atoms"]
                        ]:
                            raise ValueError("charge_elements_do_not_match_wavefunction")
                        total = math.fsum(a["value"] for a in atoms)
                        check.update(total_e=total, method=method, atoms=atoms)
                        if (
                            not atoms
                            or data["unit"] != "e"
                            or abs(total - charge) > spec["charge_tolerance"]
                        ):
                            raise ValueError("charge_sum_mismatch")
                    elif family == "orbitals":
                        norms = _orbital_norms(data, spec["grid"])
                        check["norms"] = norms
                        if set(norms) != set(ids) or any(
                            abs(v - 1) > spec["norm_tolerance"] for v in norms.values()
                        ):
                            raise ValueError("orbital_grid_norm_mismatch")
                    else:
                        if "stamp" in data and data["stamp"]["sourceRevision"] != expected:
                            raise ValueError("source_changed")
                        if data.get("method", "rdg") != "rdg":
                            raise ValueError("rdg_mapping_mismatch")
                        rdg, mapping = data["fields"]["rdg"], data["mapping"]
                        if rdg["grid"] != mapping["grid"] or rdg["atoms"] != mapping["atoms"]:
                            raise ValueError("rdg_mapping_mismatch")
                        charges = checks[0]
                        if charges["status"] != "consistent":
                            raise ValueError("charge_atoms_required_for_rdg_atom_mapping")
                        if [
                            (a["sourceIndex"], chemical_symbols[a["atomicNumber"]])
                            for a in rdg["atoms"]
                        ] != [(a["sourceIndex"], a["element"]) for a in charges["atoms"]]:
                            raise ValueError("charge_field_atom_mismatch")
                        n, _ = _grid_measure(rdg["grid"])
                        for field in (rdg, mapping):
                            values = np.asarray(field["valuesBinary"], float)
                            if values.size != n or not np.isfinite(values).all():
                                raise ValueError("invalid_rdg_grid")
                        check.update(
                            grid_points=n, mapping=mapping["function"], unit=mapping["valueUnit"]
                        )
                    check["status"] = "consistent"
                except (
                    RuntimeError,
                    ValueError,
                    KeyError,
                    TypeError,
                    OSError,
                    IndexError,
                    OverflowError,
                ) as exc:
                    check["reason"] = str(exc)
            row["status"] = (
                "consistent" if all(c["status"] == "consistent" for c in checks) else "incomplete"
            )
        except (
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
            IndexError,
            OverflowError,
        ) as exc:
            row["reason"] = str(exc)
    parameters = {key: value for key, value in request["parameters"].items() if key != "detail"}
    comparisons = [
        _charge_comparison(rows, spec, metadata) for spec in pairs
    ]
    analysis_id = (
        identity([parameters, rows, comparisons]) if comparisons else identity([parameters, rows])
    )
    if detail == "compact":
        for row in rows:
            for check in row.get("checks", []):
                check.pop("atoms", None)
    return dict(
        schema_version="molecular.crosscheck.v1",
        rows=rows,
        charge_comparisons=comparisons,
        parameters=parameters,
        analysis_id=analysis_id,
        detail=detail,
        reused_checks=reused_checks,
        scientifically_qualified=False,
    )
