"""Compare independent native observations against the same wavefunction."""

import math

import numpy as np
from ase.data import chemical_symbols
from chem_compute_core.molecular_analysis import finite, identity


def _charge_comparison(rows, spec):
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
        result.update(
            status="compared",
            source_sha256=hashes,
            method=a["method"],
            analysis_ids=[a["analysis_id"], b["analysis_id"]],
            delta_e=math.fsum(row["delta_e"] for row in lines),
            atoms=lines,
        )
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        result["reason"] = str(exc)
    return result


def batch(service, request):
    detail = request["parameters"].get("detail", "full")
    if detail not in ("full", "compact"):
        raise ValueError("native_batch_detail_must_be_full_or_compact")
    rows = []
    for index, spec in enumerate(request["parameters"]["sources"]):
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
                    if doc["source_sha256"] != expected:
                        raise ValueError("source_changed")
                    check.update(analysis_id=doc["analysis_id"], artifacts=doc.get("artifacts", []))
                    data = doc["result"]
                    if family == "wavefunction":
                        atoms = data["atoms"]
                        if any(not finite(atom["value"]) for atom in atoms):
                            raise ValueError("nonfinite_atomic_charge")
                        total = math.fsum(a["value"] for a in atoms)
                        check.update(total_e=total, method=method, atoms=atoms)
                        if (
                            not atoms
                            or data["unit"] != "e"
                            or abs(total - charge) > spec["charge_tolerance"]
                        ):
                            raise ValueError("charge_sum_mismatch")
                    elif family == "orbitals":
                        norms = {}
                        for entry in data:
                            grid = entry["grid"]
                            v = np.asarray(entry["values"], float).ravel()
                            if len(v) != math.prod(grid["dimensions"]) or not np.isfinite(v).all():
                                raise ValueError("invalid_orbital_grid")
                            norms[entry["orbital"]["id"]] = float(
                                v @ v * abs(np.linalg.det(grid["axesBohr"]))
                            )
                        check["norms"] = norms
                        if set(norms) != set(ids) or any(
                            abs(v - 1) > spec["norm_tolerance"] for v in norms.values()
                        ):
                            raise ValueError("orbital_grid_norm_mismatch")
                    else:
                        rdg, mapping = data["fields"]["rdg"], data["mapping"]
                        if rdg["grid"] != mapping["grid"] or rdg["atoms"] != mapping["atoms"]:
                            raise ValueError("rdg_mapping_mismatch")
                        if [
                            (a["sourceIndex"], chemical_symbols[a["atomicNumber"]])
                            for a in rdg["atoms"]
                        ] != [(a["sourceIndex"], a["element"]) for a in checks[0]["atoms"]]:
                            raise ValueError("charge_field_atom_mismatch")
                        n = math.prod(rdg["grid"]["dimensions"])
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
        _charge_comparison(rows, spec) for spec in parameters.get("charge_comparisons", [])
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
        scientifically_qualified=False,
    )
