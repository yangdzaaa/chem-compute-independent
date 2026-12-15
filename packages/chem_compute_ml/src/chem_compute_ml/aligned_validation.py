"""Map Cartesian MLIP vectors to DFT order before comparing finite candidate pools."""

import hashlib
import json
from collections import defaultdict
from math import isfinite

from chem_compute_ml.dft_validation import compare_frame


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _state(ml, dft):
    if dft.get("converged") is not True or not dft.get("settings_hash"):
        raise ValueError("unconfirmed_dft_settings_or_convergence")
    if (
        ml.get("status", "ok") not in ("ok", "executed")
        or ml.get("dft_settings_hash", dft["settings_hash"]) != dft["settings_hash"]
    ):
        raise ValueError("failed_model_or_settings_conflict")
    for field in ("charge", "magnetic_state"):
        if any(f.get(field) in (None, "", "unknown", "uncontrolled") for f in (ml, dft)):
            raise ValueError("unverified_" + field)
        if ml[field] != dft[field]:
            raise ValueError("mismatched_" + field)
    if any(type(f["charge"]) not in (int, float) or not isfinite(f["charge"]) for f in (ml, dft)):
        raise ValueError("invalid_charge")


def align(rows):
    reports = []
    grouped = defaultdict(list)
    references = {}
    failed = set()
    seen = set()
    for row in rows:
        name = row.get("comparison_group")
        key = row.get("candidate_id")
        model = (row.get("ml") or {}).get("weight_ref")
        report = dict(comparison_group=name, candidate_id=key, weight_ref=model)
        reports.append(report)
        try:
            if not all(isinstance(v, str) and v.strip() for v in (name, key, model)):
                raise ValueError("missing_comparison_identity")
            ml, dft = row["ml"], row["dft"]
            report["input_sha256"] = digest(row)
            metrics = compare_frame(row)
            try:
                _state(ml, dft)
            except ValueError as exc:
                if str(exc) not in ("unverified_magnetic_state", "unverified_charge"):
                    raise
                report.update(metrics, status="geometry_only", reason=str(exc))
                failed.add(name)
                continue
            if row.get("endpoint"):
                report.update(metrics, status="endpoint_only")
                continue
            if (name, key, model) in seen:
                raise ValueError("duplicate_mapped_frame")
            seen.add((name, key, model))
            if any(
                type(f.get("energy_ev")) not in (int, float) or not isfinite(f["energy_ev"])
                for f in (ml, dft)
            ):
                raise ValueError("missing_finite_energy")
            if ml["force_basis"] != "raw":
                raise ValueError("ranking_requires_raw_vectors")
            common = dict(
                comparison_group=name,
                candidate_id=key,
                status="ok",
                geometry=dft["geometry"],
                geometry_sha256=digest(dft["geometry"]),
                constraints_sha256=digest(dft["active_mask"]),
                force_basis="raw",
            )
            metadata = {k: row[k] for k in ("parent_id", "metal", "adsorbate", "facet") if k in row}
            ref = {**dft, **common, **metadata}
            if references.setdefault((name, key), ref) != ref:
                raise ValueError("inconsistent_reference_across_weights")
            grouped[name].append(
                dict(
                    **common,
                    model=model,
                    weight_ref=model,
                    energy_ev=ml["energy_ev"],
                    forces_ev_per_angstrom=[
                        ml["forces_ev_per_angstrom"][i] for i in row["atom_map"]
                    ],
                )
            )
            report.update(metrics, status="aligned")
        except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            report.update(status="not_evaluated", reason=str(exc))
            failed.add(name)
    accepted = []
    refs = []
    for name, items in grouped.items():
        pool = [v for (group, _), v in references.items() if group == name]
        if len({(v["charge"], digest(v["magnetic_state"]), v["settings_hash"]) for v in pool}) != 1:
            failed.add(name)
        if name not in failed:
            accepted.extend(items)
            refs.extend(pool)
    return (
        dict(
            frames=reports,
            excluded_groups=sorted(map(str, failed)),
            unit="eV/angstrom",
            batch_sha256=digest(rows),
        ),
        accepted,
        refs,
    )
