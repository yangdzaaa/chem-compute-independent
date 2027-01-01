"""Compare three re-read PySCF observations from one isolated MD snapshot."""

import math
import re

from ase.units import Hartree, kJ, mol

_ROLES = ("dimer", "center", "water")
_SOURCE = r"[0-9a-f]{64}:seed=\d+:segment=\d+:frame=\d+:topology=[0-9a-f]{64}"


def _difference(records):
    ab, a, b = records
    if not re.fullmatch(_SOURCE, ab["source"]) or any(
        row.get(key) is None or row[key] != ab.get(key)
        for key in ("source", "topology", "step", "joined_frame", "time_ps")
        for row in records
    ):
        return "different_or_unbound_md_frame"
    if any(
        row["selection"] != "exact_frame_time_ps"
        or row["input_frame_count"] != 1
        or row["target"] != "dft"
        or any(row["pbc"])
        for row in records
    ):
        return "single_isolated_dft_frame_required"
    if any(row["spin"] != 0 for row in records) or ab["charge"] != a["charge"] + b["charge"]:
        return "closed_shell_charge_partition_required"
    observations = [row["observations"]["pyscf"] for row in records]
    model = observations[0]["printed_model"]
    if (
        model.get("method") != "RKS"
        or not model.get("xc")
        or not model.get("basis")
        or any(obs["printed_model"] != model for obs in observations)
    ):
        return "same_printed_rks_model_required"
    if len({obs["sha256"] for obs in observations}) != 3:
        return "distinct_pyscf_logs_required"

    # The MD water handoff lists *all* partner sites under neighbors. Contact IDs
    # can omit a hydrogen outside the cutoff and must never define a fragment.
    whole = dict(zip(ab["particle_ids"], ab["fragments"]["pyscf"]["atom"], strict=True))
    water = set(ab["neighbors"])
    if (
        a["center"] != ab["center"]
        or set(a["particle_ids"]) != whole.keys() - water
        or set(b["particle_ids"]) != water
        or sorted(whole[i][0] for i in water) != ["H", "H", "O"]
        or whole[b["center"]][0] != "O"
    ):
        return "center_water_partition_mismatch"
    for row in (a, b):
        if row["fragments"]["pyscf"]["atom"] != [whole[i] for i in row["particle_ids"]]:
            return "frozen_coordinates_or_elements_mismatch"
    return None


def compare_pair(ids, items, results):
    """A failed comparison never discards the individual readable observations."""
    report = dict(
        status="unavailable",
        components={},
        reasons=[],
        scope="E(dimer) - E(center) - E(water), frozen isolated geometry. "
        "Checks declared frame identity and printed inputs, not the original trajectory. "
        "No counterpoise (BSSE) correction, relaxation, periodic environment or free energy.",
        scientific_qualification_passed=False,
    )
    reasons = report["reasons"]
    if (
        not isinstance(ids, dict)
        or set(ids) != set(_ROLES)
        or not all(isinstance(i, str) for i in ids.values())
        or len(set(ids.values())) != 3
    ):
        reasons.append("distinct_dimer_center_water_task_ids_required")
        return report
    records = []
    for role in _ROLES:
        key = ids[role]
        result = results.get(key, {})
        component = report["components"][role] = dict(task_id=key)
        if items.get(key, {}).get("task_family") != "md_interface" or result.get("status") != "ok":
            reasons.append(f"{role}:missing_or_failed_md_task")
            continue
        row = result["required_followups"][0]
        obs = row.get("observations", {}).get("pyscf", {})
        component.update(
            {
                k: row[k]
                for k in (
                    "source",
                    "step",
                    "joined_frame",
                    "time_ps",
                    "particle_ids",
                    "charge",
                    "spin",
                )
                if k in row
            }
        )
        if not obs:
            reasons.append(f"{role}:missing_pyscf_observation")
            continue
        component.update(observation=obs, fragment_sha256=row["fragment_sha256"]["pyscf"])
        if obs.get("printed_input_check") != "matched" or obs.get("source_unit") != "Ha":
            reasons.append(f"{role}:unverified_pyscf_input_or_unit")
            continue
        records.append(row)
    if reasons:
        return report
    reason = _difference(records)
    if reason:
        reasons.append(reason)
        return report
    ab, a, b = [row["observations"]["pyscf"]["source_value"] for row in records]
    value = ab - a - b
    converted = value * Hartree * mol / kJ
    if not math.isfinite(converted):
        reasons.append("nonfinite_difference")
        return report
    return dict(report, status="observed", interaction_ha=value, interaction_kj_mol=converted)
