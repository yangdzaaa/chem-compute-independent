"""A=direct DFT, B=height search, C=MLIP relax. No execution side effects."""

import hashlib
import json
from collections import defaultdict
from math import isfinite, sqrt
from random import Random
from statistics import mean, variance

from .result_cost import (
    _cost_bounds,
    _decision,
    _outcomes,
    _stats,
    _unique,
    check_distinct_allocations,
    execution_wall_time,
    observed_attempt,
)

MATCH = (
    "initial_hash",
    "parent_id",
    "metal",
    "facet",
    "adsorbate",
    "dft_settings_hash",
    "acceptance_rule",
    "environment",
)
METRICS = (
    "first_force",
    "scf_iterations",
    "ionic_steps",
    "dft_core_hours",
    "wall_s",
    "human_interventions",
    "accepted",
    "identity_retained",
    "top_k_recall",
    "false_elimination_rate",
)
PAIR_STRATA = (
    "metal",
    "facet",
    "adsorbate",
    "site",
    "generator",
    "model_version",
    "weights_sha256",
    "dft_settings_hash",
    "acceptance_rule",
    "environment",
    "hardware",
)


def _pair_difference(a, b, field):
    x, y = a.get(field), b.get(field)
    if (
        (field == "wall_s" and a.get("wall_s_basis") != b.get("wall_s_basis"))
        or x is None
        or y is None
    ):
        return None
    if field in ("accepted", "identity_retained") and (type(x) is not bool or type(y) is not bool):
        raise ValueError("expected_boolean_outcome")
    if not isfinite(x) or not isfinite(y):
        raise ValueError("nonfinite_pair")
    return float(y) - float(x)


def _paired_delta(pairs, field, parent_units):
    from scipy.stats import t

    groups = defaultdict(list)
    for a, b in pairs:
        difference = _pair_difference(a, b, field)
        if difference is not None:
            groups[parent_units[a["parent_id"]]].append(difference)
    values = [mean(v) for v in groups.values()]
    interval = None
    if len(values) > 1:
        from statistics import stdev

        width = float(t.ppf(0.975, len(values) - 1)) * stdev(values) / len(values) ** 0.5
        interval = [mean(values) - width, mean(values) + width]
    return {
        "parents": len(values),
        "pairs": sum(map(len, groups.values())),
        "delta": mean(values) if values else None,
        "parent_mean_t95": interval,
    }


def _sampled_delta(pairs, field, strata, dimensions):
    """Finite-roster mean and SRSWOR standard error, distinct from a parent mean."""
    values = defaultdict(list)
    for direct, alternative in pairs:
        value = _pair_difference(direct, alternative, field)
        if value is not None:
            key = tuple(direct[k] for k in dimensions)
            values[key].append(value)
    population = sum(total for total, _ in strata.values())
    complete = all(len(values[key]) == drawn for key, (_, drawn) in strata.items())
    mean_delta = None
    standard_error = None
    if complete and population:
        mean_delta = (
            sum(total * mean(values[key]) for key, (total, _) in strata.items()) / population
        )
        if all(drawn > 1 or drawn == total for total, drawn in strata.values()):
            standard_error = (
                sqrt(
                    sum(
                        total**2 * (1 - drawn / total) * variance(values[key]) / drawn
                        for key, (total, drawn) in strata.items()
                        if drawn < total
                    )
                )
                / population
            )
    return dict(
        population=population,
        observed_pairs=sum(map(len, values.values())),
        delta=mean_delta,
        standard_error=standard_error,
        stratification_dimensions=list(dimensions),
    )


def _arm_summary(rows, closed):
    accepted = _outcomes([r.get("accepted") for r in rows], closed)
    identity = _outcomes([r.get("identity_retained") for r in rows], closed)
    costs = _stats(rows, "dft_core_hours")
    observed = _stats(
        [
            r
            for r in rows
            if r.get("dft_core_hours") is None and r.get("dft_core_hours_lower") is None
        ],
        "observed_core_hours",
    )
    minimum = _cost_bounds(rows, "dft_core_hours", False)[0] + (observed["sum"] or 0)
    results = [r.get("result_id") for r in rows if r.get("accepted") is True]
    unique = len(set(results)) if all(results) else None
    return {
        "acceptance": accepted,
        "identity_retained": identity,
        "unique_valid": unique,
        "dft_core_hours": costs,
        "dft_core_hours_bounds": [
            minimum,
            minimum if closed and not costs["unknown"] and not accepted["pending"] else None,
        ],
        "dft_core_hours_per_unique_valid": costs["sum"] / unique
        if closed and unique and not accepted["pending"] and not costs["unknown"]
        else None,
    }


def _join_tasks(plan, tasks):
    groups = defaultdict(list)
    metadata = {}
    for run in plan.get("runs", []):
        key = run["pair_id"], run["arm"]
        if key in metadata:
            raise ValueError("duplicate_screen_observation")
        metadata[key] = run
    attempts = _unique(
        [observed_attempt(r) for r in tasks if not r.get("preview") and r.get("pair_id")],
        ("system_id", "attempt"),
    )
    check_distinct_allocations(attempts)
    for row in attempts:
        groups[row["pair_id"], row["arm"]].append(row)
    merged = []
    for key, group in groups.items():
        group.sort(key=lambda t: t["attempt"])
        last = group[-1]
        for i, row in enumerate(group, 1):
            if (
                row["attempt"] != i
                or any(
                    row.get(k) != last.get(k)
                    for k in (*MATCH, "hardware", "system_id", "rotation_group")
                )
                or (row is not last and _decision(row) is None)
            ):
                raise ValueError("unmatched_or_incomplete_attempt_history")
        screen = metadata.pop(key, {})
        if any(k in last and last[k] != v for k, v in screen.items()):
            raise ValueError("conflicting_screen_and_task")
        result = {**screen, **last, "accepted": _decision(last), "attempt_count": len(group)}
        for field in (
            "dft_core_hours",
            "wall_s",
            "scf_iterations",
            "ionic_steps",
            "human_interventions",
        ):
            values = _stats(group, field)
            result[field] = None if values["unknown"] else values["sum"]
            if field == "dft_core_hours" and (values["unknown"] or result["accepted"] is None):
                result["observed_core_hours"] = values["sum"]
                result.pop(field)
                lower = _cost_bounds(group, field, False)[0]
                if lower or any(row.get(field + "_lower") is not None for row in group):
                    result[field + "_lower"] = lower
        if any(
            {"execution_started_s", "execution_stopped_s", "execution_skipped"} & row.keys()
            for row in group
        ):
            bounds = execution_wall_time(group, window_complete=plan["closed"])
            result["wall_s"] = bounds["busy_union_s_bounds"][1]
            result["wall_s_basis"] = "observed_execution_union"
        merged.append(result)
    return merged + list(metadata.values())


def evaluate_pairs(plan, tasks=()):
    if "paired" in plan:
        exported = plan["paired"]
        digest = hashlib.sha256(
            json.dumps(exported, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if digest != plan["paired_sha256"]:
            raise ValueError("paired_export_hash_mismatch")
        plan = {**exported, **{k: plan[k] for k in ("from_tasks", "limits", "closed") if k in plan}}
    if plan.get("from_tasks"):
        plan = dict(plan, closed=plan.get("closed") is True)
        plan["runs"] = _join_tasks(plan, tasks)
    if any(not 0 <= v <= 1 for v in plan.get("limits", {}).values()):
        raise ValueError("invalid_reliability_limits")
    held = set(plan["holdout_metals"])
    splits = {}
    parent_by_origin = {}
    parent_units = {}

    def parent_unit(parent):
        while parent in parent_units:
            representative = parent_units[parent]
            parent_units[parent] = parent_units.get(representative, representative)
            parent = parent_units[parent]
        return parent

    selected = {}
    strata = defaultdict(list)
    dimensions = plan.get("stratify_by", ("metal", "facet", "adsorbate"))
    if (
        not isinstance(dimensions, (list, tuple))
        or not dimensions
        or any(not isinstance(dimension, str) for dimension in dimensions)
        or len(set(dimensions)) != len(dimensions)
        or set(dimensions) - set(PAIR_STRATA)
    ):
        raise ValueError("invalid_pair_stratification")
    for row in plan["origins"]:
        if not all(row.get(k) for k in (*MATCH, "pair_id")):
            raise ValueError("incomplete_matching_fields")
        if any(not row.get(key) for key in dimensions):
            raise ValueError("missing_pair_stratum")
        split = "test" if row["metal"] in held else "development"
        isolation = [("parent", row["parent_id"]), ("geometry", row["initial_hash"])]
        if "rotation_group" in row:
            rotation = row["rotation_group"]
            if not isinstance(rotation, str) or not rotation.strip():
                raise ValueError("invalid_rotation_group")
            isolation.append(("rotation_group", rotation))
        for group in isolation:
            if splits.setdefault(group, split) != split:
                raise ValueError("parent_or_geometry_leakage")
            other = parent_by_origin.setdefault(group, row["parent_id"])
            left, right = sorted((parent_unit(row["parent_id"]), parent_unit(other)))
            if left != right:
                parent_units[right] = left
        if row["pair_id"] in selected:
            raise ValueError("duplicate_pair_id")
        selected[row["pair_id"]] = {**row, "split": split}
        strata[tuple(row[key] for key in dimensions)].append(row["pair_id"])
    sample = {}
    if "per_stratum" in plan:
        budget = plan["per_stratum"]
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid_stratum_budget")
        rng = Random(plan["seed"])
        draws = {
            key: rng.sample(sorted(strata[key]), min(budget, len(strata[key])))
            for key in sorted(strata)
        }
        sample = {key: (len(strata[key]), len(ids)) for key, ids in draws.items()}
        selected = {
            i: dict(selected[i], inclusion_probability=sample[key][1] / sample[key][0])
            for key, ids in draws.items()
            for i in ids
        }
    runs = {}
    hardware = {}
    for run in plan.get("runs", []):
        run = dict(run) if plan.get("from_tasks") else observed_attempt(run)
        pid, arm = run["pair_id"], run["arm"]
        if arm not in ("A", "B", "C") or pid not in selected or (pid, arm) in runs:
            raise ValueError("unknown_or_duplicate_pair_arm")
        origin = selected[pid]
        if any(run.get(k) != origin[k] for k in MATCH) or (
            run.get("rotation_group", origin.get("rotation_group")) != origin.get("rotation_group")
        ):
            raise ValueError("unmatched_pair")
        if run.get("state") or run.get("dft_core_hours") is not None:
            hw = run.get("hardware")
            if hardware.setdefault(pid, origin.get("hardware", hw)) != hw:
                raise ValueError("unmatched_hardware")
        if (
            str(run.get("state", "")).lower()
            in {
                "pending",
                "running",
                "unknown",
                "queued",
                "uncollected",
                "submitted",
                "parsed",
                "collected",
                "awaiting_review",
                "configuring",
            }
            and run.get("accepted") is not None
        ):
            raise ValueError("unresolved_pair_outcome")
        if run.get("accepted") is True and str(run.get("state", "")).upper() in {
            "FAILED",
            "CANCELLED",
            "CANCELED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
        }:
            raise ValueError("failed_pair_outcome")
        for field in ("accepted", "identity_retained"):
            if run.get(field) is not None and type(run[field]) is not bool:
                raise ValueError("expected_boolean_outcome")
        for field in ("top_k_recall", "false_elimination_rate"):
            if run.get(field) is not None and not 0 <= run[field] <= 1:
                raise ValueError("invalid_screening_fraction")
        if run.get("state"):
            run["accepted"] = _decision(run)
            if run["accepted"] is None and "dft_core_hours" in run:
                run["observed_core_hours"] = run.pop("dft_core_hours")
        runs[pid, arm] = run
    if not plan.get("from_tasks"):
        check_distinct_allocations(runs.values())
    groups = defaultdict(list)
    units = {row["parent_id"]: parent_unit(row["parent_id"]) for row in selected.values()}
    for pid, r in selected.items():
        groups[r["split"], r["metal"], r["facet"], r["adsorbate"]].append(pid)
        groups[r["split"], None, None, None].append(pid)
    comparisons = []
    for (split, metal, facet, ads), ids in groups.items():
        summaries = {
            arm: _arm_summary([runs.get((i, arm), {}) for i in ids], plan.get("closed", True))
            for arm in "ABC"
        }
        for arm in ("B", "C"):
            pairs = [
                (runs[i, "A"], runs[i, arm]) for i in ids if (i, "A") in runs and (i, arm) in runs
            ]
            metrics = {k: _paired_delta(pairs, k, units) for k in METRICS}
            population_complete = True
            if sample:
                group_strata = {
                    tuple(selected[i][field] for field in dimensions)
                    for i in ids
                }
                group_sample = {key: sample[key] for key in sorted(group_strata)}
                population_complete = all(total == drawn for total, drawn in group_sample.values())
                for field in METRICS:
                    metrics[field]["finite_roster"] = _sampled_delta(
                        pairs, field, group_sample, dimensions
                    )
            limits = plan.get("limits", {})
            decision = "insufficient_evidence"
            direct_cost = summaries["A"]["dft_core_hours_per_unique_valid"]
            arm_cost = summaries[arm]["dft_core_hours_per_unique_valid"]
            if (
                split == "test"
                and plan.get("closed", True)
                and population_complete
                and all(
                    k in limits
                    for k in (
                        "min_recall",
                        "max_false_elimination",
                        "max_acceptance_loss",
                        "max_identity_loss",
                    )
                )
                and len(pairs) == len(ids)
                and (
                    not plan.get("from_tasks")
                    or all(a.get("hardware") and b.get("hardware") for a, b in pairs)
                )
                # Spending less on two entirely unsuccessful arms proves no gain.
                and any(a.get("accepted") is True for a, _ in pairs)
                and any(b.get("accepted") is True for _, b in pairs)
                and all(
                    metrics[k]["pairs"] == len(ids) and metrics[k]["parent_mean_t95"] is not None
                    for k in (
                        "accepted",
                        "identity_retained",
                        "dft_core_hours",
                        "top_k_recall",
                        "false_elimination_rate",
                    )
                )
            ):
                safe = all(
                    b["top_k_recall"] >= max(a["top_k_recall"], limits["min_recall"])
                    and b["false_elimination_rate"]
                    <= min(a["false_elimination_rate"], limits["max_false_elimination"])
                    for a, b in pairs
                )
                safe &= metrics["accepted"]["parent_mean_t95"][0] >= -limits["max_acceptance_loss"]
                safe &= (
                    metrics["identity_retained"]["parent_mean_t95"][0]
                    >= -limits["max_identity_loss"]
                )
                if not safe or (
                    arm_cost is not None and direct_cost is not None and arm_cost >= direct_cost
                ):
                    decision = "retain_direct_control"
                elif (
                    arm_cost is not None
                    and direct_cost is not None
                    and metrics["dft_core_hours"]["parent_mean_t95"][1] < 0
                ):
                    decision = (
                        "prioritize_height_test"
                        if arm == "B"
                        else "prioritize_preoptimization_test"
                    )
            comparisons.append(
                dict(
                    split=split,
                    metal=metal,
                    facet=facet,
                    adsorbate=ads,
                    arm=arm,
                    expected=len(ids),
                    arm_summary={key: summaries[key] for key in ("A", arm)},
                    metrics=metrics,
                    decision=decision,
                )
            )
    return {
        "version": "paired-dft.v1",
        "comparison_basis": "observational_matched_pairs",
        "causal_savings": None,
        "closed": plan.get("closed", True),
        "units": dict(
            first_force="eV/angstrom",
            wall_s="s",
            dft_core_hours="CPU h",
            scf_iterations="count",
            ionic_steps="count",
            human_interventions="count",
            accepted="fraction",
            identity_retained="fraction",
            top_k_recall="fraction",
            false_elimination_rate="fraction",
        ),
        "arms": {"A": "direct", "B": "height", "C": "preoptimization"},
        "design": list(selected.values()),
        "comparisons": comparisons,
        "runs": list(runs.values()),
        "missing": [[i, k] for i in selected for k in "ABC" if (i, k) not in runs],
        "interval_assumption": (
            "independent parent means, merging parents linked by geometry or rotation group; "
            "Student t, descriptive for small groups"
        ),
        "execution_performed": False,
    }
