"""A=direct DFT, B=height search, C=MLIP relax. No execution side effects."""

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import isfinite, sqrt
from random import Random
from statistics import mean, variance

from .result_cost import (
    _OPEN_ACCOUNTING_STATES,
    FAILED_STATES,
    OPEN_STATES,
    _cost_bounds,
    _decision,
    _outcomes,
    _stats,
    _unique,
    check_distinct_allocations,
    execution_wall_time,
    observed_attempt,
    scientific_attempt_decisions,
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
_BASE_STRATA = ("metal", "facet", "adsorbate")
_RESOURCE_METRICS = ("dft_core_hours", "mlip_cpu_hours", "gpu_hours", "model_load_s")
_RETRY_COSTS = (
    *_RESOURCE_METRICS,
    "wall_s",
    "scf_iterations",
    "ionic_steps",
    "human_interventions",
)
_BINARY_METRICS = ("accepted", "identity_retained")
_OPTIONAL_MATCH = ("clean_reference_sha256", "dft_resource_profile")
_DECISION_METRICS = (*_BINARY_METRICS, "dft_core_hours", "top_k_recall", "false_elimination_rate")
_RELIABILITY_LIMITS = (
    "min_recall",
    "max_false_elimination",
    "max_acceptance_loss",
    "max_identity_loss",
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


@lru_cache(maxsize=128)
def _student_multiplier(degrees_of_freedom):
    from scipy.stats import t

    return float(t.ppf(0.975, degrees_of_freedom))


def _paired_delta(pairs, field, parent_units):
    groups = defaultdict(list)
    for a, b in pairs:
        difference = _pair_difference(a, b, field)
        if difference is not None:
            groups[parent_units[a["parent_id"]]].append(difference)
    values = [mean(v) for v in groups.values()]
    center = mean(values) if values else None
    interval = None
    if len(values) > 1:
        from statistics import stdev

        error = stdev(values) / sqrt(len(values))
        width = _student_multiplier(len(values) - 1) * error if error else 0.0
        interval = [center - width, center + width]
    return {
        "parents": len(values),
        "pairs": sum(map(len, groups.values())),
        "delta": center,
        "parent_mean_t95": interval,
    }


def _sampled_delta(pairs, field, strata, dimensions, stratum_by_pair=None):
    """Finite-roster mean and SRSWOR standard error, distinct from a parent mean."""
    values = defaultdict(list)
    for direct, alternative in pairs:
        value = _pair_difference(direct, alternative, field)
        if value is not None:
            key = (
                stratum_by_pair[direct["pair_id"]]
                if stratum_by_pair is not None
                else tuple(direct[k] for k in dimensions)
            )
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
            minimum if closed and not costs["unknown"] else None,
        ],
        "other_resource_bounds": {
            metric: _cost_bounds(rows, metric, closed) for metric in _RESOURCE_METRICS[1:]
        },
        "dft_core_hours_per_unique_valid": costs["sum"] / unique
        if closed and unique and not accepted["pending"] and not costs["unknown"]
        else None,
    }


def _active(row):
    state = row.get("scheduler_state") or row.get("state") or ""
    return str(state).strip().upper() in _OPEN_ACCOUNTING_STATES


def _outcome_for_attempts(group):
    """Choose the first still-supported result, retaining unknown reviews."""
    decisions = scientific_attempt_decisions(group)
    for row, decision in zip(group, decisions, strict=True):
        if decision is True:
            return True, row
    for row, decision in zip(reversed(group), reversed(decisions), strict=True):
        if decision is None:
            return None, row
    return False, group[-1]


def _overhead_index(plan):
    groups = plan.get("overhead_system_ids", {})
    if not isinstance(groups, dict) or groups.keys() - {"shared", "A", "B", "C"}:
        raise ValueError("invalid_paired_overhead_groups")
    if groups and not plan.get("from_tasks"):
        raise ValueError("paired_overhead_requires_from_tasks")
    index = {}
    for kind, ids in groups.items():
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(i, str) or not i for i in ids)
        ):
            raise ValueError("invalid_paired_overhead_systems")
        for identifier in ids:
            if identifier in index:
                raise ValueError("duplicate_paired_overhead_system")
            index[identifier] = kind
    return index


def _summarize_overhead(systems, index, closed):
    result = {}
    for identifier, kind in index.items():
        group = sorted(systems[identifier], key=lambda r: r["attempt"])
        if not group:
            raise ValueError("missing_paired_overhead_system")
        coverage = all(row["attempt"] == i and not _active(row) for i, row in enumerate(group, 1))
        entry = result.setdefault(kind, dict(systems=[], attempts=0, rows=[], complete=closed))
        entry["systems"].append(identifier)
        entry["attempts"] += len(group)
        entry["rows"].extend(group)
        entry["complete"] &= coverage
    for entry in result.values():
        rows = entry.pop("rows")
        entry["cost_bounds"] = {
            key: _cost_bounds(rows, key, entry["complete"]) for key in _RESOURCE_METRICS
        }
    return result


def _overhead_sensitivity(overhead, plan):
    """Allocate independent overhead rows under explicit equal, usage, and none bases."""
    allocation = plan.get("overhead_allocation", {})
    if not overhead:
        return {}, True
    if not isinstance(allocation, dict):
        return {}, False
    modes = ("none", "equal", "usage")
    metrics = _RESOURCE_METRICS
    output = {mode: {} for mode in modes}
    complete = True
    for kind, entry in overhead.items():
        beneficiaries = ("A", "B", "C") if kind == "shared" else (kind,)
        spec = allocation.get(kind)
        if not isinstance(spec, dict):
            complete = False
            continue
        usage = spec.get("usage")
        if not isinstance(usage, dict):
            complete = False
            usage = {}
        if set(usage) - set(beneficiaries) or any(
            type(value) not in (int, float) or value <= 0 for value in usage.values()
        ):
            raise ValueError("invalid_paired_overhead_usage")
        if set(usage) != set(beneficiaries):
            complete = False
        for mode in modes:
            output[mode].setdefault(kind, {})
            for metric in metrics:
                lower, upper = entry["cost_bounds"][metric]
                if mode == "none":
                    weights = {}
                elif mode == "equal":
                    weights = {arm: 1.0 for arm in beneficiaries}
                else:
                    weights = usage
                usage_complete = mode != "usage" or set(weights) == set(beneficiaries)
                total_weight = sum(weights.values()) if usage_complete else 0
                shares = {
                    arm: [
                        lower * weight / total_weight if total_weight else 0,
                        None
                        if upper is None or not usage_complete
                        else upper * weight / total_weight,
                    ]
                    for arm, weight in weights.items()
                }
                unallocated = (
                    [lower, upper]
                    if mode == "none"
                    else [lower, None]
                    if not usage_complete
                    else [0, 0]
                )
                output[mode][kind][metric] = {
                    "source_bounds": [lower, upper],
                    "shares": shares,
                    "unallocated_bounds": unallocated,
                    "allocated_bounds": [
                        sum(bounds[0] for bounds in shares.values()),
                        None
                        if upper is None or not usage_complete
                        else sum(bounds[1] for bounds in shares.values()),
                    ],
                    "conserved": usage_complete
                    and (
                        sum(bounds[0] for bounds in shares.values())
                        + (lower if mode == "none" else 0)
                        == lower
                        and (
                            upper is None
                            or sum(bounds[1] for bounds in shares.values())
                            + (upper if mode == "none" else 0)
                            == upper
                        )
                    ),
                }
    return output, complete


def _join_tasks(plan, tasks):
    groups = defaultdict(list)
    overhead_rows = defaultdict(list)
    overhead_index = _overhead_index(plan)
    metadata = {}
    for run in plan.get("runs", []):
        key = run["pair_id"], run["arm"]
        if key in metadata:
            raise ValueError("duplicate_screen_observation")
        metadata[key] = run
    attempts = _unique(
        (
            observed_attempt(r)
            for r in tasks
            if not r.get("preview") and (r.get("pair_id") or r.get("system_id") in overhead_index)
        ),
        ("system_id", "attempt"),
    )
    check_distinct_allocations(attempts)
    for row in attempts:
        if row["system_id"] in overhead_index:
            if row.get("pair_id"):
                raise ValueError("paired_overhead_cannot_include_arm_attempt")
            overhead_rows[row["system_id"]].append(row)
        else:
            if row.get("cost_only"):
                raise ValueError("cost_only_attempt_cannot_supply_paired_outcome")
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
                    for k in (*MATCH, *_OPTIONAL_MATCH, "hardware", "system_id", "rotation_group")
                )
                or (row is not last and _active(row))
            ):
                raise ValueError("unmatched_or_incomplete_attempt_history")
        screen = metadata.pop(key, {})
        if any(k in last and last[k] != v for k, v in screen.items()):
            raise ValueError("conflicting_screen_and_task")
        accepted, evidence = _outcome_for_attempts(group)
        result = {
            **screen,
            **last,
            "accepted": accepted,
            "acceptance_attempt": evidence["attempt"] if accepted is True else None,
            "result_id": evidence.get("result_id") if accepted is True else None,
            "identity_retained": (
                None
                if evidence.get("acceptance_withdrawn") is True
                else evidence.get("identity_retained")
            ),
            "first_force": group[0].get("first_force"),
            "attempt_count": len(group),
        }
        if accepted is True:
            result.pop("acceptance_withdrawn", None)
            result.pop("withdrawal_source_ref", None)
        accounting_closed = not _active(last)
        for field in _RETRY_COSTS:
            lower_field = field + "_lower"
            if not any(
                row.get(field) is not None or row.get(lower_field) is not None for row in group
            ):
                result.pop(field, None)
                result.pop(lower_field, None)
                continue
            lower, upper = _cost_bounds(group, field, accounting_closed)
            result[field] = upper
            if upper is None:
                result[lower_field] = lower
                if field == "dft_core_hours":
                    result["observed_core_hours"] = lower
            else:
                result.pop(lower_field, None)
        if len({r.get("wall_s_basis") for r in group if r.get("wall_s") is not None}) > 1:
            result["wall_s"] = result["wall_s_lower"] = None
        if any(
            {"execution_started_s", "execution_stopped_s", "execution_skipped"} & row.keys()
            for row in group
        ):
            bounds = execution_wall_time(group, window_complete=plan["closed"])
            result["wall_s_lower"], result["wall_s"] = bounds["busy_union_s_bounds"]
            result["wall_s_basis"] = "observed_execution_union"
        merged.append(result)
    overhead = _summarize_overhead(overhead_rows, overhead_index, plan["closed"])
    return merged + list(metadata.values()), overhead, frozenset(groups)


def _binary_roster_bounds(ids, runs, arm, field, population):
    direct = _outcomes((runs.get((i, "A"), {}).get(field) for i in ids), False)
    alternative = _outcomes((runs.get((i, arm), {}).get(field) for i in ids), False)
    unobserved = population - len(ids)
    yes_difference = alternative["yes"] - direct["yes"]
    return [
        (yes_difference - direct["pending"] - unobserved) / population,
        (yes_difference + alternative["pending"] + unobserved) / population,
    ]


def _receipt_digest(receipt):
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _screen_receipts(runs):
    screens = {}
    for run in runs:
        if "evidence_sha256" not in run:
            continue
        evidence = {key: value for key, value in run.items() if key != "evidence_sha256"}
        if _receipt_digest(evidence) != run["evidence_sha256"]:
            raise ValueError("paired_screen_evidence_hash_mismatch")
        screen = run.get("screen_sha256")
        if screen is None:
            continue
        summary = {
            key: run.get(key)
            for key in (
                "arm",
                "weight_ref",
                "batch_sha256",
                "dft_settings_hash",
                "screening_status",
                "pool_top_k_recall",
                "pool_false_elimination_rate",
                "screening_standard_error",
                "top_k_recall_bounds",
                "false_elimination_bounds",
                "false_elimination_interval",
            )
        }
        if screens.setdefault(screen, summary) != summary:
            raise ValueError("conflicting_paired_screen_summary")
    return screens


def _trial_decision(pairs, metrics, summaries, arm, limits, blockers):
    if not all(key in limits for key in _RELIABILITY_LIMITS):
        blockers.append("missing_reliability_limits")
    if not all(summaries[key]["unique_valid"] for key in ("A", arm)):
        blockers.append("missing_identified_valid_results")
    if any(
        metrics[key]["pairs"] != len(pairs) or metrics[key]["parent_mean_t95"] is None
        for key in _DECISION_METRICS
    ):
        blockers.append("incomplete_metrics_or_parent_interval")
    if blockers:
        return "insufficient_evidence", blockers

    if (
        any(
            b["top_k_recall"] < max(a["top_k_recall"], limits["min_recall"])
            or b["false_elimination_rate"]
            > min(a["false_elimination_rate"], limits["max_false_elimination"])
            for a, b in pairs
        )
        or metrics["accepted"]["parent_mean_t95"][0] < -limits["max_acceptance_loss"]
        or metrics["identity_retained"]["parent_mean_t95"][0] < -limits["max_identity_loss"]
    ):
        return "retain_direct_control", ["reliability_limit_exceeded"]
    direct_cost = summaries["A"]["dft_core_hours_per_unique_valid"]
    arm_cost = summaries[arm]["dft_core_hours_per_unique_valid"]
    if arm_cost is None or direct_cost is None:
        return "insufficient_evidence", ["cost_per_valid_result_unresolved"]
    if arm_cost >= direct_cost:
        return "retain_direct_control", ["cost_per_valid_result_not_lower"]
    if metrics["dft_core_hours"]["parent_mean_t95"][1] >= 0:
        return "insufficient_evidence", ["dft_cost_interval_includes_no_reduction"]
    decision = "prioritize_height_test" if arm == "B" else "prioritize_preoptimization_test"
    return decision, []


def evaluate_pairs(plan, tasks=()):
    if "paired" in plan:
        exported = plan["paired"]
        digest = _receipt_digest(exported)
        if digest != plan["paired_sha256"]:
            raise ValueError("paired_export_hash_mismatch")
        plan = {
            **exported,
            **{
                k: plan[k]
                for k in (
                    "from_tasks",
                    "limits",
                    "closed",
                    "overhead_system_ids",
                    "overhead_allocation",
                )
                if k in plan
            },
        }
    screening = _screen_receipts(plan.get("runs", []))
    overhead = {}
    overhead_sensitivity = {}
    overhead_allocation_complete = True
    joined = frozenset()
    if plan.get("from_tasks"):
        plan = dict(plan, closed=plan.get("closed") is True)
        plan["runs"], overhead, joined = _join_tasks(plan, tasks)
        overhead_sensitivity, overhead_allocation_complete = _overhead_sensitivity(overhead, plan)
    elif "overhead_system_ids" in plan:
        _overhead_index(plan)
    limits = plan.get("limits", {})
    if any(not 0 <= v <= 1 for v in limits.values()):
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
    dimensions = plan.get("stratify_by", _BASE_STRATA)
    if (
        not isinstance(dimensions, (list, tuple))
        or not dimensions
        or any(not isinstance(dimension, str) for dimension in dimensions)
        or len(set(dimensions)) != len(dimensions)
        or set(dimensions) - set(PAIR_STRATA)
    ):
        raise ValueError("invalid_pair_stratification")
    # Every draw stratum must nest inside each reported population.
    dimensions = tuple(dict.fromkeys((*dimensions, *_BASE_STRATA)))
    stratum_by_pair = {}
    for row in plan["origins"]:
        if not all(row.get(k) for k in (*MATCH, "pair_id")):
            raise ValueError("incomplete_matching_fields")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in dimensions):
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
        stratum = tuple(row[key] for key in dimensions)
        stratum_by_pair[row["pair_id"]] = stratum
        strata[stratum].append(row["pair_id"])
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
    profiles = {}
    for raw in plan.get("runs", []):
        pid, arm = raw["pair_id"], raw["arm"]
        joined_attempt = (pid, arm) in joined
        run = raw if joined_attempt else observed_attempt(raw)
        if arm not in ("A", "B", "C") or pid not in selected or (pid, arm) in runs:
            raise ValueError("unknown_or_duplicate_pair_arm")
        origin = selected[pid]
        if (
            plan.get("from_tasks")
            and not joined_attempt
            and any(
                run.get(key) is not None
                for key in (
                    "state",
                    "accepted",
                    "result_id",
                    "job_id",
                    "scheduler_receipt",
                    *_RETRY_COSTS,
                )
            )
        ):
            raise ValueError("unbound_paired_task_evidence")
        if any(run.get(k) != origin[k] for k in MATCH) or run.get(
            "rotation_group", origin.get("rotation_group")
        ) != origin.get("rotation_group"):
            raise ValueError("unmatched_pair")
        if run.get("state") or run.get("dft_core_hours") is not None:
            for field, reason in (
                ("hardware", "unmatched_hardware"),
                ("dft_resource_profile", "unmatched_dft_resource_profile"),
                ("clean_reference_sha256", "unmatched_clean_reference"),
            ):
                value = run.get(field)
                if profiles.setdefault((pid, field), origin.get(field, value)) != value:
                    raise ValueError(reason)
        state = str(run.get("state") or "").strip().upper()
        if not joined_attempt and state in OPEN_STATES and run.get("accepted") is not None:
            raise ValueError("unresolved_pair_outcome")
        if not joined_attempt and run.get("accepted") is True and state in FAILED_STATES:
            raise ValueError("failed_pair_outcome")
        for field in _BINARY_METRICS:
            if run.get(field) is not None and type(run[field]) is not bool:
                raise ValueError("expected_boolean_outcome")
        for field in ("top_k_recall", "false_elimination_rate"):
            if run.get(field) is not None and not 0 <= run[field] <= 1:
                raise ValueError("invalid_screening_fraction")
        if not joined_attempt and (state or run.get("acceptance_withdrawn")):
            run["accepted"] = _decision(run)
            if _active(run):
                for field in _RESOURCE_METRICS:
                    if run.get(field) is not None:
                        lower, _ = _cost_bounds([run], field, False)
                        run[field + "_lower"] = lower
                        run[field] = None
                        if field == "dft_core_hours":
                            run["observed_core_hours"] = lower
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
        group_sample = (
            {key: sample[key] for key in sorted({stratum_by_pair[i] for i in ids})}
            if sample
            else {}
        )
        population = sum(total for total, _ in group_sample.values()) if sample else len(ids)
        summaries = {
            arm: _arm_summary([runs.get((i, arm), {}) for i in ids], plan.get("closed", True))
            for arm in "ABC"
        }
        for arm in ("B", "C"):
            pairs = [
                (runs[i, "A"], runs[i, arm]) for i in ids if (i, "A") in runs and (i, arm) in runs
            ]
            metrics = {k: _paired_delta(pairs, k, units) for k in METRICS}
            for field in _BINARY_METRICS:
                metrics[field]["roster_bounds"] = _binary_roster_bounds(
                    ids, runs, arm, field, population
                )
            if group_sample:
                for field in METRICS:
                    metrics[field]["finite_roster"] = _sampled_delta(
                        pairs, field, group_sample, dimensions, stratum_by_pair
                    )
            blockers = [
                reason
                for reason, applies in (
                    ("development_split", split != "test"),
                    ("observation_window_open", not plan.get("closed", True)),
                    ("partial_sampled_roster", population != len(ids)),
                    (
                        "unallocated_workflow_overhead",
                        bool(overhead) and not overhead_allocation_complete,
                    ),
                    ("missing_arm_runs", len(pairs) != len(ids)),
                    (
                        "mixed_dft_cost_basis",
                        len(
                            {
                                (
                                    a["dft_settings_hash"],
                                    a["environment"],
                                    a.get("hardware"),
                                    a.get("dft_resource_profile"),
                                )
                                for a, _ in pairs
                            }
                        )
                        > 1,
                    ),
                    (
                        "missing_hardware_receipts",
                        plan.get("from_tasks")
                        and any(not (a.get("hardware") and b.get("hardware")) for a, b in pairs),
                    ),
                )
                if applies
            ]
            decision, reasons = _trial_decision(pairs, metrics, summaries, arm, limits, blockers)
            comparisons.append(
                dict(
                    split=split,
                    metal=metal,
                    facet=facet,
                    adsorbate=ads,
                    arm=arm,
                    expected=len(ids),
                    population=population,
                    arm_summary={key: summaries[key] for key in ("A", arm)},
                    metrics=metrics,
                    decision=decision,
                    decision_reasons=reasons,
                )
            )
    return {
        "version": "paired-dft.v2",
        "comparison_basis": "observational_matched_pairs",
        "causal_savings": None,
        "closed": plan.get("closed", True),
        "units": dict(
            first_force="eV/angstrom",
            wall_s="s",
            dft_core_hours="CPU h",
            mlip_cpu_hours="CPU h",
            gpu_hours="GPU h",
            model_load_s="s",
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
        **({"overhead": overhead} if overhead else {}),
        **({"overhead_sensitivity": overhead_sensitivity} if overhead_sensitivity else {}),
        **({"overhead_allocation_complete": overhead_allocation_complete} if overhead else {}),
        **({"screening": screening} if screening else {}),
        "missing": [[i, k] for i in selected for k in "ABC" if (i, k) not in runs],
        "interval_assumption": (
            "independent parent means, merging parents linked by geometry or rotation group; "
            "Student t, descriptive for small groups"
        ),
        "execution_performed": False,
    }
