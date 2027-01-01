"""A=direct DFT, B=height search, C=MLIP relax. No execution side effects."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from math import fsum, isclose, isfinite, sqrt
from random import Random
from statistics import mean, variance

from chem_compute_core.energy_evidence import same_evidence_value
from chem_compute_core.runtime_support import JsonDict

from .historical_cost import parameter_intervention, recoveries
from .result_cost import (
    _OPEN_ACCOUNTING_STATES,
    FAILED_STATES,
    OPEN_STATES,
    _cost_bounds,
    _cost_lower_bound,
    _decision,
    _is_preview,
    _labels,
    _number,
    _outcomes,
    _state_label,
    _stats,
    _text,
    _unique,
    _validate_outcome,
    check_distinct_allocations,
    execution_wall_time,
    observed_attempt,
    reused_allocation_costs,
    scientific_attempt_decisions,
    scientific_delivery_wall_time,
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
_OBSERVATIONS = (
    "first_force",
    "scf_iterations",
    "ionic_steps",
    "wall_s",
    "human_interventions",
    "human_s",
)
METRICS = (
    *_OBSERVATIONS,
    "dft_core_hours",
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
    "human_s",
)
_TASK_COST_FIELDS = (*_RETRY_COSTS, *(key + "_lower" for key in _RETRY_COSTS), "observed_core_hours")
_BINARY_METRICS = ("accepted", "identity_retained")
_OPTIONAL_MATCH = ("clean_reference_sha256", "dft_resource_profile", "source_sha256")
_DECISION_METRICS = (*_BINARY_METRICS, "dft_core_hours")
_SCREEN_METRICS = ("top_k_recall", "false_elimination_rate")
_TIMING_FIELDS = frozenset(
    ("execution_started_s", "execution_stopped_s", "execution_skipped", "prepared_s", "accepted_s")
)
_TASK_EVIDENCE = (
    "state", "scheduler_state", "accepted", "result_id", "job_id", "scheduler_receipt",
    "identity_retained", "first_force", "incar_changes", "lineage", "recovery_report",
    "execution_performed", "cost_only", "allocated_cpus", "allocated_gpus",
    *_TIMING_FIELDS, *_TASK_COST_FIELDS,
)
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


# Preserve literal identifiers (including Na). Reject hidden group suffixes
# consistently with the ML exporter without importing an engine package.
_INVISIBLE_MARKS = re.compile("[\u034f\u180b-\u180f\ufe00-\ufe0f\U000e0100-\U000e01ef]")


def _identity_label(value: object) -> bool:
    return (
        isinstance(value, str) and bool(value) and value == value.strip() and value.isprintable()
        and (value.isascii() or _INVISIBLE_MARKS.search(value) is None)
    )


def _group_id(value: object) -> bool:
    return isinstance(value, str) and _identity_label(value) and value.casefold() not in {
        "?", "unknown", "n/a", "none", "nan", "null", "<na>"
    }


def _paired_preview(raw: JsonDict) -> bool:
    record = raw.get("task_record")
    return _is_preview(raw) or (isinstance(record, dict) and _is_preview(record))


def _paired_attempt(raw: JsonDict) -> JsonDict:
    """A screen may add screening evidence, never supply a missing DFT identity."""
    bound = dict(raw)
    if "task_record" in raw:
        task = raw["task_record"]
        if not isinstance(task, dict):
            raise ValueError("invalid_task_record")
        for field in (
            *MATCH, *_OPTIONAL_MATCH, "hardware", "rotation_group", "pair_id", "arm",
            "lineage", "recovery_report", "incar_changes", "cost_only",
            "execution_skipped", "execution_performed", "scheduler_state",
            "acceptance_withdrawn", "withdrawal_source_ref", "intervention_events",
            *_TASK_COST_FIELDS, *_SCREEN_METRICS, "allocated_cpus", "allocated_gpus",
        ):
            if field in task:
                if field in bound and not same_evidence_value(task[field], bound[field]):
                    raise ValueError("unmatched_pair")
                bound[field] = task[field]
    # Bind nested evidence before the common parser validates costs and events.
    row: JsonDict = observed_attempt(bound)
    if row.get("pair_id") is not None:
        _labels(row, ("execution_skipped", "execution_performed"))
        if row.get("cost_only"):
            raise ValueError("cost_only_attempt_cannot_supply_paired_outcome")
        if row.get("accepted") is True and (
            row.get("execution_skipped") is True
            or row.get("execution_performed") is False
            or _state_label(row.get("state")) in {"NOT_RUN", "SKIPPED"}
        ):
            raise ValueError("unexecuted_pair_outcome")
    for field in _OBSERVATIONS:
        value = row.get(field)
        if value is not None and (
            not _number(value) or value < 0 or (
                field in {"human_interventions", "ionic_steps", "scf_iterations"}
                and value % 1
            )
        ):
            raise ValueError(f"invalid_cost_or_count: {field}")
    if "wall_s_basis" in row and not _identity_label(row["wall_s_basis"]):
        raise ValueError("invalid_wall_s_basis")
    if row.get("wall_s") is None and "scheduler_receipt" in raw and row.get("elapsed_s") is not None:
        row.update(wall_s=row["elapsed_s"], wall_s_basis="scheduler_elapsed")
    return row


def _attempt_changes(group: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    return [
        dict(change, attempt=row.get("attempt", 1))
        for row in group if (change := parameter_intervention(row)) is not None
    ]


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


def _arm_summary(rows, closed, population, attempt_groups):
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
    minimum = _cost_lower_bound(rows, "dft_core_hours", exact=costs) + (observed["sum"] or 0)
    if not isfinite(minimum):
        raise ValueError("cost_sum_overflow: dft_core_hours")
    results = [r.get("result_id") for r in rows if r.get("accepted") is True]
    unique = len(set(results)) if all(results) else None
    identified = {value for value in results if value}
    unidentified = sum(not value for value in results)
    maximum_unique = len(identified) + unidentified + accepted["pending"] + population - len(rows)
    minimum_unique = max(len(identified), int(bool(results)))
    summary = {
        "acceptance": accepted,
        "screened_out": sum(r.get("state") == "SCREENED_OUT" for r in rows),
        "roster_acceptance_bounds": [
            accepted["yes"] / population,
            (population - accepted["n"] + accepted["yes"] + accepted["pending"]) / population,
        ],
        "identity_retained": identity,
        "unique_valid": unique,
        "roster_unique_valid_bounds": [minimum_unique, maximum_unique],
        "dft_core_hours": costs,
        "dft_core_hours_bounds": [
            minimum,
            minimum if closed and not costs["unknown"] else None,
        ],
        "other_resource_bounds": {
            metric: _cost_bounds(rows, metric, closed) for metric in _RESOURCE_METRICS[1:]
        },
        "dft_core_hours_per_unique_valid": costs["sum"] / unique
        if closed and unique and not accepted["pending"] and not costs["unknown"] and costs["sum"] is not None
        else None,
    }
    if costs["n"] or minimum:
        summary["roster_dft_core_hours_per_valid_bounds"] = _per_valid_bounds(
            [
                minimum,
                summary["dft_core_hours_bounds"][1] if population == len(rows) else None,
            ],
            summary["roster_unique_valid_bounds"],
        )
    attempts = [row for group in attempt_groups for row in group]
    summary["attempt_states"] = dict(Counter(
        _state_label(row.get("scheduler_state") or row.get("state")) or "UNKNOWN"
        for row in attempts
    ))
    observations = {field: _stats(rows, field) for field in _OBSERVATIONS}
    wall_bases = {
        row.get("wall_s_basis", "declared") for row in rows if row.get("wall_s") is not None
    }
    if len(wall_bases) > 1:
        observations["wall_s"]["mean"] = None
        observations["wall_s"]["sum"] = None
    summary["wall_s_bases"] = sorted(wall_bases)
    summary["observations"] = observations
    summary["human_seconds_bounds"] = _cost_bounds(rows, "human_s", closed and population == len(rows))
    summary["parameter_interventions"] = dict(Counter(
        change["kind"] for row in rows for change in row.get("parameter_interventions", ())
    ))
    if any(_TIMING_FIELDS & row.keys() for row in attempts):
        covered = closed and len(attempt_groups) == population
        summary["execution_wall_time"] = execution_wall_time(
            attempts, window_complete=covered and not any(map(_active, attempts))
        )
        summary["delivery_wall_time"] = scientific_delivery_wall_time(
            attempt_groups, population=population, window_complete=covered
        )
    return summary


def _per_valid_bounds(cost_bounds, result_bounds):
    minimum_cost, maximum_cost = cost_bounds
    minimum_results, maximum_results = result_bounds
    if not maximum_results:
        return [None, None]
    return [
        minimum_cost / maximum_results,
        maximum_cost / max(1, minimum_results) if maximum_cost is not None else None,
    ]


def _difference_bounds(direct, alternative):
    return [
        alternative[0] - direct[1]
        if alternative[0] is not None and direct[1] is not None
        else None,
        alternative[1] - direct[0]
        if alternative[1] is not None and direct[0] is not None
        else None,
    ]


def _active(row: Mapping[str, object]) -> bool:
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
            or not all(map(_text, ids))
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
    if not isinstance(allocation, dict) or set(allocation) - set(overhead):
        raise ValueError("invalid_paired_overhead_allocation")
    if not overhead:
        return {}, True
    modes = ("none", "equal", "usage")
    output = {mode: {} for mode in modes}
    complete = True
    for kind, entry in overhead.items():
        beneficiaries = ("A", "B", "C") if kind == "shared" else (kind,)
        spec = allocation.get(kind, {})
        if not isinstance(spec, dict) or not isinstance(usage := spec.get("usage", {}), dict):
            raise ValueError("invalid_paired_overhead_usage")
        if set(usage) - set(beneficiaries) or any(
            type(value) not in (int, float) or not 0 < value < float("inf")
            for value in usage.values()
        ):
            raise ValueError("invalid_paired_overhead_usage")
        usage_complete = set(usage) == set(beneficiaries)
        # Scaling first avoids overflow in the denominator for large finite weights.
        scale = max(usage.values(), default=1)
        weights = {arm: weight / scale for arm, weight in usage.items()}
        total_weight = fsum(weights.values())
        fractions = {
            "none": {},
            "equal": dict.fromkeys(beneficiaries, 1 / len(beneficiaries)),
            "usage": {arm: weight / total_weight for arm, weight in weights.items()}
            if usage_complete
            else dict.fromkeys(usage),
        }
        for mode, shares in fractions.items():
            output[mode][kind] = {
                metric: _allocate_bounds(bounds, mode, shares, usage_complete)
                for metric, bounds in entry["cost_bounds"].items()
            }
        complete &= all(entry["conserved"] for entry in output["usage"][kind].values())
    return output, complete


def _allocate_bounds(bounds, mode, fractions, usage_complete):
    if mode == "none":
        return dict(
            source_bounds=bounds,
            shares={},
            unallocated_bounds=bounds,
            allocated_bounds=[0, 0],
            conserved=True,
        )
    if mode == "usage" and not usage_complete:
        return dict(
            source_bounds=bounds,
            shares={arm: [0, None] for arm in fractions},
            unallocated_bounds=[bounds[0], None],
            allocated_bounds=[0, None],
            conserved=False,
        )
    shares = {arm: [None, None] for arm in fractions}
    largest = max(fractions, key=fractions.get)
    for i, end in enumerate(bounds):
        if end is None:
            continue
        for arm, fraction in fractions.items():
            shares[arm][i] = end * fraction
        total = sum(share[i] for share in shares.values())
        if not isclose(total, end):
            shares[largest][i] = max(
                0, end - sum(share[i] for arm, share in shares.items() if arm != largest)
            )
    allocated = [
        sum(share[i] for share in shares.values()) if end is not None else None
        for i, end in enumerate(bounds)
    ]
    if any(total is not None and not isfinite(total) for total in allocated):
        raise ValueError("paired_overhead_allocation_overflow")
    return dict(
        source_bounds=bounds,
        shares=shares,
        unallocated_bounds=[0, 0],
        allocated_bounds=allocated,
        conserved=all(end is None or isclose(allocated[i], end) for i, end in enumerate(bounds)),
    )


def _dft_cost_sensitivity(sensitivity, summaries, arm, full_scope, population):
    """Apply campaign shares only where the comparison covers their beneficiary roster."""
    result = {}
    for mode, by_group in sensitivity.items():
        result[mode] = {}
        for key in ("A", arm):
            lower, upper = summaries[key]["dft_core_hours_bounds"]
            exact_per_valid = summaries[key]["dft_core_hours_per_unique_valid"]
            for kind in ("shared", key):
                if kind not in by_group:
                    continue
                ledger = by_group[kind]["dft_core_hours"]
                share = ledger["shares"].get(key)
                if share is None:
                    share = [0, 0] if ledger["conserved"] else [0, None]
                if full_scope:
                    lower += share[0]
                if upper is not None:
                    upper = upper + share[1] if share[1] is not None else None
            if not isfinite(lower) or (upper is not None and not isfinite(upper)):
                raise ValueError("paired_dft_cost_sum_overflow")
            result[mode][key] = dict(
                dft_core_hours_bounds=[lower, upper],
                roster_dft_core_hours_per_valid_bounds=_per_valid_bounds(
                    [lower, upper if summaries[key]["acceptance"]["n"] == population else None],
                    summaries[key]["roster_unique_valid_bounds"],
                ),
                dft_core_hours_per_unique_valid=(
                    upper / summaries[key]["unique_valid"]
                    if exact_per_valid is not None and upper is not None and lower == upper
                    else None
                ),
            )
    return result


def _workflow_differences(summaries, sensitivity, arm):
    direct, alternative = summaries["A"], summaries[arm]
    differences = {
        metric: _difference_bounds(direct[metric], alternative[metric])
        for metric in ("dft_core_hours_bounds", "roster_dft_core_hours_per_valid_bounds")
        if metric in direct and metric in alternative
    }
    for field, bounds in (
        ("execution_wall_time", "busy_union_s_bounds"),
        ("delivery_wall_time", "cohort_makespan_s_bounds"),
    ):
        if field in direct and field in alternative:
            differences[bounds] = _difference_bounds(
                direct[field][bounds], alternative[field][bounds]
            )
    if sensitivity:
        differences["allocation_modes"] = {
            mode: {
                metric: _difference_bounds(costs["A"][metric], costs[arm][metric])
                for metric in ("dft_core_hours_bounds", "roster_dft_core_hours_per_valid_bounds")
            }
            for mode, costs in sensitivity.items()
        }
    return differences


def _join_tasks(plan, tasks):
    groups = defaultdict(list)
    overhead_rows = defaultdict(list)
    overhead_index = _overhead_index(plan)
    metadata = {}
    for run in plan.get("runs", []):
        _validate_outcome(run)
        key = run["pair_id"], run["arm"]
        if key in metadata:
            raise ValueError("duplicate_screen_observation")
        metadata[key] = run
    attempts = _unique(
        (
            _paired_attempt(r)
            for r in tasks
            if not _paired_preview(r) and (r.get("pair_id") is not None or r.get("system_id") in overhead_index)
        ),
        ("system_id", "attempt"),
    )
    check_distinct_allocations(attempts)
    if any(row.get("lineage") is not None for row in attempts):
        recoveries(attempts)
    for row in attempts:
        _screened_out_attempt(row)
        if row["system_id"] in overhead_index:
            if row.get("pair_id"):
                raise ValueError("paired_overhead_cannot_include_arm_attempt")
            overhead_rows[row["system_id"]].append(row)
        else:
            groups[row["pair_id"], row["arm"]].append(row)
    merged = []
    for key, group in groups.items():
        group.sort(key=lambda t: t["attempt"])
        last = group[-1]
        for i, row in enumerate(group, 1):
            if (
                row["attempt"] != i
                or (row.get("state") == "SCREENED_OUT" and len(group) != 1)
                or any(
                    row.get(k) != last.get(k)
                    for k in (*MATCH, *_OPTIONAL_MATCH, "hardware", "system_id", "rotation_group")
                )
                or (row is not last and _active(row))
            ):
                raise ValueError("unmatched_or_incomplete_attempt_history")
        screen = metadata.pop(key, {})
        if not all(_text(last.get(field)) for field in MATCH):
            raise ValueError("incomplete_matching_fields")
        if screen.get("observed_core_hours") is not None:
            observed = screen["observed_core_hours"]
            if not _number(observed) or observed != last.get("dft_core_hours_lower"):
                raise ValueError("unbound_paired_task_evidence")
            screen = {k: v for k, v in screen.items() if k != "observed_core_hours"}
        # Screening metadata cannot supply missing DFT evidence.
        if screen and any(
            screen.get(k) is not None and last.get(k) is None
            for k in ("hardware", *_OPTIONAL_MATCH, *_TASK_EVIDENCE)
        ):
            raise ValueError("unbound_paired_task_evidence")
        accepted, evidence = _outcome_for_attempts(group)
        # Failed follow-ups still cost time, but cannot rewrite the accepted result's screen.
        endpoint = dict(last)
        if accepted is True and evidence is not last:
            for field in _SCREEN_METRICS:
                endpoint.pop(field, None)
                if field in evidence:
                    endpoint[field] = evidence[field]
        if screen and any(
            k in endpoint and not same_evidence_value(endpoint[k], v) for k, v in screen.items()
        ):
            raise ValueError("conflicting_screen_and_task")
        result = {
            **screen,
            **endpoint,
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
            "parameter_interventions": _attempt_changes(group),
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
        merged.append(result)
    overhead = _summarize_overhead(overhead_rows, overhead_index, plan["closed"])
    return merged + list(metadata.values()), overhead, groups, reused_allocation_costs(attempts)


def _screened_out_attempt(row):
    """Bind an explicit branch disposition, without inferring it from a missing job."""
    if str(row.get("state") or "").strip().upper() != "SCREENED_OUT":
        return
    source = row.get("screening_source_ref")
    if (
        row.get("arm") not in {"B", "C"}
        or row.get("execution_skipped") is not True
        or row.get("execution_performed") is True
        or not isinstance(source, str)
        or not source.strip()
        or type(row.get("dft_core_hours")) not in (int, float)
        or row["dft_core_hours"] != 0
        or row.get("dft_core_hours_lower") not in (None, 0)
        or row.get("accepted") is not False
        or row.get("submitted") is True
        or row.get("scheduler_accepted") is True
        or any(
            row.get(key) is not None
            for key in (
                "job_id",
                "scheduler_state",
                "accepted_s",
                "result_id",
            )
        )
    ):
        raise ValueError("invalid_paired_screened_out_receipt")
    row["state"] = "SCREENED_OUT"


def _binary_roster_bounds(ids, runs, arm, field, parent_by_pair, parent_sizes, population):
    # Begin with every member unresolved, including the unsampled members.
    # An observed outcome fixes one side of that arm's [0, 1] interval.
    adjustments = defaultdict(lambda: [0, 0])
    for pid in ids:
        direct = runs.get((pid, "A"), {}).get(field)
        alternative = runs.get((pid, arm), {}).get(field)
        bounds = adjustments[parent_by_pair[pid]]
        bounds[0] += (direct is False) + (alternative is True)
        bounds[1] += (direct is True) + (alternative is False)
    return {
        "roster_bounds": [
            (sum(bounds[0] for bounds in adjustments.values()) - population) / population,
            (population - sum(bounds[1] for bounds in adjustments.values())) / population,
        ],
        "parent_roster_bounds": [
            fsum(bounds[0] / parent_sizes[parent] for parent, bounds in adjustments.items())
            / len(parent_sizes)
            - 1,
            1
            - fsum(bounds[1] / parent_sizes[parent] for parent, bounds in adjustments.items())
            / len(parent_sizes),
        ],
        "roster_parents": len(parent_sizes),
    }


def _receipt_digest(receipt: object) -> str:
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _finite_pool_bounds(summary):
    bounds = {}
    for metric, field in (
        ("top_k_recall", "top_k_recall_bounds"),
        ("false_elimination_rate", "false_elimination_bounds"),
    ):
        point = summary["pool_" + metric]
        interval = summary[field]
        if interval is not None and not isinstance(interval, dict):
            raise ValueError("invalid_paired_screen_bounds")
        if interval is not None:
            endpoints = [interval.get("lower"), interval.get("upper")]
        elif point is not None and summary["screening_status"] == "census":
            endpoints = [point, point]
        else:
            continue
        lower, upper = endpoints
        if not _number(lower) or not _number(upper) or not 0 <= lower <= upper <= 1:
            raise ValueError("invalid_paired_screen_bounds")
        if point is not None and (not _number(point) or not lower <= point <= upper):
            raise ValueError("invalid_paired_screen_bounds")
        bounds[metric] = endpoints
    return bounds


def _screen_receipts(runs):
    screens = {}
    members = defaultdict(set)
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
        if not same_evidence_value(screens.setdefault(screen, summary), summary):
            raise ValueError("conflicting_paired_screen_summary")
        members[screen].add(run["pair_id"])
    for summary in screens.values():
        summary["finite_pool_bounds"] = _finite_pool_bounds(summary)
    return screens, members


def _screening_contrasts(screens, members):
    """Marginal worst-case differences on identical observed screening rosters."""
    by_roster = defaultdict(list)
    for digest, summary in screens.items():
        if not summary["batch_sha256"] or not summary["dft_settings_hash"]:
            continue
        key = summary["batch_sha256"], summary["dft_settings_hash"], frozenset(members[digest])
        by_roster[key].append((digest, summary))
    contrasts = []
    for (_, _, roster), entries in by_roster.items():
        for i, (direct_id, direct) in enumerate(entries):
            for alternative_id, alternative in entries[i + 1 :]:
                if direct["arm"] == alternative["arm"]:
                    continue
                left_id, right_id = direct_id, alternative_id
                left, right = direct, alternative
                if left["arm"] > right["arm"]:
                    left_id, right_id, left, right = right_id, left_id, right, left
                a, b = left["finite_pool_bounds"], right["finite_pool_bounds"]
                bounds = {
                    metric: [b[metric][0] - a[metric][1], b[metric][1] - a[metric][0]]
                    for metric in sorted(a.keys() & b.keys())
                }
                if bounds:
                    contrasts.append(
                        dict(
                            arms=[left["arm"], right["arm"]],
                            screen_sha256=[left_id, right_id],
                            pairs=len(roster),
                            difference_bounds=bounds,
                            basis="same_batch_roster_marginal_bounds",
                        )
                    )
    return contrasts


def _screening_decision_evidence(pairs, screens, members, limits):
    if not screens:
        if any(alternative.get("screen_sha256") is not None for _, alternative in pairs):
            return True, ["screening_pool_scope_unresolved"]
        return False, []
    by_screen = defaultdict(set)
    for _, alternative in pairs:
        screen = alternative.get("screen_sha256")
        if screen is not None and screens.get(screen, {}).get("arm") != alternative["arm"]:
            return True, ["screening_pool_scope_unresolved"]
        by_screen[screen].add(alternative["pair_id"])
    observed = set(by_screen) - {None}
    if not observed:
        return False, []
    if None in by_screen or any(by_screen[screen] != members.get(screen) for screen in observed):
        return True, ["screening_pool_scope_unresolved"]
    if not all(key in limits for key in _RELIABILITY_LIMITS):
        return True, []
    for screen in observed:
        bounds = screens.get(screen, {}).get("finite_pool_bounds", {})
        recall = bounds.get("top_k_recall")
        eliminated = bounds.get("false_elimination_rate")
        if (
            recall is None
            or eliminated is None
            or recall[0] < limits["min_recall"]
            or eliminated[1] > limits["max_false_elimination"]
        ):
            return True, ["screening_pool_limits_unresolved_or_exceeded"]
    return True, []


def _comparison_groups(roster, selected, parent_unit):
    def scopes(row):
        split, metal, facet, adsorbate = (row[k] for k in ("split", *_BASE_STRATA))
        yield split, metal, facet, adsorbate
        yield split, None, None, None
        if len(metal_strata[metal]) > 1:
            yield split, metal, None, None

    metal_strata = defaultdict(set)
    for row in roster.values():
        metal_strata[row["metal"]].add((row["facet"], row["adsorbate"]))
    parent_by_pair = {pid: parent_unit(row["parent_id"]) for pid, row in roster.items()}
    groups = defaultdict(list)
    parent_sizes = defaultdict(Counter)
    for pid, row in roster.items():
        for scope in scopes(row):
            parent_sizes[scope][parent_by_pair[pid]] += 1
    for pid, row in selected.items():
        for scope in scopes(row):
            groups[scope].append(pid)
    return groups, parent_by_pair, parent_sizes


def _trial_decision(pairs, metrics, summaries, costs, arm, limits, blockers, pool_evidence):
    if not all(key in limits for key in _RELIABILITY_LIMITS):
        blockers.append("missing_reliability_limits")
    if not all(summaries[key]["unique_valid"] for key in ("A", arm)):
        blockers.append("missing_identified_valid_results")
    tested_metrics = _DECISION_METRICS if pool_evidence else (*_DECISION_METRICS, *_SCREEN_METRICS)
    if any(
        metrics[key]["pairs"] != len(pairs) or metrics[key]["parent_mean_t95"] is None
        for key in tested_metrics
    ):
        blockers.append("incomplete_metrics_or_parent_interval")
    if blockers:
        return "insufficient_evidence", blockers

    if (
        (
            not pool_evidence
            and any(
                b["top_k_recall"] < max(a["top_k_recall"], limits["min_recall"])
                or b["false_elimination_rate"]
                > min(a["false_elimination_rate"], limits["max_false_elimination"])
                for a, b in pairs
            )
        )
        or metrics["accepted"]["parent_mean_t95"][0] < -limits["max_acceptance_loss"]
        or metrics["identity_retained"]["parent_mean_t95"][0] < -limits["max_identity_loss"]
    ):
        return "retain_direct_control", ["reliability_limit_exceeded"]
    direct_cost = costs["A"]["dft_core_hours_per_unique_valid"]
    arm_cost = costs[arm]["dft_core_hours_per_unique_valid"]
    if arm_cost is None or direct_cost is None:
        return "insufficient_evidence", ["cost_per_valid_result_unresolved"]
    if arm_cost >= direct_cost:
        return "retain_direct_control", ["cost_per_valid_result_not_lower"]
    if metrics["dft_core_hours"]["parent_mean_t95"][1] >= 0:
        return "insufficient_evidence", ["dft_cost_interval_includes_no_reduction"]
    decision = "prioritize_height_test" if arm == "B" else "prioritize_preoptimization_test"
    return decision, []


def evaluate_pairs(plan: JsonDict, tasks: Sequence[JsonDict] = ()) -> JsonDict:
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
    if any(type(plan.get(key, False)) is not bool for key in ("closed", "from_tasks")):
        raise ValueError("invalid_paired_window")
    plan = dict(plan, runs=[row for row in plan.get("runs", []) if not _paired_preview(row)])
    screening, screen_members = _screen_receipts(plan["runs"])
    overhead = {}
    overhead_sensitivity = {}
    overhead_allocation_complete = True
    joined = {}
    allocation_reuse = []
    if plan.get("from_tasks"):
        plan = dict(plan, closed=plan.get("closed") is True)
        plan["runs"], overhead, joined, allocation_reuse = _join_tasks(plan, tasks)
        overhead_sensitivity, overhead_allocation_complete = _overhead_sensitivity(overhead, plan)
    elif "overhead_system_ids" in plan or "overhead_allocation" in plan:
        _overhead_index(plan)
        if "overhead_allocation" in plan:
            raise ValueError("paired_overhead_requires_from_tasks")
    limits = plan.get("limits", {})
    if any(not _number(v) or not 0 <= v <= 1 for v in limits.values()):
        raise ValueError("invalid_reliability_limits")
    metals = plan["holdout_metals"]
    if not isinstance(metals, (list, tuple)) or not all(map(_group_id, metals)):
        raise ValueError("invalid_holdout_metals")
    held = set(metals)
    metal_by_group: dict[tuple[str, str], str] = {}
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
        if not all(
            _group_id(row.get(k)) if k in {"pair_id", "parent_id", "metal", "initial_hash"}
            else _identity_label(row.get(k)) for k in (*MATCH, "pair_id")
        ):
            raise ValueError("incomplete_matching_fields")
        if "source_sha256" in row and not re.fullmatch("[a-f0-9]{64}", row["source_sha256"]):
            raise ValueError("invalid_origin_source")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in dimensions):
            raise ValueError("missing_pair_stratum")
        split = "test" if row["metal"] in held else "development"
        geometry = row["initial_hash"]
        if re.fullmatch("[0-9a-fA-F]{64}", geometry):
            geometry = geometry.lower()
        isolation = [("parent", row["parent_id"]), ("geometry", geometry)]
        if "rotation_group" in row:
            rotation = row["rotation_group"]
            if not _group_id(rotation):
                raise ValueError("invalid_rotation_group")
            isolation.append(("rotation_group", rotation))
        for group in isolation:
            if metal_by_group.setdefault(group, row["metal"]) != row["metal"]:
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
    roster = selected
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
        run = raw if joined_attempt else _paired_attempt(raw)
        if arm not in ("A", "B", "C") or pid not in selected or (pid, arm) in runs:
            raise ValueError("unknown_or_duplicate_pair_arm")
        origin = selected[pid]
        if (
            plan.get("from_tasks")
            and not joined_attempt
            and any(run.get(key) is not None for key in _TASK_EVIDENCE)
        ):
            raise ValueError("unbound_paired_task_evidence")
        if any(run.get(k) != origin[k] for k in MATCH) or run.get(
            "rotation_group", origin.get("rotation_group")
        ) != origin.get("rotation_group"):
            raise ValueError("unmatched_pair")
        if ("source_sha256" in run or run.get("state") or run.get("dft_core_hours") is not None) and (
            run.get("source_sha256") != origin.get("source_sha256")
        ):
            raise ValueError("unmatched_pair")
        if not joined_attempt:
            _screened_out_attempt(run)
            run["parameter_interventions"] = _attempt_changes([run])
        group = joined.get((pid, arm), [run])
        if any(
            {"execution_started_s", "execution_stopped_s", "execution_skipped"} & row.keys()
            for row in group
        ):
            bounds = execution_wall_time(
                group, window_complete=plan.get("closed", True) and not _active(run)
            )
            run["wall_s_lower"], run["wall_s"] = bounds["busy_union_s_bounds"]
            run["wall_s_basis"] = "observed_execution_union"
        screened_out = run.get("state") == "SCREENED_OUT"
        if not screened_out and (run.get("state") or run.get("dft_core_hours") is not None):
            for field, reason in (
                ("hardware", "unmatched_hardware"),
                ("dft_resource_profile", "unmatched_dft_resource_profile"),
                ("clean_reference_sha256", "unmatched_clean_reference"),
            ):
                value = run.get(field)
                if profiles.setdefault((pid, field), origin.get(field, value)) != value:
                    raise ValueError(reason)
        state = _state_label(run.get("state"))
        if not joined_attempt and state in OPEN_STATES and run.get("accepted") is not None:
            raise ValueError("unresolved_pair_outcome")
        if not joined_attempt and run.get("accepted") is True and state in FAILED_STATES:
            raise ValueError("failed_pair_outcome")
        for field in _BINARY_METRICS:
            if run.get(field) is not None and type(run[field]) is not bool:
                raise ValueError("expected_boolean_outcome")
        for field in ("top_k_recall", "false_elimination_rate"):
            fraction = run.get(field)
            if fraction is not None and (not _number(fraction) or not 0 <= fraction <= 1):
                raise ValueError("invalid_screening_fraction")
        if not joined_attempt:
            run["accepted"] = _decision(run, default_state="done")
            if run.get("acceptance_withdrawn") is True:
                run["identity_retained"] = None
                run["result_id"] = None
            if _active(run):
                for field in _RETRY_COSTS:
                    if run.get(field) is not None:
                        lower, _ = _cost_bounds([run], field, False)
                        run[field + "_lower"] = lower
                        run[field] = None
                        if field == "dft_core_hours":
                            run["observed_core_hours"] = lower
        runs[pid, arm] = run
    if not plan.get("from_tasks"):
        check_distinct_allocations(runs.values())
    groups, parent_by_pair, parent_sizes = _comparison_groups(roster, selected, parent_unit)
    units = {row["parent_id"]: parent_unit(row["parent_id"]) for row in selected.values()}
    comparisons = []
    full_split_comparisons = {}
    for scope, ids in groups.items():
        split, metal, facet, ads = scope
        # A narrower scope with every selected pair in the split covers the same strata.
        full_split = len(ids) == len(groups[split, None, None, None])
        if full_split and split in full_split_comparisons:
            comparisons.extend(
                dict(item, metal=metal, facet=facet, adsorbate=ads)
                for item in full_split_comparisons[split]
            )
            continue
        start = len(comparisons)
        group_sample = (
            {key: sample[key] for key in sorted({stratum_by_pair[i] for i in ids})}
            if sample
            else {}
        )
        population = sum(total for total, _ in group_sample.values()) if sample else len(ids)
        full_cost_scope = population == len(ids) == len(selected)
        attempts_by_arm = {
            arm: [joined[i, arm] for i in ids if (i, arm) in joined]
            if plan.get("from_tasks")
            else [[runs[i, arm]] for i in ids if (i, arm) in runs]
            for arm in "ABC"
        }
        # A common hardware label cannot hide a different CPU/GPU allocation on a retry.
        resources = {
            arm: {
                field: {
                    row[field] for group in attempts for row in group
                    if row.get(field) is not None and row.get("execution_skipped") is not True
                }
                for field in ("allocated_cpus", "allocated_gpus")
            }
            for arm, attempts in attempts_by_arm.items()
        }
        summaries = {
            arm: _arm_summary(
                [runs.get((i, arm), {}) for i in ids],
                plan.get("closed", True),
                population,
                attempts_by_arm[arm],
            )
            for arm in "ABC"
        }
        for arm in ("B", "C"):
            pairs = [
                (runs[i, "A"], runs[i, arm]) for i in ids if (i, "A") in runs and (i, arm) in runs
            ]
            metrics = {k: _paired_delta(pairs, k, units) for k in METRICS}
            for field in _BINARY_METRICS:
                metrics[field].update(
                    _binary_roster_bounds(
                        ids, runs, arm, field, parent_by_pair, parent_sizes[scope], population
                    )
                )
            if group_sample:
                for field in METRICS:
                    metrics[field]["finite_roster"] = _sampled_delta(
                        pairs, field, group_sample, dimensions, stratum_by_pair
                    )
            cost_sensitivity = _dft_cost_sensitivity(
                overhead_sensitivity, summaries, arm, full_cost_scope, population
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
                        "uncontrolled_parameter_change",
                        any(
                            set(summaries[key]["parameter_interventions"]) - {"unchanged_incar"}
                            for key in ("A", arm)
                        ),
                    ),
                    (
                        "mixed_dft_cost_basis",
                        any(
                            len(values | resources[arm][field]) > 1
                            for field, values in resources["A"].items()
                        )
                        or len(
                            {
                                (
                                    a["dft_settings_hash"],
                                    a["acceptance_rule"],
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
                        "incomplete_matching_fields",
                        any(
                            not _group_id(a[field]) for a, _ in pairs
                            for field in ("dft_settings_hash", "acceptance_rule", "environment")
                        ),
                    ),
                    (
                        "missing_hardware_receipts",
                        any(
                            not _group_id(a.get("hardware"))
                            or (b.get("state") != "SCREENED_OUT" and not _group_id(b.get("hardware")))
                            for a, b in pairs
                        ),
                    ),
                )
                if applies
            ]
            pool_evidence, pool_blockers = _screening_decision_evidence(
                pairs, screening, screen_members, limits
            )
            blockers.extend(pool_blockers)
            decision, reasons = _trial_decision(
                pairs,
                metrics,
                summaries,
                cost_sensitivity.get("usage", summaries),
                arm,
                limits,
                blockers,
                pool_evidence,
            )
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
                    workflow_difference_bounds=_workflow_differences(
                        summaries, cost_sensitivity, arm
                    ),
                    decision=decision,
                    decision_reasons=reasons,
                    **(
                        dict(
                            dft_cost_sensitivity=cost_sensitivity,
                            dft_cost_scope="campaign" if full_cost_scope else "subset",
                        )
                        if cost_sensitivity
                        else {}
                    ),
                )
            )
        if full_split:
            full_split_comparisons[split] = comparisons[start:]
    return {
        "version": "paired-dft.v2",
        "comparison_basis": "observational_matched_pairs",
        "causal_savings": None,
        "decision_scope": "DFT core hours per valid result; trial priority only",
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
            human_s="s",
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
        **(
            {"screening_contrasts": contrasts}
            if (contrasts := _screening_contrasts(screening, screen_members))
            else {}
        ),
        **({"allocation_reuse": allocation_reuse} if allocation_reuse else {}),
        "missing": [[i, k] for i in selected for k in "ABC" if (i, k) not in runs],
        "interval_assumption": (
            "independent parent means, merging parents linked by geometry or rotation group; "
            "Student t, descriptive for small groups"
        ),
        "execution_performed": False,
    }
