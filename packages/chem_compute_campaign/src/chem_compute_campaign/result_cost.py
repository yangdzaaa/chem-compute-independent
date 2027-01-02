"""Observed attempt costs, with explicit open cohorts and independent labels."""

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from fractions import Fraction
from itertools import pairwise
from math import isclose
from statistics import mean
from sys import float_info
from typing import TypedDict, TypeGuard

from chem_compute_core.energy_evidence import (
    energy_evidence_issue,
    energy_source_layers,
    same_evidence_value,
    species_metric_issue,
)

from .free_energy_checks import reaction_identity_issue, reaction_source_layers

DIMENSIONS = (
    "metal",
    "facet",
    "adsorbate",
    "anchor",
    "site",
    "model_version",
    "weights_sha256",
    "generator",
    "dft_settings_hash",
    "environment",
    "hardware",
)
COSTS = (
    "dft_core_hours",
    "mlip_cpu_hours",
    "gpu_hours",
    "queue_s",
    "model_load_s",
    "transfer_s",
    "checksum_s",
    "parse_s",
    "mcp_s",
    "human_s",
    "transfer_bytes",
    "repeated_bytes",
    "transfer_retries",
)
_PROVENANCE_TEXT = (
    "initial_hash",
    "model_version",
    "dft_settings_hash",
    "artifact_hash",
)
ALLOCATION_COSTS = ("dft_core_hours", "mlip_cpu_hours", "gpu_hours")
_REUSE_COSTS = (*COSTS, *(key + "_lower" for key in COSTS), "fee", "queue_count",
                "prepared_s", "accepted_s", "observed_s")
FAILED_STATES = frozenset(
    {
        "FAILED",
        "CANCELLED",
        "CANCELED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
        "BOOT_FAIL",
        "PREEMPTED",
        "DEADLINE",
        "REVOKED",
        "SPECIAL_EXIT",
    }
)
ACTIVE_STATES = frozenset(
    {
        "PENDING",
        "RUNNING",
        "SUBMITTED",
        "QUEUED",
        "CONFIGURING",
        "SUSPENDED",
        "COMPLETING",
        "RESIZING",
        "REQUEUED",
        "REQUEUE_FED",
        "REQUEUE_HOLD",
        "SIGNALING",
        "STAGE_OUT",
        "UNKNOWN",
    }
)
_OPEN_ACCOUNTING_STATES = ACTIVE_STATES | {"SUBMISSION_UNCERTAIN"}
INPUT_ONLY_STATES = frozenset({"DRAFTED", "PLANNED", "PREPARED", "VALIDATED", "STAGED"})
OPEN_STATES = (
    ACTIVE_STATES
    | INPUT_ONLY_STATES
    | {
        "UNCOLLECTED",
        "AWAITING_REVIEW",
        "PARSED",
        "COLLECTED",
        "OBSERVED",
        "SUBMISSION_UNCERTAIN",
    }
)


def _rate(n, d):
    return n / d if n is not None and d else None


def _number(value: object) -> TypeGuard[float]:
    return (type(value) is int or type(value) is float) and -float_info.max <= value <= float_info.max


def _outcomes(values, closed):
    n = yes = no = 0
    for v in values:
        n += 1
        yes += v is True
        no += v is False
    pending = n - yes - no
    return {
        "n": n,
        "yes": yes,
        "pending": pending,
        "known_rate": _rate(yes, yes + no),
        "final_rate": _rate(yes, n) if closed and not pending else None,
        "bounds": [_rate(yes, n), _rate(yes + pending, n)],
    }


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _trace_label(value: object) -> bool:
    # Match the campaign group-ID placeholders without requiring modern digest lengths.
    return isinstance(value, str) and value.isprintable() and value.strip().casefold() not in {
        "", "?", "unknown", "n/a", "none", "nan", "null", "<na>", "(null)",
    }


def _trace_complete(observations: list[dict]) -> bool:
    # Jobs may differ, but every accepted delivery must identify its job and
    # agree on the provenance of the one result being counted.
    first = observations[0]
    if not _trace_label(first["result_id"]) or not all(_trace_label(first.get(k)) for k in _PROVENANCE_TEXT):
        return False
    for row in observations:
        job = row.get("job_id")
        if not ((type(job) is int and job > 0) or _trace_label(job)):
            return False
        if any(row.get(k) != first[k] for k in _PROVENANCE_TEXT):
            return False
    return True


def _labels(row: Mapping[str, object], fields: tuple[str, ...]) -> None:
    for key in fields:
        if row.get(key) is not None and type(row[key]) is not bool:
            raise ValueError(f"expected_boolean_outcome:{key}")


def _measurements(row: Mapping[str, object], fields: tuple[str, ...]) -> None:
    for key in fields:
        value = row.get(key)
        if value is not None and (not _number(value) or value < 0):
            raise ValueError(f"invalid_cost_or_count: {key}")


def _validate_outcome(row: Mapping[str, object]) -> None:
    _labels(row, ("accepted", "acceptance_withdrawn", "identity_retained", "intact_target"))
    if row.get("result_id") is not None and not _text(row["result_id"]):
        raise ValueError("invalid_result_id")
    for field in ("task_id", "target"):
        if row.get(field) is not None and not _text(row[field]):
            raise ValueError(f"invalid_record_identity:{field}")
    job = row.get("job_id")
    if job is not None and not (_text(job) or (type(job) is int and job > 0)):
        raise ValueError("invalid_record_identity:job_id")
    for field in ("state", "scheduler_state"):
        if row.get(field) is not None and not _text(row[field]):
            raise ValueError(f"invalid_record_state:{field}")


def _unique(rows, fields, *, validate=None):
    """Validate every observation before Python can equate True, 1 and 1.0."""
    unique = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("missing_record_identity")
        if validate is not None:
            validate(row)
        for field in fields:
            value = row.get(field)
            if field == "attempt":
                if type(value) is not int or value < 1:
                    raise ValueError("invalid_repair_attempt" if "fault_id" in fields else "invalid_attempt_number")
            elif not _text(value) and not (
                field in ("event_id", "fault_id", "episode_id", "segment_id") and type(value) is int
            ):
                raise ValueError("missing_record_identity")
        # Integer event IDs include zero. A second encoding of the same
        # identity (e.g. 7 and "7") is ambiguous, not an extra observation.
        key = tuple(row[f] for f in fields)
        if type(key[0]) is int:
            key = (str(key[0]), *key[1:])
        old = unique.setdefault(key, row)
        if old is not row and not same_evidence_value(old, row):
            raise ValueError(f"conflicting_receipts: {key}")
    return list(unique.values())


def check_distinct_allocations(rows):
    places = defaultdict(lambda: defaultdict(dict))
    epoch_jobs = {}
    charged_events = set()
    for row in rows:
        for kind in ("intervention", "collection"):
            for event in row.get(f"_{kind}_events", ()):
                key = kind, row["task_id"], str(event["event_id"])
                if key in charged_events:
                    raise ValueError(f"{kind}_event_reused_across_attempts")
                charged_events.add(key)
        if not row.get("job_id"):
            continue
        identity = str(row["job_id"])
        target = row.get("target") or None
        seen = places[identity]
        if (target is None and any(key is not None for key in seen)) or (
            target is not None and None in seen
        ):
            raise ValueError("scheduler_allocation_reused_across_attempts")
        epochs = seen[target]
        epoch = row.get("_verified_allocation_epoch")
        if (
            target is not None
            and epoch is not None
            and epoch_jobs.setdefault((target, epoch), identity) != identity
        ):
            raise ValueError("scheduler_allocation_epoch_reused_across_jobs")
        if (epoch is not None and None in epochs) or (epoch is None and any(epochs)):
            raise ValueError("scheduler_allocation_reused_across_attempts")
        epochs.setdefault(epoch, []).append(row)
    for targets in places.values():
        for epochs in targets.values():
            for group in epochs.values():
                if len(group) > 1 or "allocation_share" in group[0]:
                    _check_allocation_shares(group)


def _check_allocation_shares(rows):
    first = rows[0].get("_allocation_share_basis")
    if first is None or any(row.get("_allocation_share_basis") != first for row in rows):
        raise ValueError("scheduler_allocation_reused_across_attempts")
    if len({row["_allocation_raw_id"] for row in rows if "_allocation_raw_id" in row}) > 1:
        raise ValueError("scheduler_allocation_raw_identity_mismatch")
    if sum(Fraction(str(row["allocation_share"]["fraction"])) for row in rows) > 1:
        raise ValueError("scheduler_allocation_overallocated")


def reused_allocation_costs(rows):
    """Reconcile explicit slices against their original scheduler allocation."""
    groups = defaultdict(list)
    for row in rows:
        if "allocation_share" in row:
            key = row["target"], str(row["job_id"]), row["_verified_allocation_epoch"]
            groups[key].append(row)
    result = []
    for (target, job, epoch), group in groups.items():
        fraction = sum(Fraction(str(row["allocation_share"]["fraction"])) for row in group)
        first = group[0]
        # The normalized rows hold their charged slices. The verified basis holds
        # the original total or observed lower bound before attribution.
        original = dict(
            zip(
                (*ALLOCATION_COSTS, *(key + "_lower" for key in ALLOCATION_COSTS)),
                first["_allocation_share_basis"][-1],
                strict=True,
            )
        )
        complete = all(map(_accounting_finished, group))
        source = {metric: _cost_bounds([original], metric, complete) for metric in ALLOCATION_COSTS}
        result.append(
            dict(
                target=target,
                job_id=job,
                allocation_epoch=epoch,
                source_ref=first["allocation_share"]["source_ref"],
                charged_system_ids=sorted({row["system_id"] for row in group}),
                charged_fraction=float(fraction),
                unassigned_fraction=float(1 - fraction),
                source_cost_bounds=source,
                charged_cost_bounds={
                    metric: _cost_bounds(group, metric, complete) for metric in ALLOCATION_COSTS
                },
                unassigned_cost_bounds={
                    metric: [
                        bound * float(1 - fraction)
                        if bound is not None
                        else 0
                        if fraction == 1
                        else None
                        for bound in bounds
                    ]
                    for metric, bounds in source.items()
                },
            )
        )
    return result


class _CostStats(TypedDict):
    n: int
    unknown: int
    sum: float | None
    mean: float | None


def _stats(
    rows: Sequence[Mapping[str, object]], key: str, *, validate: bool = True
) -> _CostStats:
    values = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        if not _number(value) or (validate and value < 0):
            raise ValueError(f"invalid_cost_or_count: {key}")
        values.append(value)
    n = len(values)
    total = sum(values)
    if not _number(total):
        raise ValueError(f"cost_sum_overflow: {key}")
    return {
        "n": n,
        "unknown": len(rows) - n,
        "sum": total if n else None,
        "mean": total / n if n else None,
    }


def _validate_event(row: Mapping[str, object]) -> None:
    _labels(row, ("prediction", "review"))
    _measurements(row, ("human_s",))


def _anomalies(events, closed):
    groups = defaultdict(list)
    for e in _unique(events, ("event_id", "kind"), validate=_validate_event):
        groups[e["kind"]].append(e)
    result = {}
    for kind, group in groups.items():
        # Only nine (prediction, review) pairs exist after validation. Weight
        # the possible completions once per pair, even for a large open batch.
        labels = Counter((e.get("prediction"), e.get("review")) for e in group)
        tp, tn, fp, fn = (
            labels[key] for key in ((True, True), (False, False), (True, False), (False, True))
        )
        known = tp + tn + fp + fn
        precision_bounds, miss_bounds = [None, None], [None, None]
        if closed:
            precision_choices, miss_choices = [], []
            for (prediction, review), count in labels.items():
                if prediction is not None and review is not None:
                    continue
                predictions = (prediction,) if prediction is not None else (True, False)
                truths = (review,) if review is not None else (True, False)
                precision_choices.append(
                    (count, {(int(p and t), int(p)) for p in predictions for t in truths})
                )
                miss_choices.append(
                    (count, {(int(not p and t), int(t)) for p in predictions for t in truths})
                )
            precision_bounds = _conditional_rate_bounds(tp, fp, precision_choices)
            miss_bounds = _conditional_rate_bounds(fn, tp, miss_choices)
        spent = _stats(group, "human_s")
        result[kind] = dict(
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            unknown=len(group) - known,
            accuracy=_rate(tp + tn, known),
            precision=_rate(tp, tp + fp),
            precision_bounds=precision_bounds,
            fpr=_rate(fp, fp + tn),
            fnr=_rate(fn, fn + tp),
            fnr_bounds=miss_bounds,
            intervention_seconds=spent,
            intervention_seconds_bounds=_cost_bounds(group, "human_s", closed, exact=spent),
        )
    return result


def _conditional_rate_bounds(success, failure, choices):
    """Extrema over completions for which the conditional denominator is positive."""
    omitted, adverse, favorable = (0, 0), (0, 1), (1, 1)
    high_loss = sum(n for n, row in choices if adverse in row)
    low_wins = sum(n for n, row in choices if omitted not in row and adverse not in row)
    high_wins = sum(n for n, row in choices if favorable in row)
    low_loss = sum(n for n, row in choices if omitted not in row and favorable not in row)
    low = _rate(success + low_wins, success + failure + low_wins + high_loss)
    high = _rate(success + high_wins, success + failure + high_wins + low_loss)
    if low is None and high is not None:
        low = 1.0
    if high is None and low is not None:
        high = 0.0
    return [low, high]


def _timeline(intervals):
    ordered = sorted((i["start_s"], i["end_s"]) for i in intervals)
    if not ordered:
        return None
    edge = ordered[0][0]
    union = 0
    for a, b in ordered:
        if b < a or not _number(a) or not _number(b):
            raise ValueError("invalid_time_window")
        union += max(0, b - max(a, edge))
        edge = max(edge, b)
    elapsed = edge - ordered[0][0]
    cumulative = sum(b - a for a, b in ordered)
    if not all(map(_number, (elapsed, union, cumulative))):
        raise ValueError("time_window_overflow")
    return {"elapsed_s": elapsed, "busy_union_s": union, "cumulative_s": cumulative}


def execution_wall_time(rows, *, window_complete):
    """Account for the union of observed execution intervals in seconds."""
    intervals = []
    incomplete = 0
    for row in rows:
        start = row.get("execution_started_s")
        stop = row.get("execution_stopped_s")
        if row.get("execution_skipped") is True:
            if start is not None or stop is not None:
                raise ValueError("execution_skipped_conflicts_with_interval")
            continue
        if stop is None or start is None:
            incomplete += 1
        if start is None:
            if stop is not None:
                raise ValueError("execution_stop_requires_start")
            continue
        end = row.get("observed_s") if stop is None else stop
        if not _number(start) or (end is not None and (not _number(end) or end < start)):
            raise ValueError("invalid_execution_interval")
        if row.get("prepared_s") is not None and start < row["prepared_s"]:
            raise ValueError("execution_precedes_task_preparation")
        if end is not None:
            if row.get("accepted_s") is not None and end > row["accepted_s"]:
                raise ValueError("execution_ends_after_acceptance")
            intervals.append(dict(start_s=start, end_s=end))
    observed = _timeline(intervals)
    lower = observed["busy_union_s"] if observed else None
    if lower is None and rows and not incomplete:
        lower = 0
    return dict(
        observed=observed,
        incomplete_attempts=incomplete,
        busy_union_s_bounds=[lower, lower if window_complete and not incomplete else None],
    )


def scientific_delivery_wall_time(attempts_by_system, *, population, window_complete):
    """Makespan from first preparation to last supported acceptance in a cohort."""
    starts, completions = [], []
    timed = 0
    for attempts in attempts_by_system:
        prepared = [row.get("prepared_s") for row in attempts]
        accepted = [
            row.get("accepted_s")
            for row, decision in zip(attempts, scientific_attempt_decisions(attempts), strict=True)
            if decision is True
        ]
        if any(not _number(v) for v in prepared + accepted if v is not None):
            raise ValueError("invalid_paired_delivery_time")
        first = min((v for v in prepared if v is not None), default=None)
        end = min(accepted) if accepted and None not in accepted else None
        if first is not None:
            starts.append(first)
        if end is not None:
            if first is not None and end < first:
                raise ValueError("invalid_paired_delivery_time")
            completions.append(end)
        if first is not None and end is not None and None not in prepared + accepted:
            timed += 1
    observed = max(0, max(completions) - min(starts)) if starts and completions else None
    if observed is not None and not _number(observed):
        raise ValueError("paired_delivery_time_overflow")
    return dict(
        delivered_with_timestamps=timed,
        roster_size=population,
        cohort_makespan_s_bounds=[
            observed,
            observed if window_complete and timed == population else None,
        ],
    )


def _decision(row: Mapping[str, object], *, default_state: str = "unknown") -> bool | None:
    state = _state_label(row.get("state") or default_state)
    scheduler = _state_label(row.get("scheduler_state"))
    if scheduler in _OPEN_ACCOUNTING_STATES:
        return None
    if state in FAILED_STATES or scheduler in FAILED_STATES:
        return False
    if row.get("acceptance_withdrawn") is True:
        return None
    if state in OPEN_STATES:
        return None
    accepted = row.get("accepted")
    if row.get("intact_target") is True:
        # A positive manual label cannot override a changed endpoint. Only
        # inspect this observation, not sibling branches or historical attempts.
        layers = energy_source_layers(row)
        for source in layers:
            endpoint = source.get("endpoint_identity")
            for evidence in (source, endpoint):
                if isinstance(evidence, Mapping) and (
                    evidence.get("identity_retained") is False
                    or evidence.get("retain_original_label") is False
                    or evidence.get("original_species_status") == "changed"
                    or evidence.get("dissociated") is True
                    or evidence.get("classification") == "dissociation"
                ):
                    return False
        if accepted is True and (
            species_metric_issue(row)
            or not any(s.get("identity_retained") is True or "endpoint_identity" in s for s in layers)
        ):
            return None
    return accepted if type(accepted) is bool else None


def scientific_attempt_decisions(ordered_attempts):
    """Revoke earlier copies of the same result within the ordered system history."""
    withdrawn = set()
    decisions = []
    for row in reversed(ordered_attempts):
        result_id = row.get("result_id")
        decision = _decision(row)
        if row.get("acceptance_withdrawn") is True and result_id:
            withdrawn.add(result_id)
        decisions.append(None if decision is True and result_id in withdrawn else decision)
    return list(reversed(decisions))


def _cost_bounds(
    rows: Sequence[Mapping[str, object]], key: str, complete: bool, *, exact: _CostStats | None = None
) -> list[float | None]:
    if exact is None:
        exact = _stats(rows, key)
    lower = _cost_lower_bound(rows, key, exact=exact)
    return [lower, exact["sum"] if complete and not exact["unknown"] else None]


def _cost_lower_bound(
    rows: Sequence[Mapping[str, object]], key: str, *, exact: _CostStats | None = None
) -> float:
    if exact is None:
        exact = _stats(rows, key)
    lower_key = key + "_lower"
    partial_rows = []
    for row in rows:
        value = row.get(lower_key)
        if value is None:
            continue
        total = row.get(key)
        if not _number(value) or value < 0:
            raise ValueError(f"invalid_cost_or_count:{lower_key}")
        if total is None:
            partial_rows.append(row)
        elif not _number(total) or (value > total and not isclose(value, total)):
            raise ValueError(f"observed_lower_bound_exceeds_total:{key}")
    partial = _stats(partial_rows, lower_key, validate=False)
    lower = (exact["sum"] or 0) + (partial["sum"] or 0)
    if not _number(lower):
        raise ValueError(f"cost_sum_overflow: {key}")
    return lower


def _slurm_count(value):
    if (type(value) is int and value >= 0) or (isinstance(value, str) and value.isdecimal()):
        return int(value)
    return None


def _slurm_gpus(tres):
    fields = (
        [
            value.strip()
            for key, sep, value in (x.strip().partition("=") for x in tres.split(","))
            if key == "gres/gpu" and sep
        ]
        if isinstance(tres, str)
        else []
    )
    if len(fields) > 1:
        raise ValueError("ambiguous_scheduler_gpu_allocation")
    return _slurm_count(fields[0]) if fields else None


def _allocation_segments(job, row, bind):
    segments = _unique(job["allocation_segments"], ("segment_id",))
    elapsed = _slurm_count(job.get("ElapsedRaw"))
    complete = job.get("allocation_segments_complete", False)
    if type(complete) is not bool or (not segments and complete):
        raise ValueError("invalid_scheduler_allocation_segments")
    windows = []
    cpu_usage, gpu_usage = [], []
    for segment in segments:
        epoch = _accounting_epoch(segment)
        if (
            segment.get("record_scope") == "step"
            or (epoch is not None and epoch != _accounting_epoch(job))
            or _identity_mismatch(row, job, segment)
        ):
            raise ValueError("scheduler_allocation_segment_identity_mismatch")
        start, stop = segment["start_s"], segment["end_s"]
        if (
            not _number(start)
            or not _number(stop)
            or not 0 <= start < stop
            or not _number(stop - start)
            or (elapsed is not None and stop > elapsed)
        ):
            raise ValueError("invalid_scheduler_allocation_segment_time")
        windows.append((start, stop))
        cpu = _slurm_count(segment.get("AllocCPUS"))
        gpu = _slurm_gpus(segment.get("AllocTRES"))
        cpu_usage.append(cpu * ((stop - start) / 3600) if cpu is not None else None)
        gpu_usage.append(gpu * ((stop - start) / 3600) if gpu is not None else None)
    windows.sort()
    if any(right[0] < left[1] for left, right in pairwise(windows)):
        raise ValueError("overlapping_scheduler_allocation_segments")
    if complete and (
        elapsed is None
        or windows[0][0] != 0
        or windows[-1][1] != elapsed
        or any(right[0] != left[1] for left, right in pairwise(windows))
    ):
        raise ValueError("incomplete_scheduler_allocation_segments")
    key = {"vasp": "dft_core_hours", "dft": "dft_core_hours", "mlip": "mlip_cpu_hours"}.get(
        row.get("engine")
    )
    for metric, values in ((key, cpu_usage), ("gpu_hours", gpu_usage)):
        if metric is None:
            continue
        known = [value for value in values if value is not None]
        if known:
            bind(
                metric if complete and len(known) == len(values) else metric + "_lower", sum(known)
            )
    bind("elapsed_s", elapsed)


def _accounting_epoch(row: Mapping[str, object]) -> str | None:
    identifiers = [row[key] for key in ("SLUID", "sluid", "allocation_epoch") if row.get(key) is not None]
    if any(not isinstance(value, str) or not value.strip() for value in identifiers):
        raise ValueError("invalid_scheduler_allocation_epoch")
    if len(set(identifiers)) > 1:
        raise ValueError("conflicting_scheduler_allocation_epoch")
    return str(identifiers[0]) if identifiers else None


def _state_label(value: object) -> str:
    raw = str(value or "").strip().upper()
    if re.fullmatch(r"CANCELLED BY [0-9]+", raw):
        return "CANCELLED"
    if raw == "OOM":
        return "OUT_OF_MEMORY"
    return raw


def _accounting_state(job: Mapping[str, object]) -> str:
    """Only complete Slurm states close a billing window."""
    raw = _state_label(job.get("JobState"))
    return raw if raw in ACTIVE_STATES or raw in FAILED_STATES or raw == "COMPLETED" else "UNKNOWN"


def _scheduler_observation(job):
    """Resolve cumulative accounting snapshots to one as-of receipt for an allocation."""
    if not isinstance(job, dict) or "accounting_observations" not in job:
        return job
    observations = job["accounting_observations"]
    binding = ("JobId", "WorkDir", "target")
    if (
        not isinstance(observations, list)
        or not observations
        or job.keys()
        - {*binding, "accounting_observations", "as_of_s", "SLUID", "sluid", "allocation_epoch"}
    ):
        raise ValueError("invalid_scheduler_accounting_observations")
    cutoff = job.get("as_of_s")
    if cutoff is not None and (not _number(cutoff) or cutoff < 0):
        raise ValueError("invalid_scheduler_accounting_as_of")
    by_time = {}
    epoch = _accounting_epoch(job)
    for obs in observations:
        if (
            not isinstance(obs, dict) or any(obs.get(key) != job.get(key) for key in binding)
            or _identity_mismatch(job, obs)
        ):
            raise ValueError("scheduler_accounting_observation_identity_mismatch")
        if _accounting_epoch(obs) != epoch or obs.get("record_scope") == "step":
            raise ValueError("scheduler_accounting_observation_identity_mismatch")
        stamp = obs.get("observed_s")
        source = obs.get("source_ref")
        if not _number(stamp) or stamp < 0 or not isinstance(source, str) or not source.strip():
            raise ValueError("invalid_scheduler_accounting_observation")
        if cutoff is not None and stamp > cutoff:
            continue
        previous = by_time.setdefault(stamp, obs)
        if not same_evidence_value(previous, obs):
            excluded = {"steps", "source_ref"}
            if not same_evidence_value(
                {k: v for k, v in previous.items() if k not in excluded},
                {k: v for k, v in obs.items() if k not in excluded},
            ):
                raise ValueError("conflicting_scheduler_accounting_observation")
            if source < previous["source_ref"]:
                by_time[stamp] = obs
    if not by_time:
        raise ValueError("scheduler_accounting_observation_missing_at_cutoff")
    # A newer cumulative sample can supersede an older one only within the
    # same allocation. Legacy exports may lack SLUID or omit restart counters
    # on intermediate reads. Never collapse a billed retry into a prior run.
    if _identity_mismatch(job, *by_time.values()):
        raise ValueError("scheduler_accounting_observation_identity_mismatch")
    attempt = {}
    for sample in by_time.values():
        if _different_attempt(attempt, sample):
            raise ValueError("scheduler_accounting_observation_identity_mismatch")
        if counters := _restart_counts(sample):
            attempt["restarts"] = next(iter(counters))
        for field, aliases in _attempt_times(sample):
            for key in aliases:
                if _allocation_stamp(sample.get(key)):
                    attempt.setdefault(field, sample[key])
    return by_time[max(by_time)]


def _allocation_stamp(value: object) -> tuple[datetime, int] | None:
    """A missing stamp (or a display without seconds) isn't a precise attempt ID."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.(\d+))?(?:Z|[+-]\d\d:\d\d)?", value)
    if not match:
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp, min(6, len(match[1] or ""))


def _restart_counts(source: Mapping[str, object]) -> set[str]:
    return {
        str(value).lstrip("0") or "0"
        for key in ("restarts", "Restarts", "RestartCnt") if (value := source.get(key)) is not None
        and re.fullmatch("[0-9]+", str(value)) and str(value) not in {"4294967294", "4294967295"}
    }


def _attempt_times(job):
    yield "submit_time", ("SubmitTime", "Submit")
    # Backfill forecasts move while a job waits.
    if _state_label(job.get("JobState")) not in {"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"}:
        yield "start_time", ("StartTime", "Start")


def _different_attempt(identity: Mapping[str, object], job: Mapping[str, object]) -> bool:
    """Compare a project scheduler binding, not workflow/segment wall times."""
    if len(_restart_counts(identity) | _restart_counts(job)) > 1:
        return True
    for field, aliases in _attempt_times(job):
        expected = _allocation_stamp(identity.get(field))
        if not expected:
            continue
        for key in aliases:
            observed = _allocation_stamp(job.get(key))
            if not observed:
                continue
            left, digits = expected
            right, precision = observed
            # Do not invent a zone for a site-local sacct export. Two bare
            # stamps from the same project use the same scheduler clock.
            if left.tzinfo is None and right.tzinfo is not None:
                if not (identity.get("submission_received_at_utc") or identity.get("submit_time_clock") == "UTC"):
                    continue
                left = left.replace(tzinfo=UTC)
            elif left.tzinfo is not None and right.tzinfo is None:
                if job.get("submit_time_clock") != "UTC":
                    continue
                right = right.replace(tzinfo=UTC)
            step = 10 ** (6 - min(digits, precision))
            if (left.replace(microsecond=0) != right.replace(microsecond=0)
                    or left.microsecond // step != right.microsecond // step):
                return True
    return False


def _identity_mismatch(row: Mapping[str, object], *receipts: Mapping[str, object]) -> bool:
    """An embedded result may omit outer bindings but cannot contradict them."""
    records = (row, *receipts)
    if any(
        not (_text(value) or (type(value) is int and value > 0))
        for record in records for field in ("job_id", "JobId", "JobID", "JobIdRaw", "JobIDRaw")
        if (value := record.get(field)) is not None
    ):
        return True
    if len({epoch for record in records if (epoch := _accounting_epoch(record)) is not None}) > 1:
        return True
    job_ids = [str(r[k]) for r in records for k in ("job_id", "JobId", "JobID") if r.get(k) is not None]
    # An array element has a separate numeric allocation number. Ordinary
    # numeric jobs must agree with sacct's raw ID, including in older exports.
    raw_ids = [str(r[k]) for r in records for k in ("JobIdRaw", "JobIDRaw") if r.get(k) is not None]
    if job_ids and job_ids[0].isdecimal():
        raw_ids.extend(job_ids)
    owners = [str(r[k]).split("(", 1)[0] for r in records for k in ("User", "UserId", "owner") if r.get(k)]
    if any(len(set(values)) > 1 for values in (job_ids, raw_ids, owners)):
        return True
    for keys in (
        ("task_id",), ("target",), ("calculation_id",), ("remote_workdir", "WorkDir"),
        ("Cluster", "cluster"), ("OriginalSLUID", "original_sluid"),
    ):
        values = [
            record[key] for record in records for key in keys if record.get(key) is not None
        ]
        if any(not _text(value) or value != values[0] for value in values):
            return True
    return False


def _collection_cost(row, scheduler, receipt, bind):
    sequence = isinstance(receipt, list)
    calls = receipt if sequence else [receipt]
    evidence = [row, scheduler]
    summaries = []
    if not calls:
        raise ValueError("collection_receipt_cost_identity_mismatch")
    for transfer in calls:
        if not isinstance(transfer, dict):
            raise ValueError("collection_receipt_cost_identity_mismatch")
        result = transfer.get("result", transfer)
        native = transfer.get("status") in {"collected", "partial"}
        if (
            not row.get("task_id")
            or transfer.get("task_id") != row["task_id"]
            or (not native and transfer.get("status") not in {"ok", "completed"})
            or not isinstance(result, dict)
            or not isinstance(result.get("transfer_summary"), dict)
            or (native and (
                result.get("collect_executed") is not True
                or result.get("integrity_passed") is not True
                or result["transfer_summary"].get("scope") != "verified_payload_this_call"
            ))
        ):
            raise ValueError("collection_receipt_cost_identity_mismatch")
        summary = result["transfer_summary"]
        evidence.extend((transfer, result, summary))
        if (native and summary.get("job_id") and summary.get("remote_workdir")
                and row.get("job_id") and row.get("remote_workdir")
                and row.get("_collection_status") != "collected"):
            row["_collection_status"] = transfer["status"]
        if sequence and (
            not native
            or any(not _text(transfer.get(k)) for k in ("event_id", "calculation_id"))
            or any(not summary.get(k) for k in ("target", "remote_workdir", "job_id"))
            or type(summary.get("transferred_bytes")) is not int or summary["transferred_bytes"] < 0
            or not _number(summary.get("transfer_seconds")) or summary["transfer_seconds"] < 0
        ):
            raise ValueError("collection_receipt_cost_identity_mismatch")
        if sequence or transfer.get("event_id") is not None:
            # A replay must match the same call and allocation, even when
            # two distinct copies happen to have identical sizes and times.
            summaries.append(dict(
                event_id=transfer["event_id"], status=transfer["status"],
                calculation_id=transfer.get("calculation_id"), output_identity=result.get("output_identity"),
                target=summary.get("target"), job_id=summary.get("job_id"),
                transferred_bytes=summary.get("transferred_bytes"), transfer_seconds=summary.get("transfer_seconds"),
            ))
    if _identity_mismatch(*evidence):
        raise ValueError("collection_receipt_cost_identity_mismatch")
    for record in evidence:
        bind("remote_workdir", record.get("remote_workdir"))
    unique = sorted(_unique(summaries, ("event_id",)), key=lambda e: str(e["event_id"]))
    if unique:
        row["_collection_events"] = unique
    if sequence:
        bind("transfer_s_lower", _stats(unique, "transfer_seconds")["sum"])
        bind("transfer_bytes_lower", _stats(unique, "transferred_bytes")["sum"])
    else:
        _transfer_cost(summary, bind)


def _resource_receipts(row, bind, scheduler):
    transfer = row.pop("collection_receipt", None)
    if transfer is not None:
        _collection_cost(row, scheduler, transfer, bind)
    mlip = row.pop("mlip_receipt", None)
    if mlip is not None:
        if not isinstance(mlip, dict):
            raise ValueError("mlip_receipt_cost_identity_mismatch")
        result = mlip.get("result", mlip)
        if not isinstance(result, dict):
            raise ValueError("mlip_receipt_cost_identity_mismatch")
        identities = result.get("model_identity") or {}
        digest = result.get("output_hash")
        if (
            not row.get("task_id")
            or mlip.get("task_id") != row["task_id"]
            or _identity_mismatch(row, mlip, result)
            or result.get("integrity_passed") is not True
            or not isinstance(identities, dict)
            or not isinstance(digest, str)
            or digest != row.get("mlip_output_hash")
            or not digest
        ):
            raise ValueError("mlip_receipt_cost_identity_mismatch")
        bind("model_load_s", result.get("model_load_seconds"))
        bind("weights_sha256", identities.get("weights_sha256"))
        bind("model_version", result.get("package_version"))
    events = row.pop("intervention_events", None)
    if events is not None:
        if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
            raise ValueError("invalid_intervention_events")
        events = sorted(_unique(events, ("event_id",)), key=lambda e: str(e["event_id"]))
        for event in events:
            if (
                not row.get("task_id")
                or event.get("task_id") != row["task_id"]
                or not _text(event.get("source_ref"))
            ):
                raise ValueError("intervention_event_identity_mismatch")
        spent = _stats(events, "human_s")
        # Keep identity through attempt deduplication. Identical durations
        # alone cannot tell us whether two records describe the same work.
        row["_intervention_events"] = events
        bind("human_interventions", len(events))
        if spent["unknown"]:
            bind("human_s_lower", spent["sum"])
        else:
            bind("human_s", spent["sum"] if events else 0)
        if events:
            bind(
                "intervention_reasons", [event["reason"] for event in events if event.get("reason")]
            )


def _transfer_cost(summary, bind):
    lower_bound = summary.get("scope") == "verified_payload_this_call"
    for metric, field in (
        ("transfer_s", "transfer_seconds"),
        ("transfer_bytes", "transferred_bytes"),
        ("checksum_s", "checksum_seconds"),
        ("repeated_bytes", "repeated_bytes"),
        ("transfer_retries", "transfer_retries"),
    ):
        bind(metric + "_lower" if lower_bound else metric, summary.get(field))


def _vasp_iteration_observed(row, record, scheduler):
    """A shell allocation or a launcher banner is not a calculation step."""
    job = str(scheduler.get("JobId"))
    observation = record.get("last_observation")
    if (not isinstance(observation, dict) or observation.get("scheduler_identity_verified") is not True
            or record.get("job_ids") != [job] or observation.get("job_ids") != [job]
            or not scheduler.get("WorkDir") or (record.get("context") or {}).get("remote_workdir") != scheduler["WorkDir"]
            or _accounting_state(scheduler) not in FAILED_STATES | {"RUNNING", "COMPLETED", "COMPLETING", "SUSPENDED"}
            or _different_attempt(observation, scheduler)):
        return False
    progress = observation.get("progress")
    if (not isinstance(progress, dict) or _identity_mismatch(row, scheduler, observation, progress)
            or progress.get("workdir", scheduler["WorkDir"]) != scheduler["WorkDir"]
            or _different_attempt(progress, scheduler)):
        return False
    return any(type(progress.get(key)) is int and progress[key] > 0 for key in ("ionic_steps", "electronic_steps"))


def _project_dispatch(row, record, identity, context, scheduler, bind):
    """Reuse a single current project's dispatch, not a task status or an adopted job."""
    operations = record.get("operation_results")
    submit = operations.get("submit") if isinstance(operations, dict) else None
    if (not isinstance(submit, dict) or submit.get("status") != "submitted"
            or record.get("submission_uncertain") is not False or context.get("backend") != "remote"
            or not all(_text(context.get(k)) for k in ("target", "remote_workdir"))
            or not _text(record.get("calculation_id")) or not _text(submit.get("job_id"))
            or record.get("job_ids") != [submit["job_id"]]):
        return
    original = submit.get("scheduler_identity") or {}
    if (not isinstance(original, dict) or _identity_mismatch(row, context, submit, original, identity, scheduler)
            or _different_attempt(original, identity) or _different_attempt(original, scheduler)):
        return
    if not row.get("job_id"):
        bind("job_id", submit["job_id"])
    for key in ("target", "remote_workdir", "engine"):
        bind(key, context.get(key))
    bind("submitted", True)
    bind("scheduler_accepted", True)

    # Only the retained manifest covers a verified complete scope. It says
    # nothing about how many bytes crossed the wire or scientific acceptance.
    retained = record.get("retained_vasp_collection")
    if (context.get("engine") == "vasp" and isinstance(retained, dict)
            and retained.get("version") == "chem.compute.retained-vasp-collection.v1"
            and retained.get("artifacts") and not record.get("incomplete_collection")
            and not _identity_mismatch(row, retained)
            and all(record.get(k) and retained.get(k) == record[k]
                    for k in ("task_id", "calculation_id", "project_root_sha256"))
            and all(retained.get(k) == context[k] for k in ("target", "remote_workdir"))):
        row["_collection_status"] = "collected"


def observed_attempt(task):
    """Join explicit project and allocation receipts, never scheduler steps or inferred labels."""
    row = dict(task)
    _validate_outcome(row)
    _labels(row, ("submitted", "scheduler_accepted", "invalid_cost", "duplicate"))
    if "attempt" in row and (type(row["attempt"]) is not int or row["attempt"] < 1):
        raise ValueError("invalid_attempt_number")
    if row.get("scheduler_state") is not None:
        row["scheduler_state"] = _accounting_state({"JobState": row["scheduler_state"]})
    _measurements(row, COSTS)
    if "cost_only" in row and type(row["cost_only"]) is not bool:
        raise ValueError("cost_only_must_be_boolean")
    row.pop("_verified_allocation_epoch", None)
    row.pop("_exit_conflict", None)
    row.pop("_allocation_share_basis", None)
    row.pop("_allocation_raw_id", None)
    row.pop("_intervention_events", None)
    row.pop("_collection_events", None)
    row.pop("_collection_status", None)
    row.pop("_vasp_iteration", None)
    row.pop("_geometry_lineage", None)
    if row.get("acceptance_withdrawn") is True and (
        not isinstance(row.get("withdrawal_source_ref"), str)
        or not row["withdrawal_source_ref"].strip()
    ):
        raise ValueError("acceptance_withdrawal_requires_source")

    def bind(key, value):
        if value is None:
            return
        old = row.get(key)
        if (
            old is not None
            and (old != value or (type(old) is bool) != (type(value) is bool))
            and not (_number(old) and _number(value) and isclose(old, value))
        ):
            raise ValueError(f"receipt_conflict:{key}")
        row[key] = value

    unresolved_submission = False
    scheduler = _scheduler_observation(row.get("scheduler_receipt"))
    if "scheduler_receipt" in row and not isinstance(scheduler, dict):
        raise ValueError("scheduler_receipt_mismatch")
    if "task_record" in row:
        record = row.pop("task_record")
        if not isinstance(record, dict) or not _text(record.get("task_id")):
            raise ValueError("invalid_task_record")
        for key in ("task_id", "job_id", "remote_workdir", "target", "engine", "state", "calculation_id"):
            bind(key, record.get(key))
        identity = record.get("scheduler_identity") or record.get("historical_job") or {}
        context = record.get("context") or {}
        if not isinstance(identity, dict) or not isinstance(context, dict):
            raise ValueError("invalid_task_record")
        if context.get("engine") == "vasp":
            if record.get("input_identity"):
                bind("input_identity", record["input_identity"])
            lineage = record.get("lineage")
            if (isinstance(lineage, dict) and lineage.get("recovery_mode") == "final_geometry"
                    and lineage.get("parent_calculation_id") and lineage.get("source_artifact")
                    and lineage.get("recovery_report")):
                row["_geometry_lineage"] = lineage
        unresolved_submission = record.get("submission_uncertain") is True
        _project_dispatch(row, record, identity, context, scheduler or {}, bind)
        if scheduler:
            jobs = record.get("job_ids")
            if jobs and (not isinstance(jobs, list) or str(scheduler.get("JobId")) not in map(str, jobs)):
                raise ValueError("scheduler_receipt_mismatch")
            # Only the scheduler identity's workdir is remote. The task context
            # can independently record a local workdir for retrieved files.
            remote = {**identity, "WorkDir": identity.get("workdir", identity.get("WorkDir"))}
            if _identity_mismatch(row, scheduler, context, identity, remote) or _different_attempt(identity, scheduler):
                raise ValueError("scheduler_receipt_mismatch")
            # A collection receipt can outlive the failed allocation. An
            # action request alone isn't a terminal outcome, nor is a group
            # failure evidence against every individual allocation.
            if (record.get("scheduler_terminal_confirmed") is True and isinstance(jobs, list) and len(jobs) == 1
                    and _state_label(record.get("scheduler_failure_stage") or record.get("lifecycle_stage"))
                    in {"CANCELLED", "TIMEOUT", "FAILED"}
                    and row.get("accepted") is True and row.get("acceptance_withdrawn") is not True):
                raise ValueError("receipt_outcome_conflict")
            for key in ("remote_workdir", "target", "engine"):
                bind(key, context.get(key))
            bind("remote_workdir", remote.get("WorkDir"))
            bind("target", remote.get("target"))
            if row.get("engine") == "vasp" and _vasp_iteration_observed(row, record, scheduler):
                row["_vasp_iteration"] = True
            if not row.get("job_id") and isinstance(jobs, list) and len(jobs) == 1:
                bind("job_id", str(jobs[0]))
        _validate_outcome(row)
    _resource_receipts(row, bind, scheduler or {})
    if "analysis_receipt" in row:
        receipt = row.pop("analysis_receipt")
        if (
            not isinstance(receipt, dict)
            or receipt.get("status") != "ok"
            or receipt.get("output_parsed") is not True
            or receipt.get("engine") != "vasp"
            or not row.get("task_id")
            or receipt.get("task_id") != row["task_id"]
        ):
            raise ValueError("analysis_receipt_mismatch")
        collection = receipt.get("vasp_collection") or {}
        if not isinstance(collection, dict):
            raise ValueError("analysis_receipt_mismatch")
        nested = collection.get("result", collection)
        analysis = receipt.get("analysis_result")
        if (
            not isinstance(nested, dict)
            or not isinstance(analysis, dict)
            or not isinstance(nested.get("transfer_summary", {}), dict)
            or _identity_mismatch(
                row, scheduler or {}, receipt, analysis, collection, nested, nested.get("transfer_summary", {})
            )
        ):
            raise ValueError("analysis_receipt_mismatch")
        bind("engine", "vasp")
        bind("artifact_hash", receipt["output_identity"]["OUTCAR"]["sha256"])
        bind("analysis_id", receipt.get("analysis_id"))
        bind("parse_s", receipt.get("parse_seconds"))
        if nested.get("remote_workdir"):
            bind("remote_workdir", nested["remote_workdir"])
        _transfer_cost(nested.get("transfer_summary") or {}, bind)
        health = analysis.get("trajectory_health") or {}
        segments = health.get("segments", [])
        frame_count = sum(len(segment["frames"]) for segment in segments)
        first_frame = next((segment["frames"][0] for segment in segments if segment["frames"]), {})
        if first_frame.get("ionic_iteration") == 1 and first_frame.get("scf_converged") is True:
            bind("first_force", first_frame.get("active_max_force_ev_per_ang"))
        if (
            frame_count
            and frame_count == health.get("complete_steps")
            and health.get("latest_frame_confirmed") is True
            and analysis.get("outcar_summary", {}).get("completed") is True
        ):
            bind("ionic_steps", frame_count)
            if (scheduler and receipt.get("job_id") and _accounting_state(scheduler) == "COMPLETED"):
                row["_vasp_iteration"] = True
            totals = [s.get("total_scf_iterations") for s in segments]
            if None not in totals:
                bind("scf_iterations", sum(totals))
    segmented = False
    if "scheduler_receipt" in row:
        row.pop("scheduler_receipt")
        job = scheduler
        if (
            not isinstance(job, dict)
            or job.get("record_scope") == "step"
            or _identity_mismatch(row, job)
            or "." in str(job.get("JobId"))
            or any(ch in str(job.get("JobId")) for ch in "[],%")
            or not row.get("job_id")
            or str(job.get("JobId")) != str(row["job_id"])
            or not row.get("remote_workdir")
            or job.get("WorkDir") != row["remote_workdir"]
        ):
            raise ValueError("scheduler_receipt_mismatch")
        state = _accounting_state(job)
        raw_id = job.get("JobIdRaw") or job.get("JobIDRaw")
        if raw_id is not None:
            row["_allocation_raw_id"] = str(raw_id)
        # Preserve terminal accounting independently of a nonzero exit status
        # or terminating signal. Old exports may omit exit fields altogether.
        exit_conflict = any(
            job.get(field) is not None and str(job[field]).strip() not in {"0", "0:0"}
            for field in ("ExitCode", "DerivedExitCode")
        )
        if exit_conflict:
            row["_exit_conflict"] = True
        bind("target", job.get("target"))
        bind("hardware", job.get("hardware"))
        bind("accounting_source_ref", job.get("source_ref"))
        bind("accounting_observed_s", job.get("observed_s"))
        epoch = _accounting_epoch(job)
        if epoch is not None:
            bind("allocation_epoch", epoch)
            row["_verified_allocation_epoch"] = epoch
        bind("scheduler_state", state)
        bind("submitted", True)
        bind("scheduler_accepted", True)
        accepted = row.get("accepted") if row.get("acceptance_withdrawn") is not True else None
        local_failed = _state_label(row.get("state")) in FAILED_STATES
        if ((state != "COMPLETED" or local_failed or exit_conflict) and accepted is True) or (
            state in OPEN_STATES and accepted is not None
        ):
            raise ValueError("receipt_outcome_conflict")
        # The matching receipt supersedes stale controller phases, not
        # scientific review states or a different requeued allocation.
        if not row.get("state") or _state_label(row["state"]) in {
            "UNKNOWN",
            "PENDING",
            "RUNNING",
            "SUSPENDED",
            "COMPLETING",
            "STAGE_OUT",
            "SIGNALING",
            "CONFIGURING",
            "SUBMITTED",
            "QUEUED",
            "SUBMISSION_UNCERTAIN",
        }:
            row["state"] = state
        segmented = "allocation_segments" in job
        if segmented:
            _allocation_segments(job, row, bind)
        elif state in {"COMPLETED", "RUNNING", "COMPLETING"} or state in FAILED_STATES:
            for source, target in (("AllocCPUS", "allocated_cpus"), ("ElapsedRaw", "elapsed_s")):
                value = str(job.get(source))
                if value.isdecimal() and (source != "AllocCPUS" or int(value) > 0):
                    bind(target, int(value))
            bind("allocated_gpus", _slurm_gpus(job.get("AllocTRES")))
    _measurements(row, ("accounting_observed_s",))
    for key in ("accounting_source_ref", "hardware"):
        if row.get(key) is not None and not _text(row[key]):
            raise ValueError(f"invalid_record_identity:{key}")
    for key in ("allocated_cpus", "allocated_gpus", "elapsed_s"):
        if row.get(key) is not None and (not _number(row[key]) or row[key] < 0):
            raise ValueError(f"invalid_resource_consumption:{key}")
    elapsed = row.get("elapsed_s")
    cpus = row.get("allocated_cpus")
    gpus = row.get("allocated_gpus")
    engine = row.get("engine")
    if elapsed is not None and not segmented:
        hours = elapsed / 3600
        if engine in {"vasp", "dft"} and cpus is not None:
            bind("dft_core_hours", cpus * hours)
        if engine == "mlip" and cpus is not None and row.get("mlip_cpu_hours") is None:
            bind("mlip_cpu_hours", cpus * hours)
        if gpus is not None:
            bind("gpu_hours", gpus * hours)
    # The legacy paired-screen field is a lower bound on this allocation,
    # not a second cost. Reconcile it before applying any batch fraction.
    observed = row.pop("observed_core_hours", None)
    if observed is not None:
        lower = row.get("dft_core_hours_lower")
        if (not _number(observed) or observed < 0
                or (lower is not None and (not _number(lower) or lower < 0))):
            raise ValueError("invalid_cost_or_count:observed_core_hours")
        row["dft_core_hours_lower"] = max(observed, lower or 0)
        total = row.get("dft_core_hours")
        if total is not None and observed > total and not isclose(observed, total):
            raise ValueError("observed_lower_bound_exceeds_total:dft_core_hours")
    if "allocation_share" in row:
        share = row["allocation_share"]
        if (
            not isinstance(share, dict)
            or not _number(share.get("fraction"))
            or not 0 < share["fraction"] <= 1
            or not isinstance(share.get("source_ref"), str)
            or not share["source_ref"].strip()
            or not row.get("_verified_allocation_epoch")
            or not row.get("target")
        ):
            raise ValueError("allocation_share_requires_bound_scheduler_receipt")
        metrics = (*ALLOCATION_COSTS, *(key + "_lower" for key in ALLOCATION_COSTS))
        _measurements(row, metrics)
        row["_allocation_share_basis"] = (
            share["source_ref"],
            row.get("accounting_source_ref"),
            row.get("accounting_observed_s"),
            row["remote_workdir"],
            row.get("hardware"),
            row.get("elapsed_s"),
            tuple(row.get(key) for key in metrics),
        )
        for key in metrics:
            if row.get(key) is not None:
                row[key] *= share["fraction"]
    # A retained receipt can still document consumed resources after a
    # restart conflict. It cannot close the ledger for the unresolved task
    # or turn the previous allocation's result into a current success.
    if unresolved_submission:
        if row.get("accepted") is True and row.get("acceptance_withdrawn") is not True:
            raise ValueError("receipt_outcome_conflict")
        row["state"] = row["scheduler_state"] = "SUBMISSION_UNCERTAIN"
    if "queue_episodes" in row:
        _queue_episode_cost(row)
    return row


def _accounting_finished(row: Mapping[str, object]) -> bool:
    state = row.get("scheduler_state") or str(row.get("state") or "UNKNOWN").strip().upper()
    return state not in _OPEN_ACCOUNTING_STATES


def summarize(rows, closed, attempts, gaps, costs, queue_bounds):
    scientific = [r for r in rows if not r.get("cost_only")]
    candidates = {key: group for key, group in attempts.items() if not group[0].get("cost_only")}
    scientific_gaps = gaps & candidates.keys()
    # Per-system attempts are sorted and deduplicated. Only an uninterrupted
    # prefix of explicit non-submissions can precede a known first dispatch.
    first = []
    missing_first = set()
    for system, group in candidates.items():
        known_prefix = True
        for number, row in enumerate(group, 1):
            if row.get("submitted") is True:
                if known_prefix and row["attempt"] == number:
                    first.append(row)
                else:
                    missing_first.add(system)
                break
            if row.get("submitted") is not False:
                known_prefix = False
    outcomes = _outcomes(
        [r["_scientific_decision"] for r in first] + [None] * len(missing_first), closed
    )
    received = _outcomes(
        [r.get("scheduler_accepted") for r in first] + [None] * len(missing_first), closed
    )
    passed = [r for r in scientific if r["_scientific_decision"] is True]
    results = {r["result_id"] for r in passed if r.get("result_id")}
    pending = [r for r in scientific if r["_scientific_decision"] is None]
    total = costs["dft_core_hours"]
    delivered_systems = {
        r["system_id"] for r in passed if r.get("result_id") and r.get("accepted_s") is not None
    }
    prepared_by_attempt = {}
    for system in delivered_systems - gaps:
        earliest = None
        for r in sorted(attempts[system], key=lambda r: r["attempt"]):
            stamp = r.get("prepared_s")
            if stamp is None:
                break
            earliest = stamp if earliest is None else min(earliest, stamp)
            prepared_by_attempt[system, r["attempt"]] = earliest
    unidentified = sum(not r.get("result_id") for r in passed)
    complete = closed and not scientific_gaps and not pending and not unidentified
    discarded = [r for r in rows if r.get("invalid_cost") is True]
    submitted = [r for r in rows if r.get("submitted") is True]
    delivery = defaultdict(list)
    for r in passed:
        if r.get("result_id"):
            delivery[r["result_id"]].append(r)
    traced = sum(_trace_complete(group) for group in delivery.values())
    spans = []
    for observations in delivery.values():
        delivered = [r.get("accepted_s") for r in observations]
        prepared = [prepared_by_attempt.get((r["system_id"], r["attempt"])) for r in observations]
        if None not in delivered and None not in prepared:
            elapsed = min(delivered) - min(prepared)
            if not _number(elapsed) or elapsed < 0:
                raise ValueError("invalid_result_time")
            spans.append(elapsed)
    maximum_results = (
        len(results) + len(pending) + unidentified if closed and not scientific_gaps else None
    )
    retries = [
        True
        if any(row["attempt"] > 1 for row in group)
        else False
        if closed and group[0]["_scientific_decision"] is not None
        else None
        for group in attempts.values()
    ]
    c_valid_denominator = len(candidates)
    identified_systems = {row["system_id"] for row in passed if row.get("result_id")}
    possible_systems = identified_systems | {row["system_id"] for row in passed + pending}
    c_valid = {
        "value": len(results),
        "lower": len(results),
        "upper": maximum_results,
        "denominator": c_valid_denominator,
        "rate_bounds": [
            _rate(len(identified_systems), c_valid_denominator),
            _rate(len(possible_systems), c_valid_denominator)
            if maximum_results is not None
            else None,
        ],
        "resolved": complete,
    }
    p_first = {
        "yes": outcomes["yes"],
        "denominator": outcomes["n"],
        "pending": outcomes["pending"],
        "known_rate": outcomes["known_rate"],
        "bounds": outcomes["bounds"],
        "final_rate": outcomes["final_rate"],
        "resolved": closed and outcomes["pending"] == 0,
    }
    resource_closed = closed and not gaps and all(map(_accounting_finished, rows))
    core = total["sum"] if complete and resource_closed and not total["unknown"] else None
    per_result = {}
    for metric in (
        "dft_core_hours",
        "mlip_cpu_hours",
        "gpu_hours",
        "transfer_s",
        "queue_s",
        "human_s",
    ):
        if metric == "queue_s":
            lower, upper = queue_bounds
            upper = upper if resource_closed else None
        else:
            lower, upper = _cost_bounds(rows, metric, resource_closed)
        per_result[metric] = [_rate(lower, maximum_results), _rate(upper, len(results))]
    return {
        "attempts": len(rows),
        "systems": len(attempts),
        **(
            {
                "cost_only_attempts": len(rows) - len(scientific),
                "cost_only_systems": len(attempts) - len(candidates),
            }
            if len(scientific) != len(rows)
            else {}
        ),
        "states": dict(Counter(r.get("state") or "unknown" for r in rows)),
        "first_scheduler_acceptance": received,
        # Positive evidence only, on the same deduplicated first dispatches as
        # P_first. Unobserved steps and missing receipts are not failures.
        "first_dispatch_evidence": {
            "n": received["n"],
            "vasp_iteration_observed": sum(r.get("_vasp_iteration") is True for r in first),
            "collected": sum(r.get("_collection_status") == "collected" for r in first),
            "partial_collection_only": sum(r.get("_collection_status") == "partial" for r in first),
        },
        "first_scientific_acceptance": outcomes,
        "C_valid": c_valid,
        "P_first": p_first,
        "pending_outcomes": len(pending),
        "unique_valid": len(results),
        "unique_valid_bounds": [len(results), maximum_results],
        "accepted_without_result_id": unidentified,
        "first_submission_evidence_missing": len(missing_first),
        "systems_with_identified_valid_result": len(identified_systems),
        "systems_with_attempt_gaps": len(gaps),
        "retry_by_system": _outcomes(retries, closed),
        "dft_core_hours_per_valid_bounds": [
            _rate(_cost_bounds(rows, "dft_core_hours", False)[0], maximum_results),
            _rate(core, len(results)) if core is not None else None,
        ],
        "cost_per_valid_result_bounds": per_result,
        "traceability": {
            "complete": traced,
            "total": len(results),
            "rate": _rate(traced, len(results)),
        },
        "costs": costs,
        "pending_costs": {k: _stats(pending, k, validate=False) for k in COSTS},
        "human_seconds_bounds": _cost_bounds(rows, "human_s", closed and not gaps),
        "dft_core_hours_per_valid": _rate(core, len(results)) if core is not None else None,
        "invalid_core_fraction": _rate(sum(r["dft_core_hours"] for r in discarded), core)
        if core and all(type(r.get("invalid_cost")) is bool for r in rows)
        else None,
        "delivery_s_per_valid": mean(spans)
        if complete and spans and len(spans) == len(results)
        else None,
        "observations": {
            key: _stats(rows, key)
            for key in (
                "queue_count",
                "queue_cancelled_episodes",
                "queue_open_episodes",
                "open_wait_s",
                "first_force",
                "ionic_steps",
                "scf_iterations",
                "human_interventions",
            )
        },
        "duplicate_submission": _outcomes([r.get("duplicate") for r in submitted], closed),
        "intervention_reasons": dict(
            Counter(reason for r in rows for reason in r.get("intervention_reasons", []))
        ),
    }


def _validate_repair(row: Mapping[str, object]) -> None:
    _validate_outcome(row)
    _labels(row, ("followup_complete", "recurred"))
    _measurements(row, ("core_hours", "human_s"))
    for key in ("observed_s", "followup_until_s"):
        value = row.get(key)
        if value is not None and (not _number(value) or value < 0):
            raise ValueError("invalid_repair_followup")


def _open_repair_charge(row):
    # Legacy repair ledgers give the cost of the attempt without a state.
    # An explicitly active allocation, however, can still accrue more hours.
    if row.get("scheduler_state"):
        return _accounting_state({"JobState": row["scheduler_state"]}) in ACTIVE_STATES
    return _state_label(row.get("state")) in _OPEN_ACCOUNTING_STATES


def _repair_summary(records, closed):
    attempts = _unique(
        (dict(r, attempt=1) if isinstance(r, dict) and "attempt" not in r else r for r in records),
        ("fault_id", "attempt"), validate=_validate_repair,
    )
    groups: dict[str, dict[int, Mapping[str, object]]] = defaultdict(dict)
    identifiers: dict[str, str | int] = {}
    for row in attempts:
        key = str(row["fault_id"])
        if identifiers.setdefault(key, row["fault_id"]) != row["fault_id"]:
            raise ValueError("ambiguous_fault_identity")
        groups[key][row["attempt"]] = row
    faults = []
    for key in sorted(groups):
        history = [groups[key][number] for number in sorted(groups[key])]
        last = history[-1]
        missing = last["attempt"] - len(history)
        complete = last.get("followup_complete") is True and not missing
        if _unresolved_record(last):
            complete = False
        if last.get("followup_until_s") is not None:
            end, observed = last["followup_until_s"], last.get("observed_s")
            complete = complete and _number(observed) and _number(end) and observed >= end
        decision = _decision(last, default_state="done")
        # A later successful repair does not erase a documented recurrence.
        recurred = None
        if any(r.get("recurred") is True for r in history):
            recurred = True
        elif complete and all(r.get("recurred") is False for r in history):
            recurred = False
        # Missing retry receipts have unknown cost, not zero. Keep the observed
        # charge as a lower bound even when the follow-up window has elapsed.
        hours = _cost_bounds(history, "core_hours", not missing and not any(map(_open_repair_charge, history)))
        accepted = decision if complete else None
        pending_reason = None
        if accepted is None:
            if missing:
                pending_reason = "missing_attempts"
            elif _open_repair_charge(last):
                pending_reason = "open_allocation"
            elif last.get("acceptance_withdrawn") is True:
                pending_reason = "acceptance_withdrawn"
            elif not complete:
                pending_reason = "followup_incomplete"
            else:
                pending_reason = "missing_scientific_decision"
        faults.append(
            dict(
                fault_id=last["fault_id"],
                attempts=len(history),
                latest_attempt=last["attempt"],
                followup_complete=complete,
                followup_until_s=last.get("followup_until_s"),
                accepted=accepted,
                **({"pending_reason": pending_reason} if pending_reason else {}),
                recurred=recurred,
                missing_attempts=missing,
                core_hours=hours[1],
                core_hours_bounds=hours,
                intervention_seconds=_cost_bounds(history, "human_s", complete),
            )
        )
    missing_total = sum(f["missing_attempts"] for f in faults)
    observed_hours = _stats(attempts, "core_hours")
    return {
        "attempts": len(attempts),
        "missing_attempts": missing_total,
        "faults": faults,
        "pending": sum(f["accepted"] is None for f in faults),
        "pending_followup": sum(not f["followup_complete"] for f in faults),
        "scientific_success": _outcomes([f["accepted"] for f in faults], closed),
        "same_failure": _outcomes([f["recurred"] for f in faults], closed),
        "core_hours": observed_hours,
        "core_hours_bounds": _cost_bounds(
            attempts, "core_hours", closed and not missing_total and not any(map(_open_repair_charge, attempts)),
            exact=observed_hours,
        ),
        "intervention_seconds": _stats(attempts, "human_s"),
        "intervention_seconds_bounds": _cost_bounds(
            attempts, "human_s", closed and all(f["followup_complete"] for f in faults)
        ),
    }


def _unresolved_record(row: Mapping[str, object]) -> bool:
    """Optional lifecycle evidence can contradict a self-reported outcome."""
    return (row.get("acceptance_withdrawn") is True
            or str(row.get("state") or "").strip().upper() in OPEN_STATES
            or (bool(row.get("scheduler_state"))
                and _accounting_state({"JobState": row["scheduler_state"]}) in ACTIVE_STATES))


def _validate_reuse(row: Mapping[str, object]) -> None:
    _validate_outcome(row)
    _labels(row, ("verified", "eligible", "replaced"))
    if "source_system_id" in row and not _text(row["source_system_id"]):
        raise ValueError("invalid_record_identity:source_system_id")
    for layer in reaction_source_layers(row)[1:]:
        _validate_outcome(layer)
        _labels(layer, ("verified",))
    _measurements(row, _REUSE_COSTS)
    prepared, accepted, observed = row.get("prepared_s"), row.get("accepted_s"), row.get("observed_s")
    if _number(prepared) and _number(accepted) and accepted < prepared:
        raise ValueError("invalid_workflow_times")
    if _number(prepared) and _number(observed) and observed < prepared:
        raise ValueError("workflow_observation_precedes_preparation")


_REUSE_IDENTITY = (
    "result_id", "geometry_hash", "atom_order", "constraints", "settings", "method",
    "method_profile", "method_version", "charge", "multiplicity", "temperature_k",
    "reference_state", "energy_kind", "frame_id", "artifact_sha256", "dft_settings_hash",
)


def _reuse_withdrawn(row: Mapping[str, object]) -> bool:
    return any(
        layer.get("acceptance_withdrawn") is True
        or any(_state_label(layer.get(k)) in {"RETRACTED", "WITHDRAWN", "REVOKED"} for k in ("state", "status"))
        for layer in reaction_source_layers(row)
    )


def _reuse_outcome(row: Mapping[str, object], revoked: set[tuple[str, str]]) -> bool | None:
    result_id = row.get("result_id")
    owner = row.get("source_system_id", row["demand_id"])
    if isinstance(owner, str) and isinstance(result_id, str) and (owner, result_id) in revoked:
        return False
    pending = row.get("verified") is not True or row.get("replaced") is None
    seen: dict[str, object] = {}
    for layer in reaction_source_layers(row):
        states = {_state_label(layer.get(field)) for field in ("state", "status", "scheduler_state")}
        if (states.intersection(FAILED_STATES | {"RETRACTED", "WITHDRAWN", "REJECTED"})
                or layer.get("verified") is False or layer.get("accepted") is False
                or layer.get("acceptance_withdrawn") is True):
            return False
        if (states.intersection(OPEN_STATES) or _unresolved_record(layer)
                or any(layer.get(k, True) is None for k in ("accepted", "identity_retained", "verified"))):
            pending = True
        for key in _REUSE_IDENTITY:
            if key in layer and not same_evidence_value(seen.setdefault(key, layer[key]), layer[key]):
                return False
    accepted, observed = row.get("accepted_s"), row.get("observed_s")
    if pending or (_number(accepted) and _number(observed) and accepted > observed):
        return None
    return row.get("replaced") is True and not (
        energy_evidence_issue(row) or species_metric_issue(row) or reaction_identity_issue(row)
    )


def _conflicting_reuse_sources(replacements: Mapping[str, Mapping[str, object]]) -> set[str]:
    """Don't arbitrate two incompatible descriptions of a shared result by input order."""
    shared: dict[tuple[str, str], dict[str, object]] = {}
    demands: dict[tuple[str, str], list[str]] = defaultdict(list)
    conflicts: set[tuple[str, str]] = set()
    for demand, row in replacements.items():
        key = (str(row.get("source_system_id", demand)), str(row["result_id"]))
        demands[key].append(demand)
        seen = shared.setdefault(key, {})
        for layer in reaction_source_layers(row):
            for field in _REUSE_IDENTITY:
                if field in layer and not same_evidence_value(seen.setdefault(field, layer[field]), layer[field]):
                    conflicts.add(key)
    return {demand for key in conflicts for demand in demands[key]}


def _workflow_cost(spec, attempts, history):
    stages = spec["stages"]
    currency = spec["currency"]
    window_complete = spec.get("window_complete", True)
    if type(window_complete) is not bool:
        raise ValueError("workflow_window_complete_must_be_boolean")
    if type(spec.get("report_execution", False)) is not bool:
        raise ValueError("workflow_report_execution_must_be_boolean")
    if (not isinstance(stages, list) or not stages or not all(map(_text, stages))
            or len(stages) != len(set(stages)) or not _text(currency)):
        raise ValueError("unique_workflow_stages_and_currency_required")
    missing, reused, billed, ends = [], [], [], []
    unresolved_endpoints = []
    retries = 0
    executions = []
    execution_coverage_complete = True
    active = False
    for key in stages:
        group = sorted(attempts.get(key, []), key=lambda r: r["attempt"])
        gaps = any(row["attempt"] != i for i, row in enumerate(group, 1))
        if (not group and key not in history) or gaps:
            execution_coverage_complete = False
        if group:
            retries += len(group) - 1
            billed.extend(group)
            executions.extend(group)
            group_active = any(
                _state_label(r.get("scheduler_state") or r.get("state")) in _OPEN_ACCOUNTING_STATES
                for r in group
            )
            active |= group_active
            if group[0].get("cost_only"):
                if key in history:
                    raise ValueError("cost_only_stage_cannot_supply_scientific_reuse")
                if group_active or gaps:
                    missing.append(key)
                continue
        accepted = [r for r in group if r["_scientific_decision"] is True]
        pending_attempts = [r for r in group if r["_scientific_decision"] is None]
        if key in history:
            if accepted:
                raise ValueError("ambiguous_reuse_and_accepted_execution")
            reused.append(key)
            billed.append(history[key])
            accepted = [history[key]]
        if accepted:
            completion_times = [r.get("accepted_s") for r in accepted]
            ends.append(None if None in completion_times else min(completion_times))
        else:
            unresolved_endpoints.extend(
                row[key]
                for row in group
                for key in ("prepared_s", "execution_stopped_s", "observed_s")
                if row.get(key) is not None
            )
        if gaps or pending_attempts or not accepted:
            missing.append(key)
    starts = [r.get("prepared_s") for r in billed]
    endpoints = [v for v in ends + unresolved_endpoints if v is not None]
    observed = [v for v in starts + endpoints if v is not None]
    if any(not _number(v) for v in observed) or any(
        r["accepted_s"] < r["prepared_s"]
        for r in billed
        if r.get("accepted_s") is not None and r.get("prepared_s") is not None
    ):
        raise ValueError("invalid_workflow_times")
    if any(
        row["observed_s"] < row["prepared_s"]
        for row in billed
        if row.get("observed_s") is not None and row.get("prepared_s") is not None
    ):
        raise ValueError("workflow_observation_precedes_preparation")
    span = max(0, max(endpoints) - min(observed)) if endpoints else 0
    if not _number(span):
        raise ValueError("workflow_time_overflow")
    elapsed = None
    if window_complete and ends and not missing and None not in starts + ends:
        elapsed = max(ends) - min(starts)
        span = elapsed
    if any(r.get("currency") != currency for r in billed if r.get("fee") is not None):
        raise ValueError("workflow_currency_mismatch")
    fees = _stats(billed, "fee")
    complete = window_complete and execution_coverage_complete and not active
    total = fees["sum"] if complete and not fees["unknown"] else None
    cpu_hours = _stats(billed, "dft_core_hours")
    gpu_hours = _stats(billed, "gpu_hours")
    mlip_hours = _stats(billed, "mlip_cpu_hours")
    bounds = {
        "elapsed_s": [span, elapsed],
        "fee": [fees["sum"] or 0, total],
        **{
            key: _cost_bounds(billed, key, complete)
            for key in ("dft_core_hours", "gpu_hours", "mlip_cpu_hours")
        },
        "queue_s": _queue_bounds(billed, complete),
        "human_s": _cost_bounds(billed, "human_s", complete),
        "transfer_s": _cost_bounds(billed, "transfer_s", complete),
    }
    caps = spec.get("upper_bounds", {})
    if not isinstance(caps, dict) or caps.keys() - bounds.keys():
        raise ValueError("invalid_workflow_upper_bounds")
    caps_used = {}
    for metric, cap in caps.items():
        value, evidence = cap["value"], cap["source_ref"]
        observed, exact = bounds[metric]
        if (
            set(cap) != {"value", "source_ref"}
            or not _number(value)
            or value < (exact if exact is not None else observed)
            or not isinstance(evidence, str)
            or not evidence.strip()
        ):
            raise ValueError(f"invalid_workflow_upper_bound:{metric}")
        if exact is None:
            bounds[metric][1] = value
            caps_used[metric] = evidence
    hardware = defaultdict(list)
    if spec.get("report_execution") is True:
        for row in executions:
            hardware[row.get("hardware") or "unknown"].append(row)
    return dict(
        id=spec["id"],
        incomplete=missing,
        window_complete=window_complete,
        reused=reused,
        retries=retries,
        elapsed_s=elapsed,
        currency=currency,
        observed_fees=fees,
        elapsed_s_bounds=bounds["elapsed_s"],
        fee_bounds=bounds["fee"],
        total_fee=total,
        observed_dft_core_hours=cpu_hours,
        dft_core_hours_bounds=bounds["dft_core_hours"],
        observed_gpu_hours=gpu_hours,
        gpu_hours_bounds=bounds["gpu_hours"],
        observed_mlip_cpu_hours=mlip_hours,
        mlip_cpu_hours_bounds=bounds["mlip_cpu_hours"],
        queue_s_bounds=bounds["queue_s"],
        human_s_bounds=bounds["human_s"],
        transfer_s_bounds=bounds["transfer_s"],
        upper_bound_sources=caps_used,
        **(
            dict(
                execution_wall_time=execution_wall_time(
                    executions,
                    window_complete=complete,
                ),
                execution_cost_by_hardware={
                    key: {
                        metric: _stats(group, metric)
                        for metric in ("dft_core_hours", "mlip_cpu_hours", "gpu_hours")
                    }
                    for key, group in hardware.items()
                },
            )
            if spec.get("report_execution") is True
            else {}
        ),
    )


def _queue_episode_cost(row):
    episodes = _unique(row["queue_episodes"], ("episode_id",))
    waits, ongoing, intervals = [], [], []
    cancelled = 0
    for event in episodes:
        start = event["queued_s"]
        end = event.get("started_s")
        cancelled_at = event.get("cancelled_s")
        if end is not None and cancelled_at is not None:
            raise ValueError("conflicting_queue_episode_end")
        if cancelled_at is not None:
            end = cancelled_at
            cancelled += 1
        observed = event.get("observed_s")
        stop = observed if end is None else end
        if (
            not _number(start)
            or not _number(stop)
            or (observed is not None and (not _number(observed) or observed < stop))
        ):
            raise ValueError("invalid_queue_episode_time")
        if stop < start:
            raise ValueError("queue_time_reversed")
        intervals.append((start, stop))
        (ongoing if end is None else waits).append(stop - start)
    ordered = sorted(intervals)
    if len(ongoing) > 1 or any(right[0] < left[1] for left, right in pairwise(ordered)):
        raise ValueError("overlapping_queue_episodes")
    if row.get("queue_s") is not None and row["queue_s"] != sum(waits):
        raise ValueError("receipt_conflict:queue_s")
    if row.get("queue_count") is not None and (
        type(row["queue_count"]) is not int or row["queue_count"] != len(episodes)
    ):
        raise ValueError("receipt_conflict:queue_count")
    row.update(
        queue_count=len(episodes),
        queue_s=sum(waits) if waits or not episodes else None,
        queue_observed_s=sum(waits) + sum(ongoing),
        open_wait_s=sum(ongoing) if ongoing else None,
        queue_cancelled_episodes=cancelled,
        queue_open_episodes=len(ongoing),
        queue_episodes=sorted(episodes, key=lambda e: (e["queued_s"], str(e["episode_id"]))),
    )


def _queue_bounds(rows, complete):
    observed = _stats(
        [{"seconds": row.get("queue_observed_s", row.get("queue_s"))} for row in rows],
        "seconds",
    )
    exact = (
        complete
        and not observed["unknown"]
        and not any(row.get("queue_open_episodes") or row.get("open_wait_s") for row in rows)
    )
    return [observed["sum"] or 0, observed["sum"] if exact else None]


def _stratum(rows, closed):
    states = Counter(r.get("state") or "unknown" for r in rows)
    return {
        "attempts": len(rows),
        "states": dict(states),
        "input_only": sum(
            count for state, count in states.items() if str(state).upper() in INPUT_ONLY_STATES
        ),
        "accepted": _outcomes(
            (r["_scientific_decision"] for r in rows if not r.get("cost_only")), closed
        ),
        **{
            k: _stats(rows, k, validate=False)
            for k in ("dft_core_hours", "mlip_cpu_hours", "gpu_hours")
        },
    }


def _comparison_window(rows, window, closed):
    start, stop = window["start_s"], window["end_s"]
    if not _number(start) or not _number(stop) or start >= stop:
        raise ValueError("invalid_comparison_window")
    groups = defaultdict(list)
    origins = {}
    dimensions = (
        "metal",
        "facet",
        "adsorbate",
        "site",
        "model_version",
        "dft_settings_hash",
        "hardware",
    )
    for row in rows:
        if not row.get("pair_id"):
            continue
        initial = row.get("initial_hash")
        parent = row.get("parent_id")
        if initial and parent and origins.setdefault(initial, parent) != parent:
            raise ValueError("comparison_origin_shared_across_parents")
        groups[row["pair_id"]].append(row)
    records = []
    for pair_id, group in groups.items():
        arms = defaultdict(list)
        for row in group:
            if row.get("arm") not in {"A", "B", "C"}:
                raise ValueError("invalid_comparison_arm")
            arms[row["arm"]].append(row)
        first = group[0]
        identity = (
            "initial_hash",
            "parent_id",
            "metal",
            "facet",
            "adsorbate",
            "dft_settings_hash",
            "hardware",
        )
        comparable = all(first.get(key) for key in identity) and all(
            all(row.get(key) == first[key] for key in identity) for row in group
        )
        outcomes = {}
        for arm in ("A", "B", "C"):
            supplied = arms[arm]
            in_window = [
                row
                for row in supplied
                if row.get("prepared_s") is not None
                and start <= row["prepared_s"] < stop
                and row.get("observed_s") == stop
                and (row.get("accepted_s") is None or row["accepted_s"] <= stop)
                and (
                    row.get("accounting_observed_s") is None or row["accounting_observed_s"] <= stop
                )
            ]
            outcome = None
            if in_window and len(in_window) == len(supplied):
                latest = max(in_window, key=lambda row: row["attempt"])
                if (
                    latest["attempt"] == len(in_window)
                    and len({r["system_id"] for r in in_window}) == 1
                    and all(
                        r["_scientific_decision"] is not None for r in in_window if r is not latest
                    )
                ):
                    outcome = latest["_scientific_decision"]
            outcomes[arm] = dict(
                outcome=outcome,
                attempts_in_window=len(in_window),
                **{
                    key: _cost_bounds(in_window, key, closed and outcome is not None)
                    for key in ALLOCATION_COSTS
                },
                strata={
                    key: sorted({str(r[key]) for r in supplied if r.get(key)}) for key in dimensions
                },
            )
        records.append(
            dict(
                pair_id=pair_id,
                parent_id=first.get("parent_id"),
                status="incomparable"
                if not comparable
                else "decided"
                if all(arm["outcome"] is not None for arm in outcomes.values())
                else "pending",
                arms=outcomes,
            )
        )
    return dict(
        window=window,
        status_counts=dict(Counter(r["status"] for r in records)),
        pairs=records,
        causal_savings=None,
    )


def _is_preview(task: dict[str, object]) -> bool:
    flag = task.get("preview", False)
    if type(flag) is not bool:
        raise ValueError("preview_must_be_boolean")
    return flag


def evaluate_efficiency(tasks, options):
    from .budget import preview_budget
    from .historical_cost import history, recoveries

    if type(options.get("closed", False)) is not bool:
        raise ValueError("closed_must_be_boolean")
    planned = {"budget": preview_budget(options["budget"])} if "budget" in options else {}
    if not tasks and planned and len(options) == 1:
        return planned

    rows = _unique(
        (observed_attempt(t) for t in tasks if not _is_preview(t)), ("system_id", "attempt")
    )
    # Event delivery order must not determine the order of charge ledgers,
    # recovery reports or the source receipts displayed for each system.
    rows.sort(key=lambda r: (r["system_id"], r["attempt"]))
    check_distinct_allocations(rows)
    queue = defaultdict(list)
    for row in rows:
        for stamp in ("prepared_s", "accepted_s", "observed_s"):
            if row.get(stamp) is not None and not _number(row[stamp]):
                raise ValueError(f"invalid_attempt_time:{stamp}")
        if (
            row.get("prepared_s") is not None
            and row.get("accepted_s") is not None
            and (row["accepted_s"] < row["prepared_s"])
        ):
            raise ValueError("invalid_result_time")
        row["_scientific_decision"] = _decision(row)
        group = queue[row["system_id"]]
        if group and bool(group[0].get("cost_only")) != bool(row.get("cost_only")):
            raise ValueError("mixed_cost_only_attempts")
        # A project may contain only the child. Do not attach a recovery
        # to a neighbouring attempt merely because their workdirs match.
        lineage = row.pop("_geometry_lineage", None)
        if (lineage and group and group[-1]["attempt"] + 1 == row["attempt"]
                and group[-1].get("task_id") == lineage.get("parent_task_id")
                and group[-1].get("calculation_id") == lineage["parent_calculation_id"]):
            if "lineage" in row and not same_evidence_value(row["lineage"], lineage):
                raise ValueError("recovery_lineage_mismatch")
            row["lineage"] = lineage
        group.append(row)
    closed = options.get("closed") is True
    for group in queue.values():
        if any(row.get("acceptance_withdrawn") is True for row in group):
            for row, decision in zip(group, scientific_attempt_decisions(group), strict=True):
                row["_scientific_decision"] = decision
    costs = {k: _stats(rows, k) for k in COSTS}
    strata = {}
    for field in options.get("group_by", DIMENSIONS):
        if field not in (*DIMENSIONS, "phase", "arm"):
            raise ValueError("unknown_stratification")
        groups = defaultdict(list)
        for r in rows:
            groups[str(r.get(field) or "unknown")].append(r)
        strata[field] = {key: _stratum(group, closed) for key, group in groups.items()}
    reuse = _unique(options.get("reuse", []), ("demand_id",), validate=_validate_reuse)
    revoked = {
        (r["system_id"], r["result_id"]) for r in rows
        if r.get("acceptance_withdrawn") is True and r.get("result_id")
    }
    # Withdrawal is scoped to a producer and result, not a globally unique bare string.
    revoked.update(
        (r.get("source_system_id", r["demand_id"]), r["result_id"]) for r in reuse
        if r.get("result_id") and _reuse_withdrawn(r)
    )
    outcomes = {
        r["demand_id"]: _reuse_outcome(r, revoked) for r in reuse if r.get("eligible") is True
    }
    replacements = {
        r["demand_id"]: r
        for r in reuse
        if outcomes.get(r["demand_id"]) is True and r.get("result_id")
    }
    source_conflicts = _conflicting_reuse_sources(replacements)
    for key in source_conflicts:
        del replacements[key]
        outcomes[key] = None
    for key in replacements:
        if any(row["_scientific_decision"] is True for row in queue.get(key, ())):
            raise ValueError("ambiguous_reuse_and_accepted_execution")
    # Legacy self-reports can omit the result ID. Keep them out of confirmed
    # deliveries without deleting the original demand from the denominator.
    # A retired local result does not compete with a replacement from another
    # producer. An open execution still leaves actual substitution unresolved.
    pending_execution = {
        key for key in replacements for row in queue.get(key, ())
        if row["_scientific_decision"] is None and (
            (key, row.get("result_id")) not in revoked
            or _state_label(row.get("state") or "unknown") in OPEN_STATES
            or _state_label(row.get("scheduler_state")) in _OPEN_ACCOUNTING_STATES
        )
    }
    reuse_rates = {
        label: _outcomes(values, closed)
        for label, values in (
            ("reuse", outcomes.values()),
            ("verified_reuse", (None if value is True and (key not in replacements or key in pending_execution)
                                else value for key, value in outcomes.items())),
        )
    }
    queue_totals = []
    gaps = {
        system for system, group in queue.items() if max(r["attempt"] for r in group) != len(group)
    }
    for system, group in queue.items():
        queue_totals.append(
            {
                k: sum(r[k] for r in group)
                if system not in gaps and all(r.get(k) is not None for r in group)
                else None
                for k in ("queue_count", "queue_s")
            }
        )
    queue_bounds = _queue_bounds(rows, closed and not gaps)
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r.get("phase", "unknown"), "retry" if r["attempt"] > 1 else "initial")].append(r)
    selected = {}
    if "focus_system_ids" in options:
        ids = options["focus_system_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(key, str) or not key.strip() for key in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("focus_system_ids_requires_unique_nonempty_ids")
        focused = {}
        for key in ids:
            group = queue.get(key, [])
            measured = {
                metric: _stats(group, metric, validate=False)
                for metric in ("dft_core_hours", "mlip_cpu_hours", "gpu_hours", "mcp_s")
            }
            status = "missing_receipts"
            complete = closed and key not in gaps and all(map(_accounting_finished, group))
            if group:
                status = "observed" if any(r["n"] for r in measured.values()) else "missing_costs"
                if (status == "observed" and (not complete or any(
                    stat["n"] and stat["unknown"] for stat in measured.values()
                ))) or any(
                    row.get(metric) is None and row.get(metric + "_lower") is not None
                    for row in group for metric in measured
                ):
                    status = "partial"
            focused[key] = dict(
                attempts=len(group),
                cost_status=status,
                costs=measured,
                cost_bounds={
                    metric: _cost_bounds(group, metric, complete, exact=stats)
                    for metric, stats in measured.items()
                },
                states=dict(Counter(row.get("state") or "unknown" for row in group)),
                accounting_sources=[
                    {
                        field: row[field]
                        for field in (
                            "attempt",
                            "job_id",
                            "allocation_epoch",
                            "accounting_source_ref",
                            "accounting_observed_s",
                        )
                        if field in row
                    }
                    for row in group
                    if row.get("accounting_source_ref")
                ],
            )
        selected["focused_attempts"] = focused
    return {
        "version": "observed-cost.v2",
        **planned,
        "report_boundary": {
            "scope": "supplied task attempts and explicit receipts",
            "summary_rows": len(rows),
            "detail_rows": len(options.get("focus_system_ids", [])),
            "scientific_claim_release": False,
        },
        "recoveries": recoveries(rows),
        **({"history": history(options["history"])} if "history" in options else {}),
        **(
            {
                "workflows": [
                    _workflow_cost(w, queue, replacements)
                    for w in _unique(options["workflows"], ("id",))
                ]
            }
            if "workflows" in options
            else {}
        ),
        **summarize(rows, closed, queue, gaps, costs, queue_bounds),
        **(
            {"comparison_window": _comparison_window(rows, options["comparison_window"], closed)}
            if "comparison_window" in options
            else {}
        ),
        **selected,
        "by": strata,
        "resource_breakdown": [
            {
                "phase": phase,
                "kind": kind,
                "costs": {k: _stats(g, k, validate=False) for k in COSTS},
            }
            for (phase, kind), g in buckets.items()
        ],
        "queue_per_system": {k: _stats(queue_totals, k) for k in ("queue_count", "queue_s")},
        "queue_s_bounds": queue_bounds,
        "transfer_bytes_bounds": _cost_bounds(rows, "transfer_bytes", closed and not gaps),
        "transfer_s_bounds": _cost_bounds(rows, "transfer_s", closed and not gaps),
        "queue_history": [
            {"system_id": r["system_id"], "attempt": r["attempt"], "episodes": r["queue_episodes"]}
            for r in rows
            if "queue_episodes" in r
        ],
        "timeline": _timeline(options.get("intervals", [])),
        "diagnostics": _anomalies(options.get("events", []), closed),
        "repairs": _repair_summary(options.get("repairs", []), closed),
        "verified_reuse_with_result_id": len(replacements),
        "reuse_source_conflicts": sorted(source_conflicts),
        **reuse_rates,
    }
