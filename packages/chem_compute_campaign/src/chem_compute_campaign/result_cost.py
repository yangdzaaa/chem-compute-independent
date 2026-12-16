"""Observed attempt costs, with explicit open cohorts and independent labels."""

from collections import Counter, defaultdict
from math import isclose, isfinite
from statistics import mean

DIMENSIONS = (
    "metal",
    "facet",
    "adsorbate",
    "anchor",
    "site",
    "model_version",
    "generator",
    "dft_settings_hash",
    "environment",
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
PROVENANCE = (
    "initial_hash",
    "model_version",
    "dft_settings_hash",
    "job_id",
    "artifact_hash",
    "accepted",
)


def _rate(n, d):
    return n / d if d else None


def _outcomes(values, closed):
    known = [v for v in values if type(v) is bool]
    yes = sum(known)
    n = len(values)
    pending = n - len(known)
    return {
        "n": n,
        "yes": yes,
        "pending": pending,
        "known_rate": _rate(yes, len(known)),
        "final_rate": _rate(yes, n) if closed and not pending else None,
        "bounds": [_rate(yes, n), _rate(yes + pending, n)],
    }


def _unique(rows, fields):
    unique = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if any(k is None or k == "" for k in key):
            raise ValueError("missing_record_identity")
        if unique.setdefault(key, row) != row:
            raise ValueError(f"conflicting_receipts: {key}")
    return list(unique.values())


def check_distinct_allocations(rows):
    places = defaultdict(set)
    for row in rows:
        if not row.get("job_id") or not row.get("remote_workdir"):
            continue
        identity = str(row["job_id"]), row["remote_workdir"]
        target = row.get("target") or None
        seen = places[identity]
        if target in seen or None in seen or (target is None and seen):
            raise ValueError("scheduler_allocation_reused_across_attempts")
        seen.add(target)


def _stats(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    if any(type(v) not in (float, int) or not isfinite(v) or v < 0 for v in values):
        raise ValueError(f"invalid_cost_or_count: {key}")
    return {
        "n": len(values),
        "unknown": len(rows) - len(values),
        "sum": sum(values) if values else None,
        "mean": mean(values) if values else None,
    }


def _anomalies(events):
    groups = defaultdict(list)
    for e in _unique(events, ("event_id", "kind")):
        groups[e["kind"]].append(e)
    result = {}
    for kind, group in groups.items():
        labels = Counter(
            (e["prediction"], e["review"])
            for e in group
            if type(e.get("prediction")) is bool and type(e.get("review")) is bool
        )
        tp, tn, fp, fn = (
            labels[key] for key in ((True, True), (False, False), (True, False), (False, True))
        )
        result[kind] = dict(
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            unknown=len(group) - sum(labels.values()),
            accuracy=_rate(tp + tn, sum(labels.values())),
            fpr=_rate(fp, fp + tn),
            fnr=_rate(fn, fn + tp),
        )
    return result


def _timeline(intervals):
    ordered = sorted((i["start_s"], i["end_s"]) for i in intervals)
    if not ordered:
        return None
    edge = ordered[0][0]
    union = 0
    for a, b in ordered:
        if b < a or not isfinite(a) or not isfinite(b):
            raise ValueError("invalid_time_window")
        union += max(0, b - max(a, edge))
        edge = max(edge, b)
    return {
        "elapsed_s": edge - ordered[0][0],
        "busy_union_s": union,
        "cumulative_s": sum(b - a for a, b in ordered),
    }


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
        if (
            type(start) not in (int, float)
            or not isfinite(start)
            or (
                end is not None
                and (type(end) not in (int, float) or not isfinite(end) or end < start)
            )
        ):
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


def _decision(row):
    state = str(row.get("state") or "unknown").upper()
    if state in {
        "PENDING",
        "RUNNING",
        "UNKNOWN",
        "UNCOLLECTED",
        "AWAITING_REVIEW",
        "SUBMITTED",
        "QUEUED",
        "CONFIGURING",
        "PARSED",
        "COLLECTED",
    }:
        return None
    if row.get("identity_retained") is False and row.get("intact_target") is True:
        return False
    if state in {"FAILED", "CANCELLED", "CANCELED", "TIMEOUT", "OUT_OF_MEMORY"}:
        return False
    return row.get("accepted") if type(row.get("accepted")) is bool else None


def observed_attempt(task):
    """Join explicit project and allocation receipts, never scheduler steps or inferred labels."""
    row = dict(task)

    def bind(key, value):
        if value is None:
            return
        old = row.get(key)
        if (
            old is not None
            and old != value
            and not (
                type(old) in (float, int) and type(value) in (float, int) and isclose(old, value)
            )
        ):
            raise ValueError(f"receipt_conflict:{key}")
        row[key] = value

    if "task_record" in row:
        record = row.pop("task_record")
        if not isinstance(record, dict) or not record.get("task_id"):
            raise ValueError("invalid_task_record")
        for key in ("task_id", "job_id", "remote_workdir", "engine", "state"):
            bind(key, record.get(key))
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
        bind("engine", "vasp")
        bind("artifact_hash", receipt["output_identity"]["OUTCAR"]["sha256"])
        bind("analysis_id", receipt.get("analysis_id"))
        bind("parse_s", receipt.get("parse_seconds"))
        collection = receipt.get("vasp_collection") or {}
        collection = collection.get("result", collection)
        if collection.get("remote_workdir"):
            bind("remote_workdir", collection["remote_workdir"])
        transfers = collection.get("transfer_summary") or {}
        bind("transfer_s", transfers.get("transfer_seconds"))
        bind("transfer_bytes", transfers.get("transferred_bytes"))
        bind("checksum_s", transfers.get("checksum_seconds"))
        analysis = receipt["analysis_result"]
        health = analysis.get("trajectory_health") or {}
        segments = health.get("segments", [])
        frames = [f for segment in segments for f in segment["frames"]]
        if (
            frames
            and frames[0].get("ionic_iteration") == 1
            and frames[0].get("scf_converged") is True
        ):
            bind("first_force", frames[0].get("active_max_force_ev_per_ang"))
        if (
            frames
            and len(frames) == health.get("complete_steps")
            and health.get("latest_frame_confirmed") is True
            and analysis.get("outcar_summary", {}).get("completed") is True
        ):
            bind("ionic_steps", len(frames))
            totals = [s.get("total_scf_iterations") for s in segments]
            if None not in totals:
                bind("scf_iterations", sum(totals))
    if "scheduler_receipt" in row:
        job = row.pop("scheduler_receipt")
        if (
            not isinstance(job, dict)
            or job.get("record_scope") == "step"
            or not row.get("job_id")
            or str(job.get("JobId")) != str(row["job_id"])
            or not row.get("remote_workdir")
            or job.get("WorkDir") != row["remote_workdir"]
        ):
            raise ValueError("scheduler_receipt_mismatch")
        state = (str(job.get("JobState") or "").strip().upper() or "UNKNOWN").split()[0]
        bind("scheduler_state", state)
        if (state != "COMPLETED" and row.get("accepted") is True) or (
            state in {"PENDING", "RUNNING", "UNKNOWN", "CONFIGURING"}
            and row.get("accepted") is not None
        ):
            raise ValueError("receipt_outcome_conflict")
        if not row.get("state"):
            row["state"] = state
        if state in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "RUNNING"}:
            for source, target in (("AllocCPUS", "allocated_cpus"), ("ElapsedRaw", "elapsed_s")):
                value = str(job.get(source))
                if value.isdecimal() and (source != "AllocCPUS" or int(value) > 0):
                    bind(target, int(value))
            allocation = job.get("AllocTRES")
            if isinstance(allocation, str):
                gpu_counts = []
                for field in allocation.split(","):
                    key, _, value = field.strip().partition("=")
                    if key == "gres/gpu":
                        gpu_counts.append(value.strip())
                if len(gpu_counts) > 1:
                    raise ValueError("ambiguous_scheduler_gpu_allocation")
                if gpu_counts and gpu_counts[0].isdecimal():
                    bind("allocated_gpus", int(gpu_counts[0]))
    if (
        row.get("engine") in {"vasp", "dft"}
        and row.get("allocated_cpus") is not None
        and row.get("elapsed_s") is not None
    ):
        bind("dft_core_hours", row["allocated_cpus"] * row["elapsed_s"] / 3600)
    if row.get("allocated_gpus") is not None and row.get("elapsed_s") is not None:
        if row["allocated_gpus"] < 0 or row["elapsed_s"] < 0:
            raise ValueError("negative_resource_consumption")
        bind("gpu_hours", row["allocated_gpus"] * row["elapsed_s"] / 3600)
    return row


def summarize(rows, closed):
    first = [r for r in rows if r["attempt"] == 1 and r.get("submitted") is True]
    outcomes = _outcomes([_decision(r) for r in first], closed)
    received = _outcomes([r.get("scheduler_accepted") for r in first], closed)
    passed = [r for r in rows if _decision(r) is True]
    results = {r["result_id"] for r in passed if r.get("result_id")}
    pending = [r for r in rows if _decision(r) is None]
    costs = {k: _stats(rows, k) for k in COSTS}
    total = costs["dft_core_hours"]
    complete = (
        closed and not pending and len(passed) == sum(bool(r.get("result_id")) for r in passed)
    )
    core = total["sum"] if complete and not total["unknown"] else None
    discarded = [r for r in rows if r.get("invalid_cost") is True]
    traced = {
        r["result_id"]
        for r in passed
        if r.get("result_id") and all(r.get(k) not in (None, "") for k in PROVENANCE)
    }
    submitted = [r for r in rows if r.get("submitted") is True]
    finished = [r for r in rows if r.get("result_id") and _decision(r) is not None]
    per_result = {}
    for r in finished:
        if r.get("prepared_s") is not None and r.get("accepted_s") is not None and _decision(r):
            elapsed = r["accepted_s"] - r["prepared_s"]
            if elapsed < 0:
                raise ValueError("invalid_result_time")
            per_result[r["result_id"]] = min(elapsed, per_result.get(r["result_id"], elapsed))
    return {
        "attempts": len(rows),
        "systems": len({r["system_id"] for r in rows}),
        "states": dict(Counter(r.get("state") or "unknown" for r in rows)),
        "first_scheduler_acceptance": received,
        "first_scientific_acceptance": outcomes,
        "pending_outcomes": len(pending),
        "unique_valid": len(results),
        "traceability": {
            "complete": len(traced),
            "total": len(results),
            "rate": _rate(len(traced), len(results)),
        },
        "costs": costs,
        "pending_costs": {k: _stats(pending, k) for k in COSTS},
        "dft_core_hours_per_valid": _rate(core, len(results)) if core is not None else None,
        "invalid_core_fraction": _rate(sum(r["dft_core_hours"] for r in discarded), core)
        if core and all(type(r.get("invalid_cost")) is bool for r in rows)
        else None,
        "delivery_s_per_valid": mean(per_result.values())
        if per_result and len(per_result) == len(results)
        else None,
        "observations": {
            key: _stats(rows, key)
            for key in (
                "queue_count",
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


def _repair_summary(records, closed):
    attempts = _unique(
        [dict(r, attempt=r.get("attempt", 1)) for r in records], ("fault_id", "attempt")
    )
    groups = defaultdict(list)
    for row in attempts:
        if type(row["attempt"]) is not int or row["attempt"] < 1:
            raise ValueError("invalid_repair_attempt")
        groups[row["fault_id"]].append(row)
    faults = []
    for fault_id, history in groups.items():
        history.sort(key=lambda row: row["attempt"])
        last = history[-1]
        complete = last.get("followup_complete") is True
        if last.get("followup_until_s") is not None:
            end, observed = last["followup_until_s"], last.get("observed_s")
            if not isfinite(end) or (observed is not None and not isfinite(observed)):
                raise ValueError("invalid_repair_followup")
            complete = complete and observed is not None and observed >= end
        # A later successful repair does not erase a documented recurrence.
        recurred = None
        if complete and any(r.get("recurred") is True for r in history):
            recurred = True
        elif complete and all(r.get("recurred") is False for r in history):
            recurred = False
        costs = _stats(history, "core_hours")
        faults.append(
            dict(
                fault_id=fault_id,
                attempts=len(history),
                latest_attempt=last["attempt"],
                followup_complete=complete,
                followup_until_s=last.get("followup_until_s"),
                accepted=last.get("accepted") if complete else None,
                recurred=recurred,
                core_hours=None if costs["unknown"] else costs["sum"],
            )
        )
    return {
        "attempts": len(attempts),
        "faults": faults,
        "pending": sum(not f["followup_complete"] for f in faults),
        "scientific_success": _outcomes([f["accepted"] for f in faults], closed),
        "same_failure": _outcomes([f["recurred"] for f in faults], closed),
        "core_hours": _stats(attempts, "core_hours"),
    }


def _workflow_cost(spec, attempts, history):
    stages = spec["stages"]
    currency = spec["currency"]
    window_complete = spec.get("window_complete", True)
    if type(window_complete) is not bool:
        raise ValueError("workflow_window_complete_must_be_boolean")
    if not stages or len(stages) != len(set(stages)) or not currency:
        raise ValueError("unique_workflow_stages_and_currency_required")
    missing, reused, billed, ends = [], [], [], []
    pending = []
    retries = 0
    executions = []
    execution_coverage_complete = True
    for key in stages:
        group = sorted(attempts.get(key, []), key=lambda r: r["attempt"])
        gaps = any(row["attempt"] != i for i, row in enumerate(group, 1))
        if (not group and key not in history) or gaps:
            execution_coverage_complete = False
        if group:
            retries += len(group) - 1
            billed.extend(group)
            executions.extend(group)
            if gaps or any(_decision(r) is None for r in group):
                missing.append(key)
                pending.extend(r for r in group if _decision(r) is None)
                continue
        if key in history:
            if any(_decision(r) is True for r in group):
                raise ValueError("ambiguous_reuse_and_accepted_execution")
            reused.append(key)
            billed.append(history[key])
            final = history[key]
        elif group and _decision(group[-1]) is True:
            final = group[-1]
        else:
            missing.append(key)
            continue
        ends.append(final.get("accepted_s"))
    starts = [r.get("prepared_s") for r in billed]
    pending_observations = [
        row["observed_s"] for row in pending if row.get("observed_s") is not None
    ]
    observed = [v for v in starts + ends + pending_observations if v is not None]
    if any(not isfinite(v) for v in observed) or any(
        r["accepted_s"] < r["prepared_s"]
        for r in billed
        if r.get("accepted_s") is not None and r.get("prepared_s") is not None
    ):
        raise ValueError("invalid_workflow_times")
    if any(
        row["observed_s"] < row["prepared_s"]
        for row in pending
        if row.get("observed_s") is not None and row.get("prepared_s") is not None
    ):
        raise ValueError("workflow_observation_precedes_preparation")
    span = max(observed) - min(observed) if observed else 0
    elapsed = None
    if window_complete and not missing and None not in starts + ends:
        if not all(isfinite(v) for v in starts + ends) or max(ends) < max(starts):
            raise ValueError("invalid_workflow_times")
        elapsed = max(ends) - min(starts)
    if any(r.get("currency") != currency for r in billed if r.get("fee") is not None):
        raise ValueError("workflow_currency_mismatch")
    fees = _stats(billed, "fee")
    total = None if not window_complete or missing or fees["unknown"] else fees["sum"]
    cpu_hours = _stats(billed, "dft_core_hours")
    gpu_hours = _stats(billed, "gpu_hours")
    complete = window_complete and not missing
    bounds = {
        "elapsed_s": [span, elapsed],
        "fee": [fees["sum"] or 0, total],
        "dft_core_hours": [
            cpu_hours["sum"] or 0,
            cpu_hours["sum"] if complete and not cpu_hours["unknown"] else None,
        ],
        "gpu_hours": [
            gpu_hours["sum"] or 0,
            gpu_hours["sum"] if complete and not gpu_hours["unknown"] else None,
        ],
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
            or type(value) not in (int, float)
            or not isfinite(value)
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
        upper_bound_sources=caps_used,
        **(
            dict(
                execution_wall_time=execution_wall_time(
                    executions, window_complete=window_complete and execution_coverage_complete
                ),
                execution_cost_by_hardware={
                    key: {
                        metric: _stats(group, metric) for metric in ("dft_core_hours", "gpu_hours")
                    }
                    for key, group in hardware.items()
                },
            )
            if spec.get("report_execution") is True
            else {}
        ),
    )


def evaluate_efficiency(tasks, options):
    from .historical_cost import history, recoveries

    rows = _unique(
        [observed_attempt(t) for t in tasks if not t.get("preview")], ("system_id", "attempt")
    )
    check_distinct_allocations(rows)
    for row in rows:
        cpus, elapsed = row.get("allocated_cpus"), row.get("elapsed_s")
        if cpus is not None and elapsed is not None:
            if cpus < 0 or elapsed < 0:
                raise ValueError("negative_resource_consumption")
            if row.get("engine") == "mlip" and row.get("mlip_cpu_hours") is None:
                row["mlip_cpu_hours"] = cpus * elapsed / 3600
        if "queue_episodes" in row:
            episodes = _unique(row["queue_episodes"], ("episode_id",))
            row["queue_count"] = len(episodes)
            waits, ongoing = [], []
            for event in episodes:
                end = event.get("started_s")
                stop = event["observed_s"] if end is None else end
                if stop < event["queued_s"]:
                    raise ValueError("queue_time_reversed")
                (ongoing if end is None else waits).append(stop - event["queued_s"])
            row["queue_s"] = sum(waits) if waits or not episodes else None
            row["open_wait_s"] = sum(ongoing) if ongoing else None
    if any(type(r["attempt"]) is not int or r["attempt"] < 1 for r in rows):
        raise ValueError("invalid_attempt_number")
    closed = options.get("closed") is True
    strata = {}
    for field in options.get("group_by", DIMENSIONS):
        if field not in (*DIMENSIONS, "phase", "arm"):
            raise ValueError("unknown_stratification")
        groups = defaultdict(list)
        for r in rows:
            groups[str(r.get(field) or "unknown")].append(r)
        strata[field] = {
            k: {
                "attempts": len(g),
                "states": dict(Counter(t.get("state", "unknown") for t in g)),
                "accepted": _outcomes([_decision(t) for t in g], closed),
                "dft_core_hours": _stats(g, "dft_core_hours"),
            }
            for k, g in groups.items()
        }
    reuse = _unique(options.get("reuse", []), ("demand_id",))
    queue = defaultdict(list)
    for r in rows:
        queue[r["system_id"]].append(r)
    replacements = {
        r["demand_id"]: r
        for r in reuse
        if all(r.get(k) is True for k in ("verified", "eligible", "replaced"))
        and r.get("result_id")
    }
    queue_totals = [
        {
            k: sum(r[k] for r in g) if all(r.get(k) is not None for r in g) else None
            for k in ("queue_count", "queue_s")
        }
        for g in queue.values()
    ]
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r.get("phase", "unknown"), "retry" if r["attempt"] > 1 else "initial")].append(r)
    selected = {}
    if "focus_system_ids" in options:
        ids = options["focus_system_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(key, str) or not key for key in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("focus_system_ids_requires_unique_nonempty_ids")
        selected["focused_attempts"] = {
            key: {
                "attempts": len(queue.get(key, [])),
                "cost_status": "observed" if key in queue else "missing_receipts",
                "costs": {
                    metric: _stats(queue.get(key, []), metric)
                    for metric in ("dft_core_hours", "gpu_hours", "mcp_s")
                },
                "states": dict(
                    Counter(row.get("state") or "unknown" for row in queue.get(key, []))
                ),
            }
            for key in ids
        }
    return {
        "version": "observed-cost.v1",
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
        **summarize(rows, closed),
        **selected,
        "by": strata,
        "resource_breakdown": [
            {"phase": phase, "kind": kind, "costs": {k: _stats(g, k) for k in COSTS}}
            for (phase, kind), g in buckets.items()
        ],
        "queue_per_system": {k: _stats(queue_totals, k) for k in ("queue_count", "queue_s")},
        "queue_history": [
            {"system_id": r["system_id"], "attempt": r["attempt"], "episodes": r["queue_episodes"]}
            for r in rows
            if "queue_episodes" in r
        ],
        "timeline": _timeline(options.get("intervals", [])),
        "diagnostics": _anomalies(options.get("events", [])),
        "repairs": _repair_summary(options.get("repairs", []), closed),
        "reuse": _outcomes(
            [
                r.get("replaced")
                if r.get("verified") is True
                else False
                if r.get("verified") is False
                else None
                for r in reuse
                if r.get("eligible") is True
            ],
            closed,
        ),
    }
