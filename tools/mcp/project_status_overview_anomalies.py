"""Explain anomalies using the scheduler, engine and monitor evidence in one row."""

ANOMALY_REASONS = (
    "scheduler_failure",
    "scheduler_unknown",
    "terminal_unconfirmed",
    "terminal_output_unavailable",
    "dependency_unsatisfied",
    "binding_conflict",
    "engine_error",
    "startup_symptom",
    "progress_unavailable",
    "electronic_convergence_unconfirmed",
    "force_criterion_not_met",
    "scf_unhealthy",
    "ionic_stalled",
    "structure_review",
    "output_stale",
    "walltime_risk",
    "monitor_unhealthy",
    "evidence_stale",
    "evidence_conflict",
)


def anomaly_reasons(row):
    status = row["status"]
    if status == "pending" and not (
        row.get("reason") == "DependencyNeverSatisfied"
        or row.get("identity") == "mismatch"
        or row.get("monitor_health")
        or row.get("anomalies")
    ):
        return ()
    reasons = []
    if row.get("classification_state") in {"scf_unhealthy", "ionic_stalled", "structure_review"}:
        reasons.append(row["classification_state"])
    for signal in ("output_stale", "walltime_risk"):
        if signal in (row.get("inspection_blockers") or ()):
            reasons.append(signal)
    if status in {"failed", "cancelled"}:
        reasons.append("scheduler_failure")
    if status == "unknown":
        reasons.append("scheduler_unknown")
    # OSZICAR can show progress even when the final OUTCAR is unavailable.
    # Do not infer a missing file from a scheduler-only read or a running job.
    if (status == "completed" and row.get("scheduler_terminal_confirmed")
            and row.get("identity") == "matched" and not row.get("neb_progress")
            and "outcar_unavailable" in (row.get("inspection_blockers") or ())):
        reasons.append("terminal_output_unavailable")
    if row.get("terminal_unconfirmed"):
        reasons.append("terminal_unconfirmed")
    if row.get("reason") == "DependencyNeverSatisfied":
        reasons.append("dependency_unsatisfied")
    if row.get("identity") == "mismatch":
        reasons.append("binding_conflict")
    progress = row.get("progress") or {}
    if (
        progress.get("error_observed")
        or progress.get("error_markers")
        or progress.get("status") == "engine_error"
    ):
        reasons.append("engine_error")
    if (row.get("engine_evidence") or {}).get("startup_symptoms"):
        reasons.append("startup_symptom")
    if (status == "running" or row.get("engine_evidence")) and row.get(
        "progress_status"
    ) == "unavailable":
        reasons.append("progress_unavailable")
    numerical = row.get("numerical_evidence") or {}
    if (
        row.get("scheduler_terminal_confirmed")
        and numerical.get("electronic_status") == "criterion_not_confirmed"
    ):
        reasons.append("electronic_convergence_unconfirmed")
    if numerical.get("force_criterion_status") == "criterion_not_met_at_terminal_output":
        reasons.append("force_criterion_not_met")
    monitor = row.get("monitor_health") or {}
    if monitor.get("status") == "overdue" or monitor.get("worker_status") in {
        "failed",
        "interrupted",
    }:
        reasons.append("monitor_unhealthy")
    raw = row.get("anomalies") or ()
    if "progress_output_predates_allocation" in raw:
        reasons.append("evidence_stale")
    if any(code != "progress_output_predates_allocation" for code in raw):
        reasons.append("evidence_conflict")
    return reasons


def reason_unconfirmed(reason, row):
    status = row["status"]
    if status == "unknown" or row.get("identity") != "matched":
        return True
    if reason in {"scf_unhealthy", "ionic_stalled", "structure_review", "output_stale", "walltime_risk"}:
        return row.get("inspection_status") != "observed" or (
            reason == "structure_review" and
            ((row.get("inspection") or {}).get("structure") or {}).get("status") != "intact"
        )
    if reason == "terminal_output_unavailable":
        return row.get("inspection_status") != "observed" or status != "completed"
    if reason == "engine_error":
        if row.get("engine_evidence"):
            return (row.get("progress") or {}).get("termination_observed") is not True
        return row.get("progress_status") != "observed"
    if reason == "startup_symptom":
        return row["status"] in {"failed", "cancelled"} and not any(
            source.get("name") == "stderr" and source.get("status") == "observed"
            for source in (row.get("engine_evidence") or {}).get("files", [])
        )
    if reason == "monitor_unhealthy":
        health = row.get("monitor_health") or {}
        return health.get("status") != "recent"
    numerical = row.get("numerical_evidence") or {}
    if reason == "electronic_convergence_unconfirmed":
        return numerical.get("electronic_status", "unknown") == "unknown"
    if reason == "force_criterion_not_met":
        return numerical.get("force_criterion_status", "unknown") in {
            "unknown",
            "last_complete_step_only",
        }
    if reason == "dependency_unsatisfied":
        return status == "pending" and row.get("dependency_status") != "none"
    if reason == "evidence_stale":
        return row.get("progress_status") != "observed"
    if reason == "evidence_conflict":
        return row.get("scheduler_source") != "slurm_snapshot"
    if reason == "scheduler_failure":
        return row.get("scheduler_terminal_confirmed") is not True
    return False
