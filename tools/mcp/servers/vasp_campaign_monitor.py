"""Read-only VASP campaign monitoring and queue aggregation."""

from __future__ import annotations

from pathlib import Path

from chem_compute_core.slurm_queue import SLURM_TERMINAL_STATES
from chem_mcp_shared import JsonDict, normalize_remote_target, optional_string


def monitor_vasp_campaign_readonly(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_classification import classify_vasp_campaign_dag
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    skip_scheduler = arguments.get("include_scheduler_state") is False
    if skip_scheduler:
        target = (normalize_remote_target(optional_string(arguments.get("target")))
                  if is_remote_backend(resolve_vasp_backend(arguments)) else None)
        queue = {"status": "not_requested", "jobs": []}
        nodes = {"status": "not_requested", "nodes": []}
    else:
        target = normalize_remote_target(optional_string(arguments.get("target")))
        queue, nodes = _scheduler_snapshot(arguments, target)
    dag = classify_vasp_campaign_dag(
        {**arguments, "include_scheduler_state": not skip_scheduler},
        scheduler_jobs=queue["jobs"] if queue.get("status") == "ok" else [],
    )
    return dag if dag.get("status") == "BLOCK" else _monitor_result(dag, target, queue, nodes)


def _scheduler_snapshot(arguments: JsonDict, target: str) -> tuple[JsonDict, JsonDict]:
    from servers import remote_cluster

    queue = remote_cluster.remote_slurm_queue(
        {
            "target": target,
            "fixture_stdout": arguments.get("fixture_squeue_stdout"),
            "workdir_prefix": optional_string(arguments.get("project_root")) or "",
            "timeout_seconds": int(arguments.get("scheduler_timeout_seconds") or 30),
        }
    )
    nodes = remote_cluster.remote_node_status(
        {
            "target": target,
            "fixture_stdout": arguments.get("fixture_sinfo_stdout"),
            "dedupe": True,
            "full_node_only": False,
        }
    )
    return queue, nodes


def _monitor_result(dag: JsonDict, target: str | None, queue: JsonDict, nodes: JsonDict) -> JsonDict:
    failures = collect_vasp_campaign_failures(dag)
    idle_nodes = [
        str(node.get("node"))
        for node in nodes.get("nodes", [])
        if node.get("eligible_for_full_node_submit") is True
    ]
    # Keep the stage and job populations separate. A queue can include jobs
    # outside the manifest or multiple attempts for one stage.
    queue_view = {"status": queue.get("status"), "jobs": queue.get("jobs", [])}
    if queue.get("status") != "not_requested":
        queue_view.update(completeness=queue.get("completeness"),
                          summary=queue_jobs_to_vasp_task_state_summary(queue_view["jobs"]))
    dag["summary"] = {"running_pending": 0, "not_started": 0, **(dag.get("summary") or {})}
    return {
        "status": dag.get("status", "ok"),
        "backend": dag["backend"],
        "target": target,
        "side_effect_level": "P3_remote_read" if target is not None else "P0_readonly",
        "queue": queue_view,
        "nodes": {"status": nodes.get("status"), "nodes": nodes.get("nodes", [])},
        "idle_nodes": idle_nodes,
        "campaign_classification": dag,
        "stage_dag": dag,
        "recent_failures": failures,
        "relaxation_attention": _relaxation_attention(dag),
        "mcp_warnings": monitor_vasp_warnings(queue, nodes, dag),
        "can_promote_to_success": False,
    }


def queue_jobs_to_vasp_task_state_summary(jobs: list[JsonDict]) -> JsonDict:
    summary = {
        "awaiting_review": 0,
        "running": 0,
        "pending": 0,
        "running_pending": 0,
    }
    for job in jobs:
        state = str(job.get("state") or job.get("job_state") or "").upper()
        if state in {"RUNNING", "R"}:
            summary["running"] += 1
        elif state in {"PENDING", "PD"}:
            summary["pending"] += 1
        elif state in SLURM_TERMINAL_STATES or state == "CD":
            summary["awaiting_review"] += 1
        elif state:
            summary["running_pending"] += 1
    return summary


def collect_vasp_campaign_failures(dag: JsonDict) -> list[JsonDict]:
    failures = []
    for task in dag.get("tasks", []):
        for stage in task.get("stages", []):
            failure = stage.get("failure")
            if not failure or failure.get("failure_family") in {None, "none", "unknown"}:
                continue
            failures.append(
                {
                    "task": task.get("name"),
                    "stage": stage.get("stage"),
                    "workdir": stage.get("workdir"),
                    **failure,
                }
            )
    return failures


def monitor_vasp_warnings(queue: JsonDict, nodes: JsonDict, dag: JsonDict) -> list[str]:
    warnings = []
    if queue.get("status") not in {"ok", "no_jobs", "not_requested"}:
        warnings.append("queue_probe_failed")
    if nodes.get("status") not in {"ok", "not_requested", None}:
        warnings.append("node_probe_failed")
    if not dag.get("tasks"):
        warnings.append("campaign_has_no_tasks")
    return warnings

def _relaxation_attention(dag: JsonDict) -> JsonDict:
    """Prioritize manual review, never change scheduling or convergence."""
    from chem_compute_vasp.diagnostic_trends import _force_trend, single_recent_rebound

    review: list[JsonDict] = []
    limited = observe = 0
    for task in dag.get("tasks", []):
        for stage in task.get("stages", []):
            if stage["state"] in {"pending", "finished", "missing", "ready"}:
                continue
            if stage["task_family"] not in {"relax", "adsorption", "slab", "cell_relax", "generic"}:
                continue
            metrics = stage.get("metrics") or {}
            rows = metrics.get("recent_force_cycles", [])
            conflict = metrics.get("ionic_stop_conflict")
            if not rows and not conflict:
                continue
            history = [
                {"step": r[0], "ionic_iteration": r[0], "active_max_force_ev_per_ang": r[1]}
                for r in rows
            ]
            trend = _force_trend(history, "active_max_force_ev_per_ang") or {}
            label = trend.get("label", "unknown")
            threshold = metrics.get("executed_ediffg", metrics.get("ediffg"))
            failures = sum(r[2] is False for r in rows)
            reason = conflict
            if not reason and failures:
                reason = "explicit_scf_failure"
            if (not reason and threshold is not None and threshold < 0 and label in {"flat", "up"}
                    and rows[-1][1] > -threshold and not single_recent_rebound([r[1] for r in rows])):
                reason = "alternating_active_force" if trend["alternating_last_five"] else "active_force_not_declining"
            if not reason:
                if label == "unknown":
                    limited += 1
                else:
                    observe += 1
                continue
            limit = metrics.get("cycle_nelm")
            item: JsonDict = {
                "task": task.get("name"), "stage": stage["stage"], "workdir": stage["workdir"],
                "state": stage["state"], "scheduler_state": stage.get("scheduler_state"),
                "reason": reason, "observed_steps": len(rows),
                "active_force_trend": label, "ediffg": threshold,
                "active_max_force_ev_per_ang": metrics.get("active_max_force_ev_per_ang"),
                "scf_failures": failures, "scf_unknown": sum(r[2] is None for r in rows),
                "nelm": limit, "nelm_source": metrics.get("cycle_nelm_source"),
                "nelm_contacts": sum(r[3] == limit for r in rows) if limit else None,
            }
            if dag["backend"] == "local" and Path(stage["workdir"]).is_absolute():
                item["review_request"] = {
                    "server": "vasp", "tool": "vasp_recovery_advice",
                    "arguments": {"workdir": stage["workdir"], "compact": True},
                }
            review.append(item)
    return {
        "advisory_only": True, "scope": "terminal_conflicts_or_last_five_contiguous_force_tables_in_tail",
        "review_count": len(review), "review": review,
        "limited_history_count": limited, "observe_count": observe,
    }
