"""Read-only VASP campaign monitoring and queue aggregation."""

from __future__ import annotations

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
