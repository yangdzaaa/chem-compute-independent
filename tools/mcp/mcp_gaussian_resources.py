"""Gaussian resources over existing execution ports."""
from __future__ import annotations

import re
import time
from pathlib import Path

from chem_compute_core.slurm_queue import (
    SLURM_TERMINAL_STATES,
    idle_cpu_upper_bound,
    workdir_conflict_reason,
)
from chem_compute_ops.project_authorization_scope import parse_resource_memory_mb
from chem_compute_ops.remote_observation import complete_remote_receipt
from chem_mcp_shared import JsonDict
from mcp_loader import get_remote_cluster_handlers as get_remote_cluster_handlers
from mcp_operation_values import execution_status_ok as execution_status_ok
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import positive_int as positive_int
from servers.slurm_node_memory import MEMORY_EXCEEDED, node_memory_request


def gaussian_allocated_cpus(resources: JsonDict, *, default: int = 0) -> int:
    for key in ("slurm_allocated_cpus", "cpus_per_task", "cpus"):
        if cpus := positive_int(resources.get(key), default=0):
            return cpus
    return default


def validate_gaussian_resource_contract(resources_value: object, *, default_cpus: int = 0) -> JsonDict:
    if resources_value is None:
        return {
            "status": "PASS",
            "resources": {},
            "consumed_fields": [],
            "blockers": [],
        }
    if not isinstance(resources_value, dict):
        return {
            "status": "BLOCK",
            "blockers": ["resources_must_be_object"],
            "received_type": type(resources_value).__name__,
        }
    allowed = {
        "nodes",
        "ntasks",
        "cpus_per_task",
        "cpus",
        "nprocshared",
        "slurm_allocated_cpus",
        "gaussian_nprocshared",
        "mem",
        "memory",
        "mem_per_cpu",
        "walltime",
        "time",
        "partition",
        "nodelist",
        "node",
        "req_node_list",
        "exclusive",
        "account",
        "qos",
        "constraint",
        "reservation",
        "dependency",
        "gres",
        "licenses",
        "mail_user",
        "mail_type",
        "export",
        "nice",
        "comment",
        "output",
        "error",
    }
    normalized_resources = dict(resources_value)
    requested_node = optional_string(
        resources_value.get("nodelist")
        or resources_value.get("req_node_list")
        or resources_value.get("node")
    )
    if requested_node:
        normalized_resources["nodelist"] = requested_node
    unknown = sorted(str(key) for key in resources_value if str(key) not in allowed)
    blockers = ["unknown_resource_fields"] if unknown else []
    warnings: list[str] = []
    if any(any(char.isspace() for char in str(resources_value.get(key, "")))
           for key in ("mem", "memory", "mem_per_cpu")):
        blockers.append("invalid_memory")
    try:
        node_memory_request(resources_value)
    except ValueError as exc:
        blockers.append(str(exc))
    else:
        if "mem" in resources_value and "memory" in resources_value:
            warnings.append("equivalent_memory_aliases_normalized")
    if any(resources_value.get(key, 1) != 1 for key in ("nodes", "ntasks")):
        blockers.append("gaussian_requires_single_node_single_task")
    if len({str(resources_value[key]) for key in ("cpus_per_task", "slurm_allocated_cpus", "cpus")
            if key in resources_value}) > 1:
        blockers.append("conflicting_allocated_cpu_aliases")
    if len({str(resources_value[key]).strip() for key in ("node", "nodelist", "req_node_list")
            if resources_value.get(key)}) > 1:
        blockers.append("conflicting_node_aliases")
    cpus = gaussian_allocated_cpus(resources_value, default=default_cpus)
    nproc = positive_int(resources_value.get("nprocshared"), default=0)
    gaussian_nproc = positive_int(resources_value.get("gaussian_nprocshared"), default=0)
    if nproc and gaussian_nproc and nproc != gaussian_nproc:
        blockers.append("conflicting_nprocshared_aliases")
    if gaussian_nproc:
        nproc = gaussian_nproc
    if cpus and nproc and nproc > cpus:
        blockers.append("nprocshared_exceeds_cpus_per_task")
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "resources": normalized_resources,
        "consumed_fields": sorted(str(key) for key in normalized_resources if str(key) in allowed),
        "unknown_fields": unknown,
        "warnings": warnings,
        "blockers": blockers,
    }


def _gaussian_cpu_availability(row: JsonDict) -> tuple[int, int | None, int | None]:
    """Use %C as a ceiling only when reserved-core accounting is unavailable."""
    nominal = positive_int(row.get("cpus"), default=0)
    effective = row.get("effective_cpus")
    capacity = min(nominal, effective) if type(effective) is int else nominal
    idle = row.get("schedulable_idle_cpus")
    ceiling = idle_cpu_upper_bound(row.get("cpu_state"), nominal, capacity)
    if type(idle) is int and 0 <= idle <= capacity and (ceiling is None or idle <= ceiling):
        return capacity, idle, idle
    return capacity, None, ceiling


def select_gaussian_submit_node(
    arguments: JsonDict, *, backend: str, target: str, family: str,
    scheduler_snapshot: tuple[list[JsonDict], list[JsonDict], JsonDict] | None = None,
) -> JsonDict:
    resource_policy = gaussian_submit_resource_policy(family)
    authorized_nodes = [str(node) for node in arguments.get("authorized_nodes") or [] if str(node)]
    if not authorized_nodes:
        return {
            "status": "blocked",
            "blockers": ["authorized_nodes_required"],
            "reason": "Gaussian submission requires an explicit authorized node whitelist",
            "resource_policy": resource_policy,
        }
    contract = validate_gaussian_resource_contract(arguments.get("resources"))
    if contract["blockers"]:
        return {"status": "blocked", "blockers": contract["blockers"], "resource_policy": resource_policy}
    resources = contract["resources"]
    pinned = resources.get("nodelist")
    if pinned and pinned not in authorized_nodes:
        return {"status": "blocked", "blockers": ["requested_node_not_authorized"]}
    memory = node_memory_request(resources)
    node_rows, queue_rows, execution = scheduler_snapshot or collect_gaussian_scheduler_snapshot(
        arguments, backend, target
    )
    authorized = set(authorized_nodes)
    if execution.get("node_complete") is False or ("node_status" in execution and not complete_remote_receipt(
        execution.get("node_status") or {}, allow_fixture=True, require_exit_code=False
    )):
        return {"status": "blocked", "blockers": ["scheduler_observation_failed"], "execution": execution}
    from servers.remote_cluster import active_jobs_by_node, node_partitions, submission_node_rows

    active_by_node = active_jobs_by_node(queue_rows, authorized)
    requested = resources.get("partition")
    requested_cpus = gaussian_allocated_cpus(resources)
    partitions = set(str(requested).split(",") if requested else arguments.get("partition_candidates") or [])
    candidates = []
    rejected_memory = {}
    queue_allowed = arguments.get("queue_allowed") is True or arguments.get("allow_pending") is True
    for row in submission_node_rows(node_rows):
        node = str(row.get("node") or "")
        if node not in authorized or (pinned and node != pinned):
            continue
        state = str(row.get("state") or "").lower()
        if state not in {"idle", "mix", "mixed"} and not (queue_allowed and state in {"alloc", "allocated"}):
            continue
        cpus, idle, upper_bound = _gaussian_cpu_availability(row)
        if cpus <= 0 or requested_cpus > cpus:
            continue
        pending = (
            "alloc" in state or upper_bound is None or upper_bound < (requested_cpus or cpus)
            or (bool(resources.get("exclusive")) and state != "idle")
        )
        state_score = 0 if "idle" in state else 1 if "mix" in state else 2
        if "alloc" in state:
            state_score = 3
        queue_penalty = active_by_node.get(node, 0)
        cpu_shortfall = max(0, int(resource_policy["min_cpus"]) - cpus)
        eligible_partitions = node_partitions(row)
        if eligible_partitions is not None and (
            not eligible_partitions or (partitions and partitions.isdisjoint(eligible_partitions))
        ):
            continue
        check = memory.check(row, requested_cpus or cpus)
        if check["memory_capacity"] == "insufficient":
            rejected_memory[node] = check
            continue
        if pending and not queue_allowed:
            continue
        candidates.append(
            {
                **check,
                "node": node,
                "state": state,
                "cpus": cpus,
                "cpu_state": row.get("cpu_state"),
                "effective_cpus": row.get("effective_cpus"),
                "schedulable_idle_cpus": idle,
                "cpu_availability": "queue_only" if pending else "unverified" if idle is None else "sufficient",
                "pending_submission": pending,
                "eligible_partitions": eligible_partitions or [],
                "partition_evidence": "unknown" if eligible_partitions is None else "observed",
                "active_jobs": queue_penalty,
                "cpu_shortfall": cpu_shortfall,
                "score": state_score * 10000 + queue_penalty * 1000 + cpu_shortfall * 500 - cpus,
            }
        )
    if not candidates:
        if queue_allowed and not node_rows and execution.get("status") in {"fixture", "missing_fixture"}:
            fallback_node = pinned or authorized_nodes[0]
            cpus = gaussian_allocated_cpus(
                resources,
                default=positive_int(resources.get("gaussian_nprocshared"), default=32),
            )
            check = memory.check({}, cpus)
            selected = {
                **check,
                "node": fallback_node,
                "state": "queue_allowed",
                "cpus": cpus,
                "cpu_state": None,
                "active_jobs": active_by_node.get(fallback_node, 0),
                "cpu_shortfall": max(0, int(resource_policy["min_cpus"]) - cpus),
                "score": 999999,
            }
            partition = select_gaussian_partition(arguments, selected, resource_policy)
            return {
                "status": "ok",
                "node": fallback_node,
                "partition": partition,
                "authorized_nodes": authorized_nodes,
                "candidates": [selected],
                "resource_policy": resource_policy,
                "execution": execution,
                "queue_allowed": True,
                "pending_submission": True,
                **check,
                "reason": "selected authorized node for explicit Slurm queue submission",
            }
        return {
            "status": "blocked",
            "blockers": [MEMORY_EXCEEDED] if rejected_memory else ["no_authorized_idle_or_mixed_node"],
            "memory_rejections": rejected_memory,
            "authorized_nodes": authorized_nodes,
            "nodes": node_rows,
            "queue": queue_rows,
            "execution": execution,
            "resource_policy": resource_policy,
        }
    # Runtime defaults come from the first candidate, so order the returned list too.
    candidates.sort(key=lambda row: (
        row["pending_submission"], row["memory_capacity"] == "unknown",
        row["cpu_availability"] == "unverified", row["partition_evidence"] == "unknown",
        row["score"], str(row["node"]),
    ))
    selected = candidates[0]
    partition = select_gaussian_partition(arguments, selected, resource_policy)
    return {
        "status": "ok",
        "node": selected["node"],
        "partition": partition,
        "authorized_nodes": authorized_nodes,
        "candidates": candidates,
        "resource_policy": resource_policy,
        "queue_allowed": queue_allowed,
        "pending_submission": selected["pending_submission"],
        "cpu_availability": selected["cpu_availability"],
        **memory.check(selected, requested_cpus or selected["cpus"]),
        "memory_rejections": rejected_memory,
        "execution": execution,
        "reason": (
            f"selected {selected['node']} because it is {selected['state']} within the "
            f"authorized whitelist with {selected['active_jobs']} active queued jobs; "
            f"{family} policy priority is {resource_policy['priority_class']}"
        ),
    }


def collect_gaussian_scheduler_snapshot(
    arguments: JsonDict, backend: str, target: str
) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    handlers = get_remote_cluster_handlers()
    if arguments.get("fixture_sinfo_stdout") is not None:
        return handlers.submission_scheduler_fixture(arguments)
    if backend != "remote":
        return [], [], {"status": "missing_fixture"}
    from servers.remote_cluster import submission_node_snapshot_complete

    node_payload = handlers.remote_node_status({"target": target})
    queue_payload = handlers.remote_slurm_queue({"target": target})
    return (
        list(node_payload.get("nodes") or []),
        list(queue_payload.get("jobs") or []),
        {"node_status": node_payload.get("execution"), "queue": queue_payload.get("execution"),
         "node_complete": submission_node_snapshot_complete(node_payload),
         "queue_complete": queue_payload.get("status") in {"ok", "no_jobs"}
         and queue_payload.get("completeness") == "complete"},
    )


def gaussian_submit_resource_policy(family: str) -> JsonDict:
    policies: dict[str, JsonDict] = {
        "sp": {"priority_class": "standard", "default_walltime": "04:00:00", "min_cpus": 16},
        "opt": {"priority_class": "standard", "default_walltime": "12:00:00", "min_cpus": 32},
        "freq": {"priority_class": "standard", "default_walltime": "08:00:00", "min_cpus": 32},
        "opt_freq": {"priority_class": "expensive", "default_walltime": "24:00:00", "min_cpus": 32},
        "ts": {"priority_class": "expensive", "default_walltime": "24:00:00", "min_cpus": 32},
        "irc": {"priority_class": "expensive", "default_walltime": "24:00:00", "min_cpus": 32},
        "scan": {"priority_class": "expensive", "default_walltime": "24:00:00", "min_cpus": 32},
        "td_dft": {"priority_class": "standard", "default_walltime": "12:00:00", "min_cpus": 32},
        "oniom": {"priority_class": "expensive", "default_walltime": "36:00:00", "min_cpus": 32},
    }
    policy = dict(policies.get(family, policies["opt"]))
    policy["family"] = family
    policy["partition_preferences"] = ["104cores", "64cores", "52cores2", "52cores1", "compute"]
    return policy


def select_gaussian_partition(arguments: JsonDict, selected: JsonDict, policy: JsonDict) -> str:
    resources = dict(arguments.get("resources") or {})
    eligible = [
        str(partition) for partition in selected.get("eligible_partitions") or [] if str(partition)
    ]
    if resources.get("partition"):
        requested = str(resources["partition"])
        if eligible and set(requested.split(",")).isdisjoint(eligible):
            raise ValueError(
                f"selected node {selected.get('node')} is not eligible for partition {requested}"
            )
        return ",".join(p for p in requested.split(",") if p in eligible) if eligible else requested
    candidates = [str(partition) for partition in arguments.get("partition_candidates") or []]
    if candidates:
        if eligible:
            for candidate in candidates:
                if candidate in eligible:
                    return candidate
            raise ValueError(
                f"selected node {selected.get('node')} has no requested eligible partition"
            )
        return candidates[0]
    for partition in policy["partition_preferences"]:
        if partition in eligible:
            return partition
    if eligible:
        return eligible[0]
    cpus = positive_int(selected.get("cpus"), default=0)
    for partition in policy["partition_preferences"]:
        if partition == "104cores" and cpus >= 104:
            return partition
        if partition == "64cores" and cpus >= 64:
            return partition
        if partition.startswith("52cores") and cpus >= 52:
            return partition
    return "compute"


def gaussian_active_workdir_conflict(
    arguments: JsonDict, *, backend: str, target: str, resolved_workdir: str,
    scheduler_snapshot: tuple[list[JsonDict], list[JsonDict], JsonDict] | None = None,
) -> JsonDict:
    if backend not in {"remote", "local"}:
        return {"status": "PASS", "blockers": [], "reason": "unsupported_backend_skipped"}
    _, queue_rows, execution = scheduler_snapshot or collect_gaussian_scheduler_snapshot(arguments, backend, target)
    if execution.get("status") == "missing_fixture":
        return {"status": "PASS", "blockers": [], "execution": execution}
    conflicts = []
    for job in queue_rows:
        if target and job.get("target") and job["target"] != target:
            continue
        if str(job.get("state") or "").upper() in SLURM_TERMINAL_STATES:
            continue
        reason = workdir_conflict_reason(resolved_workdir, str(job.get("workdir") or ""))
        if reason:
            conflicts.append({**job, "match_reason": reason})
    blockers = []
    if any(job["match_reason"] == "same_workdir" for job in conflicts):
        blockers.append("active_job_for_workdir")
    if any(job["match_reason"] == "workdir_ambiguous" for job in conflicts):
        blockers.append("scheduler_workdir_ambiguous")
    if not execution_status_ok(execution):
        blockers.append("queue_snapshot_unavailable")
    return {
        "status": "BLOCK" if blockers else "PASS",
        "workdir": resolved_workdir,
        "conflicts": conflicts,
        "execution": execution,
        "blockers": blockers,
    }


def parse_memory_to_mb(value: str) -> float | None:
    return parse_resource_memory_mb(value)


def gaussian_node_resource_catalog(overrides: object) -> dict[str, JsonDict]:
    catalog: dict[str, JsonDict] = {
        "48": {
            "partition": "48cores",
            "cpus_per_task": 48,
            "exclusive": True,
            "memory": "110GB",
            "nprocshared": 48,
        },
        "52": {
            "partition": "52cores",
            "cpus_per_task": 52,
            "exclusive": True,
            "memory": "120GB",
            "nprocshared": 52,
        },
        "64": {
            "partition": "64cores",
            "cpus_per_task": 64,
            "exclusive": True,
            "memory": "160GB",
            "nprocshared": 64,
        },
        "104": {
            "partition": "104cores",
            "cpus_per_task": 104,
            "exclusive": True,
            "memory": "240GB",
            "nprocshared": 64,
        },
    }
    if isinstance(overrides, dict):
        for key, value in overrides.items():
            normalized = str(key).replace("cores", "").strip()
            if isinstance(value, dict):
                base = dict(catalog.get(normalized, {}))
                if "mem" in value and "memory" not in value:
                    base.pop("memory", None)
                if "cpus" in value and "cpus_per_task" not in value:
                    base.pop("cpus_per_task", None)
                base.update(value)
                catalog[normalized] = normalize_gaussian_resource_block(base)
    return {key: normalize_gaussian_resource_block(value) for key, value in catalog.items()}


def normalize_gaussian_resource_block(value: JsonDict) -> JsonDict:
    partition = str(value.get("partition") or "")
    cpus = positive_int(
        value.get("cpus_per_task") or value.get("cpus") or value.get("ntasks"), default=1
    )
    nproc = positive_int(value.get("nprocshared") or cpus, default=cpus)
    memory = str(value.get("memory") or value.get("mem") or "")
    return {
        "partition": partition,
        "cpus_per_task": cpus,
        "exclusive": bool(value.get("exclusive", True)),
        "memory": memory,
        "nprocshared": nproc,
    }


def adapt_gaussian_resource_payload(payload: object, resources: JsonDict) -> object:
    if isinstance(payload, dict):
        adapted = {}
        for key, value in payload.items():
            lower = str(key).lower()
            if lower in {"partition", "queue"}:
                adapted[key] = resources["partition"]
            elif lower in {"cpus_per_task", "cpus", "slurm_allocated_cpus"}:
                adapted[key] = resources["cpus_per_task"]
            elif lower == "ntasks":
                adapted[key] = 1
            elif lower in {"exclusive"}:
                adapted[key] = resources["exclusive"]
            elif lower in {"memory", "mem"}:
                adapted[key] = resources["memory"]
            elif lower == "mem_per_cpu":
                adapted["mem"] = resources["memory"]
            elif lower in {"nprocshared", "gaussian_nprocshared", "nproc", "%nprocshared"}:
                adapted[key] = resources["nprocshared"]
            elif lower in {
                "resources",
                "resource",
                "resource_block",
                "scheduler_resources",
            } and isinstance(value, dict):
                nested = dict(adapt_gaussian_resource_payload(value, resources))
                nested.update(resources)
                adapted[key] = nested
            else:
                adapted[key] = adapt_gaussian_resource_payload(value, resources)
        return adapted
    if isinstance(payload, list):
        return [adapt_gaussian_resource_payload(item, resources) for item in payload]
    if isinstance(payload, str):
        return adapt_gaussian_resource_text(payload, resources)
    return payload


def adapt_gaussian_resource_text(text: str, resources: JsonDict) -> str:
    # Partition-like text also occurs in filenames, paths and provenance.
    # Restrict edits to resource directives in the generated variant.
    directives = {
        r"#SBATCH[ \t]+-p[ \t]+\S+": f"#SBATCH -p {resources['partition']}",
        r"#SBATCH[ \t]+--partition[= \t]+\S+": f"#SBATCH --partition={resources['partition']}",
        r"#SBATCH[ \t]+(?:--cpus-per-task|-c)[= \t]+\d+": f"#SBATCH --cpus-per-task={resources['cpus_per_task']}",
        r"#SBATCH[ \t]+(?:--ntasks|-n)[= \t]+\d+": "#SBATCH --ntasks=1",
        r"#SBATCH[ \t]+--mem(?:-per-cpu)?[= \t]+\S+": f"#SBATCH --mem={resources['memory']}",
        r"(?i:%nprocshared)[ \t]*=[ \t]*\d+": f"%nprocshared={resources['nprocshared']}",
        r"(?i:%mem)[ \t]*=[ \t]*\S+": f"%mem={resources['memory']}",
    }
    for pattern, replacement in directives.items():
        text = re.sub(r"(?m)^[ \t]*" + pattern, lambda _, value=replacement: value, text)
    return text


def inject_gaussian_resource_provenance(
    payload: object, *, node_class: str, resources: JsonDict, source_path: Path
) -> object:
    if not isinstance(payload, dict):
        return payload
    adapted = dict(payload)
    provenance = dict(adapted.get("chem_compute_resource_adaptation") or {})
    provenance.update(
        {
            "schema_version": "chem_compute_gaussian_node_resource_adaptation.v1",
            "node_class": node_class,
            "resources": resources,
            "source_path": str(source_path),
            "adapted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scheduler_completed": False,
            "gaussian_normal_termination": None,
            "scientific_gate_status": "unknown",
            "publication_ready": False,
            "can_promote_to_success": False,
        }
    )
    adapted["chem_compute_resource_adaptation"] = provenance
    return adapted
