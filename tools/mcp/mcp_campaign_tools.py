"""Existing frozen campaign ledger resource and dependency tool adapters."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from chem_compute_core.recovery_receipts import (
    completion_receipt_blockers,
    submission_requires_reconciliation,
)
from chem_compute_core.slurm_queue import idle_cpu_upper_bound
from chem_mcp_shared import JsonDict
from mcp_operation_values import optional_string as optional_string
from mcp_text_input_hygiene import relative_path_or_name, sha256_file


def _task_text(value: object) -> str | None:
    return optional_string(value) if isinstance(value, str) else None


def _release_issue(task: JsonDict) -> str | None:
    gate = task.get("gate")
    if gate is not None and not isinstance(gate, dict):
        return "invalid_task_gate"
    if task.get("blockers") or (gate or {}).get("blockers"):
        return "task_has_blockers"
    for value in (task.get("gate_status"), (gate or {}).get("status")):
        if value is not None and str(value).strip().upper() not in {"PASS", "PASS_WITH_CAVEAT", "PENDING"}:
            return "task_gate_not_ready"
    return None


def _duplicate_task_ids(tasks: list[JsonDict]) -> set[str]:
    counts = Counter(_task_text(t.get("task_id")) for t in tasks)
    return {key for key, count in counts.items() if key and count > 1}


def _task_index(tasks: list[JsonDict]) -> tuple[dict[str, JsonDict], set[str]]:
    duplicates = _duplicate_task_ids(tasks)
    # A later row cannot establish which execution of the same ID is authoritative.
    return {
        key: task for task in tasks
        if (key := _task_text(task.get("task_id"))) and key not in duplicates
    }, duplicates


def chem_compute_campaign_validate_ledger(arguments: JsonDict) -> JsonDict:
    ledger = dict(arguments.get("ledger") or {})
    items = ledger.get("tasks", [])
    if not isinstance(items, list):
        return {"status": "BLOCK", "blockers": ["invalid_task_list"], "ready_task_ids": [],
                "can_promote_to_success": False}
    tasks = [item if isinstance(item, dict) else {} for item in items]
    required = ["task_id", "engine", "workdir", "state"]
    task_by_id, duplicates = _task_index(tasks)
    findings: list[JsonDict] = []
    ready_task_ids: list[str] = []
    blocked_tasks: list[JsonDict] = []
    terminal_states = {"COMPLETED", "DONE", "CLOSED"}
    ready_states = {"STAGED", "READY", "PREPARED"}
    known_states = ready_states | terminal_states | {
        "PENDING",
        "SUBMITTED",
        "CONFIGURING",
        "RUNNING",
        "FAILED",
        "CANCELLED",
        "CANCELED",
        "BLOCKED",
    }
    for index, task in enumerate(tasks):
        task_id = _task_text(task.get("task_id")) or f"row-{index}"
        if task_id in duplicates:
            findings.append({"task_id": task_id, "severity": "BLOCK", "code": "duplicate_task_id", "row": index})
            blocked_tasks.append({"task_id": task_id, "blockers": ["duplicate_task_id"], "row": index})
            continue
        missing_fields = [field for field in required if not _task_text(task.get(field))]
        if missing_fields:
            findings.append(
                {
                    "task_id": task_id,
                    "severity": "BLOCK",
                    "code": "missing_required_fields",
                    "fields": missing_fields,
                }
            )
            blocked_tasks.append({"task_id": task_id, "blockers": ["missing_required_fields"], "row": index})
            continue
        deps = _dependencies(task)
        if deps is None:
            blocked_tasks.append({"task_id": task_id, "blockers": ["invalid_dependencies"]})
            continue
        missing_deps = [dep for dep in deps if dep not in task_by_id and dep not in duplicates]
        incomplete_deps = [
            dep
            for dep in deps
            if dep in task_by_id
            and str(task_by_id[dep].get("state") or "").upper() not in terminal_states
        ]
        dependency_blockers = {
            dep: list(_campaign_completion_receipt_blockers(task_by_id[dep], dep))
            for dep in deps
            if dep in task_by_id
        }
        dependency_blockers = {
            dep: blockers for dep, blockers in dependency_blockers.items() if blockers
        }
        dependency_blockers.update({dep: ["duplicate_task_id"] for dep in deps if dep in duplicates})
        if missing_deps or incomplete_deps or dependency_blockers:
            blocked_tasks.append(
                {
                    "task_id": task_id,
                    "missing_deps": missing_deps,
                    "incomplete_deps": incomplete_deps,
                    "dependency_blockers": dependency_blockers,
                }
            )
            continue
        state = str(task.get("state") or "").upper()
        if state in ready_states:
            if issue := _release_issue(task):
                blocked_tasks.append({"task_id": task_id, "blockers": [issue]})
            elif _submission_observation(task) == "unsubmitted":
                ready_task_ids.append(task_id)
            else:
                blocked_tasks.append({"task_id": task_id, "blockers": ["existing_job_state_unconfirmed"]})
        elif state and state not in known_states:
            blocked_tasks.append(
                {
                    "task_id": task_id,
                    "state": state,
                    "blockers": ["task_state_unrecognized"],
                }
            )
    return {
        "status": "ok" if not any(item["severity"] == "BLOCK" for item in findings) else "BLOCK",
        "campaign_id": ledger.get("campaign_id"),
        "task_count": len(tasks),
        "duplicate_task_ids": sorted(duplicates),
        "ready_task_ids": ready_task_ids,
        "blocked_tasks": blocked_tasks,
        "findings": findings,
        "schema": {
            "required_task_fields": required,
            "optional_task_fields": [
                "deps",
                "job_id",
                "job_name",
                "input_hash",
                "gate",
                "evidence",
                "artifacts",
                "recovery",
            ],
            "gate_statuses": [
                "PASS",
                "PASS_WITH_CAVEAT",
                "REWORKABLE_FAIL",
                "SCIENTIFIC_BLOCK",
                "PENDING",
            ],
        },
        "can_promote_to_success": False,
    }


def chem_compute_campaign_evaluate_resource_policy(arguments: JsonDict) -> JsonDict:
    nodes = [dict(node) for node in arguments.get("nodes") or []]
    active_jobs = [dict(job) for job in arguments.get("active_jobs") or []]
    policy = dict(arguments.get("policy") or {})
    def cpu_class(value):
        text = str(value).strip()
        return int(text) if text.isascii() and text.isdecimal() and len(text) <= 9 else 0

    classes = policy.get("allowed_node_classes", [])
    minimum_memory = policy.get("minimum_real_memory_mib")
    try:
        if "minimum_real_memory_mib" in policy and (type(minimum_memory) is not int or minimum_memory <= 0):
            raise ValueError("invalid_minimum_real_memory_mib")
        if not isinstance(classes, list) or not all(map(cpu_class, classes)):
            raise ValueError("invalid_node_classes")
        allowed_classes = set(map(cpu_class, classes))
        avoid_regex = optional_string(policy.get("avoid_job_name_regex"))
        avoid_pattern = re.compile(avoid_regex, flags=re.I) if avoid_regex else None
        avoided_nodes = nodes_with_matching_jobs(
            active_jobs, avoid_pattern, require_location=bool(policy.get("avoid_nodes_with_running_jobs"))
        )
    except (ValueError, re.error) as exc:
        return {"status": "BLOCK", "eligible_nodes": [], "rejected_nodes": [],
                "blockers": [str(exc)], "can_promote_to_success": False}
    eligible: list[JsonDict] = []
    rejected: list[JsonDict] = []
    for node in nodes:
        reasons: list[str] = []
        node_name = str(node.get("node") or "").strip()
        node_class = cpu_class(node.get("cpus") if node.get("node_class") is None else node["node_class"])
        if not node_name or not node_class:
            reasons.append("invalid_node_identity_or_class")
        effective = node.get("effective_cpus")
        idle = node.get("schedulable_idle_cpus")
        capacity = node_class if effective is None else effective
        ceiling = None
        state = str(node.get("state") or "").strip().lower()
        memory = node.get("slurm_real_memory_mib")
        if minimum_memory is not None:
            if type(memory) is not int or memory <= 0:
                reasons.append("node_real_memory_unknown")
            elif memory < minimum_memory:
                reasons.append("node_memory_request_exceeds_real_memory")
        if type(capacity) is not int or not 0 < capacity <= node_class:
            reasons.append("invalid_effective_cpus")
        else:
            ceiling = idle_cpu_upper_bound(node.get("cpu_state"), node_class, capacity)
            invalid_idle = idle is not None and (
                type(idle) is not int or not 0 < idle <= capacity or (ceiling is not None and idle > ceiling)
            )
            if (state and state not in {"idle", "mix", "mixed"}) or ceiling == 0 or invalid_idle:
                reasons.append("no_verified_idle_cpus")
            elif policy.get("require_full_node_eligible", True) and (
                (idle is not None and idle < capacity) or (ceiling is not None and ceiling < capacity)
            ):
                reasons.append("not_fully_schedulable")
        if allowed_classes and node_class not in allowed_classes:
            reasons.append("node_class_not_allowed")
        if policy.get("only_idle_nodes") and str(node.get("state") or "").strip().lower() != "idle":
            reasons.append("node_not_idle")
        if (
            policy.get("require_full_node_eligible", True)
            and node.get("eligible_for_full_node_submit") is False
        ):
            reasons.append("not_full_node_eligible")
        if policy.get("avoid_nodes_with_running_jobs") and node_name in avoided_nodes:
            reasons.append("node_has_avoided_running_job")
        row = {
            "node": node_name,
            "node_class": node_class or None,
            "effective_cpus": effective,
            "schedulable_idle_cpus": idle,
            "idle_cpu_upper_bound": ceiling,
            "eligible_partitions": node.get("eligible_partitions") or node.get("partitions") or [],
            "evidence": {
                "source_node": node,
                "matching_jobs": avoided_nodes.get(node_name, []),
            },
        }
        if reasons:
            rejected.append({**row, "reasons": reasons})
        else:
            eligible.append(row)
    return {
        "status": "ok",
        "eligible_nodes": eligible,
        "rejected_nodes": rejected,
        "policy": policy,
        "can_promote_to_success": False,
    }


def nodes_with_matching_jobs(
    jobs: list[JsonDict], pattern: re.Pattern[str] | None, *, require_location: bool = False
) -> dict[str, list[JsonDict]]:
    from servers.remote_cluster import expand_sinfo_nodelist, split_slurm_nodelist

    matched: dict[str, list[JsonDict]] = {}
    for job in jobs:
        state = str(job.get("state") or job.get("JobState") or job.get("State") or "").strip().upper()
        if state not in {"RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "R", "CF", "CG", "S"}:
            continue
        name = str(job.get("name") or job.get("JobName") or "")
        if pattern is not None and not pattern.search(name):
            continue
        hosts = str(job.get("NodeList") or job.get("nodelist") or job.get("reason") or "").strip()
        nodes: set[str] = set()
        for part in split_slurm_nodelist(hosts):
            # Bound expansion of caller-supplied ranges before allocating the host list.
            if "[" in part and re.search(r"\d{10}", part):
                raise ValueError("node_range_too_large")
            ranges = re.findall(r"(\d+)-(\d+)", part) if "[" in part else []
            if sum(
                abs(int(end) - int(start)) + 1 for start, end in ranges
            ) > 65536:
                raise ValueError("node_range_too_large")
            nodes.update(expand_sinfo_nodelist(part))
        if not nodes or any(not re.fullmatch(r"[a-zA-Z0-9_.-]+", host) for host in nodes):
            if require_location:
                raise ValueError("active_job_location_unknown")
            continue
        for node in nodes:
            matched.setdefault(node, []).append(job)
    return matched


def _submission_sources(row: JsonDict) -> Iterable[JsonDict]:
    """Read only the current scheduler observation and known submit envelopes."""
    yield row
    for key in ("monitor_snapshot", "submission"):
        if isinstance(row.get(key), dict):
            yield row[key]
    if row.get("action") == "submit":
        details = row.get("details")
        if isinstance(details, dict) and isinstance(details.get("submission"), dict):
            yield details["submission"]
        if isinstance(row.get("result"), dict):
            yield row["result"]


_JOB_ID_FIELDS = ("JobId", "JobID", "job_id", "SchedulerJobId", "JobIdRaw", "JobIDRaw")


def _direct_allocation_ids(row: JsonDict) -> set[str]:
    values = [row.get(key) for key in _JOB_ID_FIELDS]
    if isinstance(row.get("job_ids"), list):
        values.extend(row["job_ids"])
    return {str(v).strip() for v in values if type(v) in (int, str) and str(v).strip()}


def _allocation_ids(row: JsonDict) -> set[str]:
    return {value for source in _submission_sources(row) for value in _direct_allocation_ids(source)}


def _same_scheduler_scope(job: JsonDict, task: JsonDict) -> bool:
    """A job number is only local to its scheduler. Missing scope cannot rule out a match."""
    target = optional_string(task.get("target"))
    observed = optional_string(job.get("target"))
    return not target or not observed or target == observed


def _dependencies(task: JsonDict) -> list[str] | None:
    deps = task.get("deps", [])
    if not isinstance(deps, list) or not all(isinstance(dep, str) and dep.strip() for dep in deps):
        return None
    return [dep.strip() for dep in deps]


def _submission_observation(job: JsonDict) -> str:
    """Interpret the ledger and scheduler together before release or retry."""
    from chem_compute_campaign.result_cost import ACTIVE_STATES, INPUT_ONLY_STATES
    from chem_compute_core.slurm_queue import SLURM_TERMINAL_STATES
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    states: set[str] = set()
    identity: set[str] = set()
    target = None
    if any(job.get(key) is not None and not isinstance(job[key], dict)
           for key in ("monitor_snapshot", "submission")):
        return "unknown"
    for source in _submission_sources(job):
        ids = source.get("job_ids")
        if ids is not None and not isinstance(ids, list):
            return "unknown"
        values = [source[key] for key in _JOB_ID_FIELDS if source.get(key) is not None]
        if any(not ((type(v) is int and v > 0) or _task_text(v)) for v in values + (ids or [])):
            return "unknown"
        observed = _direct_allocation_ids(source)
        scope = optional_string(source.get("target"))
        if (target and scope and target != scope) or (identity and observed and identity.isdisjoint(observed)):
            return "unknown"
        target = target or scope
        if observed:
            identity = identity & observed if identity else observed
        status = str(source.get("status") or "").strip().upper()
        if (submission_requires_reconciliation(source, status.lower())
                or source.get("scheduler_identity_verified", True) is not True
                or source.get("snapshot_stale") is True
                or str(source.get("freshness_status")).strip().lower() in {"stale", "expired"}):
            return "unknown"
        states.update(str(source[k]).strip().upper() for k in ("JobState", "State", "state", "scheduler_state")
                      if source.get(k))
        if status in ACTIVE_STATES or status in SLURM_TERMINAL_STATES:
            states.add(status)
    if not states:
        return "identity_only"
    if states <= INPUT_ONLY_STATES | {"READY"}:
        return "unknown" if identity else "unsubmitted"
    if states <= {"DONE", "CLOSED"}:
        return "closed"
    observed = {confirmed_slurm_state({"state": raw, "Requeue": job.get("Requeue")})
                for raw in states - {"DONE", "CLOSED"}}
    terminal = SLURM_TERMINAL_STATES | {"PREEMPTED"}
    if states & {"DONE", "CLOSED"} and observed != {"COMPLETED"}:
        return "unknown"
    if len(observed) == 1 and observed <= terminal:
        return "terminal"
    if states == {"SUBMITTED"}:
        return "active"
    if observed & terminal or "UNKNOWN" in observed:
        return "unknown"
    return "active"


def chem_compute_campaign_idempotency_check(arguments: JsonDict) -> JsonDict:
    task = dict(arguments.get("task") or {})
    pending = _allocation_ids(task)
    unknown = None
    for source, records in (("task", [task]), ("active_jobs", arguments.get("active_jobs") or []),
                            ("ledger_tasks", arguments.get("ledger_tasks") or [])):
        for job in records:
            if source != "task" and not campaign_job_matches_task(job, task):
                continue
            observation = _submission_observation(job)
            if observation == "identity_only" and source == "task":
                continue
            if observation in {"unsubmitted", "closed"} and source != "active_jobs":
                continue
            if observation == "terminal":
                if source == "task" or not task.get("target") or job.get("target") == task["target"]:
                    pending.difference_update(_allocation_ids(job))
                continue
            if observation != "active":
                unknown = unknown or job
                continue
            return {
                "status": "existing_active_job",
                "can_submit": False,
                "existing_job": job,
                "blocking_reasons": ["existing_active_job_same_task"],
                "safe_replacement_required": True,
                "can_promote_to_success": False,
            }
    if pending and unknown is None:
        unknown = task
    if unknown is not None:
        return {
            "status": "blocked",
            "can_submit": False,
            "existing_job": unknown,
            "blocking_reasons": ["existing_job_state_unconfirmed"],
            "safe_replacement_required": False,
            "can_promote_to_success": False,
        }
    return {
        "status": "clear",
        "can_submit": True,
        "existing_job": None,
        "blocking_reasons": [],
        "safe_replacement_required": False,
        "can_promote_to_success": False,
    }


def campaign_job_matches_task(job: JsonDict, task: JsonDict) -> bool:
    if _same_scheduler_scope(job, task):
        ids = _allocation_ids(task)
        for observed in _allocation_ids(job):
            if observed in ids or ("_" in observed and observed.partition("_")[0] in ids):
                return True
    for key in ("task_id", "input_hash"):
        value = optional_string(task.get(key))
        if value and value == optional_string(job.get(key)):
            return True
    def directories(row: JsonDict) -> set[str]:
        return {
            path.rstrip("/") or "/"
            for key in ("remote_workdir", "workdir", "WorkDir")
            if (path := optional_string(row.get(key)))
        }

    if directories(task) & directories(job):
        return True
    job_name = optional_string(task.get("job_name")) or optional_string(task.get("task_id"))
    return bool(job_name and any(
        optional_string(job.get(key)) == job_name for key in ("name", "JobName", "job_name")
    ))


def _quantum_log_engine(path: Path) -> str | None:
    """Inspect bounded output markers. File suffixes alone do not identify a program."""
    with path.open("rb") as stream:
        text = stream.read(16384)
        if len(text) == 16384:
            stream.seek(-4096, 2)
            text += b"\n" + stream.read(4096)
    gaussian = b"Entering Gaussian System" in text or b"Normal termination of Gaussian" in text
    orca = bool(re.search(rb"\bO +R +C +A\b", text)) or b"ORCA TERMINATED NORMALLY" in text
    if gaussian and orca:
        return "mixed"
    return "gaussian" if gaussian else "orca" if orca else None


def chem_compute_campaign_discover_artifacts(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    engine = str(arguments.get("engine") or "").lower()
    artifact_patterns = {
        "log": ["*.log", "*.out"],
        "stderr": ["*.err"],
        "chk": ["*.chk"],
        "fchk": ["*.fchk"],
        "input": ["*.gjf", "*.com", "INCAR", "POSCAR"],
        "outcar": ["OUTCAR"],
        "oszicar": ["OSZICAR"],
        "contcar": ["CONTCAR"],
    }
    if engine == "orca":
        artifact_patterns = {"log": ["*.log", "*.out"], "input": ["*.inp"], "stderr": ["*.err"], "gbw": ["*.gbw"]}
    elif engine == "gaussian":
        artifact_patterns["input"] = ["*.gjf", "*.com"]
    artifacts: JsonDict = {}
    ambiguous: dict[str, list[str]] = {}
    for role, patterns in artifact_patterns.items():
        candidates: list[Path] = []
        for pattern in patterns:
            candidates.extend(path for path in workdir.glob(pattern) if path.is_file())
        if not candidates:
            continue
        if engine in {"gaussian", "orca"} and role != "stderr":
            if role == "log":
                engines = {path: _quantum_log_engine(path) for path in candidates}
                matches = [path for path in candidates if engines[path] == engine]
                candidates = matches or [path for path in candidates if engines[path] is None]
            if not candidates:
                continue
            if len(candidates) > 1:
                ambiguous[role] = sorted(map(str, candidates))
                continue
        chosen = max(candidates, key=lambda path: path.stat().st_mtime)
        artifacts[role] = {
            "path": str(chosen),
            "size": chosen.stat().st_size,
            "confidence": artifact_confidence(role=role, engine=engine, path=chosen),
            "candidates": [str(path) for path in sorted(candidates)],
        }
    return {
        "status": "BLOCK" if not workdir.is_dir() else "partial_ok" if ambiguous else "ok",
        "workdir": str(workdir),
        "engine": engine or None,
        "artifacts": artifacts,
        "ambiguous_roles": ambiguous,
        "missing_core_roles": missing_core_artifact_roles(engine, artifacts),
        "can_promote_to_success": False,
    }


def artifact_confidence(*, role: str, engine: str, path: Path) -> str:
    if role in {"chk", "outcar", "oszicar", "contcar"}:
        return "high"
    if engine == "gaussian" and path.suffix.lower() in {".log", ".chk", ".gjf", ".com"}:
        return "high"
    if engine == "vasp" and path.name in {"OUTCAR", "OSZICAR", "CONTCAR", "INCAR", "POSCAR"}:
        return "high"
    return "medium"


def missing_core_artifact_roles(engine: str, artifacts: JsonDict) -> list[str]:
    if engine in {"gaussian", "orca"}:
        required = ["log"]
    elif engine == "vasp":
        required = ["outcar", "oszicar"]
    else:
        required = []
    return [role for role in required if role not in artifacts]


def chem_compute_campaign_plan_followups(arguments: JsonDict) -> JsonDict:
    task = dict(arguments.get("task") or {})
    if task == {"task_family": "microkinetics", "schema": "backend_probe"}:
        from chem_compute_campaign.kinetic_handoff import kinetics_backend_probe

        return {"status": "ok", **kinetics_backend_probe(), "can_promote_to_success": False}
    if task == {"task_family": "microkinetics", "schema": "external_kinetics_replay"}:
        from chem_compute_campaign.kinetic_handoff import Network

        return {"status": "ok", "schema": Network.model_json_schema(), "can_promote_to_success": False}
    if task == {"task_family": "microkinetics", "schema": "lattice_kmc"}:
        from chem_compute_campaign.lattice_kmc import lattice_kmc_schema

        return {"status": "ok", "schema": lattice_kmc_schema(), "can_promote_to_success": False}
    if task == {"task_family": "microkinetics", "schema": "fit_kinetics"}:
        from chem_compute_campaign.kinetics_inference import kinetics_inference_schema

        return {"status": "ok", "schema": kinetics_inference_schema(), "can_promote_to_success": False}
    if task == {"task_family": "microkinetics", "schema": "potential_protocol"}:
        from chem_compute_campaign.kinetic_conditions import ProtocolNetwork

        return {"status": "ok", "schema": ProtocolNetwork.model_json_schema(), "can_promote_to_success": False}
    if task == {"task_family": "microkinetics", "schema": "condition_sweep"}:
        from chem_compute_campaign.kinetic_sweep import SweepNetwork

        return {"status": "ok", "schema": SweepNetwork.model_json_schema(), "can_promote_to_success": False}
    family = str(task.get("task_family") or task.get("family") or "").lower()
    gate = dict(task.get("gate") or {})
    status = str(gate.get("status") or task.get("gate_status") or "PENDING").upper()
    followups: list[JsonDict] = []
    caveats: list[str] = []
    if family in {"md_interface", "microkinetics", "periodic_review", "bridge_batch"}:
        try:
            if family == "bridge_batch":
                from chem_compute_campaign.handoff_batch import replay

                return replay(task, chem_compute_campaign_plan_followups)
            if status != "PASS" or gate.get("warnings") or not task.get("task_id"):
                raise ValueError("passing_source_task_required")
            if not task.get("handoff"):
                raise ValueError("handoff_required")
            if family == "periodic_review":
                from chem_compute_campaign.periodic_handoff import review_periodic

                followups.append(review_periodic(task["handoff"]))
                caveats.append("historical_observation_only")
            elif family == "md_interface":
                from chem_compute_campaign.interface_handoff import select_snapshot

                data = dict(task["handoff"])
                settings = data.pop("vasp", None)
                observation = data.pop("vasp_result", None)
                selected = select_snapshot(data)
                if settings is not None or observation is not None:
                    from chem_compute_campaign.periodic_handoff import periodic_plan
                    from servers.vasp_modeling_tools import vasp_input_render

                    selected["vasp"] = periodic_plan(
                        selected, settings, observation, vasp_input_render
                    )
                followups.append(selected)
                caveats.append("sample_mode_only_not_sampling_convergence")
            elif isinstance(task["handoff"], dict) and task["handoff"].get("model") == "fit_kinetics":
                from chem_compute_campaign.kinetics_inference import fit_kinetics

                data = task["handoff"]
                if set(data) - {"model", "document", "max_forward_solves", "checkpoint"}:
                    raise ValueError("unexpected_fit_kinetics_field")
                fit = fit_kinetics(
                    data["document"], max_forward_solves=data["max_forward_solves"],
                    checkpoint=data.get("checkpoint"),
                )
                if fit["status"] == "invalid_input":
                    raise ValueError(fit["error"])
                if fit["status"] != "converged":
                    paused = fit["status"] == "paused"
                    return {
                        "status": "partial" if paused else "BLOCK",
                        "gate_status": status if paused else "BLOCK",
                        "task_id": task["task_id"], "required_followups": [fit],
                        "can_promote_to_success": False,
                        "caveats": ["resume_fit_with_checkpoint" if paused else fit["status"]],
                    }
                followups.append(fit)
                caveats.append("check_identifiability_and_independent_validation")
            elif isinstance(task["handoff"], dict) and task["handoff"].get("model") == "lattice_kmc":
                from chem_compute_campaign.lattice_kmc import run_lattice_kmc

                data = task["handoff"]
                if set(data) - {"model", "document", "options", "checkpoint"}:
                    raise ValueError("unexpected_lattice_kmc_field")
                prediction = run_lattice_kmc(
                    data["document"], options=data["options"], checkpoint=data.get("checkpoint")
                )
                if prediction["status"] == "partial":
                    return {
                        "status": "partial", "gate_status": status, "task_id": task["task_id"],
                        "required_followups": [prediction], "can_promote_to_success": False,
                        "caveats": ["resume_lattice_kmc_with_returned_checkpoint"],
                    }
                followups.append(prediction)
                caveats.append("finite_lattice_prediction_only_check_sampling_and_size_effects")
            elif isinstance(task["handoff"], dict) and task["handoff"].get("model") == "open":
                from chem_compute_campaign.open_kinetics import open_transient

                data = task["handoff"]
                mapped = None
                if "periodic_state" in data:
                    from chem_compute_campaign.periodic_handoff import bind_periodic_state
                    from project_vasp import _ProjectVaspActions
                    from servers.vasp_modeling_tools import vasp_input_render

                    data, mapped = bind_periodic_state(
                        data, vasp_input_render, _ProjectVaspActions(None).free_energy
                    )
                prediction = open_transient(data)
                if mapped:
                    prediction["periodic_state"] = mapped
                followups.append(prediction)
                caveats.append(
                    "review_each_condition_and_continue_using_next_cursor"
                    if prediction.get("type") == "open_condition_sweep"
                    else "endpoint_residual_only_check_time_and_initial_state_sensitivity"
                )
            elif isinstance(task["handoff"], dict) and "molecular" in task["handoff"]:
                from chem_compute_campaign.molecular_kinetics import molecular_transient

                followups.append(molecular_transient(task["handoff"]))
                caveats.append("unimolecular_eyring_prediction_only")
            else:
                from chem_compute_campaign.kinetic_handoff import kinetic_transient

                prediction = kinetic_transient(task["handoff"])
                followups.append(prediction)
                if {"cantera_schema", "catmap_schema"}.intersection(task["handoff"]):
                    caveats.append("input_schema_only_no_calculation")
                else:
                    caveats.append({
                        "closed_single_site_transient": "closed_network_transient_only_no_steady_state_or_tof_claim",
                        "cantera_surface_transient": "fixed_gas_reservoir_transient_check_endpoint_residuals",
                        "cantera_mapped_open_network": "mapped_open_network_check_balance_and_transient_rates",
                        "cantera_condition_comparison": "review_each_cantera_condition_and_failed_cases",
                        "catmap_data_export": "catmap_input_export_only_no_solver_run",
                        "catmap_data_readback": "catmap_external_data_check_source_and_conditions",
                    }.get(prediction.get("type"), "kinetic_prediction_requires_review"))
        except (ValueError, TypeError, KeyError, ArithmeticError, IndexError, AttributeError, OSError) as exc:
            return {
                "status": "BLOCK", "gate_status": "BLOCK", "task_id": task.get("task_id"),
                "required_followups": [], "caveats": [str(exc)], "can_promote_to_success": False,
            }
    if status == "PASS" and family in {"ts", "transition_state"}:
        status = "PASS_WITH_CAVEAT"
        caveats.append("ts_requires_irc_and_endpoint_followup")
        followups.extend(
            [
                {"type": "irc", "reason": "confirm_transition_state_connectivity"},
                {"type": "endpoint", "reason": "verify_irc_endpoints"},
            ]
        )
    if status == "PASS" and family in {"open_shell", "radical", "bs_singlet"}:
        status = "PASS_WITH_CAVEAT"
        caveats.append("open_shell_requires_stability_followup")
        followups.append({"type": "stability", "reason": "verify_wavefunction_stability"})
    if status == "PASS" and family == "scan":
        caveats.append("scan_requires_point_gate_review")
    return {
        "status": "ok",
        "task_id": task.get("task_id"),
        "gate_status": status,
        "required_followups": followups,
        "caveats": caveats,
        "can_promote_to_success": False,
    }


_SCIENTIFIC_FIELDS = {
    "charge", "multiplicity", "spin", "geometry", "coordinates", "structure_sha256",
    "functional", "basis", "basis_set", "method", "environment", "solvent", "constraints",
    "engine", "version", "cell", "pseudopotential", "method_profile", "method_version",
    "spin_multiplicity", "kpoints", "encut", "ispin", "magmom", "nelect", "ldauu", "ldauj",
    "ldautype", "lsorbit", "xc", "potential", "force_field", "model_ref", "weight_ref",
}


def _scientific_inputs(record: JsonDict, prefix: str = "") -> JsonDict:
    """Compare declared scientific settings, not unrelated scheduler or event metadata."""
    fields: JsonDict = {}
    for key, value in record.items():
        path = prefix + key.strip().lower()
        if path.split(".", 1)[0] in {"resources", "scheduler", "monitor_snapshot", "metadata"}:
            continue
        if path.rsplit(".", 1)[-1] in _SCIENTIFIC_FIELDS:
            fields[path] = value
        elif isinstance(value, dict):
            fields.update(_scientific_inputs(value, path + "."))
    return fields


def chem_compute_campaign_record_recovery_lineage(arguments: JsonDict) -> JsonDict:
    parent = dict(arguments.get("parent_task") or {})
    recovery = dict(arguments.get("recovery_task") or {})
    changed = dict(arguments.get("changed_parameters") or {})
    ids = [task.get("task_id") for task in (parent, recovery)]
    if not all(isinstance(value, str) and value.strip() for value in ids) or ids[0].strip() == ids[1].strip():
        return {"status": "BLOCK", "blockers": ["distinct_recovery_task_ids_required"],
                "can_promote_to_success": False}
    old, new = _scientific_inputs(parent), _scientific_inputs(recovery)
    scientific_changed = bool(_scientific_inputs(changed)) or any(
        old[path] != new[path] for path in old.keys() & new.keys()
    )
    def directory(task: JsonDict) -> str | None:
        path = optional_string(task.get("remote_workdir")) or optional_string(task.get("workdir"))
        return (path.rstrip("/") or "/") if path else None

    origin = directory(parent)
    return {
        "status": "ok",
        "parent_task_id": parent.get("task_id"),
        "recovery_task_id": recovery.get("task_id"),
        "failure_class": optional_string(arguments.get("failure_class")),
        "changed_parameters": changed,
        "scientific_system_changed": scientific_changed,
        "lineage": {
            "supersedes": parent.get("task_id"),
            "recovery": recovery.get("task_id"),
            "same_workdir": bool(origin and origin == directory(recovery)
                                 and optional_string(parent.get("target")) == optional_string(recovery.get("target"))),
        },
        "can_promote_to_success": False,
    }


def chem_compute_campaign_plan_dag(arguments: JsonDict) -> JsonDict:
    tasks = [dict(task) for task in arguments.get("tasks") or []]
    task_by_id, duplicates = _task_index(tasks)
    terminal = {"COMPLETED", "DONE", "CLOSED"}
    active = {"RUNNING", "PENDING", "SUBMITTED", "CONFIGURING"}
    ready_states = {"STAGED", "READY", "PREPARED"}
    ready: list[str] = []
    blocked: list[str] = []
    dependency_blockers: dict[str, dict[str, list[str]]] = {}
    task_blockers: dict[str, list[str]] = {}
    active_ids: list[str] = []
    closed: list[str] = []
    for index, task in enumerate(tasks):
        task_id = _task_text(task.get("task_id"))
        if not task_id or task_id in duplicates:
            blocked.append(task_id or f"row-{index}")
            continue
        state = str(task.get("state") or "").upper()
        if state in ready_states and (issue := _release_issue(task)):
            task_blockers[task_id] = [issue]
            blocked.append(task_id)
            continue
        deps = _dependencies(task)
        if deps is None:
            task_blockers[task_id] = ["invalid_dependencies"]
            blocked.append(task_id)
            continue
        blockers_by_dependency = {
            dep: list(_campaign_completion_receipt_blockers(task_by_id[dep], dep))
            for dep in deps
            if dep in task_by_id
        }
        blockers_by_dependency = {
            dep: blockers for dep, blockers in blockers_by_dependency.items() if blockers
        }
        blockers_by_dependency.update({dep: ["duplicate_task_id"] for dep in deps if dep in duplicates})
        dependency_blockers[task_id] = blockers_by_dependency
        deps_satisfied = len(deps) == len([dep for dep in deps if dep in task_by_id]) and not any(
            blockers_by_dependency.values()
        )
        if state in terminal | ready_states and _submission_observation(task) == "unknown":
            task_blockers[task_id] = ["existing_job_state_unconfirmed"]
            blocked.append(task_id)
        elif state in terminal:
            closed.append(task_id)
        elif state in active:
            active_ids.append(task_id)
        elif state in ready_states and deps_satisfied:
            ready.append(task_id)
        else:
            blocked.append(task_id)
    return {
        "status": "BLOCK" if duplicates else "ok",
        "duplicate_task_ids": sorted(duplicates),
        "ready_task_ids": ready,
        "blocked_task_ids": list(dict.fromkeys(blocked)),
        "task_blockers": task_blockers,
        "active_task_ids": active_ids,
        "closed_task_ids": closed,
        "dependency_blockers": {
            task_id: blockers
            for task_id, blockers in dependency_blockers.items()
            if blockers
        },
        "can_promote_to_success": False,
    }


def _campaign_completion_receipt_blockers(
    parent: Mapping[str, Any], dependency_task_id: str
) -> tuple[str, ...]:
    checked_parent = dict(parent)
    snapshot = checked_parent.get("monitor_snapshot")
    if isinstance(snapshot, Mapping):
        if snapshot.get("snapshot_stale") is True or str(
            snapshot.get("freshness_status") or ""
        ).casefold() in {"stale", "expired"}:
            checked_parent["snapshot_stale"] = True
        elif snapshot.get("freshness_status") is not None:
            checked_parent.setdefault("freshness_status", snapshot.get("freshness_status"))
    blockers = completion_receipt_blockers(checked_parent, dependency_task_id=dependency_task_id)
    if not blockers and _submission_observation(checked_parent) not in {"terminal", "closed"}:
        return ("dependency_job_state_unconfirmed",)
    return blockers


def chem_compute_campaign_evaluate_triggers(arguments: JsonDict) -> JsonDict:
    metrics = dict(arguments.get("metrics") or {})
    triggers = [dict(trigger) for trigger in arguments.get("triggers") or []]
    triggered: list[JsonDict] = []
    not_triggered: list[JsonDict] = []
    for trigger in triggers:
        metric = str(trigger.get("metric") or "")
        actual = metrics.get(metric)
        ok = compare_trigger(actual, trigger)
        row = {**trigger, "actual": actual}
        if ok:
            triggered.append(row)
        else:
            not_triggered.append(row)
    return {
        "status": "ok",
        "triggered": triggered,
        "not_triggered": not_triggered,
        "can_promote_to_success": False,
    }


def compare_trigger(actual: Any, trigger: JsonDict) -> bool:
    op = str(trigger.get("op") or "==")
    expected = trigger.get("value", trigger.get("threshold"))
    if actual is None or expected is None:
        return False
    if isinstance(actual, bool) or isinstance(expected, bool):
        return op == "==" and actual is expected
    if op == "==":
        return actual == expected
    try:
        actual, expected = float(actual), float(expected)
        if not math.isfinite(actual) or not math.isfinite(expected):
            return False
        if op == ">=":
            return actual >= expected
        if op == ">":
            return actual > expected
        if op == "<=":
            return actual <= expected
        if op == "<":
            return actual < expected
    except (TypeError, ValueError, OverflowError):
        return False
    return False


def campaign_budget_schema() -> JsonDict:
    from chem_compute_campaign.budget import budget_schema

    return budget_schema()


def chem_compute_campaign_evidence_matrix(arguments: JsonDict) -> JsonDict:
    from chem_compute_campaign.historical_cost import HistoricalBindingError

    rows: list[JsonDict] = []
    for task in [dict(item) for item in arguments.get("tasks") or []]:
        gate = dict(task.get("gate") or {})
        rows.append(
            {
                "task_id": task.get("task_id"),
                "claim": task.get("claim") or task.get("conclusion"),
                "gate_status": gate.get("status") or task.get("gate_status"),
                "warnings": gate.get("warnings") or [],
                "evidence": task.get("evidence") or [],
            }
        )
    result = {"status": "ok", "rows": rows, "can_promote_to_success": False}
    try:
        if "efficiency" in arguments:
            from chem_compute_campaign.result_cost import evaluate_efficiency

            result["efficiency"] = evaluate_efficiency(arguments.get("tasks", []), arguments["efficiency"])
            if result["efficiency"].get("budget", {}).get("status") == "partial":
                result["status"] = "partial"
        if "paired" in arguments:
            from chem_compute_campaign.paired_screening import evaluate_pairs

            paired = dict(arguments["paired"])
            if paired.get("from_tasks") and "efficiency" in arguments:
                closed = arguments["efficiency"].get("closed") is True
                paired["closed"] = closed and paired.get("closed", True) is True
            result["paired"] = evaluate_pairs(paired, arguments.get("tasks", []))
        if "validation" in arguments:
            from chem_compute_ml.dft_validation import validate_predictions

            result["validation"] = validate_predictions(arguments["validation"])
            if any(frame["status"] != "compared" for frame in result["validation"]["frames"]):
                result["status"] = "partial"
    except (KeyError, ValueError, TypeError) as exc:
        result.update(status="BLOCK", blockers=["invalid_evaluation_input"], reason=str(exc))
        if isinstance(exc, HistoricalBindingError):
            result["history_diagnostics"] = exc.diagnostics
    return result


def chem_compute_campaign_hash_manifest(arguments: JsonDict) -> JsonDict:
    source_root = Path(str(arguments.get("source_root") or ".")).resolve()
    files: list[JsonDict] = []
    for raw_path in arguments.get("paths") or []:
        raw = Path(str(raw_path))
        path = (source_root / raw).resolve()
        if not raw.is_absolute() and not path.is_relative_to(source_root):
            files.append({"path": str(raw), "status": "outside_source_root"})
            continue
        if not path.is_file():
            files.append({"path": str(path), "status": "missing"})
            continue
        files.append(
            {
                "path": str(path),
                "relative_path": relative_path_or_name(path, source_root),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
                "status": "ok",
            }
        )
    return {
        "status": "ok" if all(item["status"] == "ok" for item in files) else "partial_ok",
        "source_root": str(source_root),
        "files": files,
        "can_promote_to_success": False,
    }


def chem_compute_campaign_plan_candidate_structures(arguments: JsonDict) -> JsonDict:
    campaign_id = optional_string(arguments.get("campaign_id"))
    remote_root = (optional_string(arguments.get("remote_root")) or "").rstrip("/")
    seeds = [dict(seed) for seed in arguments.get("seeds") or []]
    candidates: list[JsonDict] = []
    for seed in seeds:
        candidates.extend(build_candidate_structure_rows(seed, remote_root=remote_root))
    duplicates = _duplicate_task_ids(candidates)
    candidates = [row for row in candidates if row["task_id"] not in duplicates]
    return {
        "status": "BLOCK" if duplicates else "ok",
        "duplicate_task_ids": sorted(duplicates),
        "campaign_id": campaign_id or None,
        "candidate_count": len(candidates),
        "candidate_manifest": candidates,
        "schema": {
            "required_candidate_fields": [
                "task_id",
                "engine",
                "task_family",
                "workdir",
                "source_seed_id",
            ],
            "optional_candidate_fields": [
                "parent_task_id",
                "structure_source",
                "adsorbate",
                "site",
                "fragment",
                "scan",
                "selection_rationale",
            ],
        },
        "can_promote_to_success": False,
    }


def build_candidate_structure_rows(seed: JsonDict, *, remote_root: str) -> list[JsonDict]:
    seed_id = normalize_candidate_token(optional_string(seed.get("seed_id")) or "seed")
    engine = optional_string(seed.get("engine")) or "generic"
    task_family = optional_string(seed.get("task_family")) or "candidate"
    rationale = normalize_string_list(seed.get("selection_rationale"))
    base = {
        "engine": engine,
        "task_family": task_family,
        "source_seed_id": seed.get("seed_id") or seed_id,
        "parent_task_id": seed.get("parent_task_id"),
        "structure_source": seed.get("structure_source"),
        "selection_rationale": rationale,
    }
    family = task_family.lower()
    rows: list[JsonDict] = []
    if family in {"adsorption", "slab_adsorption"}:
        adsorbates = normalize_string_list(seed.get("adsorbates")) or ["adsorbate"]
        sites = normalize_string_list(seed.get("sites")) or ["site"]
        for adsorbate in adsorbates:
            for site in sites:
                task_id = "__".join(
                    [
                        seed_id,
                        normalize_candidate_token(adsorbate),
                        normalize_candidate_token(site),
                    ]
                )
                rows.append(
                    {
                        **base,
                        "task_id": task_id,
                        "adsorbate": adsorbate,
                        "site": site,
                        "workdir": candidate_workdir(remote_root, task_id),
                    }
                )
        return rows
    if family in {"fragment", "fragments"}:
        fragments = normalize_string_list(seed.get("fragments")) or ["fragment"]
        for fragment in fragments:
            task_id = "__".join([seed_id, normalize_candidate_token(fragment)])
            rows.append(
                {
                    **base,
                    "task_id": task_id,
                    "fragment": fragment,
                    "workdir": candidate_workdir(remote_root, task_id),
                }
            )
        return rows
    if family in {"scan", "relaxed_scan", "modredundant_scan"}:
        scan_values = seed.get("scan_values") or seed.get("values") or []
        if not scan_values:
            scan_values = [None]
        for index, value in enumerate(scan_values, start=1):
            task_id = "__".join([seed_id, f"scan_{index:03d}"])
            rows.append(
                {
                    **base,
                    "task_id": task_id,
                    "scan": {
                        "coordinate": seed.get("scan_coordinate") or seed.get("coordinate"),
                        "atoms": seed.get("atoms") or [],
                        "value": value,
                    },
                    "workdir": candidate_workdir(remote_root, task_id),
                }
            )
        return rows
    task_id = seed_id
    return [
        {
            **base,
            "task_id": task_id,
            "workdir": candidate_workdir(remote_root, task_id),
        }
    ]


def candidate_workdir(remote_root: str, task_id: str) -> str | None:
    if not remote_root:
        return None
    return f"{remote_root}/{task_id}"


def normalize_candidate_token(value: object) -> str:
    raw = str(value or "").strip()
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_")
    if raw and (token != raw or token in {".", ".."}):
        suffix = hashlib.sha256(raw.encode()).hexdigest()[:12]
        return f"{token.strip('.') or 'candidate'}_{suffix}"
    return token or "candidate"


def normalize_string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, Iterable):
        return [str(item) for item in value if str(item)]
    return [str(value)]
