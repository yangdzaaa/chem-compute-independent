"""Prepare and submit existing manifest tasks with their original readiness contracts."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from chem_compute_core.project_engine import clock_duration_seconds
from chem_compute_gaussian.input_validation import (
    _input_checks,
    _memory_mb,
    render_gaussian_batch_sbatch,
    slurm_memory,
)
from chem_compute_ops.job_execution import submit_job_script
from chem_compute_ops.remote_observation import complete_remote_receipt, run_observation
from chem_mcp_shared import (
    REMOTE_PROJECT_ROOT,
    JsonDict,
    optional_string,
    quote_linux,
    run_remote_process,
)

from servers.gaussian_progress_tools import gaussian_index_workfiles
from servers.gaussian_remote_authorization import remote_validate_compute_authorization
from servers.gaussian_toolkit_runtime import _gaussian_remote_path_blocker, toolkit
from servers.slurm_node_memory import MEMORY_EXCEEDED, node_memory_request


def _manifest_input(directory: Path, task: JsonDict, blockers: list[str]) -> Path | None:
    if not task.get("local_dir") or not directory.is_dir():
        blockers.append("missing_local_dir")
        return None
    selected = optional_string(task.get("input_file"))
    if selected:
        path = directory / selected
        if path.parent != directory:
            blockers.append("manifest_input_outside_task")
            return None
    else:
        inputs = [file for file in directory.iterdir() if file.suffix.lower() in {".gjf", ".com"}]
        if len(inputs) != 1:
            blockers.append("ambiguous_gaussian_input" if inputs else "missing_gaussian_input")
            return None
        path = inputs[0]
    if (
        path.is_symlink() or not path.is_file() or not path.stat().st_size
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:gjf|com)", path.name, re.I)
    ):
        blockers.append("invalid_gaussian_input")
        return None
    return path


def _manifest_resources(task: JsonDict) -> tuple[JsonDict, list[str]]:
    """Resolve the pinned host before authorization. Never merge paths or identities."""
    nested = task.get("resources", {})
    blockers = []
    allowed = {
        "nodes", "ntasks", "cpus", "cpus_per_task", "slurm_allocated_cpus", "nprocshared",
        "gaussian_nprocshared", "mem", "memory", "mem_per_cpu", "exclusive", "walltime",
        "node", "nodelist", "req_node_list", "partition",
    }
    if not isinstance(nested, dict) or nested.keys() - allowed:
        blockers.append("unsupported_manifest_resources")
        nested = {}
    if any(nested[key] != task[key] for key in nested.keys() & task.keys()):
        blockers.append("conflicting_manifest_resources")
    resolved = {**nested, **task}
    names = [optional_string(resolved.get(key)) for key in ("node", "nodelist", "req_node_list")]
    if len(set(filter(None, names))) > 1:
        blockers.append("conflicting_node_aliases")
    resolved["node"] = next(filter(None, names), None)
    resolved["remote_dir"] = optional_string(task.get("remote_dir"))
    return resolved, blockers


def _manifest_memory(task, cpus, fallback, blockers):
    try:
        request = node_memory_request(task)
        if request.per_cpu:
            total = request.total(cpus)
            if total.is_integer():
                return f"{int(total)}M"
            if (total * 1024).is_integer():
                return f"{int(total * 1024)}K"
            raise ValueError("invalid_memory")
    except ValueError as exc:
        blockers.append(str(exc))
        return None
    return optional_string(task.get("mem")) or optional_string(task.get("memory")) or fallback


def remote_submit_gaussian_batch_from_manifest(arguments: JsonDict) -> JsonDict:
    manifest_path = Path(str(arguments["manifest_path"])).resolve()
    if not manifest_path.is_file():
        return toolkit.boundary_payload(
            {"blockers": ["missing_manifest"], "manifest_path": str(manifest_path)},
            status="BLOCK",
            scientific_gate_status="not_evaluated",
            side_effect_level="P0_readonly",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    tasks = manifest.get("tasks") if isinstance(manifest, dict) else []
    if not isinstance(tasks, list):
        tasks = []
    max_submissions = int(arguments.get("max_submissions") or len(tasks) or 0)
    dry_run = bool(arguments.get("dry_run", True))
    target = optional_string(arguments.get("target"))
    selected_tasks = tasks[:max_submissions]
    if not selected_tasks or not all(isinstance(task, dict) for task in selected_tasks):
        return toolkit.boundary_payload(
            {"blockers": ["invalid_manifest_tasks"], "submissions": []}, status="BLOCK",
            scientific_gate_status="not_evaluated", side_effect_level="P0_readonly",
        )
    # Compare the same paths that will be authorized, staged and submitted.
    normalized = [_manifest_resources(task) for task in selected_tasks]
    selected_tasks = [task for task, _ in normalized]
    destinations = Counter(
        str(PurePosixPath(task["remote_dir"])) for task in selected_tasks if task["remote_dir"]
    )
    molecule_readiness = build_gaussian_molecule_readiness_gate(arguments)
    auth = remote_validate_compute_authorization(
        {
            "target": target,
            "authorization_ticket_path": arguments.get("authorization_ticket_path"),
            "intended_actions": ["sinfo", "squeue", "mkdir", "scp", "sbatch"],
            "remote_paths": [
                str(task.get("remote_dir")) for task in selected_tasks if task.get("remote_dir")
            ],
            "intended_nodes": [
                str(task.get("node")) for task in selected_tasks if task.get("node")
            ],
        }
    )
    eligible_nodes = None
    only_idle = bool(arguments.get("only_idle_nodes"))
    avoided_nodes: set[str] = set()
    snapshot_blockers: list[str] = []
    if auth.get("authorized"):
        probe = {**arguments, "target": target or auth.get("target")}
        try:
            if only_idle or arguments.get("fixture_node_stdout") is not None:
                eligible_nodes = _eligible_node_rows(probe, only_idle=only_idle)
            if arguments.get("avoid_nodes_with_running_jobs"):
                avoided_nodes = discover_avoided_gaussian_nodes(probe)
        except ValueError as exc:
            snapshot_blockers.append(str(exc))
    submissions: list[JsonDict] = []
    blockers: list[str] = []
    for task, conflicts in normalized:
        task_blockers = [*snapshot_blockers, *conflicts]
        task_name = str(task.get("name") or task.get("id") or "task")
        review = optional_string(task.get("pre_submit_review"))
        local_dir = (manifest_path.parent / str(task.get("local_dir") or "")).resolve()
        source = _manifest_input(local_dir, task, task_blockers)
        node = task["node"]
        cpu_fields = ("slurm_allocated_cpus", "cpus_per_task", "cpus")
        counts = [positive_int(task[key]) for key in cpu_fields if key in task]
        threads = [positive_int(task[key]) for key in ("nprocshared", "gaussian_nprocshared") if key in task]
        cpus = (counts or threads or [1])[0]
        nproc = threads[0] if threads else cpus
        if len(set(counts)) > 1 or len(set(threads)) > 1 or not 0 < nproc <= cpus:
            task_blockers.append("link0_cpu_mismatch")
        if any(task.get(key, 1) != 1 for key in ("nodes", "ntasks")):
            task_blockers.append("gaussian_requires_single_node_single_task")
        mem = None
        partition = optional_string(task.get("partition"))
        remote_dir = task["remote_dir"]
        scratch_root = optional_string(arguments.get("scratch_root")) or (
            (remote_dir or "").rstrip("/") + "/.scratch"
        )
        exclusive = task.get("exclusive", True)
        walltime = task.get("walltime")
        module = task.get("module") or os.environ.get("CHEM_COMPUTE_GAUSSIAN_MODULE")
        if remote_dir and destinations[str(PurePosixPath(remote_dir))] > 1:
            task_blockers.append("duplicate_manifest_workdir")
        if type(exclusive) is not bool:
            task_blockers.append("exclusive_must_be_boolean")
        if walltime is not None and clock_duration_seconds(walltime) is None:
            task_blockers.append("invalid_walltime")
        if any(value and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", value)
               for value in (task_name, partition, node)):
            task_blockers.append("invalid_scheduler_directive")
        if module and not re.fullmatch(r"[A-Za-z0-9_./+-]+", str(module)):
            task_blockers.append("invalid_module")
        if not scratch_root.startswith("/") or any(c in scratch_root for c in "\r\n\0"):
            task_blockers.append("invalid_scratch_root")
        remote_path_blocker = _gaussian_remote_path_blocker(remote_dir)
        if remote_path_blocker:
            task_blockers.append(remote_path_blocker)
        if molecule_readiness["status"] != "PASS":
            task_blockers.extend(
                molecule_readiness.get("blockers") or ["molecule_readiness_refs_missing"]
            )
        if review and not (manifest_path.parent / review).is_file():
            task_blockers.append("missing_review")
        try:
            raw = source.read_bytes() if source else b""
        except OSError:
            task_blockers.append("gaussian_input_unreadable")
            raw = b""
        if source and not raw:
            task_blockers.append("invalid_gaussian_input")
        input_identity = {}
        validation = "unavailable"
        if source and raw:
            digest = hashlib.sha256(raw).hexdigest()
            input_identity[source.name] = {"sha256": digest, "size_bytes": len(raw)}
            validation = "blocked"
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                task_blockers.append("gaussian_input_not_utf8")
            else:
                link0 = {k.lower(): v for k, v in re.findall(
                    r"(?im)^[ \t]*%(nprocshared|mem)[ \t]*=[ \t]*(\S+)", text,
                )}
                if not counts and not threads and "nprocshared" in link0:
                    nproc = cpus = positive_int(link0["nprocshared"])
                mem = _manifest_memory(task, cpus, link0.get("mem"), task_blockers)
                if link0 or not dry_run:
                    _, issues, _ = _input_checks(
                        text, {"ntasks": nproc, "mem": mem or ""}, allow_checkpoint_input=True
                    )
                    task_blockers.extend(issues)
                    if not issues:
                        validation = "checked"
                else:
                    validation = "preview_only"
                if re.search(r"(?im)^[ \t]*%oldchk\b", text):
                    task_blockers.append("gaussian_external_checkpoint_requires_project_prepare")
                    validation = "blocked"
            if "input_sha256" in task and task["input_sha256"] != digest:
                task_blockers.append("manifest_input_revision_mismatch")
                validation = "blocked"
        if not cpus:
            task_blockers.append("invalid_cpu_count")
            validation = "blocked"
        if mem is not None and not _memory_mb(mem):
            task_blockers.append("invalid_memory")
            validation = "blocked"
        if "link0_cpu_mismatch" in task_blockers:
            validation = "blocked"
        if not remote_dir:
            task_blockers.append("missing_remote_dir")
        if arguments.get("avoid_nodes_with_running_jobs") and not node:
            task_blockers.append("avoid_running_jobs_requires_explicit_node")
        if node in avoided_nodes:
            task_blockers.append("node_has_avoided_running_job")
        # Unfiltered previews stay offline. For pinned submissions take one
        # shared snapshot only after local checks and authorization succeed.
        if (node and not dry_run and eligible_nodes is None and not task_blockers
                and auth.get("authorized") and source):
            try:
                eligible_nodes = _eligible_node_rows(probe, only_idle=False)
            except ValueError as exc:
                snapshot_blockers.append(str(exc))
                task_blockers.append(str(exc))
        idle = effective = None
        snapshot = {}
        availability = "not_requested"
        if eligible_nodes is not None and (only_idle or node):
            availability = "unverified"
            if node not in eligible_nodes:
                task_blockers.append("node_not_idle_full_node" if only_idle else "node_missing_from_snapshot")
            else:
                snapshot = eligible_nodes[node]
                state = str(snapshot.get("state") or "").lower()
                if state and state not in {"idle", "mix", "mixed", "alloc", "allocated"}:
                    task_blockers.append("node_not_schedulable")
                idle = snapshot.get("schedulable_idle_cpus")
                effective = snapshot.get("effective_cpus")
                limits = (effective, positive_int(snapshot.get("cpus")) or None, idle if only_idle else None)
                if any(type(value) is int and cpus > value for value in limits):
                    task_blockers.append("node_insufficient_schedulable_cpus")
                    availability = "insufficient"
                elif (type(idle) is int and cpus > idle) or (
                    exclusive and state in {"mix", "mixed", "alloc", "allocated"}
                ):
                    availability = "queue_required"
                elif type(idle) is int:
                    availability = "sufficient_at_snapshot"
                partitions = snapshot.get("eligible_partitions") or snapshot.get("partitions")
                if partition and partitions and partition not in partitions:
                    task_blockers.append("node_partition_mismatch")
        memory_check = node_memory_request({"mem": mem} if mem and _memory_mb(mem) else {}).check(snapshot, cpus)
        if memory_check["memory_capacity"] == "insufficient":
            task_blockers.append(MEMORY_EXCEEDED)
        script_text = "" if task_blockers or not source else render_gaussian_batch_sbatch(
            task_name=task_name,
            input_file=source.name,
            partition=partition,
            node=node,
            cpus=cpus,
            mem=slurm_memory(mem) if mem else "",
            scratch_root=scratch_root,
            exclusive=exclusive,
            walltime=walltime,
        )
        if module and script_text:
            script_text = script_text.replace(
                "set -euo pipefail\n", "set -euo pipefail\nmodule load " + quote_linux(str(module)) + "\n"
            )
        job_id = None
        submit_execution = None
        status_value = "BLOCK" if task_blockers or not auth.get("authorized") else "planned"
        if not dry_run and not task_blockers and auth.get("authorized") and source:
            submit_execution = stage_and_submit_gaussian_manifest_task(
                target=target or auth.get("target"),
                task=task,
                local_dir=local_dir,
                input_file=source,
                input_bytes=raw,
                script_text=script_text,
                timeout_seconds=int(arguments.get("timeout_seconds") or 300),
            )
            job_id = submit_execution.get("job_id")
            status_value = (
                "submitted" if job_id else "uncertain" if submit_execution.get("submission_uncertain") else "BLOCK"
            )
            if not job_id:
                task_blockers.extend(submit_execution.get("blockers") or ["sbatch_failed"])
        submissions.append(
            {
                "task_id": task.get("id"),
                "name": task_name,
                "remote_dir": task.get("remote_dir"),
                "node": node,
                "partition": partition,
                "cpus": cpus,
                "mem": mem,
                "input_file": str(source) if source else None,
                "input_identity": input_identity,
                "input_validation": validation,
                "slurm_script": script_text,
                "resource_contract": {
                    "cpus_per_task": cpus,
                    "nprocshared": nproc,
                    "mem": mem,
                    "partition": partition,
                    "exclusive": exclusive,
                    "walltime": walltime,
                    "scratch_root": scratch_root,
                    "full_node": bool(exclusive and cpus and node),
                    "effective_cpus": effective,
                    "schedulable_idle_cpus": idle,
                    "cpu_availability": availability,
                    "snapshot_warning": snapshot.get("snapshot_warning"),
                    **memory_check,
                },
                "status": status_value,
                "job_id": job_id,
                "submit_execution": submit_execution,
                "blockers": list(dict.fromkeys(task_blockers)),
                "molecule_readiness": molecule_readiness,
            }
        )
        blockers.extend(task_blockers)
    blockers.extend(auth.get("blockers", []))
    status = "ok" if not blockers and auth.get("authorized") else "BLOCK"
    return toolkit.boundary_payload(
        {
            "target": target,
            "manifest_path": str(manifest_path),
            "dry_run": dry_run,
            "authorization": auth,
            "molecule_readiness": molecule_readiness,
            "eligible_nodes": sorted(eligible_nodes) if eligible_nodes is not None else None,
            "avoided_nodes": sorted(avoided_nodes),
            "submissions": submissions,
            "submission_uncertain": any(row["status"] == "uncertain" for row in submissions),
            "blockers": sorted(set(blockers)),
        },
        status=status,
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly" if dry_run else "P5_remote_scheduler_write",
        evidence_ceiling="developer_tool_gaussian_submit_readiness_only",
    )


def build_gaussian_molecule_readiness_gate(arguments: JsonDict) -> JsonDict:
    canonical_molecule_ref = optional_string(arguments.get("canonical_molecule_ref"))
    charge_spin_readiness_ref = optional_string(arguments.get("charge_spin_readiness_ref"))
    manual_contract = (
        validate_manual_molecule_source_contract(arguments.get("manual_molecule_source_contract"))
        if not canonical_molecule_ref
        else {"status": "BLOCK", "blockers": [], "contract": None}
    )
    missing = []
    if not canonical_molecule_ref and manual_contract["status"] != "PASS":
        missing.append("canonical_molecule_ref")
    if not charge_spin_readiness_ref:
        missing.append("charge_spin_readiness_ref")
    charge_spin_status = (
        optional_string(arguments.get("charge_spin_readiness_status")) or ""
    ).upper()
    blockers = []
    if not canonical_molecule_ref and manual_contract["status"] != "PASS":
        blockers.append("molecule_source_contract_missing")
    if charge_spin_readiness_ref is None:
        blockers.append("molecule_readiness_refs_missing")
    blockers.extend(manual_contract.get("blockers", []))
    if charge_spin_status not in {"PASS", "OK"}:
        blockers.append("charge_spin_readiness_not_passed")
    source_mode = "canonical_molecule" if canonical_molecule_ref else "manual_reproduction"
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "source_mode": source_mode if not blockers else None,
        "canonical_molecule_ref": canonical_molecule_ref,
        "manual_molecule_source_contract": (
            manual_contract["contract"] if manual_contract["status"] == "PASS" else None
        ),
        "charge_spin_readiness_ref": charge_spin_readiness_ref,
        "charge_spin_readiness_status": charge_spin_status or None,
        "missing_refs": missing,
        "blockers": sorted(set(blockers)),
        "evidence_ceiling": "developer_tool_gaussian_molecule_readiness_only",
        "qualification_boundary": (
            "Gaussian submit readiness requires either a canonical molecule ref or an "
            "explicit manual molecule source contract, plus charge/spin readiness; this "
            "MCP tool does not resolve refs, approve final science, or release claim evidence"
        ),
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        "publication_ready": False,
    }


def validate_manual_molecule_source_contract(value: object) -> JsonDict:
    if not isinstance(value, dict):
        return {"status": "BLOCK", "blockers": [], "contract": None}
    required_fields = [
        "source_ref",
        "operator",
        "reason",
        "qualification_ceiling",
    ]
    contract = {field: optional_string(value.get(field)) for field in required_fields}
    missing = [field for field, item in contract.items() if not item]
    blockers = [f"manual_molecule_source_{field}_missing" for field in missing]
    if value.get("forbid_claim_evidence") is not True:
        blockers.append("manual_molecule_source_claim_evidence_not_forbidden")
    normalized = {
        **contract,
        "forbid_claim_evidence": bool(value.get("forbid_claim_evidence")),
        "publication_ready": False,
        "can_promote_to_claim_evidence": False,
    }
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "blockers": blockers,
        "contract": normalized if not blockers else None,
    }


def gaussian_submit_ready_task(arguments: JsonDict) -> JsonDict:
    batch_arguments = dict(arguments)
    batch_arguments["dry_run"] = bool(arguments.get("dry_run", True))
    batch_arguments["max_submissions"] = 1
    batch = remote_submit_gaussian_batch_from_manifest(batch_arguments)
    submissions = list(batch.get("submissions") or [])
    task_blockers = list(batch.get("blockers") or [])
    if not submissions:
        task_blockers.append("no_manifest_tasks")
    result = dict(batch)
    result["submission"] = submissions[0] if submissions else None
    result["blockers"] = sorted(set(task_blockers))
    if not submissions and result.get("status") == "ok":
        result["status"] = "BLOCK"
    return result


def gaussian_prepare_and_submit_missing_tasks(arguments: JsonDict) -> JsonDict:
    if arguments.get("manifest_path"):
        batch_arguments = dict(arguments)
        batch_arguments["dry_run"] = bool(arguments.get("dry_run", True))
        return remote_submit_gaussian_batch_from_manifest(batch_arguments)
    if arguments.get("work_root"):
        indexed = gaussian_index_workfiles(arguments)
        result = dict(indexed)
        result["dry_run"] = True
        result["submissions"] = []
        result["blockers"] = sorted(
            {
                blocker
                for task in result.get("tasks") or []
                for blocker in list(task.get("blockers") or [])
            }
        )
        return result
    return toolkit.boundary_payload(
        {"blockers": ["manifest_path_or_work_root_required"]},
        status="BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def remote_rehome_own_pending_gaussian_job(arguments: JsonDict) -> JsonDict:
    job_id = str(arguments["job_id"])
    target_node = str(arguments["target_node"])
    target_partition = str(arguments["target_partition"])
    dry_run = bool(arguments.get("dry_run", True))
    from servers import remote_cluster

    if arguments.get("fixture_job_detail_stdout") is not None:
        jobs = remote_cluster.parse_scontrol_jobs(
            str(arguments.get("fixture_job_detail_stdout") or "")
        )
    else:
        detail = remote_cluster.remote_job_detail(
            {
                "target": arguments.get("target"),
                "job_ids": [job_id],
                "timeout_seconds": arguments.get("timeout_seconds", 60),
            }
        )
        jobs = list(detail.get("jobs") or [])
    job = next(
        (item for item in jobs if str(item.get("job_id") or item.get("JobId")) == job_id), {}
    )
    state = str(job.get("state") or job.get("JobState") or "").upper()
    blockers: list[str] = []
    if state != "PENDING":
        blockers.append("job_not_pending")
    directory = job.get("workdir") or job.get("WorkDir")
    if problem := _gaussian_remote_path_blocker(directory):
        blockers.append(problem)
    if not (job.get("UserId") or job.get("user")):
        blockers.append("job_owner_missing")
    if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", value)
               for value in (target_node, target_partition)):
        blockers.append("invalid_scheduler_directive")
    if not dry_run:
        blockers.append("gaussian_rehome_plan_only")
    if not job:
        blockers.append("job_detail_missing")
    authorization = (
        remote_validate_compute_authorization(
            {
                "target": arguments.get("target"),
                "authorization_ticket": arguments.get("authorization_ticket"),
                "authorization_ticket_path": arguments.get("authorization_ticket_path"),
                "intended_actions": ["scontrol show job", "scancel", "sbatch"],
                "intended_nodes": [target_node],
            }
        )
        if not dry_run
        else toolkit.boundary_payload(
            {
                "authorized": False,
                "blockers": [],
                "allowed_commands": [],
                "allowed_nodes": [],
                "allowed_actions": [],
            },
            status="not_required",
            scientific_gate_status="not_evaluated",
            side_effect_level="P0_readonly",
        )
    )
    if not dry_run and not authorization.get("authorized"):
        blockers.extend(authorization.get("blockers") or ["authorization_ticket_required"])
    plan = {
        "old_job_id": job_id,
        "target_node": target_node,
        "target_partition": target_partition,
        "supersedes_job_ids": [],
        "scheduler_actions": [] if blockers else [
            {"action": "verify_owner_and_pending", "job_id": job_id},
            {"action": "scancel", "job_id": job_id},
            {
                "action": "resubmit",
                "partition": target_partition,
                "nodelist": target_node,
                "same_workdir": directory,
            },
        ],
        "dry_run": dry_run,
    }
    return toolkit.boundary_payload(
        {
            "job": job,
            "plan": plan,
            "execution_performed": False,
            "ownership_verified": False,
            "source": "fixture" if arguments.get("fixture_job_detail_stdout") is not None else "scheduler",
            "authorization": authorization,
            "blockers": blockers,
            "status_detail": "planned" if not blockers else "blocked",
        },
        status="planned" if not blockers else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly" if dry_run else "P5_remote_scheduler_write",
    )


def positive_int(value: object, *, default: int = 0) -> int:
    try:
        match = re.fullmatch(r"(\d+)", str(value).strip())
        return int(match.group(1)) if match else default
    except (TypeError, ValueError):
        return default


def discover_eligible_gaussian_nodes(arguments: JsonDict) -> set[str]:
    return set(_eligible_node_rows(arguments))


def _eligible_node_rows(arguments: JsonDict, *, only_idle: bool = True) -> dict[str, JsonDict]:
    from servers import remote_cluster

    payload = remote_cluster.remote_node_status(
        {
            "target": arguments.get("target"),
            "dedupe": True,
            "full_node_only": only_idle,
            "timeout_seconds": arguments.get("timeout_seconds", 60),
            "fixture_stdout": arguments.get("fixture_node_stdout"),
        }
    )
    warnings = [line for item in payload.get("warnings") or [] for line in str(item).splitlines() if line.strip()]
    if "execution" in payload and not complete_remote_receipt(payload.get("execution") or {}, allow_fixture=True):
        raise ValueError("gaussian_node_snapshot_incomplete")
    # A login-shell locale diagnostic can accompany an otherwise complete
    # Slurm snapshot. Do not extend that exception to scheduler warnings.
    locale_only = (
        payload.get("status") == "warning" and bool(warnings)
        and all(remote_cluster.is_shell_locale_warning(line.strip()) for line in warnings)
        and (payload.get("execution") or {}).get("status") == "completed"
    )
    if (payload.get("status") not in {"ok", "no_nodes"} and not locale_only) or payload.get("parse_status") != "valid":
        raise ValueError("gaussian_node_snapshot_incomplete")
    return {
        str(node["node"]): (dict(node, snapshot_warning="locale") if locale_only else node)
        for node in payload["nodes"] if node.get("node")
    }


def discover_avoided_gaussian_nodes(arguments: JsonDict) -> set[str]:
    from servers import remote_cluster

    pattern_text = optional_string(arguments.get("avoid_job_name_regex"))
    try:
        pattern = re.compile(pattern_text) if pattern_text else None
    except re.error as exc:
        raise ValueError("invalid_avoid_job_name_regex") from exc
    queue = remote_cluster.remote_slurm_queue(
        {
            "target": arguments.get("target"),
            "user": arguments.get("user"),
            "states": ["RUNNING"],
            "timeout_seconds": arguments.get("timeout_seconds", 60),
            "fixture_stdout": arguments.get("fixture_queue_stdout"),
        }
    )
    if queue.get("status") not in {"ok", "no_jobs"} or queue.get("completeness") != "complete":
        raise ValueError("gaussian_queue_snapshot_incomplete")
    avoided: set[str] = set()
    for job in queue.get("jobs", []):
        name = str(job.get("name") or "")
        if pattern is not None and not pattern.search(name):
            continue
        reason = str(job.get("reason") or "").strip()
        if not reason or reason.startswith("("):
            raise ValueError("gaussian_queue_snapshot_incomplete")
        for part in remote_cluster.split_slurm_nodelist(reason):
            expanded = remote_cluster.expand_sinfo_nodelist(part)
            if any("[" in name or "]" in name for name in expanded):
                raise ValueError("gaussian_queue_snapshot_incomplete")
            avoided.update(expanded)
    return avoided


def stage_and_submit_gaussian_manifest_task(
    *,
    target: str | None,
    task: JsonDict,
    local_dir: Path,
    input_file: Path,
    script_text: str,
    timeout_seconds: int,
    input_bytes: bytes | None = None,
) -> JsonDict:
    """Reuse an identical staged input. The shared submit lock owns the receipt."""
    remote_dir = optional_string(task.get("remote_dir"))
    path_blocker = _gaussian_remote_path_blocker(remote_dir)
    remote_root = optional_string(os.environ.get("CHEM_REMOTE_PROJECT_ROOT")) or REMOTE_PROJECT_ROOT

    def blocked(reason: str) -> JsonDict:
        return {"status": "blocked", "blockers": [reason], "failure_class": reason, "job_id": None}

    if path_blocker or not remote_dir or not remote_root or not target:
        return blocked(path_blocker or "explicit_remote_target_and_root_required")
    relative = PurePosixPath(remote_dir).relative_to(remote_root)
    if not relative.parts or any(c in remote_dir for c in "\r\n"):
        return blocked("remote_workdir_must_be_separate_task")
    if input_file.is_symlink() or input_file.resolve().parent != local_dir.resolve():
        return blocked("manifest_input_outside_task")
    raw = input_file.read_bytes() if input_bytes is None else input_bytes
    digest = hashlib.sha256(raw).hexdigest()
    name = quote_linux(input_file.name)
    # Use stdin to avoid local argument length limits. Never let scp replace
    # a previous input, follow an output symlink, or deploy over a prior run.
    guard = "\n".join([
        "set -euo pipefail",
        "umask 077",
        f"root=$(readlink -f -- {quote_linux(remote_root)})",
        'cd -P -- "$root"',
        "for part in " + " ".join(quote_linux(part) for part in relative.parts) + "; do",
        '  test ! -L "$part"',
        '  if [ ! -d "$part" ]; then mkdir -- "$part"; fi',
        '  cd -P -- "$part"',
        "done",
        f'test "$(pwd -P)" = "$root"/{quote_linux(str(relative))}',
        "shopt -s dotglob nullglob",
        f'for item in *; do test "$item" = {name} || exit 66; done',
        f"test ! -L {name}",
        f"if [ ! -e {name} ]; then",
        "  set -o noclobber",
        f"  base64 --decode > {name}",
        "fi",
        f"test -f {name}",
        f"printf '%s  %s\\n' {digest} {name} | sha256sum --status -c -",
    ])
    staged = run_observation(
        run_remote_process,
        target=target,
        remote_command="bash -lc " + quote_linux(guard),
        stdin_text=base64.b64encode(raw).decode("ascii"),
        timeout_seconds=timeout_seconds,
        tool_id="gaussian-stage-input",
        side_effect_level="P4_remote_file_write",
    )
    if not complete_remote_receipt(staged):
        return blocked("gaussian_staging_failed_check_existing_workdir")
    outputs = [input_file.stem + ".log"]
    outputs.extend(re.findall(r"(?im)^[ \t]*%chk[ \t]*=[ \t]*(\S+)", raw.decode("utf-8")))
    result = submit_job_script(
        target=target, workdir=remote_dir, remote_root=remote_root, script=script_text,
        input_hashes={input_file.name: digest}, protected_outputs=outputs,
        protected_symlink_paths=(".scratch",), timeout_seconds=timeout_seconds,
        executor=run_remote_process,
    )
    result.pop("slurm_script", None)
    return result
