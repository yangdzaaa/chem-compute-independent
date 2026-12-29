"""Gaussian submission over existing execution ports."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from chem_compute_core.recovery_receipts import RecoveryActionDecision, RecoveryProposalReceipt
from chem_compute_ops.remote_observation import (
    complete_remote_receipt,
    record_scheduler_event,
    run_observation,
    scheduler_receipt_conflict,
    scheduler_transport_matches,
    submission_guard_rejection,
    unconfirmed_job_ids,
    valid_scheduler_job_id,
)
from chem_mcp_shared import JsonDict
from mcp_execution_ports import resolve_remote_shell_path, run_remote_process
from mcp_gaussian_contracts import (
    compact_gaussian_submit_payload,
    gaussian_log_name,
    gaussian_remote_boundary,
    gaussian_submission_names_valid,
    normalize_gaussian_task_family,
    normalize_remote_submit_backend,
    parse_scheduler_submit_job_id,
    validate_gaussian_authorization,
)
from mcp_gaussian_input_preflight import (
    build_gaussian_submit_preflight,
    gaussian_link0_resource_check,
    gaussian_module_preflight_check,
)
from mcp_gaussian_observation import gaussian_post_submit_verification
from mcp_gaussian_recovery import (
    build_gaussian_submit_provenance,
    gaussian_recovery_action_admission,
    gaussian_recovery_attempt_receipt,
    gaussian_recovery_ledger_preflight,
    write_gaussian_recovery_lineage,
    write_remote_gaussian_provenance_job_id,
)
from mcp_gaussian_resources import (
    collect_gaussian_scheduler_snapshot,
    gaussian_active_workdir_conflict,
    gaussian_allocated_cpus,
    select_gaussian_submit_node,
    validate_gaussian_resource_contract,
)
from mcp_gaussian_scripts import (
    build_gaussian_sbatch_command,
    build_gaussian_submit_runtime,
    gaussian_pbs_runtime,
    gaussian_scheduler_script,
    guarded_gaussian_submission,
    render_gaussian_slurm_script,
)
from mcp_operation_values import normalize_remote_target as normalize_remote_target
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import path_basename as path_basename
from mcp_operation_values import quote_linux as quote_linux
from mcp_process import run_process
from servers.authorization import record_project_execution
from servers.slurm_node_memory import node_memory_request


def _confirmed_job_id(result: JsonDict, scheduler: str = "slurm", *, target: str | None = None) -> str | None:
    if not isinstance(result, dict) or not complete_remote_receipt(result):
        return None
    job_id = parse_scheduler_submit_job_id(str(result.get("stdout") or ""), scheduler=scheduler)
    if not valid_scheduler_job_id(job_id, pbs=scheduler == "pbs") or scheduler_receipt_conflict(result, job_id, target):
        return None
    return job_id


def _unconfirmed_receipt() -> JsonDict:
    return {
        "blockers": ["scheduler_receipt_unconfirmed"],
        "submission_uncertain": True,
        "scheduler_submit_outcome_known": False,
        "retry_permitted": False,
        "next_action": "reconcile",
        "resubmission_permitted": False,
        "next_step": "Reconcile the scheduler queue and accounting by workdir before resubmitting.",
    }


def _failed_submission(result: JsonDict, scheduler: str = "slurm", *, target: str | None = None) -> JsonDict:
    if reason := submission_guard_rejection(result, target):
        return {
            "blockers": [reason], "scheduler_request_sent": False,
            "submission_uncertain": False, "resubmission_permitted": False,
            "next_step": "Resolve the reported conflict and check the workdir before submitting.",
        }
    hints = [
        parse_scheduler_submit_job_id(line, scheduler=scheduler)
        for key in ("stdout", "stderr") for line in str(result.get(key) or "").splitlines()
        if scheduler == "slurm" or key == "stdout"
    ]
    return {**_unconfirmed_receipt(), "unconfirmed_job_ids": unconfirmed_job_ids(
        result, *hints, pbs=scheduler == "pbs",
    )}


def _submission_scope(arguments: JsonDict, *, default_cpus: int = 0, runtime: JsonDict | None = None) -> JsonDict:
    """Project leases budget CPUs. Legacy Gaussian tickets specify Slurm task counts."""
    if not isinstance(arguments.get("resources", {}), dict):
        return arguments
    resources = dict(arguments.get("resources", {}))
    cpus = gaussian_allocated_cpus(resources, default=(runtime or {}).get("cpus_per_task", default_cpus))
    if arguments.get("project_lease_path"):
        if cpus:
            resources["ntasks"] = cpus
        if runtime:
            resources.setdefault("nodes", runtime["nodes"])
            if runtime.get("walltime"):
                resources["walltime"] = runtime["walltime"]
        if resources.get("time"):
            resources.setdefault("walltime", resources["time"])
    if "memory" in resources:
        resources.setdefault("mem", resources["memory"])
    if "mem_per_cpu" in resources and cpus:
        try:
            total = node_memory_request(resources).total(cpus)
        except ValueError:
            pass  # Invalid requests are blocked by the resource contract.
        else:
            resources["mem"] = f"{total}M"
    return {**arguments, "resources": resources}


def remote_submit_gaussian_slurm(arguments: JsonDict) -> JsonDict:
    return remote_submit_gaussian_job(arguments, scheduler="slurm")


def remote_submit_gaussian_pbs(arguments: JsonDict) -> JsonDict:
    return remote_submit_gaussian_job(arguments, scheduler="pbs")


def remote_submit_gaussian_job(arguments: JsonDict, *, scheduler: str) -> JsonDict:
    backend = normalize_remote_submit_backend(arguments.get("backend", "remote"))
    if backend is None:
        return gaussian_remote_boundary(
            {"blockers": ["backend_invalid"], "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P5_remote_scheduler_write",
        )
    workdir = str(arguments["workdir"])
    input_file = str(arguments["input_file"])
    job_name = str(arguments.get("job_name") or Path(input_file).stem)
    module = str(arguments.get("module") or "Gaussian/16.A03")
    executable = str(arguments.get("executable") or "g16")
    scratch_root = optional_string(arguments.get("scratch_root"))
    script_path = str(
        arguments.get("script_path")
        or ("gaussian.sbatch" if scheduler == "slurm" else "gaussian.pbs")
    )
    if not gaussian_submission_names_valid(input_file, script_path, f"{Path(input_file).stem}.log"):
        return gaussian_remote_boundary(
            {"blockers": ["distinct_gaussian_submission_basenames_required"], "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    resource_contract = validate_gaussian_resource_contract(arguments.get("resources"), default_cpus=1)
    if resource_contract["status"] != "PASS":
        return gaussian_remote_boundary(
            {
                "blockers": ["resource_contract_failed", *resource_contract.get("blockers", [])],
                "resource_contract": resource_contract,
                "scheduler_request_sent": False,
                "scheduler": scheduler,
            },
            status="BLOCK",
            side_effect_level="P5_remote_scheduler_write",
        )
    runtime = build_gaussian_submit_runtime(
        arguments,
        {"candidates": [{"cpus": 1}]},
        family=normalize_gaussian_task_family(str(arguments.get("task_family") or "sp")),
    )
    if scheduler == "pbs":
        try:
            runtime = gaussian_pbs_runtime(arguments, runtime, job_name)
        except ValueError as exc:
            return gaussian_remote_boundary(
                {"blockers": ["resource_contract_failed", str(exc)], "scheduler_request_sent": False,
                 "scheduler": scheduler},
                status="BLOCK", side_effect_level="P0_readonly",
            )
    # Both wrappers launch one shared-memory task. Check its *effective*
    # CPU count and duration, even when a caller omitted or aliased them.
    scoped = _submission_scope(arguments, runtime=runtime)
    scoped["resources"].update(nodes=1, ntasks=runtime["cpus_per_task"], walltime=runtime["walltime"])
    if runtime["memory"]:
        scoped["resources"]["mem"] = runtime["memory"]
    ticket = validate_gaussian_authorization(scoped, action=f"submit_{scheduler}")
    if ticket.get("status") != "authorized":
        return gaussian_remote_boundary(
            {"blockers": ["authorization_ticket_required"], "authorization": ticket,
             "scheduler": scheduler, "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P5_remote_scheduler_write",
        )
    normalized_resources = dict(resource_contract.get("resources") or {})
    partition = str(
        normalized_resources.get("partition") or arguments.get("partition") or "compute"
    )
    node = str(
        arguments.get("node")
        or arguments.get("nodelist")
        or normalized_resources.get("nodelist")
        or ""
    )
    dry_run = bool(arguments.get("dry_run") or arguments.get("render_only"))
    if backend == "local":
        work = Path(workdir).resolve()
        if not (work / input_file).is_file() or (work / input_file).is_symlink():
            return gaussian_remote_boundary(
                {"blockers": ["missing_input"], "input_file": str(work / input_file)},
                status="BLOCK",
                side_effect_level="P5_remote_scheduler_write",
            )
        script_text = gaussian_scheduler_script(
            scheduler=scheduler,
            job_name=job_name,
            module=module,
            input_file=input_file,
            runtime=runtime,
            partition=partition,
            node=node,
            executable=executable,
            scratch_root=scratch_root,
        )
        command_preview = (
            build_gaussian_sbatch_command(
                workdir=str(work),
                script_path=str(work / script_path),
                node=node,
                partition=partition,
                runtime=runtime,
                job_name=job_name,
            )
            if scheduler == "slurm"
            else f"qsub {work / script_path}"
        )
        if dry_run:
            return gaussian_remote_boundary(
                {
                    "scheduler": scheduler,
                    "backend": backend,
                    "workdir": str(work),
                    "script_path": str(work / script_path),
                    "resource_contract": resource_contract,
                    "runtime": runtime,
                    "submission": {
                        "command_preview": command_preview,
                        "script_path": str(work / script_path),
                        "script_text": script_text,
                    },
                    "authorization": ticket,
                    "dry_run": True,
                },
                status="dry_run",
                scheduler_completed=False,
                side_effect_level="P0_readonly",
            )
        script = work / script_path
        if script.exists() or script.is_symlink():
            return gaussian_remote_boundary(
                {"blockers": ["existing_gaussian_submission_artifact"], "scheduler_request_sent": False},
                status="BLOCK", side_effect_level="P0_readonly",
            )
        with script.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(script_text)
        result = run_observation(
            run_process,
            command=[
                "powershell",
                "-NoProfile",
                "-Command",
                "Write-Output 'Submitted batch job LOCAL-GAUSSIAN-SMOKE'",
            ],
            workdir=str(work),
            timeout_seconds=int(arguments.get("timeout_seconds") or 60),
            expected_outputs=[str(script)],
            tool_id=f"local-gaussian-{scheduler}-submit",
            env_id="local",
            side_effect_level="P5_remote_scheduler_write",
            qualification_boundary="authorized local Gaussian scheduler fixture submission",
        )
        simulated = complete_remote_receipt(result) and str(result.get("stdout") or "").strip() == (
            "Submitted batch job LOCAL-GAUSSIAN-SMOKE"
        )
        return gaussian_remote_boundary(
            {
                "scheduler": scheduler,
                "backend": backend,
                "workdir": str(work),
                "script_path": str(script),
                "submission_simulated": True,
                "scheduler_request_sent": False,
                "blockers": [] if simulated else ["local_scheduler_fixture_failed"],
                "resource_contract": resource_contract,
                "runtime": runtime,
                "execution": result,
                "authorization": ticket,
            },
            status="submitted" if simulated else "BLOCK",
            scheduler_completed=False,
            side_effect_level="P5_remote_scheduler_write",
        )
    resolve_result = resolve_remote_shell_path(
        optional_string(arguments.get("target")),
        workdir,
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
    )
    if (not isinstance(resolve_result, dict)
            or not complete_remote_receipt(resolve_result, require_exit_code=False)
            or not scheduler_transport_matches(resolve_result, optional_string(arguments.get("target")))
            or not resolve_result.get("path")):
        return gaussian_remote_boundary(
            {
                "blockers": ["remote_workdir_resolution_failed"],
                "workdir": workdir,
                "resolve_result": resolve_result,
            },
            status="BLOCK",
            side_effect_level="P5_remote_scheduler_write",
        )
    resolved_workdir = str(resolve_result["path"])
    if workdir.startswith("/") and "$USER" not in workdir and resolved_workdir.rstrip("/") != workdir.rstrip("/"):
        return gaussian_remote_boundary(
            {"blockers": ["gaussian_workdir_identity_mismatch"], "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P3_remote_read",
        )
    remote_script = f"{resolved_workdir.rstrip('/')}/{script_path}"
    submit_command = "sbatch" if scheduler == "slurm" else "qsub"
    body = gaussian_scheduler_script(
        scheduler=scheduler,
        job_name=job_name,
        module=module,
        input_file=input_file,
        runtime=runtime,
        partition=partition,
        node=node,
        executable=executable,
        scratch_root=scratch_root,
    )
    submit_line = (
        build_gaussian_sbatch_command(
            workdir=resolved_workdir,
            script_path=remote_script,
            node=node,
            partition=partition,
            runtime=runtime,
            job_name=job_name,
        )
        if scheduler == "slurm" and node
        else f"{submit_command} {quote_linux(remote_script)}"
    )
    if dry_run:
        return gaussian_remote_boundary(
            {
                "scheduler": scheduler,
                "backend": backend,
                "workdir": resolved_workdir,
                "requested_workdir": workdir,
                "script_path": remote_script,
                "resource_contract": resource_contract,
                "runtime": runtime,
                "submission": {
                    "command_preview": submit_line,
                    "script_path": remote_script,
                    "script_text": body,
                },
                "authorization": ticket,
                "dry_run": True,
            },
            status="dry_run",
            scheduler_completed=False,
            side_effect_level="P0_readonly",
        )
    try:
        command = guarded_gaussian_submission(
            scheduler=scheduler, workdir=resolved_workdir, input_file=input_file,
            script_name=script_path, script=body, command=submit_line,
        )
    except ValueError as exc:
        return gaussian_remote_boundary(
            {"blockers": [str(exc)], "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P5_remote_scheduler_write",
        )
    result = run_observation(
        run_remote_process,
        job_id_parser=partial(parse_scheduler_submit_job_id, scheduler=scheduler),
        target=optional_string(arguments.get("target")),
        remote_command="bash -lc " + quote_linux(command),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[],
        tool_id=f"remote-gaussian-{scheduler}-submit",
        side_effect_level="P5_remote_scheduler_write",
    )
    target = optional_string(arguments.get("target"))
    job_id = _confirmed_job_id(result, scheduler, target=target)
    failure = ({"scheduler_accepted": True, "scheduler_request_sent": True, "resubmission_permitted": False}
               if job_id else _failed_submission(result, scheduler, target=target))
    return gaussian_remote_boundary(
        {
            "scheduler": scheduler,
            "backend": backend,
            "workdir": resolved_workdir,
            "requested_workdir": workdir,
            "script_path": remote_script,
            "job_id": job_id,
            **failure,
            "resource_contract": resource_contract,
            "runtime": runtime,
            "submission": {"command_preview": submit_line, "script_path": remote_script},
            "execution": result,
            "authorization": ticket,
        },
        status="submitted" if job_id else "REVIEW" if failure["submission_uncertain"] else "BLOCK",
        scheduler_completed=False,
        side_effect_level="P5_remote_scheduler_write",
    )


@dataclass(frozen=True)
class _GaussianSubmitAdmission:
    backend: str
    target: str
    raw_workdir: str
    logical_task_id: str
    family: str
    script_name: str
    provenance_name: str
    authorization: JsonDict
    recovery_proposal: RecoveryProposalReceipt | None
    recovery_action: RecoveryActionDecision | None
    lineage_preflight: JsonDict


@dataclass(frozen=True)
class _GaussianSubmitChecks:
    preflight: JsonDict
    node_strategy: JsonDict
    resource_contract: JsonDict
    active_conflict: JsonDict
    runtime: JsonDict
    link0_check: JsonDict
    module: str
    executable: str
    module_preflight: JsonDict


@dataclass(frozen=True)
class _GaussianSubmitPackage:
    input_file: str
    script_text: str
    provenance: JsonDict


def remote_submit_canonical_gaussian_task(arguments: JsonDict) -> JsonDict:
    admission = _admit_canonical_gaussian_submit(arguments)
    if isinstance(admission, dict):
        return admission
    checks = _check_canonical_gaussian_submit(arguments, admission)
    if isinstance(checks, dict):
        return checks
    package = _render_canonical_gaussian_submit(arguments, admission, checks)
    if arguments.get("dry_run") or arguments.get("render_only"):
        return _preview_canonical_gaussian_submit(arguments, admission, checks, package)
    if admission.backend == "local":
        return _submit_local_canonical_gaussian(arguments, admission, checks, package)
    return _submit_remote_canonical_gaussian(arguments, admission, checks, package)


def _submission_lease_block(arguments: JsonDict) -> JsonDict | None:
    if not (arguments.get("project_lease_path") or arguments.get("lease_id")):
        return None
    if not optional_string(arguments.get("project_lease_path")) or arguments.get("project_operation") != "submit":
        blocker = "project_submit_lease_scope_required"
    elif arguments.get("fixture_sbatch_stdout") is not None and not (
        arguments.get("dry_run") or arguments.get("render_only")
    ):
        blocker = "simulated_submission_cannot_bind_project_lease"
    else:
        return None
    return gaussian_remote_boundary(
        {"blockers": [blocker], "scheduler_request_sent": False, "remote_mutation_performed": False},
        status="BLOCK", side_effect_level="P0_readonly",
    )


def _admit_canonical_gaussian_submit(arguments: JsonDict):
    if blocked := _submission_lease_block(arguments):
        return blocked
    raw_backend = arguments.get("backend", "remote")
    backend = normalize_remote_submit_backend(raw_backend)
    if backend is None:
        return gaussian_remote_boundary(
            {
                "failure_class": "backend_invalid",
                "backend": raw_backend if isinstance(raw_backend, str) else None,
                "blockers": ["backend_must_be_local_remote_or_supported_alias"],
                "remote_preflight_performed": False,
                "remote_mutation_performed": False,
            },
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    target = normalize_remote_target(optional_string(arguments.get("target")))
    raw_workdir = str(arguments["workdir"])
    logical_task_id = optional_string(arguments.get("logical_task_id")) or path_basename(
        raw_workdir
    )
    family = normalize_gaussian_task_family(optional_string(arguments.get("task_family")) or "sp")
    script_name = optional_string(arguments.get("script_name")) or "chem_compute_gaussian_submit.sbatch"
    provenance_name = optional_string(arguments.get("provenance_name")) or "chem_compute_gaussian_provenance.json"
    authorization = validate_gaussian_authorization(_submission_scope(arguments), action="submit_canonical_slurm")
    if backend != "local" and authorization.get("status") != "authorized":
        return gaussian_remote_boundary(
            {
                "backend": backend,
                "target": target,
                "workdir": raw_workdir,
                "logical_task_id": logical_task_id,
                "task_family": family,
                "preflight": {
                    "status": "BLOCK",
                    "backend": backend,
                    "target": target,
                    "workdir": raw_workdir,
                    "reason": "authorization_required_before_remote_preflight",
                    "blockers": ["authorization_ticket_required"],
                },
                "node_strategy": {
                    "status": "blocked",
                    "reason": "authorization_required_before_node_selection",
                    "blockers": ["authorization_ticket_required"],
                },
                "authorization": authorization,
                "resource_contract": validate_gaussian_resource_contract(
                    arguments.get("resources")
                ),
                "active_conflict": {
                    "status": "SKIP",
                    "reason": "authorization_required_before_remote_queue_inspection",
                    "blockers": [],
                },
                "link0_check": {
                    "status": "SKIP",
                    "reason": "authorization_required_before_input_inspection",
                    "blockers": [],
                },
                "module_preflight": {
                    "status": "SKIP",
                    "reason": "authorization_required_before_remote_module_probe",
                    "blockers": [],
                },
                "job_id": None,
                "remote_mutation_performed": False,
                "blockers": ["authorization_ticket_required"],
            },
            status="BLOCK",
            side_effect_level="P5_remote_scheduler_write",
        )
    recovery_proposal, recovery_action, recovery_blockers = gaussian_recovery_action_admission(
        arguments,
        authorization=authorization,
        workdir=raw_workdir,
    )
    if recovery_blockers:
        return gaussian_remote_boundary(
            {
                "backend": backend,
                "target": target,
                "workdir": raw_workdir,
                "logical_task_id": logical_task_id,
                "authorization": authorization,
                "recovery_action": (
                    recovery_action.model_dump(mode="json") if recovery_action else None
                ),
                "recovery_proposal_id": (
                    recovery_proposal.proposal_id if recovery_proposal else None
                ),
                "remote_preflight_performed": False,
                "remote_mutation_performed": False,
                "blockers": list(recovery_blockers),
            },
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    lineage_preflight = gaussian_recovery_ledger_preflight(
        arguments, backend=backend, target=target, authorization=authorization
    )
    if lineage_preflight.get("status") == "BLOCK":
        return gaussian_remote_boundary(
            {
                "backend": backend,
                "target": target,
                "workdir": raw_workdir,
                "job_id": None,
                "remote_mutation_performed": False,
                "recovery_lineage": lineage_preflight,
                "blockers": ["recovery_ledger_preflight_failed"],
            },
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    return _GaussianSubmitAdmission(
        backend=backend,
        target=target,
        raw_workdir=raw_workdir,
        logical_task_id=logical_task_id,
        family=family,
        script_name=script_name,
        provenance_name=provenance_name,
        authorization=authorization,
        recovery_proposal=recovery_proposal,
        recovery_action=recovery_action,
        lineage_preflight=lineage_preflight,
    )


def _check_canonical_gaussian_submit(arguments, admission):
    module = optional_string(arguments.get("module")) or "Gaussian/16.A03"
    executable = optional_string(arguments.get("executable")) or "g16"
    remote_dispatch = (
        admission.backend == "remote" and arguments.get("fixture_sbatch_stdout") is None
        and not (arguments.get("dry_run") or arguments.get("render_only"))
    )
    if remote_dispatch and any(k.startswith("fixture_") and v is not None for k, v in arguments.items()):
        reasons = ["real_submission_requires_live_checks"]
        diagnostics = {}
        if any(k in arguments for k in ("fixture_module_probe_exit_code", "fixture_module_probe_stdout",
                                        "fixture_module_probe_stderr")):
            probe = gaussian_module_preflight_check(
                arguments, backend=admission.backend, target=admission.target, module=module, executable=executable,
            )
            diagnostics["module_preflight"] = probe
            if probe["status"] == "BLOCK":
                reasons.append("module_preflight_failed")
        return gaussian_remote_boundary(
            {"blockers": reasons, "scheduler_request_sent": False, **diagnostics},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    try:
        preflight = build_gaussian_submit_preflight(
            arguments,
            backend=admission.backend,
            target=admission.target,
            workdir=admission.raw_workdir,
            logical_task_id=admission.logical_task_id,
            family=admission.family,
            require_input_sha256=remote_dispatch or admission.recovery_action is not None,
        )
    except Exception as exc:
        preflight = {
            "status": "BLOCK",
            "backend": admission.backend,
            "target": admission.target,
            "workdir": admission.raw_workdir,
            "blockers": ["preflight_exception"],
            "failure_class": type(exc).__name__,
            "error": str(exc),
        }
    snapshot = ([], [], {"status": "failed"})
    try:
        snapshot = collect_gaussian_scheduler_snapshot(arguments, admission.backend, admission.target)
        node_strategy = select_gaussian_submit_node(
            arguments, backend=admission.backend, target=admission.target, family=admission.family,
            scheduler_snapshot=snapshot,
        )
    except Exception as exc:
        node_strategy = {
            "status": "blocked",
            "blockers": ["node_selection_exception"],
            "failure_class": type(exc).__name__,
            "error": str(exc),
        }
    blockers: list[str] = []
    if preflight["status"] != "PASS":
        blockers.append("preflight_failed")
    elif not gaussian_submission_names_valid(
        preflight["input_file"], gaussian_log_name(preflight["input_file"]),
        admission.script_name, admission.provenance_name,
    ):
        blockers.append("distinct_gaussian_submission_basenames_required")
    if node_strategy["status"] != "ok":
        blockers.append("node_selection_failed")
        blockers.extend(node_strategy.get("blockers") or [])
    if admission.authorization.get("status") != "authorized":
        blockers.append("authorization_ticket_required")
    resource_contract = validate_gaussian_resource_contract(arguments.get("resources"))
    if node_strategy.get("memory_capacity") == "unknown":
        resource_contract.setdefault("warnings", []).append("node_real_memory_unknown")
    if resource_contract["status"] != "PASS":
        blockers.append("resource_contract_failed")
    active_conflict = gaussian_active_workdir_conflict(
        arguments,
        scheduler_snapshot=snapshot,
        backend=admission.backend,
        target=admission.target,
        resolved_workdir=str(preflight.get("resolved_workdir") or admission.raw_workdir),
    )
    if active_conflict["status"] != "PASS":
        blockers.append("active_workdir_conflict")
    runtime = (
        build_gaussian_submit_runtime(arguments, node_strategy, family=admission.family)
        if node_strategy.get("status") == "ok"
        else {}
    )
    link0_runtime = runtime
    if runtime:
        effective = _submission_scope(arguments, runtime=runtime)
        if runtime.get("mem_per_cpu"):
            link0_runtime = {**runtime, "memory": effective["resources"]["mem"]}
        if effective != _submission_scope(arguments):
            checked_scope = validate_gaussian_authorization(effective, action="submit_canonical_slurm")
            admission.authorization.update(checked_scope)
            if checked_scope.get("status") != "authorized":
                blockers.append("authorization_ticket_required")
    link0_check = (
        gaussian_link0_resource_check(
            arguments,
            backend=admission.backend,
            target=admission.target,
            workdir=str(preflight.get("resolved_workdir") or admission.raw_workdir),
            input_file=optional_string(preflight.get("input_file")),
            runtime=link0_runtime,
        )
        if preflight.get("status") == "PASS" and runtime
        else {
            "status": "SKIP",
            "reason": "preflight_or_runtime_unavailable",
            "blockers": [],
        }
    )
    if preflight["status"] == "PASS" and runtime and link0_check.get("status") != "PASS":
        blockers.append("link0_resource_mismatch")
    module_preflight = gaussian_module_preflight_check(
        arguments,
        backend=admission.backend,
        target=admission.target,
        module=module,
        executable=executable,
    )
    if module_preflight["status"] == "BLOCK":
        blockers.append("module_preflight_failed")
    if blockers:
        return gaussian_remote_boundary(
            {
                "backend": admission.backend,
                "target": admission.target,
                "workdir": admission.raw_workdir,
                "logical_task_id": admission.logical_task_id,
                "task_family": admission.family,
                "preflight": preflight,
                "node_strategy": node_strategy,
                "authorization": admission.authorization,
                "resource_contract": resource_contract,
                "active_conflict": active_conflict,
                "link0_check": link0_check,
                "module_preflight": module_preflight,
                "job_id": None,
                "blockers": blockers,
            },
            status="BLOCK",
            side_effect_level="P5_remote_scheduler_write",
        )
    return _GaussianSubmitChecks(
        preflight=preflight,
        node_strategy=node_strategy,
        resource_contract=resource_contract,
        active_conflict=active_conflict,
        runtime=runtime,
        link0_check=link0_check,
        module=module,
        executable=executable,
        module_preflight=module_preflight,
    )


def _render_canonical_gaussian_submit(arguments, admission, checks):
    input_file = str(checks.preflight["input_file"])
    log_file = gaussian_log_name(input_file)
    script_text = render_gaussian_slurm_script(
        workdir=checks.preflight["resolved_workdir"],
        input_file=input_file,
        log_file=log_file,
        job_name=admission.logical_task_id,
        partition=str(checks.node_strategy["partition"]),
        node=str(checks.node_strategy["node"]),
        runtime=checks.runtime,
        module=checks.module,
        executable=checks.executable,
        scratch_root=optional_string(arguments.get("scratch_root")) or "$HOME/gaussian_scratch",
        checkpoint_output_dir=None,
        input_sha256=checks.preflight.get("input_sha256"),
    )
    submitted_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    provenance = build_gaussian_submit_provenance(
        arguments,
        logical_task_id=admission.logical_task_id,
        family=admission.family,
        input_file=input_file,
        runtime=checks.runtime,
        node=str(checks.node_strategy["node"]),
        partition=str(checks.node_strategy["partition"]),
        submitted_at=submitted_at,
        job_id=None,
    )
    if digest := checks.preflight.get("input_sha256"):
        provenance["input_sha256"] = digest
    return _GaussianSubmitPackage(input_file, script_text, provenance)


def _preview_canonical_gaussian_submit(arguments, admission, checks, package):
    preview_workdir = (
        str(Path(admission.raw_workdir).resolve())
        if admission.backend == "local"
        else str(checks.preflight["resolved_workdir"])
    )
    preview_script_path = (
        str(Path(preview_workdir) / admission.script_name)
        if admission.backend == "local"
        else f"{preview_workdir.rstrip('/')}/{admission.script_name}"
    )
    preview_provenance_path = (
        str(Path(preview_workdir) / admission.provenance_name)
        if admission.backend == "local"
        else f"{preview_workdir.rstrip('/')}/{admission.provenance_name}"
    )
    response_payload = compact_gaussian_submit_payload(
        arguments,
        {
            "backend": admission.backend,
            "target": admission.target,
            "workdir": preview_workdir,
            "requested_workdir": admission.raw_workdir,
            "logical_task_id": admission.logical_task_id,
            "task_family": admission.family,
            "input_file": package.input_file,
            "job_id": None,
            "node": checks.node_strategy["node"],
            "partition": checks.node_strategy["partition"],
            "runtime": checks.runtime,
            "preflight": checks.preflight,
            "node_strategy": checks.node_strategy,
            "authorization": admission.authorization,
            "resource_contract": checks.resource_contract,
            "active_conflict": checks.active_conflict,
            "link0_check": checks.link0_check,
            "module_preflight": checks.module_preflight,
            "submission": {
                "script_path": preview_script_path,
                "command_preview": build_gaussian_sbatch_command(
                    workdir=preview_workdir,
                    script_path=preview_script_path,
                    node=str(checks.node_strategy["node"]),
                    partition=str(checks.node_strategy["partition"]),
                    runtime=checks.runtime,
                    job_name=admission.logical_task_id,
                ),
                "script_text": package.script_text,
            },
            "provenance": package.provenance,
            "provenance_path": preview_provenance_path,
            "recovery_action": (
                admission.recovery_action.model_dump(mode="json") if admission.recovery_action else None
            ),
            "recovery_proposal_id": (
                admission.recovery_proposal.proposal_id if admission.recovery_proposal else None
            ),
            "remote_mutation_performed": False,
            "blockers": [],
        },
    )
    return gaussian_remote_boundary(
        response_payload,
        status="dry_run",
        scheduler_completed=False,
        side_effect_level="P0_readonly",
    )


def _submit_local_canonical_gaussian(arguments, admission, checks, package):
    workdir = Path(admission.raw_workdir).resolve()
    script_path = workdir / admission.script_name
    provenance_path = workdir / admission.provenance_name
    fixture = arguments.get("fixture_sbatch_stdout")
    stdout = str(fixture) if fixture is not None else "Submitted batch job LOCAL-G16-SMOKE"
    simulated = {"status": "completed", "exit_code": 0, "stdout": stdout}
    job_id = _confirmed_job_id(simulated) if fixture is not None else "LOCAL-G16-SMOKE"
    if not job_id:
        return gaussian_remote_boundary(
            {"backend": "local", "workdir": str(workdir), "job_id": None, **_failed_submission(simulated)},
            status="REVIEW", scheduler_completed=False, side_effect_level="P0_readonly",
        )
    if any(p.exists() or p.is_symlink() for p in (script_path, provenance_path)):
        return gaussian_remote_boundary(
            {"blockers": ["existing_gaussian_submission_artifact"], "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P0_readonly",
        )
    with script_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(package.script_text)
    package.provenance["job_id"] = job_id
    with provenance_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(package.provenance, indent=2) + "\n")
    lineage_execution = _post_submit_call(
        write_gaussian_recovery_lineage,
        arguments,
        backend=admission.backend,
        target=admission.target,
        replacement_job_id=job_id,
        provenance=package.provenance,
        ledger_preflight=admission.lineage_preflight,
    )
    recovery_attempt = None
    if admission.recovery_proposal and admission.recovery_action:
        recovery_attempt = _post_submit_call(
            _recovery_receipt,
            proposal=admission.recovery_proposal,
            decision=admission.recovery_action,
            logical_task_id=admission.logical_task_id,
            input_sha256=str(checks.preflight["input_sha256"]),
            input_hash_source=str(checks.preflight["input_hash_source"]),
            argv=build_gaussian_sbatch_command(
                workdir=str(workdir),
                script_path=str(script_path),
                node=str(checks.node_strategy["node"]),
                partition=str(checks.node_strategy["partition"]),
                runtime=checks.runtime,
                job_name=admission.logical_task_id,
            ),
            paths={
                "workdir": str(workdir),
                "input": str(workdir / package.input_file),
                "script": str(script_path),
                "provenance": str(provenance_path),
            },
            scheduler_job_id=job_id,
            stdout=stdout,
            stderr="",
            exit_code=0,
        )
    post_submit = (
        _verify_submission(
            arguments,
            target=admission.target,
            job_id=job_id,
            workdir=str(workdir),
            script_path=str(script_path),
            node=str(checks.node_strategy["node"]),
            partition=str(checks.node_strategy["partition"]),
            runtime=checks.runtime,
        )
        if arguments.get("fixture_scontrol_stdout") is not None
        else {"status": "SKIP", "reason": "local_fixture_without_scontrol", "blockers": []}
    )
    submit_blockers = []
    if post_submit.get("status") not in {"PASS", "SKIP"}:
        submit_blockers = ["post_submit_verification_failed", *post_submit.get("blockers", [])]
    if not _lineage_matches(lineage_execution, job_id):
        submit_blockers.append("recovery_lineage_write_failed")
    if recovery_attempt is not None and recovery_attempt.get("scheduler_job_id") != job_id:
        submit_blockers.append("recovery_attempt_record_failed")
        recovery_attempt = None
    status = "REVIEW" if submit_blockers else "submitted"
    response_payload = compact_gaussian_submit_payload(
        arguments,
        {
            "backend": admission.backend,
            "target": admission.target,
            "workdir": str(workdir),
            "logical_task_id": admission.logical_task_id,
            "task_family": admission.family,
            "input_file": package.input_file,
            "job_id": job_id,
            "node": checks.node_strategy["node"],
            "partition": checks.node_strategy["partition"],
            "runtime": checks.runtime,
            "preflight": checks.preflight,
            "node_strategy": checks.node_strategy,
            "authorization": admission.authorization,
            "resource_contract": checks.resource_contract,
            "active_conflict": checks.active_conflict,
            "link0_check": checks.link0_check,
            "module_preflight": checks.module_preflight,
            "submission": {
                "script_path": str(script_path),
                "command_preview": build_gaussian_sbatch_command(
                    workdir=str(workdir),
                    script_path=str(script_path),
                    node=str(checks.node_strategy["node"]),
                    partition=str(checks.node_strategy["partition"]),
                    runtime=checks.runtime,
                    job_name=admission.logical_task_id,
                ),
                "execution": {
                    "status": "completed",
                    "stdout": stdout,
                    "stderr": "",
                    "tool_id": "local-gaussian-canonical-submit-fixture",
                    "side_effect_level": "P5_remote_scheduler_write",
                },
            },
            "provenance": package.provenance,
            "provenance_path": str(provenance_path),
            "recovery_lineage": lineage_execution,
            "recovery_action": (
                admission.recovery_action.model_dump(mode="json") if admission.recovery_action else None
            ),
            "recovery_attempt_receipt": recovery_attempt,
            "post_submit_verification": post_submit,
            "blockers": submit_blockers,
            "submission_simulated": True,
            **({"retry_permitted": False, "next_action": "reconcile"} if submit_blockers else {}),
        },
    )
    return gaussian_remote_boundary(
        response_payload,
        status=status,
        scheduler_completed=False,
        side_effect_level="P5_remote_scheduler_write",
    )


def _submit_remote_canonical_gaussian(arguments, admission, checks, package):
    if blocked := _submission_lease_block(arguments):
        return blocked
    remote_script_path = f"{checks.preflight['resolved_workdir'].rstrip('/')}/{admission.script_name}"
    remote_provenance_path = f"{checks.preflight['resolved_workdir'].rstrip('/')}/{admission.provenance_name}"
    submit_command = build_gaussian_sbatch_command(
        workdir=str(checks.preflight["resolved_workdir"]),
        script_path=remote_script_path,
        node=str(checks.node_strategy["node"]),
        partition=str(checks.node_strategy["partition"]),
        runtime=checks.runtime,
        job_name=admission.logical_task_id,
    )
    try:
        command = guarded_gaussian_submission(
            scheduler="slurm", workdir=str(checks.preflight["resolved_workdir"]),
            input_file=package.input_file, input_sha256=checks.preflight.get("input_sha256"),
            script_name=admission.script_name, script=package.script_text, command=submit_command,
            provenance=(admission.provenance_name, json.dumps(package.provenance, indent=2) + "\n"),
        )
    except ValueError as exc:
        return gaussian_remote_boundary(
            {"blockers": [str(exc)], "scheduler_request_sent": False},
            status="BLOCK", side_effect_level="P5_remote_scheduler_write",
        )
    project_execution_record: JsonDict | None = None
    if arguments.get("project_lease_path") and arguments.get("project_operation"):
        project_execution_record = {
            "project_lease_path": arguments["project_lease_path"],
            "lease_id": arguments.get("lease_id"),
            "project_root": arguments.get("project_root"),
            "run_id": str(arguments.get("run_id") or f"gaussian.submit.{uuid.uuid4().hex}"),
            "operation": "submit",
            "action": "submit_canonical_gaussian_task",
            "engine": "gaussian",
            "target": admission.target,
            "task_path": str(checks.preflight["resolved_workdir"]),
            "remote_paths": [str(checks.preflight["resolved_workdir"])],
            "resources": _submission_scope(arguments, runtime=checks.runtime)["resources"],
        }
        started = record_scheduler_event(
            record_project_execution,
            {**project_execution_record, "event": "started", "status": "started"}
        )
        if started.get("status") != "ok":
            return gaussian_remote_boundary(
                {
                    "authorization": started,
                    "blockers": started.get("blockers") or ["execution_record_not_saved"],
                    "remote_mutation_performed": False,
                    "scheduler_request_sent": False,
                },
                status="BLOCK",
                side_effect_level="P5_remote_scheduler_write",
            )
    if arguments.get("fixture_sbatch_stdout") is not None:
        result = {
            "status": "completed",
            "stdout": str(arguments.get("fixture_sbatch_stdout") or ""),
            "stderr": "",
            "exit_code": 0,
            "tool_id": "remote-gaussian-canonical-submit-fixture",
            "side_effect_level": "P5_remote_scheduler_write",
            "command_preview": "bash -lc " + quote_linux(command),
        }
    else:
        result = run_observation(
            run_remote_process,
            job_id_parser=parse_scheduler_submit_job_id,
            target=admission.target,
            remote_command="bash -lc " + quote_linux(command),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=[],
            tool_id="remote-gaussian-canonical-submit",
            side_effect_level="P5_remote_scheduler_write",
        )
    job_id = _confirmed_job_id(result, target=admission.target)
    return _complete_remote_canonical_gaussian(
        arguments, admission, checks, package, remote_script_path=remote_script_path,
        remote_provenance_path=remote_provenance_path, submit_command=submit_command,
        project_execution_record=project_execution_record, result=result, job_id=job_id,
    )


def _post_submit_call(operation, *args, **kwargs):
    """A secondary write or verification must never erase the primary acknowledgement."""
    try:
        result = operation(*args, **kwargs)
    except Exception as error:
        return {"status": "failed", "failure_class": type(error).__name__}
    if not isinstance(result, dict):
        return {"status": "failed", "failure_class": "missing_receipt"}
    return result


def _recovery_receipt(**kwargs):
    return gaussian_recovery_attempt_receipt(**kwargs).model_dump(mode="json")


def _lineage_matches(result, job_id):
    entry = result.get("entry", {})
    return (
        result.get("status") in {"ok", "SKIP"} and isinstance(entry, dict)
        and str(result.get("replacement_job_id", job_id)) == str(entry.get("replacement_job_id", job_id)) == job_id
    )


def _verify_submission(arguments, **kwargs):
    if arguments.get("fixture_sbatch_stdout") is not None and arguments.get("fixture_scontrol_stdout") is None:
        return {"status": "BLOCK", "blockers": ["fixture_job_detail_missing"]}
    result = _post_submit_call(gaussian_post_submit_verification, arguments, **kwargs)
    if not isinstance(result.get("blockers", []), (list, tuple)):
        return {"status": "BLOCK", "blockers": ["post_submit_verification_invalid"]}
    if result.get("status") == "PASS" and not _verified_identity(result, kwargs["job_id"], kwargs["target"]):
        return {**result, "status": "BLOCK", "blockers": ["post_submit_job_id_mismatch"]}
    return result


def _verified_identity(verification, job_id, target):
    if str(verification.get("job_id", job_id)) != job_id:
        return False
    rows = []
    if "actual" in verification:
        rows.append(verification["actual"])
    if "job_detail" in verification:
        detail = verification["job_detail"]
        if not isinstance(detail, dict) or detail.get("status", "ok") != "ok":
            return False
        if detail.get("job_ids", [job_id]) != [job_id] or not scheduler_transport_matches(detail, target):
            return False
        jobs = detail.get("jobs")
        if not isinstance(jobs, list) or len(jobs) != 1:
            return False
        rows.extend(jobs)
    return all(
        isinstance(row, dict) and ("JobId" in row or "job_id" in row)
        and str(row.get("JobId", job_id)) == str(row.get("job_id", job_id)) == job_id
        for row in rows
    )


def _complete_remote_canonical_gaussian(arguments, admission, checks, package, *, remote_script_path,
    remote_provenance_path, submit_command, project_execution_record, result, job_id):
    if job_id:
        if arguments.get("fixture_sbatch_stdout") is not None:
            update_result = {
                "status": "completed",
                "tool_id": "remote-gaussian-provenance-update-fixture",
            }
        else:
            update_result = _post_submit_call(
                write_remote_gaussian_provenance_job_id,
                target=admission.target,
                provenance_path=remote_provenance_path,
                expected_sha256=hashlib.sha256((json.dumps(package.provenance, indent=2) + "\n").encode()).hexdigest(),
                job_id=job_id,
                timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            )
        post_submit = _verify_submission(
            arguments,
            target=admission.target,
            job_id=job_id,
            workdir=str(checks.preflight["resolved_workdir"]),
            script_path=remote_script_path,
            node=str(checks.node_strategy["node"]),
            partition=str(checks.node_strategy["partition"]),
            runtime=checks.runtime,
        )
    else:
        update_result = {"status": "skipped", "reason": "job_id_missing"}
        post_submit = {"status": "SKIP", "reason": "job_id_missing", "blockers": []}
    lineage_execution = (
        _post_submit_call(
            write_gaussian_recovery_lineage,
            arguments,
            backend=admission.backend,
            target=admission.target,
            replacement_job_id=job_id,
            provenance=package.provenance | {"job_id": job_id},
            ledger_preflight=admission.lineage_preflight,
        )
        if job_id
        else {"status": "SKIP", "reason": "job_id_missing"}
    )
    recovery_attempt = None
    if admission.recovery_proposal and admission.recovery_action and job_id:
        recovery_attempt = _post_submit_call(
            _recovery_receipt,
            proposal=admission.recovery_proposal,
            decision=admission.recovery_action,
            logical_task_id=admission.logical_task_id,
            input_sha256=str(checks.preflight["input_sha256"]),
            input_hash_source=str(checks.preflight["input_hash_source"]),
            argv=submit_command,
            paths={
                "workdir": str(checks.preflight["resolved_workdir"]),
                "input": f"{checks.preflight['resolved_workdir'].rstrip('/')}/{package.input_file}",
                "script": remote_script_path,
                "provenance": remote_provenance_path,
            },
            scheduler_job_id=job_id,
            stdout=str(result.get("stdout") or ""),
            stderr=str(result.get("stderr") or ""),
            exit_code=0 if result.get("status") == "completed" else None,
        )
    failure = {} if job_id else _failed_submission(result, target=admission.target)
    status = "submitted" if job_id else "REVIEW" if failure["submission_uncertain"] else "BLOCK"
    post_submit_blockers = list(post_submit.get("blockers") or [])
    if job_id and (not complete_remote_receipt(update_result, require_exit_code=False)
                   or not scheduler_transport_matches(update_result, admission.target)
                   or str(update_result.get("job_id", job_id)) != job_id):
        status = "REVIEW"
        post_submit_blockers.append("gaussian_provenance_update_failed")
    if status == "submitted" and (post_submit.get("status") != "PASS" or post_submit_blockers):
        status = "REVIEW"
    if job_id and not _lineage_matches(lineage_execution, job_id):
        status = "REVIEW"
        post_submit_blockers.append("recovery_lineage_write_failed")
    if recovery_attempt is not None and recovery_attempt.get("scheduler_job_id") != job_id:
        status = "REVIEW"
        post_submit_blockers.append("recovery_attempt_record_failed")
        recovery_attempt = None
    if project_execution_record is not None:
        execution_record = record_scheduler_event(
            record_project_execution,
            {
                **project_execution_record,
                "event": "completed" if job_id else "failed",
                "status": "uncertain" if failure.get("submission_uncertain") else status,
                "job_id": job_id,
                "result_summary": status if not failure.get("submission_uncertain") else
                    "reconcile:" + ",".join(failure["unconfirmed_job_ids"]),
            }
        )
        if execution_record.get("status") != "ok":
            status = "REVIEW"
            post_submit_blockers.append("gaussian_execution_record_failed")
            failure["persistence_status"] = "failed"
            if not job_id:
                failure["blockers"].append("gaussian_execution_record_failed")
    else:
        execution_record = None
    response_payload = compact_gaussian_submit_payload(
        arguments,
        {
            "backend": admission.backend,
            "target": admission.target,
            "workdir": str(checks.preflight["resolved_workdir"]),
            "requested_workdir": admission.raw_workdir,
            "logical_task_id": admission.logical_task_id,
            "task_family": admission.family,
            "input_file": package.input_file,
            "job_id": job_id,
            "node": checks.node_strategy["node"],
            "partition": checks.node_strategy["partition"],
            "runtime": checks.runtime,
            "preflight": checks.preflight,
            "node_strategy": checks.node_strategy,
            "authorization": admission.authorization,
            "resource_contract": checks.resource_contract,
            "active_conflict": checks.active_conflict,
            "link0_check": checks.link0_check,
            "module_preflight": checks.module_preflight,
            "submission": {
                "script_path": remote_script_path,
                "command_preview": submit_command,
                "execution": result,
            },
            "provenance": package.provenance | {"job_id": job_id},
            "provenance_path": remote_provenance_path,
            "provenance_execution": update_result,
            "recovery_lineage": lineage_execution,
            "recovery_action": (
                admission.recovery_action.model_dump(mode="json") if admission.recovery_action else None
            ),
            "recovery_attempt_receipt": recovery_attempt,
            "post_submit_verification": post_submit,
            "blockers": []
            if status == "submitted"
            else (
                [
                    *(
                        ["post_submit_verification_failed"]
                        if post_submit.get("status") != "PASS"
                        else []
                    ),
                    *post_submit_blockers,
                ]
                if job_id
                else []
            ),
            **failure,
            **({"resubmission_permitted": False, "scheduler_accepted": True,
                "scheduler_request_sent": True, "submission_attempted": True}
               if job_id and arguments.get("fixture_sbatch_stdout") is None else {}),
            **({"submission_simulated": True} if arguments.get("fixture_sbatch_stdout") is not None else {}),
            **({"retry_permitted": False, "next_action": "reconcile"} if status == "REVIEW" else {}),
            **({"execution_record": execution_record} if execution_record else {}),
        },
    )
    return gaussian_remote_boundary(
        response_payload,
        status=status,
        scheduler_completed=False,
        side_effect_level="P5_remote_scheduler_write",
    )
