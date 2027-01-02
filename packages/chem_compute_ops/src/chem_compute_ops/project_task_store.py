"""Small durable project-task context; history never grants execution authority."""

from __future__ import annotations

import base64
import binascii
import hashlib
import heapq
import json
import math
import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ops.output_identity import (
    matches_input_identity,
    safe_file_identity,
    safe_output_name,
)
from chem_compute_ops.project_authorization import (
    EVIDENCE_ROOT_ENV,
    assert_no_reparse_path,
    configured_authorization_context,
)
from chem_compute_ops.task_record_storage import (
    DB_SCHEMA,
    EVENT_SCHEMA,
    IMPORTED_EVENT_SCOPE,
    TASK_DIRECTORY,
    TASK_SCOPE,
    apply_record_changes,
    incomplete_collection_names,
    interrupted_vasp_analysis,
    matching_vasp_collection,
    parse_task_record_ref,
)


def _no_thread_identity() -> Any:
    return None


def _no_monitor(arguments: dict[str, Any], result: dict[str, Any]) -> Any:
    return {"status": "skipped", "reason": "independent_service_owns_monitoring"}


def _no_monitor_action(arguments: dict[str, Any]) -> Any:
    return {"status": "blocked", "blockers": ["project_monitor_integration_not_configured"]}


def _no_monitor_engine(arguments: dict[str, Any]) -> Any:
    return {"status": "blocked", "blockers": ["project_monitor_engine_integration_not_configured"]}


def _no_engine_tools(executor: Any, *, facade: Any=None) -> Any:
    return []


def _no_layout_operations() -> None:
    raise ValueError("project_layout_migration_not_configured")


def _no_geometry_recovery(arguments: dict[str, Any], source: Any, record: Any, executor: Any) -> Any:
    return {"status": "blocked", "blockers": ["geometry_recovery_adapter_not_configured"]}


@dataclass(frozen=True)
class TaskIntegrations:
    """Optional host integrations; ordinary services have no Codex dependency."""

    thread_identity: Callable[[], Any] = _no_thread_identity
    register_monitor: Callable[[dict[str, Any], dict[str, Any]], Any] = _no_monitor
    monitor_action: Callable[[dict[str, Any]], Any] = _no_monitor_action
    monitor_engine: Callable[[dict[str, Any]], Any] = _no_monitor_engine
    engine_tools: Callable[..., Any] = _no_engine_tools
    layout_operations: Callable[[], Any] = _no_layout_operations
    recover_geometry: Callable[[dict[str, Any], Any, Any, Any], Any] = _no_geometry_recovery


_DEFAULT_INTEGRATIONS = TaskIntegrations()
_TASK_INTEGRATIONS: ContextVar[TaskIntegrations | None] = ContextVar(
    "chem_compute_task_integrations", default=None
)


def configure_task_integrations(integrations: TaskIntegrations) -> None:
    """Configure a host adapter without importing the adapter in this package."""
    global _DEFAULT_INTEGRATIONS
    _DEFAULT_INTEGRATIONS = integrations


def task_integrations() -> TaskIntegrations:
    return _TASK_INTEGRATIONS.get() or _DEFAULT_INTEGRATIONS


@contextmanager
def task_integrations_scope(integrations: TaskIntegrations | None = None) -> Iterator[None]:
    token = _TASK_INTEGRATIONS.set(integrations or TaskIntegrations())
    try:
        yield
    finally:
        _TASK_INTEGRATIONS.reset(token)

CONTEXT_FIELDS = (
    "display_name",
    "remote_name",
    "local_bundle_dir",
    "engine",
    "backend",
    "target",
    "remote_root",
    "remote_workdir",
    "workdir",
    "task_family",
    "input_file",
    "gaussian_log_name",
    "tpr_path",
    "deffnm",
    "logical_task_id",
    "job_name",
    "module",
    "executable",
    "resources",
    "parameters",
    "manifest_path",
    "project_lease_path",
    "lease_id",
    "mpi_type",
    "mpi_library", "stack_limit",
    "launcher",
    "jobsub",
    "scheduler_dependency",
    "reviewed_slurm_script_sha256",
    "authorized_nodes",
    "scientific_spec",
    "adsorption_scientific_policy",
    "adsorption_scientific_review",
    "xy_centering_policy",
    "xy_centering_reference",
    "xy_centering_anchor_indices",
    "adsorbate_indices",
    "slab_indices",
    "fixed_layer_indices",
    "adsorbate_bond_pairs",
    "selective_dynamics_policy",
    "require_selective_dynamics",
    "min_adsorbate_height",
    "min_adsorbate_slab_distance",
    "min_lateral_image_distance",
    "min_vacuum_thickness",
    "candidate_source",
    "neb_path",
    "remote_input_sources",
    "expected_remote_hashes",
    "restart_files",
    "restart_identity",
    "electronic_restart_mode",
    "scheduler_workdir",
    "array_task_index",
    "source_directory",
    "input_path",
    "input_paths",
    "aimd_run_id",
    "aimd_attempt",
    "openmm_seeds",
)
IDENTITY_FIELDS = ("engine", "target", "remote_workdir", "aimd_run_id", "openmm_seeds")
TASK_AUTHORITY_SCHEMA = "chem_compute.task-authority.v1"
TASK_AUTHORITY_SCOPE = TASK_SCOPE
_AUTHORITY_MAX_TEXT_LENGTH = 160
_AUTHORITY_MAX_LIST_ITEMS = 32
_TASK_STAGES = (
    "prepared", "submitted", "running", "completed", "collected", "scientifically_qualified"
)
TASK_INTENT_SCHEMA = {
    "type": "object",
    "description": "Short local task purpose and stop conditions. Save full research goals in ResearchPlanStore first; link tasks by objective_ref/branch_ref/research_question_ref.",
    "properties": {
        "goal": {"type": "string", "minLength": 1, "maxLength": _AUTHORITY_MAX_TEXT_LENGTH},
        **{
            key: {
                "type": "array",
                "maxItems": 8,
                "items": {"type": "string", "maxLength": _AUTHORITY_MAX_TEXT_LENGTH},
            }
            for key in ("deliverables", "stop_conditions", "review_questions")
        },
        "stop_after": {"type": "string", "enum": [stage for stage in _TASK_STAGES if stage != "running"]},
    },
    "required": ["goal"],
    "additionalProperties": False,
}
_AUTHORITY_QUALIFICATION_CEILINGS = {
    "not_qualified",
    "engineering_validation",
    "internal_review",
    "publication_ready",
}


def _safe_authority_text(value: object) -> str:
    """Bound explanation text while removing secrets and local/remote paths."""
    text = value.strip() if isinstance(value, str) else ""
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    text = re.sub(
        r"(?i)\b(password|secret|token|api[_ -]?key|authorization)\b\s*[:=]\s*[^,;\s]+",
        r"\1=[redacted]",
        text,
    )
    text = re.sub(r"(?i)\bBearer\s+[^\s,;]+", "Bearer [redacted]", text)
    text = re.sub(r"(?<![\w])(?:[A-Za-z]:\\|/)[^,;\s]+", "[path]", text)
    return text[:_AUTHORITY_MAX_TEXT_LENGTH]


def _safe_authority_messages(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    messages = [_safe_authority_text(item) for item in value]
    return list(dict.fromkeys(item for item in messages if item))[:_AUTHORITY_MAX_LIST_ITEMS]


def _safe_task_intent(value: object, *, legacy: bool = False) -> JsonDict:
    oversized = isinstance(value, dict) and isinstance(value.get("goal"), str) and len(value["goal"]) > _AUTHORITY_MAX_TEXT_LENGTH
    if oversized and not legacy:
        raise ValueError("task_intent_goal_too_long_use_research_objective")
    if not isinstance(value, dict) or not (goal := value["goal"] if oversized else _safe_authority_text(value.get("goal"))):
        return {}
    return {
        "goal": goal,
        **{
            key: _safe_authority_messages(value[key])[:8]
            for key in ("deliverables", "stop_conditions", "review_questions")
            if key in value
        },
        **({"stop_after": value["stop_after"]} if value.get("stop_after") in _TASK_STAGES else {}),
    }


def research_references(record: JsonDict) -> JsonDict:
    from chem_compute_ops.research_plan_store import research_binding

    return research_binding(record)


def validate_research_references(arguments: JsonDict, previous: JsonDict) -> JsonDict:
    refs = research_references(previous)
    for key in ("objective_ref", "branch_ref", "research_question_ref"):
        if key in arguments:
            if refs.get(key) and arguments[key] != refs[key]:
                raise ValueError("task_research_reference_conflict:" + key)
            refs[key] = arguments[key]
    if not any(refs.get(key) for key in ("objective_ref", "branch_ref", "research_question_ref")):
        return {"objective_binding": "legacy_unbound"}
    if not all(isinstance(refs.get(key), str) and refs[key] for key in ("objective_ref", "branch_ref", "research_question_ref")):
        raise ValueError("task_research_references_incomplete")
    research_branch_state({**arguments, **refs})
    return {**refs, "objective_binding": "bound"}


def research_branch_state(refs: JsonDict) -> JsonDict:
    from chem_compute_ops.research_plan_store import ResearchPlanStore

    objective = ResearchPlanStore(configured_authorization_context(refs)["project_root"]).read_objective(refs["objective_ref"])
    state = (objective or {}).get("branch_states", {}).get(refs["branch_ref"])
    if state is None or state["research_question_ref"] != refs["research_question_ref"]:
        raise ValueError("research_branch_reference_mismatch")
    return state


def _scheduler_terminal_stage(value: object) -> str | None:
    state = str(value or "").split(" ", 1)[0].rstrip("+")
    return {
        "COMPLETED": "completed",
        "CANCELLED": "cancelled",
        "TIMEOUT": "timeout",
        "DEADLINE": "timeout",
        "FAILED": "failed",
        "NODE_FAIL": "failed",
        "OUT_OF_MEMORY": "failed",
        "OOM": "failed",
        "PREEMPTED": "failed",
        "BOOT_FAIL": "failed",
    }.get(state)


def allocation_stage(value: object) -> str:
    state = str(value or "").split(" ", 1)[0]
    if state in {"RUNNING", "COMPLETING", "CONFIGURING"}:
        return "running"
    return _scheduler_terminal_stage(state) or "submitted"


def _canonical_task_stage(value: object) -> str:
    """Normalize lifecycle names retained by older durable task records."""
    stage = str(value or "")
    return {
        "qualified": "scientifically_qualified",
        "complete": "completed",
    }.get(stage, stage)


def _task_stage_rank(value: object) -> int:
    stage = _canonical_task_stage(value)
    try:
        return _TASK_STAGES.index(stage)
    except ValueError:
        return -1


def _intermediate_observation(record: JsonDict) -> bool:
    parameters = record.get("parser_parameters")
    return isinstance(parameters, dict) and parameters.get("intermediate_observation") is True


def _has_collected_gaussian_analysis(record: JsonDict) -> bool:
    return bool(
        (record.get("context") or {}).get("engine") == "gaussian"
        and record.get("scheduler_terminal_confirmed") is True
        and not incomplete_collection_names(record)
        and not _intermediate_observation(record)
        and record.get("output_origin") == "collected"
        and record.get("parser_contract")
        and record.get("analysis_id")
        and record.get("output_identity")
    )


def _verified_terminal_states(record: JsonDict, observation: JsonDict) -> dict[str, str]:
    """Selected, confirmed jobs only; never infer states from old resource rows."""
    jobs = record.get("job_ids")
    if not (
        jobs and observation.get("job_ids") == jobs
        and record.get("scheduler_terminal_confirmed") is True
        and observation.get("scheduler_terminal_confirmed") is True
        and not record.get("submission_uncertain")
    ):
        return {}
    states = observation.get("scheduler_states")
    if record.get("action") == "reconcile" and observation.get("status") == "observed":
        from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

        accounting = observation.get("accounting") or {}
        states = [confirmed_slurm_state(accounting.get(job)) for job in jobs]
    elif record.get("action") not in {"status", "monitor"} or observation.get("scheduler_identity_verified") is not True:
        return {}
    if not isinstance(states, list) or len(states) != len(jobs):
        return {}
    selected = {str(job): str(state) for job, state in zip(jobs, states, strict=True)}
    if len(selected) != len(jobs) or not all(
        re.fullmatch("[A-Z_]+", state) and _scheduler_terminal_stage(state) for state in selected.values()
    ):
        return {}
    return selected


def _timeout_only(states: dict[str, str]) -> bool:
    return bool(states) and all(state in {"TIMEOUT", "DEADLINE"} for state in states.values())


def _observed_task_stage(record: JsonDict, result: JsonDict) -> str:
    action, status = record.get("action"), record.get("status")
    assessment = record.get("assessment")
    if (
        isinstance(assessment, dict)
        and assessment.get("scientific_qualification_passed") is True
        and assessment.get("qualification_ceiling") == "engineering_validation"
        and record.get("output_origin") in {"collected", "local_import"}
    ):
        return "scientifically_qualified"
    if action == "collect" and (
        status == "collected"
        or (status == "ok" and record.get("output_origin") == "collected" and record.get("output_identity"))
    ):
        return "collected"
    if (
        action == "analyze" and status == "analyzed"
        and result.get("collect_executed") is True and result.get("collection_status") == "completed"
        and result.get("integrity_passed") is True and record.get("output_origin") == "collected"
        and record.get("output_identity") and record.get("scheduler_terminal_confirmed") is True
    ):
        return "collected"
    if _has_collected_gaussian_analysis(record):
        return "collected"
    if record.get("local_run_id") and action in {"submit", "status", "monitor", "reconcile"}:
        local = record.get("local_process_status")
        if local in {"running", "completed", "failed", "timeout"}:
            return str(local)
        return "submitted"
    if action == "record_ssh_fallback" or (action in {"adopt", "reconcile"} and status == "adopted"):
        receipt = result
        if action == "record_ssh_fallback":
            receipt = result.get("ssh_fallback_execution") or record.get("ssh_fallback_execution") or {}
        stage = allocation_stage(receipt.get("scheduler_state"))
        if stage == "running" or record.get("scheduler_terminal_confirmed"):
            return stage
    if action in {"status", "monitor", "reconcile"}:
        if status == "completed" or (
            record.get("scheduler_terminal_confirmed")
            and result.get("accounting")
            and all(
                _scheduler_terminal_stage(item.get("state")) == "completed"
                for item in result["accounting"].values()
            )
        ):
            return "completed"
        if status == "failed" and _timeout_only(_verified_terminal_states(record, result)):
            return "timeout"
        if status in {"failed", "cancelled", "timeout"}:
            return str(status)
        accounting = result.get("accounting")
        if record.get("scheduler_terminal_confirmed") and isinstance(accounting, dict) and accounting:
            stages = [_scheduler_terminal_stage(item.get("state")) for item in accounting.values()]
            if "failed" in stages:
                return "failed"
            if "timeout" in stages:
                return "timeout"
            if all(stage == "cancelled" for stage in stages):
                return "cancelled"
            return "failed"
        if status == "running":
            return "running"
    if record.get("mlip_batch"):
        return "completed"
    if ((record.get("context") or {}).get("engine", record.get("engine")) == "ml" and result.get("source_mode") == "real.local"
            and result.get("execution_performed") is True
            and result.get("execution_completed") is True and not record.get("blockers")):
        return "completed"
    if record.get("job_ids"):
        return "submitted"
    if action in {"prepare", "recover_inputs"} and status in {
        "ok", "planned", "prepared", "inputs_recovered", "stage_inputs_prepared"
    } and not record.get("blockers"):
        return "prepared"
    return "planned"


def _gaussian_log_name(context: JsonDict) -> str | None:
    name = context.get("gaussian_log_name")
    if not name and context.get("input_file"):
        return PurePosixPath(context["input_file"]).stem + ".log"
    return name if isinstance(name, str) else None


def _retained_gaussian_log(record: JsonDict) -> JsonDict | None:
    """Reconstruct a single log manifest, without opening the file while listing tasks."""
    from chem_compute_ops.output_identity import verify_collection_file_claims

    context = record.get("context") or {}
    receipt = (record.get("operation_results") or {}).get("collect") or {}
    if (context.get("engine") != "gaussian" or context.get("backend") != "remote"
            or record.get("scheduler_terminal_confirmed") is not True or record.get("submission_uncertain")
            or incomplete_collection_names(record) or record.get("output_origin") != "collected"
            or not isinstance(receipt, dict) or receipt.get("status") != "collected"
            or receipt.get("output_identity") != record.get("output_identity")
            or not all(record.get(k) and record[k] == receipt.get(k) for k in ("task_id", "project_root"))):
        return None
    source = (receipt.get("details") or {}).get("collection") or {}
    files = source.get("artifacts") if isinstance(source, dict) else None
    if (not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], dict)
            or source.get("status") != "collected" or source.get("deferred") or source.get("blockers")
            or not source.get("remote_workdir") or source["remote_workdir"] != context.get("remote_workdir")
            or not isinstance(source.get("local_dir"), str)):
        return None
    row = files[0]
    name = row.get("name")
    identity = safe_file_identity(record.get("output_identity"))
    if (not isinstance(name, str) or name != _gaussian_log_name(context)
            or set(identity) != {name} or not name.lower().endswith((".log", ".out"))):
        return None
    fact = identity[name]
    if not (row.get("local_sha256") == row.get("remote_sha256") == fact["sha256"]):
        return None
    root = Path(record["project_root"])
    directory = Path(source["local_dir"])
    if not directory.is_relative_to(root):
        return None
    try:
        verify_collection_file_claims(row, project_root=root, local_dir=directory,
                                      remote_workdir=source["remote_workdir"],
                                      sha256=fact["sha256"], size=fact["bytes"])
    except (ValueError, OSError):
        return None
    return {"collection_status": "completed", "local_dir": str(directory),
            "artifacts": [dict(row, local_path=str(directory / name))]}


def _task_next_call(record: JsonDict, action: str, *, stop_after: str | None) -> JsonDict | None:
    from chem_compute_core.execution_mode import (
        ExecutionMode,
        active_execution_mode,
        configured_execution_mode,
    )

    if not record.get("task_id"):
        return None
    arguments = {"task_id": record["task_id"]}
    if record.get("project_root"):
        arguments["project_root"] = record["project_root"]
    if action == "reconcile":
        return {"tool": "chem_compute_project_reconcile", "arguments": arguments}

    context = record.get("context") or {}
    engine = context.get("engine")
    if "project_root" not in arguments:
        return None
    if action == "submit" and engine in {"gaussian", "vasp"} and context.get("backend") == "remote":
        # Reopen the already staged files, not the structure-generation request.
        # A preview still has to recheck the remote inputs; it grants no authority.
        if (active_execution_mode() or configured_execution_mode()) is ExecutionMode.CONTROLLED:
            return None
        plan = record.get("preparation_plan") or {}
        pin = _safe_input_identity(record)
        if (plan.get("engine_adapter_version") or not context.get("remote_workdir")
                or record.get("job_ids") or record.get("blockers")
                or not matches_input_identity(pin, record.get("input_identity"))):
            return None
        if engine == "gaussian":
            if set(pin) != {context.get("input_file")}:
                return None
        elif not all(plan.get(key) for key in ("input_sha256", "script_sha256", "resource_plan_sha256")):
            return None
        return {
            "tool": "chem_compute_project_submit",
            "arguments": {**arguments, "engine": engine, "execute": False, "expected_input_identity": pin},
        }
    if action in {"collect", "analyze", "review"} and engine == "md" and context.get("aimd_run_id"):
        # Reopen the native archive, not a new calculation or a guessed file list.
        # Status checks current files; compare its receipt to the saved observation.
        observation = record.get("last_observation") or {}
        collection = (observation.get("monitor") or {}).get("collection") or {}
        digest = observation.get("receipt_sha256")
        expected = "partial_optimization" if action == "review" else "verified_local_outputs"
        if (collection.get("status") != expected
                or (record.get("last_observation_attempt") or {}).get("retained_previous")
                or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            return None
        return {
            "tool": "chem_compute_call_tool",
            "arguments": {
                "server": "md-engine", "tool": "md_engine_aimd_run",
                "arguments": {"operation": "status", "project_root": arguments["project_root"],
                              "run_id": context["aimd_run_id"], "attempt": context.get("aimd_attempt", 1)},
            },
            "compare_receipt_sha256": digest,
        }
    arguments["execute"] = True
    if action == "monitor" and (context.get("aimd_run_id") or context.get("openmm_seeds")):
        return {"tool": "chem_compute_project_monitor", "arguments": arguments}
    if record.get("local_run_id"):
        tool = {"monitor": "status", "collect": "collect", "analyze": "analyze"}.get(action)
        if tool:
            return {"tool": "chem_compute_project_" + tool, "arguments": arguments}
    if engine == "orca" and context.get("backend") == "remote":
        # The saved native plan knows which output names belong to the run
        # (e.g. a same-stem XYZ can be an input). Never guess from the suffix.
        plan = record.get("preparation_plan") or {}
        if not str(plan.get("engine_adapter_version", "")).startswith("chem.compute.orca."):
            return None
        if action == "monitor" and record.get("job_ids"):
            return {"tool": "chem_compute_project_status", "arguments": arguments}
        if record.get("scheduler_terminal_confirmed") is not True:
            return None
        if action == "collect" and context.get("remote_workdir"):
            if stop_after != "collected":
                arguments["parse"] = True
            return {"tool": "chem_compute_project_collect", "arguments": arguments}
        if action == "analyze" and record.get("output_origin") == "collected" and record.get("output_identity"):
            return {"tool": "chem_compute_project_analyze", "arguments": arguments}
        return None
    if action == "monitor" and record.get("job_ids") and (
        engine in {"vasp", "gaussian"}
        or (engine == "md" and context.get("remote_workdir"))
        or (engine == "ml" and context.get("manifest_path"))
    ):
        return {"tool": "chem_compute_project_status", "arguments": arguments}
    if engine == "gaussian" and action == "analyze" and (collection := _retained_gaussian_log(record)):
        path = Path(collection["artifacts"][0]["local_path"]).relative_to(record["project_root"])
        return {"tool": "chem_compute_project_analyze",
                "arguments": {**arguments, "engine": engine, "backend": "remote", "log_path": path.as_posix()}}
    if engine == "vasp" and action == "analyze" and record.get("retained_vasp_collection"):
        # A verified OUTCAR can be diagnosed without the original input
        # digests required by assessment. Parse once; never infer eligibility.
        if (
            not record.get("analysis_id") and "OUTCAR" in (record.get("output_identity") or {})
            and not {"INCAR", "POSCAR"}.issubset(_safe_input_identity(record))
            and (active_execution_mode() or configured_execution_mode()) in {
                ExecutionMode.ASSIST, ExecutionMode.REPRODUCIBLE,
            }
            and _matches_retained_collection(record)
        ):
            return {"tool": "chem_compute_project_analyze", "arguments": arguments}
        return {"tool": "chem_compute_project_vasp_assess", "arguments": arguments}
    if action != "collect":
        return None
    if (
        engine == "ml"
        and context.get("backend") == "remote"
        and record.get("mlip_batch")
        and context.get("manifest_path")
    ):
        return {"tool": "chem_compute_project_collect", "arguments": arguments}
    if record.get("scheduler_terminal_confirmed") is not True or context.get("backend") != "remote":
        return None
    if engine == "gaussian" and context.get("remote_workdir"):
        log_name = _gaussian_log_name(context)
        if log_name:
            arguments["artifact_names"] = [log_name]
            if stop_after != "collected":
                arguments.update(parse=True, gaussian_log_name=log_name)
            return {"tool": "chem_compute_project_collect", "arguments": arguments}
    if engine == "md" and context.get("remote_workdir") and context.get("tpr_path"):
        return {"tool": "chem_compute_project_collect", "arguments": arguments}
    if (
        engine == "vasp"
        and context.get("task_family") in {"relax", "adsorption", "static", "frequency", "phonon", "cell_relax"}
    ):
        names = ["OUTCAR"]
        if context["task_family"] in {"relax", "adsorption", "cell_relax"}:
            names.append("CONTCAR")
        spec = vasp_review_spec(record, {})
        if context["task_family"] == "static" or spec.get("require_vasprun_xml") is True:
            names.append("vasprun.xml")
        try:
            remote_child = remote_vasp_recovery_hashes(record)
        except ValueError:
            return None
        if remote_child or not context.get("workdir"):
            names.extend(("INCAR", "POSCAR", "KPOINTS"))
        return {
            "tool": "chem_compute_project_collect",
            "arguments": {**arguments, "artifact_names": names},
        }
    return None


def analysis_identity(record: JsonDict, native_signature: str | None) -> str:
    """Bind the parser's optional cache key to this project, attempt and output set."""
    binding = {
        "schema": "chem.compute.analysis-identity.v1",
        "project": record["project_root_sha256"],
        "task": record["task_id"],
        "calculation": record["calculation_id"],
        "outputs": record["output_identity"],
        **({"analysis_inputs": record["analysis_input_identity"]} if record.get("analysis_input_identity") else {}),
        "origin": record["output_origin"],
        "parser": record["parser_contract"],
        "options": record.get("parser_parameters", {}),
        **({"native_signature": native_signature} if native_signature else {}),
    }
    return "analysis." + hashlib.sha256(
        json.dumps(binding, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    ).hexdigest()


def _bound_analysis(record: JsonDict) -> JsonDict | None:
    """Exclude prior attempts, partial observations and invalidated analyses."""
    result = (record.get("operation_results") or {}).get("analyze")
    if (
        not isinstance(result, dict)
        or not record.get("analysis_id")
        or not record.get("output_identity")
    ):
        return None
    if (
        not isinstance(result.get("analysis_result"), dict)
        or not result["analysis_result"]
        or result.get("task_id") != record.get("task_id")
        or not record.get("parser_contract")
        or result.get("parser_contract") != record["parser_contract"]
        or result.get("output_origin") != record.get("output_origin")
        or safe_file_identity(result.get("output_identity")) != record["output_identity"]
        or result.get("parser_parameters", {}) != record.get("parser_parameters", {})
        or safe_file_identity(result.get("analysis_input_identity"))
        != record.get("analysis_input_identity", {})
    ):
        return None
    if result.get("status") == "analyzed":
        # Native receipts store the cache ID. The task stores an independently
        # computed identity. Validate both, including on pre-existing records.
        signature = result.get("analysis_signature")
        if (
            not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature)
            or result.get("analysis_id") != "analysis." + signature
            or result.get("output_parsed") is not True
            or result.get("integrity_passed") is not True
            or not all(record.get(k) for k in ("project_root_sha256", "task_id", "calculation_id", "output_origin"))
            or record["analysis_id"] != analysis_identity(record, signature)
        ):
            return None
    elif (result.get("status") not in {"ok", "completed"}
          or result.get("analysis_id", record["analysis_id"]) != record["analysis_id"]):
        return None
    return result


def _force_comparison(data: JsonDict) -> JsonDict:
    criteria = data.get("convergence")
    diagnostic = data.get("diagnostic_summary")
    if (not isinstance(criteria, dict) or criteria.get("mode") not in {"ionic", "ionic_and_electronic"}
            or not isinstance(diagnostic, dict) or diagnostic.get("force_scope") == "finite_difference_series"
            or data.get("scalar_scope") == "finite_difference_series"):
        return {}
    # Without a stop marker, compare observed forces but never infer convergence.
    if criteria["mode"] == "ionic" and type(diagnostic.get("endpoint_force_below_negative_ediffg")) is not bool:
        return {}
    settings = (data.get("outcar_summary") or {}).get("ionic_settings") or {}
    if str(settings.get("IBRION")) in {"-1", "0", "5", "6", "7", "8"}:
        return {}
    thresholds = criteria.get("thresholds")
    target = thresholds.get("EDIFFG") if isinstance(thresholds, dict) else None
    if type(target) not in (int, float) or not math.isfinite(target) or target >= 0:
        return {}
    result = {"force_threshold_ev_per_ang": -target}
    force = diagnostic.get("active_max_force_ev_per_ang")
    if type(force) in (int, float) and math.isfinite(force) and force >= 0:
        ratio = force / -target
        if math.isfinite(ratio):
            result["active_force_to_target_ratio"] = ratio
    return result


def _msd_summary(data: JsonDict, *receipts: JsonDict) -> JsonDict:
    from chem_compute_ops.workbench_msd import finite_metric, verified_msd_fit, xvg_receipt_matches

    fit = data.get("msd_fit_diagnostics")
    if not isinstance(fit, dict):
        return {}
    versioned = data.get("analysis_kind") == "msd" or "profile_id" in fit or "msd_parameters" in data
    if versioned and (verified_msd_fit(data) is None
                      or not all(xvg_receipt_matches(data, receipt) for receipt in receipts)):
        return {"status": "unavailable", "reason": "msd_fit_binding_invalid"}
    # Old summaries contain just status, reason and an optional candidate.
    summary = {k: fit[k] for k in (
        "status", "reason", "sample_count", "fit_count", "actual_fit_window",
        "limitations", "profile_id", "qualification", "source_sha256",
    ) if k in fit}
    if fit.get("status") in ("unavailable", "partial", "insufficient", "failed", "blocked", "review"):
        return summary
    d = fit.get("candidate_diffusion_cm2_s")
    if fit.get("status") != "estimated" or fit.get("reason") or not finite_metric(d) or d < 0:
        return {"status": "unavailable", "reason": "msd_fit_candidate_invalid"}
    summary.update({k: fit[k] for k in (
        "slope", "slope_unit", "r_squared", "candidate_diffusion_cm2_s", "log_log_exponent",
    ) if k in fit})
    return summary


def analysis_metrics(receipt: JsonDict) -> JsonDict:
    """Keep units and distinguish total, active and molecular quantities."""
    data = receipt.get("analysis_result") or {}
    fields = (
        "energy_ev",
        "max_force_ev_per_ang",
        "failure_class",
        "analysis_kind",
        "normal_termination",
        "error_termination",
        "last_scf_energy_hartree",
        "energy_scope",
        "energy_hartree",
        "frequency_count",
        "imaginary_frequency_count",
        "parser_status",
        "qualification_ceiling",
    )
    metrics = {k: data[k] for k in fields if data.get(k) is not None}
    if data.get("energy_scope") == "external_converged_scf":
        # Historical imports without process evidence have unknown wall time, not zero.
        metrics["reported_process_wall_seconds"] = data.get("reported_process_wall_seconds")
    quality = data.get("quality")
    if isinstance(quality, dict) and "method_species_binding" in quality:
        metrics["quality"] = {key: quality[key] for key in (
            "status", "method_species_binding", "blockers", "scientifically_qualified",
        ) if key in quality}
    if data.get("analysis_kind") == "dos":
        plot = data.get("plot_data")
        if isinstance(plot, dict) and plot.get("schema_version") == "chem.compute.vasp.dos-plot.v1":
            metrics["plot_data_available"] = bool(plot.get("series"))
            metrics["plot_row_count"] = plot.get("row_count")
            metrics["plot_projection"] = plot.get("projection")
        elif data.get("dos_diagnostic"):
            metrics["plot_data_available"] = False
            metrics["dos_diagnostic"] = data["dos_diagnostic"]
    convergence = data.get("convergence")
    if isinstance(convergence, dict):
        metrics["convergence"] = {
            k: convergence[k] for k in ("mode", "status", "thresholds") if k in convergence
        }
    for key in ("diagnostic_summary", "thermochemistry", "energy_selection"):
        if isinstance(data.get(key), dict):
            metrics[key] = {k: v for k, v in data[key].items() if isinstance(v, (str, int, float))}
    if isinstance(data.get("thermochemistry"), dict):
        limits = data["thermochemistry"].get("qualification_blockers")
        if isinstance(limits, list) and all(isinstance(item, str) for item in limits):
            metrics["thermochemistry"]["qualification_blockers"] = list(limits)
    if diagnostic := metrics.get("diagnostic_summary"):
        diagnostic.update(_force_comparison(data))
    if isinstance(data.get("checks"), dict):
        metrics["checks"] = {
            k: v.get("status", "unknown") for k, v in data["checks"].items() if isinstance(v, dict)
        }
    sampling = data.get("sampling_diagnostics")
    if isinstance(sampling, dict):
        series = sampling.get("series") or []
        metrics["sampling_diagnostics"] = {
            **{
                k: sampling[k]
                for k in (
                    "status",
                    "reason",
                    "sample_count",
                    "time_axis_label",
                    "value_axis_label",
                    "profile_id",
                    "qualification",
                    "limitations",
                )
                if k in sampling
            },
            "series_count": len(series),
            "series": [
                {
                    k: item[k]
                    for k in (
                        "label",
                        "status",
                        "reason",
                        "mean",
                        "sample_sd",
                        "effective_sample_count",
                        "correlated_sem",
                    )
                    if k in item
                }
                for item in series[:12]
            ],
        }
    if fit := _msd_summary(data, receipt):
        metrics["msd_fit_diagnostics"] = fit
    return metrics


def label_binding(record: JsonDict) -> str | None:
    if record.get("calculation_id"):
        # A verified requeue keeps the job number and inputs but starts another run.
        identity = record.get("scheduler_identity") or {}
        if identity.get("requeue_verified"):
            # A resize changes the accounting segment, not this run's labels.
            segment = identity.get("requeue_segment_sluid", identity.get("sluid"))
            attempt = [record["calculation_id"], segment, identity.get("submit_time")]
            return hashlib.sha256(json.dumps(attempt).encode()).hexdigest()
        return str(record["calculation_id"])
    if record.get("analysis_id") and record.get("output_identity"):
        data = [record["analysis_id"], record["output_identity"]]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return None


def task_review(record: JsonDict, *, replay: bool = False) -> JsonDict:
    """Review only evidence bound to this calculation. Never authorize a transition here."""
    return _task_review(record, _bound_analysis(record), replay=replay)


def _task_review(record: JsonDict, bound: JsonDict | None, *, replay: bool = False) -> JsonDict:
    context = record.get("context") or {}
    supplements = (record.get("supplements") or {}).values()
    labels = {}
    binding = label_binding(record) if supplements else None
    for note in sorted(supplements, key=lambda item: item.get("recorded_at_ns", 0)):
        if binding and note.get("label_binding") == binding:
            labels.update(note.get("labels") or {})
    review: JsonDict = {"labels": labels, "task_family": context.get("task_family"),
                        "source_rechecked": False}
    analysis = (bound or {}).get("analysis_result") or {}
    diagnostic = analysis.get("diagnostic_summary") or {}
    flags = []
    if analysis.get("error_termination") is True or analysis.get("normal_termination") is False:
        flags.append("termination_incomplete")
    checks = analysis.get("checks")
    blocked = sorted(name for name, check in (checks if isinstance(checks, dict) else {}).items()
                     if isinstance(check, dict) and str(check.get("status")).lower() in {"block", "blocked", "failed"})
    if blocked:
        flags.append("check_blocked")
        review["blocked_checks"] = blocked
    imaginary = analysis.get("imaginary_frequency_count")
    if type(imaginary) is int and imaginary > 0:
        flags.append("imaginary_modes")
    if analysis.get("analysis_kind") == "dos" and analysis.get("dos_diagnostic") and not analysis.get("plot_data"):
        flags.append("dos_unavailable")
    sampling = {}
    fit = _msd_summary(analysis, bound or {}, record)
    for prefix, sample in (("sampling", analysis.get("sampling_diagnostics")), ("msd_fit", fit)):
        if isinstance(sample, dict):
            for key in ("status", "reason"):
                if isinstance(sample.get(key), str):
                    sampling[prefix + "_" + key] = sample[key]
    if any(sampling.get(k) in {"blocked", "review", "failed", "insufficient", "unavailable", "partial"}
           for k in ("sampling_status", "msd_fit_status")):
        flags.append("sampling_review")
    convergence = analysis.get("convergence")
    status = convergence.get("status") if isinstance(convergence, dict) else None
    warnings = (bound or {}).get("scientific_warnings") or analysis.get("scientific_warnings") or []
    if status == "not_converged" or "vasp_not_converged" in warnings:
        flags.append("not_converged")
    elif "vasp_ionic_convergence_unverified" in warnings or status == "unknown":
        flags.append("convergence_unverified")
    for warning, finding in (("vasp_runtime_error", "runtime_error"), ("vasp_output_incomplete", "output_incomplete"),
                             ("vasp_output_alignment_unverified", "alignment_unverified"),
                             ("vasp_kpoints_mismatch", "kpoints_mismatch")):
        if warning in warnings:
            flags.append(finding)
    if (record.get("submission_uncertain") or record.get("scheduler_exit_conflicts")
            or any(row["needs_reconciliation"] for row in _pending_cancellations(record).values())):
        flags.append("reconcile")
    if failed_stage := _scheduler_failure_stage(record):
        flags.append("scheduler_" + failed_stage)
        if terminal_states := _recorded_terminal_states(record):
            review["scheduler_terminal_states"] = terminal_states
    local = _local_exit_observation(record)
    if local.get("local_process_status") in {"failed", "timeout"}:
        flags.append("local_" + local["local_process_status"])
    if expected := incomplete_collection_names(record):
        flags.append("partial_collection")
        # This is the known retry scope, not an instruction to fetch just
        # the missing subset. The collector revalidates any reusable bytes.
        bound_names = (
            safe_file_identity(record.get("output_identity")) if record.get("output_origin") == "collected" else {}
        )
        review["collection"] = {
            "expected_names": sorted(expected),
            "without_recorded_identity": sorted(expected.difference(bound_names)),
        }
    if collection := matching_vasp_collection(record):
        details = review.setdefault("collection", {})
        if "partial_collection" in flags:
            details["inspect_fields"] = (
                ["collection_repair"] if review.get("task_family") == "neb" else ["local_outcar", "collection_repair"]
            )
        for field in ("transfer_summary", "missing", "unverified", "empty"):
            if field in collection:
                details[field] = collection[field]
    if context.get("engine") == "vasp" and record.get("output_origin") == "collected":
        # Combined analysis and older receipts may carry only output identity.
        identity = safe_file_identity(record.get("output_identity"))
        if (failed_stage and identity and context.get("backend") == "remote"
                and context.get("task_family") in {"relax", "adsorption", "cell_relax"}
                and not record.get("retained_vasp_collection") and "collection" not in review):
            review["collection"] = {"inspect_fields": ["collection_repair"], "manifest": "unavailable"}
        if empty := sorted(name for name, item in identity.items() if item["bytes"] == 0):
            review.setdefault("collection", {})["empty"] = empty
    if (review.get("collection") or {}).get("empty"):
        flags.append("empty_output")
    evidence = (record.get("operation_results") or {}).get("assess") or {}
    if (_assessment_matches_record(record, record.get("species_change"))
            or (record.get("action") == "assess" and evidence.get("original_species_status") == "changed")):
        flags.append("species_changed")
        review["retain_original_label"] = False
    if diagnostic.get("pairs_outside_at_last_frame"):
        flags.append("distance_outside")
    elif diagnostic.get("pairs_ever_outside"):
        flags.append("distance_excursion")
    if diagnostic.get("pairs_unobserved_at_last_frame") or diagnostic.get("frame_discontinuities"):
        flags.append("incomplete_trajectory")
    if diagnostic.get("last_frame_scf") == "failed" or diagnostic.get("endpoint_scf_converged") is False:
        flags.append("electronic_failure")
    elif diagnostic.get("nonconverged_steps"):
        flags.append("earlier_scf_failures")
    if diagnostic.get("unknown_scf_steps"):
        flags.append("scf_unconfirmed")
    if diagnostic.get("projected_x_sign_change_frames"):
        flags.append("moment_sign_change")
    if diagnostic.get("latest_frame_confirmed") is False and diagnostic.get("complete_steps"):
        flags.append("incomplete_endpoint")
    assessment = record.get("assessment")
    if (isinstance(assessment, dict) and _assessment_matches_record(record, assessment)
            and assessment.get("status") == "accepted"
            and assessment.get("scientific_qualification_passed") is True):
        flags.append("assessed")
    if not bound and "assessed" not in flags:
        flags.append("no_bound_analysis")
    review["findings"] = flags or ["parsed_only"]
    if bound:
        review["analysis_id"] = record["analysis_id"]
        observations = review["observations"] = {k: diagnostic[k] for k in (
            "last_frame_scf", "trailing_scf_failures", "longest_scf_failure_streak",
            "nonconverged_steps", "unknown_scf_steps", "complete_steps", "frame_discontinuities",
            "pairs_outside_at_last_frame", "projected_x_sign_change_frames",
        ) if diagnostic.get(k) is not None}
        observations.update(sampling)
        if isinstance(status, str):
            observations["convergence_status"] = status
        if (analysis.get("scalar_scope") != "finite_difference_series"
                and diagnostic.get("force_scope") != "finite_difference_series"):
            for key in ("energy_ev", "max_force_ev_per_ang"):
                if analysis.get(key) is not None:
                    observations[key] = analysis[key]
            if diagnostic.get("active_max_force_ev_per_ang") is not None:
                observations["active_max_force_ev_per_ang"] = diagnostic["active_max_force_ev_per_ang"]
            observations.update(_force_comparison(analysis))
        for k in ("frequency_count", "imaginary_frequency_count", "energy_hartree", "last_scf_energy_hartree",
                  "energy_scope", "normal_termination", "analysis_kind"):
            if analysis.get(k) is not None:
                observations[k] = analysis[k]
        selection = analysis.get("energy_selection")
        if isinstance(selection, dict) and selection.get("label"):
            observations["energy_label"] = selection["label"]
        thermal = analysis.get("thermochemistry")
        if isinstance(thermal, dict):
            for k in ("sum_electronic_thermal_gibbs_hartree", "temperature_kelvin", "pressure_atm"):
                if thermal.get(k) is not None:
                    observations[k] = thermal[k]
        if fit:
            observations["msd_fit_diagnostics"] = fit
        if "candidate_diffusion_cm2_s" in fit:
            observations["candidate_diffusion_cm2_s"] = fit["candidate_diffusion_cm2_s"]
        if replay:
            health = analysis.get("trajectory_health") or {}
            review["segments"] = health.get("segments", [])
    return review


def _pending_cancellations(record: JsonDict) -> JsonDict:
    """A request is not a terminal state. Do not attach it to a reused job ID."""
    if record.get("scheduler_terminal_confirmed") or not record.get("job_ids"):
        return {}
    identity = record.get("scheduler_identity") or record.get("historical_job") or {}
    job = str(identity.get("job_id") or "")
    if job not in record["job_ids"]:
        return {}
    operations = record.get("operation_results") or {}
    direct = operations.get("cancel") or {}
    checked = operations.get("cancel:" + job) or {}
    if not isinstance(direct, dict) or not isinstance(checked, dict):
        return {}
    receipt = direct if direct.get("job_id") == job else checked
    status = receipt.get("status")
    if status == "dispatch_reserved":
        status = "cancel_unconfirmed"
    if (status not in ("cancel_requested", "cancel_unconfirmed") or receipt.get("job_id") != job
            or not re.fullmatch(r"cancel\.[0-9a-f]{32}", str(receipt.get("run_id")))
            or receipt.get("scheduler_request_sent") is False):
        return {}
    allocation = receipt.get("allocation") or {}
    if not isinstance(allocation, dict) or not (allocation.get("submit_time") or allocation.get("sluid")):
        return {}
    if any(str(identity.get(key)) != str(value) for key, value in allocation.items()):
        return {}
    return {job: {"status": status, "run_id": receipt["run_id"],
                  "needs_reconciliation": status == "cancel_unconfirmed"
                  and checked.get("run_id") != receipt["run_id"]}}


def _local_exit_codes(observation: JsonDict) -> list[str]:
    return [code for code in _safe_authority_messages(observation.get("blockers"))
            if re.fullmatch(r"local_run_[a-z0-9_]+", code)]


def _local_exit_observation(record: JsonDict) -> JsonDict:
    """Only a terminal observation of this local run can explain its exit."""
    observed = record.get("local_exit") or record.get("last_observation")
    if (
        record.get("local_run_id") and record.get("local_terminal_confirmed") is True
        and isinstance(observed, dict) and observed.get("local_terminal_confirmed") is True
        and observed.get("local_run_id") == record["local_run_id"]
        and observed.get("local_process_status") == record.get("local_process_status")
        and observed.get("local_process_status") in {"failed", "timeout", "completed"}
    ):
        return observed
    return {}


def _recorded_terminal_states(record: JsonDict) -> dict[str, str]:
    if terminal := record.get("scheduler_terminal_states"):
        return dict(terminal)
    observed = record.get("last_observation") or {}
    if record.get("status") != observed.get("status"):
        return {}
    return _verified_terminal_states(record, observed)


def _scheduler_failure_stage(record: JsonDict) -> str | None:
    # Old records may carry the terminal stage only until the first collection.
    if not record.get("job_ids") or record.get("scheduler_terminal_confirmed") is not True:
        return None
    stage = record.get("scheduler_failure_stage") or record.get("lifecycle_stage")
    if stage == "failed" and _timeout_only(_recorded_terminal_states(record)):
        return "timeout"
    return str(stage) if stage in {"failed", "timeout", "cancelled"} else None


def recorded_result_card(record: JsonDict, *, include_next_call: bool = False) -> JsonDict:
    """Stored evidence only. A newer file on disk requires a fresh analysis."""
    from chem_compute_ops.task_record_storage import task_record_ref

    analysis = _bound_analysis(record)
    card = _recovery_card(record, analysis)
    assessment = record.get("assessment")
    accepted = bool(
        isinstance(assessment, dict) and _assessment_matches_record(record, assessment)
        and assessment.get("status") == "accepted"
        and assessment.get("scientific_qualification_passed") is True
        and assessment.get("calculation_id")
        and assessment.get("output_identity")
    )
    result = {
        "task_id": record["task_id"],
        "engine": (record.get("context") or {}).get("engine"),
        "task_record_ref": task_record_ref(record),
        "recorded_at_ns": record.get("recorded_at_ns"),
        "job_ids": card["job_ids"],
        "stage": card["stage"],
        "next_action": card["next_action"],
        **{key: card[key] for key in (
            "failure_codes", "failure_domain", "scheduler_failure_stage", "pending_cancellations", "qe_retention",
        ) if key in card},
        "last_action": record.get("action"),
        "last_status": record.get("status"),
        "blockers": record.get("blockers") or [],
        "output_origin": record.get("output_origin"),
        "analysis_status": "recorded" if analysis else "unavailable",
        "assessment_status": "accepted" if accepted else "not_evaluated",
        "review": _task_review(record, analysis),
        "source_rechecked": False,
        "can_promote_to_success": False,
    }
    # The VASP lifecycle groups assessment under "analyze". In the result
    # view the bound analysis is already readable; retain the assessment
    # handoff without suggesting another parse.
    if (analysis and result["engine"] == "vasp" and result["next_action"] == "analyze"
            and result["output_origin"] == "collected"):
        result["next_action"] = "review"
        if (card.get("next_call") or {}).get("tool") == "chem_compute_project_analyze":
            include_next_call = False
    if include_next_call and "next_call" in card:
        result["next_call"] = card["next_call"]
    context = record.get("context") or {}
    observation = record.get("last_observation") or {}
    for field in ("backend", "target"):
        if field in context:
            result[field] = context[field]
    if "observed_at" in observation:
        result["observed_at"] = observation["observed_at"]
    if record.get("local_run_id"):
        result.update({key: card[key] for key in ("local_run_id", "local_process_status", "local_terminal_confirmed")
                       if key in card})
        if "exit_code" in card:
            result["exit_code"] = card["exit_code"]
    if record.get("action") == "assess" and not accepted:
        result["assessment_status"] = (
            record.get("status")
            if record.get("status") in {"rejected", "blocked", "review", "failed"}
            else "unknown"
        )
    if analysis:
        result.update(
            analysis_id=record["analysis_id"],
            metrics=analysis_metrics(analysis),
            scientific_warnings=analysis.get("scientific_warnings") or [],
        )
    return result


def partial_vasp_artifacts(record: JsonDict) -> JsonDict:
    """Verified individual transfer receipts, never a published output identity."""
    collection = interrupted_vasp_analysis(record)
    if not collection or not record.get("scheduler_terminal_confirmed") or scheduler_identity_rejection(record):
        return {}
    root = Path(record.get("project_root") or "")
    local = Path(collection.get("local_dir") or "")
    if not root.is_absolute() or not local.is_relative_to(root) or ".." in local.parts:
        return {}
    transfers = collection.get("transfers")
    artifacts = collection.get("artifacts")
    if (not isinstance(transfers, list) or not isinstance(artifacts, list)
            or [t.get("name") for t in transfers if isinstance(t, dict)] != collection["expected"]):
        return {}
    verified = {}
    for t in transfers:
        if not isinstance(t, dict) or t.get("verified") is not True or t.get("status") != "completed":
            continue
        name = t["name"]
        if name not in {"POSCAR", "CONTCAR", "OUTCAR", "OSZICAR", "vasprun.xml", "CHGCAR", "WAVECAR"}:
            continue
        matches = [a for a in artifacts if isinstance(a, dict) and a.get("name") == name]
        if len(matches) != 1 or any(name in collection.get(k, []) for k in ("missing", "unverified", "empty")):
            continue
        artifact = matches[0]
        digest = t.get("source_sha256")
        if (isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest)
                and artifact.get("local_sha256") == artifact.get("remote_sha256") == digest
                and artifact.get("local_path") == str(local / name)
                and artifact.get("remote_path") == str(PurePosixPath(collection["remote_workdir"]) / name)
                and type(artifact.get("size")) is int and artifact["size"] > 0
                and artifact["size"] == t.get("expected_bytes") == t.get("bytes_present")):
            verified[name] = artifact
    return verified


def vasp_import_matches(arguments: JsonDict, pin: JsonDict) -> list[str] | None:
    """Current indexed bindings only. The caller rechecks unique matches on disk."""
    directory = pin.get("output_directory")
    if not isinstance(directory, str) or not _task_authority_available(arguments):
        return []
    root = Path(configured_authorization_context(arguments)["project_root"])
    path = Path(directory)
    if not path.is_relative_to(root) or ".." in path.parts:
        return []
    prefix = _task_authority_key({**arguments, "task_id": "page"}).entity_id.rsplit(":", 1)[0] + ":"
    rows, _ = _task_authority_store(arguments, read_only=True).read_scope_recent_page(
        TASK_AUTHORITY_SCOPE, entity_prefix=prefix, limit=101, include_total=False,
        payload_equals={"engine": "vasp", "record.output_origin": "local_import",
                        "record.operation_results.analyze.import_directory": path.relative_to(root).as_posix()},
    )
    if len(rows) > 100:
        return None  # A truncated search cannot establish uniqueness.
    matches = []
    for entry in rows:
        record = _checked_task_payload(entry.key, entry.payload)["record"]
        if record.get("parser_contract") != "chem.compute.vasp.output.v2" or not _bound_analysis(record):
            continue
        digests = {name: item["sha256"] for name, item in safe_file_identity(record.get("output_identity")).items()}
        if ({"POSCAR", "CONTCAR", "OUTCAR", "vasprun.xml"} <= digests.keys()
                and digests["POSCAR"] == pin.get("expected_poscar_sha256")
                and digests["CONTCAR"] == pin.get("expected_contcar_sha256")
                and {k: digests[k] for k in ("OUTCAR", "vasprun.xml")} == pin.get("expected_output_sha256")):
            matches.append(record["task_id"])
    return matches


def vasp_adsorption_run(record: JsonDict, card: JsonDict) -> JsonDict:
    """Opt-in, point-in-time directory check; never infer reference roles or execution provenance."""
    from chem_compute_ops.output_identity import collected_file_identity

    if card["next_action"] in {"monitor", "reconcile"}:
        # This task has outstanding scheduler evidence, not a missing local analysis.
        attempt = record.get("last_observation_attempt") or {}
        return {"status": card["next_action"] + "_first", "live_state_verified": False,
                "last_check_status": attempt.get("status"), "last_checked_at": attempt.get("observed_at")}
    if (card.get("analysis_status") != "recorded" or record.get("output_origin") != "local_import"
            or record.get("parser_contract") != "chem.compute.vasp.output.v2"):
        return {"status": "local_analysis_required"}
    relative = record["operation_results"]["analyze"].get("import_directory")
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        return {"status": "import_directory_unbound"}
    root = Path(record["project_root"])
    directory = root / relative
    files = safe_file_identity(record["output_identity"])
    names = ["OUTCAR", "vasprun.xml", "CONTCAR"]
    if "POSCAR" in files:
        names.append("POSCAR")
    missing = [name for name in names if not files.get(name, {}).get("bytes")]
    if missing:
        return {"status": "incomplete_import", "missing_or_empty": missing}
    try:
        assert_no_reparse_path(root, directory)
        if "POSCAR" not in files and os.path.lexists(directory / "POSCAR"):
            return {"status": "unrecorded_poscar"}
        collected_file_identity({
            "local_dir": str(directory),
            "artifacts": [dict(files[name], name=name, local_path=name) for name in names],
        }, project_root=root)
    except (OSError, ValueError, RuntimeError):
        return {"status": "recheck_import"}
    return {
        "status": "files_match_at_lookup", "tool": "vasp_real_adsorption_qualify",
        "run": {
            "task_id": record["task_id"], "run_label": record["task_id"], "output_directory": str(directory),
            "expected_contcar_sha256": files["CONTCAR"]["sha256"],
            "expected_output_sha256": {name: files[name]["sha256"] for name in ("OUTCAR", "vasprun.xml")},
            **({"expected_poscar_sha256": files["POSCAR"]["sha256"]} if "POSCAR" in files else {}),
        },
        "still_required": ["role", "expected_atom_count", "execution_evidence_ref"],
    }


def vasp_evidence_files(record: JsonDict, card: JsonDict) -> JsonDict:
    """Diagnostic leads from this snapshot, not a terminal result or a retry manifest."""
    review = card["review"]
    observations = review.get("observations") or {}
    collection = review.get("collection") or {}
    files = safe_file_identity(record.get("output_identity"))
    partial = partial_vasp_artifacts(record) if card["next_action"] != "reconcile" else {}
    static = review.get("task_family") == "static"
    if static and "POSCAR" not in files:
        files.update({k: v for k, v in _safe_input_identity(record).items() if k == "POSCAR"})

    def evidence(primary, metric=None, alternatives=()):
        if metric and observations.get(metric) is not None:
            return {"status": "recorded_metric", metric: observations[metric]}
        for name in (primary, *alternatives):
            if name in files and files[name]["bytes"] != 0 and name not in collection.get("unverified", []):
                return {"status": "inspect_recorded_file", "file": name}
            if name in partial:
                return {"status": "inspect_partial_file", "file": name}
        if primary in collection.get("empty", []) or files.get(primary, {}).get("bytes") == 0:
            return {"status": "empty", "file": primary}
        for status in ("missing", "unverified"):
            if primary in collection.get(status, []):
                return {"status": status, "file": primary}
        if (card.get("backend") == "remote" and record.get("scheduler_terminal_confirmed") is True
                and card["next_action"] not in {"reconcile", "monitor"}):
            return {"status": "check_source", "file": primary}
        return {"status": "not_recorded", "file": primary}

    checkpoints: JsonDict = {name: evidence(name) for name in ("WAVECAR", "CHGCAR")}
    if any(check["status"] == "check_source" for check in checkpoints.values()):
        # Check metadata at the source; never add large checkpoints to a collection.
        checkpoints["next_tool"] = "vasp_restart_plan"
    return {
        "source_rechecked": False,
        **({"directory_check_field": "vasp_adsorption_run"} if card.get("output_origin") == "local_import" else {}),
        "electronic_checkpoints": checkpoints,
        "structure": evidence("POSCAR" if static else "CONTCAR", alternatives=("vasprun.xml",)),
        "max_force": evidence("OUTCAR", "max_force_ev_per_ang", ("vasprun.xml",)),
        "energy": evidence("OUTCAR", "energy_ev", ("OSZICAR", "vasprun.xml")),
    }


def vasp_restart_review(record: JsonDict, card: JsonDict, children: JsonDict, mode: str) -> JsonDict:
    """Offer read-only previews, never infer that a restart is safe from file presence."""
    from chem_compute_ops.output_identity import collected_file_identity

    context = record.get("context") or {}
    attempt = record.get("last_observation_attempt") or {}
    if (card["next_action"] in {"monitor", "reconcile"} or not record.get("job_ids")
            or record.get("scheduler_terminal_confirmed") is not True or attempt.get("retained_previous")
            or attempt.get("status") in {"unknown", "blocked", "error"}):
        return {"status": "verify_allocation_first"}
    if children["status"] != "none_recorded":
        return {"status": "check_recoveries_first", "recovery_children": children}
    if (context.get("backend") != "remote" or not context.get("remote_workdir")
            or not context.get("remote_root") or context.get("task_family") not in {"relax", "adsorption", "cell_relax"}):
        return {"status": "not_remote_relaxation"}

    result = {
        "next_call": {"tool": "chem_compute_project_recover", "arguments": {
            "project_root": record["project_root"], "task_id": record["task_id"], "execution_mode": mode,
            "new_task_id": "preview-" + record["event_id"][:24], "execute": False, "recovery_mode": "final_geometry",
        }},
        "status": "geometry_preview_only",
        "remote_verified": False,
    }
    inputs = safe_file_identity(record.get("input_identity"))
    outputs = safe_file_identity(record.get("output_identity"))
    checkpoints = {"WAVECAR", "CHGCAR"} & outputs.keys()
    missing = sorted({"POSCAR", "INCAR"} - inputs.keys() | ({"CONTCAR"} - outputs.keys()))
    if missing:
        result["unbound_files"] = missing
    if not checkpoints:
        result["checkpoint_evidence"] = "no_collected_checkpoint_digest"
    if missing or not checkpoints:
        return result
    if (record.get("output_origin") != "collected" or not context.get("workdir")
            or incomplete_collection_names(record)):
        return dict(result, status="verify_collection_first")
    if any(inputs[k]["sha256"] != outputs[k]["sha256"] for k in inputs.keys() & outputs.keys()):
        return dict(result, status="conflicting_input_output_digests")

    # The local planner reads the directory, not just the named checkpoint.
    # Never give it an unrelated log or an unbound same-name checkpoint.
    root = Path(record["project_root"])
    folder = root / context["workdir"]
    if not folder.is_relative_to(root) or folder == root or ".." in folder.parts:
        return dict(result, status="recheck_local_directory")
    pins = {**inputs, **outputs}
    try:
        assert_no_reparse_path(root, folder)
        for item in folder.iterdir():
            if item.name not in pins or (item.name in {"CHGCAR", "WAVECAR"} and item.name not in outputs):
                return dict(result, status="unbound_directory_entries")
        collected_file_identity({
            "local_dir": str(folder),
            "artifacts": [dict(pin, name=name, local_path=name) for name, pin in pins.items()],
        }, project_root=root)
    except (OSError, RuntimeError, ValueError):
        return dict(result, status="recheck_local_directory")
    return dict(
        result, status="files_match_at_lookup",
        checkpoint_preview={"server": "vasp", "tool": "vasp_restart_plan", "arguments": {
            "backend": "local", "workdir": str(folder), "task_family": context["task_family"],
        }},
        expected_checkpoint_sha256={name: outputs[name]["sha256"] for name in sorted(checkpoints)},
        scope="Check geometry source_review first. Compare checkpoint SHA256 again in the planner response. "
              "Neither header checks nor a planned preview authorize a restart.",
    )


def _matches_retained_collection(record: JsonDict) -> bool:
    """Check collected output against its retained manifest, without file I/O."""
    from chem_compute_ops.retained_collection import matches_retained_manifest

    retained = record.get("retained_vasp_collection")
    context = record.get("context") or {}
    identity = record.get("output_identity")
    # Assessment changes the event status, not the retained file identities.
    assessment = record.get("assessment")
    assessed = (
        record.get("action") == "assess" and record.get("status") == "accepted"
        and _assessment_matches_record(record, assessment)
        and assessment.get("status") == "accepted"
        and assessment.get("scientific_qualification_passed") is True
    )
    if (
        context.get("engine") != "vasp" or context.get("backend") != "remote"
        or not isinstance(retained, dict) or not isinstance(identity, dict) or not identity
        or record.get("output_origin") != "collected" or record.get("scheduler_terminal_confirmed") is not True
        or (not assessed and record.get("status") not in {"ok", "completed", "analyzed", "collected"})
        or any(not record.get(k) or record[k] != retained.get(k)
               for k in ("task_id", "calculation_id", "project_root_sha256"))
        or any(not context.get(k) or context[k] != retained.get(k) for k in ("target", "remote_workdir"))
    ):
        return False
    return record["calculation_id"] == _calculation_id(record) and matches_retained_manifest(retained, identity)


def local_outcar_review(record: JsonDict, card: JsonDict) -> JsonDict:
    """Recheck one transfer, never scan a workdir or assume the whole receipt is valid."""
    from chem_compute_ops.output_identity import collected_file_identity

    if card["next_action"] in {"monitor", "reconcile"} or not record.get("scheduler_terminal_confirmed"):
        return {"status": "verify_allocation_first"}
    collection = matching_vasp_collection(record)
    unavailable = {"status": "local_binding_unverified"}
    if (not collection or "OUTCAR" not in (collection.get("expected") or [])
            or not isinstance(collection.get("local_dir"), str) or not collection["local_dir"]
            or not isinstance(collection.get("artifacts"), list)
            or any("OUTCAR" in collection.get(k, []) for k in ("missing", "unverified", "empty"))):
        return unavailable
    rows = [a for a in collection["artifacts"] if isinstance(a, dict) and a.get("name") == "OUTCAR"]
    if len(rows) != 1:
        return unavailable
    pin = safe_file_identity(record.get("output_identity")).get("OUTCAR")
    if not record.get("output_identity"):
        # A non-resumable transfer can lack byte counters on the transfer
        # itself. Require the verified artifact and both hashes. This is
        # only diagnostic, never a restart pin or a published result.
        transfers = collection.get("transfers")
        if not isinstance(transfers, list) or not interrupted_vasp_analysis(record):
            return unavailable
        sent = [t for t in transfers if isinstance(t, dict) and t.get("name") == "OUTCAR"]
        artifact = rows[0]
        digest, size = artifact.get("local_sha256"), artifact.get("size")
        if (len(sent) != 1 or sent[0].get("verified") is not True or sent[0].get("status") != "completed"
                or not digest or artifact.get("remote_sha256") != digest
                or sent[0].get("source_sha256", digest) != digest
                or sent[0].get("expected_bytes", size) != size or sent[0].get("bytes_present", size) != size
                or artifact.get("remote_path") != str(PurePosixPath(collection["remote_workdir"]) / "OUTCAR")):
            return unavailable
        pin = {"sha256": digest, "bytes": size}
    if not pin or not pin["bytes"]:
        return unavailable
    root = Path(record["project_root"])
    local = root / collection["local_dir"]
    if not local.is_relative_to(root) or ".." in local.parts:
        return unavailable
    try:
        assert_no_reparse_path(root, local / "OUTCAR")
        checked = collected_file_identity(
            dict(collection, artifacts=rows, expected=["OUTCAR"]), project_root=root,
        )
    except (OSError, RuntimeError, ValueError):
        return {"status": "local_file_unverified"}
    if checked.get("OUTCAR") != pin:
        return unavailable
    return {
        "status": "file_matches_at_lookup", "expected_source_sha256": pin["sha256"],
        "next_call": {"server": "vasp", "tool": "vasp_parse_outcar_summary",
                      "arguments": {"path": str(local / "OUTCAR")}},
        "scope": "Only read total_energy_ev (TOTEN) if source_sha256 still matches. "
                 "Diagnostic only; not convergence, complete collection or acceptance.",
    }


def _partial_collect_preview(record: JsonDict, mode: str) -> JsonDict:
    """Separate collect receipts may lack a prepared task family or use a custom local directory."""
    from chem_compute_ops.output_identity import verify_collection_file_claims
    from chem_compute_ops.project_layout import directory_path

    receipt = matching_vasp_collection(record)
    files = safe_file_identity(record.get("output_identity"))
    if (not record.get("job_ids") or not record.get("scheduler_terminal_confirmed")
            or not files or files != record.get("output_identity") or not (record.get("context") or {}).get("target")
            or not isinstance(receipt.get("local_dir"), str) or not receipt["local_dir"]):
        return {}
    names = receipt.get("expected")
    artifacts = receipt.get("artifacts")
    neb = record["context"].get("task_family") == "neb"
    if (not isinstance(names, list) or not all(safe_output_name(n) and (neb or "/" not in n) for n in names)
            or len(names) != len(set(names)) or set(names) != incomplete_collection_names(record)
            or not files.keys() <= set(names) or not isinstance(artifacts, list) or len(artifacts) != len(files)
            or not all(isinstance(a, dict) and isinstance(a.get("name"), str) for a in artifacts)
            or {a["name"] for a in artifacts} != files.keys()
            or any(files.keys() & set(receipt.get(k) or []) for k in ("missing", "unverified", "empty"))):
        return {}
    root = Path(record["project_root"])
    local = root / receipt["local_dir"]
    remote = receipt["remote_workdir"]
    if not local.is_relative_to(root) or ".." in local.parts:
        return {}
    try:
        assert_no_reparse_path(root, local)
        if neb:
            for name in names:
                assert_no_reparse_path(root, local / name)
        for artifact in artifacts:
            name = artifact["name"]
            pin = files[name]
            if (artifact.get("remote_sha256") != pin["sha256"] or not pin["bytes"]
                    or artifact.get("local_sha256") != pin["sha256"]
                    or artifact.get("remote_path") != str(PurePosixPath(remote) / name)):
                return {}
            verify_collection_file_claims(artifact, project_root=root, local_dir=local, remote_workdir=remote,
                                          sha256=pin["sha256"], size=pin["bytes"])
    except (OSError, RuntimeError, ValueError):
        return {}
    try:
        relative = directory_path(root, local).relative_to(root)
        if relative.parts[0] not in {"03_计算", "04_分析"} or "回收站" in relative.parts:
            raise ValueError("layout_directory_role_invalid")
    except (OSError, ValueError, RuntimeError):
        return {"preview_blocker": "collection_directory_requires_review",
                "next_step": "原目录不符合当前回收布局。可独立核查原件, 不自动换目录或重新下载。"}
    hint = {"preview": {"tool": "chem_compute_project_collect", "arguments": {
        "project_root": str(root), "execution_mode": mode, "task_id": record["task_id"],
        "execute": False, "parse": False, "local_dir": str(local), "artifact_names": names,
        "expected_allocation_sha256": collection_allocation_digest(record),
        "expected_partial_sha256": {name: item["sha256"] for name, item in files.items()},
    }}}
    if neb:
        hint["local_check"] = {"tool": "chem_compute_campaign_hash_manifest", "arguments": {
            "execution_mode": mode, "source_root": str(root),
            "paths": [(relative / name).as_posix() for name in files],
        }}
    return hint


def _legacy_relaxation_files(record: JsonDict) -> JsonDict:
    """Inspect only the recorded workdir. No transfer scope can be inferred from these two files."""
    import stat

    from chem_compute_ops.output_identity import collected_file_identity

    root = Path(record["project_root"])
    folder = root / (record["context"].get("workdir") or "")
    if folder == root or not folder.is_relative_to(root) or ".." in folder.parts:
        return {"local_check_status": "workdir_unverified"}
    pins = safe_file_identity(record.get("output_identity"))
    checks = {}
    for name in ("OUTCAR", "CONTCAR"):
        path = folder / name
        checks[name] = "unverified"
        try:
            assert_no_reparse_path(root, path)
            try:
                info = path.lstat()
            except FileNotFoundError:
                checks[name] = "absent_in_workdir"
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if name not in pins:
                checks[name] = "present_without_digest"
                continue
            collected_file_identity({
                "local_dir": str(folder),
                "artifacts": [dict(pins[name], name=name, local_path=name)],
            }, project_root=root)
            checks[name] = "matches_digest" if info.st_size else "empty"
        except ValueError as exc:
            if str(exc) in {"output_manifest_hash_mismatch", "output_manifest_size_mismatch"}:
                checks[name] = "changed"
        except (OSError, RuntimeError):
            pass
    return {
        "source_rechecked": False, "local_files": checks,
        "absent_in_workdir": [name for name, status in checks.items() if status == "absent_in_workdir"],
        "next_step": "只核原工作目录。OUTCAR 用于诊断, CONTCAR 用于几何续算。"
                     "按目的核对缺件来源; 空文件、无摘要或内容变动的原件保留。未查远端, 不重投。",
    }


def _retained_local_gaps(root: Path, artifacts: list[JsonDict]) -> dict[str, str]:
    """Metadata only for explicitly requested repair. Equal length is not a hash check."""
    import stat

    gaps = {}
    for item in artifacts:
        path = root / item["relative_path"]
        name = item["name"]
        try:
            assert_no_reparse_path(root, path)
            info = path.lstat()
        except FileNotFoundError:
            gaps[name] = "missing"
        except (OSError, RuntimeError, ValueError):
            gaps[name] = "unverified"
        else:
            if not stat.S_ISREG(info.st_mode):
                gaps[name] = "unverified"
            elif info.st_size != item["bytes"]:
                gaps[name] = "size_changed"
    return gaps


_COLLECTION_REVIEW_BYTES = 128_000_000


def _retained_local_files(
    root: Path, manifest: JsonDict, gaps: dict[str, str], remaining: int,
) -> tuple[dict[str, str], int]:
    """Opt-in per-file comparison, not a new collection or an atomic parser snapshot."""
    from chem_compute_ops.output_identity import collected_file_identity

    checks = dict(gaps)
    for item in manifest["artifacts"]:
        name = item["name"]
        if name in checks:
            continue
        checks[name] = "unverified"
        if item["bytes"] > remaining:
            continue
        remaining -= item["bytes"]
        try:
            collected_file_identity({
                "local_dir": manifest["directory_relative"],
                "artifacts": [dict(item, local_path=item["relative_path"])],
            }, project_root=root)
        except ValueError as exc:
            if str(exc) in {"output_manifest_hash_mismatch", "output_manifest_size_mismatch"}:
                checks[name] = "changed"
        except (OSError, RuntimeError):
            pass
        else:
            checks[name] = "matches_digest"
    return checks, remaining


def _collection_copy_check(root: Path, manifest: JsonDict, directory: str, remaining: int) -> JsonDict:
    """Check another location against the same pins without changing the collector's destination."""
    from chem_compute_ops.retained_collection import _relative_path

    try:
        if not isinstance(directory, str) or ":" in directory or not _relative_path(root, directory).is_dir():
            return {"status": "directory_unverified"}
    except (OSError, RuntimeError, ValueError):
        return {"status": "directory_unverified"}
    artifacts = [dict(item, relative_path=f"{directory}/{item['name']}") for item in manifest["artifacts"]]
    checks, _ = _retained_local_files(
        root, {"directory_relative": directory, "artifacts": artifacts},
        _retained_local_gaps(root, artifacts), remaining,
    )
    return {
        "directory_relative": directory, "files": checks,
        "status": "matches_manifest" if set(checks.values()) == {"matches_digest"} else "review_required",
        "next_step": "只对照原清单, 未重新绑定。补收预览仅指原目录。已有匹配副本时先核对用途, 不重复下载。",
    }


def _initial_collect_preview(record: JsonDict, mode: str) -> JsonDict:
    """Preview the existing next-call scope, never infer a missing-file manifest."""
    from chem_compute_ops.project_layout import directory_path

    context = record.get("context") or {}
    if (not record.get("job_ids") or not context.get("remote_workdir")
            or record.get("output_identity") or record.get("output_origin") or record.get("analysis_id")
            or record.get("retained_vasp_collection") or (record.get("operation_results") or {}).get("collect")):
        return {}
    call = task_recovery_card(record).get("next_call") or {}
    args = call.get("arguments", {})
    if (call.get("tool") != "chem_compute_project_collect" or not args.get("expected_allocation_sha256")
            or not args.get("artifact_names")):
        return {}
    root = Path(record["project_root"])
    try:
        workdir = root / (context.get("workdir") or ".")
        parts = workdir.relative_to(root).parts
        if ".." in parts or "回收站" in parts:
            raise ValueError("unsafe_workdir")
        assert_no_reparse_path(root, workdir)
        if 2 <= len(parts) <= 3 and parts[0] in {"03_计算", "04_分析"}:
            local = directory_path(root, workdir)
        else:
            # Imported remote jobs may predate the project layout. Do not
            # silently choose a possibly unrelated, already occupied folder.
            local = directory_path(root, Path("03_计算") / record["task_id"], role="03_计算")
            if local.exists():
                raise ValueError("preview_directory_occupied")
        if local.exists() and not local.is_dir():
            raise ValueError("not_directory")
    except (OSError, ValueError, RuntimeError):
        return {"preview_blocker": "collection_directory_requires_review"}
    return {
        "source_rechecked": False,
        "preview": {"tool": call["tool"], "arguments": dict(
            args, execution_mode=mode, execute=False, parse=False, local_dir=local.relative_to(root).as_posix(),
        )},
        "next_step": "仅预览原任务的收集范围。未查远端或核实本地缺件; 实际收取前先核对站点、作业和目标目录。",
    }


def collection_repair_preview(
    record: JsonDict, card: JsonDict, mode: str, *, compare_files: bool = False, copy_dir: str | None = None,
) -> JsonDict:
    """Reopen the retained scope, never infer filenames or check the remote here."""
    if card["next_action"] in {"monitor", "reconcile"}:
        return {"status": "verify_allocation_first"}
    if incomplete_collection_names(record):
        result = {"status": "partial_collection", "collection": card["review"]["collection"]}
        retry = task_recovery_card(record).get("next_call") or {}
        args = retry.get("arguments", {})
        if retry.get("tool") == "chem_compute_project_collect" and args.get("expected_partial_sha256"):
            result["preview"] = {"tool": retry["tool"], "arguments": dict(args, execution_mode=mode, execute=False)}
        elif card["next_action"] == "collect":
            result.update(_partial_collect_preview(record, mode))
        if "preview" in result:
            result.update(
                source_rechecked=False,
                reuse_if_unchanged=list(result["preview"]["arguments"]["expected_partial_sha256"]),
                next_step="保留原清单和摘要。预览不查远端; 仅当本地、远端和原摘要一致才可复用。"
                          "已缺件先核源, 未核实项另查, 不要覆盖本地改动。",
            )
        return result
    if not record.get("job_ids") or not _matches_retained_collection(record):
        result = {"status": "retained_manifest_unavailable"}
        if card["next_action"] == "collect":
            result.update(_initial_collect_preview(record, mode))
        if (card["review"].get("collection") or {}).get("manifest") == "unavailable":
            result.update(_legacy_relaxation_files(record))
        return result
    manifest = record["retained_vasp_collection"]
    root = record["project_root"]
    gaps = _retained_local_gaps(Path(root), manifest["artifacts"])
    result = {
        "status": "compare_local_first", "source_rechecked": False,
        "local_metadata_gaps": gaps,
        "local_check": {"tool": "chem_compute_campaign_hash_manifest", "arguments": {
            "execution_mode": mode, "source_root": root,
            "paths": [item["relative_path"] for item in manifest["artifacts"]],
        }},
        "preview": {"tool": "chem_compute_project_collect", "arguments": {
            "project_root": root, "execution_mode": mode, "task_id": record["task_id"],
            "execute": False, "parse": False, "local_dir": manifest["directory_relative"],
            "artifact_names": manifest["expected"], "expected_allocation_sha256": collection_allocation_digest(record),
            "expected_partial_sha256": {item["name"]: item["sha256"] for item in manifest["artifacts"]},
        }},
        "next_step": "先核对本地文件和原摘要。仅缺失项考虑补收, 保留原清单和摘要。"
                     "同名内容不同先保留本地修改。预览不检查远端, 来源换版应停下核对。",
    }
    if compare_files:
        checks, remaining = _retained_local_files(Path(root), manifest, gaps, _COLLECTION_REVIEW_BYTES)
        result["local_files"] = checks
        if copy_dir is not None:
            result["candidate"] = _collection_copy_check(Path(root), manifest, copy_dir, remaining)
        # Keep the original local_check scope, but never ask the collector to
        # touch a present or unverified file when repairing a checked copy.
        missing = [name for name in manifest["expected"] if checks[name] == "missing"]
        if missing:
            args = result["preview"]["arguments"]
            args["artifact_names"] = missing
            args["expected_partial_sha256"] = {name: args["expected_partial_sha256"][name] for name in missing}
            result["next_step"] = "只预览本地缺件。先核来源, 不覆盖现有文件。补件后按原清单复核, 不代表整套收齐。"
        else:
            result.pop("preview")
            result["next_step"] = "未确认本地缺件。不补收, 保留修改并核实未匹配项。"
        result["status"] = "local_digests_match"
        if any(state != "matches_digest" for state in checks.values()):
            result["status"] = "local_review_required"
            result["warnings"] = ["当前副本未全部匹配。原分析只代表历史文件。先核来源, 保留本地修改, 不重投。"]
        elif record["context"].get("task_family") == "neb":
            from chem_compute_ops.task_record_storage import task_record_ref

            result["next_call"] = {"tool": "chem_compute_call_tool", "arguments": {
                "server": "vasp", "tool": "vasp_neb_band_diagnostics", "execution_mode": mode,
                "arguments": {"project_root": root, "collection_record_ref": task_record_ref(record)},
            }}
            result["next_step"] = (
                "本地对照 last_common_sample.highest_internal_images 和步号。无完整共同样本时"
                "查 collection_issues_by_image 与 image_review。peak_images 是力峰, 不是能量峰或能垒。"
            )
    return result


def collection_stage(record: JsonDict, stage: str, *, pending: bool) -> str:
    """Distinguish completed execution from complete collection for this attempt."""
    if stage == "planned" and record.get("action") in {"collect", "analyze", "supplement"}:
        # A rejected download or annotation cannot undo a confirmed solver
        # failure. Apply this on read too, for already persisted task cards.
        local = _local_exit_observation(record)
        if local.get("local_process_status") in {"failed", "timeout"}:
            return str(local["local_process_status"])
    if pending:
        # A narrower successful read does not complete the original transfer.
        if stage == "collected":
            if record.get("local_process_status") in {"completed", "failed", "timeout"}:
                return str(record["local_process_status"])
            if (record.get("scheduler_terminal_confirmed") is True
                    and set(_recorded_terminal_states(record).values()) == {"COMPLETED"}):
                return "completed"
            return "submitted" if record.get("job_ids") or record.get("local_run_id") else "planned"
    elif stage == "completed" and record.get("action") == "analyze" and _matches_retained_collection(record):
        # VASP collect(parse=True) stores one analyze event, including in older histories.
        return "collected"
    elif (stage == "completed" and record.get("action") in {"monitor", "status", "reconcile"}
          and not _intermediate_observation(record)
          and record.get("output_origin") == "collected" and record.get("output_identity")):
        return "collected"
    return stage


def collection_allocation_digest(record: JsonDict) -> str:
    """A requeue can preserve the calculation ID, job number and remote directory."""
    identity = record.get("scheduler_identity") or record.get("historical_job") or {}
    return _request_digest({
        "calculation": _calculation_id(record),
        "allocation": {key: identity.get(key) for key in ("cluster", "submit_time", "sluid", "restarts")},
    })


def scheduler_identity_rejection(record: JsonDict) -> str | None:
    """A positive mismatch supersedes retained state; a failed connection does not."""
    attempt = record.get("last_observation_attempt") or {}
    if not record.get("job_ids") or (record.get("context") or {}).get("backend") == "local":
        return None
    if attempt.get("status") not in {"unknown", "blocked", "error"}:
        return None
    rejections = (
        "scheduler_restart_identity_mismatch",
        "scheduler_job_identity_mismatch", "scheduler_allocation_identity_mismatch", "scheduler_job_duplicate",
    )
    for code in rejections:
        if code in (attempt.get("blockers") or []):
            return code
    retained = attempt.get("retained_identity_rejection")
    return retained if retained in rejections else None


def apply_branch_deferral(
    card: JsonDict, record: JsonDict, objective: JsonDict | None, *, include_call: bool = True,
) -> None:
    """Overlay the current user decision on a read card, never on stored execution facts."""
    from chem_compute_ops.research_plan_store import prior_task_scope

    if (not objective or objective.get("objective_ref") != record.get("objective_ref")
            or card.get("next_action") not in {"prepare", "configure", "submit"}):
        return
    state = objective["branch_states"].get(record.get("branch_ref"))
    if (not state or state.get("research_question_ref") != record.get("research_question_ref")
            or state.get("status") != "deferred" or state.get("source") != "user"
            or prior_task_scope(objective, record) is not None):
        return
    card.update(
        next_action="review", retry_permitted=False,
        branch_deferral={"branch_ref": record["branch_ref"], "reason": _safe_authority_text(state.get("reason"))[:240]},
        blockers=list(dict.fromkeys([*card.get("blockers", []), "research_plan_branch_deferred"])),
    )
    if "submission_state" in card:
        card["submission_state"] = "deferred"
    card.pop("next_call", None)
    if include_call and record.get("project_root"):
        card["next_call"] = {"tool": "chem_compute_research_list_plans", "arguments": {
            "project_root": record["project_root"], "objective_ref": record["objective_ref"],
        }}


def task_recovery_card(record: JsonDict, *, objective: JsonDict | None = None) -> JsonDict:
    """Project a short, read-only continuation from an existing task event."""
    card = _recovery_card(record, _bound_analysis(record))
    if objective:
        apply_branch_deferral(card, record, objective)
    return card


def _recovery_card(record: JsonDict, analysis: JsonDict | None) -> JsonDict:
    stage = _canonical_task_stage(record.get("lifecycle_stage") or _observed_task_stage(record, {}))
    pending = bool(incomplete_collection_names(record))
    stage = collection_stage(record, stage, pending=pending)
    if stage == "failed" and _scheduler_failure_stage(record) == "timeout":
        stage = "timeout"
    intent = _safe_task_intent(record.get("task_intent"), legacy=True)
    next_action = {
        "planned": "prepare",
        "prepared": "submit",
        "submitted": "monitor",
        "running": "monitor",
        "completed": "collect",
        "collected": "analyze",
        "scientifically_qualified": "done",
    }.get(stage, "review")
    if (stage in {"submitted", "running", "completed", "collected"} and not pending
            and record.get("output_origin") == "collected"
            and (record.get("scheduler_terminal_confirmed") is True or record.get("local_terminal_confirmed") is True)
            and analysis and analysis.get("status") == "analyzed"):
        stage, next_action = "collected", "review"
    elif next_action in {"collect", "analyze"} and _has_collected_gaussian_analysis(record):
        next_action = "review"
    if stage == "planned" and record.get("output_origin") == "local_import" and analysis:
        # Presentation only. An imported log says nothing about a live scheduler job.
        stage = "analyzed"
        next_action = "review"
    stop_after = intent.get("stop_after")
    if (
        _task_stage_rank(stage) >= 0
        and _task_stage_rank(stop_after) >= 0
        and _task_stage_rank(stage) >= _task_stage_rank(stop_after)
    ):
        next_action = "done"
    if record.get("status") == "review" or (
        record.get("status") == "blocked"
        and record.get("action") in {"collect", "analyze", "assess"}
    ):
        next_action = "review"
    if record.get("status") == "blocked" and record.get("action") == "prepare":
        next_action = "prepare"
    terminal = record.get("scheduler_terminal_confirmed") or record.get("local_terminal_confirmed")
    if pending and terminal and stage in {"submitted", "running", "completed"} and next_action != "done":
        conflict = any(str(code).startswith(("collection_existing_content_conflict:", "collection_partial_changed:"))
                       for code in record.get("blockers") or [])
        next_action = "review" if conflict else "collect"
    context = record.get("context") or {}
    if context.get("aimd_run_id") and next_action != "done":
        observation = record.get("last_observation") or {}
        last_attempt = record.get("last_observation_attempt") or {}
        next_action = ("monitor" if last_attempt.get("status") in {"blocked", "unknown", "error"}
                       else observation.get("next_action") or "monitor")
        # Collection verifies the same native receipt but does not replace
        # last_observation. Do not ask for the already bound files again.
        collected = (record.get("operation_results") or {}).get("collect") or {}
        if (next_action == "collect" and collected.get("collect_executed")
                and collected.get("receipt_sha256") and collected["receipt_sha256"] == observation.get("receipt_sha256")
                and record.get("output_identity") and record["output_identity"] == collected.get("output_identity")):
            next_action = "analyze"
    if context.get("openmm_seeds") and next_action != "done":
        next_action = "monitor"
    preparation = record.get("preparation_plan") or {}
    native_check = preparation.get("check")
    observations = preparation.get("source_input_observations") or {}
    check_stale = False
    if observations and record.get("project_root"):
        from chem_compute_ops.project_execution import source_observations_current

        check_stale = not source_observations_current(Path(record["project_root"]), observations)
        if check_stale and stage == "prepared" and next_action == "submit":
            next_action = "prepare"
    if stage == "prepared" and isinstance(native_check, dict) and native_check.get("can_submit") is not True:
        next_action = "configure"
    conflicts = record.get("scheduler_exit_conflicts") or {}
    cancellations = _pending_cancellations(record)
    if record.get("submission_uncertain") or conflicts or any(row["needs_reconciliation"] for row in cancellations.values()):
        next_action = "reconcile"
    diagnosis = record.get("failure_diagnosis") or {}
    observations = diagnosis.get("observations") if isinstance(diagnosis, dict) else []
    if not isinstance(observations, list):
        observations = []
    failure_codes = sorted(
        {
            item["code"]
            for item in observations if isinstance(item, dict)
            and isinstance(item.get("code"), str)
        }
    )
    if conflicts:
        failure_codes = sorted(set(failure_codes) | {row["reason"] for row in conflicts.values()})
    scope = {
        key: context[key]
        for key in ("engine", "target", "remote_root", "lease_id")
        if context.get(key)
    }
    if rejection := scheduler_identity_rejection(record):
        next_action = "reconcile"
        failure_codes = sorted({*failure_codes, rejection})
    # A later project lease supersedes the original plan for continuation.
    # A path alone cannot establish the identity of the lease it now refers to.
    if preparation.get("lease_id") and not (context.get("lease_id") or context.get("project_lease_path")):
        scope["lease_id"] = preparation["lease_id"]
    # A default single-log request can omit files from the original scope.
    next_call = _task_next_call(record, next_action, stop_after=stop_after)
    if pending and next_action == "collect":
        collection = matching_vasp_collection(record)
        if interrupted_vasp_analysis(record):
            next_call = None
            local = Path(str(collection.get("local_dir") or ""))
            root = Path(record.get("project_root") or "")
            # A combined request can explicitly collect outside workdir.
            # Keep its exact directory and ordered file set, never a default.
            names = collection["expected"]
            artifacts = collection.get("artifacts")
            transfers = collection.get("transfers")
            if (record.get("scheduler_terminal_confirmed") and root.is_absolute()
                    and local.is_relative_to(root) and ".." not in local.parts
                    and set(names) == incomplete_collection_names(record)
                    and isinstance(transfers, list) and len(transfers) == len(names)
                    and [t.get("name") for t in transfers if isinstance(t, dict)] == names
                    and isinstance(artifacts, list)
                    and all(isinstance(a, dict) and a.get("name") in names
                            and a.get("local_path") == str(local / a["name"]) for a in artifacts)):
                next_call = {"tool": "chem_compute_project_collect", "arguments": {
                    "project_root": str(root), "task_id": record["task_id"], "execute": True,
                    "local_dir": str(local), "artifact_names": collection["expected"], "parse": True,
                }}
                # A changed remote file and a replaced local copy can agree with
                # each other while both differ from this interrupted receipt.
                pins = {a["name"]: a["local_sha256"] for a in artifacts
                        if isinstance(a.get("local_sha256"), str)
                        and a["local_sha256"] == a.get("remote_sha256")
                        and re.fullmatch("[a-f0-9]{64}", a["local_sha256"])}
                verified = {t["name"] for t in transfers if t.get("verified") is True}
                if len(pins) != len(artifacts) or set(pins) != verified:
                    next_call = None
                elif pins:
                    next_call["arguments"]["expected_partial_sha256"] = pins
        elif next_call and (not collection or collection.get("local_dir") != context.get("workdir")
                or next_call["arguments"].get("artifact_names") != collection.get("expected")
                or set(collection.get("expected") or []) != incomplete_collection_names(record)):
            next_call = None
    if (next_call and next_call["tool"] == "chem_compute_project_collect"
            and context.get("engine") == "vasp" and context.get("backend") == "remote" and record.get("job_ids")):
        next_call["arguments"]["expected_allocation_sha256"] = collection_allocation_digest(record)
    monitor = _safe_background_monitor(record.get("background_monitor")) or {}
    recovery: JsonDict = {}
    if context.get("aimd_run_id"):
        observation = record.get("last_observation") or {}
        snapshot = observation.get("monitor_snapshot") or {}
        if snapshot.get("state") == "evidence_changed":
            # Neither an unstarted job nor evidence of calculation failure.
            stage = "evidence_changed"
            if snapshot.get("qe_retention"):
                recovery["qe_retention"] = {
                    **snapshot["qe_retention"], "observed_at": observation.get("observed_at"),
                    "source_rechecked": False,
                }
    local = _local_exit_observation(record)
    if "exit_code" in local:
        recovery["exit_code"] = local["exit_code"]
    if local.get("local_process_status") in {"failed", "timeout"}:
        failure_codes = sorted(set(failure_codes).union(_local_exit_codes(local)))
    if failed_stage := _scheduler_failure_stage(record):
        recovery["scheduler_failure_stage"] = failed_stage
    if context.get("aimd_run_id") and next_action in {"prepare", "recover", "analyze"}:
        recovery["native_recovery"] = (record.get("last_observation") or {}).get("recovery")
    if (next_action == "monitor" and monitor.get("monitor_id") and record.get("project_root")
            and record.get("job_ids") and not record.get("scheduler_terminal_confirmed")):
        recovery["monitor_recovery"] = {
            "tool": "chem_compute_background_monitor",
            "arguments": {"action": "recover", "project_root": record["project_root"],
                          "monitor_id": monitor["monitor_id"]},
        }
    # Lifecycle stage can still be planned/prepared after a lost reply.
    # Only an explicit uncertainty marker overrides the submission display.
    submission_state = stage
    if record.get("submission_uncertain") is True:
        submission_state = "uncertain"
        recovery.update(submission_uncertain=True, retry_permitted=False)
        codes = [code for code in _safe_authority_messages(record.get("blockers"))
                 if re.fullmatch(r"[a-z][a-z0-9_]{0,95}", code)]
        if codes:
            recovery["blockers"] = codes[:4]
    elif stage == "prepared" and next_action == "submit":
        submission_state = "submit_ready"
    elif next_action == "configure":
        submission_state = "configuration_required"
    return {
        "task_id": record.get("task_id"),
        **recovery,
        **research_references(record),
        "stage": stage,
        "next_action": next_action,
        **({"next_call": next_call} if next_call else {}),
        "submission_state": submission_state,
        "input_revision": record.get("input_revision", int(bool(record.get("input_identity")))),
        "checked_version": preparation.get("check_id"), "checked_at": preparation.get("checked_at"),
        "check_stale": check_stale,
        "source_version_status": "changed" if check_stale else "no_change_signaled" if observations else "not_rechecked",
        "input_identity": _safe_input_identity(record),
        "job_ids": record.get("job_ids") or [],
        **({key: record[key] for key in ("local_run_id", "local_process_status", "local_terminal_confirmed")
            if key in record}),
        **(
            {"failure_domain": diagnosis["failure_domain"]}
            if isinstance(diagnosis, dict) and diagnosis.get("failure_domain")
            else {}
        ),
        **({"failure_codes": failure_codes} if failure_codes else {}),
        **({"scheduler_exit_conflicts": conflicts} if conflicts else {}),
        **({"pending_cancellations": cancellations} if cancellations else {}),
        **intent,
        "authorization_scope": scope,
        "history_is_authorization": False,
    }


def _record_input_revision(record: JsonDict, previous: JsonDict, reason: object) -> None:
    previous_hashes = _input_hashes(previous)
    current_hashes = _input_hashes(record)
    revision = previous.get("input_revision", int(bool(previous_hashes)))
    files = {
        name: {"previous_sha256": previous_hashes.get(name), "sha256": current_hashes.get(name)}
        for name in sorted(previous_hashes.keys() | current_hashes.keys())
        if previous_hashes.get(name) != current_hashes.get(name)
    }
    old_plan = previous.get("preparation_plan") or {}
    new_plan = record.get("preparation_plan") or {}
    plan_changes = {
        name: {"previous": old_plan.get(name), "current": new_plan.get(name)}
        for name in ("resource_plan_sha256", "script_sha256", "lease_id", "lease_scope_sha256",
                     "model_sha256")
        if old_plan and new_plan and old_plan.get(name) != new_plan.get(name)
    }
    record["input_revision"] = revision + int(bool(files or plan_changes))
    if (files and previous_hashes) or plan_changes:
        record["input_revision_change"] = {
            "reason": _safe_authority_text(reason) or (
                "input_identity_changed" if files else "preparation_plan_changed"
            ),
            "affected_stage": record["action"],
            "next_action": task_recovery_card(record)["next_action"],
            "files": files,
            **({"plan_changes": plan_changes} if plan_changes else {}),
        }


def _safe_background_monitor(value: object) -> JsonDict | None:
    if not isinstance(value, dict):
        return None
    status = value.get("status")
    monitor_id = value.get("monitor_id")
    if status not in {"registered", "started", "already_registered", "failed", "skipped"}:
        return None
    result: JsonDict = {"status": status}
    if isinstance(monitor_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", monitor_id):
        result["monitor_id"] = monitor_id
    thread_id = value.get("thread_id")
    if isinstance(thread_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", thread_id):
        result["thread_id"] = thread_id
    reason = value.get("reason")
    if isinstance(reason, str) and reason.strip():
        result["reason"] = _safe_authority_text(reason)
    return result


def _safe_failure_diagnosis(value: object, *, job_ids: Sequence[object]) -> JsonDict:
    from chem_compute_ops.workbench_result_notes import safe_failure_diagnosis

    return safe_failure_diagnosis(value, job_ids=job_ids)


def _result_failure_diagnosis(result: JsonDict) -> object:
    direct = result.get("failure_diagnosis")
    if isinstance(direct, dict):
        return direct
    details = result.get("details")
    return details.get("failure_diagnosis") if isinstance(details, dict) else None


def _calculation_id(record: JsonDict) -> str | None:
    """Derive a display reference from recorded computation facts, never a call ID."""
    context = record.get("context") or {}
    inputs = _safe_input_identity(record)
    jobs = sorted({str(value) for value in record.get("job_ids", [])})
    batch = record.get("mlip_batch") or {}
    if not jobs and not inputs and not batch:
        return None
    identity: JsonDict = {
        "version": "chem.compute.calculation-identity.v1",
        "project": record.get("project_root_sha256"),
        "task": record.get("task_id"),
        "context": {
            key: context[key]
            for key in (
                "engine",
                "backend",
                "target",
                "task_family",
                "input_file",
                "tpr_path",
                "deffnm",
                "parameters",
                "scientific_spec",
                "module",
                "executable",
                "restart_identity",
                "electronic_restart_mode",
            )
            if key in context
        },
        "directory": (record.get("calculation_origin") or {}).get("directory")
        or context.get("remote_workdir") or context.get("workdir"),
        "jobs": jobs,
        "inputs": inputs,
        **({"mlip_batch": {
            "request_sha256": batch["request_sha256"],
            "manifest_sha256": batch["result_summary"].get("manifest_sha256"),
        }} if batch else {}),
    }
    for key, value in (record.get("calculation_origin") or {}).get("context_paths", {}).items():
        if key in identity["context"]:
            identity["context"][key] = value
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return "calculation." + digest


def _task_authority_database(arguments: JsonDict) -> Path:
    """Return the external, project-independent authority database path."""
    context = configured_authorization_context(arguments)
    evidence_root = Path(context["evidence_root"]).resolve()
    project_root = Path(context["project_root"]).resolve()
    if evidence_root == project_root or evidence_root.is_relative_to(project_root):
        raise ValueError("task_authority_root_must_be_external")
    path = evidence_root / TASK_DIRECTORY / "authority.sqlite3"
    assert_no_reparse_path(evidence_root, path)
    return path


def _task_authority_dsn() -> str | None:
    """PostgreSQL DSN for task authority; unset keeps the local SQLite store."""
    value = (os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_DSN") or "").strip()
    return value or None


def _task_authority_store(arguments: JsonDict, *, read_only: bool = False) -> Any:
    dsn = _task_authority_dsn()
    if dsn:
        from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore

        return PostgresqlDurableStateStore(
            dsn=dsn,
            schema=(os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA") or DB_SCHEMA),
            read_only=read_only,
        )
    from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore

    return SqliteDurableStateStore(
        database_path=_task_authority_database(arguments), read_only=read_only
    )


def _task_authority_available(arguments: JsonDict) -> bool:
    return bool(_task_authority_dsn()) or _task_authority_database(arguments).is_file()


def _task_authority_key(arguments: JsonDict) -> Any:
    from chem_compute_core.durable_state import DurableStateKey

    context = configured_authorization_context(arguments)
    project_digest = hashlib.sha256(
        str(Path(context["project_root"]).resolve()).encode("utf-8")
    ).hexdigest()
    task_id = str(arguments.get("task_id") or arguments.get("task") or "")
    return DurableStateKey(
        scope=TASK_AUTHORITY_SCOPE,
        entity_id=f"{project_digest}:{task_id}",
    )


def _valid_input_name(name: object) -> bool:
    return isinstance(name, str) and name not in {".", ".."} and bool(
        re.fullmatch(r"(?:[A-Za-z0-9_.-]{1,128}|[0-9]{2,3}/POSCAR)", name)
    )


def _safe_input_identity(record: JsonDict) -> JsonDict:
    raw_identity = record.get("input_identity")
    identity: JsonDict = {}
    if isinstance(raw_identity, dict):
        for name, details in raw_identity.items():
            if not _valid_input_name(name):
                continue
            if not isinstance(details, dict):
                continue
            digest = str(details.get("sha256") or "")
            if not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
                continue
            size = details.get("bytes")
            identity[name] = {
                "sha256": digest.lower(),
                "bytes": int(size) if type(size) is int and size >= 0 else None,
            }
    return identity


def _input_hashes(record: JsonDict) -> dict[str, str]:
    return {key: value["sha256"] for key, value in _safe_input_identity(record).items()}


def _assessment_summary(record: JsonDict) -> JsonDict | None:
    """Return the durable assess result that may raise the qualification ceiling."""
    context = record.get("context")
    engine = context.get("engine") if isinstance(context, dict) else None
    if (
        engine != "vasp"
        or record.get("action") != "assess"
        or record.get("status") != "accepted"
        or record.get("scientific_qualification_passed") is not True
        or record.get("qualification_ceiling") != "engineering_validation"
        or record.get("publication_ready") is not False
        or record.get("output_origin") not in {"collected", "local_import"}
        or record.get("blockers")
        or record.get("task_blockers")
        or not re.fullmatch(r"[a-f0-9]{32}", str(record.get("event_id") or ""))
        or type(record.get("recorded_at_ns")) is not int
        or record["recorded_at_ns"] <= 0
        or not re.fullmatch(r"calculation\.[a-f0-9]{64}", str(record.get("calculation_id") or ""))
    ):
        return None
    return {
        "action": "assess",
        "event_id": record["event_id"],
        "event_recorded_at_ns": record["recorded_at_ns"],
        "calculation_id": record["calculation_id"],
        "analysis_id": record.get("analysis_id"),
        "input_identity": _safe_input_identity(record),
        "output_identity": safe_file_identity(record.get("output_identity")),
        "status": "accepted",
        "qualification_ceiling": "engineering_validation",
        "scientific_qualification_passed": True,
        "publication_ready": False,
        "blockers": [],
    }


def _assessment_matches_record(record: JsonDict, assessment: object) -> bool:
    if not isinstance(assessment, dict):
        return False
    return (
        assessment.get("calculation_id") == record.get("calculation_id")
        and assessment.get("analysis_id") == record.get("analysis_id")
        and assessment.get("input_identity") == _safe_input_identity(record)
        and assessment.get("output_identity")
        == safe_file_identity(record.get("output_identity"))
    )


def _authority_payload(record: JsonDict) -> JsonDict:
    """Reduce a detailed task event to safe state needed for recovery."""
    raw_context = record.get("context")
    context = raw_context if isinstance(raw_context, dict) else {}
    identity = _safe_input_identity(record)
    job_ids = record.get("job_ids")
    if not isinstance(job_ids, list):
        job_ids = []
    safe_job_ids = [str(value)[:256] for value in job_ids if isinstance(value, (str, int))]
    payload = {
        **research_references(record),
        "version": TASK_AUTHORITY_SCHEMA,
        "project_root_sha256": str(record.get("project_root_sha256") or ""),
        "task_id": str(record.get("task_id") or ""),
        "event_id": str(record.get("event_id") or ""),
        "event_sha256": str(record.get("event_sha256") or ""),
        "event_recorded_at_ns": int(record.get("recorded_at_ns") or 0),
        "action": str(record.get("action") or "unknown"),
        "status": str(record.get("status") or "unknown"),
        "engine": str(context.get("engine") or ""),
        "backend": str(context.get("backend") or ""),
        "task_family": str(context.get("task_family") or ""),
        "job_ids": safe_job_ids,
        "scheduler_terminal_confirmed": bool(record.get("scheduler_terminal_confirmed")),
        "submission_uncertain": bool(record.get("submission_uncertain")),
        "blockers": _safe_authority_messages(record.get("blockers")),
        "warnings": _safe_authority_messages(record.get("warnings")),
        "next_actions": _safe_authority_messages(record.get("next_actions")),
        "qualification_ceiling": (
            record.get("assessment", {}).get("qualification_ceiling")
            if isinstance(record.get("assessment"), dict)
            and record["assessment"].get("qualification_ceiling") in _AUTHORITY_QUALIFICATION_CEILINGS
            else "not_qualified"
        ),
        "scientific_qualification_passed": bool(
            record.get("assessment", {}).get("scientific_qualification_passed")
            if isinstance(record.get("assessment"), dict)
            else False
        ),
        "publication_ready": bool(
            record.get("assessment", {}).get("publication_ready")
            if isinstance(record.get("assessment"), dict)
            else False
        ),
        "assessment": deepcopy(record.get("assessment")) if isinstance(record.get("assessment"), dict) else None,
        "failure_diagnosis": _safe_failure_diagnosis(
            record.get("failure_diagnosis"), job_ids=safe_job_ids
        ),
        "input_identity": identity,
        "output_identity": safe_file_identity(record.get("output_identity")),
        "analysis_input_identity": safe_file_identity(record.get("analysis_input_identity")),
        "parser_parameters": deepcopy(record.get("parser_parameters", {})),
        "output_origin": record.get("output_origin")
        if record.get("output_origin") in {"collected", "local_import"}
        else None,
        "analysis_id": record.get("analysis_id")
        if re.fullmatch(r"analysis\.[a-f0-9]{64}", str(record.get("analysis_id") or ""))
        else None,
        "parser_contract": record.get("parser_contract")
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", str(record.get("parser_contract") or ""))
        else None,
        "calculation_id": record.get("calculation_id"),
        **{
            key: record[key]
            for key in ("task_intent", "lifecycle_stage", "input_revision", "codex_thread_id")
            if key in record
        },
    }
    background_monitor = _safe_background_monitor(record.get("background_monitor"))
    if background_monitor is not None:
        payload["background_monitor"] = background_monitor
    payload["record"] = deepcopy(record)
    return payload


def _authority_recorded_at(record: JsonDict) -> datetime:
    timestamp_ns = record.get("recorded_at_ns")
    if type(timestamp_ns) is int and timestamp_ns > 0:
        try:
            return datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=UTC)
        except (OverflowError, OSError, ValueError):
            pass
    return datetime.now(UTC)


_UNREAD_AUTHORITY = object()


def aimd_task_binding(arguments: JsonDict) -> str | None:
    """Find an existing binding in one statement, including older task records."""
    if not _task_authority_available(arguments):
        return None
    prefix = _task_authority_key(arguments).entity_id.rsplit(":", 1)[0] + ":"
    rows, _ = _task_authority_store(arguments, read_only=True).read_scope_recent_page(
        TASK_AUTHORITY_SCOPE, entity_prefix=prefix,
        payload_equals={"record.context.aimd_run_id": arguments["aimd_run_id"]},
        limit=1, include_total=False,
    )
    return _checked_task_payload(rows[0].key, rows[0].payload)["task_id"] if rows else None


def _checked_task_payload(key: Any, payload: JsonDict) -> JsonDict:
    """Check the selected key against both the compact and full identities.

    Some legacy rows have no compact event fields. Compare those fields only
    when supplied, retaining the fallback to archived event bytes.
    """
    digest, _, task_id = key.entity_id.partition(":")
    full = payload.get("record")
    if (
        payload.get("task_id", task_id) != task_id
        or payload.get("project_root_sha256") not in (None, "", digest)
        or (full is not None and not isinstance(full, dict))
    ):
        raise ValueError("task_authority_event_identity_invalid")
    if isinstance(full, dict) and (
        full.get("task_id") != task_id
        or full.get("project_root_sha256") not in (None, "", digest)
        or ("event_id" in payload and full.get("event_id") != payload["event_id"])
        or any(
            field in payload and field in full and payload[field] != full[field]
            for field in ("action", "status")
        )
        or ("event_recorded_at_ns" in payload
            and full.get("recorded_at_ns") != payload["event_recorded_at_ns"])
    ):
        raise ValueError("task_authority_event_identity_invalid")
    return dict(payload)


def _persist_task_authority(
    arguments: JsonDict, record: JsonDict, *, history_payload: JsonDict | None = None,
    retain_history: bool = True,
    authority_snapshot: Any = _UNREAD_AUTHORITY,
) -> dict[str, object]:
    """Persist the latest safe task state with stale-event protection."""
    from chem_compute_core.durable_state import DurableStateWriteRequest

    key = _task_authority_key(arguments)
    store = _task_authority_store(arguments)
    payload = _checked_task_payload(key, _authority_payload(record))
    context = configured_authorization_context(arguments)
    payload["project_evidence_root"] = str(context["evidence_root"])
    candidate_event_ns = int(payload.get("event_recorded_at_ns") or 0)
    if authority_snapshot is _UNREAD_AUTHORITY:
        current = store.read(key)
        current_event_ns = int((current.payload if current else {}).get("event_recorded_at_ns") or 0)
        if current is not None and current_event_ns > candidate_event_ns:
            return {"status": "superseded", "revision": current.revision}
        expected_revision = current.revision if current is not None else 0
    else:
        expected_revision = authority_snapshot["revision"] if authority_snapshot is not None else 0

    request = DurableStateWriteRequest(
        key=key,
        schema_ref=TASK_AUTHORITY_SCHEMA,
        expected_revision=expected_revision,
        payload=payload,
        recorded_at=_authority_recorded_at(record),
    )
    receipt = store.compare_and_set(
        request, retain_history=retain_history, history_payload=history_payload
    )
    if receipt.status.value == "conflict":
        if authority_snapshot is not _UNREAD_AUTHORITY:
            raise ValueError("task_authority_revision_conflict")
        latest = store.read(key)
        latest_event_ns = int((latest.payload if latest else {}).get("event_recorded_at_ns") or 0)
        if latest is not None and latest_event_ns >= candidate_event_ns:
            return {"status": "superseded", "revision": latest.revision}
        retry = DurableStateWriteRequest(
            key=key,
            schema_ref=TASK_AUTHORITY_SCHEMA,
            expected_revision=latest.revision if latest is not None else 0,
            payload=payload,
            recorded_at=_authority_recorded_at(record),
        )
        receipt = store.compare_and_set(
            retry, retain_history=retain_history, history_payload=history_payload
        )
    if receipt.status.value == "conflict":
        raise ValueError("task_authority_revision_conflict")
    persisted = {"status": receipt.status.value, "revision": receipt.current_revision}
    try:
        from chem_compute_ops.workbench_catalog import register_project

        register_project(
            store, Path(context["project_root"]), Path(context["evidence_root"]),
            source="task_authority",
        )
        persisted["catalog_status"] = "registered"
    except Exception:
        # Task/remote effects are already durable. Location metadata cannot
        # turn a successful submission into a failure or provoke a retry.
        persisted["catalog_status"] = "pending"
        persisted["catalog_warning"] = "project_catalog_registration_pending"
    return persisted


def read_task_authority(arguments: JsonDict) -> JsonDict | None:
    """Read the compact latest task state for restart-safe consumers."""
    if not _task_authority_available(arguments):
        return None
    record = _task_authority_store(arguments, read_only=True).read(_task_authority_key(arguments))
    if record is None:
        return None
    return {
        "revision": record.revision,
        "schema_ref": record.schema_ref,
        "recorded_at": record.recorded_at.isoformat(),
        "payload": _checked_task_payload(record.key, record.payload),
    }


def read_task_authority_scope(
    arguments: JsonDict, *, limit: int = 1000, read_only: bool = False
) -> list[JsonDict]:
    """Read all current task authority records for one project identity."""

    context = configured_authorization_context(arguments)
    project_digest = hashlib.sha256(
        str(Path(context["project_root"]).resolve()).encode("utf-8")
    ).hexdigest()
    records = _task_authority_store(arguments, read_only=read_only).read_scope(
        TASK_AUTHORITY_SCOPE,
        entity_prefix=project_digest + ":",
        limit=limit,
    )
    return [
        {
            "revision": record.revision,
            "schema_ref": record.schema_ref,
            "recorded_at": record.recorded_at.isoformat(),
            "payload": _checked_task_payload(record.key, record.payload),
        }
        for record in records
    ]


def _result_instant_ns(value: object) -> int:
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-5][0-9])",
        value,
    ):
        raise ValueError("result_window_requires_iso_time_and_offset")
    elapsed = datetime.fromisoformat(value) - datetime(1970, 1, 1, tzinfo=UTC)
    return (elapsed.days * 86400 + elapsed.seconds) * 10**9 + elapsed.microseconds * 1000


def result_event_page(arguments: JsonDict) -> JsonDict:
    """A later edit, monitor check or new allocation must not redate a result."""
    window = arguments["result_window"]
    resolved = {}
    if set(window) == {"day", "timezone"} and window["day"] == "yesterday":
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            zone = ZoneInfo(window["timezone"])
        except (ValueError, TypeError, ZoneInfoNotFoundError) as exc:
            raise ValueError("result_window_requires_iana_timezone") from exc
        # Calendar boundaries in the user's zone, not the server's last 24 hours.
        today = datetime.now(zone).replace(hour=0, minute=0, second=0, microsecond=0, fold=0)
        window = {"start": (today - timedelta(days=1)).isoformat(), "end": today.isoformat()}
        resolved = {"resolved_result_window": window, "timezone": zone.key}
    elif set(window) != {"start", "end"}:
        raise ValueError("result_window_bounds_invalid")
    start, end = (_result_instant_ns(window[key]) for key in ("start", "end"))
    limit = arguments.get("limit", 20)
    if not 0 <= start < end < 2**63 or not 1 <= limit <= 100:
        raise ValueError("result_window_bounds_invalid")
    prefix = _task_authority_key(arguments).entity_id
    scope = [prefix, start, end]
    before = (end, prefix)
    if cursor := arguments.get("cursor"):
        try:
            version, bounds, stamp, entity = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
            if (version != "result-events-v1" or bounds != scope or type(stamp) is not int
                    or not start <= stamp < end or not entity.startswith(prefix)):
                raise ValueError
            before = (stamp, entity)
        except (ValueError, TypeError, AttributeError, binascii.Error) as exc:
            raise ValueError("task_cursor_invalid_or_scope_mismatch") from exc
    if not _task_authority_available(arguments):
        raise ValueError("result_window_requires_durable_index")
    keys = _task_authority_store(arguments, read_only=True).read_task_event_page(
        TASK_AUTHORITY_SCOPE, entity_prefix=prefix, start_ns=start, end_ns=end, before=before, limit=limit + 1,
    )
    page = keys[:limit]
    records = _retained_result_events(arguments, [(entity.removeprefix(prefix), event) for entity, _, event in page])
    if any(row["recorded_at_ns"] != key[1] for row, key in zip(records, page, strict=True)):
        raise ValueError("task_authority_event_identity_invalid")
    cursor = None
    if len(keys) > limit:
        entity, stamp, _ = page[-1]
        cursor = base64.urlsafe_b64encode(json.dumps(["result-events-v1", scope, stamp, entity]).encode()).decode()
    return {"records": records, "has_more": bool(cursor), "next_cursor": cursor, **resolved}


def result_output_key(record: JsonDict) -> str | None:
    """Compare recorded bytes within one task and allocation, never file timestamps."""
    outputs = safe_file_identity(record.get("output_identity"))
    if (not outputs or outputs != record.get("output_identity") or scheduler_identity_rejection(record)
            or not any(item["bytes"] != 0 for item in outputs.values())):
        return None
    context = record.get("context") or {}
    return _request_digest({
        "project": record["project_root_sha256"], "task": record["task_id"],
        "engine": context.get("engine"), "target": context.get("target"),
        "allocation": collection_allocation_digest(record), "local_run": record.get("local_run_id"),
        "outputs": {name: item["sha256"] for name, item in outputs.items()},
    })


def selected_result_events(arguments: JsonDict) -> list[JsonDict]:
    """Resolve exactly the caller's ordered, project-bound events, never the latest task."""
    refs = arguments["result_refs"]
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 100
            or not all(isinstance(ref, str) for ref in refs) or len(set(refs)) != len(refs)):
        raise ValueError("result_refs_invalid")
    project = str(Path(configured_authorization_context(arguments)["project_root"]).resolve())
    keys = []
    for ref in refs:
        task, event = parse_task_record_ref(ref, project)
        if not event:
            raise ValueError("result_ref_requires_event")
        keys.append((task, event))
    return _retained_result_events(arguments, keys)


def _retained_result_events(arguments: JsonDict, keys: list[tuple[str, str]]) -> list[JsonDict]:
    project = Path(configured_authorization_context(arguments)["project_root"])
    # Replay each task only once, even when comparing different versions of it.
    selected: dict[str, set[str]] = {}
    for task, event in keys:
        selected.setdefault(task, set()).add(event)
    records = {}
    for task, events in selected.items():
        request = dict(arguments, task_id=task)
        for record in _task_history_records(request, events, project, retained_only=True):
            if record.get("action") not in {"collect", "analyze"}:
                raise ValueError("result_ref_requires_collection_or_analysis")
            records[task, record["event_id"]] = record
    if any(key not in records for key in keys):
        raise ValueError("task_authority_event_missing")
    return [records[key] for key in keys]


def read_task_authority_page(
    arguments: JsonDict, *, limit: int = 20, codex_thread_id: str | None = None
) -> JsonDict:
    """Read one project/engine/site page without materializing the full task history."""
    target = arguments.get("target") or None
    prefix = _task_authority_key({**arguments, "task_id": "page"}).entity_id.rsplit(":", 1)[0] + ":"
    engine = arguments.get("engine") or None
    before = None
    cursor = arguments.get("cursor")
    if cursor:
        try:
            if not isinstance(cursor, str) or len(cursor) > 2048:
                raise ValueError
            decoded = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
            if (decoded["v"] != 1 or decoded["project"] != prefix or decoded["engine"] != engine
                    or decoded.get("target") != target or decoded.get("codex_thread_id") != codex_thread_id):
                raise ValueError
            if not decoded["entity_id"].startswith(prefix):
                raise ValueError
            before = (decoded["recorded_at"], decoded["entity_id"])
        except (ValueError, KeyError, TypeError, AttributeError, binascii.Error) as exc:
            raise ValueError("task_cursor_invalid_or_scope_mismatch") from exc
    records, total = _task_authority_store(arguments, read_only=True).read_scope_recent_page(
        TASK_AUTHORITY_SCOPE, entity_prefix=prefix,
        payload_equals={**({"engine": engine} if engine else {}),
                        **({"record.context.target": target} if target else {}),
                        **({"codex_thread_id": codex_thread_id} if codex_thread_id else {})},
        before=before, limit=limit + 1,
    )
    has_more = len(records) > limit
    page = records[:limit]
    next_cursor = None
    if has_more:
        last = page[-1]
        next_cursor = base64.urlsafe_b64encode(json.dumps({
            "v": 1, "project": prefix, "engine": engine, "target": target, "codex_thread_id": codex_thread_id,
            "recorded_at": last.recorded_at.isoformat(), "entity_id": last.key.entity_id,
        }, sort_keys=True).encode()).decode()
    return {
        "entries": [{"payload": _checked_task_payload(record.key, record.payload)} for record in page],
        "total": total, "has_more": has_more, "next_cursor": next_cursor,
    }


def task_directory(arguments: JsonDict, *, task_id: str | None = None) -> tuple[Path, Path]:
    context = configured_authorization_context(arguments)
    task = task_id or str(arguments.get("task_id") or arguments.get("task") or "")
    return _checked_task_directory(context, task), Path(context["project_root"])


def _checked_task_directory(context: JsonDict, task: str) -> Path:
    root = Path(context["evidence_root"]) / TASK_DIRECTORY
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", task):
        raise ValueError("task_id_invalid")
    path = root / task
    assert_no_reparse_path(Path(context["evidence_root"]), path)
    return path


def submission_reserved(arguments: JsonDict) -> bool:
    """Observe an interrupted reservation without taking its lock or releasing it."""
    if not arguments.get("task_id") or not (arguments.get("evidence_root") or os.environ.get(EVIDENCE_ROOT_ENV)):
        return False
    reservation = task_directory(arguments)[0] / "submit-reservation"
    return reservation.is_symlink() or reservation.exists()


def current_submission_snapshot(arguments: JsonDict, record: JsonDict) -> JsonDict:
    """A submit reservation can outlive the worker before the intent event exists."""
    if (not record.get("job_ids") and not record.get("local_run_id") and not record.get("submission_uncertain")
            and record.get("lifecycle_stage") == "prepared"
            and submission_reserved({**arguments, "task_id": record["task_id"]})):
        return {**record, "submission_uncertain": True}
    return record


def recovery_children(arguments: JsonDict, parent: JsonDict) -> JsonDict:
    """Bound direct recovery links only. This is not a queue check or a submission lock."""
    result = {"scope": "indexed_direct_recoveries", "live_state_verified": False, "children": []}
    calculation = parent.get("calculation_id")
    if not calculation or not _task_authority_available(arguments) or scheduler_identity_rejection(parent):
        return dict(result, status="unknown")
    prefix = _task_authority_key({**arguments, "task_id": "page"}).entity_id.rsplit(":", 1)[0] + ":"
    rows, _ = _task_authority_store(arguments, read_only=True).read_scope_recent_page(
        TASK_AUTHORITY_SCOPE, entity_prefix=prefix, limit=21, include_total=False,
        payload_equals={"record.lineage.parent_task_id": parent["task_id"],
                        "record.lineage.parent_calculation_id": calculation},
    )
    allocation = collection_allocation_digest(parent)
    for entry in rows[:20]:
        child = _checked_task_payload(entry.key, entry.payload)["record"]
        lineage = child["lineage"]
        mode = lineage.get("recovery_mode")
        if mode not in {"original", "final_geometry", "electronic"}:
            continue
        pin = lineage.get("parent_allocation_sha256")
        if pin and pin != allocation:
            continue
        card = recorded_result_card(current_submission_snapshot(arguments, child))
        attempt = child.get("last_observation_attempt") or {}
        unknown = (card["next_action"] == "reconcile"
                   or attempt.get("status") in {"unknown", "blocked", "error"}
                   or (not pin and str((parent.get("scheduler_identity") or {}).get("restarts", "0")) != "0"))
        result["children"].append({
            "task_id": child["task_id"], "job_ids": card["job_ids"], "target": child["context"].get("target"),
            "mode": mode, "binding": "allocation" if pin else "calculation",
            "recorded_stage": "unknown" if unknown else card["stage"],
            "analysis_status": card["analysis_status"], "assessment_status": card["assessment_status"],
            "next_action": card["next_action"], "recorded_at_ns": child["recorded_at_ns"],
        })
    if len(rows) > 20:
        return dict(result, status="partial")
    return dict(result, status="review_existing" if result["children"] else "none_recorded")


def latest_tasks_by_job(arguments: JsonDict) -> list[JsonDict]:
    """Resolve only current project bindings; never guess from history or a live queue."""
    if not _task_authority_available(arguments):
        return []
    context = configured_authorization_context(arguments)
    prefix = _task_authority_key(arguments).entity_id
    filters = {}
    if target := arguments.get("target"):
        filters["record.context.target"] = target
    if engine := arguments.get("engine"):
        filters["engine"] = engine
    rows, _ = _task_authority_store(arguments, read_only=True).read_scope_recent_page(
        TASK_AUTHORITY_SCOPE, entity_prefix=prefix, payload_equals=filters,
        array_overlap=("job_ids", arguments["job_ids"]), limit=101, include_total=False,
    )
    if len(rows) > 100:
        raise ValueError("too_many_job_matches_narrow_job_ids_or_target")
    records = []
    for row in rows:
        payload = _checked_task_payload(row.key, row.payload)
        task = payload["task_id"]
        record = _latest_from_payload(
            {**arguments, "task_id": task}, _checked_task_directory(context, task),
            Path(context["project_root"]), payload,
        )
        if (not record or list(map(str, record.get("job_ids") or [])) != payload["job_ids"]
                or (target and record["context"].get("target") != target)
                or (engine and record["context"].get("engine") != engine)):
            raise ValueError("task_authority_event_identity_invalid")
        records.append(record)
    return records


def selected_latest_tasks(arguments: JsonDict) -> list[JsonDict | None]:
    """Read only the requested current records and preserve the caller's order."""
    tasks = arguments["task_ids"]
    if (not isinstance(tasks, list) or not 1 <= len(tasks) <= 100
            or any(not isinstance(task, str) or not task for task in tasks)):
        raise ValueError("task_ids_invalid")
    # Resolve the common roots once per selection. Recheck every full task
    # path, including its ancestors; never retain a binding across requests.
    context = configured_authorization_context(arguments)
    project = Path(context["project_root"])
    locations = [_checked_task_directory(context, task) for task in tasks]
    prefix = _task_authority_key({**arguments, "task_id": "page"}).entity_id.rsplit(":", 1)[0] + ":"
    payloads = {}
    if _task_authority_available(arguments):
        rows, _ = _task_authority_store(arguments, read_only=True).read_scope_recent_page(
            TASK_AUTHORITY_SCOPE,
            entity_prefix=prefix,
            entity_ids=[prefix + task for task in tasks],
            limit=len(tasks),
            include_total=False,
        )
        payloads = {row.key.entity_id: _checked_task_payload(row.key, row.payload) for row in rows}
    return [
        _latest_from_payload(
            {**arguments, "task_id": task}, directory, project, payloads.get(prefix + task)
        )
        for task, directory in zip(tasks, locations, strict=True)
    ]


def latest_task(arguments: JsonDict) -> JsonDict | None:
    directory, project = task_directory(arguments)
    authority = (
        read_task_authority(arguments) if _task_authority_available(arguments) else None
    )
    return _latest_from_payload(arguments, directory, project, authority["payload"] if authority else None)


def _latest_from_payload(
    arguments: JsonDict, directory: Path, project: Path, payload: JsonDict | None
) -> JsonDict | None:
    if payload is not None:
        full_record = payload.get("record")
        if isinstance(full_record, dict):
            if full_record.get("project_root") != str(project):
                raise ValueError("task_record_project_mismatch")
            return {**deepcopy(full_record), **research_references(full_record)}
        event_id = payload.get("event_id")
        timestamp = payload.get("event_recorded_at_ns")
        if (
            not isinstance(event_id, str)
            or not re.fullmatch(r"[a-f0-9]{32}", event_id)
            or type(timestamp) is not int
            or timestamp <= 0
        ):
            raise ValueError("task_authority_event_identity_invalid")
        digest = payload.get("event_sha256")
        if digest and (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise ValueError("task_authority_event_integrity")
        record = _read_imported_task_event(arguments, event_id, project, expected_sha256=digest)
        if record is None:
            filename = f"{timestamp:020d}-{event_id}.json"
            path = directory / filename
            if not path.exists() and not path.is_symlink():
                # Older compact authority rows did not always retain the
                # external event file.  The durable authority history is the
                # existing migration source for those rows; reconstructing it
                # here keeps a status correction or SSH receipt attachable
                # without creating a second record store.
                record = _task_history_event(arguments, event_id, project)
                if record is None:
                    raise ValueError("task_authority_event_missing")
            else:
                record = _read_task_record(path, project, expected_sha256=digest or None)
        if not digest and record.get("authority_schema"):
            raise ValueError("task_authority_event_integrity")
        if (
            record.get("event_id") != event_id
            or record.get("task_id") != directory.name
            or record.get("recorded_at_ns") != timestamp
            or any(
                field in payload and field in record and payload[field] != record[field]
                for field in ("action", "status")
            )
        ):
            raise ValueError("task_authority_event_identity_invalid")
        return {**record, **research_references(record)}
    files = heapq.nlargest(1, directory.glob("*.json"))
    if not files:
        return None
    path = files[0]
    record = _read_task_record(path, project)
    if record.get("authority_schema"):
        raise ValueError("task_authority_write_incomplete")
    # A legacy directory can outlive a project import. A matching parent
    # alone does not bind an arbitrary event file to the selected task.
    stamp = re.fullmatch(r"([0-9]{20})-([a-f0-9]{32})\.json", path.name)
    if (record.get("task_id") != directory.name
            or record.get("project_root_sha256") not in (None, "", hashlib.sha256(str(project).encode()).hexdigest())
            or (stamp and (record.get("event_id") != stamp[2]
                           or type(record.get("recorded_at_ns")) is not int
                           or record["recorded_at_ns"] != int(stamp[1])))):
        raise ValueError("task_authority_event_identity_invalid")
    return {**record, **research_references(record)}


def _read_imported_task_event(
    arguments: JsonDict, event_id: str, project: Path, *, expected_sha256: str | None = None
) -> JsonDict | None:
    """Resolve compact legacy authority from archived database bytes first."""
    from chem_compute_core.durable_state import DurableStateKey

    from chem_compute_ops.task_record_migration import read_imported_document

    key = _task_authority_key(arguments)
    legacy = _task_authority_store(arguments, read_only=True).read(
        DurableStateKey(scope=IMPORTED_EVENT_SCOPE, entity_id=key.entity_id + ":" + event_id)
    )
    if legacy is None:
        return None
    raw = read_imported_document(arguments, legacy.payload["source_path"])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != legacy.payload["source_sha256"] or (expected_sha256 and digest != expected_sha256):
        raise ValueError("task_authority_event_integrity")
    record = _task_record_for_project(json.loads(raw), project)
    # Earlier v1 files omitted the digest. Match the importer's normalized
    # current record after checking the actual source project above.
    root_digest = key.entity_id.split(":", 1)[0]
    if (
        record.setdefault("project_root_sha256", root_digest) != root_digest
        or record.get("event_id") != event_id
        or record.get("task_id") != key.entity_id.split(":", 1)[1]
        or record.get("recorded_at_ns") != legacy.payload["recorded_at_ns"]
    ):
        raise ValueError("task_authority_event_identity_invalid")
    return record


def read_task_record(reference: str, arguments: JsonDict) -> JsonDict:
    """Read a database reference or an existing legacy file without exporting."""
    project = Path(configured_authorization_context(arguments)["project_root"]).resolve()
    if not reference.startswith("chem-task://"):
        # Relative refs use the same root as legacy_record_paths. A process
        # working directory can contain a different copy of the same project.
        path = Path(reference)
        if not path.is_absolute():
            if path.anchor or ".." in path.parts:
                raise ValueError("task_record_invalid")
            path = project / path
            assert_no_reparse_path(project, path)
        if path.is_file():
            return _read_task_record(path, project)
        from chem_compute_ops.task_record_migration import read_imported_document

        return _task_record_for_project(json.loads(read_imported_document(arguments, str(path))), project)
    task_id, event_id = parse_task_record_ref(reference, str(project))
    return _read_task_revision({**arguments, "task_id": task_id}, project, event_id)[0]


def _read_task_revision(values: JsonDict, project: Path, event_id: str | None) -> tuple[JsonDict, bool]:
    """Resolve a selected event and whether it is historical using one authority read."""
    current = latest_task(values)
    if current and (event_id is None or current.get("event_id") == event_id):
        return current, False
    legacy = _read_imported_task_event(values, str(event_id), project)
    if legacy is not None:
        return legacy, True
    historical = _task_history_event(values, str(event_id), project)
    if historical is None:
        raise ValueError("task_record_missing")
    return historical, True


def _task_history_event(values: JsonDict, event_id: str, project: Path) -> JsonDict | None:
    """Use the same verified delta chain for explicit refs and compact authority recovery."""
    return next(_task_history_records(values, {event_id}, project), None)


def _task_history_records(
    values: JsonDict, event_ids: set[str], project: Path, *, retained_only: bool = False,
    include_submissions: bool = False,
) -> Iterator[JsonDict]:
    """Resolve requested revisions in one forward replay of the native history."""
    key = _task_authority_key(values)
    project_digest, _, task_id = key.entity_id.partition(":")
    reconstructed: JsonDict = {}
    history = _task_authority_store(values, read_only=True).read_history(key)
    if retained_only:
        # The batch may be restoring the missing predecessor of the first
        # native delta. That predecessor has no native revision to compare.
        retained = {
            event.payload.get("event_id") or (event.payload.get("record") or {}).get("event_id")
            for event in history
        }
        event_ids = event_ids.intersection(retained)
        if not event_ids:
            return
    for event in history:
        payload = event.payload
        if payload.get("version") == EVENT_SCHEMA:
            previous_event_id = payload.get("previous_event_id")
            if (
                not reconstructed
                and previous_event_id
                and previous_event_id != payload.get("event_id")
            ):
                # A migrated task starts native deltas from its archived legacy record.
                # This is the first retained delta. Recursing through this
                # same history cannot recover a missing archived predecessor.
                predecessor = _read_imported_task_event(values, previous_event_id, project)
                if predecessor is None:
                    raise ValueError("task_record_missing")
                reconstructed = predecessor
            timestamp = payload.get("recorded_at_ns")
            if (
                previous_event_id != reconstructed.get("event_id")
                or type(timestamp) is not int
                or timestamp <= (reconstructed.get("recorded_at_ns") or 0)
                or not isinstance(payload.get("changes"), list)
            ):
                raise ValueError("task_authority_event_identity_invalid")
            reconstructed = apply_record_changes(reconstructed, payload["changes"])
            if (
                payload.get("task_id") != task_id
                or reconstructed.get("task_id") != task_id
                or reconstructed.get("event_id") != payload.get("event_id")
                or reconstructed.get("recorded_at_ns") != payload.get("recorded_at_ns")
                or reconstructed.get("project_root_sha256") not in (None, "", project_digest)
                or reconstructed.get("action") != payload.get("action")
                or reconstructed.get("status") != payload.get("status")
            ):
                raise ValueError("task_authority_event_identity_invalid")
        elif isinstance(payload.get("record"), dict):
            reconstructed = deepcopy(_checked_task_payload(key, payload)["record"])
        if reconstructed.get("event_id") in event_ids or (
            include_submissions and reconstructed.get("action") == "submit"
            and reconstructed.get("status") == "submitted" and reconstructed.get("job_ids")
        ):
            yield _task_record_for_project(reconstructed, project)
            if retained_only:
                event_ids.remove(reconstructed["event_id"])
                if not event_ids:
                    return


def _read_task_record(
    path: Path, project: Path | None, *, expected_sha256: str | None = None
) -> JsonDict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("task_record_invalid")
    data = path.read_bytes()
    if len(data) > 1_000_000:
        raise ValueError("task_record_invalid")
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("task_authority_event_integrity")
    return _task_record_for_project(json.loads(data), project)


def _task_record_for_project(record: object, project: Path | None) -> JsonDict:
    """Keep legacy same-directory aliases readable after the source file is removed."""
    if not isinstance(record, dict):
        raise ValueError("task_record_invalid")
    if project is not None and record.get("project_root") != str(project):
        source_project = Path(record.get("project_root") or "")
        if not source_project.is_dir() or not source_project.samefile(project):
            raise ValueError("task_record_project_mismatch")
        # Case-insensitive volumes can have historical spellings of the same root.
        record["project_root"] = str(project)
        record["project_root_sha256"] = hashlib.sha256(str(project).encode()).hexdigest()
    return record


def save_task_event(
    arguments: JsonDict,
    *,
    action: str,
    result: JsonDict,
    expected_record: JsonDict | None = None,
    expected_event_id: str | None = None,
) -> str:
    from chem_compute_ops._file_lock import project_file_lock

    directory, _project = task_directory(arguments)
    directory.mkdir(parents=True, exist_ok=True)
    with project_file_lock(directory / "events"):
        if result.get("_retained_vasp_collection_pin") is not None:
            from chem_compute_ops.retained_collection import (
                assert_retained_vasp_collection_unchanged,
            )

            assert_retained_vasp_collection_unchanged(
                arguments, result["_retained_vasp_collection_pin"]
            )
        return _save_task_event_locked(
            arguments, action=action, result=result,
            expected_record=expected_record, expected_event_id=expected_event_id,
        )


def _save_task_event_locked(arguments: JsonDict, **event: Any) -> str:
    from chem_compute_ops.project_task_events import _save_task_event_locked as save

    return save(arguments, **event)


def remote_geometry_context(context: JsonDict) -> JsonDict:
    """Remote geometry recovery creates a new POSCAR, not a local copy of the parent."""
    inherited = {"local_bundle_dir", "input_paths", "input_path", "source_directory",
                 "structure_path", "job_name", "reviewed_slurm_script_sha256"}
    return {**{k: v for k, v in context.items() if k not in inherited}, "input_file": "POSCAR"}


def remote_vasp_recovery_hashes(record: JsonDict) -> JsonDict | None:
    """A remote-only restart can have a local output directory without any inputs."""
    context = record.get("context") or {}
    plan = record.get("preparation_plan") or {}
    receipt = (record.get("operation_results") or {}).get("recover_inputs") or {}
    lineage = record.get("lineage") or {}
    if (
        not plan and context.get("engine") == "vasp" and context.get("backend") == "remote"
        and lineage.get("recovery_mode") == "final_geometry"
        and receipt.get("execution_location") == "remote_target"
        and receipt.get("status") == "prepared" and receipt.get("readback_verified") is True
    ):
        # Use the existing staging path to recheck all four files in place.
        remote = context.get("remote_workdir")
        hashes = (lineage.get("recovery_report") or {}).get("child_sha256") or {}
        identity = record.get("input_identity") or {}
        if (
            not remote or receipt.get("remote_workdir") != remote
            or receipt.get("task_id") != record.get("task_id")
            or set(hashes) != {"INCAR", "KPOINTS", "POSCAR", "POTCAR"}
            or any(not re.fullmatch(r"[a-f0-9]{64}", str(digest))
                   or (identity.get(name) or {}).get("sha256") != digest
                   for name, digest in hashes.items())
        ):
            raise ValueError("recovery_input_identity_mismatch")
        return hashes
    return None


def _restored_context(record: JsonDict) -> JsonDict:
    """Restore an unsubmitted recovery without inheriting its parent's input or script."""
    context: JsonDict = record.get("context", {})
    key = "reviewed_slurm_script_sha256"
    if record.get("job_ids") or record.get("submission_uncertain"):
        return context
    plan = record.get("preparation_plan") or {}
    hashes = remote_vasp_recovery_hashes(record)
    if hashes:
        remote = context["remote_workdir"]
        return {
            **remote_geometry_context(context),
            "remote_input_sources": {name: str(PurePosixPath(remote) / name) for name in hashes},
            "expected_remote_hashes": dict(hashes),
        }
    if key not in context:
        return context
    # Native geometry recovery creates its own plan. Do not disturb a later
    # independent preparation or a submitted task's script identity.
    recovered = (
        (not plan and "recover_inputs" in (record.get("operation_results") or {}))
        or (plan.get("lineage") or {}).get("recovery_mode") == "final_geometry"
    )
    if not recovered:
        return context
    return {name: value for name, value in context.items() if name != key}


def merge_task_context(context: JsonDict, updates: JsonDict) -> JsonDict:
    """Never combine a new lease reference with half of a previous lease."""
    merged = {**context, **updates}
    for supplied, counterpart in (("lease_id", "project_lease_path"), ("project_lease_path", "lease_id")):
        if updates.get(supplied) and updates[supplied] != context.get(supplied) and counterpart not in updates:
            merged.pop(counterpart, None)
    return merged


def vasp_review_spec(record: JsonDict, arguments: JsonDict) -> JsonDict:
    """Patch the last review within this attempt, keeping the original inputs immutable."""
    overrides = arguments.get("scientific_spec", {})
    if not isinstance(overrides, dict):
        raise ValueError("invalid_scientific_spec")
    return {
        **(record.get("context", {}).get("scientific_spec") or {}),
        **(record.get("vasp_assessment_spec") or {}),
        **overrides,
    }


def hydrate_task(
    arguments: JsonDict, *, revise_unsubmitted: bool = False
) -> tuple[JsonDict, JsonDict | None]:
    record = latest_task(arguments)
    references = validate_research_references(arguments, record or {})
    arguments = {**arguments, **{key: value for key, value in references.items() if key != "objective_binding"}}
    if not record:
        return {**arguments, "_project_preparation_plan": None}, None
    context = _restored_context(record)
    saved_plan = record.get("preparation_plan") or {}
    scientific_context = {
        field: saved_plan.get(field, context.get(field))
        for field in ("adsorption_scientific_policy", "adsorption_scientific_review")
    }
    arguments = dict(arguments)
    for field, value in scientific_context.items():
        if value is not None and arguments.get(field) is None:
            arguments[field] = value
    for key in IDENTITY_FIELDS:
        if (
            arguments.get(key) is not None
            and context.get(key) is not None
            and arguments[key] != context[key]
        ):
            if key == "remote_workdir" and revise_unsubmitted:
                directory, _ = task_directory(arguments)
                if (
                    record.get("job_ids") or record.get("submission_uncertain")
                    or (directory / "submit-reservation").exists()
                ):
                    raise ValueError("task_submission_requires_reconciliation")
                continue
            raise ValueError("task_context_conflict:" + key)
    if (
        context.get("expected_remote_hashes") is not None
        and "expected_remote_hashes" in arguments
        and arguments["expected_remote_hashes"] != context["expected_remote_hashes"]
    ):
        raise ValueError("task_context_conflict:expected_remote_hashes")
    if (
        context.get("expected_remote_hashes")
        and "remote_input_sources" in arguments
        and arguments["remote_input_sources"] != context.get("remote_input_sources")
    ):
        raise ValueError("task_context_conflict:remote_input_sources")
    hydrated = {
        **merge_task_context(context, arguments),
        "project_root": str(record.get("project_root") or arguments.get("project_root") or ""),
        "_project_preparation_plan": record.get("preparation_plan"),
        "_project_local_run_id": record.get("local_run_id"),
    }
    if (
        revise_unsubmitted and arguments.get("input_path") and "input_paths" not in arguments
        and context.get("input_path") and context.get("input_paths")
        and not record.get("job_ids") and not record.get("submission_uncertain")
    ):
        # A recovery inventory includes the main file as well as dependencies.
        # Replace only that exact source. A conflicting third file must still fail.
        root = Path(hydrated["project_root"])
        previous_main = root / context["input_path"]
        if root / arguments["input_path"] != previous_main:
            hydrated["input_paths"] = [
                path for path in context["input_paths"] if root / path != previous_main
            ]
    if not arguments.get("job_ids") and not arguments.get("job_id"):
        hydrated["job_ids"] = record.get("job_ids", [])
        if len(hydrated["job_ids"]) == 1:
            hydrated["job_id"] = hydrated["job_ids"][0]
    return hydrated, record


def _submission_request_arguments(arguments: JsonDict) -> JsonDict:
    requested = dict(arguments)
    nested = arguments.get("submit_arguments")
    if isinstance(nested, dict):
        # Match the facade's nested overrides: resources/parameters replace the
        # top-level objects, with only explicit walltime aliases carried over.
        protected = {
            "engine", "project_root", "workdir", "manifest_path", "input_file", "structure_path",
            "campaign_root", "remote_root", "remote_workdir", "local_dir", "backend", "target",
            "task_family", "logical_task_id", "task_id", "request_id", "submission_locator",
            "submission_ref", "expected_remote_hashes", "remote_input_sources",
            "adsorption_scientific_policy", "adsorption_scientific_review",
            "_project_preparation_plan", "project_lease_path", "lease_id", "authorization_ticket",
            "authorization_ticket_path", "execute",
        }
        requested.update({
            key: deepcopy(value) for key, value in nested.items()
            if key not in protected or (
                key not in requested
                and key not in {"project_root", "workdir", "backend", "task_id", "logical_task_id"}
            )
        })
        top_resources, nested_resources = arguments.get("resources"), nested.get("resources")
        if isinstance(top_resources, dict) and isinstance(nested_resources, dict):
            for key in ("walltime", "walltime_seconds", "walltime_minutes", "time_limit_minutes"):
                if key in top_resources and key not in nested_resources:
                    requested["resources"][key] = top_resources[key]
    return requested


def _request_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _mlip_request_fields(arguments: JsonDict) -> JsonDict:
    request = _submission_request_arguments(arguments)
    keys = (*CONTEXT_FIELDS, "structures", "model", "weight_ref", "operation", "steps", "fmax", "task")
    return {key: _request_digest(request[key]) for key in keys if request.get(key) is not None}


def _completed_mlip_batch(result: JsonDict, context: JsonDict) -> bool:
    return bool(
        context.get("engine") == "ml"
        and result.get("mlip_batch_completed") is True
        and result.get("execution_performed") is True
        and result.get("status") in {"ok", "completed"}
        and not (result.get("blockers") or result.get("submission_uncertain"))
        and isinstance(result.get("result_summary"), dict)
        and result["result_summary"].get("manifest_path") == context.get("manifest_path")
    )


def _completed_local_mlip(result: JsonDict, context: JsonDict) -> bool:
    return bool(
        context.get("engine") == "ml" and result.get("source_mode") == "real.local"
        and result.get("execution_performed") is True
        and result.get("execution_completed") is True
        and result.get("status") in {"ok", "completed"}
        and not (result.get("blockers") or result.get("submission_uncertain"))
    )


def bundle_input_path(bundle: Path, name: str, selection: JsonDict | None) -> Path:
    """Map the staged POSCAR back to its original file within the frozen bundle."""
    if name == "POSCAR" and selection is not None:
        original = selection.get("name") if isinstance(selection, dict) else None
        if (not isinstance(original, str) or not original or Path(original).name != original
                or (original not in {"POSCAR", "CONTCAR"} and Path(original).suffix.lower() not in {".vasp", ".poscar"})):
            raise ValueError("vasp_selected_native_structure_required")
        return bundle / original
    return bundle / name


def _submission_prepare_request_identity(arguments: JsonDict, record: JsonDict) -> str | None:
    requested = _submission_request_arguments(arguments)
    source = {
        key: requested[key]
        for key in (
            "input_bundle_arguments", "local_bundle_dir", "preflight_arguments",
            "candidate_source", "reviewed_slurm_script", "structure_path",
        )
        if requested.get(key) is not None
    }
    if not source:
        return None
    project = Path(record["project_root"])
    paths: list[Path] = []
    bundle_arguments = source.get("input_bundle_arguments") or {}
    bundle = source.get("local_bundle_dir") or bundle_arguments.get("workdir") or (
        record.get("preparation_plan") or {}
    ).get("local_bundle_dir") or record.get("prepared_local_bundle_dir")
    if bundle:
        selected = (record.get("preparation_plan") or {}).get("selected_structure")
        paths.extend(bundle_input_path(Path(bundle), name, selected) for name in _input_hashes(record))
    if source.get("structure_path"):
        paths.append(Path(source["structure_path"]))
    for options in (bundle_arguments, source.get("preflight_arguments") or {}):
        for key in ("poscar_path", "potcar_path", "structure_path"):
            if options.get(key):
                paths.append(Path(options[key]))
    files: dict[str, str | None] = {}
    try:
        for path in paths:
            path = path if path.is_absolute() else project / path
            if path.is_symlink():
                return None
            if path.is_file():
                with path.open("rb") as handle:
                    files[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
            else:
                files[str(path)] = None
        encoded = json.dumps({"request": source, "files": files}, sort_keys=True, separators=(",", ":"))
    except (OSError, TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def submission_inputs_match(arguments: JsonDict, measured: object) -> bool:
    """A nested submit override must never displace a caller's explicit input pin."""
    nested = arguments.get("submit_arguments")
    return all(
        matches_input_identity(source["expected_input_identity"], measured)
        for source in (arguments, nested)
        if isinstance(source, dict) and source.get("expected_input_identity") is not None
    )


def _same_submission_request(arguments: JsonDict, record: JsonDict) -> bool:
    """Reuse confirmed jobs only for the persisted input and execution request."""
    context = record.get("context") or {}
    requested = _submission_request_arguments(arguments)
    if any(requested.get(key) is not None for key in (
        "input_bundle_arguments", "local_bundle_dir", "preflight_arguments",
        "candidate_source", "reviewed_slurm_script", "structure_path",
    )):
        identity = _submission_prepare_request_identity(requested, record)
        if not identity or identity != record.get("submission_prepare_request_sha256"):
            return False
    for key in CONTEXT_FIELDS:
        if key in requested and requested[key] is not None and requested[key] != context.get(key):
            return False
    jobs = {str(job) for job in record.get("job_ids") or []}
    if requested.get("job_id") is not None and {str(requested["job_id"])} != jobs:
        return False
    requested_jobs = requested.get("job_ids") or (
        [requested["job_id"]] if requested.get("job_id") else []
    )
    if requested_jobs and {str(job) for job in requested_jobs} != jobs:
        return False
    if not submission_inputs_match(arguments, record.get("input_identity")):
        return False
    if requested.get("input_revision_reason"):
        return False
    workdir = Path(
        record.get("prepared_local_bundle_dir")
        or context.get("workdir") or Path(record["project_root"]) / record["task_id"]
    )
    selected = (record.get("preparation_plan") or {}).get("selected_structure")
    for name, digest in _input_hashes(record).items():
        path = bundle_input_path(workdir, name, selected)
        if path.is_symlink() or (record.get("local_run_id") and not path.is_file()):
            return False
        if path.exists():
            if not path.is_file():
                return False
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    return False
    return True


def project_task_call(handler: Any, *, action_name: str | None = None) -> Any:
    """Compatibility boundary for the shared durable action wrapper."""
    from chem_compute_ops.project_task_tracking import project_task_call as track

    return track(handler, action_name=action_name)


def _record_workbench_projection(arguments: JsonDict, *, action: str, result: JsonDict) -> JsonDict:
    """Compatibility boundary for recovery and legacy projection callers."""
    from chem_compute_ops.project_task_tracking import _record_workbench_projection as record

    return record(arguments, action=action, result=result)





def project_task_tools(executor: Any, *, facade: Any=None) -> Any:
    """Compatibility import for callers that historically used the store module."""
    from chem_compute_ops.project_task_catalog import project_task_tools as catalog

    return catalog(executor, facade=facade)
