"""Durable project-action tracking and projection handoff."""
from __future__ import annotations

import os
import re
import uuid
from functools import wraps
from pathlib import Path
from typing import Any

from chem_compute_core.energy_evidence import endpoint_preserved, energy_evidence_issue
from chem_compute_core.file_output import publish_new_bytes
from chem_compute_core.recovery_receipts import submission_requires_reconciliation
from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.stage_response import build_stage_response

from chem_compute_ops import project_task_store as tasks
from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.project_authorization import AuthorizationTicketRootPolicyError
from chem_compute_ops.task_record_storage import task_record_receipt

SUBMIT_MAY_DISPATCH = "Submission reserved; reconcile before any retry.\n"
SUBMIT_NOT_DISPATCHED = b"PRE_DISPATCH\n"


def _call_arguments(arguments: dict[str, Any], *, action: str) -> Any:
    if arguments.get("task_id") and not arguments.get("project_root"):
        arguments = {**arguments, "project_root": os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or str(Path.cwd())}
    background_monitor_fields = (
        "background_monitor",
        "codex_thread_id",
        "monitor_max_seconds",
        "monitor_poll_seconds",
        "monitor_options",
    )
    background_monitor_options = {
        key: arguments[key] for key in background_monitor_fields if key in arguments
    }
    arguments = {
        key: value
        for key, value in arguments.items()
        if key not in background_monitor_fields and key not in {"_project_preparation_plan", "_retained_gaussian_log"}
    }
    execute = arguments.get("execute") is True and arguments.get("dry_run") is not True
    if action == "submit":
        nested = arguments.get("submit_arguments")
        if isinstance(nested, dict) and nested.get("dry_run") is True:
            execute = False
    if action in {"prepare", "submit", "collect", "analyze"}:
        # Pass the actual decision downstream. An omitted top-level flag
        # must not be filled in from engine arguments after tracking began.
        arguments["execute"] = execute
    return arguments, background_monitor_options, execute


def _early_failure(action: Any, arguments: dict[str, Any], execute: Any, error: Exception) -> JsonDict:
    from chem_compute_core.execution_mode import (
        active_execution_mode,
        configured_execution_mode,
        normalize_execution_mode,
    )

    try:
        mode = (
            active_execution_mode()
            or normalize_execution_mode(
                arguments.get("execution_mode"), default=configured_execution_mode()
            )
        ).value
    except ValueError:
        mode = configured_execution_mode().value
    cause = getattr(error, "__cause__", None)
    details = {
        "exception_type": type(error).__name__,
        "message": tasks._safe_authority_text(str(error)),
    }
    if cause is not None:
        details["cause_type"] = type(cause).__name__
        sqlstate = getattr(cause, "sqlstate", None)
        if isinstance(sqlstate, str) and re.fullmatch(r"[0-9A-Z]{5}", sqlstate):
            details["sqlstate"] = sqlstate
        # Report useful connection diagnostics without copying libpq's
        # arbitrary message, which can contain credentials or DSNs.
        message = str(cause).lower()
        details["reason"] = next(
            (
                label
                for marker, label in (
                    ("authentication", "authentication_failed"),
                    ("connection refused", "connection_refused"),
                    ("timeout", "connection_timeout"),
                    ("timed out", "connection_timeout"),
                    ("ssl", "tls_failure"),
                    ("could not translate host", "host_resolution_failed"),
                )
                if marker in message
            ),
            "unclassified",
        )
    database_error = str(error) == "durable state database connect failed"
    if database_error:
        details.update(
            stage="connect",
            configuration_source="CHEM_COMPUTE_TASK_AUTHORITY_DSN",
        )
    result = {
        "contract_version": "chem.mcp.project-facade.v1",
        "status": "blocked",
        "action": action,
        "project_root": arguments.get("project_root"),
        "task_id": arguments.get("task_id") or arguments.get("task"),
        "engine": str(arguments.get("engine") or "unknown"),
        "backend": arguments.get("backend"),
        "workdir": arguments.get("workdir") or arguments.get("remote_workdir"),
        "execution_mode": mode,
        "run_id": f"run.{mode}.{uuid.uuid4().hex[:16]}",
        "execution_allowed": False,
        "execute_requested": bool(arguments.get("execute") is True),
        "execution_performed": False,
        **({"can_submit": False} if action == "submit" else {}),
        "quality_status": "not_evaluated",
        "scientific_warnings": [],
        "evidence_level": "none",
        "blockers": [str(error)],
        "details": {"task_authority_error": details},
        "next_step": (
            "先恢复持久化状态服务。然后重试当前项目入口。"
            if database_error
            else "根据 task_authority_error 核对任务上下文。然后重试当前项目入口。"
        ),
        "side_effects_executed": False,
        "mutating_side_effects_executed": False,
        "can_promote_to_success": False,
        "source_mode": "preview" if not execute else "mcp.handler",
        "files_written": False,
        "scientific_qualification_passed": False,
        "claim_release_allowed": False,
    }
    if action == "submit" and execute and str(error).startswith("durable state "):
        try:
            directory, _ = tasks.task_directory(arguments)
            reservation = directory / "submit-reservation"
            if reservation.is_file() and not reservation.is_symlink():
                with reservation.open(encoding="utf-8") as stream:
                    receipt = re.fullmatch(r"JOB_ID=(\d+(?:_\d+)?)\n", stream.read(128))
                result.update(
                    status="uncertain", submission_uncertain=True, next_action="reconcile",
                    retry_permitted=False, persistence_status="unknown",
                    scheduler_accepted=True if receipt else None,
                    scheduler_request_sent=True if receipt else None,
                    next_step="恢复任务库连接后按原项目和任务对账。",
                    **({"job_id": receipt[1], "job_ids": [receipt[1]]} if receipt else {}),
                )
        except (OSError, ValueError):
            pass
    return result



def _finish(action: Any, call_arguments: Any, result: dict[str, Any]) -> Any:
    if result.get("recording_error"):
        return {**result, "workbench_projection_error": "task_record_not_committed"}
    if action == "analyze" and call_arguments.get("engine") == "pyscf" and not result.get("task_record_ref"):
        # Never replace a workbench projection with a refused external import.
        return result
    # Project cards are omitted by compact delivery. Surface only the continuation
    # from this receipt, leaving any operation-specific guidance in place.
    card = result.get("task_card")
    if (action in {"prepare", "submit", "status", "collect", "analyze"}
            and isinstance(card, dict) and card.get("next_call")
            and result.get("task_record_ref") and not result.get("blockers")
            and (not result.get("next_action") or result["next_action"] == card.get("next_action"))
            and (result.get("background_monitor_recording") or {}).get("reason") != "task_context_changed_after_submit"):
        result.setdefault("next_call", card["next_call"])
    # A proposal (including a failed preflight) is not a task observation.
    # Keep real status and monitor reads visible even when they have no side effects.
    # Legacy read-only analyzers can return a real series without executing a job.
    read_result = (
        action == "analyze" and result.get("status") in {"ok", "analyzed"}
        and bool(result.get("analysis_result"))
    )
    if (result.get("source_mode") == "preview" or result.get("status") == "planned"
            or call_arguments.get("dry_run") is True
            or (action in {"prepare", "submit", "recover", "collect", "analyze", "assess", "cancel"}
                and call_arguments.get("execute") is not True and not read_result)):
        return result
    return _record_workbench_projection(
        call_arguments,
        action=action,
        result=result,
    )



def _blocked_projection(action: Any, call_arguments: Any, result: dict[str, Any], *, execution_mode: Any=None) -> Any:
    """Keep durable-wrapper short-circuits within the public facade contract."""
    mode_value = execution_mode
    if hasattr(mode_value, "value"):
        execution_mode = mode_value.value
    else:
        execution_mode = str(call_arguments.get("execution_mode") or "assist")
    project_root = call_arguments.get("project_root")
    task_id = call_arguments.get("task_id") or call_arguments.get("task")
    backend = call_arguments.get("backend")
    workdir = call_arguments.get("workdir") or call_arguments.get("remote_workdir")
    blockers = result.get("blockers")
    if not isinstance(blockers, list):
        blockers = ["project_operation_blocked"]
    preview = call_arguments.get("execute") is not True or call_arguments.get("dry_run") is True
    return {
        "contract_version": "chem.mcp.project-facade.v1",
        "status": result.get("status", "blocked"),
        "action": action,
        "project_root": project_root,
        "task_id": task_id,
        "engine": str(call_arguments.get("engine") or "unknown"),
        "backend": backend,
        "workdir": workdir,
        "execution_mode": execution_mode,
        "run_id": f"run.{execution_mode}.blocked.{uuid.uuid4().hex[:16]}",
        "execution_allowed": False,
        "execute_requested": call_arguments.get("execute") is True,
        "execution_performed": False,
        **({"source_mode": "preview"} if preview else {}),
        **({"can_submit": False} if action == "submit" else {}),
        **({"submit_executed": False} if action == "submit" and result.get("execution_performed", False) is False else {}),
        "files_written": False,
        "quality_status": "not_evaluated",
        "scientific_warnings": [],
        "evidence_level": "none",
        "blockers": [str(value) for value in blockers],
        "next_step": (
            "沿用已确认的作业编号，等待监控事件或按需查看状态。"  # noqa: RUF001
            if result.get("status") == "already_running"
            else "提交结果尚未确认，先对账，不要重复提交。"  # noqa: RUF001
            if result.get("next_action") == "reconcile"
            else "沿用已有运行记录。按 next_action 继续。"
            if result.get("submission_reused")
            else "先处理阻塞原因, 再重复当前项目入口。"
        ),
        "details": {
            "task_card": result.get("task_card"),
            "job_ids": result.get("job_ids") or [],
        },
        "side_effects_executed": False,
        "mutating_side_effects_executed": False,
        "can_promote_to_success": False,
        **{
            key: value
            for key, value in result.items()
            if key not in {"status", "blockers"}
        },
    }



def _reuse_submission(action: Any, arguments: dict[str, Any], hydrated: Any, record: Any, *, execute: Any, mode: Any) -> Any:
    # Preview the same dispatch decision as execution, before rebuilding a
    # script or contacting an engine. A read-only input check remains available.
    if action != "submit" and not (action == "prepare" and execute):
        return None
    if not record:
        return None
    context = record.get("context") or {}
    if context.get("aimd_run_id") or context.get("openmm_seeds"):
        return _finish(action, hydrated, _blocked_projection(action, hydrated, {
            "status": "blocked", "blockers": [
                "aimd_run_managed_by_native_runner" if context.get("aimd_run_id") else "openmm_run_managed_by_native_runner"
            ],
            "retry_permitted": False, "next_action": "monitor",
        }, execution_mode=mode))
    if record.get("local_run_id"):
        card = tasks.task_recovery_card(record)
        same = action == "submit" and tasks._same_submission_request(arguments, record)
        uncertain = record.get("submission_uncertain") is True
        return _finish(action, hydrated, _blocked_projection(action, hydrated, {
            "status": "uncertain" if uncertain else record["local_process_status"] if same else "blocked",
            "blockers": ["task_submission_requires_reconciliation"] if uncertain else (
                [] if same else ["local_run_already_bound"]
            ),
            "local_run_id": record["local_run_id"],
            "submission_reused": same and not uncertain,
            "retry_permitted": False,
            "next_action": "reconcile" if uncertain else card["next_action"] if same else "new_task",
            "task_card": card,
        }, execution_mode=mode))
    if record.get("mlip_batch") and not record.get("submission_uncertain"):
        batch = record["mlip_batch"]
        supplied = tasks._mlip_request_fields(arguments)
        same_request = (
            action == "submit" and tasks._same_submission_request(arguments, record)
            and all(batch["request_fields"].get(key) == value for key, value in supplied.items())
        )
        card = tasks.task_recovery_card(record)
        return _finish(action, hydrated, _blocked_projection(action, hydrated, {
            "status": card["stage"] if same_request else "blocked",
            "blockers": [] if same_request else ["completed_mlip_batch_request_changed"],
            "submission_reused": same_request,
            "retry_permitted": False,
            "next_action": card["next_action"] if same_request else "new_task",
            "task_card": card,
            **({"result_summary": batch["result_summary"]} if same_request else {}),
            "calculation_id": tasks._calculation_id(record),
        }, execution_mode=mode))
    if record.get("job_ids") or record.get("submission_uncertain"):
        if (
            action == "submit"
            and record.get("job_ids")
            and not record.get("submission_uncertain")
            and tasks._same_submission_request(arguments, record)
        ):
            jobs = [str(job) for job in record["job_ids"]]
            card = tasks.task_recovery_card(record)
            reused_status = (
                card["stage"] if record.get("scheduler_terminal_confirmed") else "already_running"
            )
            return _finish(action,
                hydrated,
                _blocked_projection(action,
                    hydrated,
                    {
                        "status": reused_status,
                        "job_id": jobs[0],
                        "job_ids": jobs,
                        "blockers": [],
                        "submission_reused": True,
                        "submission_uncertain": False,
                        "scheduler_terminal_confirmed": record.get("scheduler_terminal_confirmed", False),
                        "retry_permitted": False,
                        "task_card": card,
                        "input_identity": tasks._safe_input_identity(record),
                        "calculation_id": tasks._calculation_id(record),
                        "background_monitor": record.get("background_monitor"),
                        "next_action": card["next_action"],
                    },
                    execution_mode=mode,
                ),
            )
        card = tasks.task_recovery_card(record)
        if card.get("next_action") != "reconcile":
            card.pop("next_call", None)
        return _finish(action,
            hydrated,
            _blocked_projection(action,
                hydrated,
                {
                    "status": "uncertain" if record.get("submission_uncertain") else "blocked",
                    "blockers": ["task_submission_requires_reconciliation"],
                    "job_ids": record.get("job_ids", []),
                    "retry_permitted": False,
                    "next_action": "reconcile",
                    "submission_uncertain": bool(record.get("submission_uncertain")),
                    "task_card": {**card, "next_action": "reconcile"},
                },
                execution_mode=mode,
            ),
        )
    return None


def _reservation_conflict(hydrated: JsonDict, mode: Any) -> JsonDict:
    return _finish("submit", hydrated, _blocked_projection("submit", hydrated, {
        "status": "uncertain",
        "blockers": ["task_submission_requires_reconciliation"],
        "retry_permitted": False,
        "next_action": "reconcile",
        "submission_uncertain": True,
    }, execution_mode=mode))


def _reserve_submission(hydrated: Any, record: Any, mode: Any) -> Any:
    from chem_compute_ops.project_layout import replace_text

    action = "submit"
    arguments = hydrated
    execute = True
    directory, _project = tasks.task_directory(hydrated)
    directory.mkdir(parents=True, exist_ok=True)
    reservation = directory / "submit-reservation"
    try:
        with project_file_lock(reservation):
            publish_new_bytes(reservation, SUBMIT_NOT_DISPATCHED)
            try:
                tasks.save_task_event(
                    hydrated,
                    action="submit_intent",
                    result={"status": "started", "submission_uncertain": True},
                    expected_record=record or {},
                )
            except (ValueError, OSError) as exc:
                # The scheduler dispatch boundary is after the durable intent.
                reservation.unlink(missing_ok=True)
                return _finish(action, hydrated, _early_failure(action, arguments, execute, exc))
            replace_text(reservation, SUBMIT_MAY_DISPATCH)
    except FileExistsError:
        return _reservation_conflict(hydrated, mode)
    except (OSError, ValueError) as exc:
        return _finish(action, hydrated, _early_failure(action, arguments, execute, exc))
    return reservation


def release_undispatched_submission(
    arguments: JsonDict, reservation: Path,
) -> JsonDict | None:
    if reservation.is_symlink() or not reservation.is_file():
        return None
    # The dispatch owner holds this lock from publication to the transition
    # that precedes the scheduler call. Its process may die on either side.
    try:
        with project_file_lock(reservation, blocking=False):
            if reservation.is_symlink() or not reservation.is_file():
                return None
            with reservation.open("rb") as stream:
                if stream.read(len(SUBMIT_NOT_DISPATCHED) + 1) != SUBMIT_NOT_DISPATCHED:
                    return None
            record = tasks.latest_task(arguments)
            if record and record.get("job_ids"):
                return None
            if record and record.get("submission_uncertain"):
                if record.get("action") != "submit_intent":
                    return None
                tasks.save_task_event(
                    arguments, action="reconcile", expected_event_id=record["event_id"],
                    result={"status": "submission_not_dispatched", "submission_uncertain": False},
                )
            reservation.unlink()
    except BlockingIOError:
        return None
    return {"status": "submission_not_dispatched", "job_ids": [], "scheduler_request_sent": False,
            "submission_uncertain": False, "retry_permitted": True, "persistence_status": "saved"}


def _project_endpoint_eligible(result: JsonDict, record: JsonDict) -> bool:
    """Require the same prepared input, collected endpoint and output energy."""
    endpoint = result.get("endpoint_structure") or {}
    identity = result.get("endpoint_identity") or {}
    summary = result.get("summary") or {}
    stage = result.get("stage")
    inputs = record.get("input_identity") or {}
    outputs = record.get("output_identity") or {}
    original = inputs.get("POSCAR", {}).get("sha256")
    name = "CONTCAR" if stage == "relax" else "POSCAR"
    files = outputs if stage == "relax" else inputs
    return bool(
        stage in {"relax", "static"} and result.get("status") == "accepted"
        and energy_evidence_issue(result) is None
        and isinstance(identity, dict) and endpoint_preserved(identity, require_complete=False)
        and isinstance(endpoint, dict)
        and result.get("scientific_qualification_passed") is True and not result.get("simulation_only")
        and result.get("source_mode") in {None, "real.local", "real.remote"}
        and summary.get("completed") is True and summary.get("source_sha256")
        and summary["source_sha256"] == outputs.get("OUTCAR", {}).get("sha256")
        and result.get("original_species_metric_eligible") is True and result.get("retain_original_label") is True
        and result.get("original_species_status") == "declared_checks_passed"
        and original and (stage != "relax" or identity.get("reference_sha256") == original)
        and endpoint.get("matches_output_frame") is True and endpoint.get("name") == name
        and endpoint.get("sha256") and identity.get("source_poscar_sha256") == endpoint["sha256"]
        and endpoint["sha256"] == files.get(name, {}).get("sha256")
    )


def _project_retained_assessment(result: JsonDict, saved: JsonDict) -> None:
    """Project the local check of pinned files, without implying a new scheduler run."""
    result["project_original_species_metric_eligible"] = False
    assessment = tasks._assessment_summary(saved)
    summary = result.get("summary") or {}
    digest = summary.get("source_sha256")
    if (
        not assessment
        or assessment != saved.get("assessment")
        or result.get("status") != "accepted"
        or result.get("blockers")
        or result.get("simulation_only")
        or result.get("source_mode") not in {None, "real.local", "real.remote"}
        or summary.get("completed") is not True
        or not digest
        or digest != assessment["output_identity"].get("OUTCAR", {}).get("sha256")
    ):
        return
    result["project_original_species_metric_eligible"] = _project_endpoint_eligible(result, assessment)
    result["stage_response"] = build_stage_response(
        stage=result.get("stage"),
        source_mode="real.local",
        backend="local.file",
        execution_requested=True,
        execution_performed=True,
        execution_completed=True,
        output_collected=True,
        output_parsed=True,
        integrity_passed=True,
        scientific_qualification_passed=True,
        evidence_recorded=True,
        qualification_ceiling=assessment["qualification_ceiling"],
        output_hash=digest,
    )


def _commit_execution_result(action: Any, hydrated: Any, result: dict[str, Any], record: Any, reservation: Any, retained_pin: Any) -> Any:
    if action == "analyze" and hydrated.get("engine") == "pyscf" and result.get("status") != "ok":
        # An unbound external log is not a failed job or a task reservation.
        return result
    if action == "assess" and "original_species_metric_eligible" in result:
        result["project_original_species_metric_eligible"] = False
    if action == "submit" and (
        tasks._completed_mlip_batch(result, tasks._submission_request_arguments(hydrated))
        or tasks._completed_local_mlip(result, tasks._submission_request_arguments(hydrated))
    ):
        result["status"] = "completed"
    outcome = dict(result)
    if retained_pin is not None:
        outcome["_retained_vasp_collection_pin"] = retained_pin
        if action == "assess" and record and retained_pin.get("calculation_id") == record.get("calculation_id"):
            # Save the same qualification in the pinned event. The public result
            # stays false until that exact event is read back successfully.
            outcome["project_original_species_metric_eligible"] = _project_endpoint_eligible(result, record)
    if (
        action == "analyze" or "intermediate_observation_status" in result
    ) and not result.get("output_identity"):
        # This attempt did not bind parsed bytes; do not label it with a
        # prior successful parser's identity, even within the same run.
        outcome.update(output_identity={}, output_origin=None, parser_contract=None)
    if action == "submit":
        submission = (result.get("details") or {}).get("submission") or {}
        persistence = "saved"
        if hydrated.get("backend") != "local":
            # Saving the task event does not repair a failed engine or lease receipt.
            for layer in (result, submission):
                audit = layer.get("execution_record")
                if (layer.get("recording_error") or layer.get("persistence_status") == "failed"
                        or (audit and (not isinstance(audit, dict) or audit.get("status") != "ok"))):
                    persistence = "failed"
                    break
                if layer.get("persistence_status") == "unknown":
                    persistence = "unknown"
        if submission.get("input_identity"):
            outcome["input_identity"] = submission["input_identity"]
        outcome["submission_uncertain"] = bool(
            result.get("submission_uncertain")
            or result.get("status") == "uncertain"
            or (result.get("job_id") and persistence != "saved")
            or (submission.get("submission_attempted") and not result.get("job_id"))
        )
        # Match batch triage *before* deciding whether a blocked reply can
        # release its reservation. The outer projection may lack the nested
        # submission_attempted flag even when the scheduler receipt was lost.
        if hydrated.get("backend") != "local" and any(
            submission_requires_reconciliation(layer, str(layer.get("status") or "").strip().lower())
            or (
                not (result.get("job_id") or result.get("job_ids"))
                and layer.get("scheduler_submit_outcome_known") is not True
                and (layer.get("scheduler_submit_attempted") is True or layer.get("scheduler_request_sent") is True)
            )
            for layer in (result, submission)
        ):
            outcome["submission_uncertain"] = result["submission_uncertain"] = True
        if outcome["submission_uncertain"] and not result.get("job_id"):
            result["scheduler_accepted"] = None
            outcome["scheduler_accepted"] = None
        rejected_before_dispatch = (
            not result.get("job_id")
            and not outcome["submission_uncertain"]
            and str(result.get("status", "")).lower() in {"block", "blocked", "denied"}
        )
        if reservation and hydrated.get("backend") != "local" and re.fullmatch(
            r"\d+(?:_\d+)?", str(result.get("job_id"))
        ):
            # The receipt can outlive both the queue entry and the remote submit lock.
            from chem_compute_ops.project_layout import replace_text

            try:
                replace_text(reservation, f"JOB_ID={result['job_id']}\n")
            except OSError:
                result.setdefault("warnings", []).append("submit_recovery_receipt_not_saved")
    try:
        reference = tasks.save_task_event(
            hydrated,
            action=action,
            result=outcome,
            expected_record=(record or {})
            if action in {"prepare", "status", "monitor", "collect", "analyze", "assess"}
            else None,
        )
        result.update(task_record_receipt(reference))
        saved = tasks.read_task_record(reference, hydrated)
        if action == "collect" and saved.get("status") == "blocked" and result.get("status") != "blocked":
            result.update(
                status="blocked", blockers=list(saved.get("blockers") or outcome.get("blockers") or []),
                execution_allowed=False, output_parsed=False, can_promote_to_success=False,
                next_step="回收记录与当前输出版本不符。核对文件路径、大小和摘要后重新分析。",
            )
        result["task_id"] = saved["task_id"]
        result["calculation_id"] = tasks._calculation_id(saved)
        if action != "prepare" or not result.get("input_identity"):
            result["input_identity"] = tasks._safe_input_identity(saved)
        result["task_card"] = tasks.task_recovery_card(saved)
        for key in (
            "output_identity",
            "output_origin",
            "parser_contract",
            "analysis_id",
            "assessment",
            "analysis_input_identity",
            "parser_parameters",
            "scientific_qualification_passed",
            "publication_ready",
        ):
            result[key] = saved.get(key)
        result["event_id"] = saved.get("event_id")
        result["task_event_recorded_at_ns"] = saved["recorded_at_ns"]
        if action == "assess" and retained_pin is not None:
            _project_retained_assessment(result, saved)
        if (
            action == "submit" and not saved.get("submission_uncertain")
            and (
                rejected_before_dispatch or saved.get("mlip_batch")
                or saved.get("local_run_id")
                or tasks._completed_local_mlip(result, tasks._submission_request_arguments(hydrated))
            )
        ):
            reservation.unlink(missing_ok=True)
    except Exception as exc:
        if action != "submit" and not isinstance(exc, (ValueError, OSError)):
            raise
        result["recording_error"] = str(exc) if isinstance(exc, (ValueError, OSError)) else type(exc).__name__
        result["retry_permitted"] = False
        if action == "monitor" and (hydrated.get("aimd_run_id") or hydrated.get("openmm_seeds")):
            result.update(persistence_status="failed", next_action="monitor")
            result.pop("recovery", None)
        if retained_pin is not None:
            if action == "assess":
                result.update(scientific_qualification_passed=False, qualification_ceiling="not_qualified")
            result.update(
                status="blocked",
                execution_allowed=False,
                output_identity={},
                output_origin=None,
                parser_contract=None,
                analysis_id=None,
            )
            result["blockers"] = [*(result.get("blockers") or []), str(exc)]
    if action == "submit" and hydrated.get("backend") != "local":
        result["persistence_status"] = "failed" if result.get("recording_error") else persistence
        sent = result.get("scheduler_request_sent") is True or submission.get("scheduler_request_sent") is True
        result["scheduler_request_sent"] = True if result.get("job_id") or sent else (
            None if outcome["submission_uncertain"] else False
        )
        if result["persistence_status"] != "saved" or outcome["submission_uncertain"]:
            result.update(next_action="reconcile", retry_permitted=False)
    if result.get("local_run_id") and action in {"submit", "status", "monitor", "collect"}:
        if result.get("recording_error"):
            result.update(status="uncertain", persistence_status="failed",
                          submission_uncertain=True, next_action="reconcile", retry_permitted=False)
        else:
            result["persistence_status"] = "saved"
    return result


def _register_monitor_result(action: Any, hydrated: Any, result: dict[str, Any], background_monitor_options: Any) -> Any:
    if result.get("local_run_id"):
        return result
    if action == "submit" and (result.get("task_record_ref") or result.get("task_record_path")) and not result.get(
        "recording_error"
    ):
        monitor_arguments = {
            **tasks._submission_request_arguments(hydrated),
            **background_monitor_options,
            **{key: result[key] for key in ("task_record_ref", "task_record_path") if key in result},
        }
        try:
            native_plan = hydrated.get("_project_preparation_plan") or {}
            if native_plan.get("engine_adapter_version") and background_monitor_options.get("background_monitor") is not True:
                monitored = tasks._no_monitor(monitor_arguments, result)
            else:
                monitored = tasks.task_integrations().register_monitor(monitor_arguments, result)
            if isinstance(monitored, dict):
                if "background_monitor" in monitored:
                    result = monitored
                else:
                    result["background_monitor"] = monitored
            monitor_state = result.get("background_monitor")
            monitor_status = (
                monitor_state.get("status") if isinstance(monitor_state, dict) else None
            )
            monitor_started = result.get("submit_executed") is True or result.get(
                "submission_performed"
            ) is True
            if (
                monitor_started
                and monitor_status
                in {
                    "registered",
                    "started",
                    "already_registered",
                    "failed",
                    "skipped",
                }
                and (
                    monitor_status in {"failed", "skipped"}
                    or (isinstance(monitor_state, dict) and monitor_state.get("monitor_id"))
                )
            ):
                record_field = "task_record_ref" if result.get("task_record_ref") else "task_record_path"
                submission_record_path = str(result[record_field])
                current = tasks.latest_task(hydrated)
                submitted_jobs = result.get("job_ids") or (
                    [str(result["job_id"])] if result.get("job_id") else []
                )
                if (
                    current is None
                    or current.get("calculation_id") != result.get("calculation_id")
                    or {str(value) for value in current.get("job_ids") or []}
                    != {str(value) for value in submitted_jobs}
                ):
                    result["background_monitor_recording"] = {
                        "status": "skipped",
                        "reason": "task_context_changed_after_submit",
                    }
                else:
                    monitor_event_result = {
                        "status": current.get("status", result.get("status")),
                        "job_ids": current.get("job_ids") or submitted_jobs,
                        "scheduler_terminal_confirmed": current.get(
                            "scheduler_terminal_confirmed", False
                        ),
                        "submission_uncertain": current.get("submission_uncertain", False),
                        "input_identity": current.get("input_identity") or {},
                        "background_monitor": monitor_state,
                    }
                    try:
                        result["submission_" + record_field] = submission_record_path
                        result[record_field] = tasks.save_task_event(
                            monitor_arguments,
                            action=(
                                "monitor_registered"
                                if monitor_status
                                in {"registered", "started", "already_registered"}
                                else "monitor_registration_" + str(monitor_status)
                            ),
                            result=monitor_event_result,
                            expected_record=current,
                            expected_event_id=current.get("event_id"),
                        )
                        result["background_monitor_recording"] = {"status": "saved"}
                    except (ValueError, OSError) as exc:
                        result[record_field] = submission_record_path
                        result["background_monitor_recording"] = {
                            "status": "failed",
                            "reason": str(exc),
                        }
        except Exception as exc:
            result["background_monitor"] = {
                "status": "failed",
                "reason": f"registration_error:{type(exc).__name__}",
            }
    return result


def project_task_call(handler: Any, *, action_name: str | None = None) -> Any:
    @wraps(handler)
    def tracked(arguments: dict[str, Any]) -> Any:
        action = action_name or handler.__name__.rsplit("_", 1)[-1]
        arguments, background_monitor_options, execute = _call_arguments(arguments, action=action)
        if action == "prepare" and (not arguments.get("project_root") or not arguments.get("task_id")):
            return handler(arguments)
        try:
            from chem_compute_core.execution_mode import (
                ExecutionMode,
                active_execution_mode,
                configured_execution_mode,
                normalize_execution_mode,
            )

            mode = active_execution_mode() or normalize_execution_mode(
                arguments.get("execution_mode"), default=configured_execution_mode()
            )
            # Self-contained input checks can run offline. A submission can
            # be bound in the authority even without a local event directory.
            offline_preview = (
                action == "prepare"
                and not execute
                and mode is not ExecutionMode.CONTROLLED
                and tasks._task_authority_dsn()
                and not arguments.get("reviewed_slurm_script")
                and not arguments.get("reviewed_slurm_script_sha256")
                and not (arguments.get("task_id") and tasks.task_directory(arguments)[0].is_dir())
            )
            if offline_preview:
                hydrated, record = dict(arguments), None
            elif action == "prepare" and tasks._safe_authority_text(arguments.get("input_revision_reason")):
                hydrated, record = tasks.hydrate_task(arguments, revise_unsubmitted=True)
            else:
                hydrated, record = tasks.hydrate_task(arguments)
            if action == "analyze" and hydrated.get("engine") == "pyscf" and record:
                return _blocked_projection(action, hydrated, {
                    "status": "blocked", "blockers": ["task_record_already_exists"],
                    "next_step": "该任务已登记。请先用 chem_compute_project_tasks 查看原记录, 不要重复导入。",
                }, execution_mode=mode)
            # A project-relative log is an explicit local selection. Never
            # replace it with a later download if this task was requeued.
            if (action == "analyze" and not arguments.get("parse") and arguments.get("log_path")
                    and hydrated.get("engine") == "gaussian" and hydrated.get("backend") == "remote"
                    and not Path(arguments["log_path"]).is_absolute()):
                collection = tasks._retained_gaussian_log(record or {})
                if (not collection or arguments.get("gaussian_log_name") not in (None, collection["artifacts"][0]["name"])
                        or Path(hydrated["project_root"]) / arguments["log_path"]
                        != Path(collection["artifacts"][0]["local_path"])):
                    raise ValueError("collected_gaussian_log_binding_mismatch")
                hydrated["_retained_gaussian_log"] = collection
            if action == "assess" and record and hydrated.get("engine") == "vasp":
                hydrated["scientific_spec"] = tasks.vasp_review_spec(record, arguments)
        except AuthorizationTicketRootPolicyError as exc:
            if exc.code == "evidence_root_not_configured":
                return _finish(action, arguments, handler(arguments))
            return _finish(action, arguments, {"status": "blocked", "blockers": [exc.code]})
        except (ValueError, OSError) as exc:
            return _finish(action, arguments, _early_failure(action, arguments, execute, exc))
        if hydrated.get("backend") == "local" and action in {"analyze", "collect"}:
            hydrated.pop("remote_workdir", None)
        try:
            # A batch may still hold a collect call issued before a restart
            # mismatch was recorded. Never attach another allocation's files.
            # collect(parse=True) is tracked as analyze; local reads are not.
            collecting = action == "collect" or (action == "analyze" and arguments.get("parse") is True)
            if (execute and collecting and record and hydrated.get("backend") == "remote"
                    and (rejection := tasks.scheduler_identity_rejection(record))):
                return _blocked_projection(action, hydrated, {
                    "blockers": [rejection], "next_action": "reconcile", "retry_permitted": False,
                    "job_ids": record["job_ids"],
                    "next_step": "调度记录与已登记的作业轮次冲突。请先用 chem_compute_project_reconcile 对账。",
                }, execution_mode=mode)
            if (collecting and "expected_allocation_sha256" in arguments
                    and (not record or arguments["expected_allocation_sha256"] != tasks.collection_allocation_digest(record))):
                return _blocked_projection(action, hydrated, {
                    "blockers": ["collection_allocation_changed"], "next_action": "refresh_task",
                    "retry_permitted": False, "job_ids": (record or {}).get("job_ids"),
                    "next_step": "回收请求不再匹配当前作业轮次。请用 chem_compute_project_tasks 重新读取 next_call。",
                }, execution_mode=mode)
            if action == "submit" and "expected_check_id" in arguments:
                # A resource-only recheck keeps the input hashes and calculation
                # ID. Pin the complete plan before reuse or dispatch. The locked
                # submit_intent write below separately compares this exact event.
                expected = arguments["expected_check_id"]
                plan = (record or {}).get("preparation_plan") or {}
                if not isinstance(expected, str) or not expected or expected != plan.get("check_id"):
                    return _blocked_projection(action, hydrated, {
                        "blockers": ["checked_version_changed"], "next_action": "check",
                    }, execution_mode=mode)
                hydrated.pop("expected_check_id", None)
            reused = _reuse_submission(action, arguments, hydrated, record, execute=execute, mode=mode)
            if reused is not None:
                return reused
            if action == "submit" and not execute and tasks.submission_reserved(hydrated):
                return _reservation_conflict(hydrated, mode)
            # Recheck after historical reuse, before binding any new workdir or intent.
            # A user deferral does not disable diagnostics or retire existing jobs.
            if hydrated.get("objective_ref") and (action == "submit" or (action == "prepare" and execute)):
                state = tasks.research_branch_state(hydrated)
                if state["status"] == "deferred":
                    if action == "submit" and tasks.submission_reserved(hydrated):
                        return _reservation_conflict(hydrated, mode)
                    return _blocked_projection(action, hydrated, {
                        "blockers": ["research_plan_branch_deferred"],
                        "objective_ref": hydrated["objective_ref"], "branch_ref": hydrated["branch_ref"],
                        "research_question_ref": hydrated["research_question_ref"],
                        "retry_permitted": False,
                        "next_step": "此分支已暂缓。用 chem_compute_research_list_plans 核对原因和证据。"
                                     "用户明确恢复后才用 chem_compute_research_orchestrate "
                                     "(objective_update_only=true, execute=false) 将该分支状态更新为 pending。",
                    }, execution_mode=mode)
            if (action == "submit" and record and record.get("input_identity")
                    and not tasks.submission_inputs_match(arguments, record["input_identity"])):
                return _blocked_projection(action, hydrated, {
                    "blockers": ["expected_input_identity_mismatch"], "next_action": "check",
                }, execution_mode=mode)
        except (OSError, ValueError) as exc:
            return _finish(action, hydrated, _early_failure(action, arguments, execute, exc))
        if hydrated.get("project_root") and hydrated.get("task_id") and action in {"prepare", "submit"}:
            try:
                from chem_compute_ops.project_layout import RegisteredRunRoot, bind_project_paths

                if not (record and record.get("job_ids") and not execute):
                    hydrated = bind_project_paths(
                        hydrated, action=action, record=record, persist=execute,
                        read_authority=not offline_preview,
                    )
            except RegisteredRunRoot as exc:
                # Never publish a failed operation into the misidentified root.
                return _blocked_projection(action, hydrated, {
                    "blockers": [str(exc)],
                    "next_step": "所选目录是已登记的计算运行目录。请使用原项目根目录和项目相对输入路径。",
                    "suggested_arguments": {"project_root": exc.project, **exc.input_hint},
                }, execution_mode=mode)
            except (ValueError, OSError) as exc:
                return _finish(action, hydrated, _early_failure(action, arguments, execute, exc))
        reservation = None
        if action == "submit" and execute:
            reservation = _reserve_submission(hydrated, record, mode)
            if isinstance(reservation, dict):
                return reservation
        try:
            result = handler(hydrated)
        except (TimeoutError, ConnectionError) as exc:
            if not (execute and action == "submit" and hydrated.get("backend") != "local"):
                raise
            result = _blocked_projection(action, hydrated, {
                "status": "uncertain", "submission_uncertain": True,
                "blockers": ["submission_connection_interrupted"], "exception_type": type(exc).__name__,
                "execution_performed": None, "side_effects_executed": None,
                "mutating_side_effects_executed": None,
                "next_action": "reconcile", "retry_permitted": False,
            }, execution_mode=mode)
        except Exception:
            _finish(action,
                hydrated,
                {"status": "blocked", "blockers": ["project_operation_interrupted"]},
            )
            raise
        # Only our exact committed event may supply the calculation binding.
        # Engine output or a later concurrent latest-task record is not that event.
        result.pop("calculation_id", None)
        retained_pin = result.pop("_retained_vasp_collection_pin", None)
        skip_monitor_record = action == "monitor" and result.pop("_skip_monitor_record", False)
        if execute and not skip_monitor_record:
            result = _commit_execution_result(action, hydrated, result, record, reservation, retained_pin)
            result = _register_monitor_result(action, hydrated, result, background_monitor_options)
        if record:
            result["context_restored"] = True
        if execute and result.get("task_record_ref"):
            try:
                from chem_compute_ops.project_layout import update_overview

                update_overview(hydrated)
            except (ValueError, OSError) as exc:
                result["overview_update_error"] = type(exc).__name__ + ":" + str(exc)
        return _finish(action, hydrated, result)

    return tracked



def _record_workbench_projection(arguments: JsonDict, *, action: str, result: JsonDict) -> JsonDict:
    from chem_compute_ops.project_task_store import read_task_authority

    output = dict(result)
    project_root = arguments.get("project_root")
    task_id = arguments.get("task_id") or arguments.get("task")
    engine = arguments.get("engine")
    if (
        not isinstance(project_root, str) or not project_root.strip()
        or not isinstance(task_id, str) or not task_id.strip()
        or not isinstance(engine, str) or not engine.strip()
    ):
        return output
    try:
        from chem_compute_ops.workbench_projection import record_project_operation_result

        projection_result = dict(output)
        if type(output.get("task_event_recorded_at_ns")) is int:
            authority = read_task_authority(arguments)
            latest = authority["payload"] if authority else {}
            if latest.get("event_recorded_at_ns", 0) > output["task_event_recorded_at_ns"]:
                projection_result.update(
                    current_calculation_id=latest.get("calculation_id"),
                    current_event_recorded_at_ns=latest["event_recorded_at_ns"],
                    current_status=latest.get("status"),
                )
        record_project_operation_result(
            project_root=project_root,
            task_id=task_id,
            engine=engine,
            action=action,
            result=projection_result,
        )
    except Exception as exc:
        error = str(exc)
        output["workbench_projection_error"] = (
            error if re.fullmatch(r"[a-z0-9_]+", error) else "projection_write_failed"
        )
    else:
        output["workbench_projection_updated"] = True
    return output

