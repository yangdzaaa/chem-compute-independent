"""Real-run submission adaptation without promoting execution to science."""
from __future__ import annotations

from pathlib import Path

from chem_compute_ops.remote_observation import submission_acknowledged
from chem_mcp_shared import JsonDict
from mcp_lifecycle_preflight import real_run_submit_target
from mcp_lifecycle_values import (
    lifecycle_boundary_fields,
    lifecycle_planned_response,
    lifecycle_required_fields_missing,
    lifecycle_target_result_is_blocking,
    lifecycle_target_tool,
)
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import submission_job_id
from mcp_project_context import normalize_engine_name as normalize_engine_name
from mcp_remote_admission import validate_remote_authorization as validate_remote_authorization
from mcp_router_call import lifecycle_delegate_tool
from servers.authorization import validate_project_lease_scope


def chem_compute_real_run_submit(arguments: JsonDict) -> JsonDict:
    engine = normalize_engine_name(arguments.get("engine"))
    if engine not in {"vasp", "gaussian"}:
        return lifecycle_planned_response(
            engine=engine,
            action="submit",
            target_tool={},
            status="BLOCK",
            extra={"blockers": ["unsupported_engine"], "supported_engines": ["vasp", "gaussian"]},
        )
    server, tool, target_args = real_run_submit_target(engine, arguments)
    target_tool = lifecycle_target_tool(server, tool, target_args)
    internal_ticket: JsonDict | None = None
    project_authorization: JsonDict | None = None
    if (
        engine == "gaussian"
        and str(arguments.get("backend") or "remote").lower() != "local"
        and arguments.get("execute") is True
        and not optional_string(target_args.get("authorization_ticket_path"))
        and optional_string(arguments.get("project_root"))
    ):
        submit_remote_paths = [
            str(value)
            for value in [
                target_args.get("remote_workdir"),
                target_args.get("workdir"),
                target_args.get("submission_locator"),
            ]
            if optional_string(value)
        ]
        project_authorization = validate_project_lease_scope(
            {**arguments, "project_root": arguments.get("project_root")},
            target=optional_string(arguments.get("target")),
            engine="gaussian",
            operation="submit",
            remote_paths=submit_remote_paths,
            resources=dict(arguments.get("resources") or {}),
        )
        if project_authorization.get("status") != "authorized":
            return lifecycle_planned_response(
                engine=engine,
                action="submit",
                target_tool=target_tool,
                status="BLOCK",
                extra={
                    "blockers": list(project_authorization.get("blockers") or ["project_lease_required"]),
                    "authorization": project_authorization,
                    "authorization_required": True,
                    "scheduler_submit_executed": False,
                    "final_input_approval_performed": False,
                },
            )
        target_args.update(
            {
                "project_lease_path": project_authorization["lease_path"],
                "lease_id": project_authorization["lease_id"],
                "project_operation": "submit",
            }
        )
        target_tool = lifecycle_target_tool(server, tool, target_args)
    missing = lifecycle_required_fields_missing(server=server, tool=tool, arguments=target_args)
    if missing:
        return lifecycle_planned_response(
            engine=engine,
            action="submit",
            target_tool=target_tool,
            status="BLOCK",
            extra={
                "blockers": ["submit_required_fields_missing"],
                "missing_fields": missing,
                "authorization_required": True,
                "scheduler_submit_executed": False,
                "final_input_approval_performed": False,
            },
        )
    if arguments.get("execute") is not True:
        return lifecycle_planned_response(
            engine=engine,
            action="submit",
            target_tool=target_tool,
            extra={
                "submit_execution_required": True,
                "authorization_required": True,
                "scheduler_submit_planned": True,
                "scheduler_submit_executed": False,
                "final_input_approval_performed": False,
            },
        )
    if engine != "vasp" and project_authorization is None:
        ticket_path_value = optional_string(target_args.get("authorization_ticket_path"))
        if ticket_path_value and not Path(ticket_path_value).expanduser().is_file():
            return lifecycle_planned_response(
                engine=engine,
                action="submit",
                target_tool=target_tool,
                status="BLOCK",
                extra={
                    "blockers": ["authorization_ticket_path_missing"],
                    "authorization_ticket_path": str(Path(ticket_path_value).expanduser()),
                    "authorization_required": True,
                    "side_effects_executed": False,
                    "mutating_side_effects_executed": False,
                    "scheduler_submit_executed": False,
                    "final_input_approval_performed": False,
                },
            )
        authorization_action = (
            "submit_canonical_slurm" if engine == "gaussian" else f"{engine}_submit"
        )
        authorization = validate_remote_authorization(target_args, action=authorization_action)
        if authorization.get("status") != "authorized":
            return lifecycle_planned_response(
                engine=engine,
                action="submit",
                target_tool=target_tool,
                status="BLOCK",
                extra={
                    "blockers": list(
                        authorization.get("blockers") or ["authorization_ticket_required"]
                    ),
                    "authorization": authorization,
                    "authorization_required": True,
                    "side_effects_executed": False,
                    "mutating_side_effects_executed": False,
                    "scheduler_submit_executed": False,
                    "final_input_approval_performed": False,
                    "claim_release_performed": False,
                },
            )
    delegated = lifecycle_delegate_tool(server=server, tool=tool, arguments=target_args)
    result = delegated.get("result") if isinstance(delegated.get("result"), dict) else {}
    target_result_status = str(result.get("status") or "").lower()
    blockers = result.get("blockers") or []
    submitted = result.get("result") if engine == "vasp" and isinstance(result.get("result"), dict) else result
    job_id = submission_job_id(submitted.get("job_id") or submitted.get("scheduler_job_id"))
    call_ok = delegated.get("call_status") == "ok"
    if engine == "vasp":
        # A canonical VASP request identifies a single scheduler submission.
        # Never mix a conflicting summary or a second ID into its monitor.
        reported = submitted.get("job_ids", [])
        scheduler_submitted = (
            call_ok and job_id is not None
            and result.get("submission_performed") is True
            and target_result_status in ("evidence_recorded", "job_start_verified", "failed_after_submit")
            and isinstance(reported, list)
            and all(submission_job_id(value) == job_id for value in reported)
            and all(submission_job_id(value) == job_id for value in (
                submitted.get("scheduler_job_id"), result.get("scheduler_job_id"), result.get("job_id"),
            ) if value is not None)
        )
        scheduler_submit_attempted = (
            result.get("submission_attempted") is True or result.get("submission_performed") is True
            or target_result_status in (
                "submission_result_unknown", "evidence_recorded", "job_start_verified", "failed_after_submit",
            )
        )
    else:
        # Gaussian can return REVIEW after a successful sbatch when the
        # follow-up check fails, or when no scheduler receipt was received.
        valid_blockers = isinstance(blockers, (list, tuple))
        unconfirmed = valid_blockers and "scheduler_receipt_unconfirmed" in blockers
        post_submit = valid_blockers and (
            "post_submit_verification_failed" in blockers or "recovery_lineage_write_failed" in blockers
            or (result.get("scheduler_accepted") is True and any(key in blockers for key in (
                "gaussian_execution_record_failed", "gaussian_provenance_update_failed",
                "recovery_attempt_record_failed",
            )))
        )
        scheduler_submitted = (
            call_ok and job_id is not None and valid_blockers and not unconfirmed
            and (target_result_status == "submitted" or (target_result_status == "review" and post_submit))
        )
        scheduler_submit_attempted = (
            post_submit or unconfirmed or target_result_status in (
                "submitted", "submission_result_unknown", "uncertain",
            ) or result.get("submission_attempted") is True
        )
    simulated = submitted.get("submission_simulated") is True or result.get("submission_simulated") is True
    if simulated:
        scheduler_submit_attempted = scheduler_submitted = False
    elif scheduler_submitted and job_id is not None:
        scheduler_submitted = submission_acknowledged(
            job_id, result, submitted, target=optional_string(target_args.get("target")),
        )
    submission_result_unknown = scheduler_submit_attempted and not scheduler_submitted
    blocked = lifecycle_target_result_is_blocking(
        call_status=delegated.get("call_status"),
        result_status=target_result_status,
    )
    response_status = (
        "submitted"
        if scheduler_submitted and not blockers and target_result_status in (
            "evidence_recorded", "job_start_verified", "submitted",
        )
        else "BLOCK"
        if blocked
        else "REVIEW"
    )
    response = {
        "status": response_status,
        "schema_version": "chem_compute_real_run_submit.v1",
        "engine": engine,
        "action": "submit",
        "target_tool": target_tool,
        "result": delegated.get("result"),
        "target_call_status": delegated.get("call_status"),
        "target_result_status": result.get("status"),
        "side_effects_executed": scheduler_submit_attempted,
        "mutating_side_effects_executed": scheduler_submit_attempted,
        "scheduler_submit_attempted": scheduler_submit_attempted,
        "scheduler_submit_executed": scheduler_submit_attempted,
        "scheduler_submission_confirmed": scheduler_submitted,
        "scheduler_submit_outcome_known": not submission_result_unknown,
        "resubmission_permitted": result.get("resubmission_permitted"),
        "authorization_preserved": True,
        **({"project_authorization": project_authorization} if project_authorization else {}),
        **({"internal_authorization": internal_ticket} if internal_ticket else {}),
        "final_input_approval_performed": False,
        "claim_release_performed": False,
        **lifecycle_boundary_fields(),
    }
    if simulated:
        response.update(submission_simulated=True, simulation_only=True)
    elif submission_result_unknown:
        response.update(resubmission_permitted=False, next_action="reconcile")
    elif scheduler_submitted and (result.get("next_action") == "reconcile"
                                  or result.get("persistence_status") == "failed"):
        response.update(resubmission_permitted=False, retry_permitted=False, next_action="reconcile")
    # Direct router submissions have no project-task decorator. When the
    # caller explicitly enables the shared follow-up, register only the exact
    # scheduler ID returned by the submitter; never discover account jobs.
    if scheduler_submitted and arguments.get("background_monitor", True):
        if not optional_string(arguments.get("project_root")):
            response["background_monitor"] = {
                "status": "failed",
                "reason": "project_root_required_for_background_monitor",
                "submission_preserved": True,
            }
        else:
            from project_background import register_submission_monitor

            job_ids = [job_id]
            task_record_path = (
                submitted.get("task_record_ref")
                or result.get("task_record_ref")
                or submitted.get("submission_task_record_ref")
                or result.get("submission_task_record_ref")
                or submitted.get("task_record_path")
                or result.get("task_record_path")
                or submitted.get("submission_task_record_path")
                or result.get("submission_task_record_path")
            )
            monitor_input = {
                **arguments,
                "backend": arguments.get("backend", "remote"),
                "execute": True,
                "scheduler": "slurm",
                "target": arguments.get("target"),
                "task_record_ref": task_record_path,
                "job_id": job_id,
                "job_ids": job_ids,
            }
            response["background_monitor"] = register_submission_monitor(
                monitor_input,
                {
                    "scheduler": "slurm",
                    "submission_performed": True,
                    "job_id": job_id,
                    "job_ids": job_ids,
                    "task_record_ref": task_record_path,
                },
            )
    return response
