"""Task event reduction and persistence within the existing task lock."""
from __future__ import annotations

import hashlib
import re
import time
import uuid
from contextlib import suppress
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ops import project_task_store as tasks
from chem_compute_ops.output_identity import safe_file_identity
from chem_compute_ops.task_record_storage import (
    incomplete_collection_names,
    interrupted_artifact_names,
    meaningful_task_change,
    observation_failed,
    stored_result,
    task_event,
    task_record_ref,
)


def _event_result(result: dict[str, Any], previous: Any) -> Any:
    result = stored_result(result)
    if "failure_diagnosis" in result:
        result["failure_diagnosis"] = tasks._safe_failure_diagnosis(
            result["failure_diagnosis"], job_ids=result.get("job_ids") or previous.get("job_ids", [])
        )
    if isinstance(result.get("details"), dict) and "failure_diagnosis" in result["details"]:
        result["details"]["failure_diagnosis"] = tasks._safe_failure_diagnosis(
            result["details"]["failure_diagnosis"],
            job_ids=result.get("job_ids") or previous.get("job_ids", []),
        )
    return result


def _has_prepared_inputs(action: Any, arguments: dict[str, Any], result: dict[str, Any]) -> Any:
    prepared_inputs = (action == "prepare" and not result.get("blockers")) or (
        action == "submit"
        and (result.get("prepare_stages") or {}).get("readback_verified") is True
        and (
            result.get("preparation_plan")
            or (
                arguments.get("engine") == "gaussian"
                and result.get("input_file")
                and (result.get("input_identity") or {}).get(result["input_file"])
            )
        )
    )
    return prepared_inputs


def _event_context(action: Any, arguments: dict[str, Any], result: dict[str, Any], previous: Any, prepared_inputs: Any) -> Any:
    request = tasks._submission_request_arguments(arguments) if action == "submit" else arguments
    if action == "assess" and previous.get("context", {}).get("engine") == "vasp":
        # A post-run threshold or geometry check cannot change the submitted
        # scientific_spec, which contributes to the calculation identity.
        request = {key: value for key, value in request.items() if key != "scientific_spec"}
    previous_context = tasks._restored_context(previous)
    context = tasks.merge_task_context(
        previous_context, {key: request[key] for key in tasks.CONTEXT_FIELDS if request.get(key) is not None}
    )
    if previous.get("preparation_plan") and (
        action == "submit_intent"
        or (action == "prepare" and result.get("blockers"))
        or (
            action == "submit"
            and not prepared_inputs
            and result.get("status") in {"block", "blocked", "denied"}
            and not (result.get("job_id") or result.get("job_ids") or result.get("submission_uncertain"))
        )
    ):
        # Rejected overrides do not replace the last reviewed submission context.
        context = dict(previous_context)
    if previous.get("context", {}).get("backend") and action not in {
        "submit_intent",
        "recover_inputs",
    }:
        context["backend"] = previous["context"]["backend"]
    if action == "prepare" or prepared_inputs:
        for key in ("input_file", "engine", "backend"):
            if result.get(key):
                context[key] = result[key]
    if result.get("workdir"):
        context["workdir"] = result["workdir"]
    return context


def _retain_input_snapshots(directory: Any, result: dict[str, Any], previous: Any) -> Any:
    identity = deepcopy(result.get("input_identity") or previous.get("input_identity", {}))
    # Copy trusted engine snapshots into the durable task record directory.
    for name, details in identity.items():
        snapshot = details.get("snapshot_path")
        digest = str(details.get("sha256") or "")
        if not snapshot or Path(name).name != name or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            continue
        source = Path(snapshot)
        if source.is_file() and not source.is_symlink() and source.stat().st_size <= 128_000_000:
            with source.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != digest:
                raise ValueError("input_snapshot_identity_mismatch")
            destination = directory / "inputs" / digest / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                from chem_compute_core.file_output import write_new_bytes

                with suppress(FileExistsError):
                    write_new_bytes(destination, source.read_bytes())
            with destination.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError("retained_input_identity_mismatch")
            details["snapshot_path"] = str(destination)
    return identity


def _base_task_record(action: Any, arguments: dict[str, Any], result: dict[str, Any], previous: Any, project: Any, context: dict[str, Any], job_ids: Any, identity: Any, thread_id: Any) -> Any:
    record = {
        **tasks.validate_research_references(arguments, previous),
        "version": "chem.compute.task.v1",
        "authority_schema": tasks.TASK_AUTHORITY_SCHEMA,
        "project_root": str(project),
        "project_root_sha256": hashlib.sha256(str(project).encode("utf-8")).hexdigest(),
        "task_id": str(arguments.get("task_id") or arguments.get("task")),
        "event_id": uuid.uuid4().hex,
        "recorded_at_ns": max(time.time_ns(), int(previous.get("recorded_at_ns") or 0) + 1),
        "action": action,
        "status": result.get("status", "unknown"),
        "context": context,
        "job_ids": job_ids,
        "scheduler_terminal_confirmed": bool(
            result.get(
                "scheduler_terminal_confirmed", previous.get("scheduler_terminal_confirmed", False)
            )
        ),
        "submission_uncertain": bool(
            result.get("submission_uncertain", previous.get("submission_uncertain", False))
        ),
        "input_identity": identity,
    }
    for key in ("operation_results", "supplements", "last_observation", "last_observation_attempt", "last_queried_at_ns"):
        if key in previous:
            record[key] = deepcopy(previous[key])
    for key in ("source_input_identity", "check_id", "scheduler_identity", "scheduler_resources",
                "local_run_id", "local_process_status", "local_terminal_confirmed"):
        if key in result:
            record[key] = deepcopy(result[key])
        elif key in previous:
            record[key] = deepcopy(previous[key])
    if (
        record.get("local_run_id")
        and record["local_run_id"] == previous.get("local_run_id")
        and previous.get("local_terminal_confirmed")
        and result.get("local_terminal_confirmed") is not True
    ):
        record["local_process_status"] = previous["local_process_status"]
    record["blockers"] = tasks._safe_authority_messages(result.get("blockers"))
    record["warnings"] = tasks._safe_authority_messages(result.get("warnings"))
    record["next_actions"] = tasks._safe_authority_messages(result.get("next_actions"))
    record["qualification_ceiling"] = (
        result.get("qualification_ceiling")
        if result.get("qualification_ceiling") in tasks._AUTHORITY_QUALIFICATION_CEILINGS
        else "not_qualified"
    )
    record["scientific_qualification_passed"] = result.get("scientific_qualification_passed") is True
    record["publication_ready"] = result.get("publication_ready") is True
    record["failure_diagnosis"] = tasks._safe_failure_diagnosis(
        tasks._result_failure_diagnosis(result), job_ids=job_ids
    )
    if thread_id:
        record["codex_thread_id"] = thread_id
    return record


def _preparation_values(record: Any, previous: Any, arguments: dict[str, Any], result: dict[str, Any], *, action: Any, prepared_inputs: Any) -> None:
    context = record["context"]
    intent = tasks._safe_task_intent(arguments.get("task_intent"))
    if not intent:
        intent = tasks._safe_task_intent(previous.get("task_intent"), legacy=True)
    if intent:
        record["task_intent"] = intent
    if prepared_inputs and result.get("preparation_plan"):
        plan = result["preparation_plan"]
        record["preparation_plan"] = deepcopy(plan)
        if "authorized_nodes" in plan:
            context["authorized_nodes"] = list(plan["authorized_nodes"])
        for field in ("adsorption_scientific_policy", "adsorption_scientific_review",
                      "xy_centering_policy", "xy_centering_reference", "xy_centering_anchor_indices"):
            if plan.get(field) is not None:
                context[field] = deepcopy(plan[field])
    elif (action != "prepare" or record["blockers"]) and previous.get("preparation_plan"):
        record["preparation_plan"] = previous["preparation_plan"]
    if prepared_inputs and result.get("model_identity"):
        record["model_identity"] = deepcopy(result["model_identity"])
    elif (action != "prepare" or record["blockers"]) and previous.get("model_identity"):
        record["model_identity"] = previous["model_identity"]


def _capture_current_inputs(record: Any, previous: Any, result: dict[str, Any], project: Any, *, action: Any, prepared_inputs: Any) -> None:
    context = record["context"]
    refresh_local_inputs = action == "recover_inputs" or (
        action == "submit_intent" and not previous.get("preparation_plan")
    ) or (
        prepared_inputs
        and bool(result.get("preparation_plan"))
    )
    workdir = Path(context.get("workdir") or project / record["task_id"]).resolve()
    if workdir.is_relative_to(project):
        for name in (
            "INCAR",
            "KPOINTS",
            "POSCAR",
            "POTCAR",
            str(context.get("input_file") or "input.gjf"),
        ):
            path = workdir / name
            if (
                path.resolve().is_relative_to(workdir)
                and path.is_file()
                and not path.is_symlink()
                and (
                    (refresh_local_inputs and name not in (result.get("input_identity") or {}))
                    or name not in record["input_identity"]
                )
            ):
                before = path.stat()
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if path.stat().st_mtime_ns != before.st_mtime_ns:
                    raise ValueError("input_changed_during_identity_capture")
                record["input_identity"][name] = {
                    "sha256": digest,
                    "bytes": before.st_size,
                    **(
                        {"text": path.read_text(encoding="utf-8", errors="replace")}
                        if name == "INCAR" and before.st_size <= 1_000_000
                        else {}
                    ),
                }


def _submission_values(record: Any, previous: Any, arguments: dict[str, Any], result: dict[str, Any], *, action: Any, prepared_inputs: Any) -> None:
    context = record["context"]
    bundle = (result.get("prepare_stages") or {}).get("local_bundle_dir")
    if prepared_inputs and bundle:
        record["prepared_local_bundle_dir"] = bundle
    elif previous.get("prepared_local_bundle_dir"):
        record["prepared_local_bundle_dir"] = previous["prepared_local_bundle_dir"]
    # A worker may vanish after scheduler dispatch, before the final submit
    # event. Preserve the reviewed request for exact reuse after reconciliation.
    if action in {"submit_intent", "submit"}:
        request_identity = tasks._submission_prepare_request_identity(arguments, record)
        if request_identity:
            record["submission_prepare_request_sha256"] = request_identity
    elif previous.get("submission_prepare_request_sha256"):
        record["submission_prepare_request_sha256"] = previous["submission_prepare_request_sha256"]
    if action == "submit" and tasks._completed_mlip_batch(result, context):
        fields = tasks._mlip_request_fields(arguments)
        record["mlip_batch"] = {
            "request_sha256": tasks._request_digest(fields),
            "request_fields": fields,
            "result_summary": deepcopy(result["result_summary"]),
        }
    elif previous.get("mlip_batch"):
        record["mlip_batch"] = deepcopy(previous["mlip_batch"])
    if previous.get("calculation_origin"):
        record["calculation_origin"] = deepcopy(previous["calculation_origin"])
    if result.get("lineage") or previous.get("lineage"):
        record["lineage"] = deepcopy(result.get("lineage") or previous["lineage"])
    record["calculation_id"] = tasks._calculation_id(record)


def _observation_values(record: Any, previous: Any, result: dict[str, Any], *, action: Any,
                        same_calculation: Any, same_attempt: bool) -> None:
    if (
        same_attempt
        and previous.get("scheduler_terminal_confirmed") is True
        and action
        in {
            "status",
            "monitor",
            "reconcile",
            "cancel",
            "adjust_queue",
            "record_ssh_fallback",
            "collect",
            "analyze",
            "assess",
            "monitor_registered",
            "monitor_registration_failed",
        }
    ):
        # A later read of the same scheduler allocation cannot revoke an
        # already confirmed terminal observation. A new submission changes
        # the calculation identity through its job id and may start fresh.
        record["scheduler_terminal_confirmed"] = True
    if action == "record_ssh_fallback":
        record["ssh_fallback_execution"] = deepcopy(result["ssh_fallback_execution"])
    elif same_calculation and previous.get("ssh_fallback_execution"):
        record["ssh_fallback_execution"] = previous["ssh_fallback_execution"]
    historical_job = result.get("job_identity") if action in {"adopt", "reconcile"} else None
    if historical_job is None and same_calculation:
        historical_job = previous.get("historical_job")
    if historical_job is not None:
        record["historical_job"] = historical_job
    background_monitor = tasks._safe_background_monitor(result.get("background_monitor"))
    if background_monitor is None and same_calculation:
        background_monitor = tasks._safe_background_monitor(previous.get("background_monitor"))
    if background_monitor is not None:
        record["background_monitor"] = background_monitor


def _analysis_values(record: Any, previous: Any, result: dict[str, Any], *, action: Any, same_calculation: Any) -> None:
    record["output_identity"] = safe_file_identity(
        result.get("output_identity")
        if "output_identity" in result
        else previous.get("output_identity")
        if same_calculation and action != "analyze"
        else {}
    )
    for key in ("output_origin", "parser_contract", "analysis_id"):
        record[key] = result.get(
            key, previous.get(key) if same_calculation and action != "analyze" else None
        )
    # A verified subset remains usable but does not complete the transfer.
    # Keep this with the output identity even if a blocked retry replaces
    # the last operation receipt, and clear it on a new allocation.
    pending = incomplete_collection_names(previous) if same_calculation else set()
    collecting = action == "collect" or (action == "analyze" and result.get("collect_executed") is True)
    if action in {"collect", "analyze"} and result.get("collection_status") == "interrupted":
        # Even a failed transfer with no published output saw the manifest.
        # A combined collect/parse request is persisted as an analyze event.
        pending.update(interrupted_artifact_names(result))
    elif collecting and result.get("collection_status") == "partial":
        pending.update(record["output_identity"])
        pending.update(interrupted_artifact_names(result))
    elif (pending and collecting and (result.get("collection_status") == "completed"
          or (action == "collect" and result.get("status") == "collected"))
          and pending.issubset(record["output_identity"])):
        pending.clear()
    if pending or "incomplete_collection" in previous:
        record["incomplete_collection"] = sorted(pending)
    # Analysis inputs are separate from simulation inputs: importing a trajectory
    # cannot create or change the identity of a purported simulation.
    for key in ("analysis_input_identity", "parser_parameters"):
        value = result.get(
            key, previous.get(key, {}) if same_calculation and action != "analyze" else {}
        )
        record[key] = (
            safe_file_identity(value) if key == "analysis_input_identity" else deepcopy(value)
        )
    if (
        (
            action == "analyze"
            or (action == "status" and result.get("intermediate_observation") is True)
        )
        and result.get("output_identity")
        and result.get("parser_contract")
    ):
        record["analysis_id"] = tasks.analysis_identity(record, result.get("analysis_signature"))
    elif (
        action in {"collect", "analyze"} or "intermediate_observation_status" in result
    ) and "output_identity" in result and (
        action != "collect" or result["output_identity"] != previous.get("output_identity")
    ):
        # Collected bytes without a successful parser cannot inherit an older analysis.
        record["analysis_id"] = None


def _qualification_values(record: Any, previous: Any, result: dict[str, Any], *, same_calculation: Any) -> None:
    previous_stage = tasks._canonical_task_stage(
        previous.get("lifecycle_stage") or tasks._observed_task_stage(previous, {})
    )
    if (
        same_calculation
        and record["action"] != "assess"
        and tasks._assessment_matches_record(record, previous.get("assessment"))
    ):
        record["assessment"] = deepcopy(previous.get("assessment"))
    else:
        record["assessment"] = None
    assessment = tasks._assessment_summary(record)
    if assessment is not None:
        record["assessment"] = assessment
    persisted_assessment = record.get("assessment")
    record["qualification_ceiling"] = (
        persisted_assessment.get("qualification_ceiling")
        if isinstance(persisted_assessment, dict)
        and persisted_assessment.get("qualification_ceiling")
        in tasks._AUTHORITY_QUALIFICATION_CEILINGS
        else "not_qualified"
    )
    record["scientific_qualification_passed"] = bool(
        persisted_assessment.get("scientific_qualification_passed")
        if isinstance(persisted_assessment, dict)
        else False
    )
    record["publication_ready"] = bool(
        persisted_assessment.get("publication_ready")
        if isinstance(persisted_assessment, dict)
        else False
    )
    stage = tasks._observed_task_stage(record, result)
    if (
        same_calculation
        and (previous_stage != "scientifically_qualified" or persisted_assessment is not None)
        and (
            (
                stage in {"planned", "submitted", "running"}
                and previous_stage in {"completed", "failed", "timeout", "cancelled"}
                and previous.get("scheduler_terminal_confirmed") is True
            )
            or (
                stage in {"planned", "submitted", "running"}
                and tasks._task_stage_rank(previous_stage) >= 0
                and tasks._task_stage_rank(previous_stage) > tasks._task_stage_rank(stage)
            )
            or previous_stage == "scientifically_qualified"
        )
    ):
        stage = previous_stage
    pending = bool(incomplete_collection_names(record))
    if pending and same_calculation and previous_stage in {"failed", "timeout", "cancelled", "completed"} and (
        stage in {"planned", "submitted", "running", "collected"}
    ):
        stage = previous_stage
    record["lifecycle_stage"] = tasks.collection_stage(record, stage, pending=pending)


def _history_values(record: Any, previous: Any, arguments: dict[str, Any], result: dict[str, Any], *, action: Any, thread_id: Any) -> Any:
    if action == "supplement":
        record["supplements"] = {
            **previous.get("supplements", {}),
            record["event_id"]: {
                "recorded_at_ns": record["recorded_at_ns"],
                "note": result["note"],
                **({"labels": result["labels"], "label_binding": tasks.label_binding(record)}
                   if result.get("labels") else {}),
                "evidence_refs": result.get("evidence_refs", []),
                "codex_thread_id": thread_id,
            },
        }
    tasks._record_input_revision(record, previous, arguments.get("input_revision_reason"))
    meaningful = meaningful_task_change(previous, record, result)
    if action == "reconcile" and result.get("scheduler_action_receipts"):
        # These are past attempts. A repeat observation must not create another attempt.
        history = record.setdefault("operation_results", {})
        for key, receipt in result["scheduler_action_receipts"].items():
            if history.get(key) != receipt:
                history[key] = deepcopy(receipt)
                meaningful = True
    damaged_collection = action == "collect" and (result.get("monitor") or {}).get("lifecycle") == "evidence_changed"
    adopted = action in {"adopt", "reconcile"} and result.get("status") == "adopted" and result.get("job_identity")
    if adopted:
        # Use the verified scheduler row directly. A second query can observe a different allocation.
        job = str(result["job_id"])
        row = {"JobId": job, "JobState": result["scheduler_state"]}
        if result.get("scheduler_exit_code"):
            row["ExitCode"] = result["scheduler_exit_code"]
        observed_at = datetime.fromtimestamp(record["recorded_at_ns"] / 1e9, UTC).isoformat()
        record["last_observation"] = {
            "status": "adopted", "observed_at": observed_at, "job_ids": [job],
            "scheduler_states": [row["JobState"]], "scheduler_identity_verified": True,
            "scheduler_terminal_confirmed": result["scheduler_terminal_confirmed"],
            "scheduler": {"jobs": {"lookup_by_job": {job: row}}},
        }
        record["last_observation_attempt"] = {"observed_at": observed_at, "status": "adopted"}
        record["last_queried_at_ns"] = record["recorded_at_ns"]
    if (action in {"status", "monitor", "reconcile"} and not adopted) or damaged_collection:
        record["last_queried_at_ns"] = time.time_ns()
        fields = {"status", "scheduler", "scheduler_states", "scheduler_resources", "job_ids",
                  "scheduler_terminal_confirmed", "scheduler_identity_verified", "submission_uncertain",
                  "observed_at", "logs", "progress", "blockers", "warnings", "failure_diagnosis",
                  "local_run_id", "local_process_status", "local_terminal_confirmed", "exit_code",
                  "scientific_qualification_passed", "parser_contract", "analysis_id", "monitor",
                  "monitor_snapshot", "receipt_sha256", "input_sha256", "task", "next_action",
                  "recovery", "task_engine", "task_site"}
        observation = {key: deepcopy(value) for key, value in result.items() if key in fields}
        failed = observation_failed(action, result)
        record["last_observation_attempt"] = {"observed_at": result.get("observed_at"),
            "status": result.get("status"), "blockers": result.get("blockers") or [],
            "diagnostics": [{"source_id": source.get("source_id"), **(source.get("error") or {})}
                            for source in (result.get("scheduler") or {}).get("sources", [])
                            if source.get("error")]}
        if not failed or damaged_collection or not previous.get("last_observation"):
            record["last_observation"] = observation
        else:
            record["last_observation_attempt"]["retained_previous"] = True
        if result.get("analysis_result"):
            from chem_compute_ops.task_record_storage import compact_analysis_payload

            record.setdefault("operation_results", {})["status_analysis"] = compact_analysis_payload({
                key: value for key, value in result.items() if key in {
                    "analysis_result", "analysis_id", "output_identity", "parser_contract"}})
            record["last_observation"]["analysis_ref"] = "#/operation_results/status_analysis"
    elif action != "reconcile":
        from chem_compute_ops.task_record_storage import compact_operation_payload

        record["operation_results"] = {
            **previous.get("operation_results", {}), action: deepcopy(compact_operation_payload({
                key: value for key, value in result.items()
                if not key.startswith("_") and key not in {"task_card", "preparation_plan", "input_identity"}
            })),
        }
    if not meaningful:
        for key in ("event_id", "recorded_at_ns", "action"):
            record[key] = previous[key]
        if record.get("status") in {"block", "blocked", "denied"}:
            record["repeat_count"] = int(previous.get("repeat_count") or 1) + 1
            record["last_repeated_at_ns"] = time.time_ns()
    return meaningful


def _append_catalog_warning(returned_result: Any, authority_receipt: Any) -> None:
    if authority_receipt.get("catalog_warning"):
        warnings = returned_result.get("warnings")
        if not isinstance(warnings, list):
            if isinstance(warnings, tuple):
                warnings = list(warnings)
            else:
                warnings = [] if warnings is None else [warnings]
            returned_result["warnings"] = warnings
        warnings.append(authority_receipt["catalog_warning"])


def _save_task_event_locked(
    arguments: JsonDict, *, action: str, result: JsonDict,
    expected_record: JsonDict | None = None, expected_event_id: str | None = None,
) -> str:
    directory, project = tasks.task_directory(arguments)
    directory.mkdir(parents=True, exist_ok=True)
    authority = tasks.read_task_authority(arguments)
    previous_payload = authority["payload"] if authority is not None else None
    previous = tasks._latest_from_payload(arguments, directory, project, previous_payload) or {}
    if action == "adopt" and previous:
        raise ValueError("task_record_already_exists")
    if expected_event_id is not None and previous.get("event_id") != expected_event_id:
        raise ValueError("task_context_changed_during_operation")
    if expected_record is not None and (
        tasks._calculation_id(previous) != tasks._calculation_id(expected_record) or (
            action in {"prepare", "submit_intent", "assess"}
            and previous.get("event_id") != expected_record.get("event_id")
        ) or (
            action in {"cancel", "adjust_queue", "reconcile", "status", "monitor", "collect", "analyze", "assess", "recover_inputs"}
            and any(
                previous.get(field) != expected_record.get(field)
                for field in ("scheduler_identity", "historical_job")
            )
        )
    ):
        raise ValueError("task_context_changed_during_operation")
    if arguments.get("aimd_run_id") and action in {"monitor", "collect"}:
        prior_attempt = (previous.get("context") or {}).get("aimd_attempt", 1)
        requested_attempt = arguments.get("aimd_attempt", 1)
        if prior_attempt > requested_attempt:
            raise ValueError("aimd_newer_attempt_already_recorded")
        if action == "collect" and prior_attempt != requested_attempt:
            raise ValueError("aimd_task_binding_conflict")
    if action == "monitor" and arguments.get("openmm_seeds") and previous:
        saved_seeds = (previous.get("context") or {}).get("openmm_seeds")
        if saved_seeds != arguments["openmm_seeds"]:
            raise ValueError("openmm_task_binding_conflict")
    returned_result = result
    result = _event_result(result, previous)
    prepared_inputs = _has_prepared_inputs(action, arguments, result)
    context = _event_context(action, arguments, result, previous, prepared_inputs)
    job_ids = result.get("job_ids") or (
        [str(result["job_id"])] if result.get("job_id") else previous.get("job_ids", [])
    )
    identity = _retain_input_snapshots(directory, result, previous)
    thread_id = tasks.task_integrations().thread_identity() or previous.get("codex_thread_id")
    record = _base_task_record(action, arguments, result, previous, project, context, job_ids, identity, thread_id)
    _preparation_values(record, previous, arguments, result, action=action, prepared_inputs=prepared_inputs)
    _capture_current_inputs(record, previous, result, project, action=action, prepared_inputs=prepared_inputs)
    _submission_values(record, previous, arguments, result, action=action, prepared_inputs=prepared_inputs)
    from chem_compute_ops.retained_collection import retain_vasp_collection

    same_calculation = record["calculation_id"] == tasks._calculation_id(previous)
    verified_requeue = action == "reconcile" and bool(result.get("scheduler_identity")) and bool(
        result.get("verified_requeue_submit_times")
    )
    if verified_requeue:
        # Historical revisions still carry these results. Downstream readers
        # of the current revision must recollect for the new run.
        operations = record.get("operation_results") or {}
        for name in ("collect", "analyze", "assess", "status_analysis"):
            operations.pop(name, None)
        record.pop("scheduler_resources", None)
    same_attempt = same_calculation and not verified_requeue
    if action in {"monitor", "collect"} and arguments.get("aimd_run_id") and result.get("output_identity") == {}:
        same_attempt = False
        operations = record.get("operation_results") or {}
        for name in ("collect", "analyze", "assess", "status_analysis"):
            operations.pop(name, None)
    retained = None if verified_requeue else retain_vasp_collection(
        record, previous, action, result, project,
        authority=authority, execution_mode=arguments.get("execution_mode"),
    )
    if retained is not None:
        record["retained_vasp_collection"] = retained
    if same_attempt and context.get("engine") == "vasp":
        # Keep the latest evaluated criteria (including a stricter failed
        # check) for the next review/advance, only within this attempt.
        criteria = previous.get("vasp_assessment_spec")
        if action == "assess" and result.get("summary") and "scientific_spec" in arguments:
            criteria = arguments["scientific_spec"]
        if criteria is not None:
            record["vasp_assessment_spec"] = deepcopy(criteria)
    _observation_values(record, previous, result, action=action, same_calculation=same_calculation,
                        same_attempt=same_attempt)
    _analysis_values(record, previous, result, action=action, same_calculation=same_attempt)
    _qualification_values(record, previous, result, same_calculation=same_attempt)
    if action == "assess":
        if (context.get("engine") == "vasp" and result.get("original_species_status") == "changed"
                and record.get("output_identity")):
            record["species_change"] = {
                "calculation_id": record["calculation_id"], "analysis_id": record.get("analysis_id"),
                "input_identity": tasks._safe_input_identity(record),
                "output_identity": safe_file_identity(record["output_identity"]),
                "event_id": record["event_id"],
            }
    elif same_attempt and tasks._assessment_matches_record(record, previous.get("species_change")):
        record["species_change"] = deepcopy(previous["species_change"])
    if (
        same_calculation
        and job_ids
        and not record["failure_diagnosis"]
        and record["lifecycle_stage"] in {"failed", "timeout", "cancelled"}
        and record["lifecycle_stage"] == previous.get("lifecycle_stage")
    ):
        # A scheduler-only poll may confirm the same failure without reading its logs.
        record["failure_diagnosis"] = tasks._safe_failure_diagnosis(
            previous.get("failure_diagnosis"), job_ids=job_ids
        )
    meaningful = _history_values(record, previous, arguments, result, action=action, thread_id=thread_id)
    # A first database event is self-contained, including an imported legacy task.
    old = previous if (previous_payload or {}).get("record") else {}
    receipt = tasks._persist_task_authority(
        arguments, record, retain_history=meaningful,
        history_payload=task_event(record, old) if meaningful else None,
        authority_snapshot=authority,
    )
    _append_catalog_warning(returned_result, receipt)
    if record.get("objective_ref") and receipt.get("status") != "superseded":
        from chem_compute_ops.research_plan_store import ResearchPlanStore

        try:
            ResearchPlanStore(project).record_task_result(record, task_record_ref(record))
        except (ValueError, OSError, TypeError):
            # Preserve the durable execution result even if the derived feedback
            # needs reconciliation; never provoke a second submission.
            returned_result.setdefault("warnings", []).append("research_result_feedback_pending")
    return task_record_ref(record)
