"""MCP result envelopes and compact receipt serialization."""

from __future__ import annotations

import hashlib
import json
import uuid

from chem_compute_core.stage_response import stage_response_from_payload
from chem_mcp_shared import JsonDict
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION as PROJECT_FACADE_CONTRACT_VERSION

from mcp import types as mcp_types


def canonical_mcp_error(
    *,
    code: str,
    message: str,
    details: JsonDict | None = None,
    expected_fields: list[str] | None = None,
    retryable: bool = False,
) -> JsonDict:
    return {
        "contract_version": "chem.mcp.error.v1",
        "code": code,
        "message": message,
        "retryable": retryable,
        "details": dict(details or {}),
        "expected_fields": list(expected_fields or []),
    }


def _submission_result(payload: JsonDict) -> JsonDict:
    """Find the delegated receipt in a lifecycle or project submit response."""
    if payload.get("action") != "submit":
        return payload
    details = payload.get("details")
    if isinstance(details, dict) and isinstance(details.get("submission"), dict):
        return details["submission"]
    result = payload.get("result")
    return result if isinstance(result, dict) else payload


# These report a pending judgment or missing observation, not a handler
# error. A cancellation request is not evidence of a terminal job state.
_PENDING_RESULTS = frozenset({
    "review", "unavailable", "cancel_requested", "cancel_unconfirmed", "cancellation_requested",
    "needs_attention", "needs_review", "insufficient_evidence",
})
_BLOCKED_EVALUATIONS = frozenset({"not_evaluated", "not_evaluable", "not_ready"})
SCHEDULER_EXIT_FIELDS = (
    "reconciliation_required_job_ids", "reconciliation_required", "exit_conflicts",
    "BatchExitCode", "exit_code_sources", "detail_source",
)


def _domain_status(payload: JsonDict) -> str:
    """Resolve the requested operation without descending into optional observations."""
    status = str(payload.get("status") or "").strip().lower()
    call = str(payload.get("call_status") or "").strip().lower()
    if status or call not in {"", "ok"}:
        return status or call
    gate = payload.get("gate")
    gate_status = gate.get("status") if isinstance(gate, dict) else None
    return str(gate_status or payload.get("gate_status") or call).strip().lower()


def unevaluated_layers(payload: JsonDict) -> JsonDict:
    """Only this operation requests an evaluation per layer. Calibration is optional."""
    if (payload.get("schema_version") != "chem.compute.ml.preview-operation.v1"
            or payload.get("operation") != "sparse_multiobjective_v1"):
        return {}
    receipt = payload.get("receipt")
    layers = receipt.get("layers") if isinstance(receipt, dict) else None
    if not isinstance(layers, dict):
        return {}
    return {name: layer for name, layer in layers.items()
            if isinstance(layer, dict) and layer.get("status") == "not_evaluable"}


def pending_result(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    status = _domain_status(payload)
    return (status in _PENDING_RESULTS or status in _BLOCKED_EVALUATIONS
            or bool(payload.get("reconciliation_required_job_ids"))
            or (status == "ok" and bool(unevaluated_layers(payload))))


def mcp_business_result_status(payload: JsonDict) -> str:
    raw_status = _domain_status(payload)
    if raw_status in _BLOCKED_EVALUATIONS or raw_status in {
        "block", "blocked", "denied", "needs_configuration", "retrieval_gate_empty",
        "retrieval_gate_blocked_unknown_slice", "ambiguous_frequency_source",
    }:
        return "blocked"
    # A lifecycle REVIEW can wrap an unconfirmed submission or a failed
    # readback of a job already accepted by the scheduler.
    submission = _submission_result(payload)
    target = ""
    if payload.get("action") == "submit":
        if raw_status in {"cancelled", "canceled"}:
            return "failed"
        nested_status = submission.get("status") if submission is not payload else None
        target = str(nested_status or payload.get("target_result_status") or "").strip().lower()
    blockers = submission.get("blockers")
    if raw_status in {
        "error",
        "fail",
        "failed",
        "failure",
        "failed_after_submit",
        "format_error",
        "invalid",
        "invalid_configuration",
        "invalid_frequencies",
        "missing_frequencies",
        "missing",
        "missing_input",
        "missing_output",
        "not_found",
        "persistence_failed",
        "rejected",
        "parse_empty",
        "remote_unreachable",
        "permission_denied",
        "scheduler_mismatch",
    } or target == "failed_after_submit":
        return "failed"
    if (
        raw_status in _PENDING_RESULTS
        or target in _PENDING_RESULTS
        or raw_status in {
            "timeout",
            "interrupted",
            "in_progress",
            "incomplete",
            "degraded",
            "uncertain",
            "submission_result_unknown",
            "partial",
            "partial_ok",
            "partial_failed",
            "warning",
            "warn",
            "parse_warning",
        }
        or payload.get("completeness") == "partial"
        or payload.get("reconciliation_required_job_ids")
        or payload.get("submission_uncertain") is True
        or payload.get("scheduler_submit_outcome_known") is False
        or target in {"submission_result_unknown", "uncertain"}
        or submission.get("submission_uncertain") is True
        or submission.get("scheduler_submit_outcome_known") is False
        or (isinstance(blockers, (list, tuple)) and "scheduler_receipt_unconfirmed" in blockers)
    ):
        return "partial"
    if payload.get("contract_version") == "molecular.electronic_state_review.v1":
        # A state report remains useful when a comparison fails. Keep per-state
        # blockers and pair reasons even if the caller requested a short reply.
        pairs = payload.get("pairs")
        if isinstance(pairs, list) and pairs and payload.get("comparable_pairs") != len(pairs):
            return "partial"
    # A successful preview can preserve measurements and observed ranks even
    # when no requested model was fitted. Never infer this from optional gates.
    if raw_status == "ok" and unevaluated_layers(payload):
        return "partial" if payload["receipt"].get("fitted_layers") else "blocked"
    if raw_status in {"ok", "saved"}:
        summary = payload.get("result") if raw_status == "ok" else payload
        if isinstance(summary, dict) and summary.get("schema_version") == "molecular.summary.v1":
            counts = summary.get("source_counts")
            if isinstance(counts, dict) and counts.get("blocked"):
                return "partial" if counts.get("available") else "blocked"
    if raw_status and raw_status != "unknown":
        return "ok"
    return "unknown"


def mcp_invocation_envelope(
    outcome: JsonDict,
    *,
    server: str | None = None,
    requested_server: str | None = None,
    server_alias_used: str | None = None,
    execution_mode: str | None = None,
    run_id: str | None = None,
) -> JsonDict:
    call_status = str(outcome["call_status"])
    result_status = str(outcome["result_status"])
    if call_status == "error":
        status = "error"
    elif result_status in {"partial", "blocked", "failed"}:
        status = result_status
    else:
        status = "ok"
    envelope: JsonDict = {
        "contract_version": "chem.mcp.invocation.v1",
        "status": status,
        "requested_tool": outcome["requested_tool"],
        "canonical_tool": outcome["canonical_tool"],
        "compatibility_alias_used": outcome["compatibility_alias_used"],
        "handler_executed": outcome["handler_executed"],
        "call_status": call_status,
        "result_status": result_status,
        "result": outcome["payload"] if call_status == "ok" else None,
        "error": outcome["error"],
        "can_promote_to_success": False,
    }
    payload = outcome.get("payload") if call_status == "ok" else None
    envelope["stage_response"] = stage_response_projection(payload)
    envelope["execution_mode"] = execution_mode or outcome.get("execution_mode")
    if outcome.get("execution_reused"):
        envelope["execution_reused"] = True
    envelope["run_id"] = run_id or outcome.get("run_id") or f"run.{uuid.uuid4().hex[:16]}"
    if server is not None:
        envelope.update(
            {
                "requested_server": requested_server,
                "server": server,
                "server_alias_used": server_alias_used,
            }
        )
    return envelope


def mcp_error_call_result(outcome: JsonDict) -> mcp_types.CallToolResult:
    payload = mcp_invocation_envelope(outcome)
    return mcp_types.CallToolResult(
        content=[
            mcp_types.TextContent(
                type="text",
                text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            )
        ],
        structuredContent=payload,
        isError=True,
    )


_VASP_NODE_SELECTION = ("selected_nodes", "selected_nodes_role", "selected_node_cpu_availability")


def _compact_vasp_submission_receipt(submission: JsonDict) -> JsonDict:
    inputs = submission.get("input_set") or {}
    structure = inputs.get("structure") or {}
    authorization = submission.get("authorization") or {}
    receipt = {
        key: submission[key]
        for key in (
            "status",
            "blockers",
            "warnings",
            "can_submit",
            "target",
            "workdir",
            "task_family",
            "job_id",
            "job_name",
            *_VASP_NODE_SELECTION,
            "eligible_nodes",
            "authorized_nodes",
            "selected_partition",
            "resources",
            "partition_limits",
            "walltime_policy",
            "input_identity",
            "submission_attempted",
            "submission_performed",
            "submission_uncertain",
            "scheduler_job_id",
            "scheduler_submit_outcome_known",
            "resubmission_permitted",
            "failure_reason",
            "evidence_ref",
            "retry_permitted",
            "next_action",
            "next_step",
            "recording_error",
            "reviewed_slurm_script_sha256",
            "submitted_script_sha256",
            "script_sha256",
            "resource_plan_sha256",
            "stack_limit",
            "input_sha256",
            "launcher",
            "module",
            "executable",
            "lease_scope_sha256",
            "adsorption_scientific_review",
        )
        if key in submission
    }
    request = submission.get("request")
    if isinstance(request, dict) and "submission_locator" in request:
        receipt["request"] = {
            key: request[key] for key in ("request_id", "submission_locator", "submission_ref") if key in request
        }
    if structure:
        receipt["structure"] = {
            key: structure[key]
            for key in (
                "symbols",
                "elements",
                "counts",
                "atom_count",
                "num_atoms",
                "selective_dynamics",
                "selective_dynamics_policy",
                "problems",
            )
            if key in structure
        }
        flags = structure.get("selective_flags")
        if isinstance(flags, list) and flags and structure.get("selective_flags_ok"):
            receipt["structure"]["fixed_atom_count"] = sum(not any(row) for row in flags)
    if authorization:
        receipt["authorization"] = {
            key: authorization[key]
            for key in ("status", "lease_id", "blockers")
            if key in authorization
        }
    if submission.get("jobsub"):
        receipt["jobsub"] = {
            key: submission["jobsub"][key]
            for key in (
                "profile",
                "generation_argv",
                "script_filename",
                "sbatch_options",
                "generated_files",
            )
            if key in submission["jobsub"]
        }
    if submission.get("adsorption_centering"):
        normalization = submission["adsorption_centering"]
        receipt["adsorption_centering"] = {
            key: value
            for key, value in normalization.items()
            if key not in {"files", "original_periodic_representation"}
        }
        receipt["adsorption_centering"]["files"] = {
            name: {key: value for key, value in change.items() if key != "content"}
            for name, change in normalization["files"].items()
        }
    return receipt


def _full_project_receipt(payload: JsonDict) -> JsonDict:
    """Retain one original snapshot and reference its queue from the scheduler projection."""
    result = dict(payload)
    if payload.get("action") != "status" or payload.get("engine") != "vasp":
        return result
    details = payload.get("details") or {}
    snapshot = (details.get("monitor_snapshot") or {}).get("result") or {}
    scheduler = details.get("scheduler") or {}
    observed = scheduler.get("result") or {}
    if "queue" in snapshot and observed.get("queue") == snapshot["queue"]:
        projection = {k: v for k, v in observed.items() if k != "queue"}
        projection["queue_ref"] = "details.monitor_snapshot.result.queue"
        result["details"] = {**details, "scheduler": {**scheduler, "result": projection}}
    return result


def _compact_project_receipt(payload: JsonDict) -> JsonDict:
    if payload.get("inspection_schema") and payload.get("schema_version") == "chem_compute_real_run_status.v1":
        # Full transport projections remain available to internal consumers and full receipts.
        return {k: v for k, v in payload.items() if k not in {
            "scheduler", "progress", "monitor_snapshot", "scheduler_observation",
        }}
    if payload.get("contract_version") != PROJECT_FACADE_CONTRACT_VERSION or payload.get(
        "execution_mode"
    ) not in {"assist", "reproducible"}:
        return dict(payload)
    status = payload.get("status")
    if (
        payload.get("action") == "status"
        and payload.get("job_summary")
        and not payload.get("intermediate_observation_status")
    ):
        receipt = {
            k: payload[k]
            for k in (
                "contract_version",
                "action",
                "status",
                "run_id",
                "backend",
                "source_mode",
                "execution_mode",
                "execution_allowed",
                "execute_requested",
                "execution_performed",
                "can_promote_to_success",
                "task_id",
                "engine",
                "job_id",
                "observed_at",
                "scheduler_terminal_confirmed",
                "status_evidence_blockers",
                "status_evidence_complete",
                "accounting_unavailable",
                "monitoring_evidence_status",
                "job_summary",
                "quality_status",
                "blockers",
                "warnings",
                "scientific_warnings",
                "next_call",
                "task_record_ref",
                "recording_error",
                "persistence_status",
                "retry_permitted",
                "next_action",
                "launch_evidence",
                "neb_progress",
            )
            if k in payload
        }
        details = payload.get("details") or {}
        if pending_result(payload):
            for key in ("reason", "failure_reason", "next_step"):
                if key in payload:
                    receipt[key] = payload[key]
            observation = {
                k: details[k] for k in (
                    "status_evidence_complete", "status_evidence_blockers", "monitoring_evidence_status",
                    "target_status", "target_call_status", "target_error",
                ) if details.get(k) is not None
            }
            if observation:
                receipt["details"] = observation
        diagnosis = details.get("failure_diagnosis")
        if diagnosis:
            receipt["failure_diagnosis"] = {
                k: diagnosis[k]
                for k in (
                    "reason",
                    "failure_domain",
                    "failure_class", "phase", "signal_counts", "first_observed_signal",
                    "signal_scan_complete", "scheduler_exit_code", "possible_mpi_cleanup", "recovery",
                    "startup",
                    "recommendation",
                    "next_action",
                    "status",
                    "observations",
                    "log_observation",
                    "root_cause_confirmed",
                    "retry_performed",
                )
                if k in diagnosis
            }
        return receipt
    if payload.get("action") == "submit":
        # A reused job ID also occurs on failed terminal jobs and uncertain
        # submissions. Keep the recovery instructions in those receipts.
        if mcp_business_result_status(payload) != "ok":
            return dict(payload)
        reused = payload.get("submission_reused") is True
        if payload.get("job_id") and (status in {"submitted", "already_running"} or reused):
            receipt = {key: payload[key] for key in ("status", "task_id", "job_id")}
            submission = (payload.get("details") or {}).get("submission") or {}
            if payload.get("engine") == "vasp":
                receipt.update({key: submission[key] for key in _VASP_NODE_SELECTION if key in submission})
            if submission.get("submitted_script_sha256"):
                receipt.update({k: submission[k] for k in (
                    "submitted_script_sha256", "script_sha256", "input_sha256",
                ) if k in submission})
            if payload.get("persistence_status") == "failed" or payload.get("recording_error"):
                receipt.update(
                    {
                        key: payload[key]
                        for key in (
                            "persistence_status",
                            "recording_error",
                            "scheduler_accepted",
                            "scheduler_request_sent",
                            "retry_permitted",
                            "next_action",
                            "run_id",
                            "scheduler_terminal_confirmed",
                            "task_record_ref",
                        )
                        if key in payload
                    }
                )
            if reused and status != "already_running":
                receipt["submission_reused"] = True
            monitor = payload.get("background_monitor")
            if isinstance(monitor, dict) and (monitor.get("status") or monitor.get("monitor_id")):
                receipt["background_monitor"] = {
                    key: monitor[key] for key in ("status", "monitor_id", "monitor_authority") if key in monitor
                }
                reason = monitor.get("reason")
                if monitor.get("status") in {"failed", "skipped"} and isinstance(reason, str):
                    receipt["background_monitor"]["reason"] = reason.split("\n", 1)[0][:160]
            return receipt
        if payload.get("engine") == "ml" and (
            (payload.get("execution_performed") and status in {"ok", "completed"})
            or (
                reused and status == "completed" and isinstance(payload.get("result_summary"), dict)
            )
        ):
            receipt = {
                key: payload[key]
                for key in ("status", "task_id", "result_summary")
                if key in payload
            }
            if reused:
                receipt["submission_reused"] = True
            return receipt
    if payload.get("parse_requested") is True and status == "ok":
        return _project_collect_parse_receipt(payload)
    return dict(payload)


def mcp_success_call_result(
    payload: JsonDict,
    *,
    full_receipt: bool = False,
    summarize_discovery_text: bool = False,
    summarize_local_read_text: bool = False,
) -> mcp_types.CallToolResult:
    project_receipt = _full_project_receipt if full_receipt else _compact_project_receipt
    structured_content = project_receipt(payload)
    if payload.get("contract_version") == "chem.mcp.invocation.v1":
        result = payload.get("result")
        if isinstance(result, dict):
            structured_content["result"] = project_receipt(result)
    if (
        not full_receipt
        and structured_content.get("contract_version") == PROJECT_FACADE_CONTRACT_VERSION
        and payload.get("engine") in {"vasp", "gaussian", "orca", "md", "gromacs", "ml"}
        and payload.get("execution_mode") in {"assist", "reproducible"}
    ):
        details = structured_content.get("details") or {}
        if payload.get("action") == "submit" and isinstance(details.get("submission"), dict):
            structured_content["details"] = {
                **details,
                "submission": _compact_vasp_submission_receipt(details["submission"]),
            }
        if payload.get("action") == "status" and details:
            structured_content["details"] = _compact_vasp_status_receipt(details)
        stages = payload.get("prepare_stages")
        if payload.get("action") == "prepare" and isinstance(stages, dict):
            summary = {
                key: stages[key]
                for key in (
                    "local_bundle_dir",
                    "remote_workdir",
                    "readback_verified",
                    "candidate_source",
                    "selected_structure",
                    "local_potcar_source",
                    "remote_potcar_source",
                    "local_potcar_identity",
                    "resource_plan",
                )
                if key in stages
            }
            for key in (
                "remote_staging",
                "remote_potcar_generation",
                "local_generation",
                "local_check",
            ):
                stage = stages.get(key)
                if isinstance(stage, dict):
                    summary[key] = {
                        field: stage[field]
                        for field in (
                            "status",
                            "blockers",
                            "problems",
                            "readback_verified",
                            "files_written",
                            "reused_existing_inputs",
                            "selective_dynamics_policy",
                            "incar_template_version",
                            "missing_incar_parameter_reasons",
                            "potcar_sha256",
                            "potential_family",
                            "potential_mapping",
                        )
                        if field in stage
                    }
            if isinstance(stages.get("neb_review"), dict):
                review = stages["neb_review"]
                summary["neb_review"] = {
                    key: review[key] for key in ("status", "path_sha256", "blockers", "warnings") if key in review
                }
            if isinstance(stages.get("submission_preflight"), dict):
                summary["submission_preflight"] = _compact_vasp_submission_receipt(
                    stages["submission_preflight"]
                )
            structured_content["prepare_stages"] = summary
    stage_fields = {
        "stage_response",
        "source_mode",
        "execution_requested",
        "execution_performed",
        "files_written",
        "process_started",
        "scheduler_accepted",
        "execution_completed",
        "output_collected",
        "output_parsed",
        "integrity_passed",
        "scientific_qualification_passed",
        "evidence_recorded",
        "claim_release_allowed",
    }
    if stage_fields.intersection(structured_content):
        # Summaries omit evidence fields. Derive the stage from the same
        # original facts for compact and full receipts.
        structured_content["stage_response"] = stage_response_projection(payload)
    rich_content = structured_content.pop("__mcp_content__", ())
    nested_result = structured_content.get("result")
    if isinstance(nested_result, dict) and "__mcp_content__" in nested_result:
        nested_result = dict(nested_result)
        nested_rich_content = nested_result.pop("__mcp_content__")
        structured_content["result"] = nested_result
        rich_content = (*rich_content, *nested_rich_content)
    text_payload = structured_content
    if (
        summarize_discovery_text
        and structured_content.get("contract_version") == "chem.mcp.discovery.v1"
    ):
        text_fields = (
            "contract_version",
            "status",
            "tool_count",
            "schema_version",
            "not_modified",
            "empty_reason",
            "error",
            "unavailable_servers",
        )
        text_payload = {
            key: structured_content[key]
            for key in text_fields
            if structured_content.get(key) is not None
        }
        # tool_count counts only rows sent in full. A zero can still require
        # restoring held rows or dropping a previously cached definition.
        if reused := structured_content.get("reused_tools"):
            text_payload["reused_tool_count"] = len(reused)
        if invalidated := structured_content.get("invalidated_tools"):
            text_payload["invalidated_tool_count"] = len(invalidated)
        text_payload["full_result"] = "structuredContent"
        text_payload["full_text"] = (
            'Repeat with text_mode="full" and omit conditional versions to fetch all selected rows.'
        )
        for key in ("correction_call", "retry_call", "next_call"):
            if key in structured_content:
                text_payload[key] = structured_content[key]
    elif (
        summarize_local_read_text
        and structured_content.get("contract_version") == "chem.mcp.invocation.v1"
        and structured_content.get("result_status") in {"ok", "partial"}
    ):
        text_payload = {
            key: structured_content[key]
            for key in (
                "contract_version",
                "status",
                "server",
                "canonical_tool",
                "run_id",
                "call_status",
                "result_status",
                "stage_response",
                "selection",
                "can_promote_to_success",
            )
            if key in structured_content
        }
        result = structured_content.get("result") or {}
        if isinstance(result.get("items"), list):
            if "execution_cache_available" in result:
                text_payload["execution_cache_available"] = result["execution_cache_available"]
            items = result["items"]
            text_payload["item_count"] = len(items)
            text_payload["reused_count"] = sum(row.get("result_reused", False) for row in items)
            if reused_execution := sum(row.get("execution_reused", False) for row in items):
                text_payload["execution_reused_count"] = reused_execution
            if failed_ids := set(result.get("unsuccessful_ids", ())):
                text_payload["unsuccessful_items"] = [
                    row for row in items if row["id"] in failed_ids
                ]
        # A non-batch partial response keeps its original diagnostic shape.
        if structured_content["result_status"] == "ok" or "unsuccessful_items" in text_payload:
            text_payload["full_result"] = "structuredContent"
            text_payload["full_text"] = (
                'Repeat with text_mode="full" for JSON text. Omit fields and known_result_versions '
                "for every result field, or include only the batch IDs you need."
            )
        else:
            text_payload = structured_content
    content: list[mcp_types.ContentBlock] = [
        mcp_types.TextContent(
            type="text",
            text=json.dumps(text_payload, ensure_ascii=False, separators=(",", ":")),
        )
    ]
    for item in rich_content:
        if not isinstance(item, dict):
            raise TypeError("MCP rich content items must be objects")
        content_type = item.get("type")
        if content_type == "text":
            content.append(mcp_types.TextContent.model_validate(item))
        elif content_type == "image":
            content.append(mcp_types.ImageContent.model_validate(item))
        else:
            raise ValueError(f"unsupported MCP rich content type: {content_type!r}")
    return mcp_types.CallToolResult(
        content=content,
        structuredContent=structured_content,
        isError=False,
    )


def project_local_batch_versions(
    payload: JsonDict,
    *,
    known: dict[str, str],
    binding: str,
    project_roots: dict[str, str | None],
) -> JsonDict:
    """Leave invocation metadata fresh and reference only verified, client-held bodies."""
    result = payload.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("items"), list):
        return payload
    items = []
    for item in result["items"]:
        body = item.get("result")
        if (
            item.get("status") == "ok"
            and item.get("result_status", "ok") == "ok"
            and (item.get("handler_executed") or item.get("execution_reused"))
            and isinstance(body, dict)
            and mcp_business_result_status(body) not in {"partial", "blocked", "failed"}
        ):
            try:
                identity = [binding, project_roots.get(item["id"]), item["id"]]
                if "server" in item:
                    identity.extend((item["server"], item["tool"]))
                encoded = json.dumps(
                    [*identity, body],
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ).encode()
            except (TypeError, ValueError, RecursionError):
                items.append(item)
                continue
            version = hashlib.sha256(encoded).hexdigest()
            item = dict(item, result_version=version)
            if known.get(item["id"]) == version:
                item.update(result=None, result_reused=True)
        items.append(item)
    return dict(payload, result=dict(result, items=items))


def _compact_vasp_status_receipt(details: JsonDict) -> JsonDict:
    summary = {
        key: value
        for key, value in details.items()
        if key not in {"scheduler", "monitor_snapshot", "progress"}
    }
    progress = details.get("progress")
    if isinstance(progress, dict):
        observed = progress.get("result")
        observed = observed if isinstance(observed, dict) else progress
        summary["progress"] = {
            key: observed[key]
            for key in (
                "status",
                "snapshot_id",
                "ionic_steps",
                "electronic_steps",
                "blockers",
            )
            if key in observed
        }
        tasks = observed.get("tasks")
        if isinstance(tasks, list):
            summary["progress"]["tasks"] = [
                {
                    key: task[key]
                    for key in (
                        "workdir",
                        "status",
                        "path_status",
                        "progress",
                        "fatal_markers",
                        "warning_classes",
                        "error",
                    )
                    if key in task
                }
                for task in tasks
                if isinstance(task, dict)
            ]
    return summary


def stage_response_projection(payload: object) -> JsonDict:
    """Attach the shared conservative stage fields to an MCP payload."""
    return stage_response_from_payload(payload)


def _project_collect_parse_receipt(payload: JsonDict) -> JsonDict:
    receipt = {
        key: payload[key]
        for key in (
            "contract_version",
            "action",
            "status",
            "engine",
            "task_id",
            "backend",
            "source_mode",
            "files_written",
            "collect_executed",
            "analysis_id",
            "task_record_ref",
            "calculation_id",
            "output_origin",
            "execution_mode",
            "run_id",
            "execute_requested",
            "execution_allowed",
            "execution_performed",
            "parse_requested",
            "scientific_warnings",
            "can_promote_to_success",
            "output_collected",
            "output_parsed",
            "parse_reused",
            "parse_seconds",
        )
        if key in payload
    }
    collection = payload.get("vasp_collection") or payload.get("gaussian_collection")
    if isinstance(collection, dict):
        receipt["collection"] = {
            "status": collection.get("collection_status"),
            "artifact_count": len(collection.get("artifacts") or []),
            "local_dir": collection.get("local_dir"),
        }
    analysis = payload.get("analysis_result")
    if isinstance(analysis, dict):
        receipt["analysis_result"] = {
            key: analysis[key]
            for key in (
                "status",
                "parser_status",
                "analysis_kind",
                "energy_ev",
                "max_force_ev_per_ang",
                "scalar_scope",
                "normal_termination",
                "error_termination",
                "last_scf_energy_hartree",
                "energy_scope",
                "frequency_count",
                "imaginary_frequency_count",
                "failure_class",
                "suggested_next_action",
                "diagnostic_summary",
                "parse_reused",
                "parse_seconds",
            )
            if key in analysis
        }
        selection = analysis.get("energy_selection")
        if isinstance(selection, dict):
            receipt["analysis_result"]["energy_selection"] = {
                k: selection[k] for k in ("label", "unit", "kind") if isinstance(selection.get(k), str)
            }
        convergence = analysis.get("convergence")
        if isinstance(convergence, dict) and "status" in convergence:
            receipt["analysis_result"]["convergence"] = convergence["status"]
        images = analysis.get("images")
        if isinstance(images, list):
            receipt["analysis_result"]["image_count"] = len(images)
        parameters = payload.get("parser_parameters")
        if isinstance(parameters, dict) and parameters.get("analysis_kind"):
            receipt["analysis_result"].setdefault("analysis_kind", parameters["analysis_kind"])
        if receipt["analysis_result"].get("analysis_kind") == "dos" or "plot_data" in analysis:
            available = bool(analysis.get("plot_data"))
            receipt["analysis_result"]["plot_data_available"] = available
            reference = payload.get("task_record_ref")
            if available and payload.get("project_root") and str(reference).startswith("chem-task://"):
                receipt["details_call"] = {
                    "tool": "chem_compute_project_tasks",
                    "arguments": {
                        "project_root": payload["project_root"], "record_ref": reference, "view": "full",
                    },
                }
    return receipt
