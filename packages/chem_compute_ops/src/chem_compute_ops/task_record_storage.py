"""Database task references and compact changes for the existing durable store."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from typing import Any, cast

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ops.output_identity import safe_output_name

# Physical identifiers shared by writers, workers, discovery and reconciliation.
# Changing any address in isolation can hide an active job or defeat its lock.
DB_SCHEMA = "chem_compute_daily"
TASK_DIRECTORY = "daily-tasks"
TASK_SCOPE = "daily_task"
EXECUTION_SCOPE = "daily_execution"
IMPORTED_EVENT_SCOPE = "daily_task_legacy_event"
IMPORTED_FILE_SCOPE = "daily_task_legacy_file"
IMPORTED_BLOB_SCOPE = "daily_task_legacy_blob"
SUBMIT_LOCK = ".chem-compute-daily-submit.lock"

EVENT_SCHEMA = "chem.compute.task-event.v2"
_REF = re.compile(
    r"chem-task://([a-f0-9]{64})/([A-Za-z0-9][A-Za-z0-9_.-]{0,127})(?:/([a-f0-9]{32}))?"
)


def task_record_ref(record: JsonDict, *, current: bool = False) -> str:
    root = f"chem-task://{record['project_root_sha256']}/{record['task_id']}"
    return root if current else root + "/" + record["event_id"]


def task_record_receipt(reference: str) -> JsonDict:
    """Only real legacy/exported files are described as paths."""
    return {
        "task_record_ref" if reference.startswith("chem-task://") else "task_record_path": reference
    }


def compact_analysis_payload(result: JsonDict) -> JsonDict:
    """Keep scientific arrays once; redundant wrappers reference that object."""
    analysis = result.get("analysis_result")
    primary = result.get("result")
    if not isinstance(analysis, dict) or not analysis:
        if isinstance(primary, dict) and (result.get("details") or {}).get("analysis") == primary:
            return {**result, "details": {**result["details"], "analysis": {"$ref": "#/result"}}}
        return result

    def deduplicate(value: Any) -> Any:
        if isinstance(value, dict):
            if value == analysis:
                return {"$ref": "#/analysis_result"}
            return {key: deduplicate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [deduplicate(item) for item in value]
        return value

    output = {key: value if key == "analysis_result" else deduplicate(value)
              for key, value in result.items()}
    if isinstance(primary, dict) and (result.get("details") or {}).get("analysis") == primary:
        output["details"] = {**output["details"], "analysis": {"$ref": "#/result"}}
    return output


def observation_failed(action: str, result: JsonDict) -> bool:
    """A missing process exit or partial native checkpoint can still be observed."""
    status = result.get("status")
    if status == "unknown" and action == "monitor":
        snapshot = result.get("monitor_snapshot") or {}
        if (snapshot.get("state") == "exit_unconfirmed"
                or snapshot.get("source") == "openmm_native_checkpoints"):
            return False
    return status in {"unknown", "blocked", "error"}


def collection_selection(record: JsonDict) -> list[str]:
    """Scope of the verified output, including older receipt-only records."""
    if not record.get("output_identity") or record.get("output_origin") != "collected":
        return []
    names = record.get("selected_artifacts")
    if names is None:
        receipt = (record.get("operation_results") or {}).get("collect")
        if not isinstance(receipt, dict) or receipt.get("output_identity") != record["output_identity"]:
            return []
        names = receipt.get("selected_artifacts")
    return list(names) if isinstance(names, list) and all(isinstance(name, str) for name in names) else []


def _incomplete_download(receipt: JsonDict, collection: JsonDict) -> bool:
    """An interrupted read can have a nonzero exit instead of a timeout.
    Do not retry generic transport, permission or integrity failures.
    """
    transfers = collection.get("transfers")
    blockers = receipt.get("blockers") or []
    if not isinstance(transfers, list):
        return False
    for item in transfers:
        if (not isinstance(item, dict) or item.get("name") not in collection["expected"]
                or item.get("retryable") is not True or item.get("verified") is not False):
            continue
        name = item["name"]
        if (item.get("status") == "interrupted" and item.get("failure_class") == "incomplete_download"
                and f"vasp_artifact_transfer_failed:{name}" in blockers):
            return True
        # Source resolution can time out after other artifacts were verified
        # but before the next download starts. Keep its original parse scope.
        if (item.get("status") == "timeout" and item.get("next_action") == "retry_collection"
                and name in (collection.get("unverified") or []) and not collection.get("missing")
                and f"remote_artifact_resolution_timeout:{name}" in blockers
                and all(isinstance(t, dict) and (t.get("verified") is True or t.get("status") == "deferred"
                        or t.get("retryable") is True) for t in transfers)):
            return True
    return False


def interrupted_vasp_analysis(record: JsonDict) -> JsonDict:
    """Combined collect/parse was interrupted before parsing. Never infer output identity."""
    if record.get("output_identity"):
        return {}
    receipt = (record.get("operation_results") or {}).get("analyze")
    context = record.get("context") or {}
    if (context.get("engine") != "vasp" or context.get("backend") != "remote"
            or not isinstance(receipt, dict) or receipt.get("task_id") != record.get("task_id")
            or receipt.get("output_identity") or receipt.get("status") != "blocked"):
        return {}
    collection = receipt.get("vasp_collection")
    if (not isinstance(collection, dict) or not collection.get("remote_workdir")
            or collection["remote_workdir"] != context.get("remote_workdir")
            or collection.get("collection_status") != "failed"
            or not isinstance(collection.get("transfer_summary"), dict)):
        return {}
    expected = collection.get("expected")
    names = interrupted_artifact_names({"vasp_collection": collection})
    current = record.get("action") == "analyze" and record.get("status") == "blocked"
    if not current and (not record.get("pending_analysis_run_id")
                        or record["pending_analysis_run_id"] != receipt.get("run_id")
                        or sorted(names) != record.get("incomplete_collection")):
        return {}
    if (not names or not isinstance(expected, list) or len(names) != len(expected)
            or not (_incomplete_download(receipt, collection)
                    or any(f"vasp_artifact_transfer_timeout:{name}" in (receipt.get("blockers") or [])
                           for name in names))):
        return {}
    return collection


def matching_vasp_collection(record: JsonDict) -> JsonDict:
    """An old operation can survive a change of calculation or output selection."""
    if combined := interrupted_vasp_analysis(record):
        return combined
    receipt = (record.get("operation_results") or {}).get("collect") or {}
    context = record.get("context") or {}
    identity = record.get("output_identity")
    if (context.get("engine") != "vasp" or context.get("backend") != "remote"
            or not isinstance(receipt, dict)
            or receipt.get("task_id") != record.get("task_id")):
        return {}
    collection = receipt.get("vasp_collection") or {}
    if (not isinstance(collection, dict) or not collection.get("remote_workdir")
            or collection["remote_workdir"] != context.get("remote_workdir")):
        return {}
    if identity:
        if (record.get("output_origin") != "collected" or receipt.get("output_identity") != identity
                or not isinstance(collection.get("transfer_summary"), dict)):
            return {}
    else:
        # No file identity can bind a probe that never reached the first file.
        # Only the current blocked read, or its same-attempt pending scope,
        # may carry it across reconciliation. Never revive an old operation.
        expected = collection.get("expected")
        if (receipt.get("output_identity") or receipt.get("status") != "blocked"
                or collection.get("collection_status") != "failed" or collection.get("artifacts") != []
                or not expected or not isinstance(expected, list)
                or not all(isinstance(name, str) for name in expected)
                or not ((record.get("action") == "collect" and record.get("status") == "blocked")
                        or sorted(expected) == record.get("incomplete_collection"))
                or not (_incomplete_download(receipt, collection) or any(str(code).partition(":")[0] in {
                    "remote_workdir_resolution_failed", "remote_artifact_resolution_timeout",
                    "remote_artifact_missing", "vasp_artifact_transfer_timeout",
                } for code in receipt.get("blockers") or []))):
            return {}
    return collection


def incomplete_collection_names(record: JsonDict) -> set[str]:
    """Restore the expected set, including partial receipts written before it was persisted."""
    neb = (record.get("context") or {}).get("task_family") == "neb"
    if "incomplete_collection" in record:
        pending = set(record["incomplete_collection"]) | set(interrupted_vasp_analysis(record).get("expected", []))
        # Older partial NEB events saved only flat names (often just INCAR).
        # Recover numbered paths only from the matching failed transfer.
        if neb:
            band = matching_vasp_collection(record)
            if band.get("collection_status") == "failed":
                pending.update(interrupted_artifact_names({"vasp_collection": band}, neb=True))
        return pending
    identity = record.get("output_identity")
    vasp = matching_vasp_collection(record)
    if vasp.get("collection_status") == "failed":
        return set(identity or {}) | interrupted_artifact_names({"vasp_collection": vasp}, neb=neb)
    if not identity:
        return set()
    receipt = (record.get("operation_results") or {}).get("collect")
    if (not isinstance(receipt, dict) or receipt.get("collection_status") != "partial"
            or receipt.get("output_identity") != identity):
        return set()
    return set(identity) | interrupted_artifact_names(receipt)


def interrupted_artifact_names(receipt: JsonDict, *, neb: bool = False) -> set[str]:
    """Combined analysis and older collectors can carry only named failures."""
    collection = receipt.get("collection")
    expected = collection.get("expected_names") if isinstance(collection, dict) else None
    names = list(expected) if isinstance(expected, list) else []
    vasp = receipt.get("vasp_collection")
    images: set[str] = set()
    if isinstance(vasp, dict) and isinstance(vasp.get("expected"), list):
        names.extend(vasp["expected"])
        if neb:
            images = {n for n in vasp["expected"] if safe_output_name(n) and "/" in n}
    for blocker in receipt.get("blockers") or []:
        reason, _, name = str(blocker).partition(":")
        if reason in {
            "artifact_transfer_failed", "artifact_transfer_hash_mismatch",
            "artifact_publication_failed", "collected_output_conflict",
        }:
            names.append(name)
    return images | {name for name in names if safe_output_name(name) and "/" not in name}


def compact_operation_payload(result: JsonDict) -> JsonDict:
    output = compact_analysis_payload(result)
    collection = output.get("collection")
    if isinstance(collection, dict) and isinstance(output.get("artifacts"), list) and collection.get("artifacts") == output["artifacts"]:
        output = {**output, "collection": {**collection, "artifacts": {"$ref": "#/artifacts"}}}
    return output


def project_result_receipt(result: JsonDict) -> JsonDict:
    """Bound default host replies after persistence and projection consumed data."""
    reference = result.get("task_record_ref")
    if not isinstance(reference, str) or not reference.startswith("chem-task://"):
        return result
    result = compact_operation_payload(result)
    omitted = [False]

    def summarize(value: Any, path: str) -> Any:
        if isinstance(value, str) and len(value.encode("utf-8")) > 2000:
            omitted[0] = True
            return {"bytes": len(value.encode("utf-8")), "record_ref": reference, "json_pointer": path}
        if isinstance(value, list) and len(value) > 12:
            omitted[0] = True
            return {"count": len(value), "record_ref": reference, "json_pointer": path}
        if isinstance(value, dict):
            return {key: summarize(item, path + "/" + key.replace("~", "~0").replace("/", "~1"))
                    for key, item in value.items()}
        if isinstance(value, list):
            return [summarize(item, path + "/" + str(index)) for index, item in enumerate(value)]
        return value

    output = dict(result)
    for key in ("analysis_result", "result", "details", "artifacts", "collection", "visualization_structures"):
        if key in output:
            output[key] = summarize(output[key], "/operation_results/" + str(result.get("action")) + "/" + key)
    if omitted[0]:
        output["details_call"] = {"tool": "chem_compute_project_tasks", "arguments": {
            "project_root": result.get("project_root"), "record_ref": reference, "view": "full"}}
    return output


def parse_task_record_ref(reference: str, project_root: str) -> tuple[str, str | None]:
    match = _REF.fullmatch(reference)
    if not match or match[1] != hashlib.sha256(project_root.encode()).hexdigest():
        raise ValueError("task_record_project_mismatch")
    return match[2], match[3]


def record_changes(
    previous: JsonDict, record: JsonDict, prefix: tuple[str, ...] = ()
) -> list[JsonDict]:
    """Keep changed leaves; unchanged plans, input text and receipts are omitted."""
    changes = []
    for key in sorted(previous.keys() | record.keys()):
        path = [*prefix, key]
        if key not in record:
            changes.append({"path": path, "remove": True})
        elif key not in previous or previous[key] != record[key]:
            if isinstance(previous.get(key), dict) and isinstance(record[key], dict):
                changes.extend(record_changes(previous[key], record[key], tuple(path)))
            else:
                changes.append({"path": path, "value": deepcopy(record[key])})
    return changes


def apply_record_changes(record: JsonDict, changes: list[JsonDict]) -> JsonDict:
    output = deepcopy(record)
    for change in changes:
        path = change["path"]
        target = output
        for key in path[:-1]:
            target = target.setdefault(key, {})
        if change.get("remove"):
            target.pop(path[-1], None)
        else:
            target[path[-1]] = deepcopy(change["value"])
    return output


def task_event(record: JsonDict, previous: JsonDict) -> JsonDict:
    ignored = {"last_observation", "last_observation_attempt", "last_queried_at_ns", "repeat_count", "last_repeated_at_ns"}
    old = {key: value for key, value in previous.items() if key not in ignored}
    new = {key: value for key, value in record.items() if key not in ignored}
    return {
        "version": EVENT_SCHEMA,
        "task_id": record["task_id"],
        "event_id": record["event_id"],
        "recorded_at_ns": record["recorded_at_ns"],
        "action": record["action"],
        "status": record["status"],
        "previous_event_id": previous.get("event_id"),
        "changes": record_changes(old, new),
    }


def meaningful_task_change(previous: JsonDict, record: JsonDict, result: JsonDict) -> bool:
    if not previous:
        return True
    action = record["action"]
    # Every executed attempt remains separate, including failures with equal text.
    if action not in {"status", "reconcile", "prepare", "submit", "submit_intent", "collect"} and not (
        action == "analyze" and result.get("analysis_reused") is True
    ):
        return True
    if action in {"submit", "submit_intent"} and (
        record.get("submission_uncertain")
        or result.get("submit_executed")
        or result.get("submission_performed")
        or result.get("submission_attempted")
        or (result.get("details", {}).get("submission") or {}).get("submission_attempted")
    ):
        return True
    fields = (
        "status",
        "context",
        "job_ids",
        "scheduler_identity",
        "local_run_id",
        "local_process_status",
        "local_terminal_confirmed",
        "local_exit",
        "input_identity",
        "output_identity",
        "incomplete_collection",
        "selected_artifacts",
        "analysis_id",
        "scheduler_terminal_confirmed",
        "scheduler_terminal_states",
        "scheduler_exit_conflicts",
        "scheduler_failure_stage",
        "submission_uncertain",
        "lifecycle_stage",
        "blockers",
        "warnings",
        "failure_diagnosis",
        "assessment",
        "preparation_plan",
        "task_intent",
        "input_revision",
    )
    return any(previous.get(key) != record.get(key) for key in fields)


def stored_result(result: JsonDict) -> JsonDict:
    """Retain operation context while redacting credentials and raw diagnosis logs."""

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: "[redacted]"
                if re.search(
                    r"(?i)(password|secret|^(authorization|token)$|access[_-]?token|refresh[_-]?token|api[_-]?key)",
                    key,
                )
                and not isinstance(item, (dict, list))
                else clean(item)
                for key, item in value.items()
                if not key.startswith("_")
            }
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, str):
            return re.sub(
                r"(?i)\b(password|secret|token|authorization|access[_ -]?token|refresh[_ -]?token|api[_ -]?key)\b\s*[:=]\s*[^,;\s]+",
                r"\1=[redacted]",
                value,
            )
        return value

    return cast(dict[str, Any], clean(result))


def scheduler_member_fields(jobs: list[str], observation: JsonDict) -> JsonDict:
    """Project a single recorded Slurm sample, never infer siblings from the first job."""
    if len(jobs) < 2:
        return {}
    from chem_compute_core.slurm_queue import SLURM_TERMINAL_STATES

    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    ids = list(map(str, jobs))
    observed = observation.get("job_ids")
    order = list(map(str, observed)) if isinstance(observed, list) else []
    states = observation.get("scheduler_states")
    scoped = len(set(ids)) == len(ids) == len(order) and set(ids) == set(order)
    # A partial observation is globally unverified. Only its individually
    # confirmed slots are useful, and only alongside the same keyed raw rows.
    vector = isinstance(states, list) and len(states) == len(order)
    by_id = dict(zip(order, states, strict=True)) if vector else {}
    verified = observation.get("scheduler_identity_verified")
    scoped = scoped and (states is None or vector) and (
        verified is True or (verified is False and vector and "UNKNOWN" in states)
    )
    snapshot = (observation.get("scheduler") or {}).get("jobs") or {}
    lookup = snapshot.get("lookup_by_job") or {}
    errors = snapshot.get("errors_by_job") or {}
    members = []
    for job in ids:
        row = lookup.get(job)
        state = confirmed_slurm_state(row)
        confirmed = bool(
            scoped and isinstance(row, dict) and state and state != "UNKNOWN" and job not in errors
            and str(row.get("JobId") or row.get("JobID") or job) == job
            and by_id.get(job, state) == state
        )
        terminal = confirmed and (state in SLURM_TERMINAL_STATES or state == "PREEMPTED")
        diagnostic: dict[str, str] = {}
        if terminal and state != "COMPLETED" and isinstance(row, dict):
            # Project only compact scheduler codes from this confirmed row,
            # never sibling logs, arbitrary messages or resource snapshots.
            reason = row.get("Reason")
            if (isinstance(reason, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", reason)
                    and reason.lower() not in {"none", "unknown"}):
                diagnostic["reason"] = reason
            exit_code = row.get("ExitCode")
            if isinstance(exit_code, str) and re.fullmatch(r"[0-9]{1,10}:[0-9]{1,10}", exit_code):
                diagnostic["exit_code"] = exit_code
        members.append({
            "job_id": job,
            "state": state if confirmed else "UNKNOWN",
            "observation": "confirmed" if confirmed else "unverified" if row else "unobserved",
            "terminal": terminal,
            **diagnostic,
        })
    return {"members": members}
