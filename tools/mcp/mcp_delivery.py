"""Bound agent-visible MCP results after execution. References are read-only, never replay tokens."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from threading import Lock

import mcp.types as types
from mcp_results import (
    SCHEDULER_EXIT_FIELDS,
    mcp_business_result_status,
    pending_result,
    submission_diagnostics,
    unevaluated_layers,
)

# The host truncated ~40 kB text outputs in long monitoring sessions. Leave space
# for SDK envelopes, JSON escaping and combining a couple of short observations.
WIRE_LIMIT = 24 * 1024
_MAX_DOCUMENT = 64 * 1024 * 1024
_MAX_DISK = 128 * 1024 * 1024
# Leave room for the envelope, two copies of the selection path and the continuation.
_CHUNK_BYTES = 14 * 1024
_MEMORY: OrderedDict[str, bytes] = OrderedDict()
# Keep only immutable JSON text, never the full parsed graph of a large batch.
_Selection = tuple[str, str, str | None, str | None]
_SELECTIONS: OrderedDict[tuple, _Selection] = OrderedDict()
_MAX_SELECTION_MEMORY = 16 * 1024 * 1024
_SUBMISSION_EVIDENCE = (
    "target_result_status", "scheduler_job_id", "scheduler_submit_attempted",
    "scheduler_submission_confirmed", "scheduler_submit_outcome_known",
    "resubmission_permitted", "submitted_script_sha256",
)
_LOCK = Lock()
_REF = re.compile(r"[0-9a-f]{64}")
_READ = "chem_compute_call_tool"


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _key(data: bytes) -> str:
    from mcp_discovery import _schema_scope

    digest = hashlib.sha256(_schema_scope().encode())
    digest.update(data)
    return digest.hexdigest()


def _directory() -> Path | None:
    root = Path(os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT") or ".")
    if not root.is_absolute() or os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        return None
    directory = root / "mcp-replies"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        return None
    return directory


def _prune(directory: Path, current: str) -> None:
    entries = []
    used = 0
    for path in directory.glob("*.json.gz"):
        if not _REF.fullmatch(path.name[:-8]):
            continue
        with suppress(OSError):
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid():
                used += info.st_size
                if path.name != current:
                    entries.append((info.st_mtime_ns, path, info.st_size))
    count = len(entries) + 1
    for _, path, size in sorted(entries):
        if count <= 256 and used <= _MAX_DISK:
            break
        with suppress(OSError):
            path.unlink()
            count -= 1
            used -= size


def _save(body: bytes) -> tuple[str | None, str]:
    if len(body) > _MAX_DOCUMENT:
        return None, "document_too_large"
    key = _key(body)
    compressed = gzip.compress(body, compresslevel=1, mtime=0)
    with suppress(OSError):
        directory = _directory()
        if directory:
            target = directory / (key + ".json.gz")
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    stream.write(compressed)
                    stream.close()
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
            with suppress(OSError):
                _prune(directory, target.name)
            return key, "local_cache"
    with _LOCK:
        _MEMORY[key] = compressed
        _MEMORY.move_to_end(key)
        while len(_MEMORY) > 32 or (len(_MEMORY) > 1 and sum(map(len, _MEMORY.values())) > 16 << 20):
            _MEMORY.popitem(last=False)
    return key, "process_only"


class _MissingPath(ValueError):
    def __init__(self, index: int, parent):
        super().__init__("result_path_missing")
        if isinstance(parent, list):
            self.detail = dict(index=index, expected="array_index", length=len(parent))
        else:
            self.detail = dict(index=index, expected="object_key" if isinstance(parent, dict) else "end_of_path")


def _evidence_gap(value: dict[str, object]) -> bool:
    status = str(value.get("status") or "").strip().lower()
    if pending_result(value) or status == "needs_configuration" or submission_diagnostics(value):
        return True
    return status in {"block", "blocked", "partial"} and any(
        key in value for key in (
            "blockers", "reason", "missing", "missing_roots", "missing_inputs",
            "missing_evidence", "unverified_evidence", "retry_labels", "retry_permitted",
        )
    )


def _status_diagnostics(value: object) -> tuple[str, ...]:
    if not isinstance(value, dict):
        return ()
    if _evidence_gap(value):
        return (
            "reason", "reasons", "failure_reason", "error", "required_configuration", "configuration_error",
            "live_probe_performed", "retry", "retry_labels", "missing_roots", "unavailable_inputs",
            "attribution", "scope", "indices_1based", "differences_in_run_order", "near_degeneracy_ev",
            "delta_energy_ev", "near_degenerate", "training_executed", "evaluation_executed",
            "metric_origin", "fitted_layers", "qualification_ceiling",
            "missing", "missing_inputs", "missing_evidence",
            "unverified_evidence", "node_inventory", "mechanism", "mechanism_evidence",
            "gate_status", "scientific_gate_status", "publication_ready", "scientific_qualification_status",
            "monitoring_evidence_status", "status_evidence_blockers",
            "status_evidence_complete", "accounting_unavailable", "scheduler_terminal_confirmed",
            "reconciliation_required_job_ids",
            "remote_scheduler_mutation_executed", "next_action", "retry_permitted",
        )
    if value.get("status") == "ambiguous_frequency_source":
        return ("candidates",)
    if value.get("status") in ("missing_frequencies", "invalid_frequencies"):
        return ("summary",)
    return ()


def _layer_gaps(data: dict[str, object], *, bounded: bool) -> dict[str, object]:
    """Keep the failed layer names and causes without duplicating models or observations."""
    gaps = unevaluated_layers(data)
    receipt = data.get("receipt")
    if not gaps or not isinstance(receipt, dict):
        return {}
    layers = {name: {k: row[k] for k in ("status", "reasons") if k in row} for name, row in gaps.items()}
    details = {"fitted_layers": receipt.get("fitted_layers"), "layers": layers}
    if bounded and len(_json(details).encode()) > 1024:
        return {"unevaluated_layer_count": len(gaps)}
    return {"receipt": details}


def _execution_error(error: object) -> dict[str, object]:
    """The handler may have dispatched work before the lifecycle write failed."""
    if not isinstance(error, dict):
        return {}
    details = error.get("details")
    if not isinstance(details, dict) or details.get("side_effects_may_have_occurred") is not True:
        return {}
    summary = _pick(error, ("code", "retryable"), 128)
    summary["details"] = _pick(details, ("handler_executed", "side_effects_may_have_occurred",
                                        "exception_type", "execution_binding_generated"), 128)
    return summary


def _source_evidence(document: dict[str, object]) -> str | None:
    """Keep the invocation's diagnosis when the selected path starts below it."""
    invocation = document.get("contract_version") == "chem.mcp.invocation.v1"
    body = document.get("result") if invocation else document
    if invocation and document.get("call_status") == "error" and (error := _execution_error(document.get("error"))):
        return _json({"source_result_status": "failed", "source_diagnostics": {"error": error}})
    if not isinstance(body, dict) or (invocation and document.get("call_status") != "ok"):
        return None
    submit = submission_diagnostics(body)
    if not submit and (not invocation or not _evidence_gap(body)):
        return None
    evidence: dict[str, object] = {}
    # An old envelope may predate normalization. Report any disagreement
    # separately so the original bytes, digest and source_status stay intact.
    if submit:
        evidence["source_result_status"] = submit["result_status"]
        # A long blocker list must not displace the no-retry instruction or
        # the conflicting IDs in text clients. The original is still cached.
        submit = _pick(submit, (
            "result_status", "reason", "next_action", "retry_permitted", "resubmission_permitted",
            "reported_job_ids", "blockers_count", *submit,
        ), 1100, budget=1536)
    elif document.get("status") == document.get("result_status") == "ok":
        reviewed = mcp_business_result_status(body)
        if reviewed != "ok":
            evidence["source_result_status"] = reviewed
    diagnostics = _pick(body, (
        "reconciliation_required_job_ids",
        "status", "retry_permitted", "resubmission_permitted", "next_action", "blockers",
        "reason", "failure_reason", "attribution", "retry_labels", "retry", "missing_roots",
        "metric_origin", "training_executed", "evaluation_executed", "warnings",
    ), 384, budget=min(768, 1800 - len(_json(submit).encode())))
    _count_omitted(body, diagnostics)
    if submit:
        diagnostics["submission_diagnostics"] = submit
    evidence["source_diagnostics"] = diagnostics
    return _json(evidence)


def _select(data: bytes, key: str, path: list, fields=None) -> _Selection:
    if len(data) > _MAX_DOCUMENT or _key(data) != key:
        raise ValueError("result_ref_integrity_failed")
    document = json.loads(data)
    body = document.get("result")
    status = document.get("status")
    value = document
    for index, part in enumerate(path):
        if not (
            (isinstance(part, str) and isinstance(value, dict) and part in value)
            or (type(part) is int and isinstance(value, list) and 0 <= part < len(value))
        ):
            raise _MissingPath(index, value)
        value = value[part]
    if fields:
        from chem_compute_core.result_fields import select_result_fields

        if not isinstance(value, (dict, list)):
            raise ValueError("result_fields_require_object_or_array")
        # Keep identifiers, missing evidence and uncertainty beside each selected row.
        selected, selection = select_result_fields(value, fields, {
            "id", "candidate_id", "server", "tool", "call_with", "handler_executed",
            "result_reused", "result_version", "execution_reused", "execution_cache_available",
            "unsuccessful_ids", "missing_count", "SchedulerJobId", "ArrayJobId", "ArrayTaskId",
            *(("target", "scheduler_timezone", *SCHEDULER_EXIT_FIELDS)
              if document.get("canonical_tool") == "remote_job_detail" else ()),
            "status", "call_status", "result_status", "task_id", "job_id", "job_ids", "JobId", "workdir",
            "scientific_gate_status", "publication_ready", "mechanism_evidence", "scientific_qualification_status",
            "source_status", "observed_at", "blockers", "errors", "warnings", "issues", "error",
            "submission_uncertain", "retry_permitted", "execution_performed", "submission_attempted",
            "missing_task_ids", "missing_job_ids", "missing_fields", "missing_evidence", "limitations",
            "scientific_qualification_passed", "can_promote_to_success", "units", "unit",
            "truncated", "completeness", "path_status", "timed_out", "identity", "failure_class",
            "character_limit_reached", "artifact_probe_failed", "wsl_workdir",
            "validation_scope", "scientifically_qualified", "can_promote_to_claim_evidence",
            "deadline_exceeded", "terminal_state", "warning_classes", "fatal_markers", "freshness_status",
            "scheduler_terminal_confirmed", "can_unlock_dependencies", "history_is_authorization",
            "resolved_workdir", "force_source", "energy_source", "ionic_steps_source", "threshold_source",
            "scientific_warnings", "uncertainty", "quality_status", "newer_force_block_incomplete",
            "recording_error", "scheduler_accepted", "scheduler_request_sent", "submission_state",
            "persistence_status", "exit_code", "submission_diagnostics",
            "submission_performed", "next_action", "next_step", *_SUBMISSION_EVIDENCE,
            "source_result_status", "reason", "retry_labels", "unavailable_inputs", "missing_roots",
            *_status_diagnostics(value), *_status_diagnostics(body),
        })
        if isinstance(body, dict) and path in ([], ["result"]):
            gaps = _layer_gaps(body, bounded=False).get("receipt")
            if isinstance(gaps, dict):
                target = selected if path else selected.setdefault("result", {})
                receipt = target.setdefault("receipt", {})
                receipt.setdefault("fitted_layers", gaps["fitted_layers"])
                for name, layer in gaps["layers"].items():
                    receipt.setdefault("layers", {}).setdefault(name, layer)
        value = {"data": selected, "selection": selection}
    raw = _json(value) if path or fields else data.decode()
    return (
        raw, hashlib.sha256(raw.encode() if path or fields else data).hexdigest(),
        status if isinstance(status, str) and len(status) <= 128 else None, _source_evidence(document),
    )


def _version(stream):
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _selection(key: str, path: list, fields=None) -> _Selection:
    from mcp_discovery import _schema_scope
    from mcp_read_cache import _open_owned

    if not isinstance(key, str) or not _REF.fullmatch(key):
        raise ValueError("result_ref_invalid")
    with _LOCK:
        compressed = _MEMORY.get(key)
    if compressed is not None:
        return _select(gzip.decompress(compressed), key, path, fields)
    directory = _directory()
    if not directory:
        raise FileNotFoundError
    # Reopen on every page. Pruning, replacement and revoked permissions must
    # still take effect, even when another client holds the same result ref.
    with os.fdopen(_open_owned(directory / (key + ".json.gz"), os.O_RDONLY), "rb") as stream:
        version = _version(stream)
        identity = (_schema_scope(), key, _json(path), _json(fields), version)
        with _LOCK:
            if identity in _SELECTIONS:
                _SELECTIONS.move_to_end(identity)
                return _SELECTIONS[identity]
        with gzip.GzipFile(fileobj=stream) as zipped:
            data = zipped.read(_MAX_DOCUMENT + 1)
        if _version(stream) != version:
            raise ValueError("result_ref_integrity_failed")
    selected = _select(data, key, path, fields)
    # Small projections of a large receipt are also expensive to inflate and parse.
    # The cache key includes the scope, exact projection and freshly opened file version.
    if len(data) > 8192 and sys.getsizeof(selected[0]) <= _MAX_SELECTION_MEMORY:
        with _LOCK:
            _SELECTIONS[identity] = selected
            _SELECTIONS.move_to_end(identity)
            while len(_SELECTIONS) > 16 or sum(
                sys.getsizeof(item[0]) for item in _SELECTIONS.values()
            ) > _MAX_SELECTION_MEMORY:
                _SELECTIONS.popitem(last=False)
    return selected


def read_result(arguments: dict) -> dict:
    """Select one path or return consecutive JSON text chunks, in Unicode code points."""
    try:
        key = arguments["result_ref"]
        path = arguments.get("result_path", [])
        fields = arguments.get("fields")
        offset = arguments.get("result_offset", 0)
        if (type(offset) is not int or offset < 0 or not isinstance(path, list)
                or len(path) > 24 or len(_json(path).encode()) > 1024):
            raise ValueError("invalid_result_selection")
        if "fields" in arguments and (
            not isinstance(fields, list) or not 1 <= len(fields) <= 32
            or any(not isinstance(f, str) or len(f) > 256 or not re.fullmatch(r"[\w-]+(?:\.[\w-]+){0,7}", f)
                   for f in fields)
            or len(set(fields)) != len(fields) or len(_json(fields).encode()) > 1024
        ):
            raise ValueError("invalid_result_fields")
        raw, digest, status, evidence = _selection(key, path, fields)
        if offset >= len(raw):
            raise ValueError("result_offset_out_of_range")
        result = dict(status="ok", result_ref=key, result_path=path, can_promote_to_success=False)
        if status is not None:
            result["source_status"] = status
        if evidence:
            result.update(json.loads(evidence))
        if not offset and len(raw) <= 8192 and len(raw.encode()) <= 8192:
            return dict(result, value=json.loads(raw))
        chunk = raw[offset:offset + _CHUNK_BYTES]
        # Count the escaped wire representation, but advance in Unicode code points.
        while (size := len(_json(chunk).encode())) > _CHUNK_BYTES + 2:
            chunk = chunk[:len(chunk) * _CHUNK_BYTES // size]
        result.update(json_chunk=chunk, result_offset=offset, total_chars=len(raw),
                      value_sha256=digest)
        if offset + len(chunk) < len(raw):
            result["next_call"] = dict(tool=_READ, arguments=dict(
                result_ref=key, result_path=path, result_offset=offset + len(chunk),
                **({"fields": fields} if fields else {})))
        return result
    except _MissingPath as exc:
        return dict(status="blocked", blockers=[str(exc)], path_error=exc.detail)
    except ValueError as exc:
        return dict(status="blocked", blockers=[str(exc)[:100]])
    except (OSError, EOFError, KeyError, zlib.error):
        return dict(status="blocked", blockers=["result_ref_unavailable"])


_CRITICAL = (
    *_SUBMISSION_EVIDENCE,
    "scheduler_timezone", "estimated_start_time",
    "contract_version", "status", "call_status", "result_status", "source_status", "handler_executed", "server",
    "canonical_tool", "action", "task_id", "engine", "job_id", "job_ids", "run_id", "task_record_ref",
    "submission_uncertain", "submission_attempted", "execution_performed", "scheduler_request_sent",
    "scheduler_accepted", "retry_permitted", "recording_error", "blockers", "error", "warnings",
    "batch_is_native_slurm_array", "reconcile_task_ids", "monitor_recording_failed_task_ids", "failure_policy",
    "scientific_warnings", "scientific_qualification_passed", "observed_at", "source", "units", "unit",
    "next_action", "next_step", "next_call", "counts", "changes", "changes_unavailable", "page_token",
    "next_page_cursor", "next_cursor", "next_offset", "task_version", "tool_count", "schema_version", "not_modified",
    "total", "selected_count", "stage_response", "job_summary", "failed_ids", "unsuccessful_ids",
    "missing_task_ids", "has_more", "previous_token", "issues", "pending_recheck_count", "resume_token",
    "next_observation", "anomaly_jobs", "progress_unavailable", "anomaly_reason_counts", "freshness",
    "deadline_exceeded", "warning_classes", "fatal_markers", "terminal_state", "freshness_status",
    "limitations", "can_unlock_dependencies", "detail", "available_tool_count", "empty_reason",
    "execution_mode", "execution_allowed", "submission_performed", "submission_reused", "persistence_status",
    "files_written", "input_hash", "event_id", "calculation_id", "monitor_id", "selection",
    "quality_status", "parent_task_id", "new_task_id",
    "task_count", "transport_status", "inspection_level", "escalated_task_ids", "deferred_detail_job_ids",
    "inspection_schema", "classification_counts", "missing_job_ids", "accounting_unavailable",
    "parse_status", "execution_status", "query",
    "truncated", "character_limit_reached", "start_line", "end_line", "total_lines",
    "completeness", "artifact_probe_failed", "wsl_workdir", "exit_code", "failure_class",
    "validation_scope", "scientifically_qualified", "can_promote_to_claim_evidence",
    "can_submit", "check_passed", "submission_state", "recovery_action", "recovery_status",
    "catalog_version", "match_count", "offset", "unavailable_servers", "catalog_changed",
)

_ROW = (
    *_SUBMISSION_EVIDENCE,
    "scheduler_timezone", "estimated_start_time", "StartTime", "SubmitTime",
    "persistence_status", "monitor_recording_error", "submission_uncertain", "submission_attempted",
    "id", "name", "server", "tool", "call_with", "schema_version", "site", "task_id", "job_id", "job_ids",
    "local_batch", "execution_reuse_available", "execution_reused", "execution_cache_available",
    "JobId", "SchedulerJobId", "JobState", "ExitCode", "NodeList", "WorkDir", "workdir", "identity", "scheduler_state",
    *SCHEDULER_EXIT_FIELDS,
    "node", "state", "cpu_state", "effective_cpus", "schedulable_idle_cpus",
    "slurm_real_memory_mib",
    "partitions", "eligible_for_full_node_submit", "eligible_reason",
    "gres", "gres_used",
    "scheduler_terminal_confirmed", "status", "result_status", "previous_status", "binding_change",
    "updated", "reason", "elapsed", "stage", "next_action", "next_step", "anomalies", "monitor_health",
    "warnings", "errors", "blockers", "path_status", "timed_out", "progress_status", "scientific_status",
    "evidence_status", "result_version", "result_reused", "submission_state", "missing_fields",
    "inspection_status", "evidence_level", "classification_state", "ionic_step",
    "inspection_blockers", "detail_deferred",
    "last_electronic_step", "energy_ev", "active_fmax", "ediffg", "scf_status", "output_freshness",
)
_PROGRESS = (
    "ionic_steps", "ionic_steps_source", "electronic_steps", "last_scf_solver", "scf_cap_reached",
    "outcar_ionic_step", "outcar_electronic_step", "energy_ev", "energy_source", "max_force_ev_per_ang",
    "force_source", "force_trend", "recent_max_forces_ev_per_ang", "walltime_risk", "checkpoint_present",
    "step", "time_ps", "temperature_k", "percent",
)
_EVIDENCE = (
    "active_max_force_ev_per_ang", "force_threshold_ev_per_ang", "force_to_threshold_ratio",
    "force_criterion_status", "force_source", "threshold_source", "newer_force_block_incomplete",
    "electronic_status", "observed_at", "missing",
)


def _pick(
    data: Mapping[str, object], keys: tuple[str, ...], limit: int, *, budget: int | None = None,
) -> dict[str, object]:
    picked = {}
    for key in keys:
        if key not in data or key in picked:
            continue
        size = len(_json(data[key]).encode())
        if size > limit:
            continue
        if budget is not None:
            # All projection keys are constant ASCII names. Count quotes, colon and comma.
            size += len(key) + 4
            if size > budget:
                continue
            budget -= size
        picked[key] = data[key]
    return picked


def _count_omitted(data: dict[str, object], preview: dict[str, object]) -> None:
    """An omitted repair list is different from an empty one."""
    for name in ("retry_labels", "retry", "blockers", "missing_roots", "missing_inputs",
                 "reconciliation_required_job_ids"):
        if name not in preview and isinstance(items := data.get(name), list) and items:
            preview[name + "_count"] = len(items)


def _gap_summary(data: dict[str, object]) -> dict[str, object]:
    # Keep the identity and reconciliation rules even if the supporting evidence
    # is too long to duplicate in text. Larger values remain in the original.
    summary = _pick(data, (
        "status", "job_id", "task_id", "can_promote_to_success", "scheduler_terminal_confirmed",
        "retry_permitted", "submission_uncertain", "next_action", *_SUBMISSION_EVIDENCE, "next_step",
        "scientific_gate_status", "scientific_qualification_status", "publication_ready",
        "warnings", "blockers", *_status_diagnostics(data),
    ), 256, budget=1536)
    if "status" not in data and isinstance(gate := data.get("gate"), dict):
        summary["gate"] = _pick(gate, ("status", "blockers", "warnings"), 256)
    summary.update(_layer_gaps(data, bounded=True))
    if submit := submission_diagnostics(data):
        summary["submission_diagnostics"] = submit
    _count_omitted(data, summary)
    return summary


def _md_observations(tool: object, result: dict) -> dict:
    """Keep diagnostic status next to short observations, never resume state or coordinates."""
    if tool == "md_engine_openmm_run" and result.get("source_mode") == "real.local":
        summary = _pick(result, (
            "status", "execution_completed", "execution_performed", "verification_only",
            "files_written", "next_action", "scientific_qualification_passed",
        ), 256)
        runs = result.get("replicas")
        if isinstance(runs, list) and 0 < len(runs) <= 8:
            replicas = []
            for row in runs:
                if not isinstance(row, dict):
                    continue
                replica = _pick(row, ("seed", "last_step", "reused_segments", "new_segments"), 32)
                if isinstance(diag := row.get("minimization_diagnostic"), dict) and diag:
                    replica["minimization_diagnostic"] = _pick(diag, (
                        "raw_max_force_kj_mol_nm", "requested_max_force_kj_mol_nm",
                        "max_relative_constraint_error", "constraint_tolerance",
                        "constraints_within_tolerance", "tangent_max_force_kj_mol_nm", "scope",
                    ), 192, budget=512)
                replicas.append(replica)
            summary["replicas"] = replicas
            if any(r.get("minimization_diagnostic") for r in replicas):
                from chem_compute_md.openmm_run import minimization_action

                summary["next_action"] = minimization_action(replicas)
        return summary
    if tool == "md_analysis_energy_table" and result.get("source_engine") == "openmm":
        summary = _pick(result, (
            "status", "source_engine", "column", "unit", "mean", "scientific_qualification_passed", "limitations",
        ), 256)
        runs = result.get("replicas")
        if isinstance(runs, list) and len(runs) == 1 and isinstance(runs[0], dict):
            run = runs[0]
            row = _pick(run, (
                "seed", "production_ensemble", "row_count", "step_range", "saved_interval_steps",
                "time_range_ps", "target_temperature_k", "observed_temperature_range_k", "mean_minus_target_k",
            ), 96, budget=448)
            if isinstance(means := run.get("means"), dict):
                row["means"] = _pick(means, ("temperature_k", "density_kg_m3"), 32)
            if isinstance(diag := run.get("sampling_diagnostics"), dict):
                row["sampling_diagnostics"] = _pick(diag, ("status", "reason", "qualification"), 64)
            if isinstance(parts := run.get("selected_segments"), list) and 0 < len(parts) <= 3:
                row["selected_segments"] = [
                    _pick(part, ("segment_index", "recorded_trr_sha256"), 80)
                    for part in parts if isinstance(part, dict)
                ]
            summary["replicas"] = [row]
        return summary
    if (tool == "md_analysis_interface" and isinstance(result.get("rdf"), dict)
            and isinstance(binding := result.get("openmm_binding"), dict)):
        summary = _pick(result, (
            "status", "frames", "scientific_qualification_passed", "limitations", "rdf_sampling",
        ), 256, budget=640)
        summary["openmm_binding"] = _pick(binding, ("seed", "status", "segments_sha256"), 224)
        if isinstance(trough := result["rdf"].get("first_minimum"), dict):
            summary["rdf"] = {"first_minimum": _pick(trough, (
                "status", "requested_cutoff_nm", "peak_range_nm", "range_nm", "pair_count", "scope",
            ), 256, budget=512)}
        return summary
    if tool == "md_analysis_diffusion_from_msd" and isinstance(fit := result.get("msd_fit_diagnostics"), dict):
        summary = _pick(result, ("status", "estimate_only", "units_validated", "warnings"), 512)
        summary["msd_fit_diagnostics"] = _pick(fit, (
            "status", "qualification", "limitations", "fit_count", "actual_fit_window", "slope_unit",
            "log_log_count", "log_log_exponent", "candidate_diffusion_cm2_s",
        ), 256, budget=768)
        return summary
    if tool != "md_analysis_interface" or result.get("detail") not in ("alignment", "msd"):
        return {}
    summary = _pick(result, (
        "status", "detail", "scientific_qualification_passed", "limitations", "frames", "pending_frames",
        "time_ps", "msd_sampling",
    ), 384, budget=896)
    if isinstance(aligned := result.get("aligned"), dict):
        summary["aligned"] = _pick(aligned, ("image_policy", "indices", "rmsd_nm", "rmsf_nm"), 320, budget=640)
    if isinstance(msd := result.get("block_msd"), dict):
        summary["block_msd"] = _pick(msd, (
            "diffusion_status", "observable", "completed_blocks", "mobile_atom_indices",
            "lag_ps", "lab_msd_nm2",
        ), 256, budget=768)
    return summary


def _receipt_summary(data: dict[str, object]) -> dict[str, object]:
    """Keep a bounded reason beside a pending status in text-only clients."""
    summary = _pick(data, ("status", "call_status", "result_status", "action", "task_id", "job_id"), 128)
    if (data.get("contract_version") == "chem.mcp.project-facade.v1"
            and data.get("action") in ("prepare", "submit", "status", "collect", "analyze")
            and isinstance(call := data.get("next_call"), dict)
            and str(call.get("tool")).startswith("chem_compute_project_")
            and isinstance(args := call.get("arguments"), dict)
            and data.get("task_id") and args.get("task_id") == data["task_id"]):
        summary.update(_pick(data, ("next_call",), 1536))
    if data.get("call_status") == "error" and isinstance(error := data.get("error"), dict):
        summary.update(_pick(data, ("handler_executed",), 8))
        summary["error"] = _execution_error(error) or _pick(error, ("code", "retryable"), 128)
    result = data.get("result")
    if isinstance(result, dict) and "result_ref" in result and "source_status" in result:
        # An intact cache read can still contain an incomplete or failed observation.
        summary["result"] = _pick(result, (
            "status", "source_status", "source_result_status", "source_diagnostics", "can_promote_to_success",
        ), 2048)
    elif isinstance(result, dict) and result.get("unsuccessful_ids"):
        summary["result"] = _batch_failures(result, budget=1024)
    elif isinstance(result, dict) and _evidence_gap(result):
        summary["result"] = _gap_summary(result)
        if data.get("canonical_tool") == "md_engine_openmm_run":
            observed = _md_observations(data["canonical_tool"], result)
            if any(r.get("minimization_diagnostic") for r in observed.get("replicas", [])):
                summary["result"].update(observed)
    elif (
        data.get("canonical_tool") == "md_system_preflight"
        and isinstance(result, dict) and result.get("warnings")
    ):
        summary["result"] = _pick(result, ("status", "warnings"), 1024)
    elif isinstance(result, dict) and (observed := _md_observations(data.get("canonical_tool"), result)):
        summary["result"] = observed
    if _evidence_gap(data):
        summary.update(_gap_summary(data))
    return summary


def _essential_status(data: dict[str, object]) -> dict[str, object]:
    # A pending result can carry several independent, long evidence lists.
    # The fallback must keep the flags and cache reference within the wire limit.
    essential = _pick(data, _CRITICAL, 66)
    if error := _execution_error(data.get("error")):
        essential["error"] = error
    essential.update(_pick(data, _status_diagnostics(data), 128 if _evidence_gap(data) else 1536))
    if submit := submission_diagnostics(data):
        essential["submission_diagnostics"] = submit
    _count_omitted(data, essential)
    return essential


def _row(row: dict, *, snapshot: bool) -> dict:
    inspection = row.get("inspection") or row
    if (isinstance(inspection, dict) and inspection.get("evidence_level")
            and all(isinstance(inspection.get(k), dict) for k in ("classification", "ionic", "scheduler", "scf", "execution"))):
        from vasp_run_inspection import compact

        with suppress(KeyError, TypeError):
            row = {**row, **compact(inspection)}
    result = _pick(row, _ROW, 384)
    if row.get("identity") == "matched" and isinstance(band := row.get("neb_progress"), dict):
        neb = _pick(band, ("scope", "image_sequence_verified", "intermediate_count", "started_count",
                           "ionic_step_range", "electronic_step_range", "common_step", "completed_ionic_steps_range",
                           "slowest_last_loop_images", "fastest_last_loop_images",
                           "max_optimizer_force_ev_per_ang", "threshold_ev_per_ang", "force_ratio",
                           "peak_images", "unknown_images", "abnormal_images"), 384)
        if band.get("image_sequence_verified") is True:
            neb["image_electronic_steps"] = {
                item["image_id"]: item.get("electronic_step") for item in band.get("images", [])[:32]
                if isinstance(item, dict) and item.get("image_id")
            }
        neb["image_forces_ev_per_ang"] = {
            item["image_id"]: item.get("neb_optimizer_max_force_ev_per_ang") if item.get("optimizer_step_verified") else None
            for item in band.get("images", [])[:32] if isinstance(item, dict) and item.get("image_id")
        }
        result["neb_progress"] = neb
    for action in ("submission", "adoption"):
        if isinstance(receipt := row.get(action), dict):
            result[action] = _pick(
                receipt, ("job_id", "job_ids", "persistence_status", "submission_uncertain",
                          "submission_reused", "reused", "blockers", "retry_permitted"), 256
            )
    progress = row.get("progress")
    if snapshot and row.get("path_status") == "observed" and row.get("workdir") == row.get("resolved_workdir"):
        # Raw snapshot rows are per-directory observations. Do not attribute them to
        # an allocation by position, or treat an optimizer maximum as an active force.
        from chem_compute_vasp.diagnostic_trends import bounded_progress_trends

        with suppress(TypeError, ValueError, OverflowError):
            progress = bounded_progress_trends(row)
    if isinstance(progress, dict):
        result["progress"] = _pick(progress, _PROGRESS, 384)
    if isinstance(row.get("numerical_evidence"), dict):
        result["numerical_evidence"] = _pick(row["numerical_evidence"], _EVIDENCE, 512)
    return result


def _batch_progress(data: dict, limit: int) -> dict:
    progress = data.get("progress")
    if not isinstance(progress, dict) or "processed" not in progress or "next_offset" not in progress:
        return {}
    result = _pick(progress, ("offset", "processed", "total", "scope", "next_offset"), 64)
    for field in ("reconcile_task_ids", "retry_adoption_task_ids", "incomplete_task_ids", "reused_task_ids"):
        if isinstance(ids := progress.get(field), list):
            if len(_json(ids).encode()) <= limit:
                result[field] = ids
            else:
                result[field + "_count"] = len(ids)
    return {"progress": result}


def _discovery_controls(data: dict) -> dict:
    # The continuation can contain 32 pinned versions. Prefer an intact cursor
    # and reuse positions to a longer preview of schemas already in the cache.
    controls = {}
    budget = 11_500
    for name in ("next_call", "retry_call", "correction_call", "reused_tools", "invalidated_tools", "call_with"):
        if name in data:
            size = len(_json(data[name]).encode())
            if size <= budget:
                controls[name] = data[name]
                budget -= size
    return controls


def _error_preview(error: dict) -> dict:
    """Keep actionable locations when the error object alone exceeds the preview budget."""
    result = _pick(error, ("code", "message", "retryable"), 512)
    result.update(_execution_error(error))
    details = error.get("details")
    if isinstance(details, dict) and isinstance(errors := details.get("schema_errors"), list):
        retained = result.get("details")
        result["details"] = {
            **(retained if isinstance(retained, dict) else {}),
            "schema_errors": [e[:256] for e in errors[:3] if isinstance(e, str)],
            "schema_error_count": len(errors),
        }
    return dict(result, truncated=True)


def _batch_failures(data: dict[str, object], *, budget: int = 4096) -> dict[str, object]:
    items, unsuccessful = data.get("items"), data.get("unsuccessful_ids")
    if not isinstance(items, list) or not isinstance(unsuccessful, list) or not unsuccessful:
        return {}
    failures = {item for item in unsuccessful if isinstance(item, str)}
    rows = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] not in failures:
            continue
        row = dict(index=index, **_pick(item, ("id", "server", "tool", "status", "result_status", "handler_executed"), 520))
        error = item.get("error")
        if isinstance(error, dict):
            if isinstance(code := error.get("code"), str):
                row["error_code"] = code[:128]
            if isinstance(error.get("retryable"), bool):
                row["retryable"] = error["retryable"]
            details = error.get("details")
            # Keep machine-readable fit diagnostics. Free-form exceptions may include paths or inputs.
            reason = details.get("exception_message") if isinstance(details, dict) else None
            if code == "handler_exception" and isinstance(reason, str) and re.fullmatch(r"[a-z][a-z0-9_]{2,95}", reason):
                row["exception_message"] = reason
            if isinstance(details, dict) and isinstance(errors := details.get("schema_errors"), list):
                row["schema_errors"] = [e[:256] for e in errors[:2] if isinstance(e, str)]
        if isinstance(result := item.get("result"), dict):
            # A long warning must not displace the only failure from a text receipt.
            remaining = budget - len(_json(row).encode()) - 1
            row.update(_pick(result, (
                "retry_permitted", "resubmission_permitted", "blockers", "failure_class", "reason",
                "retry_labels", "retry", "missing_roots", "warnings",
            ), 512, budget=remaining))
            _count_omitted(result, row)
        budget -= len(_json(row).encode()) + 1
        if budget < 0:
            break
        rows.append(row)
    return {"failure_previews": dict(rows=rows, omitted=len(unsuccessful) - len(rows))}


def _preview(data: dict, *, snapshot=False) -> dict:
    preview = _pick(data, _CRITICAL, 1536)
    preview.update(_pick(data, _status_diagnostics(data), 1536))
    preview.update(_layer_gaps(data, bounded=True))
    if submit := submission_diagnostics(data):
        preview["submission_diagnostics"] = submit
    _count_omitted(data, preview)
    if "error" not in preview and isinstance(data.get("error"), dict):
        preview["error"] = _error_preview(data["error"])
    if data.get("contract_version") == "chem.mcp.discovery.v1":
        preview.update(_discovery_controls(data))
    preview.update(_batch_failures(data))
    if isinstance(job := data.get("job_summary"), dict) and job.get("neb_progress") and "job_summary" not in preview:
        preview["job_summary"] = _row(job, snapshot=False)
    preview.update(_batch_progress(data, 1024))
    if isinstance(monitor := data.get("background_monitor"), dict):
        preview["background_monitor"] = _pick(
            monitor, ("status", "reason", "monitor_id", "submission_preserved"), 256
        )
    for field in ("reconcile_task_ids", "monitor_recording_failed_task_ids"):
        if field not in preview and isinstance(data.get(field), list):
            preview[field + "_count"] = len(data[field])
    if isinstance(card := data.get("task_card"), dict):
        for k, v in _pick(card, ("stage", "next_action", "submission_state", "check_stale",
                                 "history_is_authorization"), 128).items():
            preview.setdefault(k, v)
    groups = {k: data[k] for k in ("jobs", "progress", "tools", "tasks", "items", "nodes")
              if isinstance(data.get(k), list)}
    if snapshot:
        if isinstance(data.get("queue"), dict):
            preview["queue_completeness"] = data["queue"].get("completeness")
        jobs = data.get("jobs")
        if isinstance(jobs, dict):
            preview.update(_pick(jobs, ("requested_job_ids", "errors_by_job"), 512))
            if isinstance(jobs.get("lookup_by_job"), dict):
                groups["lookup_by_job"] = jobs["lookup_by_job"]
    row_previews = {}
    for name, rows in groups.items():
        inspection_rows = name == "tasks" and data.get("inspection_schema") == "vasp.run-inspection.v1"
        budget = (17_000 if inspection_rows else 9600) // len(groups)
        shown = []
        for row in (rows.values() if isinstance(rows, dict) else rows):
            if not isinstance(row, dict) or len(shown) == 40:
                break
            item = _row(row, snapshot=snapshot and name == "progress")
            budget -= len(_json(item).encode()) + 1
            if not item or budget < 0:
                break
            shown.append(item)
        row_previews[name] = dict(rows=shown, omitted=len(rows) - len(shown))
    if row_previews:
        preview["row_previews"] = row_previews
    return preview


def _short_reply(message: dict, data: dict, error: bool) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=_json(message))],
        structuredContent=data, isError=error,
    )


def bounded_reply(reply: types.CallToolResult, *, full_text=False, full_receipt=False) -> types.CallToolResult:
    """Use a single large structured copy. Never mutate a cached domain result."""
    data = reply.structuredContent
    if not isinstance(data, dict):
        return reply
    body = _json(data).encode()
    text = getattr(reply.content[0], "text", "") if reply.content else ""
    if len(body) > 1024 and not full_text and len(text.encode()) >= len(body):
        summary = _receipt_summary(data)
        summary["full_result"] = "structuredContent"
        reply = reply.model_copy(update={"content": [
            types.TextContent(type="text", text=_json(summary)), *reply.content[1:],
        ]})
    snapshot = data.get("canonical_tool") == "remote_vasp_monitor_snapshot"
    task_receipt = (
        data.get("contract_version") == "chem.mcp.project-facade.v1"
        and data.get("action") in ("prepare", "collect", "recover", "submit")
        and data.get("task_record_ref")
    )
    summarize = not (full_text or full_receipt) and (
        (snapshot and len(body) > 4096) or (task_receipt and len(body) > 6144)
    )
    if not summarize and len(body) <= WIRE_LIMIT and (
        len(reply.model_dump_json(by_alias=True, exclude_none=True).encode()) <= WIRE_LIMIT
    ):
        return reply
    rich = [part.model_dump(mode="json", by_alias=True) for part in reply.content[1:]]
    if rich:
        body = _json({**data, "__mcp_content__": rich}).encode()
    key, storage = _save(body)
    delivery = dict(inline=False, storage=storage, bytes=len(body), sha256=hashlib.sha256(body).hexdigest(),
                    retrievable=bool(key))
    if key:
        delivery["next_call"] = dict(tool=_READ, arguments=dict(result_ref=key))
        if snapshot and isinstance(data.get("result"), dict) and data["result"].get("tasks"):
            delivery["fields_call"] = dict(tool=_READ, arguments=dict(
                result_ref=key, result_path=["result"], fields=["tasks.status", "tasks.workdir"]))
        elif data.get("task_version") and (data.get("tasks") or data.get("task")):
            group = "tasks" if data.get("tasks") else "task"
            delivery["fields_call"] = dict(tool=_READ, arguments=dict(
                result_ref=key, fields=[f"{group}.context.remote_workdir", f"{group}.context.task_family"]))
    else:
        delivery["warning"] = "Full result unavailable. Reconcile side effects before retrying."
    preview = _preview(data)
    if isinstance(data.get("result"), dict):
        preview["result"] = _preview(data["result"], snapshot=snapshot)
        preview["result"].update(_md_observations(data.get("canonical_tool"), data["result"]))
    preview.update(delivery=delivery, can_promote_to_success=False)
    message = dict(**_receipt_summary(data), delivery=delivery)
    compact = _short_reply(message, preview, reply.isError)
    if len(compact.model_dump_json(by_alias=True).encode()) > WIRE_LIMIT:
        # Include JSON quotation marks around 64-character digests.
        essential = _essential_status(data)
        if data.get("contract_version") == "chem.mcp.discovery.v1":
            essential.update(_discovery_controls(data))
        essential.update(_batch_progress(data, 256))
        if isinstance(data.get("result"), dict):
            nested = _essential_status(data["result"])
            nested.update(_batch_progress(data["result"], 256))
            nested.update(_batch_failures(data["result"]))
            essential["result"] = nested
        essential.update(delivery=delivery, can_promote_to_success=False)
        compact = _short_reply(message, essential, reply.isError)
    return compact
