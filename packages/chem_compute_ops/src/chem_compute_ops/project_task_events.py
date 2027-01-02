"""Task event reduction and persistence within the existing task lock."""
from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import time
import uuid
from contextlib import suppress
from copy import deepcopy
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
from chem_compute_core.runtime_support import JsonDict

from chem_compute_ops import project_task_store as tasks
from chem_compute_ops.output_identity import safe_file_identity
from chem_compute_ops.task_record_storage import (
    collection_selection,
    incomplete_collection_names,
    interrupted_artifact_names,
    interrupted_vasp_analysis,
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
                and isinstance(result.get("input_identity"), dict)
                and result["input_identity"].get(result["input_file"])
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


_MAX_INPUT_BYTES = 128_000_000


def _snapshot_path(path: Path) -> Path:
    # Darwin's temporary roots use system aliases. Never resolve a user-controlled
    # component, including the task directory or any component below it.
    if sys.platform == "darwin" and path.parts[:2] in (("/", "tmp"), ("/", "var")):
        return Path("/private", *path.parts[1:])
    return path


def _file_stamp(value: os.stat_result) -> tuple[int, ...]:
    # Same fields as the identity returned by PinnedOutputDirectory.read_bytes.
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns, value.st_nlink)


def _snapshot_stamp(parent: PinnedOutputDirectory, name: str) -> tuple[int, ...]:
    value = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
    if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
            or value.st_size > _MAX_INPUT_BYTES):
        raise ValueError("input_snapshot_not_single_regular_file")
    return _file_stamp(value)


def _incar_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


@lru_cache(maxsize=512)
def _retained_digest(path: Path, stamp: tuple[int, ...]) -> tuple[str, str]:
    """Cache only locally read digests, never bytes or caller-supplied claims."""
    with PinnedOutputDirectory(path.parent) as parent:
        data, actual = parent.read_bytes(path.name, max_bytes=_MAX_INPUT_BYTES)
        if actual != stamp:
            raise ValueError("retained_input_changed")
        digest = hashlib.sha256(data).hexdigest()
        # The parser also consumes the inline INCAR. read_text normalizes
        # line endings, so its UTF-8 digest may differ from the file digest.
        if path.name == "INCAR" and len(data) <= 1_000_000 and (b"\r" in data or not data.isascii()):
            return digest, hashlib.sha256(_incar_text(data).encode()).hexdigest()
        return digest, digest


class _InvalidSnapshotSize(ValueError):
    """The claimed size disagrees with bytes that match the claimed digest."""

    def __init__(self, actual: int):
        super().__init__("input_snapshot_size_mismatch")
        self.actual = actual


def _check_size(details: JsonDict, size: int) -> None:
    for key in ("bytes", "size"):
        if key in details and (type(details[key]) is not int or details[key] != size):
            raise _InvalidSnapshotSize(size)


def _publish_snapshot(directory: Path, destination: Path, data: bytes) -> None:
    # Each mkdir is relative to a verified descriptor. Even a concurrent path
    # substitution cannot redirect the publication into a linked directory.
    parent = directory.parent
    for component in destination.parent.relative_to(parent).parts:
        with PinnedOutputDirectory(parent) as folder:
            with suppress(FileExistsError):
                os.mkdir(component, mode=0o700, dir_fd=folder.fd)
            folder.verify()
        parent /= component
    with PinnedOutputDirectory(parent) as folder:
        # Task event writers hold the task lock. Serialize independent publishers
        # too, so no peer mistakes the temporary two-link phase for a hard alias.
        import fcntl

        assert folder.fd is not None
        fcntl.flock(folder.fd, fcntl.LOCK_EX)
        folder.verify()
        try:
            os.stat(destination.name, dir_fd=folder.fd, follow_symlinks=False)
        except FileNotFoundError:
            with suppress(FileExistsError):
                publish_new_bytes(
                    Path(destination.name), data, parent_fd=folder.fd,
                    on_staged=lambda *_: folder.verify(),
                )
        folder.verify()


def _retain_snapshot(directory: Path, name: str, details: JsonDict, *, inherited: bool) -> None:
    digest = str(details.get("sha256") or "").lower()
    destination = directory / "inputs" / digest / name
    snapshot = details.get("snapshot_path", str(destination))
    if not re.fullmatch(r"[a-f0-9]{64}", digest) or not isinstance(snapshot, str) or not snapshot:
        raise ValueError("input_snapshot_invalid")
    source = _snapshot_path(Path(snapshot))
    # Old records may contain expired probe paths. An observation can only
    # reuse the task's own retained copy, never import a historical path.
    missing_probe = inherited and source != destination
    if not inherited and source != destination:
        try:
            with PinnedOutputDirectory(source.parent) as folder:
                data, _ = folder.read_bytes(source.name, max_bytes=_MAX_INPUT_BYTES)
        except FileNotFoundError:
            # A retry may outlive its temporary source. Check the durable copy.
            missing_probe = True
        else:
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("input_snapshot_identity_mismatch")
            _check_size(details, len(data))
            _publish_snapshot(directory, destination, data)
            del data
    try:
        with PinnedOutputDirectory(destination.parent) as folder:
            stamp = _snapshot_stamp(folder, destination.name)
            actual, text_digest = _retained_digest(destination, stamp)
            if actual != digest:
                raise ValueError("retained_input_identity_mismatch")
            _check_size(details, stamp[3])
            if name == "INCAR" and "text" in details:
                text = details["text"]
                if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() not in {
                    digest, text_digest,
                }:
                    raise ValueError("input_snapshot_text_mismatch")
            if _snapshot_stamp(folder, destination.name) != stamp:
                raise ValueError("retained_input_changed")
            folder.verify()
    except FileNotFoundError:
        if name != "POTCAR" or not missing_probe:
            raise
        # Remote-only potentials can have an obsolete validation path.
        details.pop("snapshot_path")
        return
    details.pop("snapshot_unavailable", None)
    details.update(snapshot_path=str(destination), sha256=digest)
    # A legacy record may have only "size". Adding "bytes" during a poll
    # would change the calculation ID of an already dispatched job.
    if not inherited:
        details["bytes"] = stamp[3]


def _retain_input_snapshots(
    directory: Path, result: JsonDict, previous: JsonDict, *, allow_unavailable: bool = False,
) -> JsonDict:
    incoming = result.get("input_identity")
    raw = incoming or previous.get("input_identity", {})
    if not isinstance(raw, dict):
        if not allow_unavailable:
            raise ValueError("input_identity_invalid")
        _append_warning(result, "input_snapshot_unavailable")
        raw = previous.get("input_identity") if incoming else None
        incoming = None
    identity: JsonDict = {}
    for name, item in (raw if isinstance(raw, dict) else {}).items():
        if not isinstance(item, dict) or (
            ("snapshot_path" in item or item.get("snapshot_unavailable"))
            and not tasks._valid_input_name(name)
        ):
            if not allow_unavailable:
                raise ValueError("input_snapshot_invalid")
            _append_warning(result, "input_snapshot_unavailable")
            continue
        details = identity[name] = deepcopy(item)
        if "snapshot_path" not in details and not details.get("snapshot_unavailable"):
            continue
        try:
            _retain_snapshot(_snapshot_path(directory), name, details, inherited=not incoming)
        except (ValueError, OSError, NotImplementedError) as exc:
            if not allow_unavailable:
                raise
            # Never turn a dispatched job into a failed submission. Preserve the
            # identity and other files but do not advertise an unsafe local copy.
            details.pop("snapshot_path", None)
            details["snapshot_unavailable"] = True
            if name == "INCAR":
                details.pop("text", None)
            if isinstance(exc, _InvalidSnapshotSize):
                details.pop("size", None)
                details["bytes"] = exc.actual
            _append_warning(result, "input_snapshot_unavailable")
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
    if previous and not refresh_local_inputs and action not in {"prepare", "submit", "adopt"}:
        # A poll must not add files that appeared after dispatch or turn an
        # unrelated observation into a different calculation.
        return
    workdir = Path(context.get("workdir") or project / record["task_id"]).resolve()
    if workdir.is_relative_to(project):
        for name in (
            "INCAR",
            "KPOINTS",
            "POSCAR",
            "POTCAR",
            str(context.get("input_file") or "input.gjf"),
        ):
            if name in record["input_identity"] and (
                not refresh_local_inputs or name in (result.get("input_identity") or {})
            ):
                continue
            path = workdir / name
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(workdir):
                before = path.lstat()
                stamp = _file_stamp(before)
                extra = {}
                with path.open("rb") as handle:
                    if _file_stamp(os.fstat(handle.fileno())) != stamp:
                        raise ValueError("input_changed_during_identity_capture")
                    if name == "INCAR" and before.st_size <= 1_000_000:
                        data = handle.read(before.st_size + 1)
                        if len(data) != before.st_size:
                            raise ValueError("input_changed_during_identity_capture")
                        digest = hashlib.sha256(data).hexdigest()
                        extra["text"] = _incar_text(data)
                    else:
                        digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if _file_stamp(path.lstat()) != stamp:
                    raise ValueError("input_changed_during_identity_capture")
                record["input_identity"][name] = {
                    "sha256": digest, "bytes": before.st_size, **extra,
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
    # Volatile observations (including logs) stay out of history. Preserve
    # only the matched process exit when it is actually observed.
    if action in {"status", "monitor", "reconcile"} and result.get("local_terminal_confirmed") is True:
        terminal = tasks._local_exit_observation({**record, "last_observation": result})
        if terminal:
            record["local_exit"] = {key: terminal[key] for key in (
                "local_run_id", "local_process_status", "local_terminal_confirmed", "exit_code"
            ) if key in terminal}
            record["local_exit"]["blockers"] = tasks._local_exit_codes(terminal)
    elif same_attempt and previous.get("local_exit"):
        record["local_exit"] = previous["local_exit"]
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
    # A later status-only receipt cannot settle conflicting allocation exits.
    # Keep the conflict through failed observations until a complete matching
    # scheduler reconciliation or a verified new attempt replaces it.
    conflicts = previous.get("scheduler_exit_conflicts") if same_attempt else None
    if action == "reconcile" and result.get("status") == "observed":
        if result.get("scheduler_exit_conflicts"):
            conflicts = result["scheduler_exit_conflicts"]
        elif (result.get("scheduler_terminal_confirmed") is True
              and (result.get("execution") or {}).get("status") == "completed"
              and result.get("accounting")):
            conflicts = None
    if conflicts:
        record["scheduler_exit_conflicts"] = deepcopy(conflicts)
        record["scheduler_terminal_confirmed"] = False
    if record["scheduler_terminal_confirmed"] and not record.get("submission_uncertain"):
        states = tasks._verified_terminal_states(record, result)
        if states:
            if any(state != "COMPLETED" for state in states.values()):
                record["scheduler_terminal_states"] = states
        elif (same_attempt and previous.get("scheduler_terminal_states")
              and (action not in {"status", "monitor", "reconcile"} or not result.get("scheduler_terminal_confirmed"))):
            record["scheduler_terminal_states"] = previous["scheduler_terminal_states"]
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
    # A combined VASP transfer + parse records output_collected and a nested
    # receipt instead of collect_executed. A local reparse is not a transfer.
    vasp = result.get("vasp_collection")
    combined = (result.get("output_collected") is True and record.get("output_origin") == "collected"
                and isinstance(vasp, dict) and vasp.get("collection_status") == "completed"
                and isinstance(vasp.get("transfer_summary"), dict)
                and vasp["transfer_summary"].get("scope") == "received_payload_this_call")
    collecting = action == "collect" or (action == "analyze" and (result.get("collect_executed") is True or combined))
    # The latest operation may be a blocked retry, not the receipt for the
    # visible files. Keep the user's scope with those files, never merge bytes
    # from another attempt or treat absent optional outputs as verified.
    selected = collection_selection(result) if collecting else []
    if not selected and same_calculation and record["output_origin"] == "collected":
        prior = collection_selection(previous)
        outputs = record["output_identity"]
        covered = collecting and result.get("output_identity") and set(prior).issubset(outputs)
        if prior and not covered and all(outputs.get(k) == v for k, v in previous["output_identity"].items()):
            selected = prior
    if selected:
        record["selected_artifacts"] = selected
    neb = record["context"].get("task_family") == "neb" and record["context"].get("engine") == "vasp"
    if action in {"collect", "analyze"} and result.get("collection_status") == "interrupted":
        # Even a failed transfer with no published output saw the manifest.
        # A combined collect/parse request is persisted as an analyze event.
        pending.update(interrupted_artifact_names(result, neb=neb))
    elif (action == "collect" and record["output_identity"] and record.get("output_origin") == "collected"
          and isinstance(result.get("vasp_collection"), dict)
          and result["vasp_collection"].get("collection_status") == "failed"):
        # A verified OUTCAR alone is not the requested OUTCAR + XML. Keep
        # the original scope through later scheduler-only observations.
        pending.update(interrupted_artifact_names(result, neb=neb))
    elif collecting and result.get("collection_status") == "partial":
        pending.update(record["output_identity"])
        pending.update(interrupted_artifact_names(result, neb=neb))
    elif (collecting and same_calculation and previous.get("lifecycle_stage") == "running"
          and record.get("job_ids") and record["job_ids"] == previous.get("job_ids")
          and not record.get("scheduler_terminal_confirmed") and result.get("output_identity")
          and record.get("output_origin") == "collected"):
        # A complete download from an active job is a snapshot, not the
        # terminal result. Preserve the bytes and the scope to recheck later.
        pending.update(record["output_identity"])
    elif (pending and collecting and (result.get("collection_status") == "completed"
          or (action == "collect" and result.get("status") == "collected")
          or (isinstance(result.get("vasp_collection"), dict)
              and result["vasp_collection"].get("collection_status") == "completed"))
          and pending.issubset(record["output_identity"])):
        pending.clear()
    # Scheduler observations do not replace an interrupted combined read.
    # Bind the retained receipt to this attempt, not just the same filenames.
    if (pending and same_calculation and action in {"status", "monitor", "reconcile"}
            and interrupted_vasp_analysis(previous)):
        record["pending_analysis_run_id"] = previous["operation_results"]["analyze"].get("run_id")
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
    # The intermediate parser ran against a temporary directory. Even when
    # the final bytes are identical, a plain collection did not parse them.
    if action == "collect" and result.get("output_identity") and tasks._intermediate_observation(previous):
        record.update(parser_parameters=deepcopy(result.get("parser_parameters") or {}),
                      parser_contract=result.get("parser_contract"), analysis_id=result.get("analysis_id"))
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
    if (pending and same_calculation and previous_stage == "running" and stage == "collected"
            and record.get("job_ids") and not record.get("scheduler_terminal_confirmed")):
        stage = previous_stage
    if (pending and same_calculation and previous_stage == stage == "collected"
            and record.get("action") in {"analyze", "collect"}
            and record.get("scheduler_terminal_confirmed") and previous.get("scheduler_terminal_confirmed")
            and record.get("job_ids") and record["job_ids"] == previous.get("job_ids")):
        # Losing an output invalidates the collection, not the matched
        # allocation outcome. A terminal bit alone does not mean success.
        observed = previous.get("last_observation") or {}
        if failure := tasks._scheduler_failure_stage(previous):
            stage = failure
        elif (observed.get("status") == "completed" and observed.get("scheduler_terminal_confirmed") is True
              and observed.get("scheduler_identity_verified") is True and observed.get("job_ids") == record["job_ids"]):
            stage = "completed"
    if pending and same_calculation and previous_stage in {"failed", "timeout", "cancelled", "completed"} and (
        stage in {"planned", "submitted", "running", "collected"}
    ):
        stage = previous_stage
    record["lifecycle_stage"] = (
        "submitted" if record.get("scheduler_exit_conflicts")
        else tasks.collection_stage(record, stage, pending=pending)
    )


def _carry_failed_allocation(record: JsonDict, previous: JsonDict, result: JsonDict) -> None:
    """Downloading or parsing diagnostic files doesn't change how the job ended."""
    prior = tasks._scheduler_failure_stage(previous)
    if prior and record.get("scheduler_terminal_confirmed") is True:
        outcome = prior
        if record["action"] in {"status", "monitor", "reconcile"} and result.get("scheduler_terminal_confirmed"):
            # A retained collection/assessment can mask a corrected allocation in lifecycle_stage.
            observed = tasks._observed_task_stage({**record, "assessment": None}, result)
            if observed in {"completed", "failed", "cancelled", "timeout"}:
                outcome = observed
        if outcome != "completed" and record["lifecycle_stage"] != outcome:
            record["scheduler_failure_stage"] = outcome
    repeated_failure = (
        record["lifecycle_stage"] in {"failed", "timeout", "cancelled"}
        and record["lifecycle_stage"] == previous.get("lifecycle_stage")
    )
    if not record["failure_diagnosis"] and (
        repeated_failure or (prior and tasks._scheduler_failure_stage(record) == prior)
    ):
        record["failure_diagnosis"] = tasks._safe_failure_diagnosis(
            previous.get("failure_diagnosis"), job_ids=record["job_ids"]
        )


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
        if not failed or damaged_collection or not record.get("last_observation"):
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
            **record.get("operation_results", {}), action: deepcopy(compact_operation_payload({
                key: value for key, value in result.items()
                if not key.startswith("_") and key not in {"task_card", "preparation_plan", "input_identity"}
            })),
        }
        # The generated workdir can be unrelated to the directory imported
        # for analysis. Keep the latter only on the matching local receipt.
        if (action == "analyze" and result.get("output_origin") == "local_import"
                and result.get("parser_contract") == "chem.compute.vasp.output.v2"):
            source = arguments.get("vasp_output_dir") or result.get("workdir")
            if source:
                root = Path(record["project_root"])
                with suppress(OSError, ValueError, RuntimeError):
                    path = (root / Path(source).expanduser()).resolve().relative_to(root)
                    record["operation_results"][action]["import_directory"] = path.as_posix()
                    prior = (previous.get("operation_results") or {}).get(action) or {}
                    meaningful |= prior.get("import_directory") != path.as_posix()
    if not meaningful:
        for key in ("event_id", "recorded_at_ns", "action"):
            record[key] = previous[key]
        if record.get("status") in {"block", "blocked", "denied"}:
            record["repeat_count"] = int(previous.get("repeat_count") or 1) + 1
            record["last_repeated_at_ns"] = time.time_ns()
    return meaningful


def _append_warning(result: JsonDict, warning: str) -> None:
    warnings = result.get("warnings")
    if not isinstance(warnings, list):
        if isinstance(warnings, tuple):
            warnings = list(warnings)
        else:
            warnings = [] if warnings is None else [warnings]
        result["warnings"] = warnings
    if warning not in warnings:
        warnings.append(warning)


def _save_task_event_locked(
    arguments: JsonDict, *, action: str, result: JsonDict,
    expected_record: JsonDict | None = None, expected_event_id: str | None = None,
) -> str:
    directory, project = tasks.task_directory(arguments)
    directory.mkdir(parents=True, exist_ok=True)
    authority = tasks.read_task_authority(arguments)
    previous_payload = authority["payload"] if authority is not None else None
    previous = tasks._latest_from_payload(arguments, directory, project, previous_payload) or {}
    if previous and (action == "adopt" or (action == "analyze" and arguments.get("engine") == "pyscf")):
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
    # Preparation and intent require valid new evidence. Once dispatch may have
    # happened, or for observations of older inputs, preserve the event first.
    dispatched = bool(
        result.get("job_id") or result.get("job_ids") or result.get("local_run_id")
        or result.get("submission_uncertain") or action == "submit"
    )
    allow_unavailable = dispatched or (
        not result.get("input_identity") and action not in {"submit_intent", "recover_inputs"}
    )
    identity = _retain_input_snapshots(
        directory, result, previous, allow_unavailable=allow_unavailable,
    )
    if isinstance(result.get("warnings"), list) and "input_snapshot_unavailable" in result["warnings"]:
        _append_warning(returned_result, "input_snapshot_unavailable")
        if result.get("input_identity"):
            result["input_identity"] = identity
            returned_result["input_identity"] = deepcopy(identity)
    thread_id = tasks.task_integrations().thread_identity() or previous.get("codex_thread_id")
    record = _base_task_record(action, arguments, result, previous, project, context, job_ids, identity, thread_id)
    _preparation_values(record, previous, arguments, result, action=action, prepared_inputs=prepared_inputs)
    try:
        _capture_current_inputs(record, previous, result, project, action=action, prepared_inputs=prepared_inputs)
    except (ValueError, OSError) as exc:
        if not dispatched or (
            isinstance(exc, ValueError) and str(exc) != "input_changed_during_identity_capture"
        ):
            raise
        _append_warning(record, "input_snapshot_unavailable")
        _append_warning(returned_result, "input_snapshot_unavailable")
    _submission_values(record, previous, arguments, result, action=action, prepared_inputs=prepared_inputs)
    from chem_compute_ops.retained_collection import retain_vasp_collection

    same_calculation = record["calculation_id"] == tasks._calculation_id(previous)
    verified_requeue = action == "reconcile" and bool(result.get("scheduler_identity")) and bool(
        result.get("verified_requeue_submit_times")
    )
    local_changed = bool(
        previous.get("local_run_id") and result.get("local_run_id")
        and result["local_run_id"] != previous["local_run_id"]
    )
    if local_changed:
        # An identical input bundle does not identify a process invocation.
        for key in ("last_observation", "last_observation_attempt", "last_queried_at_ns",
                    "local_terminal_confirmed", "local_process_status"):
            if key not in result:
                record.pop(key, None)
    if verified_requeue or local_changed:
        # Historical revisions still carry these results. Downstream readers
        # of the current revision must recollect for the new run.
        operations = record.get("operation_results") or {}
        for name in ("collect", "analyze", "assess", "status_analysis"):
            operations.pop(name, None)
        record.pop("scheduler_resources", None)
    same_attempt = same_calculation and not (verified_requeue or local_changed)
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
        # Retention can detect a conflicting output version after _event_result
        # has made a private copy. Preserve the verified receipt for recovery
        # while surfacing the rejection to direct event writers too.
        if action == "collect" and result.get("status") == "blocked" and result.get("output_identity") == {}:
            returned_result.update(
                status="blocked", blockers=list(result.get("blockers") or []),
                output_identity={}, output_origin=None, analysis_id=None,
                execution_allowed=False, output_parsed=False,
            )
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
    if same_attempt and job_ids:
        _carry_failed_allocation(record, previous, result)
    meaningful = _history_values(record, previous, arguments, result, action=action, thread_id=thread_id)
    # A first database event is self-contained, including an imported legacy task.
    old = previous if (previous_payload or {}).get("record") else {}
    attempt = record.get("last_observation_attempt") or {}
    # A transport failure is not a successful identity check. Keep the
    # prior rejection separate from the blockers of this specific query.
    if (
        same_attempt and attempt.get("retained_previous")
        and not tasks.scheduler_identity_rejection(record)
        and (rejection := tasks.scheduler_identity_rejection(previous))
    ):
        attempt["retained_identity_rejection"] = rejection
    receipt = tasks._persist_task_authority(
        arguments, record, retain_history=meaningful,
        history_payload=task_event(record, old) if meaningful else None,
        authority_snapshot=authority,
    )
    catalog_warning = receipt.get("catalog_warning")
    if isinstance(catalog_warning, str) and catalog_warning:
        _append_warning(returned_result, catalog_warning)
    if record.get("objective_ref") and receipt.get("status") != "superseded":
        from chem_compute_ops.research_plan_store import ResearchPlanStore

        try:
            ResearchPlanStore(project).record_task_result(record, task_record_ref(record))
        except (ValueError, OSError, TypeError):
            # Preserve the durable execution result even if the derived feedback
            # needs reconciliation; never provoke a second submission.
            returned_result.setdefault("warnings", []).append("research_result_feedback_pending")
    return task_record_ref(record)
