"""Project task continuation, reconciliation, cancellation and recovery actions."""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from chem_compute_core.execution_mode import active_execution_mode, configured_execution_mode
from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes, write_new_bytes
from chem_compute_core.result_fields import select_result_fields
from chem_compute_core.runtime_support import quote_linux
from chem_compute_core.slurm_queue import (
    SLURM_CLUSTER_SUFFIX,
    SLURM_JOB_NUMBER,
    SLURM_TERMINAL_STATES,
)

from chem_compute_ops import project_task_store as _store
from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.output_identity import safe_file_identity
from chem_compute_ops.project_authorization import (
    AuthorizationTicketRootPolicyError,
    assert_no_reparse_path,
    authorization_record_execution,
    configured_authorization_context,
    issue_project_operation_ticket,
    project_authorization_scope,
    record_project_execution,
    validate_authorization_ticket_scope,
    validate_project_lease_scope,
)
from chem_compute_ops.project_authorization_records import record_scheduler_outcome
from chem_compute_ops.project_task_store import (
    CONTEXT_FIELDS,
    _calculation_id,
    _safe_input_identity,
    _task_authority_available,
    _task_authority_key,
    _task_authority_store,
    hydrate_task,
    latest_task,
    latest_tasks_by_job,
    read_task_authority_page,
    read_task_authority_scope,
    read_task_record,
    recorded_result_card,
    save_task_event,
    selected_latest_tasks,
    task_directory,
    task_recovery_card,
)
from chem_compute_ops.remote_artifact_manifest import _reject_constant, _unique_object
from chem_compute_ops.remote_observation import annotate_slurm_exits, matches_submission_window
from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state
from chem_compute_ops.task_record_storage import (
    IMPORTED_EVENT_SCOPE,
    SUBMIT_LOCK,
    TASK_DIRECTORY,
    parse_task_record_ref,
    task_record_receipt,
    task_record_ref,
)

_TASK_LIST_KEYS = (
    "submission_uncertain", "retry_permitted", "blockers",
    "task_id", "engine", "job_ids", "stage", "next_action", "submission_state", "check_stale", "scheduler_failure_stage",
    "pending_cancellations", "qe_retention", "target", "observed_at", "last_check_status", "last_checked_at",
    "local_run_id", "local_process_status", "local_terminal_confirmed", "exit_code", "failure_domain", "failure_codes",
)
_TASK_FIELD_GUARDS = {
    "task_id", "job_ids", "stage", "next_action", "status", "blockers", "warnings", "branch_deferral",
    "failure_codes", "scheduler_failure_stage", "submission_uncertain", "scientific_warnings", "scientific_qualification_passed",
    "assessment_status", "source_rechecked", "unit", "units", "can_promote_to_success", "historical",
}

SLURM_ACCOUNTING_IDENTITY = (
    "Cluster", "Restarts", "SLUID", "OriginalSLUID", "HetJobID", "HetJobOffset",
    "ArrayJobID", "ArrayTaskID",
)
SLURM_ALLOCATION_ID = re.compile(r"[0-9]{1,20}(?:[_+][0-9]{1,20})?")
SLURM_SUBMIT_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
SLURM_FEDERATION_FIRST_JOB_ID = 1 << 26


def cancellation_scope_guard(job: str) -> list[str]:
    leader = int(re.split(r"[_+]", job, maxsplit=1)[0])
    if leader < SLURM_FEDERATION_FIRST_JOB_ID:
        return []
    # A federated pending cancel can reach every active sibling. A local
    # queue match only verifies the sibling at the selected controller.
    return [
        'if ! origin=$(squeue --local --noheader --array --jobs="$job" --Format=Origin:128 | '
        """awk 'NF {print $1}'); then""",
        '  echo SCHEDULER_ALLOCATION_UNCONFIRMED >&2; exit 65; fi',
        'case "$origin" in',
        '  NA|N/A) ;;',
        '  "") echo SCHEDULER_ALLOCATION_UNCONFIRMED >&2; exit 65;;',
        '  *) echo FEDERATED_CANCEL_SCOPE_UNVERIFIED >&2; exit 65;;',
        'esac',
    ]


def valid_submit_time(value: object) -> bool:
    if not isinstance(value, str) or not SLURM_SUBMIT_TIME.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def scheduler_uses_utc(record: dict[str, Any]) -> bool:
    identity = record.get("scheduler_identity") or {}
    return bool(identity.get("submission_received_at_utc") or identity.get("submit_time_clock") == "UTC")


def _submission_stamp(arguments: dict[str, Any], record: dict[str, Any], clock: str) -> int | None:
    """Never substitute a monitor check, adoption or download for a submission."""
    jobs = list(map(str, record.get("job_ids") or []))
    if not jobs:
        return None
    if clock == "scheduler_submit":
        identity = record.get("scheduler_identity") or {}
        stamp = identity.get("submit_time")
        if (jobs == [str(identity.get("job_id"))] and valid_submit_time(stamp)
                and scheduler_uses_utc(record) and not _store.scheduler_identity_rejection(record)):
            return _store._result_instant_ns(stamp + "Z")
        return None
    if not record.get("calculation_id") or not _task_authority_available(arguments):
        return None
    # Limit history replay to this page and the requested batch. Later edits
    # and polling cannot redate an accepted submission or turn intent into one.
    request = dict(arguments, task_id=record["task_id"])
    project = Path(configured_authorization_context(arguments)["project_root"])
    for event in _store._task_history_records(request, set(), project, include_submissions=True):
        if event["recorded_at_ns"] > record["recorded_at_ns"]:
            break
        if event.get("calculation_id") == record["calculation_id"]:
            return event["recorded_at_ns"]
    return None


def _clean_static_filter(arguments, lookup):
    """Match preview pins to selected local imports, never open paths from the preview."""
    ids = [lookup["parent_task_id"], lookup["method_task_id"]]
    source = lookup["source"]
    if ids[0] == ids[1] or source["clean_slab"].get("output_directory") == source["slab_adsorbate"].get("output_directory"):
        return None
    records = selected_latest_tasks(dict(arguments, task_ids=ids))
    for role, record in zip(("clean_slab", "slab_adsorbate"), records, strict=True):
        if not record or record["context"].get("engine") != "vasp":
            return None
        run = _store.vasp_adsorption_run(record, recorded_result_card(record)).get("run")
        pin = source[role]
        if not run or not pin.get("expected_poscar_sha256") or any(pin.get(k) != run.get(k) for k in (
                "output_directory", "expected_output_sha256", "expected_contcar_sha256", "expected_poscar_sha256")):
            return None
    target = lookup["target_if_confirmed"]
    labels = dict(reference="clean_static", parent=ids[0],
                  parent_contcar_sha256=source["clean_slab"]["expected_contcar_sha256"],
                  method_source_sha256=source["slab_adsorbate"]["expected_output_sha256"]["OUTCAR"],
                  cutoff_ev=str(float(target["cutoff_ev"])), mesh=" ".join(map(str, target["mesh"])),
                  offsets=" ".join(str(float(x)) for x in target["offsets"]))
    return dict(task_family=["static"], labels={k: [v] for k, v in labels.items()}, scan_pages=10)


def _pyscf_reuse(record: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Compare only values actually bound to the selected local observation."""
    receipt = _store._bound_analysis(record) or {}
    data = receipt.get("analysis_result") or {}
    if (receipt.get("output_origin") != "local_import" or data.get("printed_input_check") != "matched"
            or data.get("energy_scope") != "external_converged_scf"):
        return {"status": "unavailable", "reason": "no_bound_external_scf_observation"}
    fragment = data.get("pyscf_fragment") or {}
    model = data.get("printed_model") or {}
    matched, conflicts, unknown = [], [], []
    for key in ("atom", "charge", "spin", "method", "xc", "basis"):
        actual = (fragment if key in {"atom", "charge", "spin"} else model).get(key)
        intended = plan.get(key)
        if actual is None or intended is None or (key == "atom" and fragment.get("unit") != "Angstrom"):
            unknown.append(key)
            continue
        if key in {"method", "xc", "basis"}:
            actual, intended = actual.casefold(), intended.strip().casefold()
        (matched if actual == intended else conflicts).append(key)
    # Even a matching SCF record does not bind the environment or integration grid.
    status = "conflict" if conflicts else "incomplete" if unknown else "review_candidate"
    return {
        "status": status, "matched": matched, "conflicts": conflicts, "unknown": [*unknown, "medium", "grid"],
        "scope": "saved_external_observation_only", "source_rechecked": False, "can_promote_to_success": False,
        "next_step": ("条件不符。仅作历史对照, 不用旧能量代表新条件。" if conflicts else
                      "仅复查历史读数。核实未记录或未指定条件后再判断能否沿用。"),
    }


def scheduler_accounting_format(fields: str) -> str:
    """Request optional columns only when the target's sacct advertises them."""
    requested = " ".join(SLURM_ACCOUNTING_IDENTITY)
    return "\n".join((
        f"account_fields={quote_linux(fields)}",
        'account_supported=$(sacct --helpformat 2>/dev/null || true)',
        f"for field in {requested}; do",
        '''  if printf '%s\\n' "$account_supported" | tr -s '[:space:]' '\\n' | grep -Fxq -- "$field"; then''',
        '    case "$field" in',
        '      Cluster) account_fields="$account_fields,$field%128";;',
        '      SLUID|OriginalSLUID) account_fields="$account_fields,$field%64";;',
        '      *) account_fields="$account_fields,$field";;',
        '    esac',
        '  fi',
        'done',
    ))


def scheduler_accounting_metadata(columns: str, row: list[str]) -> dict[str, str]:
    names = {"Cluster": "cluster", "Restarts": "restarts",
             "SLUID": "sluid", "OriginalSLUID": "original_sluid",
             "HetJobID": "het_job_id", "HetJobOffset": "het_job_offset",
             "ArrayJobID": "array_job_id", "ArrayTaskID": "array_task_id"}
    names_list = [column.split("%", 1)[0] for column in columns.split(",")]
    return {
        names[column]: value for column, value in zip(names_list[6:], row[5:], strict=False)
        if column in names and value not in {"", "Unknown", "N/A"}
    }


def task_integrations() -> Any:
    return _store.task_integrations()


def guarded(handler: Any) -> Any:
    def call(arguments: dict[str, Any]) -> Any:
        try:
            return handler(arguments)
        except (ValueError, OSError, KeyError) as exc:
            return {"status": "blocked", "blockers": [str(exc)], "retry_permitted": False}

    return call


def _record_outcome(arguments: dict[str, Any], action: str, record: Any,
                    result: dict[str, Any]) -> dict[str, Any]:
    failed = (result.get("execution_record") or {}).get("status", "ok") != "ok"
    try:
        save_task_event(arguments, action=action, result={**result, "job_ids": result.get("job_ids")
                        or record["job_ids"]}, expected_record=record)
    except Exception as exc:
        result["recording_error"] = type(exc).__name__
        failed = True
    result["persistence_status"] = "failed" if failed else "saved"
    if failed or (action != "reconcile" and result.get("scheduler_accepted") is None):
        result.update(next_action="reconcile", retry_permitted=False)
    return result


def _scheduler_guard_rejection(receipt: dict[str, Any]) -> str:
    """Only a complete exit from our pre-dispatch guard proves no mutation ran."""
    if (receipt.get("status") != "failed" or type(receipt.get("exit_code")) is not int
            or receipt["exit_code"] != 65
            or receipt.get("timed_out") or receipt.get("stderr_truncated")
            or receipt.get("stdout_truncated")):
        return ""
    error = receipt.get("stderr")
    return error.strip() if isinstance(error, str) else ""


def _reserve_action(
    arguments: dict[str, Any], job_id: str, action: str, run_id: str, *, settings: dict | None = None,
    allocation: dict[str, str] | None = None,
) -> Path | None:
    directory, _ = task_directory(arguments)
    directory.mkdir(parents=True, exist_ok=True)
    reservation = directory / f"{action}-{job_id}.reservation"
    action_lock = directory / f"scheduler-action-{job_id}"
    intent = {"job_id": job_id, "run_id": run_id, "status": "pre_dispatch",
              "scheduler_request_sent": False, "scheduler_accepted": None}
    if settings:
        intent["settings"] = settings
    if allocation:
        intent["allocation"] = allocation
    try:
        with project_file_lock(action_lock):
            for other in ("cancel", "adjust_queue"):
                other_path = directory / f"{other}-{job_id}.reservation"
                if other != action and (other_path.exists() or other_path.is_symlink()):
                    return None
            publish_new_bytes(reservation, json.dumps(intent, sort_keys=True).encode())
    except FileExistsError:
        return None
    return reservation


def _retain_action_receipt(reservation: Path, result: dict[str, Any]) -> None:
    """Keep only the exact scheduler outcome for repair, never raw logs or authorization."""
    from chem_compute_ops.project_layout import replace_text

    receipt = {k: result[k] for k in ("job_id", "run_id", "status", "settings", "allocation",
                                      "scheduler_request_sent", "scheduler_accepted") if k in result}
    try:
        with project_file_lock(reservation.parent / f"scheduler-action-{receipt['job_id']}"):
            action = receipt["run_id"].split(".", 1)[0]
            current = _recovery_receipt(reservation, receipt["job_id"], action)
            if current and current.get("run_id") == receipt["run_id"]:
                replace_text(reservation, json.dumps(receipt, sort_keys=True))
    except OSError:
        result.setdefault("warnings", []).append("scheduler_recovery_receipt_not_saved")


def _recovery_receipt(path: Path, job: str, action: str) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as stream:
            data = stream.read(2049)
        if len(data) > 2048:
            return None
        receipt = json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError):
        return None
    if (not isinstance(receipt, dict) or receipt.get("job_id") != job
            or "scheduler_request_sent" not in receipt or "scheduler_accepted" not in receipt
            or not re.fullmatch(action + r"\.[0-9a-f]{32}", str(receipt.get("run_id")))):
        return None
    # Only an intact intent can be released before contacting the scheduler.
    # An inconsistent outcome must never be mistaken for evidence of no dispatch.
    status = receipt.get("status")
    sent = receipt["scheduler_request_sent"]
    accepted = receipt["scheduler_accepted"]
    uncertain, success = (
        ("cancel_unconfirmed", "cancel_requested") if action == "cancel"
        else ("queue_update_unconfirmed", "queue_update_accepted")
    )
    if status == "pre_dispatch":
        valid = sent is False and accepted is None
    elif status in ("dispatch_reserved", uncertain):
        valid = sent is None and accepted is None
    elif status == "blocked" or (action == "cancel" and status == "skipped"):
        valid = sent is False and accepted is False
    else:
        valid = status == success and sent is True and accepted is True
    return receipt if valid else None


def _arm_action(path: Path, job: str, action: str, run_id: str) -> bool:
    from chem_compute_ops.project_layout import replace_text

    with project_file_lock(path.parent / f"scheduler-action-{job}"):
        current = _recovery_receipt(path, job, action)
        if not current or current.get("run_id") != run_id or current.get("status") != "pre_dispatch":
            return False
        current.update(status="dispatch_reserved", scheduler_request_sent=None)
        replace_text(path, json.dumps(current, sort_keys=True))
    return True


def _release_action(
    path: Path, job: str, action: str, run_id: str, *, expected_status: str | None = None
) -> bool:
    with project_file_lock(path.parent / f"scheduler-action-{job}"):
        current = _recovery_receipt(path, job, action)
        if current and current.get("run_id") == run_id and (
            expected_status is None or current.get("status") == expected_status
        ):
            path.unlink(missing_ok=True)
            return True
    return False


class _ProjectTaskActions:
    def __init__(self, executor: Any) -> None:
        self.executor = executor

    def _scheduler_request(self, **kwargs: Any) -> dict[str, Any]:
        try:
            receipt = self.executor(**kwargs)
        except Exception as exc:
            return {"status": "unknown", "error": type(exc).__name__}
        if not isinstance(receipt, dict):
            return {"status": "unknown", "error": "scheduler_receipt_missing"}
        if receipt.get("status") == "completed" and (
            receipt.get("timed_out") or type(receipt.get("exit_code", 0)) is not int
            or receipt.get("exit_code", 0) != 0
            or receipt.get("stderr_truncated") or receipt.get("failure_class") or receipt.get("blockers")
            or (kwargs["tool_id"] != "squeue" and receipt.get("stdout_truncated"))
        ):
            return {**receipt, "status": "unknown", "error": "scheduler_receipt_incomplete"}
        return receipt

    def _pending_action(self, job_id: str) -> dict[str, Any]:
        return {**self.blocked("scheduler_action_requires_reconciliation"),
                "job_id": job_id, "scheduler_accepted": None, "next_action": "reconcile",
                "scheduler_request_sent": False, "retry_permitted": False}

    def blocked(self, code: Any) -> Any:
        return {"status": "blocked", "blockers": [code], "retry_permitted": False}

    def missing_task(self, arguments: dict[str, Any], *, action: Any) -> Any:
        result = self.blocked("task_record_missing")
        fields = ["project_root", "task_id", "job_id", "target", "remote_root", "remote_workdir"]
        if all(arguments.get(key) for key in fields):
            result["next_action"] = {
                "tool": "chem_compute_project_adopt",
                "arguments": {
                    **{key: arguments[key] for key in fields},
                    **({"engine": arguments["engine"]} if arguments.get("engine") else {}),
                    "execute": True,
                },
            }
        else:
            result["next_action"] = {"tool": "chem_compute_project_adopt", "required_fields": fields}
        result["resume_tool"] = "chem_compute_project_" + action
        return result

    def scheduler_environment(self, record: dict[str, Any]) -> list[str]:
        # ProjectExecution captures SubmitTime with TZ=UTC. Historical jobs
        # adopted via squeue/sacct use the site's clock. Never try both times
        # for an action, since an ID can belong to a different allocation.
        identity = record.get("scheduler_identity") or {}
        env = ["export LC_ALL=C", "unset SLURM_CLUSTERS"]
        if scheduler_uses_utc(record) or not (identity or record.get("historical_job")):
            env.append("export TZ=UTC SLURM_TIME_FORMAT=standard")
        else:
            env.append("export SLURM_TIME_FORMAT=standard")
        return env

    def historical_owner_guard(self, record: Any) -> Any:
        owner = (record.get("historical_job") or {}).get("owner") or (
            record.get("scheduler_identity") or {}
        ).get("owner")
        if not owner:
            return []
        return [
            f'test "$(id -un)" = {quote_linux(owner)} '
            '|| { echo HISTORICAL_JOB_OWNER_MISMATCH >&2; exit 65; }',
        ]

    @staticmethod
    def action_allocation(record: dict[str, Any], job: str) -> dict[str, str]:
        identity = record.get("scheduler_identity") or record.get("historical_job") or {}
        if str(identity.get("job_id")) != job:
            return {}
        return {
            key: str(identity[key]) for key in ("cluster", "sluid", "submit_time", "restarts")
            if identity.get(key) is not None
        }

    def scheduler_action_identity_guard(self, record: dict[str, Any], job: str) -> list[str]:
        identity = self.action_allocation(record, job)
        failure = '|| { echo SCHEDULER_ALLOCATION_UNCONFIRMED >&2; exit 65; }'
        checks = []
        cluster = identity.get("cluster")
        if cluster:
            checks.extend([
                """cluster=$(scontrol show config | awk '$1 == "ClusterName" && $2 == "=" {print $3}') """
                + failure,
                f'test "$cluster" = {quote_linux(cluster)} {failure}',
            ])
        # squeue reports the run's OriginalSLUID. sacct SLUID additionally
        # changes when the run is resized; it is not the live action guard.
        binding = record.get("scheduler_identity") or record.get("historical_job") or {}
        if sluid := (binding.get("original_sluid") if identity else None) or identity.get("sluid"):
            checks.extend([
                'sluid=$(squeue --local --noheader --array --jobs="$job" --Format=SLUID:64 | '
                """awk 'NF {print $1}') """ + failure,
                f'test "$sluid" = {quote_linux(sluid)} {failure}',
            ])
        return checks

    @staticmethod
    def submit_time(record: dict[str, Any], job: str) -> str | None:
        identity = record.get("scheduler_identity") or record.get("historical_job") or {}
        value = identity.get("submit_time")
        if str(identity.get("job_id")) == job and isinstance(value, str) and valid_submit_time(value):
            return value
        return None

    @staticmethod
    def scheduler_identity_matches(
        record: dict[str, Any], job: str, metadata: dict[str, str], *, require_accounting_identity: bool = False,
    ) -> bool:
        identity = record.get("scheduler_identity") or record.get("historical_job") or {}
        identity_job = identity.get("job_id")
        if identity_job is not None and str(identity_job) != job:
            return False
        for name in (
            "array_job_id", "array_task_id", "cluster", "sluid", "original_sluid",
            "het_job_id", "het_job_offset",
        ):
            expected = identity.get(name)
            observed = metadata.get(name)
            if expected is not None and expected != "":
                if require_accounting_identity and name in {"cluster", "sluid", "original_sluid"}:
                    if observed != str(expected):
                        return False
                elif observed and observed != str(expected):
                    return False
        return True

    @staticmethod
    def verified_requeue(record: dict[str, Any], job: str, metadata: dict[str, str], *, new_run: bool = False) -> bool:
        identity = record.get("scheduler_identity") or record.get("historical_job") or {}
        if (str(identity.get("job_id")) != job or not metadata.get("cluster")
                or metadata["cluster"] != identity.get("cluster")
                or not metadata.get("original_sluid") or not identity.get("original_sluid")
                or (metadata["original_sluid"] != identity["original_sluid"]) != new_run):
            return False
        if not identity.get("sluid") or not metadata.get("sluid") or metadata["sluid"] == identity["sluid"]:
            return False
        old_restarts, new_restarts = str(identity.get("restarts", "")), metadata.get("restarts", "")
        return (old_restarts.isascii() and old_restarts.isdecimal()
                and new_restarts.isascii() and new_restarts.isdecimal()
                and int(old_restarts) < int(new_restarts) < 4294967294)

    def listing(self, arguments: dict[str, Any]) -> Any:
        view = arguments.get("view", "summary")
        copy_dir = arguments.get("collection_copy_dir")
        if copy_dir is not None:
            if (view != "results" or arguments.get("execute") or not arguments.get("record_ref")
                    or arguments.get("engine", "vasp") != "vasp"
                    or not {"collection_repair", "collection_repair.local_files"} <= set(arguments.get("fields") or [])
                    or any(k in arguments for k in ("task_ids", "job_ids", "result_refs", "result_window",
                                                    "clean_static_lookup", "pyscf_reuse", "review_filter"))):
                return self.blocked("collection_copy_requires_single_result_ref_and_explicit_file_review")
            arguments = dict(arguments, engine="vasp")
        lookup = arguments.get("clean_static_lookup")
        conflicting_labels = []
        if lookup is not None:
            if (view != "results" or arguments.get("engine", "vasp") != "vasp" or arguments.get("execute")
                    or any(k in arguments for k in ("task_id", "task_ids", "job_ids", "record_ref", "result_refs",
                                                    "result_window", "review_filter", "pyscf_reuse"))):
                return self.blocked("clean_static_lookup_requires_current_vasp_page")
            with project_authorization_scope(arguments.get("project_root"), read_only=True):
                lookup = dict(lookup)
                candidates = {}
                for key, role in (("parent_task_id", "clean_slab"), ("method_task_id", "slab_adsorbate")):
                    if key in lookup:
                        continue
                    matches = _store.vasp_import_matches(arguments, lookup["source"][role])
                    if matches is None:
                        return self.blocked("clean_static_import_limit_requires_explicit_task_ids")
                    candidates[key] = matches
                    if len(matches) == 1:
                        lookup[key] = matches[0]
                if any(len(ids) != 1 for ids in candidates.values()):
                    reason = ("clean_static_sources_unverified_recheck_imports" if not all(candidates.values())
                              else "clean_static_import_ambiguous_select_task")
                    return dict(self.blocked(reason), recorded_import_candidates=candidates)
                resolved = _clean_static_filter(arguments, lookup)
            if not resolved:
                return self.blocked("clean_static_sources_unverified_recheck_imports")
            arguments = dict(arguments, engine="vasp", review_filter=resolved)
        plan = arguments.get("pyscf_reuse")
        if plan is not None:
            if (view != "results" or arguments.get("execute") or arguments.get("engine", "pyscf") != "pyscf"
                    or not (arguments.get("task_id") or arguments.get("record_ref") or arguments.get("engine"))):
                return self.blocked("pyscf_reuse_requires_scoped_read_only_results")
            arguments = {**arguments, "engine": "pyscf"}
            if "atom" in plan and (plan.get("unit") != "Angstrom" or not all(
                    isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and isinstance(pair[1], list) and len(pair[1]) == 3
                    and all(type(x) in (int, float) and abs(x) < float("inf") for x in pair[1])
                    for pair in plan["atom"])):
                return self.blocked("pyscf_reuse_requires_ordered_angstrom_coordinates")
        compare = "seen_result_refs" in arguments
        if compare and view != "results":
            return self.blocked("seen_result_refs_require_results")
        seen_outputs = set()
        seen_analyses = set()
        seen_files = {}

        def file_set(record):
            # Only after result_output_key validated the complete identity map.
            # Byte equality is a review hint, not an allocation or analysis match.
            return frozenset((name, item["sha256"]) for name, item in record["output_identity"].items())

        criteria = arguments.get("review_filter")
        if criteria is not None and (view != "results" or "task_id" in arguments
                                     or "record_ref" in arguments or not isinstance(criteria, dict)
                                     or not criteria or set(criteria) - {"findings", "labels", "task_family", "stage", "submission_window", "scan_pages"}):
            return self.blocked("review_filter_requires_results_page")
        scan_pages = (criteria or {}).get("scan_pages")
        if "scan_pages" in (criteria or {}) and (
            type(scan_pages) is not int or not 1 <= scan_pages <= 10 or not criteria.get("labels")
            or set(criteria) - {"labels", "task_family", "scan_pages"} or "task_ids" in arguments
        ):
            return self.blocked("scan_pages_requires_current_label_filter")
        missing_labels = []
        label_groups = {"monitor": [], "reconcile": [], "unknown": [], "recorded_analysis": [], "review": []}
        window = (criteria or {}).get("submission_window")
        missing_times = []
        if "submission_window" in (criteria or {}):
            try:
                if not isinstance(window, dict) or set(window) != {"start", "end", "clock"}:
                    raise ValueError
                start, end = (_store._result_instant_ns(window[k]) for k in ("start", "end"))
                if not 0 <= start < end < 2**63 or window["clock"] not in ("first_submit_record", "scheduler_submit"):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                return self.blocked("invalid_submission_window")
        if "labels" in arguments and view != "annotate":
            return self.blocked("labels_require_annotation")
        read_view = view in {"summary", "results", "full"}
        if not read_view and ("fields" in arguments or "if_task_version" in arguments):
            return self.blocked("task_projection_requires_read_view")
        revisions = []
        include_call = any(path.partition(".")[0] == "next_call" for path in arguments.get("fields") or [])

        include_outputs = any(path.partition(".")[0] == "output_identity" for path in arguments.get("fields") or [])
        include_children = any(path.partition(".")[0] == "recovery_children" for path in arguments.get("fields") or [])
        include_outcar = any(path.partition(".")[0] == "local_outcar" for path in arguments.get("fields") or [])
        include_restart = any(path.partition(".")[0] == "restart_review" for path in arguments.get("fields") or [])
        include_repair = any(path.partition(".")[0] == "collection_repair" for path in arguments.get("fields") or [])
        include_run = any(path.partition(".")[0] == "vasp_adsorption_run" for path in arguments.get("fields") or [])
        include_evidence = any(path.partition(".")[0] == "vasp_evidence" for path in arguments.get("fields") or [])

        def project_fields(row: dict[str, Any]) -> dict[str, Any]:
            if fields := arguments.get("fields"):
                guards = _TASK_FIELD_GUARDS | {"result_comparison"} if compare else _TASK_FIELD_GUARDS
                if plan is not None:
                    guards = guards | {"pyscf_reuse", "task_record_ref", "analysis_id", "output_origin"}
                if "result_window" in arguments or "result_refs" in arguments:
                    guards = guards | {"task_record_ref", "recorded_at_ns", "last_action", "last_status",
                                       "analysis_status", "recorded_next_action", "target", "engine"}
                row, selection = select_result_fields(row, fields, guards)
                if selection["missing"]:
                    row["missing_fields"] = selection["missing"]
                if "missing_count" in selection:
                    row["missing_field_count"] = selection["missing_count"]
            return row

        @lru_cache(maxsize=16)
        def objective_for(ref):
            from chem_compute_ops.research_plan_store import ResearchPlanStore

            with suppress(OSError, ValueError):
                root = configured_authorization_context(arguments)["project_root"]
                return ResearchPlanStore(root).read_objective(ref)
            return None

        def project_record(record, *, single=False, historical=False):
            revisions.append(record.get("event_id"))
            if not historical and view in {"summary", "results"}:
                record = _store.current_submission_snapshot(arguments, record)
            if view == "results" or "result_refs" in arguments:
                row = recorded_result_card(record, include_next_call=include_call and not historical)
                if plan is not None:
                    row["pyscf_reuse"] = _pyscf_reuse(record, plan)
                # A shared summary must identify the recorded bytes without
                # opening today's files or exposing local source directories.
                if view == "export" or include_outputs:
                    row["output_identity"] = safe_file_identity(record.get("output_identity"))
                if compare:
                    key = _store.result_output_key(record)
                    analysis = row.get("analysis_id")
                    row["result_comparison"] = {
                        "output_key": key,
                        "output": "unavailable" if not key else "seen" if key in seen_outputs else "not_in_baseline",
                        "analysis": ("unavailable" if not key or not analysis else "seen"
                                     if (key, analysis) in seen_analyses else "not_in_baseline"),
                    }
                    if key and key not in seen_outputs and (ref := seen_files.get(file_set(record))):
                        row["result_comparison"]["matching_files_ref"] = ref
                if (not historical and row["next_action"] == "collect" and row["engine"] == "vasp"
                        and row["job_ids"] and not row["output_origin"] and "collection" not in row["review"]):
                    row["review"]["collection"] = {"inspect_fields": ["collection_repair"]}
                if (not historical and row["next_action"] in {"analyze", "review", "done"} and row["job_ids"]
                        and record.get("retained_vasp_collection") and _store._matches_retained_collection(record)):
                    # This is a recorded receipt, not a check of today's local copy.
                    collection = row["review"].setdefault("collection", {})
                    collection.setdefault("inspect_fields", ["collection_repair", "collection_repair.local_files"])
                if include_children and not historical and row.get("engine") == "vasp":
                    row["recovery_children"] = _store.recovery_children(arguments, record)
                if include_evidence and not historical and row.get("engine") == "vasp":
                    row["vasp_evidence"] = _store.vasp_evidence_files(record, row)
            elif view == "full":
                row = record
            else:
                row = task_recovery_card(record)
                context = record.get("context") or {}
                row["engine"] = context.get("engine")
                if context.get("backend") == "remote" and row["job_ids"]:
                    # A later failed refresh can retain an older running observation.
                    attempt = record.get("last_observation_attempt") or {}
                    row.update(target=context.get("target"),
                               observed_at=(record.get("last_observation") or {}).get("observed_at"),
                               last_check_status=attempt.get("status"), last_checked_at=attempt.get("observed_at"))
                if not single and "fields" not in arguments:
                    row = {k: row[k] for k in _TASK_LIST_KEYS if k in row}
            if (not historical and view in {"summary", "results"} and record.get("objective_ref")
                    and row.get("next_action") in {"prepare", "configure", "submit"}):
                _store.apply_branch_deferral(
                    row, record, objective_for(record["objective_ref"]),
                    include_call=include_call or (single and view == "summary"),
                )
            if historical and view != "full":
                # An executable continuation by task_id addresses the latest
                # allocation, not the one selected by a historical event ref.
                row.pop("monitor_recovery", None)
                row.pop("native_recovery", None)
                if row.get("submission_state") == "submit_ready":
                    row["submission_state"] = "historical"
                row.update(
                    historical=True, recorded_next_action=row["next_action"], next_action="review",
                    next_call={"tool": "chem_compute_project_tasks", "arguments": {
                        "project_root": record["project_root"], "task_id": record["task_id"],
                    }},
                )
            if criteria:
                review = row["review"]
                if (any(row.get(k, review.get(k)) not in criteria[k] for k in ("stage", "task_family") if k in criteria)
                        or ("findings" in criteria and not set(criteria["findings"]).intersection(review["findings"]))):
                    return None
                requested = criteria.get("labels", {})
                labels = review["labels"]
                if any(k in labels and labels[k] not in choices for k, choices in requested.items()):
                    if lookup and labels.get("parent") == lookup["parent_task_id"]:
                        conflicting_labels.append(row["task_id"])
                    return None
                if requested.keys() - labels.keys():
                    if scan_pages:
                        missing_labels.append(row["task_id"])
                    return None
                if scan_pages:
                    # Report only the current card's evidence, never infer a running job or acceptance.
                    action = row["next_action"]
                    attempt = record.get("last_observation_attempt") or {}
                    if action == "monitor" and attempt.get("status") in {"unknown", "blocked", "error"}:
                        action = "unknown"
                    elif action not in {"monitor", "reconcile"}:
                        action = "recorded_analysis" if row["analysis_status"] == "recorded" else "review"
                    label_groups[action].append(row["task_id"])
                if window:
                    stamp = _submission_stamp(arguments, record, window["clock"])
                    if stamp is None:
                        missing_times.append(record["task_id"])
                        return None
                    if not start <= stamp < end:
                        return None
                    review["submission_time_ns"] = stamp
            if include_outcar and view == "results" and not historical and row.get("engine") == "vasp":
                row["local_outcar"] = _store.local_outcar_review(record, row)
            if include_restart and view == "results" and not historical and row.get("engine") == "vasp":
                mode = active_execution_mode() or configured_execution_mode()
                children = row.get("recovery_children") or _store.recovery_children(arguments, record)
                row["restart_review"] = _store.vasp_restart_review(record, row, children, mode.value)
            if include_repair and view == "results" and not historical and row.get("engine") == "vasp":
                mode = active_execution_mode() or configured_execution_mode()
                repair = row["collection_repair"] = _store.collection_repair_preview(
                    record, row, mode.value, copy_dir=copy_dir,
                    compare_files="collection_repair.local_files" in arguments["fields"],
                )
                if row["next_action"] in {"analyze", "review", "done"} and (
                    repair.get("local_metadata_gaps") or repair["status"] == "local_review_required"
                ):
                    # The collection event remains true; today's local copy cannot back a fresh analysis.
                    row["next_action"] = "review"
                    row.pop("next_call", None)
            if include_run and view == "results" and not historical and row.get("engine") == "vasp":
                row["vasp_adsorption_run"] = _store.vasp_adsorption_run(record, row)
            return project_fields(row)

        with project_authorization_scope(
            arguments.get("project_root"), read_only=read_view or view == "history",
        ):
            if compare:
                baseline = dict(arguments, result_refs=arguments["seen_result_refs"])
                for prior in _store.selected_result_events(baseline):
                    if key := _store.result_output_key(prior):
                        seen_outputs.add(key)
                        seen_files.setdefault(file_set(prior), task_record_ref(prior))
                        if _store._bound_analysis(prior):
                            seen_analyses.add((key, prior["analysis_id"]))
            result = self._list_records(arguments, project_record)
            pages = 1
            if scan_pages and result.get("status") == "ok":
                # Use the same scoped cursor even through empty matches. Do not exceed
                # the ordinary 100-card response bound or skip the tail of a page.
                rows = result["tasks"]
                matched = sum(row is not None for row in rows)
                while pages < scan_pages and result.get("next_cursor") and matched < 100:
                    page = self._list_records({
                        **arguments, "cursor": result["next_cursor"],
                        "limit": min(arguments.get("limit", 20), 100 - matched),
                    }, project_record)
                    if page.get("status") != "ok":
                        return page
                    pages += 1
                    matched += sum(row is not None for row in page["tasks"])
                    rows.extend(page["tasks"])
                    result = {**page, "tasks": rows}
        if not read_view or result.get("status") not in {"ok", "partial"}:
            return result
        if view in {"summary", "results"}:
            result["live_state_verified"] = False
            if result.get("missing_job_ids"):
                result["missing_job_scope"] = (
                    "No binding in the selected project records. Verify the original project path, "
                    "task store and site. Not a live queue check or permission to resubmit."
                )
        if criteria:
            rows = result["tasks"]
            result["tasks"] = [row for row in rows if row is not None]
            result["selection"] = {
                "scope": "current_page", "examined": len(rows), "matched": len(result["tasks"]),
                "task_ids": [row["task_id"] for row in result["tasks"]],
                "live_state_verified": False, "side_effects_executed": False,
            }
            if scan_pages:
                result["selection"].update(
                    scope="scanned_pages", pages=pages, matched_by_evidence=label_groups,
                    unverified_label_task_ids=missing_labels,
                    covered_from_start=not arguments.get("cursor") and not result.get("has_more")
                    and len(rows) == result["total"],
                )
            if lookup:
                result["selection"].update(
                    review_filter=criteria, conflicting_parent_label_task_ids=conflicting_labels,
                    method_task_id=lookup["method_task_id"], parent_task_id=lookup["parent_task_id"],
                    scope_note="Recorded labels only. Check outstanding or uncertain work first. "
                               "No match does not establish no submission or authorize a retry.",
                )
            if window:
                result["selection"].update(submission_window=window, unverified_submission_time_task_ids=missing_times)
        scope = {k: arguments[k] for k in (
            "review_filter", "job_ids", "target", "result_window", "result_refs", "seen_result_refs",
            "project_root", "task_id", "task_ids", "record_ref", "engine", "cursor", "limit", "fields", "pyscf_reuse",
            "collection_copy_dir",
        ) if k in arguments}
        version = hashlib.sha256(json.dumps(
            [scope, view, revisions, result], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if version == arguments.get("if_task_version"):
            if "tasks" in result:
                result["tasks"] = []
            for key in ("task", "related_records", "record"):
                result.pop(key, None)
            result["not_modified"] = True
        elif "record" in result and arguments.get("fields"):
            # A legacy file may change in place without a new event id.
            # Version its full readback above, then project the same snapshot.
            document = result["record"]
            if isinstance(document, dict):
                result["record"] = project_fields(document)
            elif isinstance(document, list) and all(isinstance(row, dict) for row in document):
                result["record"] = [project_fields(row) for row in document]
            else:
                return self.blocked("task_fields_require_object_records")
        result["task_version"] = version
        return result

    def _export_selected_results(self, arguments, rows):
        path = Path(arguments.get("export_path") or "")
        root = Path(configured_authorization_context(arguments)["project_root"])
        if (not path.is_absolute() or not path.is_relative_to(root) or ".." in path.parts
                or path.suffix.lower() != ".json"):
            return self.blocked("result_export_requires_project_json_path")
        for row in rows:
            row.pop("next_call", None)
        payload = {"scope": "retained_collect_analyze_events", "tasks": rows,
                   "history_is_authorization": False, "live_state_verified": False}
        data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode()
        receipt = {"export_path": str(path), "result_refs": arguments["result_refs"],
                   "sha256": hashlib.sha256(data).hexdigest(), "total": len(rows)}
        with PinnedOutputDirectory(path.parent) as directory:
            if path.exists() or path.is_symlink():
                return self.blocked("result_export_path_exists")
            if arguments.get("execute") is not True:
                return {"status": "planned", **receipt}
            publish_new_bytes(Path(path.name), data, parent_fd=directory.fd,
                              on_staged=lambda *_: directory.verify())
            directory.verify()
        return {"status": "exported", **receipt}

    def _list_records(self, arguments, project_record):
        target = arguments.get("target")
        if "target" in arguments and (not isinstance(target, str) or not target.strip()):
            return self.blocked("task_target_invalid")

        def matches_scope(record):
            context = record.get("context") or {}
            return ((not target or context.get("target") == target)
                    and (not arguments.get("engine") or context.get("engine") == arguments["engine"]))

        results = arguments.get("view") == "results"
        if "result_refs" in arguments:
            if arguments.get("view") not in {"results", "export"} or any(key in arguments for key in (
                "task_id", "task_ids", "job_ids", "record_ref", "result_window", "engine", "target",
                "review_filter", "limit", "cursor",
            )):
                return self.blocked("result_refs_require_results_or_export_without_other_selectors")
            rows = [project_record(record, historical=True) for record in _store.selected_result_events(arguments)]
            if not results:
                return self._export_selected_results(arguments, rows)
            return {"status": "ok", "tasks": rows, "total": len(rows), "result_refs": arguments["result_refs"],
                    "live_state_verified": False, "history_is_authorization": False}
        if "result_window" in arguments:
            if not results or any(key in arguments for key in (
                "task_id", "task_ids", "job_ids", "record_ref", "engine", "target", "review_filter",
            )):
                return self.blocked("result_window_requires_results_page_without_other_selectors")
            page = _store.result_event_page(arguments)
            return {
                "result_refs": [task_record_ref(record) for record in page["records"]],
                "status": "ok", "tasks": [project_record(record, historical=True) for record in page.pop("records")],
                "scope": "retained_collect_analyze_events", "live_state_verified": False,
                "history_is_authorization": False, **page,
            }
        if "job_ids" in arguments:
            jobs = arguments["job_ids"]
            if (arguments.get("view", "summary") not in {"summary", "full", "results"}
                    or any(k in arguments for k in ("task_id", "task_ids", "record_ref", "limit", "cursor", "review_filter"))
                    or not isinstance(jobs, list) or not 1 <= len(jobs) <= 100
                    or not all(isinstance(j, str) and SLURM_ALLOCATION_ID.fullmatch(j) for j in jobs)
                    or len(set(jobs)) != len(jobs) or ("target" in arguments and not arguments["target"])):
                return self.blocked("job_ids_require_exact_read_selection")
            matches = {job: [] for job in jobs}
            records = {}
            for record in latest_tasks_by_job(arguments):
                task = record["task_id"]
                records[task] = record
                context = record.get("context") or {}
                for job in matches.keys() & set(map(str, record["job_ids"])):
                    matches[job].append({"task_id": task, "target": context.get("target"),
                                         "remote_workdir": context.get("remote_workdir")})
            missing = [job for job, rows in matches.items() if not rows]
            ambiguous = [job for job, rows in matches.items() if len(rows) > 1]
            if ambiguous and arguments.get("view") == "results":
                # Recheck just the selected job at its site, not the whole batch.
                # A site alone cannot disambiguate a reused number on that site.
                mode = active_execution_mode() or configured_execution_mode()
                for job in ambiguous:
                    targets = [item["target"] for item in matches[job]]
                    for item in matches[job]:
                        target = item["target"]
                        if target and targets.count(target) == 1:
                            item["next_call"] = {"tool": "chem_compute_project_tasks", "arguments": {
                                "project_root": records[item["task_id"]]["project_root"],
                                "execution_mode": mode.value, "view": "results", "job_ids": [job],
                                **({"fields": arguments["fields"]} if "fields" in arguments else {}),
                                "target": target, **({"engine": arguments["engine"]} if arguments.get("engine") else {}),
                            }}
            unique = dict.fromkeys(rows[0]["task_id"] for rows in matches.values() if len(rows) == 1)
            return {
                "status": "partial" if missing or ambiguous else "ok",
                "tasks": [project_record(records[task]) for task in unique], "total": len(unique),
                "job_matches": matches, "missing_job_ids": missing, "ambiguous_job_ids": ambiguous,
                "live_state_verified": False, "history_is_authorization": False,
            }
        if "task_ids" in arguments:
            if arguments.get("view", "summary") not in {"summary", "full", "results"} or not arguments["task_ids"] or any(
                k in arguments for k in ("task_id", "record_ref", "limit", "cursor")
            ):
                return self.blocked("task_ids_require_read_view_without_other_selectors")
            selected = []
            missing = []
            records = selected_latest_tasks(arguments)
            for task_id, record in zip(arguments["task_ids"], records, strict=True):
                if not record or not matches_scope(record):
                    missing.append(task_id)
                else:
                    selected.append(project_record(record))
            return {"status":"partial" if missing else "ok", "tasks":selected,
                    "total":len(selected), "missing_task_ids":missing, "history_is_authorization":False}
        if results and arguments.get("record_ref") and not arguments["record_ref"].startswith("chem-task://"):
            return self.blocked("task_reference_required")
        if arguments.get("view") in {"layout", "organize"}:
            inventory, organize_project = task_integrations().layout_operations()

            if arguments["view"] == "layout":
                from chem_compute_ops.project_layout import (
                    LOCAL_DIRECTORIES,
                    REMOTE_DIRECTORIES,
                    layout_state,
                )

                _, _, current = layout_state(arguments, read_only=True)
                return {"status": "ok", "inventory": inventory(arguments["project_root"]),
                        "local_directories": list(LOCAL_DIRECTORIES), "remote_directories": list(REMOTE_DIRECTORIES),
                        "max_directory_depth": 3, "bindings": current.payload if current else {}}
            return organize_project(arguments, executor=self.executor)
        if arguments.get("view") == "compact":
            return self.compact_context(arguments)
        historical = False
        if arguments.get("record_ref"):
            if not arguments["record_ref"].startswith("chem-task://"):
                if arguments["record_ref"].startswith("chem-file://"):
                    from chem_compute_ops.task_record_migration import read_imported_document

                    raw = read_imported_document(arguments, arguments["record_ref"])
                    try:
                        document = json.loads(raw)
                    except json.JSONDecodeError:
                        document = [json.loads(line) for line in raw.splitlines() if line.strip()]
                else:
                    document = read_task_record(arguments["record_ref"], arguments)
                if (arguments.get("task_id") and isinstance(document, dict)
                        and document.get("task_id") and document["task_id"] != arguments["task_id"]):
                    return self.blocked("task_record_task_id_mismatch")
                return {"status": "ok", "record_ref": arguments["record_ref"], "record": document}
            project = str(Path(configured_authorization_context(arguments)["project_root"]).resolve())
            task_id, event_id = parse_task_record_ref(arguments["record_ref"], project)
            if arguments.get("task_id") and task_id != arguments["task_id"]:
                return self.blocked("task_record_task_id_mismatch")
            arguments = {**arguments, "task_id": task_id}
            record, historical = _store._read_task_revision(arguments, Path(project), event_id)
            if "collection_copy_dir" in arguments and (not event_id or historical):
                return self.blocked("collection_copy_requires_current_event_ref")
        elif arguments.get("task_id"):
            record = latest_task(arguments)
        if arguments.get("task_id"):
            if not record:
                return self.blocked("task_record_missing")
            if target and (record.get("context") or {}).get("target") != target:
                return self.blocked("task_record_target_mismatch")
            if arguments.get("engine") and (record.get("context") or {}).get("engine") != arguments["engine"]:
                return self.blocked("task_record_engine_mismatch")
            if arguments.get("view") == "annotate":
                note = str(arguments.get("note") or "").strip()
                labels = arguments.get("labels") or {}
                if (not isinstance(labels, dict) or len(labels) > 32
                        or any(not isinstance(v, str) or not v.strip() or len(v) > 128
                               for pair in labels.items() for v in pair)):
                    return self.blocked("invalid_task_labels")
                if not note:
                    return self.blocked("task_note_required")
                if labels and not _store.label_binding(record):
                    return self.blocked("task_label_identity_required")
                reference = save_task_event(arguments, action="supplement", result={
                    "status": record["status"], "note": note,
                    "labels": labels,
                    "evidence_refs": arguments.get("evidence_refs") or [],
                }, expected_record=record, expected_event_id=record["event_id"])
                return {"status": "recorded", "task_id": record["task_id"], **task_record_receipt(reference)}
            if arguments.get("view") == "export":
                path = Path(arguments.get("export_path") or "")
                if not path.is_absolute():
                    return self.blocked("task_export_absolute_path_required")
                write_new_bytes(path, json.dumps(record, ensure_ascii=False, indent=2).encode())
                return {"status": "exported", "task_id": record["task_id"], "task_record_path": str(path)}
            if arguments.get("view") == "history":
                events = _task_authority_store(arguments, read_only=True).read_history(
                    _task_authority_key(arguments)
                )
                legacy = _task_authority_store(arguments, read_only=True).read_scope(
                    IMPORTED_EVENT_SCOPE, entity_prefix=_task_authority_key(arguments).entity_id+":"
                )
                combined = {entry.payload["event_id"]: dict(entry.payload) for entry in [*events, *legacy]}
                ordered = sorted(combined.values(), key=lambda item: item.get("recorded_at_ns") or item.get("event_recorded_at_ns") or 0)
                # Keep each page in chronological order, walking backwards from
                # the newest events. Do not splice pages across changed histories.
                reference = task_record_ref(record, current=True)
                snapshot = _store._request_digest([
                    reference, target, arguments.get("engine"), [event["event_id"] for event in ordered],
                ])
                end = len(ordered)
                if "cursor" in arguments:
                    match = re.fullmatch(r"history-v1:([0-9a-f]{64}):([1-9][0-9]{0,9})", arguments["cursor"])
                    if not match or match[1] != snapshot or int(match[2]) >= end:
                        return self.blocked("task_history_cursor_invalid_or_changed")
                    end = int(match[2])
                start = max(0, end - int(arguments.get("limit", 20)))
                return {
                    "status": "ok", "task_id": record["task_id"],
                    "task_record_ref": reference,
                    "events": ordered[start:end], "total": len(ordered),
                    "has_more": start > 0, "next_cursor": f"history-v1:{snapshot}:{start}" if start else None,
                }
            from chem_compute_ops.task_record_migration import related_documents

            return {
                "status": "ok",
                "task_id": record["task_id"],
                "task_record_ref": arguments.get("record_ref") or task_record_ref(record, current=True),
                "task": project_record(record, single=True, historical=historical),
                **({"related_records": related_documents(arguments)}
                   if arguments.get("view") == "full" and "fields" not in arguments else {}),
                "history_is_authorization": False,
            }
        context = configured_authorization_context(arguments)
        root = Path(context["evidence_root"]) / TASK_DIRECTORY
        limit = min(int(arguments.get("limit", 20)), 100)
        if limit < 1:
            return self.blocked("limit_invalid")
        records = []
        if _task_authority_available(arguments):
            page = read_task_authority_page(arguments, limit=limit)
            for entry in page.pop("entries"):
                record = entry["payload"].get("record")
                if not isinstance(record, dict):
                    record = latest_task({**arguments, "task_id": entry["payload"]["task_id"]})
                if record:
                    records.append(record)
            if page["total"] or arguments.get("cursor"):
                return {
                    "status": "ok",
                    "tasks": [project_record(record) for record in records],
                    **page,
                    "history_is_authorization": False,
                }
        if arguments.get("cursor"):
            return self.blocked("task_cursor_requires_durable_index")
        seen = {record["task_id"] for record in records}
        if root.exists():
            for directory in root.iterdir():
                if len(records) >= 1000:
                    return self.blocked("task_index_scan_limit_exceeded")
                if directory.is_dir() and not directory.is_symlink() and directory.name not in seen:
                    record = latest_task({**arguments, "task_id": directory.name})
                    if record and matches_scope(record):
                        records.append(record)
        records.sort(key=lambda r: r["recorded_at_ns"], reverse=True)
        return {
            "status": "ok",
            "tasks": [project_record(record) for record in records[:limit]],
            "total": len(records),
            "has_more": len(records) > limit,
            "next_cursor": None,
            "pagination_status": "legacy_index_required" if len(records) > limit else "complete",
            "history_is_authorization": False,
        }

    def compact_context(self, arguments: dict[str, Any]) -> Any:
        session_id = arguments.get("session_id") or ""
        if not isinstance(session_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", session_id
        ):
            return {}
        with project_authorization_scope(arguments.get("project_root"), read_only=True):
            missing_root = None
            try:
                available = _task_authority_available(arguments)
                page: dict[str, Any] = read_task_authority_page(
                    arguments, limit=4, codex_thread_id=session_id
                ) if available else {"entries": [], "total": 0}
            except AuthorizationTicketRootPolicyError as exc:
                if exc.code not in {"evidence_root_missing", "evidence_root_not_configured"}:
                    raise
                # A local plan is still readable; this says nothing about old jobs.
                available = False
                missing_root = exc
                page = {"entries": [], "total": 0}
            records = page["entries"]
            bound = [
                entry["payload"]
                for entry in records
                if entry["payload"].get("codex_thread_id") == session_id
            ]
            bound.sort(key=lambda record: record["event_recorded_at_ns"], reverse=True)
            from chem_compute_ops.research_plan_store import ResearchPlanStore, objective_card

            store = ResearchPlanStore(arguments["project_root"])
            objectives = {item["objective_ref"]: item for item in store.list_objectives()}
            cards = []
            for entry in bound[:4]:
                # Keep the session count, order and task cards on one verified
                # page. Legacy compact entries still resolve their pinned event.
                values = {**arguments, "task_id": entry["task_id"]}
                directory, project = task_directory(values)
                record = _store._latest_from_payload(values, directory, project, entry)
                if record is None or record.get("codex_thread_id") != session_id:
                    continue
                card = task_recovery_card(record, objective=objectives.get(record.get("objective_ref")))
                cards.append({
                    key: card[key]
                    for key in (
                        "task_id",
                        "stage",
                        "next_action",
                        "next_call",
                        "submission_uncertain",
                        "branch_deferral",
                        "retry_permitted",
                        "blockers",
                        "input_revision",
                        "input_identity",
                        "job_ids",
                        "failure_domain",
                        "scheduler_failure_stage",
                        "exit_code",
                        "failure_codes",
                        "objective_ref",
                        "research_question_ref",
                        "branch_ref",
                        "objective_binding",
                    )
                    if key in card
                })
                if card.get("objective_ref"):
                    objective = objectives.get(card["objective_ref"])
                    if objective:
                        cards[-1]["objective_context"] = objective_card(objective, project_root=store.project_root)
                cards[-1]["unexpanded_task_count"] = max(0, page["total"] - 4)
            represented = {card.get("objective_ref") for card in cards}
            for objective in objectives.values():
                if objective["objective_ref"] not in represented and session_id in objective.get("codex_thread_ids", []):
                    # A session page is not a census of an objective. Older
                    # evidence also cannot establish a current execution state.
                    unexpanded = page["total"] > len(bound) or any(
                        branch.get("task_evidence") for branch in objective["branch_states"].values()
                    )
                    cards.append({"objective_ref": objective["objective_ref"],
                                  "objective_context": objective_card(objective, project_root=store.project_root),
                                  "stage": "tasks_not_expanded" if unexpanded else "no_current_task",
                                  "next_action": "observe_existing_jobs"})
                    if not available:
                        cards[-1]["task_lookup_status"] = "execution_store_unavailable"
        if not cards:
            if missing_root is not None:
                raise missing_root
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": "Chem Compute 持久任务恢复 " + json.dumps(cards, ensure_ascii=False),
            }
        }

    def reconcile(self, arguments: dict[str, Any]) -> Any:
        arguments, record = hydrate_task(arguments)
        if arguments.get("execute") is True and not (record or {}).get("job_ids"):
            from chem_compute_ops.project_task_tracking import release_undispatched_submission

            directory, _ = task_directory(arguments)
            if recovered := release_undispatched_submission(arguments, directory / "submit-reservation"):
                return recovered
        if not record:
            return self.missing_task(arguments, action="reconcile")
        if arguments.get("backend") == "local":
            from chem_compute_ops.project_local_run import observe_local_run

            if arguments.get("execute") is not True:
                return {"status": "planned", "action": "reconcile", "side_effects_executed": False}
            result = observe_local_run(arguments)
            if result is None:
                return self.blocked("local_run_receipt_missing" if record.get("submission_uncertain")
                                    or record.get("local_run_id") else "indexed_local_run_required")
            result.pop("local_output_receipt", None)
            result["side_effects_executed"] = False
            result["observed_at"] = datetime.now(UTC).isoformat()
            try:
                reference = save_task_event(
                    arguments, action="reconcile", result=result, expected_event_id=record["event_id"],
                )
            except (OSError, ValueError) as exc:
                return {**result, "status": "uncertain", "persistence_status": "failed",
                        "recording_error": str(exc), "submission_uncertain": True,
                        "retry_permitted": False, "next_action": "reconcile"}
            return {**result, **task_record_receipt(reference), "persistence_status": "saved"}
        workdir = str(arguments.get("remote_workdir") or "")
        if not workdir.startswith("/") or ".." in Path(workdir).parts:
            return self.blocked("remote_workdir_invalid")
        scheduler_workdir = record.get("context", {}).get("scheduler_workdir") or workdir
        if not scheduler_workdir.startswith("/") or ".." in Path(scheduler_workdir).parts:
            return self.blocked("scheduler_workdir_invalid")
        array_index = record.get("context", {}).get("array_task_index")
        if array_index is not None and (type(array_index) is not int or not 0 <= array_index < 100):
            return self.blocked("array_task_index_invalid")
        lock_name = ".chem-compute-gromacs-submit.lock" if (
            (record.get("preparation_plan") or {}).get("engine_adapter_version") == "chem.compute.md.prepared-tpr.v1"
        ) else SUBMIT_LOCK
        lock_path = str(scheduler_workdir).rstrip("/") + "/" + lock_name + "/job-id"
        lock_pattern = "^" + SLURM_JOB_NUMBER + "(_[0-9]{1,20})?" + SLURM_CLUSTER_SUFFIX + "$"
        command = "\n".join(
            [
                "set -euo pipefail",
                *self.scheduler_environment(record),
                *self.historical_owner_guard(record),
                f"path=$(readlink -f -- {quote_linux(workdir)})",
                'test -d "$path"',
                'printf "WORKDIR=%s\\n" "$path"',
                'printf "ACCOUNT_USER=%s\\n" "$(id -un)"',
                "lock_job=''",
                f"if test -f {quote_linux(lock_path)} && test ! -L {quote_linux(lock_path)}; then",
                f"lock_pattern={quote_linux(lock_pattern)}",
                f"lock_job=$(head -c 129 -- {quote_linux(lock_path)})",
                'if (( ${#lock_job} > 128 )) || [[ ! "$lock_job" =~ $lock_pattern ]]; then lock_job=""; fi',
                "lock_job=${lock_job%%;*}",
                *(
                    [f'if test -n "$lock_job"; then lock_job="${{lock_job}}_{array_index}"; fi']
                    if array_index is not None
                    else []
                ),
                'if test -n "$lock_job"; then printf "LOCK_JOB=%s\\n" "$lock_job"; fi; fi',
            ]
        )
        indexed_jobs = [str(job) for job in record.get("job_ids", [])]
        directory, _ = task_directory(arguments)
        hint = owner = None
        reservation = directory / "submit-reservation"
        if not indexed_jobs and not reservation.is_symlink() and reservation.is_file():
            with reservation.open(encoding="utf-8") as stream:
                found = re.fullmatch(r"JOB_ID=(\d+(?:_\d+)?)\n", stream.read(128))
            if found:
                hint = found[1]
                indexed_jobs.append(hint)
        historical_job = record.get("historical_job") or {}
        accounting_fields = "JobID%64,State%32,ExitCode,User%128,WorkDir%4096,Submit%32"
        if any(not SLURM_ALLOCATION_ID.fullmatch(job) for job in indexed_jobs):
            return self.blocked("indexed_job_id_invalid")
        search_jobs = ",".join(indexed_jobs)
        reservations = {}
        invalid_reservations = []
        for job in record.get("job_ids", []):
            for action in ("cancel", "adjust_queue"):
                marker = directory / f"{action}-{job}.reservation"
                if receipt := _recovery_receipt(marker, job, action):
                    reservations[(job, action)] = (marker, receipt)
                elif marker.exists() or marker.is_symlink():
                    invalid_reservations.append({"job_id": job, "action": action})
        queue = 'squeue --local --noheader --array --user="$(id -un)" --format="%i|%Z|%V|%F|%K"'
        queue_probe = queue
        if search_jobs:
            queue_probe += f" --jobs={search_jobs}"
        queue_output = 'printf "%s\\n" "$queue"'
        failure = ["else echo QUEUE_UNAVAILABLE; fi"]
        if not search_jobs:
            queue_output += f' | awk -F"|" -v workdir={quote_linux(str(scheduler_workdir))} ' "'$2 == workdir'"
        else:
            # A retired ID can make an exact-ID query fail on older Slurm.
            # Check the complete owner queue and emit only the requested IDs.
            failure = [
                'elif [[ "$queue" == *"Invalid job id specified"* ]]; then',
                f"  if owner_queue=$({queue}); then",
                f'''    printf '%s\\n' "$owner_queue" | awk -F"|" -v ids={quote_linux(search_jobs)} '''
                """'BEGIN {n=split(ids, keys, ","); for (i=1; i<=n; i++) wanted[keys[i]]=1} $1 in wanted'""",
                "  else echo QUEUE_UNAVAILABLE; fi",
                "else echo QUEUE_UNAVAILABLE; fi",
            ]
        command += "\n" + "\n".join((
            f"if queue=$({queue_probe} 2>&1); then",
            queue_output,
            *failure,
        ))
        binding = record.get("scheduler_identity") or historical_job
        if len(indexed_jobs) == 1 and binding.get("original_sluid") and (
            prior_submit := self.submit_time(record, indexed_jobs[0])
        ):
            # Only a changed submit time needs the additional live run ID.
            # Older sites without this column can still reconcile the same run.
            command += "\n" + "\n".join((
                f"""if [[ "${{queue:-}}" == "{search_jobs}|"* && "${{queue}}" != *"|{prior_submit}|"* ]]; then""",
                '  if live=$(squeue --local --noheader --array --user="$(id -un)" '
                f'--jobs={search_jobs} --Format=SLUID:64 2>/dev/null); then',
                """    printf '%s\\n' "$live" | awk 'NF {print "QUEUE_SLUID=" $1}'""",
                "  fi",
                "fi",
            ))
        if indexed_jobs:
            for job in indexed_jobs:
                if (job, "adjust_queue") in reservations:
                    command += (
                        f"\nscontrol show job {job} -o | "
                        "awk '{for(i=1;i<=NF;i++) if ($i ~ /^(Priority|Nice|Partition)=/) "
                        f'print "SETTING|{job}|" $i}}\' || true'
                    )
            command += "\n" + "\n".join(
                [
                    scheduler_accounting_format(accounting_fields),
                    'printf "ACCOUNT_FIELDS=%s\\n" "$account_fields"',
                    f'if accounting=$(sacct -n -P -j {search_jobs} --local --duplicates --format="$account_fields"); then',
                    "printf '%s\\n' \"$accounting\" | sed 's/^/ACCOUNT|/'",
                    "else echo ACCOUNTING_UNAVAILABLE; fi",
                ]
            )
        else:
            command += '\nif test -n "$lock_job"; then\n' + "\n".join(
                [
                    scheduler_accounting_format(accounting_fields),
                    'printf "ACCOUNT_FIELDS=%s\\n" "$account_fields"',
                    'if accounting=$(sacct -n -P -j "$lock_job" --local --duplicates --format="$account_fields"); then',
                    "printf '%s\\n' \"$accounting\" | sed 's/^/ACCOUNT|/'",
                    "else echo ACCOUNTING_UNAVAILABLE; fi\nfi",
                ]
            )
        if arguments.get("execute") is not True:
            return {"status": "planned", "remote_command": command, "retry_permitted": False}
        released = []
        for (job, action), (marker, receipt) in reservations.items():
            if receipt.get("status") == "pre_dispatch" and _release_action(
                marker, job, action, receipt["run_id"], expected_status="pre_dispatch"
            ):
                released.append({"job_id": job, "action": action, "run_id": receipt["run_id"]})
        execution = self._scheduler_request(
            target=arguments.get("target"),
            remote_command="bash -lc " + quote_linux(command),
            timeout_seconds=30,
            tool_id="squeue",
            side_effect_level="P3_remote_probe",
            expected_outputs=[],
        )
        matches = []
        accounting_rows = {}
        observed_settings = {}
        queue_rows = []
        live_runs = []
        account_columns = ""
        actual = None
        for line in str(execution.get("stdout") or "").splitlines():
            if line.startswith("WORKDIR="):
                actual = line.removeprefix("WORKDIR=")
            elif line.startswith("ACCOUNT_USER="):
                owner = line.removeprefix("ACCOUNT_USER=")
            elif line.startswith("QUEUE_SLUID="):
                live_runs.append(line.removeprefix("QUEUE_SLUID="))
            elif line.startswith("ACCOUNT_FIELDS="):
                account_columns = line.removeprefix("ACCOUNT_FIELDS=")
            elif hint and line.startswith("LOCK_JOB=") and line.removeprefix("LOCK_JOB=") != hint:
                return {**self.blocked("scheduler_reconciliation_job_conflict"), "submission_uncertain": True}
            elif line.startswith("LOCK_JOB=") and not indexed_jobs:
                candidate = line.removeprefix("LOCK_JOB=")
                if SLURM_ALLOCATION_ID.fullmatch(candidate) and (
                    array_index is None or candidate.endswith("_" + str(array_index))
                ):
                    indexed_jobs.append(candidate)
            elif line.startswith("SETTING|"):
                fields = line.split("|", 2)
                if len(fields) == 3 and fields[1] in indexed_jobs:
                    key, _, value = fields[2].partition("=")
                    if key in {"Priority", "Nice", "Partition"} and value:
                        observed_settings.setdefault(fields[1], {})[key] = value
            elif line.startswith("ACCOUNT|"):
                fields = line.split("|")
                if len(fields) >= 6 and fields[1] in indexed_jobs:
                    accounting_rows.setdefault(fields[1], []).append(fields[2:])
            elif "|" in line:
                queue_rows.append(line.split("|", 1))
        if execution.get("status") != "completed":
            reason = (
                "historical_job_owner_mismatch"
                if "HISTORICAL_JOB_OWNER_MISMATCH" in str(execution.get("stderr") or "")
                else "scheduler_reconciliation_failed"
            )
            return {**self.blocked(reason), "execution": execution, "released_unsent_actions": released,
                    "next_action": "reconcile", "submission_uncertain": bool(record.get("submission_uncertain"))}
        if execution.get("stdout_truncated"):
            return {**self.blocked("scheduler_reconciliation_output_truncated"),
                    "submission_uncertain": bool(record.get("submission_uncertain")),
                    "next_action": "reconcile", "released_unsent_actions": released}
        if actual != workdir:
            return {**self.blocked("scheduler_reconciliation_workdir_mismatch"), "execution": execution}
        expected_owner = historical_job.get("owner") or (record.get("scheduler_identity") or {}).get("owner") or owner
        # Legacy adopted jobs may only report the owner in accounting.
        # Their shell guard already requires the bound account. A lost
        # submission still needs explicit ownership before binding a new ID.
        if expected_owner and owner != expected_owner and (owner is not None or not record.get("job_ids")):
            return {**self.blocked("scheduler_reconciliation_owner_mismatch"), "next_action": "reconcile",
                    "submission_uncertain": bool(record.get("submission_uncertain"))}
        # With no task-owned ID we queried the entire owner queue for this
        # directory. A surviving lock can belong to an earlier calculation.
        if not search_jobs and indexed_jobs:
            competing = sorted({
                job for job, raw in queue_rows
                if job not in indexed_jobs and SLURM_ALLOCATION_ID.fullmatch(job)
                and raw.partition("|")[0] == scheduler_workdir
                and (array_index is None or job.endswith(f"_{array_index}"))
            })
            if competing:
                return {**self.blocked("scheduler_reconciliation_job_conflict"),
                        "lock_job_id": indexed_jobs[0], "competing_active_job_ids": competing,
                        "submission_uncertain": True, "next_action": "reconcile",
                        "next_step": "同目录活跃作业与目录锁编号冲突。先核对本次提交回执和作业号, 不重复提交。"}
        accounting = {}
        accounting_times = {}
        requeue_candidates = {}
        resized = set()
        accounting_identity_conflicts = set()
        accounting_current_conflicts = set()
        conflicting_jobs = []
        account_value_count = len(account_columns.split(",")) - 1 if account_columns else None
        received_at = (record.get("scheduler_identity") or {}).get("submission_received_at_utc")
        for job, rows in accounting_rows.items():
            matched = {}
            descendants = {}
            live_candidates = {}
            segments = {}
            expected_time = self.submit_time(record, job)
            for row in rows:
                if account_value_count is not None and len(row) != account_value_count:
                    continue
                metadata = scheduler_accounting_metadata(account_columns, row)
                if "_" in job:
                    array_job, index = job.split("_", 1)
                    if (metadata.setdefault("array_job_id", array_job) != array_job
                            or metadata.setdefault("array_task_id", index) != index):
                        continue
                if "+" in job:
                    het_job, offset = job.split("+", 1)
                    if (metadata.setdefault("het_job_id", het_job) != het_job
                            or metadata.setdefault("het_job_offset", offset) != offset):
                        continue
                if not expected_owner or row[2:4] != [expected_owner, scheduler_workdir]:
                    continue
                if received_at is not None and not expected_time and not matches_submission_window(
                    received_at, row[4] if len(row) >= 5 else None,
                ):
                    continue
                if (expected_time and len(row) >= 5 and row[4] >= expected_time
                        and valid_submit_time(row[4])
                        and self.verified_requeue(record, job, metadata)
                        and self.scheduler_identity_matches(
                            record, job, {k: v for k, v in metadata.items() if k != "sluid"},
                        )):
                    descendants[tuple(row)] = metadata
                elif ((not expected_time or row[4:5] == [expected_time])
                      and self.scheduler_identity_matches(record, job, metadata, require_accounting_identity=True)):
                    matched[tuple(row)] = metadata
                elif (expected_time and len(row) >= 5 and valid_submit_time(row[4]) and row[4] > expected_time
                      and metadata.get("original_sluid") and live_runs == [metadata["original_sluid"]]
                      and metadata["original_sluid"] != binding.get("original_sluid")
                      and confirmed_slurm_state({"JobState": row[0]}) in {"PENDING", "RUNNING", "CONFIGURING"}
                      and self.verified_requeue(record, job, metadata, new_run=True)
                      and self.scheduler_identity_matches(record, job, {
                          k: v for k, v in metadata.items() if k not in {"sluid", "original_sluid"}
                      })):
                    live_candidates[tuple(row)] = metadata
                elif (expected_time and row[4:5] == [expected_time]
                      and row[0] != "RESIZING" and metadata.get("sluid") and binding.get("sluid")
                      and metadata.get("restarts") == str(binding.get("restarts"))
                      and metadata["restarts"].isascii() and metadata["restarts"].isdecimal()
                      and int(metadata["restarts"]) < 4294967294
                      and all(metadata.get(key) and metadata[key] == binding.get(key)
                              for key in ("cluster", "original_sluid"))
                      and self.scheduler_identity_matches(record, job, {
                          k: v for k, v in metadata.items() if k != "sluid"
                      })):
                    segments[tuple(row)] = metadata
            prior_bound = (
                indexed_jobs == [job] and len(matched) == 1 and owner == expected_owner
                and binding.get("owner") == owner and binding.get("cluster")
                and binding.get("target", arguments.get("target")) == arguments.get("target")
                and binding.get("workdir", scheduler_workdir) == scheduler_workdir
                and next(iter(matched.values())).get("restarts") == str(binding.get("restarts"))
            )
            # A RESIZING accounting row hands off to another segment of
            # this run. Never infer the successor from sacct output order.
            if (prior_bound and segments and next(iter(matched))[0] == "RESIZING"
                    and all(confirmed_slurm_state({"JobState": key[0]}) != "UNKNOWN" for key in segments)):
                matched = segments
                resized.add(job)
            # sacct --duplicates may return the retired allocation last. The
            # live queue must identify the new run, and the old run must be
            # present with its exact identity and restart count.
            if (prior_bound and live_candidates and len(matched) == 1
                    and len(queue_rows) == 1 and queue_rows[0][0] == job):
                queue_fields = queue_rows[0][1].split("|")
                if len(queue_fields) >= 2 and queue_fields[0] == scheduler_workdir:
                    replacements = {key: meta for key, meta in live_candidates.items()
                                    if key[4] == queue_fields[1]}
                    if len(replacements) > 1:
                        conflicting_jobs.append(job)
                        continue
                    descendants.update(replacements)
            if descendants:
                newest = max(int(value["restarts"]) for value in descendants.values())
                matched = {
                    row: value for row, value in descendants.items() if int(value["restarts"]) == newest
                }
            if len(matched) > 1:
                conflicting_jobs.append(job)
            elif len(matched) == 1:
                row, metadata = next(iter(matched.items()))
                if descendants:
                    requeue_candidates[job] = row[4]
                if len(row) >= 5 and valid_submit_time(row[4]):
                    accounting_times[job] = row[4]
                accounting[job] = {"state": row[0], "exit_code": row[1], **(
                    metadata if account_columns else {}
                )}
            else:
                accounting_identity_conflicts.add(job)
                if expected_time and any(row[4:5] == [expected_time] for row in rows):
                    accounting_current_conflicts.add(job)
        if conflicting_jobs:
            return {
                **self.blocked("scheduler_reconciliation_ambiguous_accounting"),
                "job_ids": conflicting_jobs, "submission_uncertain": True, "next_action": "reconcile",
            }
        replaced_active_jobs = set()
        queue_times = {}
        for job, raw in queue_rows:
            parts = raw.split("|")
            scheduler_path = parts[0] if parts else ""
            submit_time = parts[1] if len(parts) > 1 else ""
            metadata = {
                "array_job_id": parts[2] if len(parts) > 2 else "",
                "array_task_id": parts[3] if len(parts) > 3 else "",
            }
            if not SLURM_ALLOCATION_ID.fullmatch(job) or (indexed_jobs and job not in indexed_jobs):
                continue
            if scheduler_path != scheduler_workdir:
                if indexed_jobs:
                    replaced_active_jobs.add(job)
                continue
            expected_time = (requeue_candidates.get(job) or self.submit_time(record, job)
                             or accounting_times.get(job) or queue_times.get(job))
            if expected_time and expected_time != submit_time:
                replaced_active_jobs.add(job)
                continue
            if received_at is not None and not expected_time and not matches_submission_window(received_at, submit_time):
                replaced_active_jobs.add(job)
                continue
            if job in accounting_current_conflicts or not self.scheduler_identity_matches(record, job, metadata):
                replaced_active_jobs.add(job)
                continue
            if not indexed_jobs and array_index is not None and not job.endswith(f"_{array_index}"):
                continue
            if not indexed_jobs and array_index is None and scheduler_workdir != workdir:
                continue
            if valid_submit_time(submit_time):
                queue_times[job] = submit_time
            matches.append(job)
        # Slurm resets Submit on requeue. An older terminal row and an active
        # row for the same ID/path cannot identify the current allocation.
        for job in replaced_active_jobs:
            accounting.pop(job, None)
        matches = list(dict.fromkeys(job for job in matches if job not in replaced_active_jobs))
        queue_unavailable = "QUEUE_UNAVAILABLE" in str(execution.get("stdout") or "").splitlines()
        accounting_unavailable = "ACCOUNTING_UNAVAILABLE" in str(execution.get("stdout") or "").splitlines()
        active_jobs = set(matches)
        # Match the status monitor: a COMPLETED allocation with an
        # inconsistent exit is not proof for collection or continuation.
        exit_conflicts = {}
        for job, row in accounting.items():
            if (queue_unavailable or job in active_jobs or confirmed_slurm_state(row) != "COMPLETED"
                    or row["exit_code"] == "0:0"):
                continue
            code = row["exit_code"]
            source: dict[str, Any] = {"JobId": job, "JobState": "COMPLETED", "ExitCode": code}
            if re.fullmatch(r"[0-9]+:[0-9]+", code) and re.search("[1-9]", code):
                annotate_slurm_exits(None, source)
                reason = source["exit_conflicts"][0]["reason"]
            else:
                reason = "completed_exit_unverified"
            exit_conflicts[job] = {"reason": reason, "exit_code": code}
        terminal_jobs = {
            job for job, row in accounting.items() if not queue_unavailable and job not in exit_conflicts
            and job not in active_jobs and confirmed_slurm_state(row) in SLURM_TERMINAL_STATES
        }
        # A finished job can leave its lock behind for the next submission.
        # Only the pre-dispatch intent is a lower bound, never a later poll.
        # Keep the existing ten-minute allowance for scheduler clock skew.
        if (not search_jobs and terminal_jobs and received_at is None and array_index is None
                and record.get("action") == "submit_intent" and not binding):
            stamp = accounting_times.get(indexed_jobs[0])
            intent_ns = record.get("recorded_at_ns")
            if (not stamp or not intent_ns
                    or _store._result_instant_ns(stamp + "Z") < intent_ns - 600 * 10**9):
                return {**self.blocked("scheduler_reconciliation_identity_unconfirmed"),
                        "lock_job_id": indexed_jobs[0], "submission_uncertain": True,
                        "next_action": "reconcile", "identity_evidence_required": ["submit_time"],
                        "next_step": "目录锁对应的终态未能与本次提交时间核对。查本次提交回执, 不补收旧结果或重投。"}
        if not indexed_jobs and len(set(matches)) > 1:
            return {**self.blocked("scheduler_reconciliation_ambiguous_jobs"),
                    "matching_active_job_ids": matches, "submission_uncertain": True}
        if not indexed_jobs and not record.get("submission_uncertain"):
            return {**self.blocked("no_pending_submission_to_reconcile"),
                    "matching_active_job_ids": matches}
        if not indexed_jobs and matches:
            return {**self.blocked("scheduler_reconciliation_exact_job_evidence_required"),
                    "matching_active_job_ids": matches, "submission_uncertain": True,
                    "next_action": "reconcile", "identity_evidence_required": ["scheduler_receipt_or_submit_lock"]}
        if indexed_jobs and not record.get("job_ids") and (queue_unavailable or not (matches or accounting)):
            return {**self.blocked("scheduler_reconciliation_identity_unconfirmed"), "job_id": indexed_jobs[0],
                    "queue_unavailable": queue_unavailable,
                    "allocation_conflict_job_ids": sorted(replaced_active_jobs | accounting_identity_conflicts),
                    "submission_uncertain": True, "next_action": "reconcile"}
        result = {
            "status": "observed",
            "execution": execution,
            "job_ids": indexed_jobs or matches,
            "matching_active_job_ids": matches,
            "accounting": accounting,
            "allocation_conflict_job_ids": sorted(replaced_active_jobs | accounting_identity_conflicts),
            "verified_requeue_submit_times": {
                job: stamp for job, stamp in requeue_candidates.items()
                if not queue_unavailable and job not in replaced_active_jobs
            },
            **({"next_action": "reconcile", "identity_evidence_required": [
                "submit_time", "cluster", "original_sluid",
            ]} if replaced_active_jobs or accounting_identity_conflicts else {}),
            "queue_unavailable": queue_unavailable,
            "accounting_unavailable": accounting_unavailable,
            "released_unsent_actions": released,
            **({"invalid_action_receipts": invalid_reservations,
                "warnings": ["scheduler_action_receipt_invalid"]} if invalid_reservations else {}),
            "scheduler_terminal_confirmed": bool(indexed_jobs) and terminal_jobs.issuperset(indexed_jobs),
            "retry_permitted": False,
            "submission_uncertain": not bool(matches or accounting or (
                record.get("job_ids") and not record.get("submission_uncertain")
            )),
        }
        if exit_conflicts:
            result.update(scheduler_exit_conflicts=exit_conflicts, next_action="reconcile")
        if matches or accounting:
            identity = record.get("scheduler_identity") or historical_job
            identity_job = str(identity.get("job_id"))
            # Recover the exact allocation along with the ID. Subsequent
            # cancellation and observation must reject a later reuse of the
            # same number, owner and directory. Never invent a receipt time.
            if (len(indexed_jobs) == 1 and not queue_unavailable and owner and owner == expected_owner
                    and (not identity or (identity.get("submission_received_at_utc")
                         and (identity.get("job_id") is None or identity_job == indexed_jobs[0])))
                    and not identity.get("submit_time")):
                job = indexed_jobs[0]
                stamp = accounting_times.get(job) or queue_times.get(job)
                if stamp and job not in accounting_identity_conflicts:
                    result["scheduler_identity"] = {
                        **identity, "job_id": job, "owner": owner, "target": arguments.get("target"),
                        "workdir": scheduler_workdir, "submit_time": stamp, "submit_time_clock": "UTC",
                        **{k: v for k, v in accounting.get(job, {}).items() if k not in {"state", "exit_code"}},
                    }
            if identity_job in accounting and not queue_unavailable:
                verified_times = result["verified_requeue_submit_times"]
                stamp = accounting_times.get(identity_job)
                metadata = {k: v for k, v in accounting[identity_job].items() if k not in {"state", "exit_code"}}
                if identity_job in verified_times:
                    result["scheduler_identity"] = {
                        **{k: v for k, v in identity.items() if k not in {
                            "allocation_epoch", "identity_observed_at", "start_time", "requeue_segment_sluid",
                        }},
                        **metadata,
                        "submit_time": verified_times[identity_job],
                        "requeue_verified": True,
                    }
                elif stamp and stamp == self.submit_time(record, identity_job):
                    enriched = {**identity, **{k: v for k, v in metadata.items() if not identity.get(k)}}
                    if identity_job in resized:
                        if identity.get("requeue_verified"):
                            enriched.setdefault("requeue_segment_sluid", identity["sluid"])
                        enriched["sluid"] = metadata["sluid"]
                    if enriched != identity:
                        result["scheduler_identity"] = enriched
            repaired = {}
            observed_jobs = active_jobs | accounting.keys()
            current_record = (
                {**record, "scheduler_identity": result["scheduler_identity"]}
                if "scheduler_identity" in result else record
            )
            for (job, action), (marker, before) in reservations.items():
                if job not in observed_jobs or before.get("status") == "pre_dispatch":
                    continue
                receipt = _recovery_receipt(marker, job, action)
                if not receipt or receipt["run_id"] != before["run_id"]:
                    continue
                if action == "adjust_queue":
                    settings = receipt.get("settings")
                    if not isinstance(settings, dict) or not settings:
                        continue
                    observed = (
                        observed_settings.get(job, {})
                        if job in matches and job not in requeue_candidates and (
                            not receipt.get("allocation")
                            or receipt["allocation"] == self.action_allocation(current_record, job)
                        ) else {}
                    )
                    receipt["observed_settings"] = observed
                    receipt["settings_confirmed"] = (
                        all(str(value) == observed[key] for key, value in settings.items())
                        if settings.keys() <= observed.keys() else None
                    )
                repaired[f"{action}:{job}"] = receipt
            if repaired:
                result["scheduler_action_receipts"] = repaired
            _record_outcome(arguments, "reconcile", record, result)
            if result["persistence_status"] == "saved":
                for key, receipt in repaired.items():
                    action, job = key.split(":", 1)
                    if (
                        receipt.get("scheduler_request_sent") is False
                        or job in terminal_jobs
                        or (
                            action == "adjust_queue" and receipt.get("scheduler_request_sent") is True
                            and receipt.get("settings_confirmed") is True
                        )
                    ):
                        try:
                            _release_action(directory / f"{action}-{job}.reservation", job,
                                            action, receipt["run_id"])
                        except OSError:
                            result.setdefault("warnings", []).append("scheduler_action_reservation_release_failed")
        return result

    def cancel(self, arguments: dict[str, Any]) -> Any:
        if "tasks" in arguments:
            tasks = arguments.get("tasks")
            if not isinstance(tasks, list) or not 1 <= len(tasks) <= 100:
                return self.blocked("bounded_exact_task_list_required")
            identities = []
            for task in tasks:
                if (
                    not isinstance(task, dict)
                    or set(task) != {"task_id", "job_id"}
                    or not isinstance(task["task_id"], str)
                    or not task["task_id"]
                    or not isinstance(task["job_id"], str)
                    or not SLURM_ALLOCATION_ID.fullmatch(task["job_id"])
                ):
                    return self.blocked("exact_task_and_job_identity_required")
                identities.append((task["task_id"], task["job_id"]))
            if len(set(identities)) != len(identities):
                return self.blocked("duplicate_batch_task_identity")
            common = {key: value for key, value in arguments.items() if key not in {"tasks", "task_id", "job_id"}}
            results = []
            for task in tasks:
                try:
                    result = self.cancel({**common, **task})
                except (OSError, TypeError, ValueError) as exc:
                    result = self.blocked(str(exc) or "batch_cancel_failed")
                results.append({**task, **result})
            complete = all(row.get("status") in {"cancel_requested", "planned", "skipped"}
                           and row.get("persistence_status") != "failed" for row in results)
            return {
                "status": "completed" if complete else "partial",
                "tasks": results,
                "side_effects_executed": True if any(row.get("side_effects_executed") for row in results)
                else None if any(row.get("status") == "cancel_unconfirmed" for row in results) else False,
                "scheduler_terminal_confirmed": False,
            }
        arguments, record = hydrate_task(arguments)
        if not record:
            return self.missing_task(arguments, action="cancel")
        jobs = record.get("job_ids") or []
        requested = str(arguments.get("job_id") or (jobs[0] if len(jobs) == 1 else ""))
        if requested not in jobs or not SLURM_ALLOCATION_ID.fullmatch(requested):
            return self.blocked("indexed_job_id_required")
        heterogeneous = "+" in requested
        if heterogeneous and (int(requested.split("+", 1)[1]) == 0 or arguments.get("only_pending") is True):
            return {**self.blocked("heterogeneous_component_cancel_requires_nonzero_started_component"),
                    "job_id": requested, "scheduler_request_sent": False}
        workdir = str(arguments.get("remote_workdir") or "")
        remote_root = str((record.get("context") or {}).get("remote_root") or "")
        if arguments.get("remote_root") != remote_root:
            return self.blocked("task_context_conflict:remote_root")
        scheduler_workdir = str(record.get("context", {}).get("scheduler_workdir") or workdir)
        if not workdir.startswith("/") or not remote_root.startswith("/") or workdir == remote_root:
            return self.blocked("remote_project_scope_required")
        expected_time = self.submit_time(record, requested)
        queue_format = "%i|%u|%Z" + ("|%V" if expected_time else "")
        exact_match = '"$job|$(id -un)|$scheduler_path"' + (
            quote_linux("|" + expected_time) if expected_time else ""
        )
        command = "\n".join(
            [
                "set -euo pipefail",
                *self.scheduler_environment(record),
                *self.historical_owner_guard(record),
                f"root=$(readlink -f -- {quote_linux(remote_root)})",
                f"path=$(readlink -f -- {quote_linux(workdir)})",
                'case "$path" in "$root"/*) ;; *) exit 64;; esac',
                f"scheduler_path=$(readlink -f -- {quote_linux(scheduler_workdir)})",
                'case "$scheduler_path" in "$root"/*) ;; *) exit 64;; esac',
                f"job={quote_linux(requested)}",
                f'actual=$(squeue --local --noheader --array --jobs="$job" --format="{queue_format}")',
                f'test "$actual" = {exact_match} || {{ echo JOB_OWNER_OR_WORKDIR_MISMATCH >&2; exit 65; }}',
                *self.scheduler_action_identity_guard(record, requested),
                *cancellation_scope_guard(requested),
                *(
                    [
                        'if ! state=$(squeue --local --noheader --jobs="$job" --format="%T") '
                        '|| [[ "$state" != RUNNING && "$state" != SUSPENDED ]]; then',
                        '  echo HETEROGENEOUS_COMPONENT_NOT_STARTED >&2; exit 65; fi',
                    ]
                    if heterogeneous else []
                ),
                *(
                    [
                        'state=$(squeue --local --noheader --array --jobs="$job" --format="%T")',
                        'if test "$state" != PENDING; then printf "SKIPPED_NOT_PENDING\\n"; exit 0; fi',
                        'scancel --state=PENDING --user="$(id -un)" -- "$job"',
                    ]
                    if arguments.get("only_pending") is True
                    else ['scancel --user="$(id -un)" -- "$job"']
                ),
            ]
        )
        if arguments.get("execute") is not True:
            return {
                "status": "planned",
                "job_id": requested,
                "remote_command": command,
                "side_effects_executed": False,
            }
        if record.get("scheduler_terminal_confirmed"):
            return {"status": "skipped", "job_id": requested, "scheduler_request_sent": False,
                    "scheduler_terminal_confirmed": True, "side_effects_executed": False,
                    "retry_permitted": False}
        directory, _ = task_directory(arguments)
        if (directory / f"cancel-{requested}.reservation").exists():
            return self._pending_action(requested)
        with project_authorization_scope(arguments.get("project_root")):
            remote_paths = list(dict.fromkeys([workdir, scheduler_workdir]))
            run_id = "cancel." + uuid.uuid4().hex
            project_lease = bool(
                arguments.get("project_lease_path") or arguments.get("lease_id")
            )
            if project_lease:
                checked = validate_project_lease_scope(
                    arguments,
                    target=arguments.get("target"),
                    engine=arguments["engine"],
                    operation="cancel",
                    remote_paths=remote_paths,
                    resources=arguments.get("resources"),
                )
                if checked.get("status") != "authorized":
                    return checked
                record_args = {
                    "project_lease_path": checked.get("lease_path"),
                    "lease_id": checked.get("lease_id"),
                    "target": arguments.get("target"),
                    "engine": arguments["engine"],
                    "operation": "cancel",
                    "action": "cancel_own_job",
                    "task_path": workdir,
                    "remote_paths": remote_paths,
                    "run_id": run_id,
                    "job_id": requested,
                }
            else:
                ticket = issue_project_operation_ticket(
                    arguments,
                    action="cancel_own_job",
                    engine=arguments["engine"],
                    operation="cancel",
                    target=arguments.get("target"),
                    remote_paths=remote_paths,
                    command_candidates=["scancel"],
                )
                if ticket.get("status") != "authorized":
                    return ticket
                checked = validate_authorization_ticket_scope(
                    ticket_path=ticket["ticket_path"],
                    command_candidates=["cancel_own_job"],
                    target=arguments.get("target"),
                    remote_paths=remote_paths,
                )
                if checked.get("status") != "authorized":
                    return checked
                record_args = {
                    "ticket_path": ticket["ticket_path"],
                    "target": arguments.get("target"),
                    "run_id": run_id,
                    "command": "cancel_own_job",
                    "job_id": requested,
                }
            allocation = self.action_allocation(record, requested)
            reservation = _reserve_action(arguments, requested, "cancel", run_id, allocation=allocation)
            if reservation is None:
                return self._pending_action(requested)
            try:
                current = latest_task(arguments) or {}
                if _calculation_id(current) != _calculation_id(record) or any(
                    current.get(key) != record.get(key) for key in ("scheduler_identity", "historical_job")
                ) or current.get("scheduler_terminal_confirmed"):
                    started = self.blocked("task_context_changed_during_operation")
                else:
                    started = (
                        record_project_execution({**record_args, "event": "started"}) if project_lease
                        else authorization_record_execution({**record_args, "status": "started"})
                    )
            except Exception as exc:
                started = {**self.blocked("scheduler_action_start_not_saved"), "recording_error": type(exc).__name__}
            if started.get("status") != "ok":
                _release_action(reservation, requested, "cancel", run_id)
                return {**started, "scheduler_request_sent": False}
            if not _arm_action(reservation, requested, "cancel", run_id):
                return self._pending_action(requested)
            execution = self._scheduler_request(
                target=arguments.get("target"),
                remote_command="bash -lc " + quote_linux(command),
                timeout_seconds=30,
                tool_id="scancel",
                side_effect_level="P5_remote_scheduler_write",
                expected_outputs=[],
            )
            completed = execution.get("status") == "completed"
            stdout = execution.get("stdout", "")
            # A banner or an echoed command can mention a marker. It must
            # never release the pending action or permit a second scancel.
            if completed and isinstance(stdout, str) and "SKIPPED_NOT_PENDING" in stdout:
                status = ("skipped" if arguments.get("only_pending") is True
                          and stdout.strip() == "SKIPPED_NOT_PENDING" else "cancel_unconfirmed")
            else:
                status = "cancel_requested" if completed else "blocked"
            result = {
                "status": status,
                "job_id": requested,
                "execution": execution,
                "side_effects_executed": status == "cancel_requested",
                "scheduler_terminal_confirmed": False,
            }
            if result["status"] == "blocked":
                stderr = _scheduler_guard_rejection(execution)
                if stderr == "HISTORICAL_JOB_OWNER_MISMATCH":
                    result["blockers"] = ["historical_job_owner_mismatch"]
                elif stderr == "SCHEDULER_ALLOCATION_UNCONFIRMED":
                    result["blockers"] = ["scheduler_allocation_unconfirmed"]
                    result["next_action"] = "reconcile"
                elif stderr == "HETEROGENEOUS_COMPONENT_NOT_STARTED":
                    result["blockers"] = ["heterogeneous_component_cancel_requires_nonzero_started_component"]
                elif stderr == "FEDERATED_CANCEL_SCOPE_UNVERIFIED":
                    result["blockers"] = ["federated_cancel_scope_unverified"]
                elif stderr == "JOB_OWNER_OR_WORKDIR_MISMATCH":
                    result["blockers"] = ["job_identity_mismatch"]
            skipped = result["status"] == "skipped" or bool(result.get("blockers"))
            result.update(run_id=run_id, scheduler_request_sent=False if skipped else
                          True if result["status"] == "cancel_requested" else None,
                          scheduler_accepted=False if skipped else
                          True if result["status"] == "cancel_requested" else None)
            if result["scheduler_accepted"] is None:
                result.update(status="cancel_unconfirmed", side_effects_executed=None)
            if allocation:
                result["allocation"] = allocation
            _retain_action_receipt(reservation, result)
            if project_lease:
                result["execution_record"] = record_scheduler_outcome(record_project_execution,
                    {
                        **record_args,
                        "event": "completed" if result["status"] in {"cancel_requested", "skipped"} else "failed",
                        "status": result["status"],
                        "result_summary": result["status"],
                    }
                )
            else:
                result["execution_record"] = record_scheduler_outcome(authorization_record_execution,
                    {**record_args, "status": result["status"]}
                )
            _record_outcome(arguments, "cancel", record, result)
            if skipped and result["persistence_status"] == "saved":
                _release_action(reservation, requested, "cancel", run_id)
            return result

    def adjust_queue(self, arguments: dict[str, Any]) -> Any:
        arguments, record = hydrate_task(arguments)
        if not record:
            return self.missing_task(arguments, action="adjust_queue")
        context = record.get("context", {})
        target = context.get("target")
        engine = context.get("engine")
        workdir = context.get("remote_workdir") or ""
        scheduler_workdir = context.get("scheduler_workdir") or workdir
        remote_root = context.get("remote_root") or ""
        if not target or not engine or not all(
            path.startswith("/") for path in (remote_root, workdir, scheduler_workdir)
        ):
            return self.blocked("indexed_remote_task_scope_required")
        jobs = record.get("job_ids") or []
        job_id = str(arguments.get("job_id") or (jobs[0] if len(jobs) == 1 else ""))
        if job_id not in jobs or not SLURM_ALLOCATION_ID.fullmatch(job_id):
            return self.blocked("indexed_job_id_required")

        priority = arguments.get("priority")
        nice = arguments.get("nice")
        partition = arguments.get("partition")
        if priority is None and nice is None and partition is None:
            return self.blocked("queue_setting_required")
        if priority is not None and nice is not None:
            return self.blocked("priority_and_nice_are_mutually_exclusive")
        if priority is not None and (type(priority) is not int or not 1 <= priority <= 4294967293):
            return self.blocked("invalid_slurm_priority")
        if nice is not None and (type(nice) is not int or not 0 <= nice <= 2147483645):
            return self.blocked("invalid_slurm_nice")
        if partition is not None and (
            not isinstance(partition, str)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", partition)
        ):
            return self.blocked("invalid_slurm_partition")
        settings = {
            key: value
            for key, value in (("Priority", priority), ("Nice", nice), ("Partition", partition))
            if value is not None
        }
        update = " ".join(
            quote_linux(value)
            for value in [
                "scontrol",
                "update",
                f"JobId={job_id}",
                *(f"{key}={value}" for key, value in settings.items()),
            ]
        )
        result = {"status": "planned", "job_id": job_id, "settings": settings}
        if arguments.get("execute") is not True:
            return {**result, "side_effects_executed": False}
        if record.get("scheduler_terminal_confirmed"):
            return {**self.blocked("scheduler_job_already_terminal"), "job_id": job_id,
                    "scheduler_request_sent": False, "scheduler_terminal_confirmed": True}

        expected_time = self.submit_time(record, job_id)
        queue_format = "%i|%u|%Z|%T" + ("|%V" if expected_time else "")
        exact_match = '"$job|$(id -un)|$scheduler_path|PENDING"' + (
            quote_linux("|" + expected_time) if expected_time else ""
        )
        command = "\n".join(
            [
                "set -euo pipefail",
                *self.scheduler_environment(record),
                *self.historical_owner_guard(record),
                f"root=$(readlink -f -- {quote_linux(remote_root)})",
                f"path=$(readlink -f -- {quote_linux(workdir)})",
                'case "$path" in "$root"/*) ;; *) exit 64;; esac',
                f"scheduler_path=$(readlink -f -- {quote_linux(scheduler_workdir)})",
                'case "$scheduler_path" in "$root"/*) ;; *) exit 64;; esac',
                f"job={quote_linux(job_id)}",
                f'actual=$(squeue --local --noheader --array --jobs="$job" --format="{queue_format}")',
                f'test "$actual" = {exact_match} || '
                '{ echo JOB_NOT_PENDING_OR_IDENTITY_MISMATCH >&2; exit 65; }',
                *self.scheduler_action_identity_guard(record, job_id),
                update,
            ]
        )
        resources = dict(context.get("resources") or {})
        if partition is not None:
            resources["partition"] = partition
        operation = {
            **arguments,
            "action": "adjust_own_job_queue",
            "operation": "adjust_queue",
            "target": target,
            "engine": engine,
            "remote_paths": list(dict.fromkeys((workdir, scheduler_workdir))),
            "task_path": workdir,
            "resources": resources,
            "job_id": job_id,
            "run_id": "adjust_queue." + uuid.uuid4().hex,
        }
        directory, _ = task_directory(arguments)
        if (directory / f"adjust_queue-{job_id}.reservation").exists():
            return self._pending_action(job_id)
        run_id = operation["run_id"]
        allocation = self.action_allocation(record, job_id)
        with project_authorization_scope(arguments.get("project_root")):
            reservation = _reserve_action(
                arguments, job_id, "adjust_queue", run_id, settings=settings, allocation=allocation,
            )
            if reservation is None:
                return self._pending_action(job_id)
            try:
                current = latest_task(arguments) or {}
                history = current.get("operation_results") or {}
                previous = history.get("adjust_queue") or {}
                repaired = history.get(f"adjust_queue:{job_id}") or {}
                if (
                    repaired.get("run_id") == previous.get("run_id") or not previous
                ) and repaired.get("settings_confirmed") is True:
                    previous = repaired
                if _calculation_id(current) != _calculation_id(record) or any(
                    current.get(key) != record.get(key) for key in ("scheduler_identity", "historical_job")
                ) or current.get("scheduler_terminal_confirmed"):
                    started = self.blocked("task_context_changed_during_operation")
                elif (
                    previous.get("job_id") == job_id and previous.get("settings") == settings
                    and (
                        not (record.get("scheduler_identity") or {}).get("requeue_verified")
                        or previous.get("allocation") == allocation
                    )
                    and (previous.get("settings_confirmed") is True or (
                        previous.get("scheduler_accepted") is True
                        and (previous.get("execution_record") or {}).get("status") == "ok"
                    ))
                ):
                    _release_action(reservation, job_id, "adjust_queue", run_id)
                    return {
                        **result, "status": "queue_update_accepted", "run_id": previous.get("run_id"),
                        "scheduler_request_sent": False, "scheduler_accepted": previous.get("scheduler_accepted"),
                        "settings_confirmed": previous.get("settings_confirmed"),
                        "scheduler_terminal_confirmed": False, "side_effects_executed": False,
                        "persistence_status": "saved", "reused": True,
                    }
                else:
                    started = record_project_execution({**operation, "event": "started"})
            except Exception as exc:
                started = {**self.blocked("scheduler_action_start_not_saved"), "recording_error": type(exc).__name__}
            if started.get("status") != "ok":
                _release_action(reservation, job_id, "adjust_queue", run_id)
                return {**started, "scheduler_request_sent": False}
            if not _arm_action(reservation, job_id, "adjust_queue", run_id):
                return self._pending_action(job_id)
            execution = self._scheduler_request(
                target=target,
                remote_command="bash -lc " + quote_linux(command),
                timeout_seconds=30,
                tool_id="scontrol",
                side_effect_level="P5_remote_scheduler_write",
                expected_outputs=[],
            )
            updated = execution.get("status") == "completed"
            rejection = _scheduler_guard_rejection(execution)
            identity_rejected = rejection == "JOB_NOT_PENDING_OR_IDENTITY_MISMATCH"
            owner_rejected = rejection == "HISTORICAL_JOB_OWNER_MISMATCH"
            allocation_rejected = rejection == "SCHEDULER_ALLOCATION_UNCONFIRMED"
            unsent = not updated and (identity_rejected or owner_rejected or allocation_rejected)
            result = {
                **result,
                "status": "queue_update_accepted" if updated else "blocked" if unsent else "queue_update_unconfirmed",
                "execution": execution,
                "run_id": run_id,
                **({"allocation": allocation} if allocation else {}),
                "side_effects_executed": True if updated else False if unsent else None,
                "scheduler_request_sent": True if updated else False if unsent else None,
                "scheduler_accepted": True if updated else False if unsent else None,
                "scheduler_terminal_confirmed": False,
            }
            if unsent and allocation_rejected:
                result.update(blockers=["scheduler_allocation_unconfirmed"], next_action="reconcile")
            elif unsent:
                result["blockers"] = ["historical_job_owner_mismatch" if owner_rejected else "job_not_pending_or_identity_mismatch"]
            _retain_action_receipt(reservation, result)
            execution_record = record_scheduler_outcome(record_project_execution,
                {
                    **operation,
                    "project_lease_path": (started.get("authorization") or {}).get("lease_path"),
                    "lease_id": started.get("lease_id"),
                    "event": "completed" if updated else "failed",
                    "status": result["status"],
                    "result_summary": f"{result['status']} {json.dumps(settings, sort_keys=True)}",
                }
            )
        result["execution_record"] = execution_record
        _record_outcome(arguments, "adjust_queue", record, result)
        if (updated or unsent) and result["persistence_status"] == "saved":
            _release_action(reservation, job_id, "adjust_queue", run_id)
        return result

    def recover(self, arguments: dict[str, Any]) -> Any:
        source, record = hydrate_task(arguments)
        if not record:
            return self.blocked("task_record_missing")
        if source.get("backend") == "local" and (
            record.get("local_run_id") or record.get("submission_uncertain")
        ) and record.get("local_terminal_confirmed") is not True:
            return {**self.blocked("local_run_terminal_confirmation_required"), "next_action": "reconcile"}
        if "incar_overrides" in arguments and (
            arguments.get("recovery_mode") != "final_geometry" or source.get("engine") != "vasp"
        ):
            return self.blocked("incar_overrides_require_vasp_final_geometry")
        if "selective_dynamics_policy" in arguments and (
            arguments.get("recovery_mode") != "final_geometry" or source.get("engine") != "vasp"
            or "incar_overrides" not in arguments
        ):
            return self.blocked("vaspkit_recovery_requires_vasp_final_geometry_and_relaxation_overrides")
        from chem_compute_ops.project_layout import recovery_paths

        paths = recovery_paths(source, arguments)
        arguments = {**arguments, "new_remote_workdir": paths.get("remote_workdir"),
                     "_recovery_workdir": paths["workdir"]}
        # Remote adapters merge both mappings. Script approval and scheduler
        # dependencies belong to the previous submission, not its inputs.
        for key in ("reviewed_slurm_script", "reviewed_slurm_script_sha256", "scheduler_dependency"):
            source.pop(key, None)
            arguments.pop(key, None)
        if arguments.get("recovery_mode", "original") != "original":
            result = task_integrations().recover_geometry(arguments, source, record, self.executor)
            if (arguments.get("execute") is not True and source.get("engine") == "vasp"
                    and result.get("status") == "planned"):
                result["recovery_children"] = _store.recovery_children(arguments, record)
            return result
        new_id = str(arguments.get("new_task_id") or "")
        if new_id == record["task_id"]:
            return self.blocked("new_task_identity_required")
        # Validate task id and project before creating anything.
        _, project = task_directory({**source, "task_id": new_id})
        destination = Path(paths["workdir"])
        remote = str(arguments.get("new_remote_workdir") or "")
        old_remote = str(source.get("remote_workdir") or "")
        root = str(source.get("remote_root") or "")
        if source.get("backend", "remote") == "remote" and (
            not remote.startswith(root.rstrip("/") + "/")
            or not root.startswith("/")
            or ".." in Path(remote).parts
            or remote == old_remote
        ):
            return self.blocked("new_remote_workdir_in_project_required")
        plan = record.get("preparation_plan") or {}
        original = Path(
            plan.get("local_bundle_dir") or source.get("workdir") or project / record["task_id"]
        ).resolve()
        if not original.is_relative_to(project):
            return self.blocked("recovery_source_outside_project")
        names = list(record.get("input_identity") or {})
        # A legacy receipt can omit the final image even if the directory is
        # still present. Only use the parent's recorded band, not nearby files.
        band = (record.get("context") or {}).get("neb_path")
        if isinstance(band, dict) and band.get("contract_version") == "chem_compute_vasp.neb_candidate_path.v1":
            request = band.get("request")
            count = request.get("intermediate_image_count") if isinstance(request, dict) else None
            if type(count) is int and 1 <= count <= 99:
                sealed = _safe_input_identity(record)
                for index in range(count + 2):
                    image_name = f"{index:02d}/POSCAR"
                    if image_name not in sealed:
                        return self.blocked("recovery_input_identity_missing:" + image_name)
        inputs: list[tuple[str, bytes]] = []
        remote_potential = None
        for name in names:
            if Path(name).name != name:
                # The sealed NEB inputs include NN/POSCAR. A top-level-only
                # retry would silently discard both endpoints and all images.
                if not _store._valid_input_name(name):
                    continue
                assert_no_reparse_path(project, original / name)
                assert_no_reparse_path(project, destination / name)
            path = _store.bundle_input_path(original, name, plan.get("selected_structure"))
            if path.is_symlink():
                return self.blocked("recovery_input_symlink_forbidden")
            snapshot = record["input_identity"][name].get("snapshot_path")
            remote_only_candidate = (
                name == "POTCAR" and source.get("engine") == "vasp"
                and source.get("backend") == "remote"
            )
            allowed_root = original
            if not path.exists() and snapshot:
                evidence = Path(configured_authorization_context(source)["evidence_root"])
                # Retain valid, durable snapshots. A remote-only POTCAR may
                # instead have an obsolete path outside the evidence tree.
                if not remote_only_candidate or Path(snapshot).is_relative_to(evidence):
                    allowed_root = evidence
                    path = Path(snapshot)
            if remote_only_candidate and not path.exists() and not path.is_symlink():
                # Older submissions recorded a disposable validation path even
                # for remote-only potentials. Bind to the actual parent run and
                # let staging verify its digest before creating the child.
                remote_potential = _safe_input_identity(record).get(name)
                if not remote_potential or remote_potential["bytes"] == 0:
                    return self.blocked("recovery_input_identity_changed")
                if (
                    not old_remote.startswith(root.rstrip("/") + "/")
                    or ".." in Path(old_remote).parts
                    or root != record["context"].get("remote_root")
                    or old_remote != record["context"].get("remote_workdir")
                ):
                    return self.blocked("recovery_source_outside_project")
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(allowed_root):
                return self.blocked("recovery_input_symlink_forbidden")
            if path.is_file():
                if (
                    path.stat().st_size > 128_000_000
                    or sum(len(data) for _, data in inputs) + path.stat().st_size > 256_000_000
                ):
                    return self.blocked("recovery_input_copy_budget_exceeded")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != record["input_identity"][name]["sha256"]:
                    return self.blocked("recovery_input_identity_changed")
                inputs.append((name, data))
            else:
                return self.blocked("recovery_original_input_missing:" + name)
        if not inputs:
            return self.blocked("recovery_original_inputs_missing")
        next_args = {
            **{
                key: source[key]
                for key in CONTEXT_FIELDS
                if key in source and key not in {"scheduler_workdir", "array_task_index",
                    "source_directory", "input_path", "input_paths", "local_bundle_dir"}
            },
            "project_root": str(project),
            "task_id": new_id,
            "workdir": str(destination),
            "local_bundle_dir": str(destination),
            "remote_workdir": remote,
            "logical_task_id": source.get("logical_task_id") or record["task_id"],
            "input_paths": [str(destination / name) for name, _ in inputs],
        }
        selected = Path(str(source.get("input_file") or "POSCAR")).name
        native_recovery = str(plan.get("engine_adapter_version") or "").startswith("chem.compute.")
        if selected in dict(inputs):
            next_args["input_file"] = selected
            if source.get("engine") != "vasp" or native_recovery:
                next_args["input_path"] = str(destination / selected)
        if source.get("engine") == "vasp" and native_recovery:
            next_args["source_directory"] = str(destination)
        for key in ("tpr_path", "manifest_path"):
            if source.get(key):
                next_args[key] = str(destination / Path(source[key]).name)
        recovered_identity = {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                              for name, data in inputs}
        if remote_potential:
            if (destination / "POTCAR").is_symlink() or (destination / "POTCAR").exists():
                return self.blocked("recovery_destination_content_mismatch")
            next_args["remote_input_sources"] = {"POTCAR": old_remote.rstrip("/") + "/POTCAR"}
            next_args["expected_remote_hashes"] = {"POTCAR": remote_potential["sha256"]}
            recovered_identity["POTCAR"] = remote_potential
        existing_child = latest_task(next_args)
        if existing_child:
            lineage = existing_child.get("lineage") or {}
            context = existing_child.get("context") or {}
            if (lineage.get("parent_calculation_id") != _calculation_id(record)
                or lineage.get("parent_task_id") != record["task_id"]
                or lineage.get("recovery_mode", "original") != "original"
                or context.get("workdir") != str(destination) or context.get("remote_workdir") != remote
                or _safe_input_identity(existing_child) != recovered_identity):
                return self.blocked("recovery_child_task_already_exists")
            if any((destination / name).is_symlink() or not (destination / name).is_file()
                   or (destination / name).read_bytes() != data for name, data in inputs):
                return self.blocked("recovery_destination_content_mismatch")
            # An identical retry returns the existing child without appending
            # an event or reverting a child that has since advanced.
            return {"status": "inputs_recovered", "task_id": new_id, "workdir": str(destination),
                    "remote_workdir": remote, "recovery_reused": True, "submission_performed": False,
                    **task_record_receipt(task_record_ref(existing_child))}
        if arguments.get("execute") is not True:
            return {
                "status": "planned",
                "new_workdir": str(destination),
                "new_remote_workdir": remote,
                "input_files": [name for name, _ in inputs],
                **({"remote_input_sources": next_args["remote_input_sources"]} if remote_potential else {}),
                "submission_performed": False,
            }
        destination.mkdir(parents=True, exist_ok=True)
        for name, data in inputs:
            path = destination / name
            if path.exists():
                if path.is_symlink() or path.read_bytes() != data:
                    return self.blocked("recovery_destination_content_mismatch")
            elif path.parent != destination and os.name == "posix":
                # Pin both the child bundle and each image directory so that
                # a replaced image directory cannot redirect publication.
                with PinnedOutputDirectory(destination) as bundle:
                    with suppress(FileExistsError):
                        os.mkdir(path.parent.name, dir_fd=bundle.fd)
                    bundle.verify()
                    with PinnedOutputDirectory(path.parent) as image:
                        publish_new_bytes(Path(path.name), data, parent_fd=image.fd,
                                          on_staged=lambda *_: image.verify())
                        image.verify()
                    bundle.verify()
            else:
                write_new_bytes(path, data)
        receipt = save_task_event(
            next_args, action="recover_inputs", result={
                "status": "inputs_recovered", "job_ids": [],
                "input_identity": recovered_identity,
                "lineage": {"parent_task_id": record["task_id"],
                            **({"parent_task_record_ref": task_record_ref(record)}
                               if record.get("project_root_sha256") and record.get("event_id") else {}),
                            "parent_calculation_id": _calculation_id(record),
                            "parent_input_revision": record.get("input_revision"),
                            "recovery_mode": "original", "parent_input_identity": record["input_identity"],
                            "reason": arguments.get("input_revision_reason") or "original_inputs"},
            }, expected_record={},
        )
        return {
            "status": "inputs_recovered",
            "task_id": new_id,
            "workdir": str(destination),
            "remote_workdir": remote,
            **task_record_receipt(receipt),
            **({"remote_input_sources": next_args["remote_input_sources"]} if remote_potential else {}),
            "submission_performed": False,
            "message": "已在新目录恢复原始输入。提交时仍会重新检查许可、资源和远端输入。",
        }

    def rebuild_projection(self, arguments: dict[str, Any]) -> Any:
        project_root = arguments.get("project_root")
        if not isinstance(project_root, str) or not project_root.strip():
            return self.blocked("project_root_required")
        records = read_task_authority_scope(arguments, limit=int(arguments.get("limit", 1000)))
        from chem_compute_ops.workbench_projection import (
            rebuild_project_projection_from_authority,
        )

        path = rebuild_project_projection_from_authority(
            project_root=project_root,
            authority_records=records,
            title=str(arguments.get("title") or "科研工作区"),
        )
        from chem_compute_ops.project_layout import update_overview

        update_overview(arguments)
        return {
            "status": "ok",
            "projection_path": str(path),
            "authority_record_count": len(records),
            "authoritative_state": True,
            "projection_is_derived": True,
        }


def project_task_actions(executor: Any) -> Any:
    actions = _ProjectTaskActions(executor)
    return {
        "tasks": guarded(actions.listing),
        "rebuild_projection": guarded(actions.rebuild_projection),
        "reconcile": guarded(actions.reconcile),
        "cancel": guarded(actions.cancel),
        "adjust_queue": guarded(actions.adjust_queue),
        "recover": guarded(actions.recover),
    }

