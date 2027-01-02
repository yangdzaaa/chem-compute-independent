"""Ordinary project application service; independent of MCP and Codex.

Task transitions, reservations, event history and layout are the existing project
project implementation. Host adapters supply engine ports at composition time.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from chem_compute_core.execution_mode import execution_mode_scope, normalize_execution_mode
from chem_compute_core.project_ports import ProjectEnginePort
from chem_compute_core.runtime_support import JsonDict, run_remote_process

from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.output_identity import safe_file_identity
from chem_compute_ops.project_authorization import (
    configured_authorization_context,
    project_authorization_scope,
    resolve_project_root,
)
from chem_compute_ops.project_task_store import (
    TaskIntegrations,
    _task_authority_key,
    _task_authority_store,
    aimd_task_binding,
    hydrate_task,
    latest_task,
    project_task_call,
    read_task_authority_scope,
    read_task_record,
    scheduler_identity_rejection,
    selected_latest_tasks,
    submission_reserved,
    task_integrations,
    task_integrations_scope,
    task_recovery_card,
)
from chem_compute_ops.project_task_store import (
    task_directory as task_directory_for_event,
)
from chem_compute_ops.task_record_storage import (
    EVENT_SCHEMA,
    apply_record_changes,
    collection_selection,
    incomplete_collection_names,
    observation_failed,
    scheduler_member_fields,
    task_record_ref,
)


class ProjectApplication:
    """Execute project actions against the authority used by existing MCP tasks.

    ``configuration`` contains only the already selected backend/profile and
    authorization context. ``engines`` are ordinary production adapters, never
    MCP clients. ``actions`` is an optional adapter seam for host composition.
    """

    def __init__(
        self,
        project_root: str | Path,
        *,
        configuration: Mapping[str, Any] | None = None,
        engines: Mapping[str, ProjectEnginePort] | None = None,
        actions: Mapping[str, Callable[[JsonDict], JsonDict]] | None = None,
        executor: Callable[..., JsonDict] = run_remote_process,
    ) -> None:
        self.project_root = resolve_project_root(str(Path(project_root).expanduser().resolve()))
        self.configuration = dict(configuration or {})
        self.configuration["project_root"] = str(self.project_root)
        self.engines = dict(engines or {})
        self.actions = dict(actions or {})
        self.executor = executor
        # Establish the exact existing path once; file revisions and HTTP
        # operation handles receive this same backend rather than another DB.
        self.authority_context = configured_authorization_context(self.configuration)
        self.durable_store = _task_authority_store(self.configuration)
        from chem_compute_ops.project_identity import bind_project_directory

        self.directory_identity = bind_project_directory(self.project_root, self.durable_store)

    def call(self, action: str, arguments: JsonDict | None = None) -> JsonDict:
        from chem_compute_ops.project_identity import assert_project_directory

        assert_project_directory(self.project_root, self.directory_identity)
        action = str(action).removeprefix("chem_compute_project_")
        supplied = dict(arguments or {})
        if supplied.get("project_root") and (
            Path(supplied["project_root"]).expanduser().resolve() != self.project_root
        ):
            return {"status": "blocked", "blockers": ["project_identity_mismatch"]}
        request = {**self.configuration, **supplied, "project_root": str(self.project_root)}
        if action in {"prepare", "check"} and request.get("input_file") and not request.get("input_path"):
            request["input_path"] = request["input_file"]
        mode = normalize_execution_mode(request.get("execution_mode"))
        if mode.value == "controlled" and action not in {"tasks", "history", "rebuild_projection"}:
            return {"status": "blocked", "blockers": ["native_project_workbench_requires_assist_or_reproducible"],
                    "execution_mode": mode.value, "execution_allowed": False,
                    "side_effects_executed": False}
        with (
            project_authorization_scope(str(self.project_root)),
            task_integrations_scope(TaskIntegrations(
                recover_geometry=self.recover_geometry,
                monitor_engine=task_integrations().monitor_engine,
            )),
            execution_mode_scope(mode),
        ):
            if action == "history":
                request["view"] = "history"
                action = "tasks"
            if action == "monitor" and "task_ids" in request:
                return self._monitor_batch(request)
            if action == "tasks" and (
                request.get("view") == "results" or "fields" in request or request.get("record_ref")
            ):
                # These are already projected by the task authority. Enriching
                # by task ID can splice a later job's logs and cancel action
                # into an older event, or undo the caller's field selection.
                return self._task_action(action, request)
            if action == "tasks" and request.get("view") in {None, "summary"} and not request.get("task_id"):
                # The page already contains each record. Enrich that page once
                # instead of loading every task again after reducing it to cards.
                request["view"] = "full"
            if action in {"tasks", "reconcile", "cancel", "recover", "rebuild_projection"}:
                return self._enrich_listing(self._task_action(action, request)) if action == "tasks" else self._task_action(action, request)
            if action not in {"check", "prepare", "submit", "status", "monitor", "logs", "collect", "analyze"}:
                return {"status": "blocked", "blockers": ["project_action_not_supported"]}
            tracked_action = "prepare" if action == "check" else "status" if action == "logs" else action
            if action in {"status", "monitor"}:
                request.setdefault("execute", True)
            if action == "monitor" and (request.get("aimd_run_id") or "openmm_seeds" in request):
                request.setdefault("engine", "md")
                request.setdefault("backend", "local")
            if action == "check":
                request["check_only"] = True
            if action == "logs":
                request["include_logs"] = True
                request.setdefault("execute", True)

            def invoke(values: Any) -> Any:
                return self.execute_action(tracked_action, values)

            invoke.__name__ = "project_application_" + tracked_action
            lock = nullcontext()
            if action == "monitor" and (run_id := request.get("aimd_run_id")) is not None:
                if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
                    return {"status": "blocked", "blockers": ["aimd_run_id_invalid"]}
                # Use the project's existing evidence directory. Hold this lock
                # through task persistence so simultaneous aliases cannot bind.
                lock_path = Path(self.authority_context["evidence_root"]) / (
                    "aimd-binding-" + uuid.uuid5(uuid.NAMESPACE_URL, str(self.project_root) + "/" + run_id).hex
                )
                if request["execute"]:
                    lock = project_file_lock(lock_path)
            elif action == "monitor" and request.get("openmm_seeds") and request["execute"]:
                lock_path = Path(self.authority_context["evidence_root"]) / (
                    "openmm-binding-" + uuid.uuid5(uuid.NAMESPACE_URL, str(request.get("task_id"))).hex
                )
                lock = project_file_lock(lock_path)
            with lock:
                return cast(JsonDict, project_task_call(invoke, action_name=tracked_action)(request))

    def _monitor_batch(self, arguments: JsonDict) -> JsonDict:
        ids = arguments["task_ids"]
        if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or any(
            not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", task)
            for task in ids
        ) or len(set(ids)) != len(ids) or any(
            key in arguments for key in ("task_id", "aimd_run_id", "aimd_attempt", "openmm_seeds")
        ):
            return {"status": "blocked", "blockers": ["monitor_task_selection_invalid"]}
        live = arguments.get("execute") is True
        rows = []
        for task, record in zip(ids, selected_latest_tasks(arguments), strict=True):
            # A live read must not inherit an old receipt, recovery action or
            # task reference when this particular row cannot be refreshed.
            saved = {} if live else record or {}
            observation = saved.get("last_observation") or {}
            attempt = saved.get("last_observation_attempt")
            monitor = observation.get("monitor")
            context = (record or {}).get("context") or {}
            # Older records have no retention flag. Equal timestamps alone
            # cannot establish that a failed read refreshed the observation.
            stale = bool(attempt and attempt.get("status") in {"blocked", "unknown", "error"} and (
                attempt.get("retained_previous") or attempt.get("status") != observation.get("status")
                or attempt.get("observed_at") != observation.get("observed_at")
                or observation_failed("monitor", observation)
            ))
            row = {
                "task_id": task, "engine": context.get("engine"), "backend": context.get("backend"),
                "target": context.get("target"), "job_ids": (record or {}).get("job_ids", []),
                "status": "missing" if record is None else "saved" if monitor else "unobserved",
                "monitor": monitor, "last_attempt": attempt,
                "monitor_snapshot": observation.get("monitor_snapshot"),
                "recovery": None if stale else observation.get("recovery"),
                "receipt_sha256": observation.get("receipt_sha256"),
                "observed_at": observation.get("observed_at"),
                "stale": live or stale,
                "next_action": ("monitor" if attempt and attempt.get("status") in {"blocked", "unknown", "error"}
                                else observation.get("next_action")),
                "task_record_ref": task_record_ref(saved, current=True) if saved else None,
            }
            if live and record:
                if context.get("engine") == "vasp":
                    row.update(status="blocked", blockers=["project_monitor_non_vasp_only"],
                               recovery=None, next_action="status")
                elif context.get("backend") != "local":
                    row.update(status="blocked", blockers=["monitor_batch_live_requires_local_task"], recovery=None)
                else:
                    try:
                        result = self.call("monitor", {
                            "task_id": task, "execute": True,
                            "execution_mode": arguments.get("execution_mode", "assist"),
                            "include_progress": arguments.get("include_progress", True),
                            "include_logs": False,
                        })
                    except (ValueError, OSError) as exc:
                        result = {"status": "error", "blockers": [str(exc) or "monitor_failed"],
                                  "next_action": "monitor"}
                    row.update({key: result[key] for key in (
                        "status", "monitor", "monitor_snapshot", "recovery", "receipt_sha256", "next_action",
                        "task_record_ref", "blockers", "recording_error", "observed_at", "persistence_status",
                    ) if key in result})
                    row.update(source="live", stale=bool(
                        not result.get("monitor") or observation_failed("monitor", result)
                        or result.get("recording_error")
                        or result.get("persistence_status") == "failed"
                    ))
                    if row["stale"]:
                        row.update(recovery=None, receipt_sha256=None, task_record_ref=None)
                        if row["next_action"] not in {"reconcile", "status"}:
                            row["next_action"] = "monitor"
            rows.append(row)
        incomplete = {"missing", "blocked", "unknown", "uncertain", "unobserved", "error",
                      "output_unverified", "evidence_changed"}
        return {"status": "partial" if any(row["status"] in incomplete or row["stale"] or row.get("blockers")
                                           for row in rows) else "ok",
                "source": "live_local_observation" if live else "recorded_monitor_snapshot", "tasks": rows}

    def execute_action(self, action: str, arguments: JsonDict) -> JsonDict:
        """Shared use case for hosts already inside the existing task wrapper.

        HTTP uses ``call``. The legacy MCP facade already owns the same
        project_task_call wrapper and delegates here without recording twice.
        """
        mode = normalize_execution_mode(arguments.get("execution_mode"))
        if mode.value == "controlled":
            outcome = {"status": "blocked", "blockers": ["native_project_workbench_requires_assist_or_reproducible"]}
        elif action == "monitor":
            outcome = self._monitor_action(arguments)
        elif action == "collect" and arguments.get("aimd_run_id"):
            outcome = self._collect_aimd_outputs(arguments)
        else:
            outcome = self._engine_action(action, arguments)
        selected = arguments.get("artifact_names")
        if (action == "collect" and isinstance(selected, list) and selected and outcome.get("output_identity")
                and outcome.get("output_origin") == "collected"):
            outcome = {**outcome, "selected_artifacts": selected}
        return {"contract_version": "chem.mcp.project-facade.v1", "action": action,
            "project_root": str(self.project_root), "task_id": arguments.get("task_id"),
            "engine": arguments.get("engine", ""), "backend": arguments.get("backend"),
            "source_mode": ("preview" if arguments.get("execute") is not True or arguments.get("dry_run") is True
                            else "real.local" if arguments.get("backend") == "local" else "real.remote"),
            "execution_mode": mode.value, "run_id": str(arguments.get("run_id") or "project." + uuid.uuid4().hex),
            "execution_allowed": not bool(outcome.get("blockers")),
            "execute_requested": arguments.get("execute") is True,
            "execution_performed": bool(outcome.get("prepare_executed") or outcome.get("submit_executed")
                or outcome.get("collect_executed") or outcome.get("output_parsed")),
            "can_promote_to_success": False, "scientific_warnings": outcome.get("warnings") or [],
            "observed_at": datetime.now(UTC).isoformat(), **outcome}

    def _collect_aimd_outputs(self, arguments: JsonDict) -> JsonDict:
        """Bind selected files from the verified native attempt to the project task."""
        record = latest_task(arguments) or {}
        context = record.get("context") or {}
        run_id = arguments["aimd_run_id"]
        attempt = arguments.get("aimd_attempt", 1)
        if (
            arguments.get("backend") != "local"
            or context.get("engine") != "md"
            or context.get("aimd_run_id") != run_id
            or context.get("aimd_attempt", 1) != attempt
        ):
            return {"status": "blocked", "blockers": ["aimd_task_binding_conflict"]}
        if arguments.get("local_dir") or arguments.get("target") or arguments.get("collect_arguments"):
            return {"status": "blocked", "blockers": ["aimd_collection_uses_native_output_paths"]}
        names = arguments.get("artifact_names")
        if (
            not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name)
                   or name in {".", ".."} for name in names)
            or len(set(names)) != len(names)
        ):
            return {"status": "blocked", "blockers": ["aimd_collection_requires_unique_output_names"]}
        if arguments.get("execute") is not True or arguments.get("dry_run") is True:
            return {"status": "planned", "artifact_names": names, "collect_executed": False}
        observed = self._monitor_action(arguments)
        if observed.get("_skip_monitor_record") or (observed.get("monitor") or {}).get(
            "collection", {}
        ).get("status") != "verified_local_outputs":
            damaged = observed.get("state") == "evidence_changed"
            return {
                "status": "blocked", "blockers": observed.get("blockers") or ["aimd_outputs_not_verified"],
                "next_action": "monitor",
                **({
                    "output_identity": {}, "output_origin": None,
                    "monitor": observed["monitor"], "monitor_snapshot": observed["monitor_snapshot"],
                    "observed_at": observed["observed_at"], "input_sha256": observed["input_sha256"],
                } if damaged else {}),
            }
        artifacts = observed["output_artifacts"]
        identity = safe_file_identity({name: artifacts.get(name) for name in names})
        if len(identity) != len(names):
            return {"status": "blocked", "blockers": ["aimd_output_name_not_in_receipt"]}
        return {
            "status": "ok",
            "collect_executed": True,
            "artifacts": [
                {"name": name, "local_path": artifacts[name]["path"], **identity[name]} for name in names
            ],
            "output_identity": identity,
            "output_origin": "collected",
            "receipt_sha256": observed["receipt_sha256"],
            "ingest_segment": observed["ingest_segment"],
            "next_action": "analyze",
        }

    @staticmethod
    def _latest_valid_step(progress: Any) -> JsonDict | None:
        """Expose one engine-neutral progress coordinate without guessing units."""
        if not isinstance(progress, dict):
            return None
        for key in (
            "latest_valid_step", "last_step", "step", "ionic_step", "electronic_step",
            "scf_energy_count", "geometry_steps", "scan_points", "frame", "iteration",
        ):
            value = progress.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and value >= 0:
                return {"name": key, "value": value, "unit": "step"}
            if isinstance(value, list) and value:
                return {"name": key, "value": len(value), "unit": "items"}
        for key in ("parsed", "details", "result", "analysis_result"):
            nested = ProjectApplication._latest_valid_step(progress.get(key))
            if nested:
                return nested
        return None

    @staticmethod
    def _convergence_summary(progress: Any) -> JsonDict:
        """Summarize explicit parser markers and keep unknown separate."""
        if not isinstance(progress, dict):
            return {"status": "unknown", "evidence": []}
        evidence: list[dict[str, Any]] = []
        for key in ("converged", "optimization_converged", "irc_converged"):
            value = progress.get(key)
            if isinstance(value, bool):
                evidence.append({"name": key, "value": value})
        nested = progress.get("parsed")
        if isinstance(nested, dict):
            evidence.extend(ProjectApplication._convergence_summary(nested)["evidence"])
        if any(item["value"] is False for item in evidence):
            state = "not_converged"
        elif any(item["value"] is True for item in evidence):
            state = "converged"
        else:
            state = "unknown"
        return {"status": state, "evidence": evidence[:16]}

    def _monitor_action(self, arguments: JsonDict) -> JsonDict:
        """Observe once and return lifecycle, scientific and recovery next steps."""
        record = latest_task(arguments) or {}
        context = record.get("context") or {}
        engine = str(context.get("engine") or arguments.get("engine") or "").lower()
        if engine == "vasp":
            return {"status": "blocked", "blockers": ["project_monitor_non_vasp_only"],
                    "next_action": "status", "retry_permitted": False, "_skip_monitor_record": True}
        aimd_run_id = arguments.get("aimd_run_id") if engine == "md" else None
        if arguments.get("aimd_run_id") and not aimd_run_id:
            return {"status": "blocked", "blockers": ["aimd_task_binding_conflict"],
                    "_skip_monitor_record": True}
        if aimd_run_id and arguments.get("execute") is not True:
            return {"status": "planned", "next_action": "monitor"}
        if "openmm_seeds" in arguments and arguments.get("execute") is not True:
            return self._monitor_openmm(arguments, record)
        if aimd_run_id and (arguments.get("backend") not in {None, "local"} or (
            record and (context.get("aimd_run_id") != aimd_run_id or record.get("job_ids")
                        or record.get("local_run_id") or record.get("submission_uncertain"))
        )):
            return {"status": "blocked", "blockers": ["aimd_task_binding_conflict"],
                    "_skip_monitor_record": True}
        if aimd_run_id and arguments.get("aimd_attempt", 1) < context.get("aimd_attempt", 1):
            return {"status": "blocked", "blockers": ["aimd_newer_attempt_already_recorded"],
                    "next_action": "monitor", "_skip_monitor_record": True}
        if aimd_run_id and not record and (bound_task := aimd_task_binding(arguments)):
            return {"status": "blocked", "blockers": ["aimd_run_id_bound_to_other_task"],
                    "next_action": "use_bound_task", "retry_permitted": False,
                    "bound_task_id": bound_task, "_skip_monitor_record": True}
        if "openmm_seeds" in arguments and aimd_run_id:
            return {"status": "blocked", "blockers": ["project_monitor_multiple_native_bindings"],
                    "_skip_monitor_record": True}
        if aimd_run_id:
            observed = self._normalize_aimd_observation(
                task_integrations().monitor_engine({**arguments, "engine": "md"})
            )
            if observed.get("run_id", aimd_run_id) != aimd_run_id or observed.get(
                "attempt", arguments.get("aimd_attempt", 1)
            ) != arguments.get("aimd_attempt", 1):
                return {"status": "blocked", "blockers": ["aimd_receipt_identity_mismatch"],
                        "_skip_monitor_record": True}
            previous = (record.get("last_observation") or {}).get("input_sha256")
            if previous and observed.get("input_sha256") and previous != observed["input_sha256"]:
                return {"status": "blocked", "blockers": ["aimd_input_identity_changed"],
                        "_skip_monitor_record": True}
            if not re.fullmatch(r"[0-9a-f]{64}", str(observed.get("input_sha256") or "")):
                observed["_skip_monitor_record"] = True
        elif "openmm_seeds" in arguments:
            observed = self._monitor_openmm(arguments, record)
        elif engine == "md" and str(context.get("backend") or arguments.get("backend") or "") == "local":
            observed = self._local_md_record_observation(record)
            if observed is None:
                observed = self._engine_action("status", arguments)
        else:
            observed = self._engine_action("status", arguments)
        raw_status = str(observed.get("status") or "unknown")
        local_status = str(observed.get("local_process_status") or "")
        scheduler_states = observed.get("scheduler_states") or []
        terminal = observed.get("local_terminal_confirmed") is True or observed.get(
            "scheduler_terminal_confirmed"
        ) is True
        if terminal or (observed.get("monitor_snapshot") or {}).get("source") == "openmm_native_checkpoints":
            lifecycle = raw_status
        elif observed.get("submission_uncertain") or observed.get("blockers"):
            lifecycle = "uncertain" if observed.get("submission_uncertain") else "blocked"
        elif local_status in {"starting", "running"} or raw_status == "running":
            lifecycle = "running"
        elif scheduler_states and all(str(state) in {"PENDING", "CONFIGURING"} for state in scheduler_states):
            lifecycle = "pending"
        else:
            lifecycle = raw_status
        invalidated_outputs = bool(aimd_run_id and (
            lifecycle == "evidence_changed"
            or arguments.get("aimd_attempt", 1) > context.get("aimd_attempt", 1)
        ))
        collected = bool(not invalidated_outputs and record.get("output_identity") and record.get("output_origin"))
        collection = "collected" if collected else "ready" if terminal and lifecycle == "completed" else "not_ready"
        incomplete = incomplete_collection_names(record) if not invalidated_outputs else set()
        if incomplete and (collected or collection == "ready"):
            collection = "partial" if collected else "interrupted"
        progress = observed.get("progress")
        convergence = self._convergence_summary(progress)
        failure = {
            "status": "present" if observed.get("blockers") else "none",
            "blockers": list(observed.get("blockers") or []),
        }
        if isinstance(progress, dict):
            parsed = progress.get("parsed") if isinstance(progress.get("parsed"), dict) else progress
            markers = parsed.get("error_markers") or parsed.get("failure_class")
            if markers and markers != "none":
                failure["status"] = "present"
                failure["markers"] = markers
        if observed.get("submission_uncertain"):
            next_action = "reconcile"
        elif lifecycle in {"running", "pending", "submitted"}:
            next_action = "monitor"
        elif lifecycle == "completed" and collection in {"ready", "partial", "interrupted"}:
            next_action = "collect"
        elif lifecycle in {"failed", "cancelled", "timeout"}:
            next_action = "recover"
        elif collection == "collected":
            next_action = "analyze"
        else:
            next_action = "review"
        recovery = {
            "tool": "chem_compute_project_recover",
            "arguments": {"project_root": str(self.project_root), "task_id": arguments.get("task_id"),
                          "engine": context.get("engine") or arguments.get("engine"), "execute": False},
            "requires_explicit_new_task_id": True,
            "source_preserved": True,
        }
        if aimd_run_id:
            recovery = {
                "tool": "md_engine_aimd_run",
                "requires_new_run_id": True,
                "source_preserved": True,
            }
            checkpoint = observed.get("checkpoint")
            attempt = arguments.get("aimd_attempt", 1)
            if observed.get("ingest_segment") and lifecycle in {"completed", "stopped"}:
                collection = "verified_local_outputs"
                next_action = "analyze" if collected else "collect"
            elif (lifecycle == "failed" and observed.get("ingest_segment")
                  and (progress or {}).get("optimization_converged") is False
                  and self._latest_valid_step(progress)):
                # A failed optimization can have evaluated frames, but is not
                # eligible for normal collection or a converged geometry.
                collection = "partial_optimization"
                next_action = "review"
            elif lifecycle in {"uncertain", "unknown"}:
                next_action = "monitor"
            elif lifecycle in {"output_unverified", "evidence_changed"}:
                collection = lifecycle
            if observed.get("state") == "failed" and observed.get("receipt_sha256") and attempt < 3:
                recovery["retry"] = {"run_id": aimd_run_id, "attempt": attempt + 1,
                                     "previous_receipt_sha256": observed["receipt_sha256"],
                                     "expected_input_sha256": observed.get("input_sha256")}
                recovery["requires_new_run_id"] = False
            if (lifecycle in {"completed", "stopped"} and observed.get("task") == "md"
                    and observed.get("receipt_sha256") and checkpoint
                    and checkpoint.get("thermostat_state") != "unavailable"):
                recovery["continuation"] = {
                    "run_id": aimd_run_id,
                    "attempt": attempt,
                    "receipt_sha256": observed["receipt_sha256"],
                }
                recovery["required_fields"] = ["operation=prepare", "project_root", "protocol", "continuation"]
                if lifecycle == "stopped":
                    next_action = "prepare"
        elif (observed.get("monitor_snapshot") or {}).get("source") == "openmm_native_checkpoints":
            collection = "verified_local_outputs" if observed.get("output_available") else "not_ready"
            next_action = "monitor" if lifecycle == "unknown" else "review_checkpoint"
            recovery = {
                "tool": "md_engine_openmm_run",
                "output_dir": observed.get("output_dir"),
                "resume_seeds": [row["seed"] for row in observed["replicas"] if row["status"] == "partial"],
                "requires_original_inputs_and_protocol": True,
            }
        elif (observed.get("monitor_snapshot") or {}).get("source") == "persisted_local_md_receipt":
            next_action = "review_checkpoint"
            collection = "recorded_outputs" if observed.get("replicas") or observed.get("checkpoint") else "not_ready"
            recovery = {"checkpoint_status": "recorded_unverified",
                        "requires_engine_checkpoint_verification": True}
        return {
            **observed,
            **({"output_identity": {}, "output_origin": None} if invalidated_outputs else {}),
            "monitor": {
                "lifecycle": lifecycle,
                "scheduler": {"status": raw_status, "states": scheduler_states,
                               "terminal_confirmed": bool(observed.get("scheduler_terminal_confirmed"))},
                "process": {"status": local_status or None,
                             "terminal_confirmed": bool(observed.get("local_terminal_confirmed"))},
                "collection": {"status": collection, "output_identity_bound": collected,
                               **({"expected_count": len(incomplete)} if collection == "interrupted" else {})},
                "failure": failure,
                "convergence": convergence,
                "latest_valid_step": self._latest_valid_step(progress),
                "observed_at": observed.get("observed_at") or datetime.now(UTC).isoformat(),
            },
            "next_action": next_action,
            "recovery": recovery,
            "task_engine": context.get("engine") or arguments.get("engine"),
            "task_site": context.get("target") or arguments.get("target"),
        }

    def _monitor_openmm(self, arguments: JsonDict, record: JsonDict) -> JsonDict:
        context = record.get("context") or {}
        seeds = arguments["openmm_seeds"]
        task = arguments.get("task_id")
        if (
            not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", task)
            or not isinstance(seeds, list) or not 1 <= len(seeds) <= 8
            or any(type(seed) is not int or not 0 < seed < 2**31 for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            return {"status": "blocked", "blockers": ["openmm_monitor_selection_invalid"], "_skip_monitor_record": True}
        if (
            arguments.get("engine") != "md" or arguments.get("backend") != "local"
            or (record and (context.get("openmm_seeds") != seeds or record.get("job_ids")
                            or record.get("local_run_id") or record.get("submission_uncertain")))
        ):
            return {"status": "blocked", "blockers": ["openmm_task_binding_conflict"], "_skip_monitor_record": True}
        root = Path(self.authority_context["evidence_root"])
        if arguments.get("execute") is not True:
            return {"status": "planned", "output_dir": str(root / "openmm" / task), "_skip_monitor_record": True}
        previous = ((record.get("last_observation") or {}).get("monitor_snapshot") or {}).get("identities", {})
        return task_integrations().monitor_engine({
            **arguments, "_openmm_evidence_root": str(root), "_openmm_identities": previous,
        })

    @staticmethod
    def _normalize_aimd_observation(observed: Any) -> JsonDict:
        """Map the native CP2K/QE AIMD receipt onto the project monitor contract."""
        if not isinstance(observed, dict):
            return {"status": "blocked", "blockers": ["aimd_observation_invalid"]}
        state = str(observed.get("state") or "")
        raw_status = str(observed.get("status") or "unknown")
        if state == "evidence_changed":
            lifecycle = "evidence_changed"
        elif state == "output_unverified":
            lifecycle = "output_unverified"
        elif observed.get("blockers"):
            lifecycle = "blocked"
        elif state in {"exit_unconfirmed", "start_unconfirmed"}:
            lifecycle = "unknown"
        elif state == "stopped" and raw_status in {"partial", "ok"}:
            lifecycle = "stopped"
        elif raw_status == "ok" and state == "finished":
            lifecycle = "completed"
        elif raw_status == "failed" or state == "failed":
            lifecycle = "timeout" if observed.get("failure") == "timeout" else "failed"
        elif raw_status == "partial":
            lifecycle = "unknown"
        else:
            lifecycle = raw_status
        step = observed.get("last_reported_tail_step")
        if step is None:
            trajectory = observed.get("parsed_trajectory") or {}
            step = trajectory.get("last_native_step", trajectory.get("last_step"))
        progress = ({"latest_valid_step": step} if type(step) is int and step >= 0
                    and state != "evidence_changed" else {})
        if observed.get("parsed_trajectory") and state != "evidence_changed":
            progress["parsed_trajectory"] = observed["parsed_trajectory"]
        if (state == "failed" and observed.get("task") == "optimization"
                and ((observed.get("inspection") or {}).get("log") or {}).get("optimization_termination") == "step_limit"):
            progress["optimization_converged"] = False
        failure = observed.get("failure") or observed.get("diagnostic")
        result = {
            **observed,
            "status": lifecycle,
            "local_process_status": lifecycle,
            "local_terminal_confirmed": lifecycle in {"completed", "failed", "stopped", "timeout",
                                                     "output_unverified", "evidence_changed"},
            "progress": progress,
            "observed_at": observed.get("observed_at") or datetime.now(UTC).isoformat(),
            "monitor_snapshot": {
                "engine": observed.get("engine") or (observed.get("inspection") or {}).get("engine") or "md",
                "state": state or raw_status,
                "latest_valid_step": progress.get("latest_valid_step"),
                "convergence": ProjectApplication._convergence_summary(progress),
                "checkpoint": observed.get("checkpoint"),
            },
        }
        # Archive damage is today's observation. A nonzero exit in the
        # original receipt must not replace the current integrity blocker.
        if state == "evidence_changed":
            result["blockers"] = observed.get("blockers") or ["aimd_artifact_changed"]
            retention = observed.get("qe_retention")
            if observed.get("engine") == "qe" and isinstance(retention, dict):
                result["monitor_snapshot"]["qe_retention"] = retention
            for key in ("parsed_trajectory", "output_artifacts", "inspection"):
                result.pop(key, None)
        elif failure:
            result["blockers"] = [str(failure)] if not isinstance(failure, list) else failure
        return result

    @staticmethod
    def _local_md_record_observation(record: JsonDict) -> JsonDict | None:
        """Reuse a persisted local MD receipt without rerunning the engine."""
        operations = record.get("operation_results") or {}
        if not isinstance(operations, dict):
            return None
        result = next(
            (value for value in (operations.get("local_md_run"), operations.get("submit"))
             if isinstance(value, dict)
             and (value.get("segments") or value.get("checkpoint_chain") or value.get("replicas"))),
            None,
        )
        if result is None:
            return None
        replicas = [
            {
                "seed": row.get("seed"),
                "complete": row.get("complete") is True,
                "last_step": row.get("last_step") if type(row.get("last_step")) is int else None,
                "checkpoint": row.get("checkpoint_chain"),
                "error": row.get("error"),
            }
            for row in (result.get("replicas") or [])
            if isinstance(row, dict) and type(row.get("seed")) is int
        ]
        status = str(result.get("status") or record.get("status") or "unknown").lower()
        if replicas:
            lifecycle = "completed" if all(row["complete"] for row in replicas) else "partial"
        elif result.get("complete") is True or ("complete" not in result and status == "completed"):
            lifecycle = "completed"
        elif status in {"failed", "error", "blocked"}:
            lifecycle = "failed" if status != "blocked" else "blocked"
        else:
            lifecycle = "partial"
        segments = result.get("segments") if isinstance(result.get("segments"), list) else []
        step = result.get("last_step", result.get("end_step"))
        if len(replicas) == 1:
            step = replicas[0]["last_step"]
        if step is None and segments:
            ends = [item.get("end_step") for item in segments if isinstance(item, dict)
                    and type(item.get("end_step")) is int]
            step = max(ends) if ends else None
        recorded_at_ns = record.get("recorded_at_ns")
        observed_at = (datetime.fromtimestamp(recorded_at_ns / 1e9, UTC).isoformat()
                       if type(recorded_at_ns) is int else None)
        return {
            "status": lifecycle,
            "local_process_status": lifecycle,
            "local_terminal_confirmed": False,
            "progress": {"latest_valid_step": step} if type(step) is int and step >= 0 else {},
            "checkpoint": result.get("checkpoint_chain") or result.get("checkpoint"),
            "run_id": result.get("run_id"),
            "replicas": replicas,
            "observed_at": observed_at,
            "blockers": list(result.get("blockers") or []),
            "failure": result.get("failure") or result.get("diagnostic"),
            "monitor_snapshot": {"source": "persisted_local_md_receipt",
                                  "run_id": result.get("run_id"),
                                  "latest_valid_step": step,
                                  "replicas": replicas,
                                  "checkpoint": result.get("checkpoint_chain") or result.get("checkpoint")},
        }

    def _enrich_listing(self, result: dict[str, Any]) -> Any:
        from chem_compute_ops.project_execution import (
            _signature,
            resource_configuration,
            source_observations_current,
        )

        def enrich(record: Any, *, listing: bool = False) -> Any:
            if not isinstance(record, dict) or not record.get("task_id"):
                return record
            full = record if "context" in record else self.task(record["task_id"]) or record
            plan = full.get("preparation_plan") or {}
            hydrated = {**self.configuration, **full.get("context", {})}
            check = plan.get("check") or {}
            stale = bool(plan.get("check_id")) and (
                not source_observations_current(self.project_root, plan.get("source_input_observations") or {})
                or plan.get("configuration_sha256") != _signature(resource_configuration(hydrated))
            )
            bound = bool(
                full.get("job_ids") or full.get("local_run_id") or full.get("submission_uncertain")
                or full.get("mlip_batch") or hydrated.get("aimd_run_id") or hydrated.get("openmm_seeds")
            )
            if not bound and plan.get("check_id") and submission_reserved({
                **self.configuration, "project_root": str(self.project_root), "task_id": record["task_id"],
            }):
                full = {**full, "submission_uncertain": True}
                bound = True
            can_submit = bool(plan.get("check_id")) and check.get("can_submit") is True and not stale and not bound
            actions = ["status", "history", "check"]
            if full.get("job_ids"):
                actions.append("logs")
                if not full.get("scheduler_terminal_confirmed") and full.get("scheduler_identity"):
                    actions.append("cancel")
            if full.get("local_run_id"):
                actions.append("logs")
            if not bound:
                actions.append("prepare")
            if can_submit:
                actions.append("submit")
            if full.get("submission_uncertain"):
                actions.append("reconcile")
            if full.get("scheduler_terminal_confirmed") or full.get("mlip_batch"):
                actions.extend(["collect", "recover"])
            elif full.get("local_terminal_confirmed") and not full.get("submission_uncertain"):
                actions.append("recover")
                if full.get("local_process_status") == "completed":
                    actions.append("collect")
            incomplete = incomplete_collection_names(full)
            if full.get("output_identity") and not incomplete:
                actions.append("analyze")
            context = full.get("context") or {}
            operations = full.get("operation_results") or {}
            observed = full.get("last_observation") or operations.get("status") or {}
            attempt = full.get("last_observation_attempt") or {}
            snapshot = observed.get("scheduler") or {}
            jobs = full.get("job_ids") or []
            first_job = str(jobs[0]) if jobs else None
            raw_job = snapshot.get("jobs", {}).get("lookup_by_job", {}).get(first_job) or {}
            resources = (observed.get("scheduler_resources") or {}).get(first_job) or {}
            scheduler_time = resources.get("time") or {}
            job_error = snapshot.get("jobs", {}).get("errors_by_job", {}).get(first_job)
            diagnostics = [
                {"source_id": source.get("source_id"), **(source.get("error") or {})}
                for source in snapshot.get("sources", [])
                if source.get("status") == "failed" and source.get("error")
            ]
            if job_error:
                diagnostics.append({"source_id": "job:" + str(first_job), **job_error})
            identity_verified = observed.get("scheduler_identity_verified") is True
            query_status = "not_observed" if not snapshot else (
                "failed" if not raw_job else "unverified" if job_error or not identity_verified else "available"
            )
            if attempt.get("status") in {"unknown", "blocked", "error"} and (identity_verified or not raw_job):
                query_status = "failed"
                diagnostics.extend(attempt.get("diagnostics") or [])
            action_reasons = {
                "prepare": "本任务已绑定运行记录。如需重算请从“恢复 / 下一轮”创建独立运行。",
                "submit": "需要对已保存输入完成有效检查。且本任务尚未提交。",
                "reconcile": "当前没有待核对的提交。",
                "collect": "需先查询并核实本次作业已经结束。",
                "analyze": "只回收了部分输出。请按原范围补齐后再分析。" if incomplete else "需先回收可解析的输出文件。",
                "recover": "需先核实本次运行已结束再创建下一轮。",
                "cancel": "尚未核实作业归属。请先查询状态。已结束作业不需要取消。",
                "logs": "本任务尚未登记作业号。",
            }
            if bound:
                action_reasons["submit"] = "本任务已经提交。不能重复提交。"
            elif stale:
                action_reasons["submit"] = "输入或资源配置已变化。请重新检查。"
            if full.get("submission_uncertain"):
                action_reasons["submit"] = "原提交结果尚未确认。请先核对提交。"
            identity_failure = (job_error or {}).get("failure_class")
            if raw_job and identity_failure in {
                "scheduler_submission_identity_not_bound", "scheduler_job_identity_mismatch"
            }:
                reason = (
                    "已读到调度器状态。但这条历史记录缺少可核验的作业归属。需核对历史登记后再操作。"
                    if identity_failure == "scheduler_submission_identity_not_bound"
                    else "读到的作业信息与本次计算登记不一致。需核对项目目录和提交记录后再操作。"
                )
                for action in ("cancel", "collect", "recover"):
                    if action in actions:
                        actions.remove(action)
                    action_reasons[action] = reason
            if rejection := scheduler_identity_rejection(full):
                identity_verified = False
                query_status = "unverified"
                if "reconcile" not in actions:
                    actions.append("reconcile")
                for action in ("cancel", "collect", "recover", "analyze"):
                    if action in actions:
                        actions.remove(action)
                    action_reasons[action] = (
                        "调度器重启次数与登记不符。请先核对当前作业轮次。"
                        if rejection == "scheduler_restart_identity_mismatch"
                        else "最新查询无法匹配本次作业。请先核对项目目录和提交记录。"
                    )
            scheduler = {"cluster": context.get("target"), "job_id": first_job,
                **scheduler_member_fields(jobs, observed),
                "state": raw_job.get("JobState") or observed.get("status") or "Not provided",
                "reason": raw_job.get("Reason") or "Not provided", "source": raw_job.get("detail_source") or "scontrol/sacct",
                "observed_at": observed.get("observed_at"), "partition": raw_job.get("Partition") or "Not provided",
                "nodes": raw_job.get("NodeList") or "Not provided", "requested": resources.get("requested") or context.get("resources"),
                "allocated": resources.get("allocated") or "Not provided", "observed_usage": resources.get("observed_usage") or "Not provided",
                "submit_time": scheduler_time.get("submit_utc"), "start_time": scheduler_time.get("start_utc"),
                "end_time": scheduler_time.get("end_utc"), "elapsed": scheduler_time.get("elapsed"),
                "time_limit": scheduler_time.get("time_limit"), "exit_code": raw_job.get("ExitCode") or "Not provided",
                "error": job_error, "query_status": query_status,
                "last_attempt": attempt, "last_successful_observed_at": observed.get("observed_at"),
                "stale": attempt.get("status") in {"unknown", "blocked", "error"},
                # An unqueried task can still have an independently bound worker sample.
                # Keep an explicit rejection distinct from the absence of a query.
                "identity_verified": (None if query_status == "not_observed"
                                      and "scheduler_identity_verified" not in observed else identity_verified),
                "diagnostics": diagnostics,
            }
            logs = observed.get("logs")
            if isinstance(logs, list):
                log_states = {"missing": "文件不存在", "unsafe": "路径不可读取",
                              "changed": "读取期间文件发生变化", "unavailable": "读取失败"}
                files = [entry for entry in logs if isinstance(entry, dict)]
                logs = {
                    "text": "\n\n".join(
                        f"[{entry.get('name', '日志')}]\n" + (
                            str(entry.get("text") or "日志当前为空") if entry.get("status") == "observed"
                            else log_states.get(str(entry.get("status") or ""), "尚未读取")
                        ) for entry in files
                    ),
                    "source": "remote_file_tail", "observed_at": observed.get("observed_at"),
                    "truncated": any(entry.get("truncated") for entry in files), "files": files,
                }
            title = context.get("display_name") or full.get("task_id")
            state = "analyzed" if full.get("action") == "analyze" and full.get("parser_contract") else (
                full.get("lifecycle_stage") or full.get("status") or "planned")
            card = dict(record.get("task_card") or {})
            if incomplete or full.get("submission_uncertain"):
                card = task_recovery_card(full)
                state = card["stage"]
            elif bound:
                # A changed source can affect a new run, never the continuation of this one.
                card = card or task_recovery_card(full)
            elif stale:
                card.update(next_action="prepare", submission_state="check_stale")
            elif not can_submit and state == "prepared":
                card.update(next_action="configure", submission_state="configuration_required")
            if pending_cancel := card.get("pending_cancellations"):
                if "reconcile" not in actions:
                    actions.append("reconcile")
                if "cancel" in actions and set(jobs) == set(pending_cancel):
                    from chem_compute_ops.project_task_actions import (
                        SLURM_ALLOCATION_ID,
                        _recovery_receipt,
                    )

                    # Only the live reservation blocks dispatch. A copied record
                    # or historical request alone must not disable an action.
                    directory, _ = task_directory_for_event({**self.configuration, "task_id": full["task_id"]})
                    if all(SLURM_ALLOCATION_ID.fullmatch(job) and (
                        _recovery_receipt(directory / f"cancel-{job}.reservation", job, "cancel") or {}
                    ).get("run_id") == item["run_id"] for job, item in pending_cancel.items()):
                        actions.remove("cancel")
                        action_reasons["cancel"] = "取消请求尚未确认终态。请核对调度记录。不要重复发送。"
            check_status = "stale" if stale else ("blocked" if check.get("blockers") else (
                "ready" if check.get("can_submit") is True and plan.get("check_id") else
                "configuration_required" if plan.get("check_id") else "not_checked"))
            base = {key: value for key, value in record.items() if not listing or key not in {
                "operation_results", "last_observation", "preparation_plan", "input_snapshots"}}
            if selected := collection_selection(full):
                base["selected_artifacts"] = selected
            if ("collect" in actions and not full.get("output_identity") and not incomplete
                    and full.get("scheduler_terminal_confirmed") and not full.get("submission_uncertain")
                    and context.get("backend") == "remote" and "collect" not in self.actions):
                engine = context.get("engine")
                port = self.engines.get("md" if engine == "gromacs" else str(engine))
                output_names = getattr(port, "output_names", None)
                if callable(output_names) and engine in {"gaussian", "orca", "vasp", "md", "gromacs"}:
                    base["can_choose_artifacts"] = True
                    if not listing:
                        # Local adapter allowlist only, not a remote manifest. Keep
                        # the project index and background monitor free of plans.
                        try:
                            names = output_names({**hydrated, "_project_preparation_plan": plan,
                                                       "job_ids": jobs, "job_id": first_job})
                            base["collection_candidates"] = list(dict.fromkeys(names))
                        except (ValueError, TypeError, KeyError, OSError):
                            base["collection_candidates"] = []
            if listing:
                from chem_compute_ops.task_record_storage import task_record_ref

                base["task_record_ref"] = task_record_ref(full, current=True)
            from chem_compute_ops.project_task_store import task_review

            return {**base, "title": title, "display_name": title, "engine": context.get("engine"),
                "review": task_review(full, replay=not listing),
                "backend": context.get("backend"), "task_phase": state, "stage": state,
                "check_status": check_status, "configuration_blockers": check.get("configuration_blockers") or [],
                "checked_version": plan.get("check_id"), "checked_at": plan.get("checked_at"),
                "source_version_status": "changed_or_unchecked" if stale else "no_change_signaled",
                "scheduler_resources": full.get("scheduler_resources") or {},
                "scheduler": scheduler, "progress": observed.get("progress"), "logs": logs,
                "job_id": first_job, "phase": state,
                "input_files": full.get("input_identity") or {},
                "parse_status": "parsed" if full.get("parser_contract") and full.get("output_identity") else "not_parsed",
                "artifacts": (operations.get("collect") or {}).get("artifacts") or [],
                "task_card": card, "can_submit": can_submit, "check_stale": stale,
                "submission_uncertain": bool(full.get("submission_uncertain")), "available_actions": actions,
                "action_reasons": {action: reason for action, reason in action_reasons.items()
                                   if action not in actions},
                "input_state": "待检查" if stale or not plan.get("check_id") else "已检查"}

        if isinstance(result.get("tasks"), list):
            result["tasks"] = [enrich(item, listing=True) for item in result["tasks"]]
        if isinstance(result.get("task"), dict):
            result["task"] = enrich(result["task"])
        return result

    def _engine_action(self, action: str, arguments: JsonDict) -> JsonDict:
        if action in self.actions:
            return self.actions[action](arguments)
        engine_id = str(arguments.get("engine") or "").lower()
        if engine_id == "gromacs":
            engine_id = "md"
        port = self.engines.get(engine_id)
        if port is None:
            return {
                "status": "blocked",
                "blockers": ["project_engine_adapter_not_configured"],
                "engine": engine_id,
                "execution_allowed": False,
            }
        if action == "submit" and arguments.get("backend") == "local" and engine_id == "gaussian":
            from chem_compute_ops.project_execution import ProjectExecutionRuntime

            plan = arguments.get("_project_preparation_plan") or {}
            if not plan or plan.get("engine_adapter_version") != port.adapter_version:
                return {"status": "blocked", "blockers": ["checked_input_revision_required"]}
            # Local Gaussian inherits the adapter's checked input and output
            # contract. Its adapter's script generator requires a Slurm path.
            try:
                return ProjectExecutionRuntime().submit(
                    arguments, "", port.output_names({**arguments, "input_file": plan["input_file"]}),
                )
            except (ValueError, OSError) as exc:
                return {"status": "blocked", "blockers": [str(exc)], "can_submit": False}
        return port.call(action, arguments)

    def _task_action(self, action: str, arguments: JsonDict) -> JsonDict:
        from chem_compute_ops.project_task_actions import project_task_actions

        handler = project_task_actions(self.executor).get(action)
        if handler is None:
            return {"status": "blocked", "blockers": ["project_action_not_supported"]}
        return cast(JsonDict, handler(arguments))

    def recover_geometry(self, arguments: dict[str, Any], source: Any, record: Any, executor: Any=None) -> Any:
        """Recover through the same native engine port used for preparation."""
        from chem_compute_ops.project_identity import assert_project_directory

        if normalize_execution_mode(arguments.get("execution_mode")).value == "controlled":
            return {"status": "blocked", "blockers": ["native_project_workbench_requires_assist_or_reproducible"],
                    "execution_allowed": False, "side_effects_executed": False}
        assert_project_directory(self.project_root, self.directory_identity)
        engine = self.engines.get(str(source.get("engine") or ""))
        recover = getattr(engine, "recover_geometry", None)
        if not callable(recover):
            return {"status": "blocked", "blockers": ["native_final_geometry_recovery_not_supported_for_engine"]}
        return recover(arguments, source, record)

    def task(self, task_id: str) -> JsonDict | None:
        with project_authorization_scope(str(self.project_root), read_only=True):
            return latest_task({**self.configuration, "task_id": task_id})

    def hydrate(self, arguments: JsonDict) -> tuple[JsonDict, JsonDict | None]:
        with project_authorization_scope(str(self.project_root), read_only=True):
            return hydrate_task({**self.configuration, **arguments})

    def is_protected(self, relative_path: str) -> bool:
        """Protect sealed input bundles through every file mutation entry point."""
        return self.protection_snapshot()(relative_path)

    def protection_snapshot(self) -> Callable[[str], bool]:
        """Read sealed inputs once for one file listing, without caching writes.

        All rows of a Contents response share this snapshot.  Mutation checks
        continue through ``is_protected`` and therefore read fresh authority.
        """
        protected: set[tuple[Path, bool]] = set()
        unresolved_events: list[dict[str, str]] = []

        def recover_legacy_event(values: Any, event_id: Any) -> Any:
            """Import an archived event on first read, keeping browsing usable.

            Older installations may have compact authority rows whose source
            event was left in the external evidence tree.  Resolve that file
            by its immutable event id/hash and use the existing idempotent
            migration path; an unrelated missing event must not hide the
            entire project directory.
            """
            from chem_compute_ops.task_record_migration import import_task_events

            evidence_root = Path(self.authority_context["evidence_root"])
            if not evidence_root.is_dir():
                return None
            try:
                task_directory, _project = task_directory_for_event(values)
            except (OSError, ValueError):
                return None
            if task_directory.is_symlink() or not task_directory.is_dir() or not task_directory.is_relative_to(evidence_root):
                return None
            candidates = sorted(task_directory.glob(f"*-{event_id}.json"))
            for candidate in candidates:
                try:
                    result = import_task_events(values, [candidate])
                    if result.get("events"):
                        return read_task_record(
                            f"chem-task://{_task_authority_key(values).entity_id.replace(':', '/')}/{event_id}",
                            values,
                        )
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    continue
            return None

        def remember(value: Any) -> None:
            record = value.get("record", value)
            if not record.get("input_identity") and not record.get("job_ids"):
                return
            context = record.get("context") or {}
            plan = record.get("preparation_plan") or {}
            for raw in (context.get("local_bundle_dir"), context.get("workdir"),
                        plan.get("local_bundle_dir")):
                if not raw:
                    continue
                bundle = Path(raw).resolve()
                if not bundle.is_relative_to(self.project_root):
                    continue
                if bundle == self.project_root:
                    protected.update((bundle / name, False) for name in record.get("input_identity") or {})
                else:
                    protected.add((bundle, True))

        with project_authorization_scope(str(self.project_root), read_only=True):
            records = read_task_authority_scope(self.configuration, read_only=True)
            for entry in records:
                payload = entry["payload"]
                task_id = payload.get("task_id")
                if not task_id:
                    continue
                values = {**self.configuration, "task_id": task_id}
                key = _task_authority_key(values)
                history = self.durable_store.read_history(key)
                # Current authority carries a full record. History may carry
                # deltas. Replay them once, retaining every former input path
                # rather than resolving each event with another history query.
                remember(payload)
                reconstructed: JsonDict = {}
                for item in history:
                    event = item.payload
                    if event.get("version") == EVENT_SCHEMA:
                        previous_event_id = event.get("previous_event_id")
                        if not reconstructed and previous_event_id and previous_event_id != event.get("event_id"):
                            reference = "chem-task://" + key.entity_id.replace(":", "/") + "/" + previous_event_id
                            try:
                                reconstructed = read_task_record(reference, self.configuration)
                            except ValueError as exc:
                                if str(exc) != "task_record_missing":
                                    raise
                                recovered = recover_legacy_event(values, previous_event_id)
                                if recovered is not None:
                                    reconstructed = recovered
                                else:
                                    protected.add((self.project_root, True))
                                    unresolved_events.append({"task_id": str(task_id), "event_id": str(previous_event_id)})
                        reconstructed = apply_record_changes(reconstructed, event["changes"])
                    elif isinstance(event.get("record"), dict):
                        reconstructed = event["record"]
                    elif event.get("event_id"):
                        reference = "chem-task://" + key.entity_id.replace(":", "/") + "/" + event["event_id"]
                        try:
                            reconstructed = read_task_record(reference, self.configuration)
                        except ValueError as exc:
                            if str(exc) != "task_record_missing":
                                raise
                            recovered = recover_legacy_event(values, event["event_id"])
                            if recovered is not None:
                                reconstructed = recovered
                            else:
                                protected.add((self.project_root, True))
                                unresolved_events.append({"task_id": str(task_id), "event_id": str(event["event_id"])})
                    remember(reconstructed)
                if not isinstance(payload.get("record"), dict):
                    try:
                        current = latest_task(values)
                    except ValueError as exc:
                        if str(exc) != "task_record_missing":
                            raise
                        current = None
                        protected.add((self.project_root, True))
                        unresolved_events.append({"task_id": str(task_id), "event_id": str(payload.get("event_id") or "未记录")})
                    if current:
                        remember(current)

        def check(relative_path: str) -> bool:
            relative = Path(relative_path)
            if relative.is_absolute() or ".." in relative.parts:
                return True
            candidate = (self.project_root / relative).resolve()
            if not candidate.is_relative_to(self.project_root):
                return True
            return any(
                candidate == source or source.is_relative_to(candidate)
                or (subtree and candidate.is_relative_to(source))
                for source, subtree in protected
            )

        check.__dict__["protection_warnings"] = [
            {
                "code": "task_record_missing",
                "task_id": task_id,
                "event_id": event_id,
            }
            for task_id, event_id in sorted(
                { (item["task_id"], item["event_id"]) for item in unresolved_events }
            )
        ]
        return check
