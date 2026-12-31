"""Bounded detached project workflow; all chemistry and mutations use project tools."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    # A managed launcher's sys.path isn't inherited by the detached Python
    # process. Resolve its own release before importing any project package.
    _entry = Path(__file__).resolve()
    sys.path[:0] = [str(_entry.parent), *map(str, sorted(_entry.parents[2].glob("packages/*/src")))]

# Before run() takes the lifetime lock and publishes process.json, keep the
# detached bootstrap stdlib-only. Loading project packages here can outlast
# the launch handshake, causing a concurrent retry to spawn a second worker.


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class _WorkerBusy(BlockingIOError):
    """The lock attempt, not opening the file, reported contention."""


@contextlib.contextmanager
def worker_lock(directory, *, probe=False):
    mode = ("r+b" if os.name == "nt" else "rb") if probe else "a+b"
    with (directory / "worker.lock").open(mode) as stream:
        if os.name == "nt":
            import msvcrt

            if not probe and not os.fstat(stream.fileno()).st_size:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise _WorkerBusy("worker lock held") from exc
                raise
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
                    raise _WorkerBusy("worker lock held") from exc
                raise
        yield


def workflow_directory(arguments):
    from project_tasks import task_directory

    path, _ = task_directory({**arguments, "task_id": arguments["workflow_id"]})
    return path / "workflow"


def source_fingerprint():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    # Bind all tool and production Python sources, including authorization and parsers.
    repo = root.parents[1]
    for path in sorted([*root.rglob("*.py"), *repo.glob("packages/*/src/**/*.py")]):
        digest.update(str(path.relative_to(repo)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def recover_project_workflows(evidence_root=None):
    """Resume authorized checkpoints when the compute MCP server starts."""
    from chem_compute_core.execution_mode import configured_execution_mode
    from chem_compute_ops._file_lock import project_file_lock
    from chem_compute_ops.project_authorization import configured_authorization_context
    from chem_compute_ops.task_record_storage import TASK_DIRECTORY

    root = evidence_root or os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not root or configured_execution_mode().value == "controlled":
        return
    root = Path(root).expanduser()
    if not root.is_absolute() or not root.is_dir() or root.resolve() != root:
        return
    for pattern in (f"{TASK_DIRECTORY}/*/workflow", f"projects/*/{TASK_DIRECTORY}/*/workflow"):
        for directory in root.glob(pattern):
            checkpoint = directory / "state.json"
            requested = directory / "start-requested"
            if (not requested.is_file() or requested.is_symlink()
                or not checkpoint.is_file() or checkpoint.resolve() != checkpoint):
                continue
            try:
                state = json.loads(checkpoint.read_text())
                if state.get("version") != 1 or not state.get("project_root"):
                    continue
                project = configured_authorization_context(
                    {"project_root": state["project_root"], "evidence_root": str(root)},
                    create_directories=False,
                )
                expected = Path(project["evidence_root"]) / TASK_DIRECTORY / directory.parent.name / "workflow"
                if expected != directory:
                    continue
                with project_file_lock(directory.parent / "workflow-control"):
                    state = json.loads(checkpoint.read_text())
                    if state["status"] not in {"ready", "running"}:
                        try:
                            with worker_lock(directory):
                                _record_workflow_completion(directory, state)
                        except BlockingIOError:
                            pass
                        continue
                    if state["deadline"] <= time.time() or (directory / "stop").exists():
                        continue
                    result = _start_workflow(directory, repeat_create=True)
                    if result["status"] in {"started", "blocked"}:
                        atomic_json(directory / "recovery.json", {**result, "recorded_at": time.time()})
            except (KeyError, OSError, TypeError, ValueError):
                # One unavailable project should not prevent the server from
                # recovering the other projects or serving read-only requests.
                continue


def workflow_control(arguments):
    from chem_compute_ops._file_lock import project_file_lock
    from chem_compute_ops.project_authorization import project_authorization_scope
    from project_tasks import hydrate_task, task_directory
    from project_vasp import scoped_paths

    action = arguments.get("action", "status")
    with project_authorization_scope(arguments.get("project_root"), read_only=action == "status"):
        task_path, project_root = task_directory({**arguments, "task_id": arguments["workflow_id"]})
    directory = task_path / "workflow"
    start_on_create = arguments.get("start_on_create", False)
    if start_on_create and action != "create":
        raise ValueError("workflow_start_on_create_requires_create")
    if action in {"create", "start", "resume"}:
        from chem_compute_ops.job_execution import require_project_execution_mode

        mode = require_project_execution_mode(arguments)
    if action == "create":
        from monitor_notifications import validate_delivery_mode

        delivery_mode = validate_delivery_mode(arguments.get("monitor_options", {}).get("delivery_mode", "auto"))
        branches = arguments.get("branches") or []
        plan_ids = arguments.get("plan_ids")
        recipe_batch = arguments.get("recipe_batch")
        research_batch = plan_ids is not None or recipe_batch is not None
        seconds = arguments.get("max_seconds")
        interval = arguments.get("poll_seconds", 60)
        if (
            (not 1 <= len(branches) <= 100 if not research_batch else bool(branches))
            or (plan_ids is not None and recipe_batch is not None)
            or type(seconds) is not int
            or not 1 <= seconds <= 604800
            or type(interval) is not int
            or not 1 <= interval <= 3600
        ):
            raise ValueError("bounded_workflow_limits_required")
        rows, seen, task_ids = [], set(), set()
        if plan_ids is not None:
            rows = research_workflow_rows(arguments)
        elif recipe_batch is not None:
            rows = recipe_batch_rows(arguments)
        for branch in branches:
            stages = branch.get("stages") or []
            if not 1 <= len(stages) <= 3:
                raise ValueError("bounded_explicit_stage_plan_required")
            values, record = hydrate_task({**arguments, **branch, "task_id": stages[0]["task_id"]})
            if not record or not record.get("job_ids") or record.get("submission_uncertain"):
                raise ValueError("workflow_requires_confirmed_initial_job")
            saved = record.get("context") or {}
            if values.get("engine") not in (None, "vasp") or saved.get("backend") not in (None, "remote"):
                raise ValueError("workflow_requires_remote_vasp_job")
            if saved.get("remote_root") and saved["remote_root"] != values.get("remote_root"):
                raise ValueError("workflow_initial_root_mismatch")
            context = {
                key: value
                for key, value in values.items()
                if key not in {"branches", "stages", "action", "start_on_create"}
            }
            context.update(engine="vasp", backend="remote", execute=True, execution_mode=mode)
            # A restored submission profile is not an explicit review override.
            # Resolve the latest criteria when a stage is actually evaluated.
            context.pop("scientific_spec", None)
            overrides = {}
            for request in (arguments, branch):
                patch = request.get("scientific_spec", {})
                if not isinstance(patch, dict):
                    raise ValueError("invalid_scientific_spec")
                overrides.update(patch)
            for index, stage in enumerate(stages):
                task_directory({**context, "task_id": stage["task_id"]})
                scoped_paths(context, stage["remote_workdir"])
                if index:
                    from project_layout import run_path

                    run_path(context["remote_root"], stage["remote_workdir"], remote=True)
                identity = (context["target"], stage["remote_workdir"])
                if identity in seen or stage["task_id"] in task_ids:
                    raise ValueError("workflow_stage_directory_reused")
                seen.add(identity)
                task_ids.add(stage["task_id"])
                if stage["stage"] not in {"relax", "static", "frequency"} or (
                    index
                    and stage["stage"]
                    != {"relax": "static", "static": "frequency"}.get(stages[index - 1]["stage"])
                ):
                    raise ValueError("workflow_stage_order_invalid")
                if index and not stage.get("stage_incar_overrides"):
                    raise ValueError("explicit_stage_incar_parameters_required")
            if stages[0]["remote_workdir"] != values["remote_workdir"]:
                raise ValueError("workflow_initial_directory_mismatch")
            rows.append({"context": context, "stages": stages, "index": 0, "status": "waiting",
                         "review_overrides": overrides,
                         "active_calculation_id": record["calculation_id"]})
        if arguments.get("execute") is not True:
            return {
                "status": "planned", "branches": rows, "max_seconds": seconds,
                "start_on_create": start_on_create, "delivery_mode": delivery_mode,
            }
        plan = {
            "version": 1,
            "branches": rows,
            "created_at": time.time(),
            "deadline": time.time() + seconds,
            "poll_seconds": interval,
            "source_sha256": source_fingerprint(),
            "status": "ready",
            "execution_mode": str(mode),
            "project_root": str(project_root),
            **({
                "workflow_kind": "research_queue",
                "max_concurrent_plans": arguments.get("max_concurrent_plans", 6),
            } if research_batch else {}),
        }
        from project_background import current_sdk_monitor_thread
        from project_monitor_codex import control_socket
        from project_monitor_config import _codex_cli_path

        thread = current_sdk_monitor_thread()
        cli = _codex_cli_path() if thread else None
        if thread and (cli or (delivery_mode == "direct" and control_socket() is not None)):
            plan["codex_wakeup"] = {
                "enabled": True, "thread_id": thread, "cli_path": cli, "delivery_mode": delivery_mode,
            }
            plan["sdk_resume_binding"] = {"thread_id": thread}
        if not start_on_create:
            directory.mkdir(parents=True, exist_ok=False)
            atomic_json(directory / "state.json", plan)
            return {"status": "created", "workflow_dir": str(directory), "side_effects_executed": True}
        # Save the request identity before starting, so a lost reply can be
        # retried without replacing the checkpoint or extending its deadline.
        request = {key: value for key, value in arguments.items() if key != "project_root"}
        request["project_root"] = str(project_root)
        request["execution_mode"] = str(mode)
        plan["create_request_sha256"] = hashlib.sha256(
            json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        directory.parent.mkdir(parents=True, exist_ok=True)
        with project_file_lock(directory.parent / "workflow-control"):
            if directory.is_symlink():
                raise ValueError("workflow_not_found")
            checkpoint = directory / "state.json"
            if checkpoint.is_file():
                state = json.loads(checkpoint.read_text())
                if state.get("create_request_sha256") != plan["create_request_sha256"]:
                    raise ValueError("workflow_create_request_conflict")
            else:
                directory.mkdir(exist_ok=True)
                atomic_json(checkpoint, plan)
            return _start_workflow(directory, repeat_create=True)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("workflow_not_found")
    state = json.loads((directory / "state.json").read_text())
    if action in {"start", "resume"}:
        scoped = _selected_workflow_actions(arguments, state, project_root)
        if scoped is not None:
            return scoped
    if action == "acknowledge":
        from project_monitor_delivery import acknowledge_events

        completion = workflow_completion(directory, state)
        if (not completion or arguments.get("event_ids") != [completion["event_id"]]
                or completion["resume"]["arguments"]["project_root"] != str(project_root)):
            raise ValueError("workflow_completion_event_id_mismatch")
        acknowledge_events(directory, state, arguments["event_ids"], workflow=True)
        return {"status": "acknowledged", "workflow_id": arguments["workflow_id"],
                "event_ids": arguments["event_ids"]}
    if action == "status":
        heartbeat_path = directory / "heartbeat.json"
        heartbeat = json.loads(heartbeat_path.read_text()) if heartbeat_path.exists() else None
        try:
            with worker_lock(directory, probe=True):
                alive = False
        except FileNotFoundError:
            alive = False
        except _WorkerBusy:
            alive = True
        except OSError:
            alive = None
        recovery_path = directory / "recovery.json"
        recovery = json.loads(recovery_path.read_text()) if recovery_path.is_file() else None
        completion_path = directory / "completion.json"
        completion = workflow_completion(directory, state)
        if completion and state.get("codex_wakeup"):
            from project_monitor_delivery import _refresh_notification_delivery

            view: dict[str, Any] = {}
            attempts = _refresh_notification_delivery(directory, view, event_id=completion["event_id"])
            for key in ("delivery_status", "awaiting_acknowledgement", "wake_count", "last_acknowledged_at"):
                completion[key] = view[key]
            if attempts:
                last = attempts[-1]
                completion["transport_status"] = last.get("transport_status", last["status"])
                for key in ("delivery_mode", "transport", "fallback_reason", "resume_warning", "turn_id"):
                    if key in last:
                        completion[key] = last[key]
            elif completion_path.is_file():
                saved = json.loads(completion_path.read_text())
                if saved.get("event_id") == completion["event_id"] and saved.get("delivery_status"):
                    completion["delivery_status"] = saved["delivery_status"]
                    completion["awaiting_acknowledgement"] = saved["delivery_status"] in {
                        "queued", "steered", "started", "attempting", "uncertain",
                    }
        return {
            "status": "ok", "workflow": state,
            "stop_requested": (directory / "stop").exists(),
            "submissions_paused": (directory / "pause-submissions").exists(),
            "local_operations_paused": (directory / "pause-local").exists(),
            "worker_running": alive, "service_heartbeat": heartbeat,
            **({"blockers": ["workflow_worker_lock_unavailable"]} if alive is None else {}),
            "computation_processes": heartbeat.get("computation_processes") if heartbeat else {"status": "unknown", "processes": []},
            "last_progress_at": state.get("last_progress_at"),
            "recovery": recovery,
            "completion": completion,
            "progression_status": (
                "worker_status_unknown" if alive is None else
                "recovery_blocked" if not alive and recovery and recovery["status"] == "blocked"
                and state["status"] in {"running", "ready"} else
                "worker_exited" if not alive and (
                    state["status"] == "running"
                    or (state["status"] == "ready" and (directory / "start-requested").is_file())
                ) else state["status"]
            ),
        }
    if action == "stop_local":
        return stop_local_operations(directory, execute=arguments.get("execute") is True)
    if arguments.get("execute") is not True:
        return {"status": "planned", "action": action}
    if action == "stop":
        (directory / "stop").touch(exist_ok=True)
        return {"status": "stop_requested", "running_jobs_cancelled": False}
    if action in {"pause_submissions", "pause_local"}:
        (directory / ("pause-submissions" if action == "pause_submissions" else "pause-local")).touch(exist_ok=True)
        heartbeat_file = directory / "heartbeat.json"
        heartbeat = json.loads(heartbeat_file.read_text()) if heartbeat_file.exists() else {}
        processes = heartbeat.get("computation_processes") or {}
        return {
            "status": "submissions_paused" if action == "pause_submissions" else "local_operations_draining",
            "running_jobs_cancelled": False, "active_operations_interrupted": False,
            "active_local_process_count": sum(row.get("role") == "local_mlip" for row in processes.get("processes", [])) if processes.get("status") == "observed" else None,
            "plan_ids": [branch["plan_id"] for branch in state["branches"] if "plan_id" in branch],
            "task_ids": [stage["task_id"] for branch in state["branches"] for stage in branch.get("stages", [])],
        }
    if action == "resume":
        (directory / "pause-submissions").unlink(missing_ok=True)
        (directory / "pause-local").unlink(missing_ok=True)
        (directory / "stop").unlink(missing_ok=True)
        action = "start"
    if action == "start":
        with project_file_lock(directory.parent / "workflow-control"):
            return _start_workflow(directory)
    raise ValueError("workflow_action_invalid")


def _selected_workflow_actions(arguments, state, project_root):
    """Never lift a workflow-wide pause for a request scoped to fewer branches."""
    branches = state["branches"]
    selectors = [key for key in ("plan_ids", "branches", "recipe_batch") if key in arguments]
    status_call = {
        "tool": "chem_compute_project_workflow",
        "arguments": {"action": "status", "workflow_id": arguments["workflow_id"],
                      "project_root": str(project_root)},
    }
    mismatch = {
        "status": "blocked", "blockers": ["workflow_selection_mismatch"],
        "next_call": status_call, "side_effects_executed": False,
    }
    if "task_id" in arguments or "job_id" in arguments:
        if len(branches) != 1 or not branches[0].get("stages"):
            return mismatch
        stage = branches[0]["stages"][branches[0]["index"]]
        if (("task_id" in arguments and arguments["task_id"] != stage["task_id"])
                or ("job_id" in arguments and arguments["job_id"] not in branches[0]["context"].get("job_ids", []))):
            return mismatch
    if not selectors:
        return None
    # Some clients resend the entire creation request. Keep that exact
    # full-scope form, but never treat changed stages or recipes as a filter.
    if len(selectors) != 1:
        return mismatch
    if "branches" in arguments:
        stages = [row.get("stages") for row in arguments["branches"]]
        return None if all(stages) and stages == [row.get("stages") for row in branches] else mismatch
    if "recipe_batch" in arguments:
        requested = recipe_batch_rows({**arguments, "project_root": str(project_root)})
        return None if [row["request_sha256"] for row in requested] == [
            row.get("request_sha256") for row in branches
        ] else mismatch

    ids = arguments["plan_ids"]
    by_id = {row["plan_id"]: row for row in branches if row.get("plan_id")}
    if (state.get("workflow_kind") != "research_queue" or not ids or len(set(ids)) != len(ids)
            or not set(ids) <= by_id.keys()):
        return mismatch
    if len(ids) == len(branches):
        return None
    from chem_compute_ops.research_plan_store import ResearchPlanStore

    store = ResearchPlanStore(project_root)
    execute = arguments.get("execute") is True
    selected = []
    for plan_id in ids:
        plan = store.read(plan_id)
        if (not plan or plan.get("execution_backend") != "queue" or not plan.get("plan_content_sha256")
                or plan["plan_content_sha256"] != by_id[plan_id].get("plan_content_sha256")):
            return mismatch
        receipt = plan.get("latest_receipt") or {}
        item = {"plan_id": plan_id, "status": receipt.get("status", "unknown")}
        if receipt.get("status") == "waiting" and receipt.get("resume_token"):
            item["next_call"] = {
                "tool": "chem_compute_research_continue",
                "arguments": {"project_root": str(project_root), "plan_id": plan_id,
                              "resume_token": receipt["resume_token"], "execute": execute, "dispatch_limit": 1},
            }
        elif receipt.get("status") != "completed":
            item["blockers"] = receipt.get("blockers") or ["research_reconciliation_required"]
            item["next_action"] = receipt.get("next_action")
        selected.append(item)
    return {
        "status": "blocked" if execute else "planned", "action": arguments["action"],
        **({"blockers": ["workflow_subset_requires_individual_continuation"]} if execute else {}),
        "selected_plans": selected, "unselected_count": len(branches) - len(ids),
        "side_effects_executed": False,
        "next_action": "整组状态未改变。逐项调用所选等待计划的 next_call。无需重跑已完成步骤。",
    }


def _start_workflow(directory, *, repeat_create=False):
    state = json.loads((directory / "state.json").read_text())
    response = {"workflow_dir": str(directory)}
    if repeat_create:
        if state["status"] not in {"ready", "running"}:
            return {**response, "status": state["status"]}
        if (directory / "stop").exists():
            return {**response, "status": "stop_requested"}
        if time.time() >= state["deadline"]:
            return {**response, "status": "expired"}
    if time.time() >= state["deadline"] or (directory / "stop").exists():
        raise ValueError("workflow_expired_or_stopped")
    try:
        with worker_lock(directory):
            pass
    except _WorkerBusy:
        return {**response, "status": "already_running"}
    except OSError:
        return {**response, "status": "blocked", "blockers": ["workflow_worker_lock_unavailable"]}
    # An interrupted installation can leave a readable checkpoint. Return its
    # identity before spawning a worker from a different version.
    current_source = source_fingerprint()
    if current_source != state["source_sha256"]:
        return {
            **response, "status": "blocked", "blockers": ["worker_source_changed"],
            "expected_source_sha256": state["source_sha256"],
            "current_source_sha256": current_source,
            "plan_ids": [row["plan_id"] for row in state["branches"] if "plan_id" in row],
            "task_ids": [stage["task_id"] for row in state["branches"] for stage in row.get("stages", [])],
            "next_tool": "chem_compute_research_list_plans" if state.get("workflow_kind") == "research_queue" else "chem_compute_project_tasks",
        }
    (directory / "start-requested").touch(exist_ok=True)
    (directory / "completion.json").unlink(missing_ok=True)
    with (directory / "worker.log").open("ab", buffering=0) as log:
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        launch_id = uuid.uuid4().hex
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), str(directory)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=directory,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                 "CHEM_COMPUTE_WORKFLOW_LAUNCH_ID": launch_id}, **options,
        )
    # Only this launch's lifetime-lock holder can confirm startup. PID alone
    # can match an earlier process.json after a crash and PID reuse.
    until = time.monotonic() + 2
    process = directory / "process.json"
    while time.monotonic() < until:
        marker = json.loads(process.read_text()) if process.is_file() else {}
        if child.poll() is not None:
            latest = json.loads((directory / "state.json").read_text())
            if latest["status"] in {"completed", "finished_with_blocks", "stopped", "expired"}:
                return {**response, "status": latest["status"], "side_effects_executed": True}
            reason = "workflow_worker_launch_failed"
            break
        if marker.get("pid") == child.pid and marker.get("launch_id") == launch_id:
            return {**response, "status": "started", "pid": child.pid, "host_must_remain_running": True,
                    "side_effects_executed": True}
        time.sleep(0.02)
    else:
        reason = "workflow_worker_launch_unconfirmed"
    return {
        **response, "status": "blocked", "blockers": [reason], "side_effects_executed": True,
        "next_tool": "chem_compute_project_workflow",
        "next_action": "Check this workflow with action=status before retrying; do not resubmit jobs.",
    }


def workflow_completion(directory: Path, state: dict[str, Any]) -> dict[str, Any] | None:
    if state["status"] not in {"completed", "finished_with_blocks", "blocked", "stopped", "expired"}:
        return None
    workflow_id = directory.parent.name
    project_root = state.get("project_root") or (state["branches"][0].get("context") or {}).get("project_root")
    branches = []
    for branch in state["branches"]:
        result = branch.get("result") or {}
        branches.append({
            "plan_id": branch.get("plan_id"),
            "objective_ref": result.get("objective_ref"),
            "branch_ref": result.get("branch_ref") or branch.get("branch_id"),
            "status": branch["status"],
            "task_ids": [stage["task_id"] for stage in branch.get("stages", [])],
            "blockers": result.get("blockers") or ([branch["error"]] if branch.get("error") else []),
            "stage_bindings": result.get("stage_bindings", []),
            "next_action_handoffs": result.get("next_action_handoffs", []),
        })
    if state["status"] != "completed":
        outcome = state["status"]
    elif branches and all((row.get("result") or {}).get("scientific_qualification_passed") is True
                          for row in state["branches"]):
        outcome = "scientifically_qualified"
    else:
        outcome = "completed_without_scientific_qualification"
    return {
        "event_id": hashlib.sha256(f"{project_root}|{workflow_id}|{state['created_at']}|{outcome}".encode()).hexdigest(),
        "outcome": outcome,
        "branches": branches,
        "resume": {"tool": "chem_compute_project_workflow", "arguments": {
            "action": "status", "project_root": project_root, "workflow_id": workflow_id,
        }},
    }


def _record_workflow_completion(directory: Path, state: dict[str, Any]) -> None:
    from monitor_notifications import SUBMITTED

    completion = workflow_completion(directory, state)
    if completion is None:
        return
    path = directory / "completion.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("event_id") == completion["event_id"]:
            completion = saved
    atomic_json(path, completion)
    if not state.get("codex_wakeup") or completion.get("delivery_status") in SUBMITTED | {"uncertain", "acknowledged"}:
        return
    from project_monitor_delivery import _dispatch_pending_wakeups
    from project_monitor_store import _append_event, _load_wakeup_receipts
    from project_monitor_values import _utc_now

    event = {
        "event_id": completion["event_id"],
        "dedupe_key": completion["event_id"],
        "event_type": "workflow_finished",
        "observed_at": _utc_now(),
        "details": {"outcome": completion["outcome"], "resume": completion["resume"]},
    }
    _append_event(directory, event)
    result = _dispatch_pending_wakeups(directory, {
        "monitor_id": "workflow." + directory.parent.name,
        "project_root": completion["resume"]["arguments"]["project_root"],
        "codex_wakeup": state["codex_wakeup"],
        "sdk_resume_binding": state.get("sdk_resume_binding"),
        "settings": {"wake_on": ["workflow_finished"],
                     "delivery_mode": state["codex_wakeup"].get("delivery_mode", "queue")},
    }, event_id=completion["event_id"])
    if result is None:
        result = next(
            (entry for entry in reversed(_load_wakeup_receipts(directory))
             if completion["event_id"] in entry.get("event_ids", [])),
            None,
        )
    if result:
        completion["delivery_status"] = result["status"]
        atomic_json(path, completion)


def _confirm_successor(
    branch: dict[str, Any], parent: dict[str, Any], child: dict[str, Any] | None,
    receipt: dict[str, Any] | None = None,
) -> None:
    """A job under the requested name alone cannot identify a stage after a crash."""
    from mcp_project_context import _project_submission_job_id

    following = branch["stages"][branch["index"] + 1]
    context = (child or {}).get("context") or {}
    lineage = (child or {}).get("lineage") or {}
    if (
        not child or child.get("task_id") != following["task_id"] or child.get("submission_uncertain")
        or not _project_submission_job_id({"job_ids": child.get("job_ids")})
        or (receipt is not None and _project_submission_job_id(receipt) != child["job_ids"][0])
        or not child.get("calculation_id") or not parent.get("calculation_id")
        or context.get("remote_workdir") != following["remote_workdir"]
        or context.get("target") != branch["context"].get("target")
        or context.get("remote_root") != branch["context"].get("remote_root")
        or context.get("engine", "vasp") != "vasp" or context.get("backend", "remote") != "remote"
        or lineage.get("parent_task_id") != parent["task_id"]
        or lineage.get("parent_calculation_id") != parent["calculation_id"]
        or lineage.get("reason") != "stage_transition:" + following["stage"]
    ):
        raise ValueError("interrupted_stage_advance_requires_reconciliation")
    branch.update(index=branch["index"] + 1, status="waiting", wait_reason="scheduler",
                  active_calculation_id=child["calculation_id"])
    # Collection belongs to the parent, including when resuming from 'advancing'.
    branch.pop("source_dir", None)
    branch.pop("source_attempt", None)


def _stage_request(branch: dict[str, Any]) -> dict[str, Any]:
    """After advancement, restore stage-local fields only from the child's own record."""
    context = branch["context"]
    if branch["index"]:
        shared = {
            "project_root", "engine", "backend", "target", "remote_root", "execution_mode",
            "workflow_id", "project_lease_path", "lease_id", "background_monitor", "codex_thread_id",
            "monitor_max_seconds", "monitor_poll_seconds", "monitor_options",
        }
        return {key: value for key, value in context.items() if key in shared}
    restored = {
        "remote_workdir", "workdir", "job_id", "job_ids", "source_dir", "scheduler_dependency",
        "scheduler_workdir", "array_task_index", "task_family", "local_bundle_dir",
        "remote_input_sources", "expected_remote_hashes",
    }
    return {key: value for key, value in context.items() if key not in restored}


def tick(directory, state, facade, task_tools):
    if state.get("workflow_kind") == "research_queue":
        return tick_research(directory, state)
    from project_tasks import hydrate_task, latest_task

    if (directory / "stop").exists() or time.time() >= state["deadline"]:
        state["status"] = "stopped" if (directory / "stop").exists() else "expired"
        return state
    state["heartbeat"] = time.time()
    for branch in state["branches"]:
        if (directory / "stop").exists() or time.time() >= state["deadline"]:
            break
        if branch["status"] in {"completed", "blocked"}:
            continue
        stages, index = branch["stages"], branch["index"]
        current = stages[index]
        try:
            args, record = hydrate_task(
                {
                    **_stage_request(branch),
                    "task_id": current["task_id"],
                    "execute": True,
                }
            )
        except (OSError, TypeError, ValueError) as exc:
            branch.update(status="blocked", error=str(exc), wait_reason="task_context_unavailable")
            state["last_progress_at"] = time.time()
            atomic_json(directory / "state.json", state)
            continue
        try:
            if (
                not record or not record.get("job_ids") or record.get("submission_uncertain")
                or args.get("remote_workdir") != current["remote_workdir"]
                or (branch.get("active_calculation_id") and
                    branch["active_calculation_id"] != record.get("calculation_id"))
                or (index == 0 and branch["context"].get("job_ids") and
                    branch["context"]["job_ids"] != record["job_ids"])
            ):
                raise ValueError("workflow_stage_identity_requires_reconciliation")
            if branch["status"] == "advancing":
                following = stages[index + 1]
                next_record = latest_task({**args, "task_id": following["task_id"]})
                _confirm_successor(branch, record, next_record)
                state["last_progress_at"] = time.time()
                atomic_json(directory / "state.json", state)
                continue
            observation = task_tools["reconcile"](args)
            branch["last_observed_at"] = time.time()
            states = observation.get("accounting") or {}
            if observation.get("status") != "observed":
                branch["last_observation"] = "unavailable"
                branch["wait_reason"] = "scheduler_observation_unavailable"
                continue
            # A verified Slurm requeue retains the task, job and calculation IDs
            # but invalidates the preceding run's collection. A saved source_dir
            # must not turn that old snapshot into a fresh explicit local import.
            from chem_compute_ops.project_task_store import label_binding, vasp_review_spec

            if observation.get("verified_requeue_submit_times"):
                refreshed = latest_task(args)
                if (observation.get("persistence_status") != "saved" or not refreshed
                        or refreshed.get("calculation_id") != record.get("calculation_id")
                        or refreshed.get("scheduler_identity") != observation.get("scheduler_identity")):
                    raise ValueError("workflow_stage_identity_requires_reconciliation")
                record = refreshed
            attempt = label_binding(record)
            if branch.get("source_dir") and branch.get("source_attempt", record.get("calculation_id")) != attempt:
                branch.pop("source_dir")
                branch.pop("source_attempt", None)
            if not observation.get("scheduler_terminal_confirmed"):
                branch["wait_reason"] = "scheduler"
                continue
            if not states or any(
                row.get("state", "").split(" ", 1)[0] != "COMPLETED"
                or row.get("exit_code") != "0:0"
                for row in states.values()
            ):
                raise ValueError("upstream_scheduler_failed")

            # Older checkpoints mixed submission settings and overrides. Only
            # the first stage may inherit the branch's explicit review patch.
            patch = {} if index else branch.get("review_overrides")
            if patch is None:
                patch = branch["context"].get("scientific_spec", {})
                if patch == (record.get("context") or {}).get("scientific_spec"):
                    patch = {}
            args["scientific_spec"] = vasp_review_spec(record, {"scientific_spec": patch})
            if not branch.get("source_dir"):
                from chem_compute_ops.retained_collection import load_retained_vasp_collection
                from chem_compute_vasp.calculation_analysis import resolve_scientific_method
                from project_layout import allocate_run

                scientific_spec = args.get("scientific_spec") or {}
                method = resolve_scientific_method(scientific_spec)
                artifact_names = ["INCAR", "POSCAR", "KPOINTS", "OUTCAR"]
                if current["stage"] == "relax":
                    artifact_names.append("CONTCAR")
                if scientific_spec.get("require_vasprun_xml") or (method and method["require_vasprun_xml"]):
                    artifact_names.append("vasprun.xml")
                retained = load_retained_vasp_collection(args)
                if retained and set(artifact_names) <= {
                    item["name"] for item in retained[2]["artifacts"]
                }:
                    source = retained[0]
                else:
                    source = Path(allocate_run({k: v for k, v in args.items()
                                                if k not in {"workdir", "local_bundle_dir"}})["local"])
                    collected = facade["collect"](
                        {**args, "local_dir": str(source), "artifact_names": artifact_names}
                    )
                    if collected.get("status") != "collected":
                        raise ValueError("stage_collection_failed")
                    for name in ("INCAR", "POSCAR", "KPOINTS"):
                        expected = record.get("input_identity", {}).get(name, {}).get("sha256")
                        if (
                            not expected
                            or hashlib.sha256((source / name).read_bytes()).hexdigest() != expected
                        ):
                            raise ValueError("collected_input_identity_mismatch:" + name)
                branch["source_dir"] = str(source)
                branch["source_attempt"] = attempt
                atomic_json(directory / "state.json", state)
            args.update(source_dir=branch["source_dir"], stage=current["stage"])
            if index == len(stages) - 1:
                result = task_tools["vasp_assess"](args)
                branch.update(
                    status="completed" if result.get("status") == "accepted" else "blocked",
                    result=result,
                )
                branch["wait_reason"] = None
                state["last_progress_at"] = time.time()
                continue
            following = stages[index + 1]
            if (directory / "pause-submissions").exists():
                branch["wait_reason"] = "submissions_paused"
                continue
            branch["status"] = "advancing"
            atomic_json(directory / "state.json", state)
            if (directory / "stop").exists() or time.time() >= state["deadline"]:
                branch["status"] = "waiting"
                continue
            # Hydration restores the current job's submission settings. They
            # must not impose its Slurm dependency on the next stage.
            args.pop("scheduler_dependency", None)
            result = task_tools["advance"](
                {
                    **args,
                    "new_task_id": following["task_id"],
                    "new_remote_workdir": following["remote_workdir"],
                    "stage_incar_overrides": following["stage_incar_overrides"],
                    **{
                        key: following[key]
                        for key in ("parameter_reasons", "vasp_version")
                        if key in following
                    },
                    "submit_next": True,
                }
            )
            branch["last_advance"] = result
            if (result.get("submission_performed") is not True or result.get("submission_uncertain")
                    or result.get("next_action") == "reconcile"):
                raise ValueError(
                    "stage_advance_not_confirmed:"
                    + str(result.get("blockers", result.get("status")))
                )
            next_record = latest_task({**args, "task_id": following["task_id"]})
            _confirm_successor(branch, record, next_record, result.get("submission") or {})
            state["last_progress_at"] = time.time()
        except Exception as exc:
            branch.update(status="blocked", error=str(exc), wait_reason="branch_failure")
            state["last_progress_at"] = time.time()
        state["heartbeat"] = time.time()
        atomic_json(directory / "state.json", state)
    state["status"] = (
        "completed"
        if all(branch["status"] == "completed" for branch in state["branches"])
        else "finished_with_blocks"
        if all(branch["status"] in {"blocked", "completed"} for branch in state["branches"])
        else "running"
    )
    return state


def research_workflow_rows(arguments):
    from chem_compute_ops.research_plan_store import ResearchPlanStore

    plan_ids = arguments["plan_ids"]
    concurrency = arguments.get("max_concurrent_plans", 6)
    if (
        not isinstance(plan_ids, list) or not 1 <= len(plan_ids) <= 2000
        or any(not isinstance(plan_id, str) for plan_id in plan_ids)
        or len(set(plan_ids)) != len(plan_ids)
        or type(concurrency) is not int or not 1 <= concurrency <= 6
    ):
        raise ValueError("bounded_exact_research_plan_list_required")
    store = ResearchPlanStore(arguments["project_root"])
    rows = []
    for plan_id in plan_ids:
        plan = store.read(plan_id)
        if not plan or plan.get("execution_backend") != "queue" or not isinstance(plan.get("latest_receipt"), dict):
            raise ValueError("workflow_requires_enqueued_research_plan:" + plan_id)
        rows.append({
            "plan_id": plan_id, "plan_content_sha256": plan["plan_content_sha256"],
            "status": "waiting", "wait_reason": "queued_recipe",
        })
    return rows


def recipe_batch_rows(arguments):
    from chem_compute_campaign.workflow_recipe_registry import (
        get_default_workflow_recipe_registry,
        validate_recipe_inputs,
    )

    batch = arguments["recipe_batch"]
    concurrency = arguments.get("max_concurrent_plans", 6)
    if (
        not isinstance(batch, dict) or set(batch) - {"recipe_id", "shared_inputs", "items", "research_question"}
        or not isinstance(batch.get("shared_inputs", {}), dict)
        or not isinstance(batch.get("items"), list) or not 1 <= len(batch["items"]) <= 2000
        or type(concurrency) is not int or not 1 <= concurrency <= 6
    ):
        raise ValueError("bounded_recipe_batch_required")
    registry = get_default_workflow_recipe_registry()
    rows, seen = [], set()
    project_root = str(Path(arguments["project_root"]).resolve())

    def reject_secrets(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if any(part in str(key).lower() for part in ("password", "secret", "credential", "ticket", "token")):
                    raise ValueError("workflow_secret_input_not_persistable")
                reject_secrets(item)
        elif isinstance(value, list):
            for item in value:
                reject_secrets(item)

    reject_secrets(batch)
    for index, item in enumerate(batch["items"]):
        if not isinstance(item, dict):
            raise ValueError("recipe_batch_item_invalid")
        inputs = {**batch.get("shared_inputs", {}), **item}
        recipe = registry.recipe(batch.get("recipe_id"), mode="execute", inputs=inputs)
        validate_recipe_inputs(recipe, inputs)
        encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
        identity = hashlib.sha256(encoded.encode()).hexdigest()
        if identity in seen:
            raise ValueError("duplicate_recipe_batch_item")
        seen.add(identity)
        group = inputs.get("group") or {}
        label = group.get("comparison_group") or f"item-{index + 1}"
        question = str(batch.get("research_question") or "Execute the explicit calculation recipe batch") + ": " + str(label)
        branch_ref, question_ref = "branch-" + identity[:24], "question-" + identity[:24]
        request = {
            "project_root": project_root, "research_question": question,
            "available_resources": {"project_root": project_root, **(inputs.get("execution", {}).get("resources") or {})},
            "recipe_id": recipe.recipe_id, "recipe_inputs": inputs,
            "execution_backend": "queue", "branch_ref": branch_ref,
            "scope_manifest": {"branches": [{
                "branch_ref": branch_ref, "research_question_ref": question_ref,
                "question": question, "required": True,
            }]},
        }
        data = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        rows.append({
            "branch_id": "recipe-" + identity[:24], "request": request,
            "request_sha256": hashlib.sha256(data).hexdigest(),
            "status": "waiting", "wait_reason": "recipe_initialization",
        })
    return rows


def _queue_result_summary(plan, receipt):
    """Use the same evidence for a fresh advance and an already completed plan."""
    summary = {key: receipt[key] for key in (
        "status", "plan_id", "objective_ref", "branch_ref", "resume_token",
        "stage_bindings", "blockers", "failure_observations", "next_action",
        "next_action_handoffs", "qualification_ceiling",
    ) if key in receipt}
    if plan.get("objective_ref"):
        summary["objective_ref"] = plan["objective_ref"]
    if branch_ref := (plan.get("planning_context") or {}).get("branch_ref"):
        summary["branch_ref"] = branch_ref
    summary["scientific_qualification_passed"] = any(
        row.get("scientific_qualification_passed") is True for row in receipt.get("stage_receipts", [])
    )
    return summary


def advance_research_branch(directory, state, branch):
    from chem_compute_campaign.workflow_recipe_registry import get_default_workflow_recipe_registry
    from chem_compute_core.execution_mode import execution_mode_scope
    from chem_compute_ops.research_plan_store import ResearchPlanStore
    from mcp_research_tools import chem_compute_research_continue, chem_compute_research_orchestrate

    try:
        if "plan_id" not in branch:
            if (directory / "stop").exists() or time.time() >= state["deadline"]:
                return {**branch, "wait_reason": "workflow_stopping"}
            request = branch["request"]
            data = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            if hashlib.sha256(data).hexdigest() != branch["request_sha256"]:
                raise ValueError("workflow_recipe_request_identity_mismatch")
            with execution_mode_scope(state["execution_mode"]):
                result = chem_compute_research_orchestrate({**request, "execute": True, "dispatch_limit": 0})
            plan_id = result.get("plan_id")
            plan = ResearchPlanStore(state["project_root"]).read(plan_id) if isinstance(plan_id, str) else None
            if result.get("status") not in {"waiting", "completed"} or not plan:
                return {**branch, "status": "blocked", "wait_reason": "recipe_initialization_failed", "result": result}
            return {
                **branch, "plan_id": plan_id, "plan_content_sha256": plan["plan_content_sha256"],
                "status": result["status"], "last_observed_at": time.time(),
                "wait_reason": None if result["status"] == "completed" else "queued_recipe",
                **({"result": _queue_result_summary(plan, result)} if result["status"] == "completed" else {}),
            }
        plan = ResearchPlanStore(state["project_root"]).read(branch["plan_id"])
        if not plan or plan["plan_content_sha256"] != branch["plan_content_sha256"]:
            raise ValueError("workflow_research_plan_identity_mismatch")
        latest = plan.get("latest_receipt") or {}
        if latest.get("status") != "waiting":
            return {
                **branch, "status": "completed" if latest.get("status") == "completed" else "blocked",
                "wait_reason": None if latest.get("status") == "completed" else "research_reconciliation_required",
                "result": _queue_result_summary(plan, latest) if latest.get("status") == "completed" else latest,
            }
        recipe = get_default_workflow_recipe_registry().recipe(plan["recipe_id"], mode="execute", inputs=plan.get("recipe_inputs") or {})
        tasks = latest.get("queue_tasks") or []
        completed = {task["spec"]["task_id"] for task in tasks if task["state"] == "completed"}
        ready = [task for task in tasks if task["state"] in {"ready", "pending"} and set(task["spec"].get("depends_on_task_ids") or []) <= completed]
        paused_stages = {
            stage.stage_id: "submissions_paused" if stage.stage_kind == "submit" else "local_operations_paused"
            for stage in recipe.stages
            if (stage.stage_kind == "submit" and (directory / "pause-submissions").exists())
            or (stage.side_effect_level == "process_execution" and (directory / "pause-local").exists())
        }
        for task in ready:
            reason = paused_stages.get(task["spec"]["node_id"])
            if reason:
                return {**branch, "wait_reason": reason}
        # Re-observing a waiting predecessor can make a paused child ready in
        # the same advance call. Use observation-only dispatch=0 whenever any
        # unfinished paused stage exists, so it cannot slip through the gate.
        observation_only = any(
            task["state"] != "completed" and task["spec"]["node_id"] in paused_stages
            and any(
                parent["state"] in {"running", "dispatched"}
                for parent in tasks
                if parent["spec"]["task_id"] in (task["spec"].get("depends_on_task_ids") or [])
            )
            for task in tasks
        )
        with execution_mode_scope(state["execution_mode"]):
            if (directory / "stop").exists() or time.time() >= state["deadline"]:
                return {**branch, "wait_reason": "workflow_stopping"}
            result = chem_compute_research_continue({
                "project_root": state["project_root"], "plan_id": branch["plan_id"],
                "resume_token": latest.get("resume_token"), "execute": True,
                "dispatch_limit": 0 if observation_only else 1,
            }, observe_only=observation_only)
        return {
            **branch, "status": "waiting" if result.get("status") == "waiting" else "completed" if result.get("status") == "completed" else "blocked",
            "wait_reason": "paused_future_stage" if observation_only else "queued_recipe" if result.get("status") == "waiting" else None,
            "last_observed_at": time.time(),
            "result": _queue_result_summary(plan, result),
        }
    except Exception as exc:
        return {**branch, "status": "blocked", "wait_reason": "branch_failure", "error": str(exc)}


def tick_research(directory, state, *, advance=advance_research_branch):
    if (directory / "stop").exists() or time.time() >= state["deadline"]:
        state["status"] = "stopped" if (directory / "stop").exists() else "expired"
        return state
    state["heartbeat"] = time.time()
    pending = [index for index, branch in enumerate(state["branches"]) if branch["status"] not in {"completed", "blocked"}]
    state["active_operations"] = []
    # Each plan advances once per poll; refill free slots without waiting for
    # unrelated slower plans, while keeping no more than six adapters active.
    start = state.get("next_branch_index", 0)
    pending.sort(key=lambda index: (index - start) % max(len(state["branches"]), 1))
    selected = iter(pending)
    with ThreadPoolExecutor(max_workers=state["max_concurrent_plans"]) as pool:
        futures = {}

        def refill():
            while len(futures) < state["max_concurrent_plans"]:
                if (directory / "stop").exists() or time.time() >= state["deadline"]:
                    return
                index = next(selected, None)
                if index is None:
                    return
                branch = state["branches"][index]
                state["active_operations"].append({"branch_id": branch.get("branch_id", branch.get("plan_id")), "plan_id": branch.get("plan_id"), "started_at": time.time()})
                futures[pool.submit(advance, directory, state, dict(state["branches"][index]))] = index
                state["next_branch_index"] = (index + 1) % len(state["branches"])

        refill()
        atomic_json(directory / "state.json", state)
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in finished:
                index = futures.pop(future)
                previous = state["branches"][index]
                try:
                    updated = future.result()
                except Exception as exc:
                    updated = {**previous, "status": "blocked", "wait_reason": "branch_failure", "error": str(exc)}
                state["branches"][index] = updated
                if updated.get("result") != previous.get("result") or updated["status"] != previous["status"] or updated.get("plan_id") != previous.get("plan_id"):
                    state["last_progress_at"] = time.time()
                state["active_operations"] = [row for row in state["active_operations"] if row["branch_id"] != previous.get("branch_id", previous.get("plan_id"))]
            refill()
            atomic_json(directory / "state.json", state)
    statuses = {branch["status"] for branch in state["branches"]}
    state["status"] = "completed" if statuses <= {"completed"} else "finished_with_blocks" if statuses <= {"completed", "blocked"} else "running"
    return state


def service_heartbeat(directory, stop, state):
    while not stop.is_set():
        atomic_json(directory / "heartbeat.json", {
            "pid": os.getpid(), "observed_at": time.time(),
            "computation_processes": worker_process_snapshot(),
            "active_operations": list(state.get("active_operations", [])),
        })
        stop.wait(5)


def worker_process_snapshot(*, executor=subprocess.run):
    """Observe only this lock-owning worker's descendants, never persist argv."""
    if os.name == "nt":
        return {"status": "unknown", "processes": [], "reason": "process_observer_unavailable"}
    try:
        result = executor(
            ["ps", "-ww", "-axo", "pid=,ppid=,%cpu=,etime=,command="],
            capture_output=True, text=True, timeout=2,
        )
        if result.returncode != 0:
            raise ValueError("ps_failed")
        rows = {}
        for line in result.stdout.splitlines():
            values = line.split(None, 4)
            if len(values) != 5 or not values[0].isdecimal() or not values[1].isdecimal():
                continue
            try:
                argv = shlex.split(values[4])
                program = Path(argv[0]).name if argv else "unknown"
                cpu = float(values[2])
            except (ValueError, IndexError):
                continue
            role = "local_mlip" if any(Path(arg).name in {"local_mlip_worker.py", "local_worker.py"} for arg in argv) else "ssh" if program in {"ssh", "scp", "sftp"} else "other"
            rows[int(values[0])] = {
                "pid": int(values[0]), "ppid": int(values[1]), "cpu_percent": cpu,
                "elapsed": values[3], "program": program, "role": role,
            }
        owned = {os.getpid()}
        for _ in range(32):
            found = {pid for pid, row in rows.items() if row["ppid"] in owned and pid not in owned}
            if not found:
                break
            owned.update(found)
        processes = [row for pid, row in rows.items() if pid in owned and pid != os.getpid() and row["program"] != "ps"]
        return {"status": "observed", "observed_at": time.time(), "processes": processes}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"status": "unknown", "processes": [], "reason": "process_observation_failed"}


def _local_control_processes(*, executor=subprocess.run, pid=None):
    options = ["-p", str(pid)] if pid is not None else ["-A"]
    result = executor(
        ["ps", "-ww", *options, "-o", "pid=,ppid=,uid=,lstart=,command="],
        capture_output=True, text=True, timeout=2,
    )
    if result.returncode not in {0, 1}:
        raise ValueError("local_process_observation_failed")
    rows = {}
    for line in result.stdout.splitlines():
        values = line.split(None, 8)
        if len(values) != 9 or not all(value.isdecimal() for value in values[:3]):
            continue
        rows[int(values[0])] = {
            "pid": int(values[0]), "ppid": int(values[1]), "uid": int(values[2]),
            "started_at": " ".join(values[3:8]), "argv": shlex.split(values[8]),
        }
    return rows


def _local_control_cwd(pid, *, executor=subprocess.run):
    proc = Path(f"/proc/{pid}/cwd")
    if proc.exists():
        return proc.resolve()
    result = executor(
        ["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
        capture_output=True, text=True, timeout=2,
    )
    values = [line[1:] for line in result.stdout.splitlines() if line.startswith("n/")]
    if result.returncode or len(values) != 1:
        raise ValueError("worker_directory_not_verified")
    return Path(values[0]).resolve()


def stop_local_operations(directory, *, execute, executor=subprocess.run, signal_process=os.kill):
    """Stop only exact known local worker scripts beneath the verified batch worker."""
    if os.name == "nt":
        return {"status": "unsupported", "blockers": ["local_process_control_unavailable"], "side_effects_executed": False}
    if execute:
        (directory / "pause-local").touch(exist_ok=True)
    try:
        from chem_compute_ml import local_runtime

        process = json.loads((directory / "process.json").read_text())
        worker_pid = process["pid"]
        if type(worker_pid) is not int or worker_pid <= 1:
            raise ValueError("worker_process_identity_invalid")
        rows = _local_control_processes(executor=executor)
        worker = rows.get(worker_pid)
        if worker is None:
            return {"status": "idle", "processes": [], "side_effects_executed": False, "local_operations_paused": execute}
        argv = worker["argv"]
        if (
            worker["uid"] != os.getuid() or directory.stat().st_uid != os.getuid()
            or len(argv) != 3 or Path(argv[1]).resolve() != Path(__file__).resolve()
            or Path(argv[2]).resolve() != directory.resolve()
            or _local_control_cwd(worker_pid, executor=executor) != directory.resolve()
        ):
            raise ValueError("worker_process_identity_mismatch")
        allowed_scripts = {
            Path(__file__).with_name("local_mlip_worker.py").resolve(),
            Path(local_runtime.__file__).with_name("local_worker.py").resolve(),
        }

        def owned_local(row, table):
            argv = row["argv"]
            if row["uid"] != os.getuid() or len(argv) != 3 or argv[1] != "-I" or Path(argv[2]).resolve() not in allowed_scripts:
                return False
            parent = row["ppid"]
            for _ in range(32):
                if parent == worker_pid:
                    return True
                ancestor = table.get(parent)
                if ancestor is None or ancestor["uid"] != os.getuid():
                    return False
                parent = ancestor["ppid"]
            return False

        selected = [row for row in rows.values() if owned_local(row, rows)]
        outcomes = []
        for row in selected:
            outcome = {key: row[key] for key in ("pid", "ppid", "started_at")}
            if not execute:
                outcomes.append({**outcome, "status": "planned"})
                continue
            # Re-read both start identity and the complete parent chain directly
            # before a single-PID signal; never signal an unverified process group.
            current = _local_control_processes(executor=executor)
            candidate = current.get(row["pid"])
            if candidate is None:
                outcomes.append({**outcome, "status": "already_exited"})
            elif current.get(worker_pid) != worker or candidate != row or not owned_local(candidate, current):
                outcomes.append({**outcome, "status": "blocked", "blockers": ["local_process_identity_changed"]})
            else:
                try:
                    if _local_control_cwd(worker_pid, executor=executor) != directory.resolve():
                        raise ValueError("worker_directory_changed")
                    signal_process(row["pid"], signal.SIGTERM)
                    outcomes.append({**outcome, "status": "signal_requested", "signal": "SIGTERM"})
                except ProcessLookupError:
                    outcomes.append({**outcome, "status": "already_exited"})
                except (OSError, ValueError) as exc:
                    outcomes.append({**outcome, "status": "blocked", "blockers": [str(exc)]})
        result = {
            "status": "partial" if any(row["status"] == "blocked" for row in outcomes) else "stop_requested" if execute else "planned",
            "processes": outcomes, "local_operations_paused": execute,
            "side_effects_executed": any(row["status"] == "signal_requested" for row in outcomes),
            "running_jobs_cancelled": False,
        }
        if execute:
            atomic_json(directory / f"local-control-{time.time_ns()}.json", result)
        return result
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        return {"status": "blocked", "blockers": [str(exc)], "side_effects_executed": False, "local_operations_paused": execute}


def run(directory):
    # Internal source worker; public control is the project workflow MCP tool.
    with worker_lock(directory):
        atomic_json(directory / "process.json", {
            "pid": os.getpid(), "started_at": time.time(),
            "launch_id": os.environ.pop("CHEM_COMPUTE_WORKFLOW_LAUNCH_ID", None),
        })
        _run_locked(directory)


def _run_locked(directory):
    from mcp_execution_ports import run_process, run_remote_process
    from project_host import project_task_tools, shared_project_action

    facade = {
        action: (lambda arguments, action=action: shared_project_action(
            action, arguments, executor=run_remote_process, transfer=run_process
        ))
        for action in ("prepare", "submit", "collect")
    }
    tools = {
        tool.name.removeprefix("chem_compute_project_"): tool.handler
        for tool in project_task_tools(run_remote_process, facade=facade)
    }
    state = json.loads((directory / "state.json").read_text())
    if source_fingerprint() != state["source_sha256"]:
        state.update(status="blocked", error="worker_source_changed")
        atomic_json(directory / "state.json", state)
        return
    stop_heartbeat = threading.Event()
    heartbeat = threading.Thread(target=service_heartbeat, args=(directory, stop_heartbeat, state), daemon=True)
    heartbeat.start()
    try:
        while True:
            state = tick(directory, state, facade, tools)
            atomic_json(directory / "state.json", state)
            if state["status"] != "running":
                _record_workflow_completion(directory, state)
                return
            for _ in range(state["poll_seconds"]):
                if (directory / "stop").exists() or time.time() >= state["deadline"]:
                    break
                time.sleep(1)
    finally:
        stop_heartbeat.set()
        heartbeat.join(timeout=1)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
