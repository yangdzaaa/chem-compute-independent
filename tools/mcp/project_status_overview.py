"""Bounded read-only VASP overviews from recorded bindings or an explicit job map."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import posixpath
import re
import tempfile
import time
import uuid
from collections import Counter
from contextlib import ExitStack, nullcontext
from datetime import UTC, datetime
from pathlib import Path

from chem_compute_core.execution_mode import (
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.project_task_store import read_task_authority_page, selected_latest_tasks
from chem_mcp_shared import (
    normalize_remote_target,
    remote_project_root_for_target,
    remote_read_path_blocker,
    snapshot_connection_scope,
)
from mcp_identity import runtime_server_version
from mcp_lifecycle_status import job_progress_summary as _summary
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION
from mcp_project_context import _project_facade_resolve_local_path, normalize_engine_name
from mcp_router_call import lifecycle_delegate_tool
from project_monitor_control import background_monitor_control
from project_monitor_values import _json_bytes, _parse_utc_timestamp
from project_status_overview_evidence import SnapshotRows, local_vasp_status, status_row
from quantum_job_status import _PENDING, _RUNNING


def _project_records(args):
    project = str(Path(args["project_root"]).resolve())
    engine = args.get("engine", "vasp")
    query = {"project_root": args["project_root"], "engine": engine}
    if wanted := args.get("task_ids"):
        for offset in range(0, len(wanted), 100):
            batch = wanted[offset : offset + 100]
            records = selected_latest_tasks(dict(query, task_ids=batch))
            for task, record in zip(batch, records, strict=True):
                context = (record or {}).get("context") or {}
                if not record or normalize_engine_name(context.get("engine", "vasp")) != engine:
                    continue
                if record.get("project_root") != project or record.get("task_id") != task:
                    raise ValueError("task_record_project_or_identity_mismatch")
                yield record
        return
    while True:
        page = read_task_authority_page(query, limit=250)
        for entry in page["entries"]:
            record = entry["payload"].get("record") or {}
            if record.get("project_root") != project:
                raise ValueError("task_record_project_mismatch")
            yield record
        if not page["has_more"]:
            break
        query["cursor"] = page["next_cursor"]


def _bindings(args):
    target = args.get("target")
    root = args.get("remote_root")
    paths = {}
    names = {}
    revisions = {}
    monitors = {}
    skipped = []
    if "expected_jobs" in args:
        paths = dict(args["expected_jobs"])
    elif "manifest_path" in args:
        project = Path(args["project_root"]).resolve()
        file, error = _project_facade_resolve_local_path(
            args["manifest_path"], project_root=project, field="manifest_path"
        )
        if error or not file or file.suffix.lower() != ".tsv":
            raise ValueError("project_receipt_tsv_required")
        with file.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                job = row["job_id"]
                if job in paths:
                    raise ValueError("duplicate_manifest_job_id")
                paths[job] = row["workdir"]
    else:
        for record in _project_records(args):
            context = record.get("context") or {}
            jobs = record.get("job_ids") or []
            task = record["task_id"]
            if (
                record.get("submission_uncertain")
                or len(jobs) != 1
                or not context.get("remote_workdir")
                or not context.get("target")
            ):
                skipped.append(task)
                continue
            if target and normalize_remote_target(context["target"]) != normalize_remote_target(
                target
            ):
                raise ValueError("mixed_target_select_task_ids")
            target = context["target"]
            saved = context.get("remote_root")
            if saved and root and root.rstrip("/") != saved.rstrip("/"):
                raise ValueError("task_remote_root_mismatch")
            root = root or saved
            job = str(jobs[0])
            if job in paths:
                raise ValueError("duplicate_task_job_binding")
            paths[job] = context["remote_workdir"]
            names[job] = task
            revisions[job] = (record.get("input_revision"), context.get("submission_ref"))
            monitor_id = (record.get("background_monitor") or {}).get("monitor_id")
            if monitor_id:
                monitors[job] = monitor_id
        skipped.extend(sorted(set(args.get("task_ids", [])) - set(names.values()) - set(skipped)))
    if not paths and not (args.get("since_token") and args.get("status_scope") == "project"):
        raise ValueError("no_job_bindings_use_expected_jobs_or_manifest_path")
    target = normalize_remote_target(target)
    root = root or remote_project_root_for_target(target)[0]
    if not root or not root.strip("/") or ".." in root.split("/") or not root.startswith("/"):
        raise ValueError("remote_root_required_for_status_overview")
    for job, path in paths.items():
        if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job) or not path or not path.strip():
            raise ValueError("invalid_job_binding")
        path = posixpath.join(root, path)
        blocker = remote_read_path_blocker(path, remote_root=root)
        if blocker or path != path.strip() or any(c in path for c in "\r\n"):
            raise ValueError(blocker or "invalid_job_directory")
        paths[job] = posixpath.normpath(path)
    if len(set(paths.values())) != len(paths):
        raise ValueError("duplicate_workdir_select_current_attempt")
    return target, root, paths, names, revisions, monitors, skipped


def _age(stamp):
    observed = _parse_utc_timestamp(stamp)
    return (datetime.now(UTC) - observed).total_seconds() if observed else None


def _unknown(job, path, reason):
    return dict(job_id=job, workdir=path, status="unknown", identity="unknown", warnings=[reason])


def _transport_gap(issue):
    return issue in {
        "timed_out",
        "timeout",
        "remote_unreachable",
        "overview_deadline_exceeded",
    } or issue.endswith(("_remote_unreachable", "_timeout"))


def _monitor(args):
    selector = dict(project_root=args["project_root"], monitor_id=args["monitor_id"])
    state = background_monitor_control(dict(selector, action="status"), read_only=True)
    if state["monitor"].get("project_root") != str(Path(args["project_root"]).resolve()):
        raise ValueError("monitor_project_mismatch")
    settings = state["monitor"]["settings"]
    kind = settings.get("monitor_kind", "vasp")
    if kind not in {"vasp", "slurm"} or (kind == "vasp" and args["engine"] != "vasp"):
        raise ValueError("monitor_engine_mismatch")
    if args.get("target") and normalize_remote_target(args["target"]) != settings["target"]:
        raise ValueError("monitor_target_mismatch")
    if args.get("remote_root") and args["remote_root"] != settings.get("remote_root"):
        raise ValueError("monitor_root_mismatch")
    ref = state["latest_snapshot_ref"]
    receipt = background_monitor_control(
        dict(selector, action="snapshot", snapshot_ref=ref), read_only=True
    )
    snapshot = receipt["snapshot"]
    if snapshot.get("target") != settings["target"]:
        raise ValueError("monitor_snapshot_target_mismatch")
    lookup = (snapshot.get("jobs") or {}).get("lookup_by_job", {})
    index = SnapshotRows(snapshot)
    rows = []
    expected = set(settings.get("workdirs") or [])
    stamp = snapshot.get("observed_at")
    for job in settings["job_ids"]:
        path = (lookup.get(job) or {}).get("WorkDir")
        if path and (path in expected if kind == "vasp" else posixpath.isabs(path)):
            row = index.summary(
                _summary,
                job,
                path,
                include_progress=kind == "vasp" and args.get("include_progress", True),
            )
            if kind == "slurm":
                row["identity_scope"] = "scheduler_allocation_only"
            rows.append(row)
        else:
            rows.append(
                dict(_unknown(job, None, "monitor_job_directory_unconfirmed"), observed_at=stamp)
            )
    heartbeat = state.get("worker_heartbeat") or {"status": "unknown"}
    issues = []
    monitor_status = state["monitor"].get("status")
    age = _age(stamp)
    expected_window = heartbeat.get("expected_within_seconds")
    if monitor_status in {"active", "running", "starting"}:
        if heartbeat.get("status") == "overdue":
            issues.append("monitor_heartbeat_overdue")
        elif heartbeat.get("status") != "recent":
            issues.append("monitor_heartbeat_unverified")
        if age is not None and type(expected_window) is int and age > expected_window:
            issues.append("monitor_snapshot_overdue")
    if monitor_status in {"failed", "interrupted"}:
        issues.append("monitor_worker_" + monitor_status)
    if age is None or age < 0:
        issues.append("monitor_snapshot_time_unverified")
    if snapshot.get("status") in {"partial", "failed", "blocked"}:
        issues.append("monitor_snapshot_incomplete")
    return dict(
        source="monitor",
        freshness="historical",
        target=settings["target"],
        observed_at=stamp,
        age_seconds=age,
        worker_heartbeat=heartbeat,
        monitor_status=monitor_status,
        monitor_kind=kind,
        snapshot_ref=ref,
        snapshot_sha256=receipt.get("snapshot_sha256"),
        jobs=rows,
        issues=issues,
    )


def _include_monitor_health(args, target, rows, *, include_evidence=False):
    project = str(Path(args["project_root"]).resolve()) if args.get("project_root") else None
    health_by_id = {}
    for row in rows:
        monitor_id = row.pop("monitor_id", None)
        if args.get("monitor_id") or row.get("identity") != "matched" or row.get("monitor_health"):
            continue
        if not monitor_id or not project:
            row["monitor_health"] = {"status": "unknown", "reason": "no_recorded_monitor_binding"}
            continue
        if monitor_id not in health_by_id:
            try:
                health_by_id[monitor_id] = background_monitor_control(
                    dict(action="status", monitor_id=monitor_id, project_root=project),
                    read_only=True,
                )
            except (KeyError, TypeError, ValueError, OSError):
                health_by_id[monitor_id] = {}
        state = health_by_id[monitor_id]
        monitor = state.get("monitor") or {}
        settings = monitor.get("settings") or {}
        if (
            monitor.get("project_root") != project
            or settings.get("target") != target
            or row["job_id"] not in (settings.get("job_ids") or [])
            or (
                settings.get("monitor_kind", "vasp") == "vasp"
                and row["workdir"] not in (settings.get("workdirs") or [])
            )
        ):
            row["monitor_health"] = {"status": "unknown", "reason": "monitor_binding_unverified"}
            continue
        row["monitor_health"] = dict(
            state.get("worker_heartbeat") or {"status": "unknown"},
            monitor_id=monitor_id,
            worker_status=monitor.get("status"),
        )
        if (
            include_evidence
            and settings.get("monitor_kind", "vasp") == "vasp"
            and monitor.get("status") in {"running", "active"}
            and row.get("allocation_epoch")
            and row["status"] == "running"
            and (row.get("numerical_evidence") or {}).get("missing")
            and row["monitor_health"]["status"] == "recent"
        ):
            _recent_monitor_evidence(row, state, target, args["project_root"], monitor_id)


def _recent_monitor_evidence(row, state, target, project, monitor_id):
    try:
        receipt = background_monitor_control(
            dict(
                project_root=project,
                monitor_id=monitor_id,
                action="snapshot",
                snapshot_ref=state["latest_snapshot_ref"],
            ),
            read_only=True,
        )
        snapshot = receipt["snapshot"]
        age = _age(snapshot.get("observed_at"))
        window = row["monitor_health"].get("expected_within_seconds")
        if (
            snapshot.get("target") != target
            or age is None
            or type(window) is not int
            or not 0 <= age <= window
        ):
            return
        saved = SnapshotRows(snapshot).summary(_summary, row["job_id"], row["workdir"])
    except (KeyError, TypeError, ValueError, OSError):
        return
    evidence = saved.get("numerical_evidence") or {}
    if (
        saved["identity"] == "matched"
        and row["allocation_epoch"] == saved.get("allocation_epoch")
        and evidence.get("active_max_force_ev_per_ang") is not None
    ):
        row["numerical_evidence"] = dict(
            evidence,
            observed_at=saved["observed_at"],
            snapshot_sha256=receipt.get("snapshot_sha256"),
        )


def _live(args, target, root, paths, *, resume=None):
    stamp = resume["observed_at"] if resume else datetime.now(UTC).isoformat()
    deadline = time.monotonic() + args.get("timeout_seconds", 60)
    engine = args.get("engine", "vasp")
    progress = args.get("include_progress", True) and engine == "vasp"
    issues = []
    timings = Counter()
    reads = 0

    def fetch(tool, **kw):
        nonlocal reads
        remaining = math.ceil(deadline - time.monotonic())
        if remaining < 1:
            issues.append("overview_deadline_exceeded")
            return {}
        started = time.monotonic()
        reads += 1
        try:
            response = lifecycle_delegate_tool(
                server="remote-cluster",
                tool=tool,
                arguments=dict(
                    target=target,
                    execution_mode=args["execution_mode"],
                    timeout_seconds=min(300, remaining),
                    **kw,
                ),
            )
        except (TimeoutError, ConnectionError) as exc:
            issues.append(
                tool + ("_timeout" if isinstance(exc, TimeoutError) else "_remote_unreachable")
            )
            return {}
        finally:
            timings[tool] += round(time.monotonic() - started, 3)
        result = response.get("result") or {}
        if not result or result.get("status") in (
            "failed",
            "timeout",
            "BLOCK",
            "blocked",
            "error",
            "remote_unreachable",
            "permission_denied",
        ):
            issues.append(
                (response.get("error") or {}).get("code")
                or tool + "_" + str(result.get("status") or "unavailable")
            )
            if result.get("status") == "failed" and (
                result.get("deadline_exceeded")
                or result.get("failure_class") == "timeout"
                or (result.get("execution") or {}).get("failure_class") == "timeout"
            ):
                issues.append("timed_out")
            return {}
        if result.get("status") in {"partial", "parse_warning"}:
            issues.append(tool + "_partial")
        if result.get("target") and normalize_remote_target(result["target"]) != target:
            issues.append(tool + "_target_mismatch")
            return {}
        return result

    rows = {}
    active = []
    absent = []
    if resume:
        rows = {row["job_id"]: dict(row) for row in resume["jobs"]}
        active, absent = [list(resume["pending_batches"][key]) for key in ("active", "absent")]
    elif len(paths) > 32:
        queue = fetch(
            "remote_slurm_queue",
            own_jobs_only=True,
            workdir_prefix=root.rstrip("/") + "/",
            **(
                {"accounting_job_ids": list(paths)}
                if len(paths) <= 2048 and len(",".join(paths)) <= 16000
                else {}
            ),
        )
        if queue.get("completeness") != "complete":
            issues.append("queue_incomplete")
        for row in queue.get("jobs", []):
            job = row["job_id"]
            if job not in paths:
                continue
            path = paths[job]
            if job in rows or row.get("workdir") != path:
                rows[job] = {
                    **_unknown(job, path, "duplicate_or_mismatched_job"),
                    "identity": "mismatch",
                    "observed_at": stamp,
                    "scheduler_source": "slurm_queue",
                }
                continue
            state = row.get("state") or "UNKNOWN"
            status = (
                "running" if state in _RUNNING else "pending" if state in _PENDING else "unknown"
            )
            rows[job] = dict(
                job_id=job,
                workdir=path,
                status=status,
                scheduler_state=state,
                identity="matched",
                reason=row.get("reason"),
                dependency_status=row.get("dependency_status"),
                dependency=row.get("dependency"),
                partition=row.get("partition"),
                elapsed=row.get("time"),
                observed_at=stamp,
                scheduler_source="slurm_queue",
                progress_status="unavailable"
                if progress and status == "running"
                else "not_requested",
            )
            if status == "unknown":
                rows[job]["warnings"] = ["scheduler_state_requires_confirmation"]
        for job in paths:
            if job not in rows:
                account = queue.get("terminal_allocations", {}).get(job)
                if (
                    account
                    and queue.get("completeness") == "complete"
                    and account.get("WorkDir") == paths[job]
                    and account.get("JobId") == job
                ):
                    item = SnapshotRows(
                        {
                            "status": queue["status"],
                            "target": target,
                            "observed_at": stamp,
                            "transport_receipt": queue.get("execution"),
                            "queue": {"completeness": "complete", "jobs": []},
                            "jobs": {"lookup_by_job": {job: account}},
                        }
                    ).summary(_summary, job, paths[job], include_progress=False)
                    if item["identity"] == "matched" and item.get("scheduler_terminal_confirmed"):
                        item.update(progress_status="not_requested", detail_source="sacct")
                        rows[job] = item
                        continue
                if queue.get("completeness") == "complete":
                    absent.append(job)
            elif rows[job]["status"] == "running" and progress:
                active.append(job)
            elif rows[job].get("warnings") == ["scheduler_state_requires_confirmation"]:
                absent.append(job)
    else:
        active = list(paths)
    pending_active = []
    pending_absent = []
    while active or absent:
        count = min(32, len(active))
        selected = active[:count]
        active = active[count:]
        n = min(64 - count, len(absent))
        jobs = selected + absent[:n]
        absent = absent[n:]
        snapshot = fetch(
            "remote_vasp_monitor_snapshot",
            job_ids=jobs,
            remote_root=root,
            status_only=True,
            workdirs=[paths[i] for i in selected] if progress else [],
            lines=32,
        )
        if not snapshot:
            pending_active.extend(selected)
            pending_absent.extend(jobs[count:])
            if any(map(_transport_gap, issues)):
                pending_active.extend(active)
                pending_absent.extend(absent)
                break
            continue
        index = SnapshotRows(snapshot)
        selected_ids = set(selected)
        for job in jobs:
            item = index.summary(
                _summary, job, paths[job], include_progress=progress and job in selected_ids
            )
            if item["identity"] != "matched":
                item["status"] = "unknown"
            if (
                item["identity"] == "matched"
                and item.get("dependency_status") in {None, "unknown"}
                and job in rows
                and rows[job].get("dependency_status")
            ):
                item.update(
                    dependency_status=rows[job]["dependency_status"],
                    dependency=rows[job]["dependency"],
                )
            if (
                item["status"] == "unknown"
                and (rows.get(job) or {}).get("status") == "running"
                and item.get("identity") != "mismatch"
                and not item.get("anomalies")
            ):
                # Failed detailed evidence does not invalidate an independently matched queue row.
                rows[job].setdefault("warnings", []).extend(
                    item.get("warnings") or ["progress_status_unavailable"]
                )
            else:
                rows[job] = item
            if item["status"] == "unknown" or (
                job in selected_ids and item.get("progress_status") == "unavailable"
            ):
                (pending_active if job in selected_ids else pending_absent).append(job)
        if snapshot.get("deadline_exceeded"):
            issues.append("overview_deadline_exceeded")
            pending_active.extend(active)
            pending_absent.extend(absent)
            break
    return dict(
        source="resumed" if resume else "live",
        observed_at=stamp,
        age_seconds=_age(stamp),
        freshness="mixed_observation_times" if resume else "current_poll",
        target=target,
        issues=issues,
        reads=reads,
        query_seconds=dict(timings),
        pending_batches=dict(active=pending_active, absent=pending_absent),
        jobs=[rows.get(j) or _unknown(j, p, "unresolved_job") for j, p in paths.items()],
    )


def _hash(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


_CACHE_PREFIX = b'{"sha256":"'
_CACHE_RESULT = b'","result":'


def _cache_digest(slot, body):
    digest = hashlib.sha256(slot.name.encode("ascii") + b"\n")
    digest.update(body)
    return digest.hexdigest()


def _read_saved(slot, *, identity_slot=None, token=None):
    if slot and not slot.is_symlink() and slot.is_file():
        try:
            with slot.open("rb") as stream:
                if stream.read(len(_CACHE_PREFIX)) != _CACHE_PREFIX:
                    return None
                saved_token = stream.read(64)
                if token and saved_token != token.encode("ascii"):
                    return None
                if stream.read(len(_CACHE_RESULT)) != _CACHE_RESULT:
                    return None
                body = stream.read()
            if body.endswith(b"}\n"):
                result_bytes = memoryview(body)[:-2]
                digest = _cache_digest(identity_slot or slot, result_bytes)
                if digest.encode("ascii") == saved_token:
                    return dict(json.loads(body[:-2]), page_token=digest)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return None


def _previous_slot(slot):
    return slot.with_suffix(".previous")


def _write_saved(slot, result, *, preserve_previous=False):
    # Caller holds the scope lock. Reuse the integrity digest as the scope-bound page token.
    body = _json_bytes(result)
    digest = _cache_digest(slot, body)
    with tempfile.NamedTemporaryFile(dir=slot.parent, delete=False) as handle:
        path = Path(handle.name)
        try:
            handle.write(_CACHE_PREFIX + digest.encode("ascii") + _CACHE_RESULT)
            handle.write(body)
            handle.write(b"}\n")
            handle.close()
            if preserve_previous and slot.is_file() and not slot.is_symlink():
                link = path.with_suffix(".previous")
                try:
                    os.link(slot, link, follow_symlinks=False)
                    os.replace(link, _previous_slot(slot))
                finally:
                    link.unlink(missing_ok=True)
            os.replace(path, slot)
        finally:
            path.unlink(missing_ok=True)
    return digest


_VOLATILE_PROGRESS = {"remaining_walltime_seconds", "last_output_mtime_epoch_seconds"}


def _changed_fields(row):
    # A countdown alone is not a new iteration, warning or resource change.
    progress = row.get("progress")
    if progress:
        progress = {k: v for k, v in progress.items() if k not in _VOLATILE_PROGRESS}
    evidence = row.get("numerical_evidence")
    if evidence and "observed_at" in evidence:
        evidence = {
            k: v for k, v in evidence.items() if k not in {"observed_at", "snapshot_sha256"}
        }
    monitor = row.get("monitor_health") or {}
    return (
        progress or None,
        evidence or None,
        (monitor.get("status"), monitor.get("worker_status")),
        [
            row.get(k)
            for k in (
                "progress_status",
                "warnings",
                "anomalies",
                "reason",
                "identity",
                "dependency",
                "dependency_status",
                "resources",
                "partition",
                "scheduler_state",
                "allocation_epoch",
                "exit_code",
            )
        ],
    )


def _binding_change(before, after):
    if any(before.get(k) != after.get(k) for k in ("workdir", "task_id", "binding_revision")):
        return "binding_replaced"
    if before.get("identity") != "matched" or after.get("identity") != "matched":
        return None
    for key, change in (
        ("allocation_submit_time", "job_id_reused"),
        ("allocation_epoch", "allocation_restarted"),
    ):
        if before.get(key) and after.get(key) and before[key] != after[key]:
            return change
    return None


def _overview_slot(args):
    evidence = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", "")
    directory = Path(evidence) / "status-overviews"
    if (
        evidence
        and directory.is_absolute()
        and not directory.is_symlink()
        and not directory.parent.is_symlink()
    ):
        selector = next(key for key in ("expected_jobs", "task_ids", "status_scope") if key in args)
        selected = args[selector]
        if selector == "task_ids":
            selected = sorted(selected)
        key = _hash(
            [
                runtime_server_version(),
                "project-status-overview-v3",
                str(Path(args.get("project_root") or ".").resolve()),
                normalize_remote_target(args["target"]) if args.get("target") else None,
                args.get("remote_root"),
                selector,
                selected,
                args.get("manifest_path"),
                args.get("engine", "vasp"),
                args["execution_mode"],
                args.get("include_progress", True),
            ]
        )
        return directory / (key + ".json")
    return None


def _page(args, slot):
    token = args["page_token"]
    found = _read_saved(slot, token=token)
    if not found and slot:
        found = _read_saved(_previous_slot(slot), identity_slot=slot, token=token)
        # A writer may have published the new generation between the two reads.
        if not found:
            found = _read_saved(slot, token=token)
    if not found:
        raise ValueError("overview_changed_restart_pagination")
    if args.get("since_token") and args["since_token"] != found.get("previous_token"):
        raise ValueError("overview_baseline_changed")
    return dict(
        found,
        source="cached",
        freshness=_cache_freshness(found),
        age_seconds=_age(found["observed_at"]),
        reads=0,
        query_seconds={},
    )


def _cache_freshness(previous):
    return (
        "mixed_observation_times" if previous.get("source") == "resumed" else "cached_observation"
    )


def _batch(args, target, root, paths, names, revisions, monitors, skipped, slot):
    busy = False
    with ExitStack() as locks:
        if slot:
            try:
                slot.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                locks.enter_context(project_file_lock(slot, blocking=False))
            except BlockingIOError:
                busy = True
            except OSError:
                # Read-only installations can still query the cluster without persistence.
                slot = None
        return _observe(args, target, root, paths, names, revisions, monitors, skipped, slot, busy)


def _observe(args, target, root, paths, names, revisions, monitors, skipped, slot, busy):
    previous = _read_saved(slot)
    if previous and (previous["target"], previous["remote_root"]) != (target, root):
        previous = None
    bindings = _hash([paths, names, revisions, monitors, sorted(skipped)])
    same_bindings = previous and previous.get("bindings") == bindings
    age = _age(previous["observed_at"]) if previous else None
    since = args.get("since_token")
    current_token = previous.get("page_token") if previous else None
    if since and since != current_token:
        raise ValueError("overview_baseline_changed")
    complete = (
        previous
        and age is not None
        and age >= 0
        and not previous["issues"]
        and all(r["status"] != "unknown" for r in previous["jobs"])
    )
    if (
        complete
        and same_bindings
        and args.get("max_age_seconds", 0) > 0
        and age <= args["max_age_seconds"]
        and (since or not args.get("changes_only"))
    ):
        result = dict(
            previous,
            source="cached",
            freshness=_cache_freshness(previous),
            age_seconds=age,
            reads=0,
            query_seconds={},
        )
        if since:
            result.update(
                changes={},
                previous_observed_at=previous["observed_at"],
                previous_token=since,
                unchanged=True,
            )
        return result
    if busy:
        result = dict(
            source="refresh_in_progress",
            target=target,
            observed_at=None,
            age_seconds=None,
            issues=["refresh_in_progress"],
            reads=0,
            query_seconds={},
            jobs=[_unknown(j, p, "refresh_in_progress") for j, p in paths.items()],
        )
    else:
        retryable = previous and any((previous.get("pending_batches") or {}).values())
        resume = (
            previous
            if (
                since
                and retryable
                and same_bindings
                and age is not None
                and 0 <= age <= args.get("max_age_seconds", 0)
                and args.get("max_age_seconds", 0) > 0
                and "queue_incomplete" not in previous["issues"]
            )
            else None
        )
        with snapshot_connection_scope(target) if len(paths) > 32 else nullcontext():
            result = _live(args, target, root, paths, resume=resume)
    stale_limit = args.get("stale_if_error_seconds", 0)
    transport_gap = any(map(_transport_gap, result["issues"]))
    if complete and same_bindings and stale_limit > 0 and (busy or transport_gap):
        age = _age(previous["observed_at"])
        if 0 <= age <= stale_limit and all(r["status"] == "unknown" for r in result["jobs"]):
            return dict(
                previous,
                source="stale",
                freshness="historical",
                age_seconds=age,
                issues=result["issues"],
                reads=result["reads"],
                query_seconds=result["query_seconds"],
                refresh_attempted_at=result["observed_at"],
                changes={},
                changes_unavailable=True,
                previous_observed_at=None,
                previous_token=None,
            )
    if busy:
        return result
    if len(paths) == 1 and monitors and args.get("include_progress", True):
        row = result["jobs"][0]
        row["monitor_id"] = monitors.get(row["job_id"])
        _include_monitor_health(args, target, [row], include_evidence=True)
    old = {r["job_id"]: r for r in previous["jobs"]} if previous else {}
    changes = Counter()
    for row in result["jobs"]:
        for field in ("previous_status", "updated", "binding_change"):
            row.pop(field, None)
        job = row["job_id"]
        if job in names:
            row["task_id"] = names[job]
            row["binding_revision"] = list(revisions[job])
        if job in monitors:
            row["monitor_id"] = monitors[job]
        if job in old:
            before = old[job]
            change = _binding_change(before, row)
            if change:
                changes[change] += 1
                row["binding_change"] = change
            elif before["status"] != row["status"] and "unknown" in (
                before["status"],
                row["status"],
            ):
                changes[
                    "observation_lost" if row["status"] == "unknown" else "observation_restored"
                ] += 1
                row["updated"] = True
            elif before["status"] != row["status"]:
                changes[before["status"] + "->" + row["status"]] += 1
                row["previous_status"] = before["status"]
            elif _changed_fields(row) != _changed_fields(before):
                changes["updated"] += 1
                row["updated"] = True
        elif previous:
            changes["added"] += 1
            row["binding_change"] = "added"
    removed = [
        {k: before[k] for k in ("job_id", "workdir", "task_id") if k in before}
        | dict(
            status="removed",
            binding_change="removed",
            observed_at=result["observed_at"],
            identity="not_applicable",
        )
        for job, before in old.items()
        if job not in paths
    ]
    if removed:
        changes["removed"] = len(removed)
    result.update(
        bindings=bindings,
        remote_root=root,
        skipped_tasks=skipped,
        removed_bindings=removed,
        changes=dict(changes),
        previous_observed_at=previous["observed_at"] if previous else None,
        previous_token=current_token,
    )
    if any(
        r["status"] == "running" and r.get("progress_status") == "unavailable"
        for r in result["jobs"]
    ):
        result["issues"].append("running_progress_unavailable")
    if previous and (result["issues"] or any(r["status"] == "unknown" for r in result["jobs"])):
        # Historical counts are context only. Never fill holes in current evidence.
        if not previous["issues"] and all(r["status"] != "unknown" for r in previous["jobs"]):
            result["last_complete"] = dict(
                observed_at=previous["observed_at"],
                counts=dict(Counter(r["status"] for r in previous["jobs"])),
            )
        elif previous.get("last_complete"):
            result["last_complete"] = previous["last_complete"]
    if slot:
        try:
            result["page_token"] = _write_saved(slot, result, preserve_previous=bool(previous))
        except (ValueError, OSError):
            result["issues"].append("overview_cache_unavailable")
    return result


def project_status_overview(args):
    engine_requested = "engine" in args
    base = dict(
        contract_version=PROJECT_FACADE_CONTRACT_VERSION,
        action="status",
        engine=normalize_engine_name(args.get("engine", "vasp")),
        backend=args.get("backend", "remote"),
        execution_mode=args.get("execution_mode", "assist"),
        run_id="status." + uuid.uuid4().hex,
        execute_requested=args.get("execute", True),
        execution_allowed=False,
        mutating_side_effects_executed=False,
        can_promote_to_success=False,
        quality_status="not_evaluated",
        scientific_qualification_passed=False,
    )
    try:
        mode = normalize_execution_mode(
            args.get("execution_mode"),
            default=active_execution_mode() or configured_execution_mode(),
        )
        args = dict(args, execution_mode=mode.value, engine=base["engine"])
        base["execution_mode"] = mode.value
        if base["backend"] == "local":
            return local_vasp_status(
                args, base, lifecycle_delegate_tool, _project_facade_resolve_local_path
            )
        if "expected_jobs" not in args and not args.get("project_root"):
            raise ValueError("project_root_required_for_status_overview")
        if (
            sum(k in args for k in ("expected_jobs", "task_ids", "status_scope", "monitor_id")) != 1
            or any(k in args for k in ("task_id", "job_ids", "remote_workdir"))
            or ("manifest_path" in args and "status_scope" not in args)
            or base["engine"] not in {"vasp", "gaussian", "orca", "gromacs", "md", "ml"}
            or args.get("backend", "remote") != "remote"
            or args.get("include_intermediate")
            or args.get("include_scheduler") is False
            or ("task_ids" in args and not args["task_ids"])
            or ("status_scope" in args and args["status_scope"] != "project")
            or (args.get("since_token") and not args.get("changes_only"))
            or (
                "monitor_id" in args
                and (
                    args.get("changes_only")
                    or args.get("page_token")
                    or args.get("max_age_seconds")
                    or args.get("stale_if_error_seconds")
                )
            )
            or (args.get("require_authenticated_source") is True)
        ):
            raise ValueError("conflicting_overview_selectors")
        if "monitor_id" in args:
            if not base["execute_requested"]:
                return dict(base, status="planned")
            result = _monitor(args)
            if result["monitor_kind"] == "slurm" and not engine_requested:
                base["engine"] = "unknown"
        elif args.get("page_token") and base["execute_requested"]:
            result = _page(args, _overview_slot(args))
        else:
            target, root, paths, names, revisions, monitors, skipped = _bindings(args)
            if not base["execute_requested"]:
                return dict(
                    base, status="planned", total=len(paths), target=target, skipped_tasks=skipped
                )
            result = _batch(
                args, target, root, paths, names, revisions, monitors, skipped, _overview_slot(args)
            )
        rows = result.pop("jobs")
        skipped = result.pop("skipped_tasks", [])
        removed = result.pop("removed_bindings", [])
        result.pop("bindings", None)
        pending = sum(map(len, result.pop("pending_batches", {}).values()))
        result["pending_recheck_count"] = pending
        if pending and result.get("page_token") and result["source"] in {"live", "resumed"}:
            result["resume_token"] = result["page_token"]
        if (base["engine"] != "vasp" or result.get("monitor_kind") == "slurm") and args.get(
            "include_progress", True
        ):
            result["issues"].append("engine_progress_requires_single_task_status")
        counts = Counter(r["status"] for r in rows)
        missing_progress = sum(
            r["status"] == "running" and r.get("progress_status") == "unavailable" for r in rows
        )
        if missing_progress and "running_progress_unavailable" not in result["issues"]:
            result["issues"].append("running_progress_unavailable")

        def priority(r):
            if (
                r.get("anomalies")
                or r["status"] in ("unknown", "failed", "cancelled")
                or r.get("identity") == "mismatch"
                or r.get("reason") == "DependencyNeverSatisfied"
                or (r["status"] == "running" and r.get("progress_status") == "unavailable")
            ):
                return 0
            if r.get("previous_status") or r.get("updated") or r.get("binding_change"):
                return 1
            return 2 if r["status"] == "running" else 3 if r["status"] != "pending" else 4

        changed = args.get("changes_only") and result.get("previous_observed_at")
        shown = (
            []
            if result.get("unchanged")
            or (args.get("changes_only") and result.get("changes_unavailable"))
            else [
                r
                for r in (*rows, *removed)
                if (
                    r.get("previous_status") or r.get("updated") or r.get("binding_change")
                    if changed
                    else r["status"] != "removed"
                    and (args.get("receipt_detail") == "full" or priority(r) < 4)
                )
            ]
        )
        shown.sort(
            key=lambda row: (
                priority(row),
                tuple(map(int, row["job_id"].split("_"))),
                row["job_id"],
            )
        )
        start = args.get("offset", 0)
        end = start + args.get("limit", 50)
        partial = skipped or result["issues"] or counts["unknown"]
        jobs = [
            status_row(
                dict(row),
                full=args.get("receipt_detail") == "full",
                target=result.get("target"),
                root=result.get("remote_root")
                if base["engine"] == "vasp" and args.get("include_progress", True)
                else None,
            )
            for row in shown[start:end]
        ]
        _include_monitor_health(args, result.get("target"), jobs)
        return dict(
            base,
            **result,
            status="partial" if partial else "ok",
            progress_unavailable=missing_progress,
            anomalies=dict(Counter(a for r in rows for a in r.get("anomalies", []))),
            dependency_counts=dict(
                Counter(
                    r.get("dependency_status") or "unknown"
                    for r in rows
                    if r["status"] == "pending"
                )
            ),
            counts=dict(counts),
            total=len(rows),
            skipped_tasks=skipped,
            jobs=jobs,
            selected_count=len(shown),
            anomaly_jobs=sum(priority(row) == 0 for row in rows),
            next_offset=end if end < len(shown) else None,
            execution_performed=bool(result.get("reads")),
            pending_reasons=dict(
                Counter(r.get("reason") or "unknown" for r in rows if r["status"] == "pending")
            ),
        )
    except (KeyError, ValueError, TypeError, OSError) as exc:
        return dict(base, status="blocked", blockers=[str(exc)[:200]], execution_performed=False)
