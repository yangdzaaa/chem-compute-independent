"""Bounded read-only VASP overviews from recorded bindings or an explicit job map."""

from __future__ import annotations

import csv
import hashlib
import heapq
import json
import math
import os
import posixpath
import re
import tempfile
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock

import monitor_storage
from chem_compute_core.execution_mode import (
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_compute_core.slurm_queue import normalize_scheduler_workdir
from chem_compute_ops._file_lock import project_file_lock
from chem_compute_ops.project_task_store import read_task_authority_page, selected_latest_tasks
from chem_mcp_shared import (
    normalize_remote_target,
    remote_project_root_for_target,
    remote_read_path_blocker,
    snapshot_connection_scope,
)
from mcp_identity import runtime_server_version
from mcp_lifecycle_status import _slurm_value
from mcp_lifecycle_status import job_progress_summary as _summary
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION
from mcp_project_context import _project_facade_resolve_local_path, normalize_engine_name
from mcp_router_call import lifecycle_delegate_tool
from project_monitor_control import background_monitor_control
from project_monitor_values import _json_bytes, _parse_utc_timestamp
from project_status_overview_anomalies import ANOMALY_REASONS, anomaly_reasons, reason_unconfirmed
from project_status_overview_evidence import (
    SnapshotRows,
    _instant,
    allocation_matches,
    allocation_resources,
    allocation_summary,
    enrich_native_evidence,
    local_vasp_status,
    node_observation,
    status_row,
)
from project_status_overview_logs import LOG_ENGINES, read_engine_logs
from project_status_overview_records import record_context
from quantum_job_status import _PENDING, _RUNNING
from vasp_run_inspection import DetailBudget, attach_inspections, inspection_options


def _project_records(args):
    project = str(Path(args["project_root"]).resolve())
    engine = args.get("engine", "vasp")
    query = {"project_root": args["project_root"]}
    if engine != "all":
        query["engine"] = engine
    if wanted := args.get("task_ids"):
        for offset in range(0, len(wanted), 100):
            batch = wanted[offset : offset + 100]
            records = selected_latest_tasks(dict(query, task_ids=batch))
            for task, record in zip(batch, records, strict=True):
                context = (record or {}).get("context") or {}
                if not record or (
                    engine != "all"
                    and normalize_engine_name(context.get("engine", "vasp")) != engine
                ):
                    continue
                if record.get("project_root") != project or record.get("task_id") != task:
                    raise ValueError("task_record_project_or_identity_mismatch")
                yield record
        return
    seen = set()
    expected_total = None
    while True:
        # The storage port admits up to 1,000 rows including the lookahead.
        page = read_task_authority_page(query, limit=999)
        if expected_total is None:
            expected_total = page["total"]
        elif page["total"] != expected_total:
            raise ValueError("task_bindings_changed_retry_overview")
        for entry in page["entries"]:
            record = entry["payload"].get("record") or {}
            if record.get("project_root") != project:
                raise ValueError("task_record_project_mismatch")
            task = record["task_id"]
            if task in seen:
                raise ValueError("task_bindings_changed_retry_overview")
            seen.add(task)
            # A local log analysis has no allocation to observe. Explicit task
            # selections and any submission uncertainty still require accounting.
            context = record.get("context")
            if (args.get("status_scope") == "project" and isinstance(context, dict)
                    and context.get("backend") == "local" and not record.get("job_ids")
                    and not record.get("submission_uncertain")):
                continue
            yield record
        if not page["has_more"]:
            if len(seen) != expected_total:
                raise ValueError("task_bindings_changed_retry_overview")
            break
        query["cursor"] = page["next_cursor"]


def _manifest_file(args):
    project = Path(args["project_root"]).resolve()
    path, error = _project_facade_resolve_local_path(
        args["manifest_path"], project_root=project, field="manifest_path"
    )
    if error or not path or path.suffix.lower() != ".tsv":
        raise ValueError("project_receipt_tsv_required")
    return path


def _manifest_identity(path, stream):
    stat = os.fstat(stream.fileno())
    return [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _binding_root(target, root):
    root = root or remote_project_root_for_target(target)[0]
    if not root or not root.strip("/") or ".." in root.split("/") or not root.startswith("/"):
        raise ValueError("remote_root_required_for_status_overview")
    return root


def _binding_path(job, path, root):
    if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job) or not path or not path.strip():
        raise ValueError("invalid_job_binding")
    path = posixpath.join(root, path)
    blocker = remote_read_path_blocker(path, remote_root=root)
    if blocker or path != path.strip() or any(c in path for c in "\r\n"):
        raise ValueError(blocker or "invalid_job_directory")
    return posixpath.normpath(path)


def _normalize_bindings(paths, root):
    normalized = {job: _binding_path(job, path, root) for job, path in paths.items()}
    if len(set(normalized.values())) != len(normalized):
        raise ValueError("duplicate_workdir_select_current_attempt")
    return normalized


@lru_cache(maxsize=2)
def _manifest_bindings(file, identity, root):
    paths = {}
    with file.open(encoding="utf-8-sig", newline="") as stream:
        if tuple(_manifest_identity(file, stream)) != identity:
            raise ValueError("manifest_changed_retry_overview")
        for row in csv.DictReader(stream, delimiter="\t"):
            job = row["job_id"]
            if job in paths:
                raise ValueError("duplicate_manifest_job_id")
            paths[job] = row["workdir"]
        if tuple(_manifest_identity(file, stream)) != identity:
            raise ValueError("manifest_changed_retry_overview")
    return _normalize_bindings(paths, root)


def _record_metadata(record, job, engine):
    revision = (record.get("input_revision"), record["context"].get("submission_ref"))
    monitor = (record.get("background_monitor") or {}).get("monitor_id")
    return revision, monitor, record_context(record, job, engine)


def _bindings(args):
    target = args.get("target")
    root = args.get("remote_root")
    paths = {}
    names = {}
    revisions = {}
    monitors = {}
    recorded = {}
    skipped = []
    if "expected_jobs" in args:
        paths = dict(args["expected_jobs"])
    elif "manifest_path" in args:
        file = _manifest_file(args)
        target = normalize_remote_target(target)
        root = _binding_root(target, root)
        with file.open("rb") as stream:
            identity = _manifest_identity(file, stream)
            paths = _manifest_bindings(file, tuple(identity), root)
            if _manifest_identity(file, stream) != identity:
                raise ValueError("manifest_changed_retry_overview")
        args["_manifest_identity"] = identity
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
            revisions[job], monitor_id, context_evidence = _record_metadata(record, job, args["engine"])
            if monitor_id:
                monitors[job] = monitor_id
            if context_evidence:
                recorded[job] = context_evidence
        skipped.extend(sorted(set(args.get("task_ids", [])) - set(names.values()) - set(skipped)))
    if not paths and not (args.get("since_token") and args.get("status_scope") == "project"):
        raise ValueError("no_job_bindings_use_expected_jobs_or_manifest_path")
    target = normalize_remote_target(target)
    if "manifest_path" not in args:
        root = _binding_root(target, root)
        paths = _normalize_bindings(paths, root)
    return target, root, paths, names, revisions, monitors, skipped, recorded


def _site_groups(args):
    grouped = {}
    skipped = []
    job_counts = Counter()
    directories = Counter()
    requested = normalize_remote_target(args["target"]) if args.get("target") else None
    for record in _project_records(args):
        task = record["task_id"]
        context = record.get("context") or {}
        jobs = record.get("job_ids")
        if (
            not isinstance(context, dict)
            or not isinstance(context.get("target"), str)
            or not context["target"].strip()
            or not isinstance(context.get("remote_workdir"), str)
            or not isinstance(jobs, list)
            or len(jobs) != 1
            or record.get("submission_uncertain")
        ):
            skipped.append(task)
            continue
        target = normalize_remote_target(context["target"])
        if requested and requested != target:
            continue
        engine = normalize_engine_name(context.get("engine", "vasp"))
        job = str(jobs[0])
        try:
            root = _binding_root(target, context.get("remote_root") or args.get("remote_root"))
            if args.get("remote_root") and root.rstrip("/") != args["remote_root"].rstrip("/"):
                skipped.append(task)
                continue
            path = _binding_path(job, context["remote_workdir"], root)
            metadata = _record_metadata(record, job, engine)
        except (AttributeError, KeyError, ValueError, TypeError):
            skipped.append(task)
            continue
        # Slurm allocation identity is site-wide, even across engine and root groups.
        job_counts[target, job] += 1
        directories[target, path] += 1
        grouped.setdefault((target, root, engine), []).append((task, job, path, metadata))
    sites = []
    for (target, root, engine), records in grouped.items():
        paths, names, revisions, monitors, recorded = {}, {}, {}, {}, {}
        for task, job, path, metadata in records:
            if job_counts[target, job] != 1 or directories[target, path] != 1:
                skipped.append(task)
                continue
            paths[job] = path
            names[job] = task
            revisions[job], monitor, evidence = metadata
            if monitor:
                monitors[job] = monitor
            if evidence:
                recorded[job] = evidence
        if paths:
            sites.append((engine, (target, root, paths, names, revisions, monitors, [], recorded)))
    return sites, skipped


def _allocation_key(row):
    return row.get("allocation_key") or row["job_id"]


def _deferred_site(paths, issue, resume):
    return dict(
        jobs=(
            [dict(row) for row in resume["jobs"]]
            if resume
            else [_unknown(job, path, issue) for job, path in paths.items()]
        ),
        issues=[issue],
        reads=0,
        query_seconds={},
        pending_batches=(
            resume["pending_batches"]
            if resume
            else {"queue": list(paths)}
            if len(paths) > 32
            else {"active": list(paths)}
        ),
    )


_SITE_READ_LOCK = Lock()
_SITE_READS = set()


def _multi_site_live(args, sites, *, resume=None, previous_jobs=None):
    budget = DetailBudget(args, sum(len(site[1][2]) for site in sites if site[0] == "vasp"))
    stamp = resume["observed_at"] if resume else datetime.now(UTC).isoformat()
    deadline = time.monotonic() + args.get("timeout_seconds", 60)
    prior = {}
    pending = {}
    previous_by_site = {}
    for row in (previous_jobs or {}).values():
        if "site" in row:
            key = (row["site"], row["site_root"], row["engine"])
            previous_by_site.setdefault(key, {})[row["job_id"]] = row
    if resume:
        for row in resume["jobs"]:
            prior.setdefault((row["site"], row["site_root"], row["engine"]), []).append(row)
        pending = {kind: set(keys) for kind, keys in resume["pending_batches"].items()}

    def site_resume_for(site):
        if not resume:
            return None
        engine, (target, root, _, _, _, _, _, _) = site
        previous_rows = prior[target, root, engine]
        batches = {
            kind: [row["job_id"] for row in previous_rows if row["allocation_key"] in keys]
            for kind, keys in pending.items()
        }
        return dict(observed_at=stamp, jobs=previous_rows, pending_batches=batches)

    def read_site(site, site_resume, *, defer_reason=None):
        engine, (target, root, paths, _, _, _, _, _) = site
        remaining = math.ceil(deadline - time.monotonic())
        if site_resume and not any(site_resume["pending_batches"].values()):
            return dict(
                jobs=[dict(row) for row in site_resume["jobs"]],
                issues=[],
                reads=0,
                query_seconds={},
                pending_batches={},
                site=target,
                engine=engine,
                remote_root=root,
            )
        if defer_reason or remaining < 1:
            result = _deferred_site(
                paths, defer_reason or "overview_deadline_exceeded", site_resume
            )
        else:
            site_args = dict(
                args,
                engine=engine,
                timeout_seconds=remaining,
                _overview_output_arguments=site[1][-1],
                _inspection_budget=budget,
            )
            try:
                with snapshot_connection_scope(target) if len(paths) > 32 else nullcontext():
                    result = _live(
                        site_args,
                        target,
                        root,
                        paths,
                        resume=site_resume,
                        deadline=deadline,
                        previous_jobs=previous_by_site.get((target, root, engine)),
                    )
            except (KeyError, TypeError, ValueError, OSError):
                result = _deferred_site(paths, "site_status_invalid", site_resume)
        allocation_keys = {}
        for row in result["jobs"]:
            job = row["job_id"]
            key = _site_key(target, root, engine, job)
            allocation_keys[job] = key
            row.update(
                site=target,
                engine=engine,
                site_root=root,
                allocation_key=key,
            )
        result["pending_batches"] = {
            kind: [allocation_keys[job] for job in jobs]
            for kind, jobs in result.get("pending_batches", {}).items()
        }
        result.update(site=target, engine=engine, remote_root=root)
        return result

    scope = _cursor_scope(args)
    directory = _overview_directory()

    def read_unique_site(site, site_resume):
        key = (scope, site[0], *site[1][:2])
        with _SITE_READ_LOCK:
            already_reading = key in _SITE_READS
            if not already_reading:
                _SITE_READS.add(key)
        if already_reading:
            return read_site(site, site_resume, defer_reason="site_refresh_in_progress")
        try:
            with ExitStack() as locks:
                if directory:
                    try:
                        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                        locks.enter_context(
                            project_file_lock(
                                directory / ("site-" + _hash(key)),
                                blocking=False,
                            )
                        )
                    except BlockingIOError:
                        return read_site(site, site_resume, defer_reason="site_refresh_in_progress")
                    except (ValueError, OSError):
                        # The in-process guard also supports read-only evidence roots.
                        pass
                return read_site(site, site_resume)
        finally:
            with _SITE_READ_LOCK:
                _SITE_READS.remove(key)

    if not sites:
        results = []
    else:
        pool = ThreadPoolExecutor(max_workers=min(3, len(sites)))
        try:
            work = [(site, site_resume_for(site)) for site in sites]
            futures = [pool.submit(read_unique_site, *item) for item in work]
            finished, _ = wait(futures, timeout=max(0, deadline - time.monotonic()))
            results = [
                future.result()
                if future in finished
                else read_site(*item, defer_reason="overview_deadline_exceeded")
                for future, item in zip(futures, work, strict=True)
            ]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    timings = Counter()
    for result in results:
        timings.update(result["query_seconds"])
    rows = [row for result in results for row in result["jobs"]]
    native = Counter()
    for result in results:
        native.update(result.get("native_evidence_reads") or {})
    return dict(
        source="resumed" if resume else "live",
        target="multiple",
        observed_at=stamp,
        age_seconds=_age(stamp),
        freshness="mixed_observation_times" if resume else "current_poll",
        jobs=rows,
        reads=sum(r["reads"] for r in results),
        issues=sorted({issue for result in results for issue in result["issues"]}),
        site_observations=[
            dict(
                target=result["site"],
                engine=result["engine"],
                remote_root=result["remote_root"],
                reads=result["reads"],
                counts=dict(Counter(row["status"] for row in result["jobs"])),
                pending_batches={
                    kind: len(keys) for kind, keys in result["pending_batches"].items() if keys
                },
                issues=result["issues"],
            )
            for result in results
        ],
        query_seconds=dict(timings),
        **({"native_evidence_reads": dict(native)} if native else {}),
        **(
            {"engine_log_bytes_read": sum(r.get("engine_log_bytes_read", 0) for r in results)}
            if any("engine_log_bytes_read" in r for r in results)
            else {}
        ),
        pending_batches={
            kind: [
                key for result in results for key in result.get("pending_batches", {}).get(kind, [])
            ]
            for kind in ("active", "absent", "native", "logs", "queue")
        },
    )


def _site_key(target, root, engine, job):
    return _hash([target, root, engine, job])


def _multi_site(args, slot):
    sites, skipped = _site_groups(args)
    paths, names, revisions, monitors, recorded = {}, {}, {}, {}, {}
    for engine, (
        target,
        root,
        group_paths,
        group_names,
        group_revisions,
        group_monitors,
        missing,
        context,
    ) in sites:
        for job, path in group_paths.items():
            key = _site_key(target, root, engine, job)
            paths[key], names[key], revisions[key] = path, group_names[job], group_revisions[job]
            if job in group_monitors:
                monitors[key] = group_monitors[job]
            if job in context:
                recorded[key] = context[job]
        skipped.extend(missing)
    skipped.extend(set(args.get("task_ids", ())) - set(names.values()))
    if not args.get("execute", True):
        return dict(
            status="planned",
            total=len(paths),
            target="multiple",
            skipped_tasks=sorted(set(skipped)),
        )
    return _batch(
        args,
        "multiple",
        "",
        paths,
        names,
        revisions,
        monitors,
        sorted(set(skipped)),
        recorded,
        slot,
        live=lambda **kw: _multi_site_live(args, sites, **kw),
    )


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


def _permission_gap(issue):
    return any(
        marker in str(issue).lower()
        for marker in ("permission_denied", "authorization_denied", "access_denied")
    )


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
    if not ref:
        raise ValueError("monitor_snapshot_missing")
    receipt = background_monitor_control(
        dict(selector, action="snapshot", snapshot_ref=ref), read_only=True
    )
    snapshot = receipt["snapshot"]
    if state["monitor"].get("last_snapshot_sha256") not in (None, receipt.get("snapshot_sha256")):
        raise ValueError("monitor_snapshot_changed_during_read")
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
            row = _unknown(job, None, "monitor_job_directory_unconfirmed")
            errors = (snapshot.get("jobs") or {}).get("errors_by_job") or {}
            error = errors.get(job) if isinstance(errors, dict) else None
            if isinstance(error, dict) and isinstance(error.get("failure_class"), str):
                row["warnings"].append(error["failure_class"])
            rows.append(dict(row, observed_at=stamp))
    heartbeat = state.get("worker_heartbeat") or {"status": "unknown"}
    issues = []
    if receipt.get("recovered_from_event_snapshot"):
        ref = receipt["snapshot_ref"]
        issues.append("monitor_latest_missing_event_snapshot_verified")
    monitor_status = state["monitor"].get("status")
    age = _age(stamp)
    expected_window = heartbeat.get("expected_within_seconds")
    if monitor_status in {"active", "running", "starting", "monitoring", "event_ready"}:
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
    health_status = heartbeat.get("status", "unknown")
    if "monitor_snapshot_overdue" in issues:
        health_status = "overdue"
    elif "monitor_snapshot_time_unverified" in issues:
        health_status = "unknown"
    for row in rows:
        row["monitor_health"] = dict(
            heartbeat,
            status=health_status,
            worker_status=monitor_status,
            issues=list(issues),
        )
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
    snapshots_by_id = {}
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
            or settings.get("target") != row.get("site", target)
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
            and monitor.get("status") in {"running", "active", "monitoring", "event_ready"}
            and row.get("allocation_epoch")
            and row["status"] == "running"
            and (row.get("numerical_evidence") or {}).get("missing")
            and row["monitor_health"]["status"] == "recent"
        ):
            if monitor_id not in snapshots_by_id:
                snapshots_by_id[monitor_id] = _load_recent_monitor(
                    state,
                    row.get("site", target),
                    project,
                    monitor_id,
                    row["monitor_health"].get("expected_within_seconds"),
                )
            if snapshot := snapshots_by_id[monitor_id]:
                _recent_monitor_evidence(row, *snapshot)


def _load_recent_monitor(state, target, project, monitor_id, window):
    if not state.get("latest_snapshot_ref"):
        return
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
        if (
            snapshot.get("target") != target
            or state["monitor"].get("last_snapshot_sha256") not in (None, receipt.get("snapshot_sha256"))
            or age is None
            or type(window) is not int
            or not 0 <= age <= window
        ):
            return
        return SnapshotRows(snapshot), receipt.get("snapshot_sha256")
    except (KeyError, TypeError, ValueError, OSError):
        return


def _recent_monitor_evidence(row, snapshot, digest):
    current = row.get("numerical_evidence") or {}
    current_missing = current.get("missing") or {}
    if (
        current.get("active_max_force_ev_per_ang") is not None
        or current.get("electronic_status") not in (None, "unknown")
        or current_missing.get("active_force") == "latest_outcar_segment_complete_force_unavailable"
        or "ambiguous_progress_workdir" in (row.get("warnings") or ())
    ):
        return
    saved = snapshot.summary(_summary, row["job_id"], row["workdir"])
    evidence = saved.get("numerical_evidence") or {}
    if (
        saved["identity"] == "matched"
        and allocation_matches(row, saved)
        and all(current.get(k) in (None, evidence.get(k)) for k in (
            "outcar_sha256", "outcar_mtime_epoch_seconds", "force_threshold_ev_per_ang",
        ))
        and evidence.get("active_max_force_ev_per_ang") is not None
    ):
        row["numerical_evidence"] = dict(
            evidence,
            observed_at=saved["observed_at"],
            snapshot_sha256=digest,
        )


def _live(args, target, root, paths, *, resume=None, deadline=None, previous_jobs=None):
    stamp = resume["observed_at"] if resume else datetime.now(UTC).isoformat()
    if deadline is None:
        deadline = time.monotonic() + args.get("timeout_seconds", 60)
    engine = args.get("engine", "vasp")
    progress = args.get("include_progress", True) and engine == "vasp"
    budget = args.get("_inspection_budget") or DetailBudget(args, len(paths))
    want_logs = args.get("include_intermediate") and engine in LOG_ENGINES
    controls = {
        job: evidence["scheduler_workdir"]
        for job, evidence in args.get("_overview_output_arguments", {}).items()
        if evidence.get("scheduler_workdir")
    }

    expected_submissions = {
        job: evidence["expected_submit_time_utc"]
        for job, evidence in args.get("_overview_output_arguments", {}).items()
        if evidence.get("expected_submit_time_utc")
    }

    def bind_submission(row):
        job = row["job_id"]
        if job not in expected_submissions or row.get("identity") != "matched":
            return row
        offset = 0 if row.get("scheduler_timezone") == "UTC" else None
        actual = _instant(row.get("allocation_submit_time"), offset)
        if actual == _instant(expected_submissions[job], 0):
            return row
        # A requeue can change SubmitTime too. Only reconciliation can establish
        # continuity; never surface the new allocation's exit or outputs here.
        issue = "submission_time_unconfirmed" if actual is None else "submission_time_mismatch"
        return dict(
            _unknown(job, paths[job], issue),
            identity="unknown" if actual is None else "mismatch",
            observed_at=row.get("observed_at"),
            scheduler_source=row.get("scheduler_source"),
        )

    def summarize(snapshot, job, path):
        if job in controls:
            return _summary(snapshot, job, path, scheduler_workdir=controls[job])
        return _summary(snapshot, job, path)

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
        token = None
        timezone_token = None
        if tool == "remote_vasp_monitor_snapshot":
            from servers.remote_monitor_snapshot import ARRAY_DIRECTORIES, PROJECT_SNAPSHOT_UTC

            token = ARRAY_DIRECTORIES.set({
                job: (controls[job], paths[job]) for job in kw.get("job_ids", []) if job in controls
            } if controls else None)
            timezone_token = PROJECT_SNAPSHOT_UTC.set(True)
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
            if token is not None:
                ARRAY_DIRECTORIES.reset(token)
            if timezone_token is not None:
                PROJECT_SNAPSHOT_UTC.reset(timezone_token)
            timings[tool] += round(time.monotonic() - started, 3)
        if not isinstance(response, dict) or not isinstance(response.get("result") or {}, dict):
            issues.append(tool + "_invalid_payload")
            return {}
        result = response.get("result") or {}
        blockers = result.get("blockers")
        if isinstance(blockers, list) and any(
            isinstance(blocker, str) and _permission_gap(blocker) for blocker in blockers
        ):
            issues.append(tool + "_permission_denied")
            return {}
        if not result or result.get("status") in (
            "failed",
            "timeout",
            "BLOCK",
            "blocked",
            "error",
            "remote_unreachable",
            "permission_denied",
        ):
            error = response.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            status = result.get("status")
            issues.append(
                tool + "_permission_denied"
                if status == "permission_denied"
                else code or tool + "_" + str(status or "unavailable")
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
    pending_queue = []
    queue_stamp = None
    if resume and not resume["pending_batches"].get("queue"):
        rows = {row["job_id"]: dict(row) for row in resume["jobs"]}
        active, absent = [list(resume["pending_batches"][key]) for key in ("active", "absent")]
        if want_logs:
            scheduled = set(active) | set(absent)
            # A job may have restarted between the log timeout and its retry.
            absent.extend(
                job for job in resume["pending_batches"].get("logs", []) if job not in scheduled
            )
    elif len(paths) > 32:
        queue_stamp = datetime.now(UTC).isoformat() if resume else stamp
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
        queue_jobs = queue.get("jobs") or []
        if not isinstance(queue_jobs, list):
            issues.append("queue_invalid_payload")
            queue_jobs = []
        if queue.get("completeness") != "complete" and not queue_jobs:
            pending_queue = list(paths)
        for row in queue_jobs:
            if not isinstance(row, dict) or not isinstance(row.get("job_id"), str):
                if "queue_invalid_row" not in issues:
                    issues.append("queue_invalid_row")
                continue
            job = row["job_id"]
            if job not in paths:
                continue
            path = paths[job]
            if job in rows or row.get("workdir") != controls.get(job, path):
                rows[job] = {
                    **_unknown(job, path, "duplicate_or_mismatched_job"),
                    "identity": "mismatch",
                    "observed_at": queue_stamp,
                    "scheduler_source": "slurm_queue",
                }
                continue
            if job in expected_submissions:
                # The fast queue has no SubmitTime. Require the detailed probe.
                rows[job] = _unknown(job, path, "submission_time_unconfirmed")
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
                observed_at=queue_stamp,
                scheduler_source="slurm_queue",
                progress_status="unavailable"
                if progress and status == "running"
                else "not_requested",
            )
            for field in ("reason", "dependency_status", "dependency", "partition", "time"):
                if field == "time" and status == "pending":
                    continue
                value = row.get(field)
                if field == "dependency":
                    value = _slurm_value(value)
                if value is not None:
                    rows[job]["elapsed" if field == "time" else field] = value
            # squeue %R is the assigned host list for running jobs, a reason for pending jobs.
            if status == "running":
                allocation_resources(rows[job], row.get("user"), row.get("reason"))
            if status == "unknown":
                rows[job]["warnings"] = ["scheduler_state_requires_confirmation"]
        accounting = queue.get("terminal_allocations") or {}
        if not isinstance(accounting, dict):
            issues.append("queue_accounting_invalid")
            accounting = {}
        for job in paths:
            if job not in rows:
                account = accounting.get(job)
                if (
                    isinstance(account, dict)
                    and queue.get("completeness") == "complete"
                    and account.get("WorkDir") == controls.get(job, paths[job])
                    and account.get("JobId") == job
                ):
                    item = SnapshotRows(
                        {
                            "status": queue["status"],
                            "target": target,
                            "observed_at": queue_stamp,
                            "scheduler_timezone": "UTC",
                            "transport_receipt": queue.get("execution"),
                            "queue": {"completeness": "complete", "jobs": []},
                            "jobs": {"lookup_by_job": {job: account}},
                        }
                    ).summary(summarize, job, paths[job], include_progress=False)
                    if item["identity"] == "matched" and item.get("scheduler_terminal_confirmed"):
                        item = bind_submission(item)
                        if item["identity"] != "matched":
                            rows[job] = item
                            continue
                        item.update(progress_status="not_requested", detail_source="sacct")
                        if item.get("allocation_status") == "cancelled_before_start":
                            item["progress_status"] = "not_started"
                            rows[job] = item
                            continue
                        if not want_logs:
                            rows[job] = item
                            continue
                if queue.get("completeness") == "complete" or queue_jobs:
                    absent.append(job)
            elif (
                rows[job].get("warnings") == ["submission_time_unconfirmed"]
                or (rows[job]["status"] == "running" and (progress or want_logs))
            ):
                active.append(job)
            elif rows[job].get("warnings") == ["scheduler_state_requires_confirmation"]:
                absent.append(job)
    else:
        active = list(paths)
    pinned = set(args.get("detail_job_ids", [])) | set(args.get("structure_checks", {}))
    if progress and args.get("inspection_level") != "summary" and not resume and len(paths) > 32:
        # A large queue can resolve completed allocations without a progress probe.
        # Only bring a bounded subset back into the exact, directory-bound probe.
        ordered = [j for j in paths if j in pinned and (rows.get(j) or {}).get("status") != "pending"]
        ordered.extend(j for j, row in rows.items()
                       if j not in pinned and row.get("detail_source") == "sacct")
        front = ordered[:budget.remaining]
        chosen = set(front)
        active = front + [j for j in active if j not in chosen]
        absent = [j for j in absent if j not in chosen]
    legacy_native = args.get("include_intermediate") and not any(k in args for k in inspection_options())
    pending_active = []
    pending_absent = []
    rechecked = set()
    active_start = absent_start = 0
    while active_start < len(active) or absent_start < len(absent):
        selected = active[active_start : active_start + 32]
        count = len(selected)
        active_start += count
        absent_end = absent_start + 64 - count
        jobs = selected + absent[absent_start:absent_end]
        absent_start = absent_end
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
            if any(_transport_gap(issue) or _permission_gap(issue) for issue in issues):
                pending_active.extend(active[active_start:])
                pending_absent.extend(absent[absent_start:])
                break
            continue
        try:
            index = SnapshotRows(snapshot)
        except (AttributeError, TypeError, ValueError):
            issues.append("remote_vasp_monitor_snapshot_invalid_payload")
            pending_active.extend(selected)
            pending_absent.extend(jobs[count:])
            continue
        selected_ids = set(selected)
        for job in jobs:
            item = index.summary(
                summarize, job, paths[job], include_progress=progress and job in selected_ids
            )
            item = bind_submission(item)
            if item["identity"] != "matched":
                item["status"] = "unknown"
            # The wide queue is a separate observation, not an allocation receipt.
            # Only a fresh read in this call can supplement the detailed snapshot.
            initial = rows.get(job) or {}
            if (
                queue_stamp is not None
                and initial.get("identity") == item["identity"] == "matched"
                and initial.get("status") == item["status"] == "running"
                and initial.get("scheduler_state") == item.get("scheduler_state")
                and initial.get("workdir") == item.get("workdir")
                and not _slurm_value((item.get("resources") or {}).get("partition"))
                and isinstance(partition := _slurm_value(initial.get("partition")), str)
            ):
                item.update(partition=partition, partition_source="slurm_queue")
            if (
                item["identity"] == "matched"
                and item.get("dependency_status") in {None, "unknown"}
                and job in rows
                and rows[job].get("dependency_status")
            ):
                item.update(
                    dependency_status=rows[job]["dependency_status"],
                    dependency=rows[job].get("dependency"),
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
            if item["identity"] == "matched":
                allocation = (index.jobs.get("lookup_by_job") or {}).get(job) or {}
                if (want_logs and item["status"] != "pending" and allocation.get("StartTime")
                        and item.get("allocation_status") != "cancelled_before_start"):
                    item["allocation_start_time"] = allocation["StartTime"]
                rechecked.add(job)
            if item["status"] == "unknown" or (
                job in selected_ids and item.get("progress_status") == "unavailable"
            ):
                (pending_active if job in selected_ids else pending_absent).append(job)
        if progress and not snapshot.get("deadline_exceeded") and not any(map(_permission_gap, issues)):
            def fetch_detail(directories, finals):
                return fetch(
                    "remote_vasp_monitor_snapshot", remote_root=root,
                    workdirs=directories, inspection_terminal_workdirs=finals,
                )

            # Explicit intermediate reads already have a separate native evidence pass.
            options = dict(args, inspection_level="summary") if legacy_native else args
            attach_inspections(snapshot, [rows[j] for j in jobs], options, fetch_detail, budget)
        if snapshot.get("deadline_exceeded"):
            issues.append("overview_deadline_exceeded")
            pending_active.extend(active[active_start:])
            pending_absent.extend(absent[absent_start:])
            break
    evidence_reads = {}
    pending_native = []
    if legacy_native and progress and not any(map(_permission_gap, issues)):
        if resume and not resume["pending_batches"].get("queue"):
            exact = set(resume["pending_batches"].get("native", [])) | rechecked
            native_rows = {job: rows[job] for job in exact if job in rows}
        else:
            native_rows = rows
        evidence_reads, pending_native = enrich_native_evidence(
            native_rows, target, root, fetch, deadline=deadline
        )
    pending_logs = []
    log_bytes = 0
    if want_logs and not any(map(_permission_gap, issues)):
        candidates = rows.values()
        if resume and not resume["pending_batches"].get("queue"):
            candidates = [row for job, row in rows.items() if job in rechecked]
        eligible = [
            row
            for row in candidates
            if row.get("identity") == "matched"
            and row.get("allocation_status") != "cancelled_before_start"
            and (row["status"] == "running" or row.get("scheduler_terminal_confirmed"))
        ]
        started = time.monotonic()
        log_reads, pending_logs, log_bytes = read_engine_logs(
            eligible,
            engine,
            {
                job: evidence.get("output_selector", {})
                for job, evidence in args.get("_overview_output_arguments", {}).items()
            },
            target,
            root,
            deadline=deadline,
            previous_jobs=previous_jobs,
        )
        reads += log_reads
        if eligible:
            timings["engine_log_tail"] += round(time.monotonic() - started, 3)
        if any(row["engine_evidence"]["status"] == "permission_denied" for row in eligible):
            issues.append("engine_log_permission_denied")
        if pending_logs:
            issues.append("engine_log_recheck_pending")
    if progress:
        for job, path in paths.items():
            if job not in rows:
                rows[job] = _unknown(job, path, "unresolved_job")
            row = rows[job]
            if row.get("allocation_status") == "cancelled_before_start":
                row.update(classification_state="cancelled_before_start", evidence_level="summary",
                           inspection_status="observed", progress_status="not_started")
                continue
            if "classification_state" not in row:
                row["classification_state"] = {
                    "completed": "completed_unverified", "pending": "pending",
                    "failed": "runtime_failed", "cancelled": "runtime_failed", "running": "running",
                }.get(row["status"], "unknown")
                row["evidence_level"] = "summary"
                row["inspection_status"] = {
                    "pending": "observed", "unknown": "unknown",
                }.get(row["status"], "partial")
    return dict(
        source="resumed" if resume else "live",
        observed_at=stamp,
        age_seconds=_age(stamp),
        freshness="mixed_observation_times" if resume else "current_poll",
        target=target,
        issues=issues,
        reads=reads,
        query_seconds=dict(timings),
        pending_batches=dict(
            active=pending_active,
            absent=pending_absent,
            native=pending_native,
            logs=pending_logs,
            queue=pending_queue,
        ),
        **({"native_evidence_reads": evidence_reads} if evidence_reads else {}),
        **({"engine_log_bytes_read": log_bytes} if want_logs else {}),
        jobs=[rows.get(j) or _unknown(j, p, "unresolved_job") for j, p in paths.items()],
    )


def _hash(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


_CACHE_PREFIX = b'{"sha256":"'
_CACHE_RESULT = b'","result":'
_CACHE_DECODER = json.JSONDecoder()
_CACHE_ENCODER = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False)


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
                    decoded = body.decode("utf-8")
                    result, end = _CACHE_DECODER.raw_decode(decoded)
                    if isinstance(result, dict) and decoded[end:] == "\n}\n":
                        result["page_token"] = digest
                        return result
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return None


def _previous_slot(slot):
    return slot.with_suffix(".previous")


def _write_saved(slot, result, *, preserve_previous=False):
    # Caller holds the scope lock. Reuse the integrity digest as the scope-bound page token.
    hasher = hashlib.sha256(slot.name.encode("ascii") + b"\n")
    with tempfile.NamedTemporaryFile(dir=slot.parent, delete=False) as handle:
        path = Path(handle.name)
        try:
            handle.write(_CACHE_PREFIX + b"0" * 64 + _CACHE_RESULT)
            for block in _cache_blocks(result):
                hasher.update(block)
                handle.write(block)
            handle.write(b"}\n")
            digest = hasher.hexdigest()
            handle.seek(len(_CACHE_PREFIX))
            handle.write(digest.encode("ascii"))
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


def _cache_blocks(result):
    """Hash and write the same bytes, with bounded encoding for large row arrays."""
    yield b"{"
    for index, (key, value) in enumerate(result.items()):
        if index:
            yield b","
        yield _CACHE_ENCODER.encode(key).encode() + b":"
        if isinstance(value, list) and len(value) > 128:
            yield b"["
            for start in range(0, len(value), 128):
                if start:
                    yield b","
                yield _CACHE_ENCODER.encode(value[start : start + 128])[1:-1].encode()
            yield b"]"
        else:
            yield _CACHE_ENCODER.encode(value).encode()
    yield b"}\n"


_VOLATILE_PROGRESS = {"remaining_walltime_seconds", "last_output_mtime_epoch_seconds"}
_DETAILED_FIELDS = {
    "monitor_health",
    "recorded_evidence",
    "progress",
    "numerical_evidence",
    "engine_evidence",
    "runtime_evidence",
    "warnings",
    "anomalies",
}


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
    engine = row.get("engine_evidence") or {}
    runtime = row.get("runtime_evidence") or {}
    return (
        progress or None,
        row.get("neb_progress"),
        tuple(row.get(k) for k in ("classification_state", "inspection_status", "active_fmax",
                                   "ediffg", "scf_status", "output_freshness", "inspection_blockers")),
        evidence or None,
        (monitor.get("status"), monitor.get("worker_status")),
        row.get("recorded_evidence"),
        tuple(
            runtime.get(key)
            for key in (
                "ionic_iteration",
                "electronic_iteration",
                "last_reported_total_moment_mu_b",
            )
        )
        if runtime
        else None,
        (
            engine.get("status"),
            engine.get("allocation_epoch"),
            engine.get("files"),
            engine.get("startup_symptoms"),
        )
        if engine
        else None,
        tuple(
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
                "estimated_start_time",
                "scheduler_timezone",
                "allocation_status",
                "allocation_epoch",
                "scheduler_login",
                "cancellation",
                "allocated_nodes",
                "scheduler_limit_utc",
                "exit_utc",
                "exit_code",
                "native_read_status",
                "terminal_unconfirmed",
            )
        ),
    )


def _observation_changed(before, after):
    # Wide queues mostly contain pending jobs with no engine or monitor evidence.
    # Their scheduler fields can be compared without allocating progress projections.
    if (
        before.get("scheduler_source") == after.get("scheduler_source") == "slurm_queue"
        and after["status"] == "pending"
        and _DETAILED_FIELDS.isdisjoint(before)
        and _DETAILED_FIELDS.isdisjoint(after)
    ):
        return (
            before.get("reason") != after.get("reason")
            or before.get("dependency_status") != after.get("dependency_status")
            or before.get("dependency") != after.get("dependency")
            or before.get("partition") != after.get("partition")
            or before.get("scheduler_state") != after.get("scheduler_state")
        )
    return _changed_fields(before) != _changed_fields(after)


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


def _overview_directory():
    evidence = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", "")
    directory = Path(evidence) / "status-overviews"
    if (
        evidence
        and directory.is_absolute()
        and not directory.is_symlink()
        and not directory.parent.is_symlink()
    ):
        return directory
    return None


def _cursor_scope(args):
    return _hash(
        [
            str(Path(args["project_root"]).resolve()),
            os.geteuid() if hasattr(os, "geteuid") else Path.home().resolve().as_posix(),
            os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_DSN"),
            os.environ.get("CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA"),
            args["execution_mode"],
            runtime_server_version(),
        ]
    )


def _overview_slot(args):
    if directory := _overview_directory():
        selector = next(key for key in ("expected_jobs", "task_ids", "status_scope") if key in args)
        selected = args[selector]
        if selector == "task_ids":
            selected = sorted(selected)
        key = _hash(
            [
                runtime_server_version(),
                "project-status-overview-v5",
                _cursor_scope(dict(args, project_root=args.get("project_root") or ".")),
                normalize_remote_target(args["target"]) if args.get("target") else None,
                args.get("remote_root"),
                selector,
                selected,
                args.get("manifest_path"),
                args.get("engine", "vasp"),
                args["execution_mode"],
                args.get("include_progress", True),
                args.get("include_intermediate", False),
                {k: args[k] for k in inspection_options() if k in args},
            ]
        )
        return directory / (key + ".json")
    return None


_PAGE_CURSOR = re.compile(r"([a-f0-9]{64})\.([a-f0-9]{64})\.([1-9][0-9]{0,9})")
_SINCE_CURSOR = re.compile(r"([a-f0-9]{64})\.([a-f0-9]{64})")
_BINDING_FIELDS = ("expected_jobs", "task_ids", "status_scope", "manifest_path", "target", "remote_root")
_PAGE_FIELDS = (
    *inspection_options(),
    "engine",
    "receipt_detail",
    "include_progress",
    "include_intermediate",
    "anomalies_only",
    "node_filter",
    "anomaly_reasons",
    "changes_only",
    "limit",
)


def _page_context(args):
    if args.get("project_root"):
        return dict(
            scope=_cursor_scope(args),
            view={key: args[key] for key in _PAGE_FIELDS if key in args},
            selection={k: args[k] for k in _BINDING_FIELDS if k in args},
            timeout_seconds=args.get("timeout_seconds"),
        )
    return None


def _refresh_from_cursor(args):
    """Restore a query, never the old job bindings or authorization, for a new observation."""
    allowed = {"project_root", "since_cursor", "execution_mode", "execute", "max_age_seconds",
               "timeout_seconds", "stale_if_error_seconds", "limit", "receipt_detail"}
    if not args.get("project_root") or args.keys() - allowed:
        raise ValueError("overview_refresh_requires_project_and_original_mode")
    cursor = _SINCE_CURSOR.fullmatch(args["since_cursor"])
    directory = _overview_directory()
    if not cursor or not directory:
        raise ValueError("overview_cursor_invalid")
    key, token = cursor.groups()
    slot = directory / (key + ".json")
    saved = _read_saved(slot, token=token)
    if not saved:
        raise ValueError("overview_baseline_changed")
    context = saved.get("_page_context") or {}
    if context.get("scope") != _cursor_scope(args):
        raise ValueError("overview_cursor_scope_mismatch")
    selection = context.get("selection") or {}
    view = context.get("view") or {}
    if not selection or selection.keys() - set(_BINDING_FIELDS) or view.keys() - set(_PAGE_FIELDS):
        raise ValueError("overview_cursor_selection_invalid")
    query = {**selection, **view, **args, "changes_only": True, "since_token": token}
    query.pop("since_cursor")
    if context.get("timeout_seconds") is not None:
        query.setdefault("timeout_seconds", context["timeout_seconds"])
    if _overview_slot(query) != slot:
        raise ValueError("overview_cursor_selection_mismatch")
    return query


def _cursor_page(args):
    cursor = _PAGE_CURSOR.fullmatch(args["page_cursor"])
    directory = _overview_directory()
    if not cursor or not directory:
        raise ValueError("overview_cursor_invalid")
    scope_key, token, offset = cursor.groups()
    slot = directory / (scope_key + ".json")
    found = _page(dict(args, page_token=token), slot)
    context = found.get("_page_context") or {}
    if context.get("scope") != _cursor_scope(args):
        raise ValueError("overview_cursor_scope_mismatch")
    return found, dict(args, **context["view"], offset=int(offset)), slot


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
    if "engine_log_bytes_read" in found:
        found["engine_log_bytes_read"] = 0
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


def _cached_result(previous, *, age, since):
    result = dict(
        previous,
        source="cached",
        freshness=_cache_freshness(previous),
        age_seconds=age,
        reads=0,
        query_seconds={},
    )
    if "engine_log_bytes_read" in result:
        result["engine_log_bytes_read"] = 0
    if since:
        result.update(
            changes={},
            previous_observed_at=previous["observed_at"],
            previous_token=since,
            unchanged=True,
        )
    return result


def _cached_manifest(args, slot):
    max_age = args.get("max_age_seconds", 0)
    since = args.get("since_token")
    if not max_age or (args.get("changes_only") and not since):
        return None
    path = _manifest_file(args)
    with path.open("rb") as stream:
        signature = _manifest_identity(path, stream)
    previous = _read_saved(slot)
    if not previous or previous.get("manifest_identity") != signature:
        return None
    target = normalize_remote_target(args.get("target"))
    root = args.get("remote_root") or remote_project_root_for_target(target)[0]
    age = _age(previous["observed_at"])
    if (
        (previous["target"], previous["remote_root"]) == (target, root)
        and age is not None
        and 0 <= age <= max_age
        and not previous["issues"]
        and all(row["status"] != "unknown" for row in previous["jobs"])
    ):
        if since and since != previous["page_token"]:
            if since == previous.get("previous_token"):
                return _cached_result(previous, age=age, since=None)
            return None
        return _cached_result(previous, age=age, since=since)
    return None


def _batch(
    args, target, root, paths, names, revisions, monitors, skipped, recorded, slot, *, live=None
):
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
        return _observe(
            args,
            target,
            root,
            paths,
            names,
            revisions,
            monitors,
            skipped,
            recorded,
            slot,
            busy,
            live=live,
        )


def _observe(
    args,
    target,
    root,
    paths,
    names,
    revisions,
    monitors,
    skipped,
    recorded,
    slot,
    busy,
    *,
    live=None,
):
    previous = _read_saved(slot)
    if previous and (previous["target"], previous["remote_root"]) != (target, root):
        previous = None
    manifest_identity = args.get("_manifest_identity")
    bindings = _hash(
        manifest_identity
        if manifest_identity
        else [paths, names, revisions, monitors, sorted(skipped), recorded]
    )
    same_bindings = previous and previous.get("bindings") == bindings
    age = _age(previous["observed_at"]) if previous else None
    since = args.get("since_token")
    current_token = previous.get("page_token") if previous else None
    complete = (
        previous
        and age is not None
        and age >= 0
        and not previous["issues"]
        and all(r["status"] != "unknown" for r in previous["jobs"])
    )
    if since and since != current_token:
        if (
            complete
            and same_bindings
            and age <= args.get("max_age_seconds", 0)
            and args.get("max_age_seconds", 0) > 0
            and previous.get("previous_token") == since
        ):
            # Independent clients can consume the same retained delta after one refresh.
            return _cached_result(previous, age=age, since=None)
        raise ValueError("overview_baseline_changed")
    if (
        complete
        and same_bindings
        and args.get("max_age_seconds", 0) > 0
        and age <= args["max_age_seconds"]
        and (since or not args.get("changes_only"))
    ):
        return _cached_result(previous, age=age, since=since)
    resume = None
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
                and not any(map(_permission_gap, previous["issues"]))
            )
            else None
        )
        previous_jobs = (
            {_allocation_key(row): row for row in previous["jobs"]}
            if previous
            and args.get("include_intermediate")
            and args["engine"] in (LOG_ENGINES | {"all"})
            else None
        )
        if live:
            result = live(resume=resume, previous_jobs=previous_jobs)
        else:
            with snapshot_connection_scope(target) if len(paths) > 32 else nullcontext():
                result = _live(
                    dict(args, _overview_output_arguments=recorded),
                    target,
                    root,
                    paths,
                    resume=resume,
                    previous_jobs=previous_jobs,
                )
    if resume and not result["reads"] and result["issues"] == ["site_refresh_in_progress"]:
        return dict(
            _cached_result(resume, age=age, since=since),
            source="resumed",
            issues=result["issues"],
            site_observations=result["site_observations"],
        )
    denied = any(map(_permission_gap, result["issues"]))
    stale_limit = args.get("stale_if_error_seconds", 0)
    transport_gap = any(map(_transport_gap, result["issues"]))
    if complete and same_bindings and not denied and stale_limit > 0 and (busy or transport_gap):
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
                **(
                    {"engine_log_bytes_read": result.get("engine_log_bytes_read", 0)}
                    if "engine_log_bytes_read" in previous
                    else {}
                ),
                refresh_attempted_at=result["observed_at"],
                changes={},
                changes_unavailable=True,
                previous_observed_at=None,
                previous_token=None,
            )
    if busy:
        return result
    if denied:
        return dict(result, changes_unavailable=True, skipped_tasks=skipped)
    monitored = []
    for row in result["jobs"]:
        key = _allocation_key(row)
        row.pop("monitor_health", None)
        if key in monitors:
            row["monitor_id"] = monitors[key]
            monitored.append(row)
    _include_monitor_health(
        args, target, monitored, include_evidence=args.get("include_progress", True)
    )
    old = {_allocation_key(r): r for r in previous["jobs"]} if previous else {}
    changes = Counter()
    for row in result["jobs"]:
        for field in (
            "previous_status",
            "updated",
            "binding_change",
            "previous_workdir",
            "cleared_anomaly_reasons",
            "unconfirmed_anomaly_reasons",
            "previous_allocation_anomaly_reasons",
        ):
            row.pop(field, None)
        job = _allocation_key(row)
        if job in names:
            row["task_id"] = names[job]
            row["binding_revision"] = list(revisions[job])
        row.pop("recorded_evidence", None)
        if job in recorded:
            row["recorded_evidence"] = recorded[job]
        if job in old:
            before = old[job]
            change = _binding_change(before, row)
            if change:
                changes[change] += 1
                row["binding_change"] = change
                if before["workdir"] != row["workdir"]:
                    row["previous_workdir"] = before["workdir"]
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
            elif _observation_changed(before, row):
                changes["updated"] += 1
                row["updated"] = True
            if (
                row.get("binding_change")
                or row.get("previous_status")
                or row.get("updated")
                or before.get("unconfirmed_anomaly_reasons")
            ):
                _carry_cleared_reasons(before, row)
        elif previous:
            changes["added"] += 1
            row["binding_change"] = "added"
    removed = [
        {
            k: before[k]
            for k in ("job_id", "workdir", "task_id", "site", "engine", "allocation_key")
            if k in before
        }
        | dict(
            status="removed",
            binding_change="removed",
            observed_at=result["observed_at"],
            identity="not_applicable",
        )
        | (
            {"previous_allocation_anomaly_reasons": reasons}
            if (reasons := _prior_anomaly_reasons(before))
            else {}
        )
        for job, before in old.items()
        if job not in paths
    ]
    if removed:
        changes["removed"] = len(removed)
    result.update(
        bindings=bindings,
        completed_at=datetime.now(UTC).isoformat(),
        remote_root=root,
        skipped_tasks=skipped,
        removed_bindings=removed,
        changes=dict(changes),
        previous_observed_at=previous["observed_at"] if previous else None,
        previous_token=current_token,
    )
    if context := _page_context(args):
        result["_page_context"] = context
    if manifest_identity:
        result["manifest_identity"] = manifest_identity
    if any(
        r["status"] == "running" and r.get("progress_status") == "unavailable"
        for r in result["jobs"]
    ):
        result["issues"].append("running_progress_unavailable")
    if result["pending_batches"].get("native"):
        result["issues"].append("native_evidence_recheck_pending")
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


def _current_failure(row, issue):
    if (row.get("engine", "vasp") != "vasp" or row.get("identity", "matched") != "matched"
            or row.get("status", "failed") != "failed" or row.get("terminal_unconfirmed")
            or row.get("scheduler_terminal_confirmed") is False or row.get("binding_change") not in (None, "added")
            or type(issue.get("signal_scan_complete")) is not bool or issue.get("signal_rank_conflict")
            or issue.get("signal_multiple_launches")
            or issue.get("phase") not in ("startup", "electronic", "ionic", "unknown")):
        return False
    counts = issue.get("signal_counts")
    first = issue.get("first_observed_signal")
    if (not isinstance(counts, dict) or type(first) is not int or str(first) not in counts
            or any(type(n) is not int or n <= 0 for n in counts.values())):
        return False
    expected = "vasp_segmentation_fault" if "11" in counts else f"signal_{first}"
    if issue.get("failure_class") not in (expected, "scheduler_out_of_memory"):
        return False
    path = row.get("workdir")
    digest = issue.get("signal_workdir_sha256")
    if path and digest and (not isinstance(path, str)
                            or hashlib.sha256(normalize_scheduler_workdir(path).encode()).hexdigest() != digest):
        return False
    # A recycled id may point to the same directory, even without a prior overview.
    offset = 0 if row.get("scheduler_timezone") == "UTC" else row.get("scheduler_utc_offset_seconds")
    started = _instant(row.get("allocation_epoch"), offset)
    if started is None:
        # Slurm may emit a truthy "Unknown" start; submission remains a
        # valid lower bound for evidence from the current allocation.
        started = _instant(row.get("allocation_submit_time"), offset)
    if started is not None:
        modified = issue.get("signal_mtime_ns")
        observed = _instant(row["recorded_evidence"].get("observed_at"), None)
        if (type(modified) is int and modified / 1e9 < started) or (observed is not None and observed < started):
            return False
    return True


def _repeated_signals(rows, default_target=None, *, page=None):
    """Compare symptoms across distinct allocations, never infer a common cause."""
    groups = {}
    mixed = {}
    seen = {}
    conflicts = set()
    for row in rows:
        job = str(row.get("job_id") or "")
        target = row.get("site") or row.get("target") or default_target
        identity = (target, job)
        issue = (row.get("recorded_evidence") or {}).get("failure")
        if not job or not isinstance(issue, dict) or not _current_failure(row, issue):
            conflicts.add(identity)
            continue
        context = issue.get("signal_context") or {}
        if not isinstance(context, dict) or not all(isinstance(v, str) for v in context.values()):
            conflicts.add(identity)
            continue
        version = context.get("vasp_version")
        first, phase = issue["first_observed_signal"], issue["phase"]
        complete = issue["signal_scan_complete"]
        key = (issue["failure_class"], phase, first, version)
        node = row.get("node") or (row.get("resources") or {}).get("node_list") or issue.get("node")
        item = dict(target=target, job_id=job, node=node if isinstance(node, str) else None,
                    signal_counts=issue["signal_counts"], signal_count_unit=issue.get("signal_count_unit"),
                    phase=phase, first_observed_signal=first, signal_scan_complete=complete,
                    main_loop_observed=issue.get("main_loop_observed"),
                    scheduler_exit_code=issue.get("scheduler_exit_code"), context=context)
        binding = (key, item, row.get("workdir"), row.get("allocation_epoch"), row.get("allocation_submit_time"))
        if identity in seen:
            if seen[identity] != binding:
                conflicts.add(identity)
            continue
        seen[identity] = binding
        if complete and phase != "unknown":
            groups.setdefault(key, {})[identity] = item
        # Rank order in a launcher report is not a chronology. A clipped log
        # may still establish coexistence, never a common phase or first cause.
        if (key[0] == "vasp_segmentation_fault" and first in (9, 11)
                and {"9", "11"} <= issue["signal_counts"].keys()
                and (complete or item["signal_count_unit"] == "ranks")):
            mixed[identity] = item

    mixed_keys = {seen[identity][0] for identity in mixed if identity not in conflicts}
    if len(mixed_keys) > 1 or any(
        not item["signal_scan_complete"] or item["phase"] == "unknown" for item in mixed.values()
    ):
        groups[("vasp_segmentation_fault", None, None, None)] = mixed

    visible = None if page is None else {
        (row.get("site") or row.get("target") or default_target, str(row["job_id"])) for row in page
    }
    repeated = []
    for (code, phase, first, version), members in groups.items():
        jobs = [item for identity, item in members.items() if identity not in conflicts]
        if len(jobs) < 2:
            continue
        nodes = {(item["target"], item["node"]) for item in jobs if item["node"]}
        different, unknown = [], []
        for field in ("input_sha256", "vasp_version", "binary_sha256", "script_sha256", "stack_limit", "mpi_type",
                      "launcher_version_sha256", "library_sha256", "compiler_sha256", "NPAR", "NCORE", "KPAR",
                      "LSCALAPACK", "threads", "ranks", "ranks_per_image"):
            values = {item["context"].get(field) for item in jobs}
            if None in values:
                unknown.append(field)
            if len(values - {None}) > 1:
                different.append(field)
        if any(not item["node"] for item in jobs):
            unknown.append("node")
        if len(nodes) > 1:
            different.append("node")
        for field in ("first_observed_signal", "phase", "signal_scan_complete"):
            observed = {j[field] for j in jobs}
            if "unknown" in observed:
                unknown.append(field)
            if len(observed - {"unknown"}) > 1:
                different.append(field)
        # Aggregate over the entire cohort. Bound detailed launch context to the
        # requested page so a large failure burst cannot swamp every receipt.
        shown = [dict(j) for j in jobs if visible is None or (j["target"], j["job_id"]) in visible]
        inputs = Counter(j["context"].get("input_sha256") for j in jobs)
        for j in shown:
            digest = j["context"].get("input_sha256")
            j["matching_input_fingerprint_jobs"] = inputs[digest] if digest else None
        repeated.append(dict(failure_class=code, phase=phase, first_observed_signal=first,
                             comparison_scope="same_phase_and_first_signal" if first else "coobserved_sigsegv_sigkill",
                             incomplete_scan_count=sum(not j["signal_scan_complete"] for j in jobs),
                             vasp_version=version, jobs=shown, job_count=len(jobs),
                             jobs_not_shown=len(jobs) - len(shown), cross_node=len(nodes) > 1,
                             different_fields=different, unknown_fields=unknown,
                             distinct_input_fingerprints=len(inputs.keys() - {None}),
                             root_cause_confirmed=False))
    return repeated


def _failure_type(row):
    if row.get("reason") == "DependencyNeverSatisfied":
        return "unsatisfied_dependency"
    if row.get("identity") == "mismatch":
        return "binding_conflict"
    return row["status"] if row["status"] in {"unknown", "failed", "cancelled"} else None


def _prior_anomaly_reasons(row):
    return list(dict.fromkeys((*anomaly_reasons(row), *row.get("unconfirmed_anomaly_reasons", ()))))


def _carry_cleared_reasons(before, row):
    previous = _prior_anomaly_reasons(before)
    if not previous:
        return
    if row.get("binding_change"):
        row["previous_allocation_anomaly_reasons"] = previous
        return
    current = anomaly_reasons(row)
    for reason in previous:
        if reason in current:
            continue
        if reason_unconfirmed(reason, row):
            row.setdefault("unconfirmed_anomaly_reasons", []).append(reason)
        else:
            row.setdefault("cleared_anomaly_reasons", []).append(reason)


def _row_for_page(row, by_anomalous_job, changed, *, args, result):
    target = row.get("site", result.get("target"))
    root = row.get("site_root", result.get("remote_root"))
    engine = row.get("engine", args["engine"])
    full = args.get("receipt_detail") == "full"
    include_progress = args.get("include_progress", True)
    observation_time = result.get("completed_at") or result.get("observed_at")
    result = dict(row)
    if row.get("scheduler_source") == "slurm_queue" and row.get("identity") == "matched":
        for field in ("reason", "dependency_status", "dependency", "partition", "elapsed"):
            result.setdefault(field, None)
    if reasons := by_anomalous_job.get(_allocation_key(row)):
        result["anomaly_reasons"] = reasons
    if not changed:
        result.pop("cleared_anomaly_reasons", None)
        result.pop("previous_allocation_anomaly_reasons", None)
    result = status_row(
        result,
        full=full,
        target=target,
        root=root if engine == "vasp" and include_progress else None,
    )
    overview_time = _parse_utc_timestamp(observation_time)
    for key in ("numerical_evidence", "engine_evidence"):
        if evidence := result.get(key):
            evidence_time = _parse_utc_timestamp(evidence.get("observed_at"))
            if overview_time and evidence_time:
                result[key] = dict(
                    evidence,
                    age_at_observation_seconds=max(
                        0.0, (overview_time - evidence_time).total_seconds()
                    ),
                )
    if (
        full
        and include_progress
        and root
        and target
        and engine in LOG_ENGINES
        and row.get("identity") == "matched"
        and row.get("allocation_status") != "cancelled_before_start"
        and (row["status"] == "running" or row.get("scheduler_terminal_confirmed"))
        and row.get("progress_status") != "observed"
    ):
        selector = (
            dict(project_root=args["project_root"], task_ids=[row["task_id"]])
            if row.get("task_id") and args.get("project_root")
            else dict(expected_jobs={row["job_id"]: row["workdir"]})
        )
        result["read_evidence"] = {
            "tool": "chem_compute_project_status",
            "scope": "exact_allocation_and_directory",
            "arguments": dict(
                selector,
                target=target,
                remote_root=root,
                engine=engine,
                include_intermediate=True,
                timeout_seconds=30,
                receipt_detail="full",
            ),
        }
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
        args = dict(args, execution_mode=mode.value)
        if "since_cursor" in args:
            args = _refresh_from_cursor(args)
            base["engine"] = args["engine"]
        args["engine"] = base["engine"]
        if "since_token" in args:
            args.setdefault("changes_only", True)
        base["execution_mode"] = mode.value
        slot = None
        cursor_page = "page_cursor" in args
        if cursor_page:
            allowed = {"project_root", "page_cursor", "execution_mode", "engine"}
            if not args.get("project_root") or engine_requested or args.keys() - allowed:
                raise ValueError("overview_cursor_requires_project_and_original_mode")
            result, args, slot = _cursor_page(args)
            base["engine"] = args["engine"]
        node = args.get("node_filter")
        if node and base["backend"] == "local":
            raise ValueError("node_filter_requires_remote_overview")
        if node and not cursor_page and base["engine"] == "all" and not args.get("target"):
            raise ValueError("node_filter_requires_one_target")
        reason_filter = set(args.get("anomaly_reasons", ()))
        anomaly_view = bool(args.get("anomalies_only") or reason_filter)
        if reason_filter.difference(ANOMALY_REASONS):
            raise ValueError("unknown_anomaly_reason")
        if base["backend"] == "local":
            if args.get("changes_only"):
                raise ValueError("change_filter_requires_remote_overview")
            if anomaly_view:
                raise ValueError("anomaly_filter_requires_remote_overview")
            return local_vasp_status(
                args, base, lifecycle_delegate_tool, _project_facade_resolve_local_path
            )
        if not cursor_page and "expected_jobs" not in args and not args.get("project_root"):
            raise ValueError("project_root_required_for_status_overview")
        if not cursor_page and (
            sum(k in args for k in ("expected_jobs", "task_ids", "status_scope", "monitor_id")) != 1
            or any(k in args for k in ("task_id", "job_ids", "remote_workdir"))
            or ("manifest_path" in args and "status_scope" not in args)
            or base["engine"] not in {"vasp", "gaussian", "orca", "gromacs", "md", "ml", "all"}
            or args.get("backend", "remote") != "remote"
            or (
                args.get("include_intermediate")
                and (
                    base["engine"] not in (LOG_ENGINES | {"vasp", "all"})
                    or not args.get("include_progress", True)
                    or "timeout_seconds" not in args
                    or "monitor_id" in args
                )
            )
            or (
                base["engine"] == "all"
                and any(key in args for key in ("expected_jobs", "manifest_path", "monitor_id"))
            )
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
        if cursor_page:
            pass
        elif "monitor_id" in args:
            if not base["execute_requested"]:
                return dict(base, status="planned")
            result = _monitor(args)
            if result["monitor_kind"] == "slurm" and not engine_requested:
                base["engine"] = "unknown"
        elif args.get("page_token") and base["execute_requested"]:
            slot = _overview_slot(args)
            result = _page(args, slot)
        elif base["engine"] == "all":
            slot = _overview_slot(args) if base["execute_requested"] else None
            result = _multi_site(args, slot)
            if result.get("status") == "planned":
                return dict(base, **result)
        elif (
            "manifest_path" in args
            and base["execute_requested"]
            and (cached := _cached_manifest(args, slot := _overview_slot(args)))
        ):
            result = cached
        else:
            target, root, paths, names, revisions, monitors, skipped, recorded = _bindings(args)
            if not base["execute_requested"]:
                return dict(
                    base, status="planned", total=len(paths), target=target, skipped_tasks=skipped
                )
            slot = _overview_slot(args)
            result = _batch(
                args,
                target,
                root,
                paths,
                names,
                revisions,
                monitors,
                skipped,
                recorded,
                slot,
            )
        rows = result.pop("jobs")
        skipped = result.pop("skipped_tasks", [])
        removed = result.pop("removed_bindings", [])
        result.pop("bindings", None)
        result.pop("manifest_identity", None)
        context = result.pop("_page_context", None)
        pending = sum(map(len, result.pop("pending_batches", {}).values()))
        result["pending_recheck_count"] = pending
        if pending and result.get("page_token") and result["source"] in {"live", "resumed"}:
            result["resume_token"] = result["page_token"]
        if (
            result["source"] == "refresh_in_progress"
            or "site_refresh_in_progress" in result["issues"]
            or any(map(_transport_gap, result["issues"]))
        ):
            result["retry_after_seconds"] = 1
        if (
            not args.get("include_intermediate")
            and (base["engine"] not in {"vasp", "all"} or result.get("monitor_kind") == "slurm")
            and args.get("include_progress", True)
        ):
            result["issues"] = [*result["issues"], "engine_progress_requires_single_task_status"]
        counts = Counter()
        classifications = Counter()
        failure_types = Counter()
        pending_reasons = Counter()
        dependency_counts = Counter()
        progress_counts = Counter()
        raw_anomalies = Counter()
        reasons_count = Counter()
        by_anomalous_job = {}
        missing_progress = 0
        for row in rows:
            status = row["status"]
            counts[status] += 1
            if row.get("classification_state"):
                classifications[row["classification_state"]] += 1
            progress = row.get("progress_status") or "unknown"
            progress_counts[progress] += 1
            if status == "pending":
                pending_reasons[row.get("reason") or "unknown"] += 1
                dependency_counts[row.get("dependency_status") or "unknown"] += 1
            if status == "running" and progress == "unavailable":
                missing_progress += 1
            if label := _failure_type(row):
                failure_types[label] += 1
            if reasons := anomaly_reasons(row):
                by_anomalous_job[_allocation_key(row)] = reasons
                reasons_count.update(reasons)
            if raw := row.get("anomalies"):
                raw_anomalies.update(raw)
        if missing_progress and "running_progress_unavailable" not in result["issues"]:
            result["issues"] = [*result["issues"], "running_progress_unavailable"]

        def priority(r):
            if _allocation_key(r) in by_anomalous_job:
                return 0
            if r.get("previous_status") or r.get("updated") or r.get("binding_change"):
                return 1
            return 2 if r["status"] == "running" else 3 if r["status"] != "pending" else 4

        changed = args.get("changes_only") and result.get("previous_observed_at")

        if node:
            matches, result["node_observation"] = node_observation(rows, result.get("target"), node, skipped)
            node_keys = {_allocation_key(row) for row in matches}

        def selected(row):
            if node and (row["status"] == "removed" or _allocation_key(row) not in node_keys):
                return False
            if changed and not (
                row.get("previous_status") or row.get("updated") or row.get("binding_change")
            ):
                return False
            if not changed and row["status"] == "removed":
                return False
            if anomaly_view:
                reasons = by_anomalous_job.get(_allocation_key(row), [])
                if changed:
                    reasons = reasons + row.get("cleared_anomaly_reasons", [])
                    reasons += row.get("unconfirmed_anomaly_reasons", [])
                    reasons += row.get("previous_allocation_anomaly_reasons", [])
                return reason_filter.intersection(reasons) if reason_filter else bool(reasons)
            return changed or args.get("receipt_detail") == "full" or priority(row) < 4

        shown = (
            []
            if result.get("unchanged")
            or (args.get("changes_only") and result.get("changes_unavailable"))
            else [row for group in (rows, removed) for row in group if selected(row)]
        )

        def order(row):
            job = row["job_id"]
            return (
                priority(row),
                (tuple(map(int, job.split("_"))) if job.replace("_", "").isdigit() else ()),
                job,
                row.get("site", ""),
                _allocation_key(row),
            )

        start = args.get("offset", 0)
        end = start + args.get("limit", 50)
        page = heapq.nsmallest(end, shown, key=order)[start:end]
        next_offset = end if end < len(shown) else None
        next_cursor = {}
        if (
            slot and context and context.get("selection") and result.get("page_token")
            and context["view"].get("node_filter") == node
            and result["source"] in {"live", "resumed", "cached"}
        ):
            next_cursor["next_observation"] = {
                "tool": "chem_compute_project_status",
                "arguments": {
                    "project_root": args["project_root"], "execution_mode": mode.value,
                    "since_cursor": f"{slot.stem}.{result['page_token']}",
                    # An interrupted read may resume within the caller's freshness
                    # budget. A complete observation must not turn into a cache loop.
                    **({"max_age_seconds": args["max_age_seconds"]}
                       if pending and args.get("max_age_seconds") else {}),
                },
            }
        if (
            next_offset is not None
            and slot
            and result["source"] != "stale"
            and result.get("page_token")
            and context
            and (cursor_page or context == _page_context(args))
        ):
            next_cursor["next_page_cursor"] = f"{slot.stem}.{result['page_token']}.{next_offset}"
        partial = skipped or result["issues"] or counts["unknown"]
        jobs = [
            _row_for_page(row, by_anomalous_job, changed, args=args, result=result) for row in page
        ]
        _include_monitor_health(args, result.get("target"), jobs)
        return dict(
            base,
            **result,
            **next_cursor,
            status="partial" if partial else "ok",
            progress_unavailable=missing_progress,
            **({"classification_counts": dict(classifications)} if classifications else {}),
            anomalies=dict(raw_anomalies),
            anomaly_reason_counts=dict(reasons_count),
            **({"failure_types": dict(failure_types)} if failure_types else {}),
            repeated_signals=_repeated_signals(rows, result.get("target"), page=page),
            dependency_counts=dict(dependency_counts),
            progress_counts=dict(progress_counts),
            counts=dict(counts),
            allocation_summary=allocation_summary(rows, result.get("target")),
            total=len(rows),
            skipped_tasks=skipped,
            jobs=jobs,
            selected_count=len(shown),
            anomaly_jobs=len(by_anomalous_job),
            next_offset=next_offset,
            execution_performed=bool(result.get("reads")),
            pending_reasons=dict(pending_reasons),
        )
    except (KeyError, ValueError, TypeError, OSError) as exc:
        return dict(base, status="blocked", blockers=[str(exc)[:200]], execution_performed=False,
                    **monitor_storage.lookup_hint(str(exc)))
