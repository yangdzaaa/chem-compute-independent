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
from chem_compute_ops.project_task_store import read_task_authority_page
from chem_mcp_shared import (
    normalize_remote_target,
    remote_project_root_for_target,
    remote_read_path_blocker,
    snapshot_connection_scope,
)
from mcp_identity import runtime_server_version
from mcp_lifecycle_status import job_progress_summary as _summary
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION
from mcp_project_context import _project_facade_resolve_local_path
from mcp_router_call import lifecycle_delegate_tool
from project_monitor_control import background_monitor_control
from project_monitor_values import _json_bytes, _parse_utc_timestamp


def _project_records(args):
    wanted = set(args.get("task_ids") or [])
    project = str(Path(args["project_root"]).resolve())
    query = {"project_root": args["project_root"], "engine": "vasp"}
    while True:
        page = read_task_authority_page(query, limit=250)
        for entry in page["entries"]:
            record = entry["payload"].get("record") or {}
            if wanted and record.get("task_id") not in wanted:
                continue
            if record.get("project_root") != project:
                raise ValueError("task_record_project_mismatch")
            yield record
            if wanted:
                wanted.remove(record["task_id"])
                if not wanted:
                    return
        if not page["has_more"]:
            break
        query["cursor"] = page["next_cursor"]


def _bindings(args):
    target = args.get("target")
    root = args.get("remote_root")
    paths = {}
    names = {}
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
        skipped.extend(sorted(set(args.get("task_ids", [])) - set(names.values()) - set(skipped)))
    if not paths:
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
    return target, root, paths, names, skipped


def _age(stamp):
    observed = _parse_utc_timestamp(stamp)
    return (datetime.now(UTC) - observed).total_seconds() if observed else None


def _unknown(job, path, reason):
    return dict(job_id=job, workdir=path, status="unknown", identity="unknown", warnings=[reason])


def _monitor(args):
    selector = dict(project_root=args["project_root"], monitor_id=args["monitor_id"])
    state = background_monitor_control(dict(selector, action="status"), read_only=True)
    if state["monitor"].get("project_root") != str(Path(args["project_root"]).resolve()):
        raise ValueError("monitor_project_mismatch")
    settings = state["monitor"]["settings"]
    if settings.get("monitor_kind", "vasp") != "vasp":
        raise ValueError("vasp_monitor_required")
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
    rows = []
    for job in settings["job_ids"]:
        path = (lookup.get(job) or {}).get("WorkDir")
        if path and path in settings["workdirs"]:
            rows.append(_summary(snapshot, job, path))
        else:
            rows.append(_unknown(job, None, "monitor_job_directory_unconfirmed"))
    stamp = snapshot.get("observed_at")
    return dict(
        source="monitor",
        target=settings["target"],
        observed_at=stamp,
        age_seconds=_age(stamp),
        worker_heartbeat=state.get("worker_heartbeat"),
        monitor_status=state["monitor"].get("status"),
        snapshot_ref=ref,
        snapshot_sha256=receipt.get("snapshot_sha256"),
        jobs=rows,
        issues=["monitor_heartbeat_overdue"]
        if (state.get("worker_heartbeat") or {}).get("status") == "overdue"
        else [],
    )


def _live(args, target, root, paths):
    stamp = datetime.now(UTC).isoformat()
    deadline = time.monotonic() + args.get("timeout_seconds", 60)
    progress = args.get("include_progress", True)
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
            issues.append(tool + ("_timeout" if isinstance(exc, TimeoutError) else "_remote_unreachable"))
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
        if result.get("status") == "partial":
            issues.append(tool + "_partial")
        return result

    rows = {}
    active = []
    absent = []
    if len(paths) > 32:
        queue = fetch(
            "remote_slurm_queue", own_jobs_only=True, workdir_prefix=root.rstrip("/") + "/",
            **({"accounting_job_ids": list(paths)}
               if len(paths) <= 2048 and len(",".join(paths)) <= 16000 else {}),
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
                }
                continue
            state = row.get("state", "UNKNOWN")
            rows[job] = dict(
                job_id=job,
                workdir=path,
                status=state.lower(),
                scheduler_state=state,
                identity="matched",
                reason=row.get("reason"),
                dependency_status=row.get("dependency_status"),
                dependency=row.get("dependency"),
                partition=row.get("partition"),
                elapsed=row.get("time"),
                progress_status="unavailable"
                if progress and state == "RUNNING"
                else "not_requested",
            )
        for job in paths:
            if job not in rows:
                account = queue.get("terminal_allocations", {}).get(job)
                if (
                    account and queue.get("completeness") == "complete"
                    and account.get("WorkDir") == paths[job] and account.get("JobId") == job
                ):
                    item = _summary({
                        "status": queue["status"], "target": target, "observed_at": stamp,
                        "transport_receipt": queue["execution"],
                        "queue": {"completeness": "complete", "jobs": []},
                        "jobs": {"lookup_by_job": {job: account}},
                    }, job, paths[job])
                    if item["identity"] == "matched" and item.get("scheduler_terminal_confirmed"):
                        item.update(progress_status="not_requested", detail_source="sacct")
                        rows[job] = item
                        continue
                if queue.get("status") in {"ok", "no_jobs", "partial", "parse_warning"}:
                    absent.append(job)
            elif rows[job]["status"] == "running" and progress:
                active.append(job)
            elif rows[job]["status"] not in {"running", "pending", "unknown"}:
                absent.append(job)
    else:
        active = list(paths)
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
            break
        for job in jobs:
            item = _summary(snapshot, job, paths[job])
            if not progress or job not in selected:
                item["progress_status"] = "not_requested"
            if item["identity"] != "matched":
                item["status"] = "unknown"
            if (
                item["identity"] == "matched"
                and not item.get("dependency_status")
                and job in rows
                and rows[job].get("dependency_status")
            ):
                item.update(
                    dependency_status=rows[job]["dependency_status"],
                    dependency=rows[job]["dependency"],
                )
            rows[job] = item
        if snapshot.get("deadline_exceeded"):
            issues.append("overview_deadline_exceeded")
            break
    return dict(
        source="live",
        observed_at=stamp,
        age_seconds=_age(stamp),
        target=target,
        issues=issues,
        reads=reads,
        query_seconds=dict(timings),
        jobs=[rows.get(j) or _unknown(j, p, "unresolved_job") for j, p in paths.items()],
    )


def _hash(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _read_saved(slot):
    if slot and not slot.is_symlink() and slot.is_file():
        try:
            entry = json.loads(slot.read_bytes())
            if entry["sha256"] == _hash([slot.name, entry["result"]]):
                return dict(entry["result"], page_token=entry["sha256"])
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return None


def _write_saved(slot, result):
    # Caller holds the scope lock. Reuse the integrity digest as the scope-bound page token.
    digest = _hash([slot.name, result])
    entry = _json_bytes({"result": result, "sha256": digest})
    with tempfile.NamedTemporaryFile(dir=slot.parent, delete=False) as handle:
        path = Path(handle.name)
        handle.write(entry)
    try:
        os.replace(path, slot)
    finally:
        path.unlink(missing_ok=True)
    return digest


def _changed_fields(row):
    # A countdown alone is not a new iteration, warning or resource change.
    progress = dict(row.get("progress") or {})
    progress.pop("remaining_walltime_seconds", None)
    progress.pop("last_output_mtime_epoch_seconds", None)
    return progress, [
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
        )
    ]


def _batch(args, target, root, paths, names):
    evidence = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", "")
    slot = None
    directory = Path(evidence) / "status-overviews"
    if (
        evidence
        and directory.is_absolute()
        and not directory.is_symlink()
        and not directory.parent.is_symlink()
    ):
        key = _hash(
            [
                runtime_server_version(),
                str(Path(args.get("project_root") or ".").resolve()),
                target,
                root,
                paths,
                names,
                args["execution_mode"],
                args.get("include_progress", True),
            ]
        )
        slot = directory / (key + ".json")
    busy = False
    with ExitStack() as locks:
        if slot and not args.get("page_token"):
            try:
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                locks.enter_context(project_file_lock(slot, blocking=False))
            except BlockingIOError:
                busy = True
            except OSError:
                # Read-only installations can still query the cluster without persistence.
                slot = None
        return _observe(args, target, root, paths, names, slot, busy)


def _observe(args, target, root, paths, names, slot, busy):
    previous = _read_saved(slot)
    age = _age(previous["observed_at"]) if previous else None
    since = args.get("since_token")
    current_token = previous.get("page_token") if previous else None
    if args.get("page_token"):
        if not previous or current_token != args["page_token"]:
            raise ValueError("overview_changed_restart_pagination")
        if since and since != previous.get("previous_token"):
            raise ValueError("overview_baseline_changed")
        return dict(
            previous,
            source="cached",
            age_seconds=age,
            reads=0,
            query_seconds={},
            page_token=args["page_token"],
        )
    if since and since != current_token:
        raise ValueError("overview_baseline_changed")
    complete = (
        previous and age is not None and age >= 0 and not previous["issues"]
        and all(r["status"] != "unknown" for r in previous["jobs"])
    )
    if (
        complete
        and args.get("max_age_seconds", 0) > 0
        and age <= args["max_age_seconds"]
        and (since or not args.get("changes_only"))
    ):
        result = dict(previous, source="cached", age_seconds=age, reads=0, query_seconds={})
        if since:
            result.update(changes={}, previous_observed_at=previous["observed_at"],
                          previous_token=since, unchanged=True)
        return result
    if busy:
        result = dict(
            source="refresh_in_progress", target=target, observed_at=None, age_seconds=None,
            issues=["refresh_in_progress"], reads=0, query_seconds={},
            jobs=[_unknown(j, p, "refresh_in_progress") for j, p in paths.items()],
        )
    else:
        with snapshot_connection_scope(target) if len(paths) > 32 else nullcontext():
            result = _live(args, target, root, paths)
    stale_limit = args.get("stale_if_error_seconds", 0)
    transport_gap = any(
        issue in {"timed_out", "timeout", "remote_unreachable", "overview_deadline_exceeded"}
        or issue.endswith(("_remote_unreachable", "_timeout"))
        for issue in result["issues"]
    )
    if complete and stale_limit > 0 and (busy or transport_gap):
        age = _age(previous["observed_at"])
        if 0 <= age <= stale_limit and all(r["status"] == "unknown" for r in result["jobs"]):
            return dict(
                previous, source="stale", freshness="historical", age_seconds=age,
                issues=result["issues"], reads=result["reads"], query_seconds=result["query_seconds"],
                refresh_attempted_at=result["observed_at"], changes={}, changes_unavailable=True,
                previous_observed_at=None, previous_token=None,
            )
    if busy:
        return result
    old = {r["job_id"]: r for r in previous["jobs"]} if previous else {}
    changes = Counter()
    for row in result["jobs"]:
        job = row["job_id"]
        if job in names:
            row["task_id"] = names[job]
        if job in old:
            before = old[job]
            if before["status"] != row["status"] and "unknown" in (before["status"], row["status"]):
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
    result.update(
        changes=dict(changes), previous_observed_at=previous["observed_at"] if previous else None,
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
            result["page_token"] = _write_saved(slot, result)
        except (ValueError, OSError):
            result["issues"].append("overview_cache_unavailable")
    return result


def project_status_overview(args):
    base = dict(
        contract_version=PROJECT_FACADE_CONTRACT_VERSION,
        action="status",
        engine="vasp",
        backend="remote",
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
        base["execution_mode"] = mode.value
        if "expected_jobs" not in args and not args.get("project_root"):
            raise ValueError("project_root_required_for_status_overview")
        if (
            sum(k in args for k in ("expected_jobs", "task_ids", "status_scope", "monitor_id")) != 1
            or any(k in args for k in ("task_id", "job_ids", "remote_workdir"))
            or ("manifest_path" in args and "status_scope" not in args)
            or args.get("engine", "vasp") != "vasp"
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
        skipped = []
        if "monitor_id" in args:
            if not base["execute_requested"]:
                return dict(base, status="planned")
            result = _monitor(args)
        else:
            target, root, paths, names, skipped = _bindings(args)
            if not base["execute_requested"]:
                return dict(
                    base, status="planned", total=len(paths), target=target, skipped_tasks=skipped
                )
            result = _batch(args, target, root, paths, names)
        rows = result.pop("jobs")
        counts = Counter(r["status"] for r in rows)
        missing_progress = sum(
            r["status"] == "running" and r.get("progress_status") == "unavailable" for r in rows
        )
        if missing_progress and "running_progress_unavailable" not in result["issues"]:
            result["issues"].append("running_progress_unavailable")

        def priority(r):
            if r.get("anomalies") or r["status"] in ("unknown", "failed", "cancelled"):
                return 0
            if r.get("previous_status") or r.get("updated"):
                return 1
            return 2 if r["status"] == "running" else 3 if r["status"] != "pending" else 4

        changed = args.get("changes_only") and result.get("previous_observed_at")
        shown = [] if result.get("unchanged") or (
            args.get("changes_only") and result.get("changes_unavailable")
        ) else [
            r
            for r in rows
            if (
                r.get("previous_status") or r.get("updated")
                if changed
                else args.get("receipt_detail") == "full" or priority(r) < 4
            )
        ]
        shown.sort(key=priority)
        start = args.get("offset", 0)
        end = start + args.get("limit", 50)
        partial = skipped or result["issues"] or counts["unknown"]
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
            jobs=shown[start:end],
            selected_count=len(shown),
            next_offset=end if end < len(shown) else None,
            execution_performed=result["source"] == "live" or bool(result.get("reads")),
            pending_reasons=dict(
                Counter(r.get("reason") or "unknown" for r in rows if r["status"] == "pending")
            ),
        )
    except (KeyError, ValueError, TypeError, OSError) as exc:
        return dict(base, status="blocked", blockers=[str(exc)[:200]], execution_performed=False)
