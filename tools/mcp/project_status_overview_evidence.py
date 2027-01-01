"""Compact, allocation-bound evidence for the project status overview."""

from __future__ import annotations

import hashlib
import math
import posixpath
import re
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta, timezone
from functools import partial

from chem_compute_ops.remote_observation import slurm_timestamp
from mcp_lifecycle_status import _project_advice, _slurm_value
from quantum_job_status import _PENDING, _state


def allocation_resources(row, user, nodes):
    """Keep Slurm login and the unexpanded node expression, never a personal name or UID."""
    if row.get("identity") != "matched" or row.get("status") in {"unknown", "pending"}:
        return
    login = re.fullmatch(r"([A-Za-z0-9_.-]{1,64})(?:\([0-9]+\))?", str(_slurm_value(user) or ""))
    if login and not login[1].isdecimal():
        row["scheduler_login"] = login[1]
    if isinstance(nodes, str) and _slurm_value(nodes) and not nodes.endswith("+") and re.fullmatch(r"[a-zA-Z0-9_.+,\[\]-]{1,1024}", str(nodes)):
        row["allocated_nodes"] = nodes


def _utc_stamp(stamp, zone):
    parsed = slurm_timestamp(stamp)
    if parsed is None or (parsed.tzinfo is None and zone != "UTC"):
        return None
    try:
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except OverflowError:
        return None


def _host_count(part):
    """Bound expansion before passing a single numeric group to the sinfo parser."""
    if re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", part):
        return 1
    match = re.fullmatch(r"[a-zA-Z_-]{0,119}\[([0-9,-]+)\]", part)
    if not match:
        return 0
    size = 0
    for item in match[1].split(","):
        span = re.fullmatch(r"([0-9]{1,9})(?:-([0-9]{1,9}))?", item)
        if not span or (count := int(span[2] or span[1]) - int(span[1]) + 1) <= 0:
            return 0
        size += count
    return size


def _node_groups(locations):
    """Bound expansion across the entire observation, once per site/expression."""
    from servers.remote_cluster import expand_sinfo_nodelist, split_slurm_nodelist

    remaining = 65536
    for site, expression in locations:
        nodes = set()
        complete = True
        parts = split_slurm_nodelist(expression or "")
        if not site or not parts or ",".join(parts) != expression:
            yield site, expression, nodes, False
            continue
        for part in parts:
            size = _host_count(part)
            if not 0 < size <= remaining:
                complete = False
                continue
            remaining -= size
            nodes.update(expand_sinfo_nodelist(part))
        yield site, expression, nodes, complete


def _observed_nodes(active, target, unresolved):
    """Union of observed host names per site, not simultaneous or exclusive usage."""
    hosts = set()
    partial = bool(unresolved)
    locations = dict.fromkeys((row.get("site", target), row.get("allocated_nodes")) for row in active)
    for site, _, nodes, complete in _node_groups(locations):
        hosts.update((site, node) for node in nodes)
        partial |= not complete
    return dict(observed_distinct_nodes=len(hosts) if hosts or not partial else None,
                observed_node_coverage="partial" if partial else "complete")


def _allocation_phase(row):
    if row.get("identity") != "matched" or row.get("status") in {"unknown", "waiting"}:
        return "unknown"
    if row.get("status") == "pending" or row.get("allocation_status") == "cancelled_before_start":
        return "not_started"
    if row.get("status") == "running":
        return "active"
    return "exited" if row.get("scheduler_terminal_confirmed") else "unknown"


def allocation_summary(rows, target):
    """Count observed allocations and hosts in this selection, not idle capacity."""
    active = []
    unresolved = missing_nodes = unclocked = 0
    latest = None
    for row in rows:
        phase = _allocation_phase(row)
        if phase == "not_started":
            continue
        if phase == "active":
            if not row.get("allocated_nodes"):
                missing_nodes += 1
            active.append(row)
        elif phase == "exited":
            if not row.get("exit_utc"):
                unclocked += 1
            elif latest is None or row["exit_utc"] > latest["exit_utc"]:
                latest = row
        else:
            unresolved += 1

    def brief(row):
        return {"target": row.get("site", target), **{key: row[key] for key in (
            "job_id", "status", "scheduler_state", "allocated_nodes", "scheduler_login",
            "exit_utc", "scheduler_limit_utc", "observed_at", "cancellation",
        ) if row.get(key) is not None}}

    return dict(scope="observed_allocations_all_pages", active_count=len(active),
                **_observed_nodes(active, target, unresolved),
                active_sample=[brief(row) for row in active[:8]], active_without_nodes=missing_nodes,
                unresolved_count=unresolved, terminal_without_exit_time=unclocked,
                latest_observed_exit=brief(latest) if latest else None, release_prediction_available=False)


def node_observation(rows, target, node, skipped):
    """Select only bound allocations. Missing placement cannot imply an idle node."""
    located = defaultdict(list)
    unresolved = 0
    for row in rows:
        phase = _allocation_phase(row)
        if phase == "unknown":
            unresolved += 1
        elif phase != "not_started":
            located[row.get("site", target), row.get("allocated_nodes")].append(row)
    matches = []
    for site, expression, nodes, complete in _node_groups(located):
        group = located[site, expression]
        if node in nodes:
            matches.extend(group)
        elif not complete:
            unresolved += len(group)
    summary = allocation_summary(matches, target)
    return matches, dict(
        node=node, scope="selected_project_allocations_all_pages",
        active_count=summary["active_count"], exited_count=len(matches) - summary["active_count"],
        latest_observed_exit=summary["latest_observed_exit"],
        terminal_without_exit_time=summary["terminal_without_exit_time"],
        unresolved_count=unresolved, skipped_task_count=len(skipped),
        coverage="partial" if unresolved or skipped else "complete",
        cluster_availability_verified=False,
    )


def _index(rows, key):
    result = defaultdict(list)
    for row in rows:
        if isinstance(row, dict) and row.get(key):
            result[row[key]].append(row)
    return result


class SnapshotRows:
    """Select only this job's rows before invoking the shared lifecycle reducer."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.queue = snapshot.get("queue") or {}
        self.jobs = snapshot.get("jobs") or {}
        self.allocations = _index((self.jobs.get("lookup_by_job") or {}).values(), "WorkDir")
        self.queue_rows = _index(self.queue.get("jobs") or [], "job_id")
        self.progress = _index(snapshot.get("progress") or [], "workdir")
        self.sources = defaultdict(list)
        for source in snapshot.get("sources") or []:
            source_id = str(source.get("source_id") or "")
            self.sources[source_id.rsplit(":", 1)[-1]].append(source)
        self.events = {}
        for field in ("warning_classes", "fatal_markers"):
            index = defaultdict(list)
            for event in snapshot.get(field) or []:
                paths = {
                    ref.removeprefix("progress:").rsplit(":", 1)[0]
                    for ref in event.get("source_refs") or []
                    if isinstance(ref, str) and ref.startswith("progress:")
                }
                for path in paths:
                    index[path].append(event)
            self.events[field] = index

    def summary(self, reducer, job, path, *, include_progress=True):
        local = {
            k: self.snapshot.get(k)
            for k in ("status", "snapshot_id", "observed_at", "target", "transport_receipt", "scheduler_timezone")
        }
        local["queue"] = dict(
            completeness=self.queue.get("completeness"), jobs=self.queue_rows.get(job, [])
        )
        local["sources"] = self.sources.get("queue", []) + self.sources.get(job, [])
        local["jobs"] = {
            key: {job: self.jobs[key][job]} if job in (self.jobs.get(key) or {}) else {}
            for key in ("lookup_by_job", "errors_by_job", "accounting_by_job")
        }
        allocation = local["jobs"]["lookup_by_job"].get(job) or {}
        ambiguous = len(self.allocations.get(path, ())) > 1 or len(self.progress.get(path, ())) > 1
        candidate = None if ambiguous else (self.snapshot.get("convergence_evidence") or {}).get(path)
        if self.snapshot.get("scheduler_timezone") == "UTC":
            allocation = dict(allocation, scheduler_utc_offset_seconds=0)
        pending = _state(allocation) in _PENDING
        progress = self.progress.get(path, []) if include_progress and not pending and not ambiguous else []
        outdated = []
        if len(progress) == 1:
            task, outdated = _exclude_stale_progress(progress[0], allocation, candidate or {})
            progress = [task]
        local["progress"] = progress
        if progress and not outdated and (band := (self.snapshot.get("neb_progress") or {}).get(path)):
            local["neb_progress"] = {path: band}
        for field, index in self.events.items():
            local[field] = [] if ambiguous else index.get(path, [])
        try:
            row = reducer(local, job, path)
        except (ArithmeticError, KeyError, TypeError, ValueError):
            row = dict(job_id=job, status="unknown", warnings=["invalid_job_snapshot_evidence"])
        row.setdefault("workdir", path)
        if ambiguous and include_progress:
            row.setdefault("warnings", []).append("ambiguous_progress_workdir")
        row["observed_at"] = self.snapshot.get("observed_at")
        row["scheduler_source"] = "slurm_snapshot"
        not_started = pending or row.get("status") == "pending" or row.get("allocation_status") == "cancelled_before_start"
        if row.get("scheduler_terminal_confirmed") is not True and str(
            allocation.get("JobState") or allocation.get("State") or ""
        ).split(" ", 1)[0] in {
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "BOOT_FAIL",
            "DEADLINE",
            "PREEMPTED",
        }:
            row["terminal_unconfirmed"] = True
        if row.get("identity") == "matched":
            if (row.get("scheduler_timezone") == "site_local" and isinstance(candidate, dict)
                    and candidate.get("workdir") == path
                    and type(offset := candidate.get("timezone_offset_seconds")) is int
                    and abs(offset) < 86400):
                row["scheduler_utc_offset_seconds"] = offset
            if not not_started:
                allocation_resources(row, allocation.get("User") or allocation.get("UserId"), allocation.get("NodeList"))
                # EndTime in an active controller row is a limit, not a finish forecast.
                zone = row.get("scheduler_timezone")
                start = _utc_stamp(allocation.get("StartTime"), zone)
                end = _utc_stamp(allocation.get("EndTime"), zone)
                if start and end and end >= start:
                    if row.get("scheduler_terminal_confirmed"):
                        observed = _utc_stamp(row.get("observed_at"), None)
                        if observed is None or end <= observed:
                            row["exit_utc"] = end.isoformat(timespec="microseconds")
                    elif (row.get("status") == "running" and allocation.get("detail_source") in (None, "scontrol")
                          and _slurm_value(allocation.get("TimeLimit")) not in {None, "UNLIMITED", "INFINITE"}):
                        row["scheduler_limit_utc"] = end.isoformat(timespec="microseconds")
                row["allocation_epoch"] = allocation.get("allocation_epoch") or allocation.get(
                    "StartTime"
                )
                if allocation.get("ExitCode") is not None:
                    row["exit_code"] = allocation["ExitCode"]
            if allocation.get("SubmitTime") not in (None, "Unknown", "N/A"):
                row["allocation_submit_time"] = allocation["SubmitTime"]
            if outdated and not not_started:
                row.setdefault("anomalies", []).append("progress_output_predates_allocation")
                row["stale_progress_files"] = outdated
        if not include_progress:
            row.update(progress_status="not_requested")
        elif row.get("identity") == "matched" and row["status"] != "unknown" and not not_started:
            task = progress[0] if len(progress) == 1 else {}
            try:
                row["numerical_evidence"] = _vasp_evidence(row, task, candidate, allocation)
            except (ArithmeticError, KeyError, TypeError, ValueError):
                row.setdefault("warnings", []).append("invalid_numerical_evidence")
                row["numerical_evidence"] = _vasp_evidence(row, {}, None, allocation)
            if iteration := _vasp_tail_iteration(task, path):
                row["runtime_evidence"] = iteration
        return advise(row)


def _verified_outcar_tail(task, path):
    meta = (task.get("files") or {}).get("OUTCAR") or {}
    body = task.get("outcar_tail") or ""
    if (
        not isinstance(body, str)
        or not body
        or (
            task.get("path_status"),
            task.get("resolved_workdir"),
            meta.get("path_status"),
            meta.get("resolved_path"),
        )
        != ("observed", path, "observed", posixpath.join(path, "OUTCAR"))
    ):
        return "", [], False
    lines = body.splitlines()
    if not body.endswith("\n"):
        lines = lines[:-1]
    if task.get("outcar_tail_truncated"):
        lines = lines[1:]
    for index in range(len(lines) - 1, -1, -1):
        if re.match(r"^\s*vasp\.\d", lines[index]):
            return body, lines[index:], True
    return body, lines, False


def _vasp_tail_iteration(task, path):
    from chem_compute_vasp.text_output import (
        _OUTCAR_MAGNETIZATION_RECORD,
        ElectronicCycleTracker,
        outcar_cell_moment,
    )

    body, lines, header = _verified_outcar_tail(task, path)
    tracker = ElectronicCycleTracker()
    moment = None
    for line in lines:
        tracker.consume_line(line)
        match = _OUTCAR_MAGNETIZATION_RECORD.search(line)
        if match:
            moment = outcar_cell_moment(match)
    if not body.endswith("\n") and _OUTCAR_MAGNETIZATION_RECORD.search(body.rpartition("\n")[2]):
        moment = None
    if not (header or tracker.last_iteration or moment is not None):
        return None
    ionic, electronic = tracker.last_iteration or (None, None)
    return dict(
        source="OUTCAR",
        scope="latest_visible_complete_lines",
        sha256=hashlib.sha256(body.encode()).hexdigest(),
        mtime_epoch_seconds=task["files"]["OUTCAR"].get("mtime_epoch_seconds"),
        run_header_observed=header,
        ionic_iteration=ionic,
        electronic_iteration=electronic,
        last_reported_total_moment_mu_b=moment,
    )


def _instant(value, offset):
    try:
        started = datetime.fromisoformat(value)
        if started.tzinfo is None:
            if type(offset) is not int:
                return None
            started = started.replace(tzinfo=timezone(timedelta(seconds=offset)))
        return started.timestamp()
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None


def _allocation_started(allocation, evidence):
    return _instant(
        allocation.get("StartTime"),
        allocation.get("scheduler_utc_offset_seconds", evidence.get("timezone_offset_seconds")),
    )


def allocation_matches(current, saved):
    """Bind a site-local monitor observation to a UTC status probe only with an offset."""
    if not current.get("allocation_epoch"):
        return False
    keys = ("allocation_epoch", "allocation_submit_time")
    if current.get("scheduler_timezone") == saved.get("scheduler_timezone"):
        return all(current.get(key) == saved.get(key) for key in keys)

    def stamp(row, key):
        offset = 0 if row.get("scheduler_timezone") == "UTC" else row.get("scheduler_utc_offset_seconds")
        return _instant(row.get(key), offset)

    for key in keys:
        if not current.get(key) and not saved.get(key):
            continue
        value = stamp(current, key)
        if value is None or value != stamp(saved, key):
            return False
    return True


def _exclude_stale_progress(task, allocation, evidence):
    started = _allocation_started(allocation, evidence)
    if started is None:
        return task, []
    files = task.get("files") or {}
    updated = dict(files)
    stale = []
    for name in ("OUTCAR", "OSZICAR", "vasp.err"):
        meta = files.get(name) or {}
        mtime = meta.get("mtime_epoch_seconds")
        # A fractional native timestamp takes precedence for a matching OUTCAR.
        if name == "OUTCAR" and evidence.get("workdir") == task.get("resolved_workdir"):
            mtime = evidence.get("outcar_mtime", mtime)
        if type(mtime) in {float, int} and math.isfinite(mtime) and mtime < started:
            updated[name] = {**meta, "path_status": "failed"}
            stale.append(name)
    return (dict(task, files=updated), stale) if stale else (task, stale)


def _native_evidence(evidence, path, allocation, task, *, window=False):
    """Bind a native read to its allocation and any independently sampled file version."""
    if not isinstance(evidence, dict):
        return None
    from chem_compute_vasp.monitor_convergence import EVIDENCE_SCHEMA

    if (evidence.get("schema"), evidence.get("status"), evidence.get("workdir")) != (
        EVIDENCE_SCHEMA,
        "window" if window else "observed",
        path,
    ):
        return None
    started = _allocation_started(allocation, evidence)
    mtime = evidence.get("outcar_mtime")
    if started is None or type(mtime) not in {float, int} or not math.isfinite(mtime) or mtime < started:
        return None
    meta = (task.get("files") or {}).get("OUTCAR")
    # Historical completed scans may only have a verified tail path. Compare
    # every recorded identity field, requiring full versions for current samples.
    versioned = window or "file_mtime" in evidence or "outcar_size" in evidence
    if (window or meta is not None) and (
        not isinstance(meta, dict) or task.get("path_status") != "observed"
        or task.get("workdir", path) != path or task.get("resolved_workdir") != path
        or meta.get("path_status") != "observed" or meta.get("exists") is False
        or "OUTCAR" in (task.get("excluded_outputs") or ())
        or meta.get("resolved_path") != posixpath.join(path, "OUTCAR")
        or (versioned and (type(meta.get("size")) is not int or meta["size"] != evidence.get("outcar_size")))
        or ((versioned or "mtime_epoch_seconds" in meta) and int(mtime) != meta.get("mtime_epoch_seconds"))
    ):
        return None
    return evidence


def _original_inputs(evidence, allocation):
    """A legacy terminal receipt may predate input stamps. A live window never may."""
    if "file_mtime" not in evidence:
        return evidence.get("status") == "observed"
    started = _allocation_started(allocation, evidence)
    times = evidence["file_mtime"]
    return isinstance(times, dict) and started is not None and all(
        type(times.get(name)) in {int, float} and math.isfinite(times[name]) and times[name] <= started
        for name in ("INCAR", "POSCAR")
    )


def _force_criterion_status(*, aimd, inactive, ratio, complete, terminal):
    if aimd:
        return "not_applicable_to_aimd"
    if inactive:
        return "not_applicable"
    if ratio is None or not math.isfinite(ratio):
        return "unknown"
    if not complete:
        return "last_complete_step_only"
    if ratio < 1:
        return "below_threshold"
    return "criterion_not_met_at_terminal_output" if terminal else "above_or_at_threshold_at_observation"


def _vasp_evidence(row, task, candidate, allocation):
    from chem_compute_vasp.calculation_analysis import incar_values
    from chem_compute_vasp.force_metrics import ForceMetrics
    from chem_compute_vasp.text_output import ElectronicCycleTracker

    path = row.get("workdir")
    evidence = _native_evidence(candidate, path, allocation, task)
    sample = evidence or {}
    if isinstance(candidate, dict) and candidate.get("status") == "window":
        # A bounded window can establish a recent force, never a final SCF result.
        sample = _native_evidence(candidate, path, allocation, task, window=True) or {}
    if sample and (not _original_inputs(sample, allocation) or sample.get("run_headers", 0) not in (0, 1)):
        sample = {}
    inputs = sample.get("input_texts") or {}
    values = {**(sample.get("force_parameters") or incar_values(inputs.get("INCAR", ""))),
              **(sample.get("ionic_settings") or {})}
    forces = sample.get("forces") or {}
    _, lines, header = _verified_outcar_tail(task, path)
    # Current remote readers report the exact OUTCAR version and input timestamps.
    # Apply the same binding as the background worker, including partial-axis masks.
    bound = None
    if sample.get("status") == "window" or "file_mtime" in sample:
        from project_monitor_events import _force_summary

        bound = _force_summary(forces, values)
    elif header and sample:
        # Older appended invocations may have supplied the native aggregate's last force.
        # With a visible run header, require a complete table in the current segment.
        forces = {}
        if inputs.get("POSCAR"):
            tracker = ForceMetrics.from_poscar(inputs["POSCAR"])
            for line in lines:
                tracker.consume_line(line)
            forces = tracker.result()
    force = (bound if bound is not None else forces).get("active_max_force_ev_per_ang")
    force = (
        force
        if (
            type(forces.get("complete_force_blocks")) is int and forces["complete_force_blocks"] > 0
            and not forces.get("force_mask_warning") and forces.get("active_degrees_of_freedom") != 0
            and type(force) in {int, float}
            and math.isfinite(force)
            and force >= 0
        )
        else None
    )
    threshold = ediffg = None
    mode = str(values.get("IBRION", "2"))
    aimd = mode == "0"
    inactive = mode not in {"1", "2", "3"} or str(values.get("NSW")) == "0"
    try:
        ediffg = float(str(values["EDIFFG"]).upper().replace("D", "E"))
        if not inactive and math.isfinite(ediffg) and ediffg < 0:
            threshold = -ediffg
    except (KeyError, ValueError):
        pass
    if bound is not None:
        threshold = bound.get("force_threshold_ev_per_ang")
    ratio = force / threshold if force is not None and threshold else None
    ratio = ratio if ratio is not None and math.isfinite(ratio) else None
    reasons = {}
    if force is None:
        reasons["active_force"] = (
            "latest_outcar_segment_complete_force_unavailable"
            if header
            else "allocation_bound_complete_force_and_constraints_unavailable"
        )
    if threshold is None and not inactive:
        reasons["force_threshold"] = "force_criterion_not_observed"
        if ediffg is not None and math.isfinite(ediffg) and ediffg > 0:
            reasons["force_threshold"] = "ediffg_uses_energy"
    electronic = (evidence.get("electronic") or {}) if evidence else {}
    electronic_status = "unknown"
    electronic_source = None
    if (type(electronic.get("cycles")) is int and electronic["cycles"] > 0 and not header
            and evidence.get("run_headers", 0) in (0, 1)
            and type(electronic.get("last_cycle_converged")) is bool):
        electronic_status = (
            "converged" if electronic.get("last_cycle_converged") else "criterion_not_confirmed"
        )
        electronic_source = "complete_outcar_observation"
    else:
        # Require the final cycle to be visible in the verified tail. An EDIFF
        # marker preceding a newer cycle cannot qualify the newer cycle.
        if lines:
            tracker = ElectronicCycleTracker()
            for line in lines:
                tracker.consume_line(line)
            latest = tracker.ITERATION.findall(task.get("latest_outcar_iteration") or "")
            if tracker.result()["last_cycle_converged"] and (
                not latest or tracker.last_iteration == tuple(map(int, latest[-1]))
            ):
                electronic_status = "criterion_observed_in_tail"
                electronic_source = "bounded_outcar_tail"
    if electronic_status == "unknown":
        reasons["electronic_convergence"] = "complete_cycle_evidence_unavailable"
    force_complete = forces.get("latest_force_block_complete")
    force_criterion = _force_criterion_status(
        aimd=aimd, inactive=inactive, ratio=ratio, complete=force_complete,
        terminal=evidence and evidence.get("normal_termination") and (
            not header or any("General timing and accounting" in line for line in lines)
        ),
    )
    return dict(
        active_max_force_ev_per_ang=force,
        force_threshold_ev_per_ang=threshold,
        force_to_threshold_ratio=ratio,
        force_criterion_status=force_criterion,
        force_source=(
            "latest_outcar_segment_force_with_poscar_constraints"
            if header
            else "last_complete_outcar_force_with_poscar_constraints"
        )
        if force is not None
        else None,
        threshold_source="INCAR.EDIFFG" if threshold is not None else None,
        newer_force_block_incomplete=bool(
            forces.get("complete_force_blocks") and not forces.get("latest_force_block_complete")
        ),
        outcar_sha256=evidence.get("outcar_sha256") if evidence else None,
        outcar_mtime_epoch_seconds=evidence.get("outcar_mtime") if evidence else sample.get("outcar_mtime"),
        observed_at=row.get("observed_at"),
        electronic_status=electronic_status,
        electronic_source=electronic_source,
        missing=reasons,
    )


def advise(row):
    row.setdefault("scientific_status", "not_evaluated")
    row.setdefault("warnings", [])
    row.setdefault("anomalies", [])
    row.setdefault("progress", {})
    row.setdefault("progress_status", "unavailable")
    row.setdefault("identity", "unknown")
    if row["status"] == "pending" and not row.get("dependency_status"):
        row["dependency_status"] = "unknown"
    result = _project_advice(row)
    if "terminal_output_unavailable" in (row.get("anomaly_reasons") or ()):
        result["next_step"] = (
            "本次 OUTCAR 不可用。先用 chem_compute_project_tasks 核对已收文件及原目录, "
            "再判断是否补收。不能据此判定计算失败。"
        )
    if {"submission_time_unconfirmed", "submission_time_mismatch"}.intersection(row["warnings"]):
        result["next_step"] = "请用 chem_compute_project_reconcile 核对重排或作业号复用。不要重复提交。"
    if "progress_output_predates_allocation" in row["anomalies"]:
        result["next_step"] = "核对分配开始时间及本次运行的输出文件。"
    return result


def _native_request(target, root, rows):
    return dict(
        target=target,
        remote_root=root,
        job_ids=[row["job_id"] for row in rows],
        workdirs=[row["workdir"] for row in rows],
        include_convergence_evidence=True,
        queue_workdir_prefix=root.rstrip("/") + "/",
        lines=12,
    )


def enrich_native_evidence(rows, target, root, fetch, *, deadline):
    """Spend the caller's remaining wall-clock budget on exact, missing evidence."""
    candidates = [
        row
        for row in rows.values()
        if row.get("identity") == "matched"
        and row.get("allocation_status") != "cancelled_before_start"
        and (row.get("scheduler_terminal_confirmed") or row["status"] == "running")
        and (row.get("numerical_evidence") or {}).get("active_max_force_ev_per_ang") is None
    ]
    attempts = recovered = 0
    retry = []
    for offset in range(0, len(candidates), 8):
        if time.monotonic() >= deadline:
            retry.extend(row["job_id"] for row in candidates[offset:])
            break
        batch = candidates[offset : offset + 8]
        request = _native_request(target, root, batch)
        request.pop("target")
        snapshot = fetch("remote_vasp_monitor_snapshot", **request)
        attempts += len(batch)
        if not snapshot:
            for row in batch:
                row["native_read_status"] = "unavailable"
            retry.extend(row["job_id"] for row in candidates[offset:])
            break
        try:
            index = SnapshotRows(snapshot)
        except (AttributeError, TypeError, ValueError):
            retry.extend(row["job_id"] for row in batch)
            continue
        from mcp_lifecycle_status import job_progress_summary

        for row in batch:
            reducer = partial(job_progress_summary, scheduler_workdir=row.get("scheduler_workdir"))
            fresh = index.summary(reducer, row["job_id"], row["workdir"])
            evidence = fresh.get("numerical_evidence") or {}
            same_allocation = fresh["identity"] == "matched" and allocation_matches(row, fresh)
            if same_allocation and evidence.get("active_max_force_ev_per_ang") is not None:
                row["numerical_evidence"] = dict(evidence, observed_at=fresh["observed_at"])
                row["native_read_status"] = "observed"
                if fresh.get("progress"):
                    row["progress"] = fresh["progress"]
                recovered += 1
            else:
                row["native_read_status"] = "unconfirmed"
                if fresh["status"] == "unknown" and fresh["identity"] != "mismatch":
                    retry.append(row["job_id"])
    return dict(eligible=len(candidates), attempted=attempts, recovered=recovered), retry


def status_row(row, *, full, target, root):
    row = advise(row)
    row.pop("binding_revision", None)
    if not full:
        for key in ("warnings", "anomalies", "progress", "resources"):
            if not row.get(key):
                row.pop(key, None)
    evidence = row.get("numerical_evidence") or {}
    if (
        root
        and target
        and row.get("identity") == "matched"
        and row.get("allocation_status") != "cancelled_before_start"
        and (
            (row["status"] == "running" and evidence.get("missing"))
            or (
                row.get("scheduler_terminal_confirmed")
                and (not evidence or evidence.get("missing"))
            )
        )
    ):
        row["evidence_status"] = "native_evidence_missing"
        if full:
            row["read_evidence"] = dict(
                status="available_if_native_marker_present",
                server="remote-cluster",
                tool="remote_vasp_monitor_snapshot",
                arguments=dict(_native_request(target, root, [row]), timeout_seconds=30),
                scope="exact_allocation_and_directory",
            )
    if row["status"] == "removed":
        row["next_step"] = "原绑定可在对应历史快照中核对。"
    return row


def local_vasp_status(args, base, delegate, resolve_path):
    """Read one explicitly selected local VASP directory through the existing parser."""
    if (
        args["engine"] != "vasp"
        or args.get("status_scope") != "project"
        or not args.get("project_root")
        or not args.get("workdir")
        or args.get("require_authenticated_source")
        or args.get("include_progress") is False
        or any(
            key in args
            for key in (
                "expected_jobs",
                "task_id",
                "task_ids",
                "job_ids",
                "target",
                "remote_root",
                "remote_workdir",
                "manifest_path",
                "monitor_id",
                "since_token",
                "page_token",
            )
        )
    ):
        raise ValueError("local_vasp_status_requires_project_and_workdir")
    from pathlib import Path

    path, error = resolve_path(
        args["workdir"], project_root=Path(args["project_root"]).resolve(), field="workdir"
    )
    if error or not path:
        raise ValueError("local_vasp_workdir_outside_project")
    if not base["execute_requested"]:
        return dict(base, status="planned", workdir=str(path), execution_performed=False)
    poscar = path / "POSCAR"
    if poscar.is_symlink() or (path / "OUTCAR").is_symlink():
        raise ValueError("local_vasp_status_symlink_source")
    response = delegate(
        server="vasp",
        tool="vasp_parse_outcar_summary",
        arguments=dict(
            path=str(path / "OUTCAR"),
            backend="local",
            incremental=True,
            execution_mode=args["execution_mode"],
        ),
    )
    data = response.get("result") or {}
    valid = data.get("source_unchanged") is True and data.get("path") == str(path / "OUTCAR")
    observed = datetime.now(UTC).isoformat()
    evidence = dict(
        status="missing",
        missing=data.get("blockers") or data.get("warnings") or ["outcar_evidence_unavailable"],
    )
    if valid:
        force = data.get("active_max_force_ev_per_ang")
        settings = data.get("executed_optimization_settings") or {}
        ediffg = settings.get("EDIFFG")
        # Use the current OUTCAR segment, never the next run's editable INCAR.
        # Older logs may only expose EDIFFG. Explicit non-relaxation settings
        # override that fallback without hiding the force observation.
        mode = settings.get("IBRION")
        inactive = (mode is not None and mode not in (1, 2, 3)) or settings.get("NSW", 1) <= 0
        threshold = (
            -ediffg
            if not inactive and type(ediffg) in (int, float) and math.isfinite(ediffg) and ediffg < 0
            else None
        )
        electronic = data.get("electronic_cycles") or {}
        missing = {}
        if force is None:
            missing["active_force"] = "complete_force_table_and_poscar_constraints_required"
        if threshold is None and not inactive:
            missing["force_threshold"] = (
                "ediffg_uses_energy"
                if ediffg and ediffg > 0
                else "executed_force_criterion_unavailable"
            )
        if not electronic.get("cycles"):
            missing["electronic_convergence"] = "complete_cycle_evidence_unavailable"
        ratio = force / threshold if force is not None and threshold else None
        criterion = _force_criterion_status(
            aimd=mode == 0 and settings.get("NSW", 1) > 0,
            inactive=inactive or (ediffg is not None and ediffg >= 0),
            ratio=ratio, complete=data.get("latest_force_block_complete"), terminal=data.get("completed"),
        )
        evidence = dict(
            status=criterion if criterion == "criterion_not_met_at_terminal_output" else "observed",
            force_criterion_status=criterion,
            active_max_force_ev_per_ang=force,
            force_threshold_ev_per_ang=threshold,
            force_to_threshold_ratio=ratio if ratio is not None and math.isfinite(ratio) else None,
            force_source="last_complete_outcar_force_with_poscar_constraints"
            if force is not None
            else None,
            threshold_source="OUTCAR.EDIFFG" if threshold is not None else None,
            electronic_status="criterion_observed"
            if electronic.get("last_cycle_converged")
            else "criterion_not_confirmed"
            if electronic.get("cycles")
            else "unknown",
            electronic_source="incremental_outcar",
            missing=missing,
            newer_force_block_incomplete=bool(data.get("force_table_pending")),
        )
    result = dict(
        base,
        status="ok"
        if valid and data.get("status") == "ok" and not evidence["missing"]
        else "partial",
        source="local_vasp_incremental",
        observed_at=observed,
        workdir=str(path),
        scheduler_status="not_applicable",
        monitor_status="not_applicable",
        execution_performed=True,
        numerical_evidence=evidence,
        progress={
            key: data[key]
            for key in (
                "observation_version",
                "segment",
                "bytes_read",
                "read_strategy",
                "complete_force_blocks",
                "completed",
                "pending_bytes",
                "force_history",
                "error_markers",
            )
            if valid and key in data
        },
        next_step="核对 OUTCAR 与本次运行的 POSCAR。"
        if not valid
        else "按本次计算类型核对电子步和目标结果。结构优化的力阈值不适用。"
        if evidence["force_criterion_status"].startswith("not_applicable")
        else "结合已完成的末步与力阈值核对收敛。"
        if data.get("completed")
        else "继续观察完整的电子循环与离子步。",
    )
    if args.get("receipt_detail") != "full":
        from chem_compute_vasp.diagnostic_trends import contiguous_force_window

        history = result["progress"].pop("force_history", [])
        result["progress"]["recent_active_forces_ev_per_ang"] = [
            row["active_max_force_ev_per_ang"]
            for row in contiguous_force_window(history[-5:])
            if row.get("active_max_force_ev_per_ang") is not None
        ]
    return result
