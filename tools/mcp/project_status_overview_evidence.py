"""Compact, allocation-bound evidence for the project status overview."""

from __future__ import annotations

import math
import posixpath
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from mcp_lifecycle_status import _project_advice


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
            for k in ("status", "snapshot_id", "observed_at", "target", "transport_receipt")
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
        candidate = (self.snapshot.get("convergence_evidence") or {}).get(path)
        progress = self.progress.get(path, []) if include_progress else []
        outdated = []
        if len(progress) == 1:
            task, outdated = _exclude_stale_progress(progress[0], allocation, candidate or {})
            progress = [task]
        local["progress"] = progress
        for field, index in self.events.items():
            local[field] = index.get(path, [])
        try:
            row = reducer(local, job, path)
        except (ArithmeticError, KeyError, TypeError, ValueError):
            row = dict(job_id=job, status="unknown", warnings=["invalid_job_snapshot_evidence"])
        row.setdefault("workdir", path)
        row["observed_at"] = self.snapshot.get("observed_at")
        row["scheduler_source"] = "slurm_snapshot"
        if row.get("identity") == "matched":
            row["allocation_epoch"] = allocation.get("allocation_epoch") or allocation.get(
                "StartTime"
            )
            if allocation.get("ExitCode") is not None:
                row["exit_code"] = allocation["ExitCode"]
            if outdated:
                row.setdefault("anomalies", []).append("progress_output_predates_allocation")
                row["stale_progress_files"] = outdated
        if not include_progress:
            row.update(progress_status="not_requested")
        elif row["status"] not in {"pending", "unknown"}:
            task = progress[0] if len(progress) == 1 else {}
            try:
                row["numerical_evidence"] = _vasp_evidence(row, task, candidate, allocation)
            except (ArithmeticError, KeyError, TypeError, ValueError):
                row.setdefault("warnings", []).append("invalid_numerical_evidence")
                row["numerical_evidence"] = _vasp_evidence(row, {}, None, allocation)
        return advise(row)


def _allocation_started(allocation, evidence):
    try:
        started = datetime.fromisoformat(allocation["StartTime"])
        if started.tzinfo is None:
            started = started.replace(
                tzinfo=timezone(timedelta(seconds=evidence["timezone_offset_seconds"]))
            )
        return started.timestamp()
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None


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


def _native_evidence(evidence, path, allocation):
    if not evidence:
        return None
    from chem_compute_vasp.monitor_convergence import EVIDENCE_SCHEMA

    if (evidence.get("schema"), evidence.get("status"), evidence.get("workdir")) != (
        EVIDENCE_SCHEMA,
        "observed",
        path,
    ):
        return None
    started = _allocation_started(allocation, evidence)
    mtime = evidence.get("outcar_mtime")
    if (
        started is not None
        and type(mtime) in {float, int}
        and math.isfinite(mtime)
        and mtime >= started
    ):
        return evidence
    return None


def _vasp_evidence(row, task, candidate, allocation):
    from chem_compute_vasp.calculation_analysis import incar_values
    from chem_compute_vasp.text_output import ElectronicCycleTracker

    path = row.get("workdir")
    evidence = _native_evidence(candidate, path, allocation)
    values = incar_values((evidence.get("input_texts") or {}).get("INCAR", "")) if evidence else {}
    forces = (evidence.get("forces") or {}) if evidence else {}
    force = forces.get("active_max_force_ev_per_ang")
    force = (
        force
        if (
            forces.get("complete_force_blocks")
            and type(force) in {int, float}
            and math.isfinite(force)
            and force >= 0
        )
        else None
    )
    threshold = ediffg = None
    try:
        ediffg = float(values["EDIFFG"])
        if math.isfinite(ediffg) and ediffg < 0:
            threshold = -ediffg
    except (KeyError, ValueError):
        pass
    ratio = force / threshold if force is not None and threshold else None
    ratio = ratio if ratio is not None and math.isfinite(ratio) else None
    reasons = {}
    if force is None:
        reasons["active_force"] = "allocation_bound_complete_force_and_constraints_unavailable"
    if threshold is None:
        reasons["force_threshold"] = "force_criterion_not_observed"
        if ediffg is not None and math.isfinite(ediffg) and ediffg > 0:
            reasons["force_threshold"] = "ediffg_uses_energy"
    electronic = (evidence.get("electronic") or {}) if evidence else {}
    electronic_status = "unknown"
    electronic_source = None
    if electronic.get("cycles"):
        electronic_status = (
            "converged" if electronic.get("last_cycle_converged") else "criterion_not_confirmed"
        )
        electronic_source = "complete_outcar_observation"
    else:
        # Require the final cycle to be visible in the verified tail. An EDIFF
        # marker preceding a newer cycle cannot qualify the newer cycle.
        meta = (task.get("files") or {}).get("OUTCAR") or {}
        if (
            task.get("path_status"),
            task.get("resolved_workdir"),
            meta.get("path_status"),
            meta.get("resolved_path"),
        ) == ("observed", path, "observed", posixpath.join(path, "OUTCAR")):
            tracker = ElectronicCycleTracker()
            tail = task.get("outcar_tail") or ""
            for line in tail.splitlines():
                tracker.consume_line(line)
            latest = tracker.ITERATION.findall(task.get("latest_outcar_iteration") or "")
            tail_iterations = tracker.ITERATION.findall(tail)
            if tracker.result()["last_cycle_converged"] and (
                not latest or (tail_iterations and latest[-1][0] == tail_iterations[-1][0])
            ):
                electronic_status = "criterion_observed_in_tail"
                electronic_source = "bounded_outcar_tail"
    if electronic_status == "unknown":
        reasons["electronic_convergence"] = "complete_cycle_evidence_unavailable"
    return dict(
        active_max_force_ev_per_ang=force,
        force_threshold_ev_per_ang=threshold,
        force_to_threshold_ratio=ratio,
        force_source="last_complete_outcar_force_with_poscar_constraints"
        if force is not None
        else None,
        threshold_source="INCAR.EDIFFG" if threshold is not None else None,
        newer_force_block_incomplete=bool(
            forces.get("complete_force_blocks") and not forces.get("latest_force_block_complete")
        ),
        outcar_sha256=evidence.get("outcar_sha256") if evidence else None,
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
    if "progress_output_predates_allocation" in row["anomalies"]:
        result["next_step"] = "核对分配开始时间及本次运行的输出文件。"
    return result
