"""VASP monitoring projections. A live suffix never qualifies a final result."""

from __future__ import annotations

import math
import posixpath
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chem_compute_vasp.calculation_analysis import (
    compare_geometry_text,
    incar_values,
    variable_cell,
)
from chem_compute_vasp.diagnostic_trends import (
    contiguous_force_window,
    latest_outcar_segment,
    summarize_output_trends,
)
from chem_compute_vasp.monitor_convergence import EVIDENCE_SCHEMA, assess_monitor_convergence
from chem_compute_vasp.relaxation_progress import prefix_assessment
from chem_compute_vasp.text_output import outcar_collector
from chem_compute_vasp.walltime_monitor import parse_slurm_duration

Row = dict[str, Any]
_MARKERS = re.compile(r"\b(?:BRMIX|EDDDAV|ZBRENT|VERY BAD NEWS)\b", re.I)
_ACTION = {
    "running": "observe_next_step",
    "pending": "wait_for_allocation",
    "unknown": "recheck_allocation_and_paths",
    "runtime_failed": "inspect_exit_and_error_log",
    "cancelled_before_start": "review_cancellation",
    "scf_unhealthy": "review_electronic_iterations_and_mixing",
    "ionic_stalled": "review_optimizer_and_constraints",
    "structure_review": "review_geometry_and_species",
    "completed_unverified": "check_missing_final_evidence",
    "converged": "collect_results",
}


def _number(value, cast=float):
    try:
        number = cast(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _epoch(value):
    try:
        stamp = datetime.fromisoformat(value)
        return (stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)).timestamp()
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def progress_metadata(task, observed_at, stale_seconds=1800):
    """Age since last numerical write, not a comparison with a previous poll."""
    settings = task.get("outcar_settings", "")
    params = dict(re.findall(r"\b(EDIFFG|NSW|IBRION)\s*=\s*([+\-0-9.Ee]+)", settings))
    stamps = [
        meta["mtime_epoch_seconds"]
        for name, meta in (task.get("files") or {}).items()
        if name in {"OUTCAR", "OSZICAR"}
        and meta.get("path_status") == "observed"
        and meta.get("resolved_path") == posixpath.join(task.get("workdir") or "", name)
        and isinstance(meta.get("mtime_epoch_seconds"), int)
        and meta.get("size", 0)
    ]
    now = _epoch(observed_at)
    age = int(now - max(stamps)) if now and stamps else None
    return {
        "output_freshness": "unknown"
        if age is None or age < -60
        else "stale"
        if age > stale_seconds
        else "recent",
        "output_age_seconds": age,
        "nsw": _number(params.get("NSW"), int),
        "ibrion": _number(params.get("IBRION"), int),
        "ediffg": _number(params.get("EDIFFG")),
    }


def _live_metrics(texts, window, rules=None):
    # Only the mask is materialised. Never read unrelated files from a local project.
    with tempfile.TemporaryDirectory(prefix="vasp-inspection-") as root:
        path = Path(root)
        (path / "POSCAR").write_text(texts["POSCAR"], encoding="utf8")
        consume, snapshot = outcar_collector(
            path / "POSCAR",
            health_options=rules,
            project_lattice_forces=True,
            require_observed_lattice=variable_cell(incar_values(texts.get("INCAR", ""))),
            history_limit=20,
        )
        # A restart may append a fresh run to a prior OUTCAR.
        segment, restarted = latest_outcar_segment(window)
        consume(segment)
        return {**snapshot(), "restart_in_window": restarted}


def _structure(texts, allowed, rules):
    result = dict(
        status="unavailable",
        contcar_readable=None,
        geometry_issues=[],
        adsorbate_issues=None,
        surface_displacement=None,
        scope="species_order_cell_and_constraints",
    )
    if not allowed or not texts.get("CONTCAR"):
        return result
    try:
        params = incar_values(texts.get("INCAR", ""))
        static = _number(params.get("NSW"), int) == 0 and _number(params.get("IBRION", "-1"), int) == -1
        comparison = compare_geometry_text(
            texts["POSCAR"], texts["CONTCAR"], rules,
            fixed_geometry=static,
            allow_cell_change=variable_cell(params) and params.get("NSW", "0") != "0"
            and params.get("IBRION", "-1") != "-1",
        )
        problems = comparison["blockers"]
        if static:
            result["scope"] += "_and_static_positions"
        if rules:
            result["scope"] += "_and_requested_bonds"
            result["adsorbate_issues"] = [
                v
                for v in problems
                if v.startswith(("chemical_bond_changed", "hydrogen_owner_changed"))
            ]
        result.update(
            status="changed" if problems else "intact",
            contcar_readable=True,
            geometry_issues=problems,
            frozen_max_displacement_ang=comparison.get("frozen_max_displacement_ang"),
        )
    except (
        IndexError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        OSError,
        StopIteration,
    ):
        result.update(contcar_readable=False, geometry_issues=["invalid_structure"])
    return result


def inspect_job(
    summary: Row,
    task: Row,
    job: Row,
    evidence: Row | None = None,
    *,
    stale_seconds: int = 1800,
    structure_rules: Row | None = None,
) -> Row:
    path = summary["workdir"]
    state = summary.get("status", "unknown")
    matched = summary.get("identity") == "matched" and state != "unknown"
    pending = state == "pending"
    cancelled_before_start = matched and summary.get("allocation_status") == "cancelled_before_start"
    unallocated = pending or cancelled_before_start
    receipt = {}
    if cancelled_before_start:
        receipt = {key: job[key] for key in (
            "NodeList", "StartTime", "EndTime", "ExitCode", "ElapsedRaw", "RunTime", "AllocCPUS",
            "AllocTRES", "TotalCPU",
        ) if key in job}
    if unallocated or not matched:
        # A queued job may carry a future StartTime, placeholder ExitCode and
        # files from an earlier allocation in the same directory.
        job = {}
    terminal = state == "completed" and summary.get("scheduler_terminal_confirmed") is True
    progress = summary.get("progress") or {}
    blockers = list(summary.get("anomalies") or [])
    if not matched:
        state = "unknown"
        blockers.append("allocation_unverified")
    if (
        not matched
        or unallocated
        or task.get("path_status") != "observed"
        or task.get("resolved_workdir") != path
    ):
        task = {}
        progress = {}
    files = task.get("files") or {}
    execution = progress_metadata(task, summary.get("observed_at"), stale_seconds)
    started = _epoch(job.get("StartTime"))
    for filename, name in (
        ("OUTCAR", "outcar"),
        ("OSZICAR", "oszicar"),
        ("CONTCAR", "contcar"),
        ("vasp.err", "vasp_err"),
    ):
        meta = files.get(filename) or {}
        ok = meta.get("path_status") == "observed" and meta.get("resolved_path") == posixpath.join(
            path, filename
        )
        execution[name + "_exists"] = (
            True if ok else False if meta.get("path_status") == "missing" else None
        )
        execution[name + "_size_bytes"] = meta.get("size") if ok else None
        execution[name + "_mtime"] = meta.get("mtime_epoch_seconds") if ok else None
    execution["walltime_risk"] = progress.get("walltime_risk", "unknown")
    execution["remaining_walltime_seconds"] = progress.get("remaining_walltime_seconds")
    ediffg, nsw, ibrion = (execution.pop(k) for k in ("ediffg", "nsw", "ibrion"))
    if state in {"running", "completed"}:
        if execution["walltime_risk"] == "risk":
            blockers.append("walltime_risk")
        for name in ("OUTCAR", "CONTCAR"):
            if name in task.get("excluded_outputs", {}):
                blockers.append("allocation_output_unverified:" + name)
        if not execution["outcar_size_bytes"]:
            blockers.append("outcar_unavailable")
        if not execution["contcar_size_bytes"]:
            blockers.append("contcar_unavailable")
        if state == "running" and execution["output_freshness"] == "stale":
            blockers.append("output_stale")
    native = evidence or {}
    detailed = False
    texts = {}
    metrics = {}
    if evidence is not None and task and not unallocated:
        stamp = _number(native.get("outcar_mtime"))
        if (
            native.get("schema") == EVIDENCE_SCHEMA
            and native.get("workdir") == path
            and native.get("status") in {"observed", "window"}
            and started is not None
            and stamp is not None
            and stamp >= started
            and execution["outcar_exists"]
            and execution["outcar_mtime"] is not None
            and stamp >= execution["outcar_mtime"]
        ):
            texts = native.get("input_texts") or {}
            params = incar_values(texts.get("INCAR", ""))
            ediffg = _number(params.get("EDIFFG", ediffg))
            nsw = _number(params.get("NSW", nsw), int)
            ibrion = _number(params.get("IBRION", ibrion), int)
            if native["status"] == "window":
                metrics = _live_metrics(texts, native["window"], structure_rules or {})
                if metrics["restart_in_window"]:
                    # Do not carry old raw forces, energies or SCF warnings
                    # into the current launch before it emits its first step.
                    progress = {}
            else:
                metrics = native["forces"]
            detailed = True
        else:
            blockers.append(native.get("blocker") or "detail_evidence_unavailable")
    contcar_time = _number((native.get("file_mtime") or {}).get("CONTCAR"))
    structure = _structure(
        texts,
        started is not None and contcar_time is not None and contcar_time >= started,
        structure_rules or {},
    )
    if structure["geometry_issues"]:
        blockers.extend(structure["geometry_issues"])
    elif detailed and structure["status"] != "intact":
        blockers.append("structure_unverified")
    health = metrics.get("trajectory_health") or {}
    segment = (health.get("segments") or [{}])[-1]
    if segment and health.get("current_segment_has_frames") is False:
        # A changed optimizer or electronic method has yet to emit its first force.
        segment = {}
        progress = {}
        metrics = dict(metrics, force_history=[], active_max_force_ev_per_ang=None,
                       max_force_atom_1based=None, active_max_force_atom_1based=None)
    history = metrics.get("force_history") or []
    active = metrics.get("active_max_force_ev_per_ang")
    raw = (
        metrics.get("max_force_ev_per_ang") if history else progress.get("raw_max_force_ev_per_ang")
    )
    recent = progress.get("recent_max_forces_ev_per_ang", [])
    trend = progress.get("force_trend") or {}
    source = progress.get("force_source")
    trends = summarize_output_trends(metrics, None)
    raw_trend = trends["raw_force_trend"]
    if not raw_trend and source == "last_complete_total_force":
        raw_trend = trend
    if active is not None and history:
        recent = [r["active_max_force_ev_per_ang"] for r in contiguous_force_window(history[-5:])]
        source = "projected_active_atoms"
        # A raw or pre-restart series cannot diagnose a stall in the active suffix.
        detail_trend = trends["active_force_trend"]
        trend = {
            k: detail_trend[k]
            for k in ("label", "window_steps", "theil_sen_slope_ev_per_ang_per_step")
        } if detail_trend else {}
    label = {"down": "improving", "up": "rising", "flat": "flat"}.get(trend.get("label"), "unknown")
    if nsw == 0 and ibrion in {None, -1}:
        label = "not_applicable_static"
    electronic = (
        metrics.get("last_electronic_iteration")
        or progress.get("outcar_electronic_step")
        or progress.get("electronic_steps")
    )
    nelm = progress.get("nelm")
    contact = electronic >= nelm if electronic and nelm else None
    markers = set(
        _MARKERS.findall(
            "" if metrics.get("restart_in_window") else " ".join(
                str(task.get(key) or "") for key in ("vasp_err_tail", "outcar_tail", "oszicar_tail")
            )
        )
    )
    if detailed:
        markers.update(native.get("error_markers") or [])
        markers.update(metrics.get("error_markers") or [])
    assessment = {}
    if health:
        remaining, advice = prefix_assessment(
            segment or None, bool(health.get("latest_frame_confirmed")),
            settings={"IBRION": ibrion, "NSW": nsw, "EDIFFG": ediffg},
        )
        assessment = dict(
            trajectory_advice=advice, remaining_steps=remaining,
            recent_progress=segment.get("progress"),
        )
    if segment.get("bond_history"):
        structure["recent_bond_history"] = segment["bond_history"]
    recent_scf = native.get("recent_scf") if detailed else None
    if not recent_scf and segment.get("scf_history") and health.get("latest_frame_confirmed") is not False:
        recent_scf = segment["scf_history"]
    failed = segment.get("nonconverged_steps")
    electronic_evidence = native.get("electronic", {}) if detailed else {}
    # A missing EDIFF marker is unconfirmed, not proof of a failed iteration.
    confirmed = electronic_evidence.get("all_cycles_converged")
    if confirmed:
        failed = 0
    near = bool(nelm and electronic and electronic >= 0.9 * nelm)
    warning = bool(
        near or failed or markers or progress.get("scf_cap_reached") or confirmed is False
    )
    scf_status = (
        "warning" if warning else "healthy" if (electronic and nelm) or failed == 0 else "unknown"
    )
    # High iteration counts alone do not contradict a complete run with
    # explicit EDIFF evidence. Retain the warning and any actual failures.
    if warning and not (terminal and confirmed is True and not markers):
        blockers.append("scf_warning")
    rebound = (segment.get("progress", {}).get("force") or {}).get("single_recent_rebound")
    concerning = label in {"flat", "rising"} and not rebound
    stalled = concerning and ibrion in {1, 2, 3} and nsw != 0
    if concerning and state == "running" and ibrion not in {-1, 0} and nsw != 0:
        blockers.append("force_" + label)
    classification = state
    final = {}
    if cancelled_before_start:
        classification = "cancelled_before_start"
        blockers.append("scheduler_cancelled")
    elif state in {"failed", "cancelled"}:
        classification = "runtime_failed"
        blockers.append("scheduler_" + state)
    elif state == "completed":
        classification = "completed_unverified"
        if terminal and detailed and native["status"] == "observed":
            result = assess_monitor_convergence(native)
            final = dict(
                normal_termination=native.get("normal_termination"),
                all_electronic_cycles_converged=confirmed,
                ionic_accuracy_marker=(native.get("ionic_stop") or {}).get("final_accuracy"),
                absolute_energy_change_ev=(native.get("ionic_stop") or {}).get(
                    "absolute_energy_change_ev"
                ),
                outcar_sha256=native.get("outcar_sha256"),
            )
            blockers.extend(result["blockers"])
            if not native.get("normal_termination"):
                blockers.append("normal_termination_missing")
            if nsw and ibrion is None:
                blockers.append("ionic_method_unverified")
            ended = _epoch(job.get("EndTime"))
            if ended and max(native["outcar_mtime"], contcar_time or 0) >= ended + 1:
                blockers.append("output_postdates_allocation")
            for name in ("POSCAR", "INCAR"):
                if native["file_mtime"][name] > native["outcar_mtime"]:
                    blockers.append("input_changed_after_output:" + name)
            if (
                native.get("outcar_size") != execution["outcar_size_bytes"]
                or int(native["outcar_mtime"]) != execution["outcar_mtime"]
                or int(contcar_time or 0) != execution["contcar_mtime"]
            ):
                blockers.append("output_changed_between_probes")
            if not blockers and result["status"] == "converged" and structure["status"] == "intact":
                classification = "converged"
                if result.get("stage") == "relax":
                    label = "converged"
        else:
            blockers.append("final_evidence_missing")
    elif state == "running":
        if warning:
            classification = "scf_unhealthy"
        elif stalled and (active is not None or source == "outcar_optimizer_summary"):
            classification = "ionic_stalled"
        elif structure["geometry_issues"]:
            classification = "structure_review"
    elif state != "pending":
        classification = "unknown"
    if classification == "completed_unverified" and structure["geometry_issues"]:
        classification = "structure_review"
    if (
        assessment and assessment["trajectory_advice"]["action"] == "continue_monitoring"
        and (classification != "running" or blockers)
    ):
        assessment["trajectory_advice"] = dict(
            action="observe", reason="review_job_classification_and_blockers", advisory_only=True
        )
    inspection = (
        "unknown"
        if not matched
        else "partial"
        if not unallocated and (not task or (evidence is not None and not detailed))
        else "observed"
    )
    return dict(
        job_id=summary["job_id"],
        workdir=path,
        inspection_status=inspection,
        evidence_level="detailed" if detailed else "summary",
        scheduler=dict(
            state=summary.get("scheduler_state"),
            **({"allocation_status": "cancelled_before_start", "unallocated_receipt": receipt}
               if cancelled_before_start else {}),
            node=job.get("NodeList"),
            dependency=summary.get("dependency"),
            exit_code=job.get("ExitCode"),
            **({"batch_exit_code": job["BatchExitCode"]} if matched and job.get("BatchExitCode") else {}),
            elapsed_seconds=parse_slurm_duration(summary.get("elapsed") if matched and not unallocated else None)
            or _number(job.get("ElapsedRaw"), int),
            start_time=job.get("StartTime"),
            **({"scheduler_timezone": summary["scheduler_timezone"]}
               if matched and summary.get("scheduler_timezone") else {}),
            **({"estimated_start_time": summary["estimated_start_time"]}
               if matched and pending and summary.get("estimated_start_time") else {}),
            reason=summary.get("reason"),
            identity=summary.get("identity"),
            allocation_epoch=job.get("allocation_epoch") or job.get("StartTime"),
        ),
        execution=execution,
        **({"final_evidence": final} if final else {}),
        scf=dict(
            status=scf_status,
            **({"history": recent_scf} if recent_scf else {}),
            scope="complete_run" if electronic_evidence else "recent_window",
            unconfirmed_cycles=electronic_evidence.get(
                "unconfirmed_cycles", segment.get("unknown_scf_steps")
            ),
            last_electronic_step=electronic,
            nelm=nelm,
            nelm_contact=contact,
            near_nelm=near,
            nonconverged_steps=failed,
            nonconverged_fraction=0.0 if confirmed else segment.get("nonconverged_fraction"),
            error_markers=sorted(markers),
        ),
        ionic=dict(
            **assessment,
            status=label,
            ionic_step=metrics.get("last_ionic_iteration")
            or progress.get("outcar_ionic_step")
            or progress.get("ionic_steps"),
            last_energy_step=progress.get("ionic_steps") if "energy_ev" in progress else None,
            ibrion=ibrion,
            nsw=nsw,
            ediffg=ediffg,
            active_fmax_ev_per_angstrom=active,
            raw_fmax_ev_per_angstrom=raw,
            force_to_threshold_ratio=active / -ediffg
            if active is not None and ediffg and ediffg < 0 and ibrion in {1, 2, 3} and nsw
            else None,
            newer_force_block_incomplete=bool(
                history and not metrics.get("latest_force_block_complete")
            ),
            max_force_atom=metrics.get("active_max_force_atom_1based"),
            active_max_force_atom=metrics.get("active_max_force_atom_1based"),
            raw_max_force_atom=metrics.get("max_force_atom_1based"),
            active_force_trend=trends["active_force_trend"],
            raw_force_trend=raw_trend,
            recent_fmax_ev_per_angstrom=recent,
            force_source=source,
            force_trend=trend,
            energy_ev=progress.get("energy_ev"),
            recent_energies_ev=progress.get("recent_free_energies_ev", []),
        ),
        structure=structure,
        classification=dict(
            state=classification,
            blockers=list(dict.fromkeys(blockers)),
            recommended_action=_ACTION[classification],
        ),
    )
