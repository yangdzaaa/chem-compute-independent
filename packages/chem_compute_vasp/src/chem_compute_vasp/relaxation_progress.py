"""Describe a continuous ionic prefix, separately from a verified terminal observation."""

from __future__ import annotations

import math
import re
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

from chem_compute_core.log_stream import scan_text_log

from chem_compute_vasp.diagnostic_trends import _force_trend, contiguous_force_window
from chem_compute_vasp.fixture_replay import IONIC_SUMMARY_PATTERN, NUMBER_PATTERN

Row = dict[str, Any]
_ACTIVE = "active_max_force_ev_per_ang"
_TRIAL = re.compile(
    rf"\s*trial:\s*gam=\s*{NUMBER_PATTERN}\s+g\(F\)=\s*{NUMBER_PATTERN}"
    rf"\s+g\(S\)=\s*{NUMBER_PATTERN}\s+ort\s*=\s*{NUMBER_PATTERN}"
    rf"\s*\(trialstep\s*=\s*{NUMBER_PATTERN}\s*\)\s*"
)


def _cg_markers(stdout: Path, frames: list[Row]) -> tuple[list[Row], str]:
    """Match VASP's new search directions to this OUTCAR, never to step parity."""
    if stdout.is_symlink() or not stdout.is_file():
        raise ValueError("stdout_unavailable")
    marked: list[Row] = []
    count = 0

    def consume(block: str) -> None:
        nonlocal count
        if not block.endswith("\n"):
            raise ValueError("incomplete_stdout")
        for line in block.splitlines():
            if "F=" in line and re.match(r"\s*\d+\s+F=", line):
                match = IONIC_SUMMARY_PATTERN.match(line)
                if not match or count >= len(frames) or match[1] != str(count + 1):
                    raise ValueError("stdout_step_mismatch")
                actual = frames[count]["free_energy_ev"]
                printed = Decimal(match[2])
                # F is rounded more coarsely than the OUTCAR total free energy.
                unit = Decimal(1).scaleb(int(printed.as_tuple().exponent))
                if (actual is None or not math.isfinite(actual)
                        or abs(printed - Decimal(str(actual))) > unit / 2 + Decimal("5e-9")):
                    raise ValueError("stdout_energy_mismatch")
                count += 1
            elif line.lstrip().startswith("trial:"):
                if not count or not _TRIAL.fullmatch(line) or (marked and marked[-1] is frames[count - 1]):
                    raise ValueError("ambiguous_trial_marker")
                marked.append(frames[count - 1])
            elif count and line.lstrip().lower().startswith("vasp."):
                raise ValueError("stdout_multiple_runs")

    identity = scan_text_log(stdout, consume)
    if not identity["source_unchanged"] or count != len(frames):
        raise ValueError("incomplete_stdout")
    return marked, identity["source_sha256"]


def comparable_windows(diagnosis: Row, stdout: Path) -> Row:
    """Descriptive paired medians, independent of convergence or restart eligibility."""
    health = diagnosis.get("trajectory_health") or {}
    segments = health.get("segments") or []
    outcar = diagnosis.get("outcar_summary") or {}
    unknown: Row = {"status": "insufficient_evidence"}
    if (
        not health.get("current_segment_has_frames") or not health.get("latest_frame_confirmed")
        or not outcar.get("source_unchanged") or outcar.get("truncated")
        or outcar.get("run_header_count") != 1 or len(segments) != 1
        or (diagnosis.get("method_check") or {}).get("conflicts")
    ):
        return {**unknown, "reason": "unconfirmed_single_run"}
    segment = segments[0]
    frames = segment["frames"]
    progress = segment["progress"]
    optimizer = _integer(segment["parameters"].get("IBRION"))
    if (
        optimizer not in (1, 2, 3) or not progress["scf_confirmed"]
        or progress["last_iteration"] != len(frames) or progress["first_iteration"] != 1
        or progress["observed_steps"] != len(frames)
        or any(f.get("active_l2_ev_per_ang") is None or f.get(_ACTIVE) is None for f in frames)
    ):
        return {**unknown, "reason": "unverified_optimization_history"}
    evidence: Row = {"basis": "ionic_evaluations", "optimizer": optimizer}
    if optimizer == 2:
        try:
            frames, digest = _cg_markers(stdout, frames)
        except (OSError, ArithmeticError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "stdout_unreadable"
            return {**unknown, "reason": reason}
        evidence.update(basis="cg_trial_markers", stdout_sha256=digest)
    # Two adjacent, disjoint samples. The cap affects display only, not any gate.
    width = min(6, len(frames) // 2)
    evidence["comparable_steps"] = len(frames)
    if width < 2:
        return {**unknown, **evidence, "reason": "short_comparable_history"}
    windows = [frames[-2 * width : -width], frames[-width:]]
    deltas = [b[_ACTIVE] - a[_ACTIVE] for a, b in pairwise(frames[-5:])]
    return {
        **evidence, "status": "descriptive_only",
        "alternating_last_five": all(a * b < 0 for a, b in pairwise(deltas))
        if len(deltas) == 4 else None,
        "iterations": [[f["ionic_iteration"] for f in window] for window in windows],
        "active_max_medians_ev_per_ang": [median(f[_ACTIVE] for f in w) for w in windows],
        "active_l2_medians_ev_per_ang": [median(f["active_l2_ev_per_ang"] for f in w) for w in windows],
    }


def contact_review(health: Row) -> Row:
    """Only declared cross-interface pairs count. An outlier is not proof of desorption."""
    unconfirmed = {"status": "unconfirmed"}
    if not health.get("current_segment_has_frames") or not health.get("latest_frame_confirmed"):
        return unconfirmed
    ads = set(health.get("adsorbate_indices_1based") or [])
    pairs = [
        rule for rule in health["segments"][-1].get("bond_history", [])
        if (rule["i_1based"] in ads) != (rule["j_1based"] in ads)
    ]
    if not pairs or any(rule["last_outside"] is None for rule in pairs):
        return unconfirmed
    outside = [[r["i_1based"], r["j_1based"]] for r in pairs if r["last_outside"]]
    return {
        "status": "review_other_anchors_and_sites" if outside else "within_declared_ranges",
        "outside_pairs_1based": outside,
    }


def _active_history(rows: list[Row]) -> Row | None:
    values = [r[_ACTIVE] for r in rows]
    if any(x is None for x in values):
        return None
    start, last = values[0], values[-1]
    deltas = [b - a for a, b in pairwise(values)]
    turns = sum(a * b < 0 for a, b in pairwise(deltas))
    streak = 0
    for change in reversed(deltas):
        if change < 0:
            break
        streak += 1
    return {
        "initial_ev_per_ang": start,
        "latest_ev_per_ang": last,
        "change_ev_per_ang": last - start if deltas else None,
        # Match the near-zero convention used by diagnostic_trends._force_trend.
        "change_fraction": (last - start) / start if deltas and start > 1e-9 else None,
        "turns": turns,
        "turn_fraction": turns / (len(deltas) - 1) if len(deltas) >= 2 else None,
        "trailing_no_decrease_steps": streak if deltas else None,
        "single_recent_rebound": len(deltas) >= 4
        and deltas[-1] > 0
        and all(change < 0 for change in deltas[-4:-1]),
        "recent_windows": {
            str(n): _force_trend(rows[-n:], _ACTIVE) if len(rows) >= n else None
            for n in (5, 10, 20)
        },
    }


def segment_progress(frames: list[Row]) -> Row:
    """Keep numbering gaps and unavailable observations out of path and trend aggregates."""
    rows = list(contiguous_force_window(frames))
    if rows[-1]["ionic_iteration"] is None:
        rows = rows[-1:]
    seconds = [r["wall_seconds"] for r in rows if r["wall_seconds"] is not None]
    moves = [r["configuration_move_ang"] for r in rows[1:] if "configuration_move_ang" in r]
    complete = bool(moves) and len(moves) == len(rows) - 1
    cosines = [r["move_cosine"] for r in rows[2:] if r.get("move_cosine") is not None]
    energies = [r["free_energy_ev"] for r in rows]
    return {
        "scope": "latest_contiguous_complete_force_blocks",
        "observed_steps": len(rows),
        "first_iteration": rows[0]["ionic_iteration"],
        "last_iteration": rows[-1]["ionic_iteration"],
        "scf_confirmed": all(r["scf_converged"] is True for r in rows),
        "force": _active_history(rows),
        "energy_change_ev": energies[-1] - energies[0]
        if len(rows) > 1 and None not in energies
        else None,
        "geometry": {
            "basis": "all printed Cartesian coordinates, fixed-cell minimum images, 3N norm",
            "observed_moves": len(moves),
            "configuration_path_ang": math.fsum(moves) if complete else None,
            "maximum_step_ang": max(r["max_displacement_ang"] for r in rows[1:])
            if complete
            else None,
            "nonzero_move_pairs": len(cosines),
            "opposing_move_pairs": sum(c < 0 for c in cosines) if cosines else None,
            "last_move_cosine": rows[-1].get("move_cosine") if len(rows) >= 3 else None,
            "two_step_printed_returns": sum(bool(r.get("two_step_return")) for r in rows[2:])
            if complete and len(rows) >= 3
            else None,
        },
        "wall_seconds": {
            "source": "LOOP+ real time",
            "observed_steps": len(seconds),
            "observed_sum": math.fsum(seconds) if seconds else None,
            "median": median(seconds) if seconds else None,
            "last": rows[-1]["wall_seconds"],
        },
    }


def _integer(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.removeprefix("-").isdecimal() and len(value) <= 12:
        return int(value)
    return None


def _threshold(params: Row) -> float | None:
    try:
        value = float(str(params.get("EDIFFG")).upper().replace("D", "E"))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def prefix_assessment(
    segment: Row | None, latest: bool, *, settings: Row | None = None
) -> tuple[Row, Row]:
    """No learned predictor. NSW limits the current run; it does not predict convergence."""
    params = (settings or {}) | (segment["parameters"] if segment else {})
    optimizer = _integer(params.get("IBRION"))
    budget = _integer(params.get("NSW"))
    threshold = _threshold(params)
    progress = segment["progress"] if segment else {}
    step = progress.get("last_iteration") if latest else None
    relaxation = optimizer in (1, 2, 3) and (budget is None or budget > 0)
    remaining: Row = {
        "status": "insufficient_evidence",
        "reason": "no independently validated predictor",
        "prediction_interval": None,
        "unused_nsw_after_complete_step": budget - step
        if relaxation and budget and step and 0 < step <= budget
        else None,
    }
    force = progress.get("force") or {}
    window = (force.get("recent_windows") or {}).get("5")
    action = "observe"
    if (optimizer is not None and not relaxation) or budget == 0:
        action, reason = "not_applicable", "not_an_ionic_relaxation"
        remaining.update(status=action, reason=reason)
    elif not latest or not step:
        reason = "current_numbered_force_frame_unconfirmed"
    elif not relaxation or not force or budget is None or step > budget:
        reason = "optimizer_or_active_force_unverified"
    elif not progress["scf_confirmed"]:
        reason = "review_electronic_cycles_first"
    elif threshold is None or threshold >= 0:
        reason = "force_is_not_confirmed_stopping_criterion"
    elif force["latest_ev_per_ang"] < -threshold:
        reason = "check_terminal_evidence_before_acceptance"
    elif not window:
        reason = "fewer_than_five_contiguous_steps"
    elif window["alternating_last_five"]:
        action, reason = "review_optimizer", "alternating_active_force_check_scf_and_potim"
    elif force["trailing_no_decrease_steps"] >= 4:
        action, reason = "review_optimizer", "no_active_force_decrease_in_last_five"
    elif remaining["unused_nsw_after_complete_step"] == 0:
        reason = "configured_step_limit_reached"
    elif window["label"] == "down":
        action, reason = "continue_monitoring", "declining_recent_active_force"
    elif force["single_recent_rebound"]:
        reason = "single_rebound_after_decline"
    else:
        reason = "trend_inconclusive"
    return remaining, {"action": action, "reason": reason, "advisory_only": True}


def recovery_assessment(diagnosis: Row, *, stdout: Path | None = None) -> Row:
    """Count actual follow-up only for a single verified completed relaxation."""
    from chem_compute_vasp.text_output import ionic_stop_check

    health = diagnosis.get("trajectory_health") or {}
    outcar = diagnosis.get("outcar_summary") or {}
    convergence = diagnosis.get("convergence") or {}
    segments = health.get("segments") or []
    advice = dict(health.get("trajectory_advice") or {})
    if not advice:
        return {"action": "observe", "reason": "missing_trajectory", "advisory_only": True}
    if advice["action"] == "not_applicable":
        return advice
    if stdout is not None:
        comparison = advice["comparable_windows"] = comparable_windows(diagnosis, stdout)
        if comparison.get("basis") == "cg_trial_markers":
            alternating = comparison.get("alternating_last_five")
            if alternating is False and advice["reason"] == "alternating_active_force_check_scf_and_potim":
                advice.update(action="observe", reason="alternation_not_confirmed_at_cg_markers")
            elif alternating is True and advice["reason"] in (
                "declining_recent_active_force", "trend_inconclusive", "configured_step_limit_reached"
            ):
                advice.update(action="review_optimizer", reason="alternating_cg_search_directions")
    if diagnosis.get("structure_issues"):
        return {**advice, "action": "review_geometry", "reason": "check_structure_before_restart"}
    if diagnosis.get("failure_class") == "converged" and convergence.get("status") == "converged":
        advice.update(action="review_terminal", reason="check_final_geometry_and_method")
        stop = outcar.get("ionic_stop") or {}
        evidence = convergence.get("evidence") or {}
        if len(segments) != 1:
            return advice
        segment = segments[0]
        progress = segment["progress"]
        step = progress["last_iteration"]
        threshold = _threshold(segment["parameters"])
        if (
            not threshold
            or threshold != (convergence.get("thresholds") or {}).get("EDIFFG")
            or ionic_stop_check(threshold, stop, outcar)["blockers"]
        ):
            return advice
        if (
            step
            and step == stop.get("step") == evidence.get("step")
            and step == outcar.get("last_ionic_iteration") == health["complete_steps"]
            and progress["first_iteration"] == 1
            and progress["observed_steps"] == step
            and progress["scf_confirmed"]
            and health["latest_frame_confirmed"]
            and _integer(segment["parameters"].get("IBRION")) in (1, 2, 3)
            and outcar.get("run_header_count") == 1
            and outcar.get("completed")
            and outcar.get("source_unchanged")
            and not outcar.get("truncated")
            and stop.get("final_accuracy")
            and evidence.get("final_force_seen")
            and not evidence.get("blockers")
            and not (diagnosis.get("method_check") or {}).get("conflicts")
            and health["remaining_steps"]["unused_nsw_after_complete_step"] is not None
            and (threshold > 0 or health["endpoint_force_below_negative_ediffg"] is True)
        ):
            health["remaining_steps"].update(
                status="observed_converged",
                reason="verified_terminal_relaxation",
                observed_remaining_steps=0,
                terminal_iteration=step,
                retrospective_only={
                    "after_iteration": "terminal_iteration - completed_iteration",
                    "first_iteration": 1,
                    "additional_steps_after_first": step - 1,
                    "additional_steps_after_window": {
                        str(n): step - n for n in (5, 10, 20) if n <= step
                    },
                    "outcar_sha256": outcar.get("source_sha256"),
                },
            )
        return advice
    if advice["action"] == "continue_monitoring" and (
        diagnosis.get("failure_class") not in {"partial_progress", "unknown", "convergence_unknown"}
        or (diagnosis.get("method_check") or {}).get("conflicts")
    ):
        advice.update(action="observe", reason="review_failure_and_method_first")
    elif outcar.get("completed") and advice["action"] == "continue_monitoring":
        advice.update(action="observe", reason="run_ended_without_confirmed_convergence")
    return advice
