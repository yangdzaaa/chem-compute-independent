"""Describe a continuous ionic prefix, separately from a verified terminal observation."""

from __future__ import annotations

import math
from itertools import pairwise
from statistics import median
from typing import Any

from chem_compute_vasp.diagnostic_trends import _force_trend, contiguous_force_window

Row = dict[str, Any]
_ACTIVE = "active_max_force_ev_per_ang"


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


def recovery_assessment(diagnosis: Row) -> Row:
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
