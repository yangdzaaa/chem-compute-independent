"""ORCA observations, independent of the single point acceptance gate."""

import math
import re

from .electronic_methods import NORMAL_END, RESULT_LINE, RUN_ERROR
from .inputs import printed_number
from .results import (
    FINAL_ENERGY,
    IRC_POINT,
    NUMBER,
    OPTIMIZATION_CONVERGED,
    OPTIMIZATION_FAILURE,
    SCAN_FAILURE,
    SCAN_STEP,
    observe_scan_coordinate,
    starts_job,
)


def _finish_scan_point(state, progress):
    point = state.pop("scan_step", None)
    if point and point.pop("converged", False) and "energy_hartree" in point:
        progress["last_confirmed_scan_point"] = point
        progress["scan_energy_count"] += 1


def advance(state, raw):
    p = state.setdefault("progress", dict(segment=0, termination="pending"))
    offset = state.get("offset", 0)
    for data in raw.splitlines(keepends=True):
        line = data.decode(errors="replace").strip()
        if starts_job(line, state) and offset:
            p = state["progress"] = dict(segment=p["segment"] + 1, termination="pending")
            state["start"] = offset
            state.setdefault("starts", [0]).append(offset)
            state.pop("frequencies", None)
            state.pop("table", None)
            state.pop("scan_step", None)
        offset += len(data)
        if p["termination"] == "normal" and (RESULT_LINE.match(line) or NORMAL_END.match(line)):
            p.update(termination="error", reason="ambiguous_restart_after_termination")
        if "scan_step" in state and line.startswith("FINAL SINGLE POINT ENERGY"):
            state["scan_step"].pop("energy_hartree", None)
        if m := FINAL_ENERGY.fullmatch(line):
            value = printed_number(m[1])
            if math.isfinite(value):
                trend = p.setdefault("energy_trend_hartree", [])
                trend.append(value)
                del trend[:-5]
                p["energy_count"] = p.get("energy_count", 0) + 1
                if "scan_step" in state:
                    state["scan_step"]["energy_hartree"] = value
        if "NORMAL MODES" in line:
            state.pop("frequencies", None)
        if "VIBRATIONAL FREQUENCIES" in line:
            state["frequencies"] = True
            p.update(frequency_count=0, imaginary_count=0)
        if state.get("frequencies") and (m := re.match(rf"\d+:\s*({NUMBER})\s*cm(?:\*\*|\^)?-1\b", line)):
            frequency = printed_number(m[1])
            if math.isfinite(frequency):
                p["frequency_count"] += 1
                p["imaginary_count"] += int(frequency < 0)
        if m := IRC_POINT.match(line):
            p["irc_point"] = int(m[1])
        if p["termination"] == "normal" and re.match(r"[ *=\-]*IRC\b", line, re.I):
            p.update(termination="error", reason="ambiguous_restart_after_termination")
        if m := SCAN_STEP.match(line):
            _finish_scan_point(state, p)
            p.setdefault("scan_energy_count", 0)
            p["scan_point"] = int(m[1]) if m[1] else None
            if p["scan_point"]:
                state["scan_step"] = {"point": p["scan_point"]}
            else:
                p["scan_failure"] = "orca_scan_step_unverified"
        if "scan_step" in state:
            observe_scan_coordinate(state["scan_step"], line)
            if error := state["scan_step"].get("coordinate_error"):
                p["scan_failure"] = error
                state.pop("scan_step")
        if OPTIMIZATION_FAILURE.search(line):
            p["optimization_converged"] = False
        if OPTIMIZATION_CONVERGED in line:
            p["optimization_converged"] = True
            if "scan_step" in state:
                state["scan_step"]["converged"] = True
        if "scan_step" in state and SCAN_FAILURE.search(line):
            p["scan_failure"] = line[:180]
            state.pop("scan_step")
        if "Geometry convergence" in line:
            state["table"] = {}
        if "table" in state and (
            m := re.match(
                rf"(RMS gradient|MAX gradient|RMS step|MAX step)\s+({NUMBER})\s+({NUMBER})\s+(YES|NO)\b",
                line,
                re.I,
            )
        ):
            value, threshold = map(printed_number, m.group(2, 3))
            table = state["table"]
            key = m[1].lower()
            if (
                key in table
                or not value >= 0
                or not threshold > 0
                or not math.isfinite(threshold)
                or not math.isfinite(value / threshold)
            ):
                del state["table"]
            else:
                table[key] = dict(
                    value=value,
                    threshold=threshold,
                    ratio=value / threshold,
                    reported_converged=m[4].upper() == "YES",
                )
                if len(table) == 4:
                    p["latest_complete_step"] = state.pop("table")
                    ratios = p.setdefault("max_gradient_ratio_trend", [])
                    ratios.append(table["max gradient"]["ratio"])
                    del ratios[:-5]
        if RUN_ERROR.search(line):
            p.update(termination="error", reason=line[:180])
        elif NORMAL_END.match(line) and p["termination"] != "error":
            _finish_scan_point(state, p)
            p["termination"] = "normal"
    state["offset"] = offset
    return state
