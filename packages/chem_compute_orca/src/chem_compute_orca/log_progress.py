"""ORCA observations, independent of the single point acceptance gate."""

import math
import re

from .results import NUMBER, starts_job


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
        if m := re.fullmatch(rf"FINAL SINGLE POINT ENERGY\s+({NUMBER})", line):
            if p["termination"] == "normal":
                p.update(termination="error", reason="ambiguous_restart_after_termination")
            value = float(m[1].replace("D", "E").replace("d", "e"))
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
        if state.get("frequencies") and (m := re.match(rf"\d+:\s*({NUMBER})\s*cm\*\*-1", line)):
            p["frequency_count"] += 1
            p["imaginary_count"] += int(m[1].startswith("-") and float(m[1].replace("D", "E")) < 0)
        if m := re.search(
            r"\b(IRC|RELAXED SURFACE SCAN)\s+(?:STEP|POINT)\s*[:#]?\s*(\d+)", line, re.I
        ):
            if m[1].upper() == "IRC":
                p["irc_point"] = int(m[2])
            else:
                _finish_scan_point(state, p)
                p.setdefault("scan_energy_count", 0)
                p["scan_point"] = int(m[2])
                state["scan_step"] = {"point": p["scan_point"]}
        if "THE OPTIMIZATION HAS CONVERGED" in line:
            p["optimization_converged"] = True
            if "scan_step" in state:
                state["scan_step"]["converged"] = True
        if "scan_step" in state and re.search(
            r"OPTIMIZATION (?:DID NOT CONVERGE|HAS NOT CONVERGED)|MAXIMUM NUMBER OF OPTIMIZATION CYCLES REACHED",
            line,
            re.I,
        ):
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
            value, threshold = (float(x.replace("D", "E")) for x in m.group(2, 3))
            table = state["table"]
            key = m[1].lower()
            if (
                key in table
                or not value >= 0
                or not threshold > 0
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
        if re.search(
            r"error termination|terminated abnormally|SCF NOT CONVERGED|finished by error",
            line,
            re.I,
        ):
            p.update(termination="error", reason=line[:180])
        elif "ORCA TERMINATED NORMALLY" in line and p["termination"] != "error":
            _finish_scan_point(state, p)
            p["termination"] = "normal"
    state["offset"] = offset
    return state
