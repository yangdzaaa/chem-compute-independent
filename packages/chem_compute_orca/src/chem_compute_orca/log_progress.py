"""ORCA observations, independent of the single point acceptance gate."""

import math
import re

from .results import NUMBER


def advance(state, raw):
    p = state.setdefault("progress", dict(segment=0, termination="pending"))
    offset = state.get("offset", 0)
    for data in raw.splitlines(keepends=True):
        line = data.decode(errors="replace").strip()
        version = re.match(r"Program Version\s+\S+", line)
        if (version and state.get("version_seen")) or (
            offset and re.match(r"\*?\s*JOB NUMBER\s+(?:[2-9]|[1-9]\d+)\b", line)
        ):
            p = state["progress"] = dict(segment=p["segment"] + 1, termination="pending")
            state["start"] = offset
            state.setdefault("starts", [0]).append(offset)
            state.pop("frequencies", None)
            state.pop("table", None)
        if version:
            state["version_seen"] = True
        offset += len(data)
        if m := re.fullmatch(rf"FINAL SINGLE POINT ENERGY\s+({NUMBER})", line):
            value = float(m[1].replace("D", "E").replace("d", "e"))
            if math.isfinite(value):
                trend = p.setdefault("energy_trend_hartree", [])
                trend.append(value)
                del trend[:-5]
                p["energy_count"] = p.get("energy_count", 0) + 1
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
            p["irc_point" if m[1].upper() == "IRC" else "scan_point"] = int(m[2])
        if "THE OPTIMIZATION HAS CONVERGED" in line:
            p["optimization_converged"] = True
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
            p["termination"] = "normal"
    state["offset"] = offset
    return state
