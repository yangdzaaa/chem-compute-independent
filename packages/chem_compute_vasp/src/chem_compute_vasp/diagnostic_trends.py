"""Trend diagnostics derived from the teacher-authorized VASP_check logic.

The MCP already owns bounded OUTCAR and OSZICAR parsing.  This module consumes
those structured parser results instead of reopening files or depending on a
site-specific executable layout.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from itertools import pairwise
from statistics import median
from typing import Any


def latest_outcar_segment(text: str) -> tuple[str, bool]:
    """Separate an observed restart from unbound summaries of the earlier run."""
    start = 0
    for header in re.finditer(r"(?im)^[ \t]*vasp\.\d", text):
        start = header.start()
    return text[start:], bool(start and text[:start].strip())


def bounded_progress_trends(item: dict[str, Any]) -> dict[str, Any]:
    """Describe the most recent contiguous OSZICAR / OUTCAR tail, never a final gate."""
    from chem_compute_vasp.fixture_replay import (
        IONIC_SUMMARY_PATTERN,
        NUMBER_PATTERN,
        SCF_STEP_PATTERN,
    )
    from chem_compute_vasp.force_metrics import parse_force_metrics

    outcar, restarted = latest_outcar_segment(item.get("outcar_tail") or "")
    if restarted:
        # Grep summaries and OSZICAR tails have no run identity.
        item = {}
    oszicar = item.get("recent_oszicar_ionic") or item.get("oszicar_tail") or ""
    steps: list[dict[str, Any]] = []
    for match in IONIC_SUMMARY_PATTERN.finditer(oszicar):
        index, energy = float(match[1]), float(match[2])
        if not index.is_integer() or not math.isfinite(energy):
            steps.clear()
            continue
        if steps and index != steps[-1]["step"] + 1:
            steps.clear()
        steps.append({"step": int(index), "free_energy": energy})
    result: dict[str, Any] = {}
    scf = list(SCF_STEP_PATTERN.finditer(item.get("oszicar_tail") or ""))
    if scf and math.isfinite(float(scf[-1][3])):
        result.update(last_scf_solver=scf[-1][1], last_scf_energy_ev=float(scf[-1][3]))
    if steps:
        result.update(
            ionic_steps=steps[-1]["step"],
            energy_ev=steps[-1]["free_energy"],
            energy_source="OSZICAR.F",
            recent_free_energies_ev=[s["free_energy"] for s in steps[-5:]],
        )
    iterations = re.findall(
        r"\bIteration\s+(\d+)\(\s*(\d+)\s*\)", item.get("latest_outcar_iteration") or outcar
    )
    if iterations:
        current, electronic = map(int, iterations[-1])
        result.update(outcar_ionic_step=current, outcar_electronic_step=electronic)
        if not steps:
            result["ionic_steps"] = max(0, current - 1)
            result["ionic_steps_source"] = "lower_bound_from_outcar_iteration"
    nelm = re.search(r"\bNELM\s*=\s*(\d+)", item.get("outcar_nelm") or outcar)
    if nelm:
        result["nelm"] = int(nelm[1])
    forces = parse_force_metrics(outcar)
    history = forces["force_history"]
    if history:
        result["raw_max_force_ev_per_ang"] = history[-1]["max_force_ev_per_ang"]
    # The optimizer's reported norm can exclude frozen atoms. Never splice it
    # into the raw TOTAL-FORCE series or project constraints from an unknown mask.
    summaries = re.findall(
        rf"(?im)^\s*FORCES:\s+max atom,\s*RMS\s*=?\s+({NUMBER_PATTERN})\s+{NUMBER_PATTERN}\s*$",
        item.get("recent_outcar_forces") or outcar,
    )
    if summaries and all(math.isfinite(float(v)) for v in summaries):
        history = [
            {"step": i, "max_force_ev_per_ang": float(v)} for i, v in enumerate(summaries, 1)
        ]
        forces = {"force_history": history}
        result.update(
            max_force_ev_per_ang=float(summaries[-1]), force_source="outcar_optimizer_summary"
        )
    elif forces["max_force_ev_per_ang"] is not None:
        result.update(
            max_force_ev_per_ang=forces["max_force_ev_per_ang"],
            force_source="last_complete_total_force"
            if forces["complete_force_blocks"]
            else "outcar_force_summary",
        )
    trends = summarize_output_trends(forces, {"ionic_steps": steps})
    history = contiguous_force_window(history[-5:])
    if len(history) >= 2:
        result["recent_max_forces_ev_per_ang"] = [
            row["max_force_ev_per_ang"] for row in history[-5:]
        ]
        result["force_trend"] = {
            k: v
            for k, v in trends["force_trend"].items()
            if k in {"label", "window_steps", "theil_sen_slope_ev_per_ang_per_step"}
        }
    if trends["energy_trend"]:
        result["energy_trend"] = trends["energy_trend"]
    return result


def analyze_md_temperature(
    temperatures: Sequence[float | None], tebeg: float | None = None, window: int = 20,
) -> dict[str, Any] | None:
    """Port the temperature window statistics from VASP_check.py."""
    valid = [temperature for temperature in temperatures
             if temperature is not None and math.isfinite(temperature)]
    if len(valid) < window + 5:
        return None
    recent = valid[-window:]
    mean = sum(recent) / len(recent)
    variance = sum((temperature - mean) ** 2 for temperature in recent) / len(recent)
    std = math.sqrt(variance)
    center = (len(recent) - 1) / 2
    numerator = sum((index - center) * (temperature - mean)
                    for index, temperature in enumerate(recent))
    denominator = sum((index - center) ** 2 for index in range(len(recent)))
    return {
        "mean_k": mean,
        "std_k": std,
        "relative_std_percent": 100.0 * std / mean if mean > 1e-6 else 0.0,
        "slope_k_per_step": numerator / denominator if denominator else 0.0,
        "window_steps": window,
        "recent_k": recent,
        "tebeg_k": tebeg,
        "sample_count": len(valid),
    }


def summarize_output_trends(
    outcar: dict[str, Any] | None,
    oszicar: dict[str, Any] | None,
) -> dict[str, Any]:
    outcar = outcar or {}
    force_history = outcar.get("force_history", [])
    raw_force = _force_trend(force_history, "max_force_ev_per_ang")
    active_force = None
    if outcar.get("active_degrees_of_freedom"):
        active_force = _force_trend(force_history, "active_max_force_ev_per_ang")
    force = active_force if outcar.get("active_degrees_of_freedom") else raw_force
    energies = [
        step["free_energy"]
        for step in (oszicar or {}).get("ionic_steps", [])
        if isinstance(step.get("free_energy"), (int, float))
        and math.isfinite(float(step["free_energy"]))
    ]
    energy = _energy_trend(energies)
    timing = outcar.get("timing")
    return {
        "status": "ok" if force or energy or timing else "insufficient_evidence",
        "schema_version": "chem.compute.vasp.output-trends.v1",
        "force_trend": force,
        "raw_force_trend": raw_force,
        "active_force_trend": active_force,
        "energy_trend": energy,
        "timing": timing,
    }


def contiguous_force_window(samples: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
    """Keep the latest continuous run. Headerless logs retain force-block order."""
    for index in range(len(samples) - 1, 0, -1):
        if samples[index].get("segment_start"):
            return samples[index:]
        previous = samples[index - 1].get("ionic_iteration")
        current = samples[index].get("ionic_iteration")
        if previous is None and current is None:
            continue
        if type(previous) is not int or type(current) is not int or current != previous + 1:
            return samples[index:]
    return samples


def single_recent_rebound(values: Sequence[float]) -> bool:
    """A single increase following three consecutive decreases is not a plateau."""
    return len(values) >= 5 and values[-5] > values[-4] > values[-3] > values[-2] < values[-1]


def _force_trend(
    history: Sequence[dict[str, Any]], force_field: str
) -> dict[str, Any] | None:
    samples = contiguous_force_window(history[-30:])
    if not samples:
        return None
    recent = [sample[force_field] for sample in samples]
    if any(value is None or not math.isfinite(value) for value in recent):
        return None
    filtered = list(recent)
    for index in range(1, len(recent) - 1):
        filtered[index] = median(recent[index - 1 : index + 2])
    slopes = [
        (filtered[right] - filtered[left]) / (right - left)
        for left in range(len(filtered))
        for right in range(left + 1, len(filtered))
    ]
    slope = median(slopes) if slopes else 0.0
    midpoint = len(recent) // 2
    mean_change = None
    if len(recent) >= 4 and recent[0] > 1e-9:
        first = sum(filtered[:midpoint]) / midpoint
        second = sum(filtered[midpoint:]) / (len(filtered) - midpoint)
        if first > 1e-9:
            mean_change = (second - first) / first
    relative_slope = (
        slope * (len(recent) - 1) / recent[0] if len(recent) > 1 and recent[0] > 1e-9 else None
    )
    deltas = [b - a for a, b in pairwise(recent[-5:])]
    alternating = len(deltas) == 4 and all(a * b < 0 for a, b in pairwise(deltas))
    spikes = []
    for index in range(1, len(recent) - 1):
        neighbour = (recent[index - 1] + recent[index + 1]) / 2
        if neighbour > 1e-9 and recent[index] > 1.8 * neighbour:
            spikes.append(
                {
                    "force_block_index_1based": samples[index]["step"],
                    "value_ev_per_ang": recent[index],
                    "neighbour_median_ev_per_ang": neighbour,
                }
            )
    if len(recent) < 5 or mean_change is None:
        label = "unknown"
    elif abs(mean_change) < 0.10:
        label = "flat"
    elif mean_change <= -0.10 and slope < -1e-6:
        label = "down"
    elif mean_change >= 0.10 and slope > 1e-6:
        label = "up"
    else:
        label = "flat"
    return {
        "label": label,
        "source_field": force_field,
        "current_max_ev_per_ang": recent[-1],
        "absolute_change_ev_per_ang": recent[-1] - recent[0] if len(recent) > 1 else None,
        "alternating_last_five": alternating if len(recent) >= 5 else None,
        "suggested_review": "check_electronic_convergence_and_optimizer" if alternating else None,
        "window_steps": len(recent),
        "theil_sen_slope_ev_per_ang_per_step": slope,
        "relative_theil_sen_slope": relative_slope,
        "relative_half_window_change": mean_change,
        "spike_count": len(spikes),
        "spikes": spikes[:20],
    }


def _energy_trend(energies: Sequence[float]) -> dict[str, Any] | None:
    if len(energies) < 3:
        return None
    recent = energies[-20:]
    midpoint = len(recent) // 2
    recent_change = (
        sum(recent[midpoint:]) / (len(recent) - midpoint) - sum(recent[:midpoint]) / midpoint
        if len(recent) >= 6
        else recent[-1] - recent[0]
    )
    return {
        "initial_free_energy_ev": energies[0],
        "latest_free_energy_ev": energies[-1],
        "total_change_ev": energies[-1] - energies[0],
        "recent_trend_ev": recent_change,
        "finite_ionic_energy_samples": len(energies),
    }
