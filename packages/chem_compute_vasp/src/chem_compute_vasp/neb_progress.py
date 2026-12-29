"""Summarize bounded NEB image tails without qualifying a barrier."""

import math
import re
from typing import Any

from chem_compute_vasp.diagnostic_trends import bounded_progress_trends
from chem_compute_vasp.fixture_replay import IONIC_SUMMARY_PATTERN, SCF_STEP_PATTERN
from chem_compute_vasp.neb_band_reader import (
    current_neb_run,
    frame_energy,
    ionic_footer,
    optimizer_summary,
    oszicar_matches,
)
from chem_compute_vasp.text_output import collect_outcar_error_markers
from chem_compute_vasp.walltime_monitor import last_electronic_loop_seconds


def image_progress(image_id: str, logs: dict[str, str], truncated: bool) -> dict[str, Any]:
    osz = logs.get("OSZICAR", "")
    out = logs.get("OUTCAR", "")
    trends = bounded_progress_trends({"oszicar_tail": osz, "outcar_tail": out})
    ionic = list(IONIC_SUMMARY_PATTERN.finditer(osz))
    scf = list(SCF_STEP_PATTERN.finditer(osz))
    active = bool(scf and (not ionic or scf[-1].start() > ionic[-1].start()))
    footer = next((item for line in reversed(osz.splitlines()) if (item := ionic_footer(line))), None)
    damaged = footer is not None and footer[1] is None
    if damaged:
        trends.pop("energy_ev", None)
        trends.pop("ionic_steps", None)
    completed = trends.get("ionic_steps")
    if active and not truncated and completed is None and not damaged:
        completed = 0
    current = trends.get("outcar_ionic_step")
    electronic = trends.get("outcar_electronic_step")
    if active:
        electronic = int(scf[-1][2])
        if completed is not None:
            current = completed + 1
    elif ionic:
        current = completed
        electronic = None
    out = current_neb_run(out)
    section = out.rsplit("TOTAL-FORCE", 1)
    force = None
    mismatch = None
    if len(section) == 2 and completed and not damaged:
        frame = re.split(r"\bIteration\s+\d+\s*\(", section[-1], maxsplit=1)[0]
        summary = optimizer_summary(frame)
        steps = re.findall(r"\bIteration\s+(\d+)\s*\(", section[0])
        energy, has_sigma, sigma = frame_energy(frame)
        if not steps or int(steps[-1]) == completed:
            if "TOTEN" in frame and (
                energy is None or not footer or footer[1] is None or not oszicar_matches(energy, footer[1])
            ):
                mismatch = "oszicar_outcar_energy_mismatch"
            elif has_sigma and (
                sigma is None or not footer or footer[2] is None or not oszicar_matches(sigma, footer[2])
            ):
                mismatch = "oszicar_outcar_sigma0_mismatch"
            elif summary:
                force = summary[1]
    errors = sorted(set(collect_outcar_error_markers(out + "\n" + osz)))
    if damaged:
        errors.append("oszicar_last_ionic_step_invalid")
    if mismatch:
        errors.append(mismatch)
        trends.pop("energy_ev", None)
    perpendicular = re.findall(r"NEB:\s+forces: par spring, perp REAL, dneb\s+\S+\s+([-+0-9.Ee]+)", out)
    try:
        projected = float(perpendicular[-1])
    except (ValueError, IndexError):
        projected = None
    return dict(image_id=image_id, started=True if current or electronic or ionic else None,
                perpendicular_force_ev_per_ang=projected if projected is not None and math.isfinite(projected) else None,
                ionic_step=current, completed_ionic_steps=completed, electronic_step=electronic,
                energy_ev=trends.get("energy_ev"), neb_optimizer_max_force_ev_per_ang=force,
                last_loop_seconds=last_electronic_loop_seconds(out), errors=errors, oszicar_truncated=truncated)


def advancement(previous, current):
    """Compare two verified snapshots in the same allocation, never two different jobs."""
    before = {r["image_id"]: r for r in previous.get("images", [])}
    after = {r["image_id"]: r for r in current.get("images", [])}
    verified = bool(before and before.keys() == after.keys() and previous.get("image_sequence_verified")
                    and current.get("image_sequence_verified"))
    advanced = []
    quiet = []
    if verified:
        for image, row in after.items():
            old = before[image]
            step, prior = row.get("completed_ionic_steps"), old.get("completed_ionic_steps")
            if step is None or prior is None or row.get("errors") or step < prior:
                continue
            if step > prior or (row.get("electronic_step") or 0) > (old.get("electronic_step") or 0):
                advanced.append(image)
            elif image in (current.get("output_activity") or {}).get("quiet_images", []):
                quiet.append(image)
    return dict(all_advanced=verified and len(advanced) == len(after), advanced_images=advanced,
                quiet_without_progress=quiet, stall_confirmed=False)


def summarize_band(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = dict(images=rows, intermediate_count=len(rows),
                  started_count=sum(r["started"] is True for r in rows),
                  unknown_images=[r["image_id"] for r in rows if r["started"] is None],
                  abnormal_images=[r["image_id"] for r in rows if r["errors"]])
    for key in ("ionic_step", "electronic_step", "completed_ionic_steps"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key + "_range"] = [min(values), max(values)] if values else None
    if rows and all(r["last_loop_seconds"] is not None for r in rows):
        longest = max(r["last_loop_seconds"] for r in rows)
        result["slowest_last_loop_images"] = [r["image_id"] for r in rows if r["last_loop_seconds"] == longest]
    steps = {r["completed_ionic_steps"] for r in rows}
    if rows and all(r.get("age_seconds") is not None for r in rows):
        # Screening only. Completed images and synchronization waits are not process hangs.
        stale = [r["image_id"] for r in rows if r["age_seconds"] > max(
            900, 10 * (r.get("last_loop_seconds") or 0))]
        result["output_activity"] = {
            "quiet_images": stale,
            "status": "all_quiet" if len(stale) == len(rows) else "partly_quiet" if stale else "recent_output",
            "stall_confirmed": False,
        }
    if rows and all(r.get("neb_optimizer_max_force_ev_per_ang") is not None for r in rows) and (
        len(steps) == 1 and None not in steps and min(steps) > 0
    ):
        result["max_optimizer_force_ev_per_ang"] = max(r["neb_optimizer_max_force_ev_per_ang"] for r in rows)
    if steps and None not in steps and len(steps) > 1:
        result["lagging_images"] = [r["image_id"] for r in rows if r["completed_ionic_steps"] == min(steps)]
    if len(steps) == 1 and None not in steps and all(r["energy_ev"] is not None for r in rows):
        peak = max(r["energy_ev"] for r in rows)
        result["highest_internal_images"] = [r["image_id"] for r in rows if r["energy_ev"] == peak]
    return result
