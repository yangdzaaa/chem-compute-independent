"""Summarize bounded NEB image tails without qualifying a barrier."""

import re
from typing import Any

from chem_compute_vasp.diagnostic_trends import bounded_progress_trends
from chem_compute_vasp.fixture_replay import IONIC_SUMMARY_PATTERN, SCF_STEP_PATTERN
from chem_compute_vasp.text_output import collect_outcar_error_markers
from chem_compute_vasp.walltime_monitor import last_electronic_loop_seconds


def image_progress(image_id: str, logs: dict[str, str], truncated: bool) -> dict[str, Any]:
    osz = logs.get("OSZICAR", "")
    out = logs.get("OUTCAR", "")
    trends = bounded_progress_trends({"oszicar_tail": osz, "outcar_tail": out})
    ionic = list(IONIC_SUMMARY_PATTERN.finditer(osz))
    scf = list(SCF_STEP_PATTERN.finditer(osz))
    active = bool(scf and (not ionic or scf[-1].start() > ionic[-1].start()))
    completed = trends.get("ionic_steps")
    if active and not truncated and completed is None:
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
    section = out.rsplit("TOTAL-FORCE", 1)
    force = None
    if (len(section) == 2 and re.search(r"NEB:.*?FORCES:\s+max atom,", section[-1], re.S)
            and trends.get("force_source") == "outcar_optimizer_summary"):
        force = trends["max_force_ev_per_ang"]
    errors = sorted(set(collect_outcar_error_markers(out + "\n" + osz)))
    return dict(image_id=image_id, started=True if current or electronic or ionic else None,
                ionic_step=current, completed_ionic_steps=completed, electronic_step=electronic,
                energy_ev=trends.get("energy_ev"), neb_optimizer_max_force_ev_per_ang=force,
                last_loop_seconds=last_electronic_loop_seconds(out), errors=errors, oszicar_truncated=truncated)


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
    if steps and None not in steps and len(steps) > 1:
        result["lagging_images"] = [r["image_id"] for r in rows if r["completed_ionic_steps"] == min(steps)]
    if len(steps) == 1 and None not in steps and all(r["energy_ev"] is not None for r in rows):
        peak = max(r["energy_ev"] for r in rows)
        result["highest_internal_images"] = [r["image_id"] for r in rows if r["energy_ev"] == peak]
    return result
