"""Summarize bounded NEB image tails without qualifying a barrier."""

import math
import re
from datetime import datetime
from typing import Any, Literal

from chem_compute_vasp.live_log import OSZICAR_ELECTRONIC_PREFIX
from chem_compute_vasp.neb_band_reader import (
    _ITER,
    _NUMBER,
    current_neb_run,
    frame_energy,
    ionic_footer,
    optimizer_summary,
    oszicar_matches,
)
from chem_compute_vasp.text_output import ElectronicCycleTracker, collect_outcar_error_markers
from chem_compute_vasp.walltime_monitor import last_electronic_loop_seconds

_SCF_VALUES = re.compile(rf"\s*(\d+)\s+({_NUMBER})(?=[ \t\r\n])")


def _perpendicular(frame: str) -> float | None:
    rows = re.findall(r"(?m)^[ \t]*NEB:\s+forces:[^\r\n]*", frame)
    if len(rows) != 1:
        return None
    values = re.fullmatch(
        rf"\s*NEB:\s+forces: par spring, perp REAL, dneb\s+({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})\s*",
        rows[0],
    )
    if not values or not all(math.isfinite(float(v)) for v in values.groups()):
        return None
    value = float(values[2])
    return value if value >= 0 else None


ElectronicStop = Literal["failure_reported", "ediff_reported", "unconfirmed"]


def electronic_stop(markers: list[str]) -> ElectronicStop:
    """Describe one electronic iteration, not all cycles in a tail."""
    if any(ElectronicCycleTracker.failure_marker(line) for line in markers):
        return "failure_reported"
    return "ediff_reported" if any("EDIFF is reached" in line for line in markers) else "unconfirmed"


def image_progress(image_id: str, logs: dict[str, str], truncated: bool) -> dict[str, Any]:
    osz = logs.get("OSZICAR", "")
    raw = logs.get("OUTCAR", "")
    out = current_neb_run(raw)
    errors = sorted(set(collect_outcar_error_markers(out + "\n" + osz)))
    footer = None
    electronic = None
    high_water = 0
    later_scf = None
    for line in reversed(osz.splitlines(keepends=True)):
        footer = ionic_footer(line)
        if footer:
            if footer[1] is None or not line.endswith("\n"):
                errors.append("oszicar_last_ionic_step_invalid")
                footer = None
            break
        if prefix := OSZICAR_ELECTRONIC_PREFIX.match(line):
            scf = _SCF_VALUES.match(line, prefix.end())
            if not scf or int(scf[1]) < 1 or not math.isfinite(float(scf[2])) or not line.endswith("\n"):
                if "oszicar_electronic_step_incomplete" not in errors:
                    errors.append("oszicar_electronic_step_incomplete")
                continue
            # Like OUTCAR, a second step 1 without an ionic footer starts a new sequence.
            step = int(scf[1])
            if (later_scf is not None and (later_scf == 1 or step > later_scf)
                    and "oszicar_scf_reset" not in errors):
                errors.append("oszicar_scf_reset")
            later_scf = step
            high_water = max(high_water, later_scf)
            if electronic is None:
                electronic = step
    completed = footer[0] if footer else None
    energy = footer[1] if footer else None
    iterations = list(_ITER.finditer(out))
    last = iterations[-1] if iterations else None
    current = int(last[1]) if last else None
    evidence: dict[str, int | list[int] | None] = {}
    if len(raw) != len(out) and _ITER.search(raw, 0, len(raw) - len(out)):
        errors.append("outcar_iteration_reset")
    if not completed:
        # An appended run can start at DAV:1 again. Do not erase an
        # already observed iteration when deciding on a clean retry.
        seen = iterations if len(raw) == len(out) else _ITER.finditer(raw)
        high_water = max(high_water, max((int(m[2]) for m in seen), default=0))
        evidence["observed_scf_max"] = high_water or None
        if current and current > 1:
            errors.append("outcar_later_ionic_cycle_observed")
    if completed and len(out) != len(raw) and (
        not current or current < completed or (current == completed and "TOTAL-FORCE" not in out)
    ):
        # OUTCAR restarted but OSZICAR still describes the previous allocation.
        errors.append("oszicar_outcar_step_mismatch")
        completed = energy = electronic = None
    if last is not None:
        evidence["outcar_electronic_step"] = int(last[2])
    if electronic is not None:
        evidence["oszicar_electronic_step"] = electronic
        if not truncated and completed is None and not errors:
            completed = 0
        if completed is not None:
            current = completed + 1
            # OUTCAR opens the next iteration before its energy reaches OSZICAR.
            # Do not borrow an iteration from a different ionic step or restart.
            if (not errors and last is not None and int(last[1]) == current
                    and int(last[2]) == electronic + 1):
                electronic = int(last[2])
    elif completed:
        current = completed
    elif last:
        electronic = int(last[2])

    stop = "unconfirmed"
    force = projected = None
    verified = False
    if footer and completed:
        # Do not search a whole run for the last available projection. Bound
        # both force channels to one ionic table and its own energy footer.
        relevant = [m for m in iterations if int(m[1]) == completed]
        if relevant or not iterations:
            begin = relevant[0].start() if relevant else 0
            end = next((m.start() for m in iterations if int(m[1]) > completed), len(out))
            cycle = out[begin:end]
            if relevant:
                # An earlier SCF failure or a newer unfinished step does
                # not belong to the energy in the last OSZICAR footer.
                stop = electronic_stop(out[relevant[-1].start():end].splitlines())
            newer = out[end:].partition("TOTAL-FORCE")[2]
            if "TOTEN" in newer or "FORCES: max atom" in newer:
                errors.append("oszicar_outcar_step_mismatch")
            elif cycle.count("TOTAL-FORCE") == 1:
                frame = cycle.partition("TOTAL-FORCE")[2]
                total, has_sigma, sigma = frame_energy(frame)
                summary = optimizer_summary(frame)
                if _ITER.search(frame):
                    errors.append("outcar_force_cycle_ambiguous")
                elif not iterations and "TOTEN" not in frame:
                    # Legacy compact tails carry only a diagnostic, never a band maximum.
                    force = summary[1] if summary else None
                elif total is None or energy is None or not oszicar_matches(total, energy):
                    errors.append("oszicar_outcar_energy_mismatch")
                    energy = None
                elif has_sigma and (sigma is None or footer[2] is None or not oszicar_matches(sigma, footer[2])):
                    errors.append("oszicar_outcar_sigma0_mismatch")
                    energy = None
                elif relevant:
                    projected = _perpendicular(frame)
                    if summary:
                        force = summary[1]
                        verified = True
    loop = last_electronic_loop_seconds(out[last.end():] if last else out)
    if last:
        evidence["loop_iteration"] = [int(last[1]), int(last[2])] if loop is not None else None
    return dict(image_id=image_id, started=True if current or electronic or footer else None,
                perpendicular_force_ev_per_ang=projected, force_step_aligned=verified,
                ionic_step=current, completed_ionic_steps=completed, electronic_step=electronic,
                energy_ev=energy, electronic_stop=stop, neb_optimizer_max_force_ev_per_ang=force,
                last_loop_seconds=loop, errors=errors, oszicar_truncated=truncated,
                **evidence)


def _ordered(rows: object) -> bool:
    return isinstance(rows, (list, tuple)) and 1 <= len(rows) <= 32 and all(
        isinstance(row, dict) and row.get("image_id") == f"{index:02d}" for index, row in enumerate(rows, 1)
    )


def _comparable(previous, current):
    # Explicit identity or time metadata must agree on BOTH sides.
    for key in ("job_id", "allocation_epoch", "target", "workdir", "task_id", "calculation_id"):
        if (key in previous or key in current) and (not previous.get(key) or previous[key] != current.get(key)):
            return False
    for key in ("snapshot_observed_at", "observed_at", "observed_at_ns", "recorded_at_ns", "observed_at_epoch_seconds"):
        if key in previous or key in current:
            a, b = previous.get(key), current.get(key)
            if key in ("observed_at", "snapshot_observed_at") and isinstance(a, str) and isinstance(b, str):
                try:
                    if datetime.fromisoformat(b) <= datetime.fromisoformat(a):
                        return False
                except (TypeError, ValueError):
                    return False
            elif not all(type(x) in (int, float) and math.isfinite(x) for x in (a, b)) or b <= a:
                return False
    return True


def advancement(previous, current):
    """Compare verified ordered snapshots within one scheduler allocation."""
    before, after = previous.get("images", []), current.get("images", [])
    verified = (_ordered(before) and _ordered(after) and len(before) == len(after)
                and all(b.get("image_sequence_verified") is True
                        and type(b.get("intermediate_count", len(after))) is int
                        and b.get("intermediate_count", len(after)) == len(after) for b in (previous, current))
                and _comparable(previous, current)
                and all(_comparable(a, b) for a, b in zip(before, after, strict=True))
                and all(row[key] == band[key] for band in (previous, current)
                        for row in band["images"] for key in ("job_id", "allocation_epoch", "task_id", "target")
                        if key in row and key in band))
    advanced = []
    quiet = []
    deltas = {}
    if verified:
        for old, row in zip(before, after, strict=True):
            image = row["image_id"]
            step, prior = row.get("completed_ionic_steps"), old.get("completed_ionic_steps")
            scf, prior_scf = row.get("electronic_step"), old.get("electronic_step")
            if (any(type(x) is not int or x < 0 for x in (step, prior))
                    or any(x is not None and (type(x) is not int or x <= 0) for x in (scf, prior_scf))
                    or old.get("errors") or row.get("errors") or step < prior
                    or any(r.get("started", True) is not True for r in (old, row))):
                continue
            if any(r.get("ionic_step") is not None and (
                       type(r["ionic_step"]) is not int
                       or r["ionic_step"] != r["completed_ionic_steps"] + int(e is not None))
                   for r, e in ((old, prior_scf), (row, scf))):
                continue
            if step == prior and scf and prior_scf and scf >= prior_scf:
                deltas[image] = scf - prior_scf
            if step > prior or (scf or 0) > (prior_scf or 0):
                advanced.append(image)
            elif scf == prior_scf and image in (current.get("output_activity") or {}).get("quiet_images", []):
                quiet.append(image)
    result = dict(all_advanced=verified and len(advanced) == len(after), advanced_images=advanced,
                  quiet_without_progress=quiet, stall_confirmed=False)
    if (verified and len(deltas) == len(after) and len({r["completed_ionic_steps"] for r in after}) == 1
            and min(deltas.values()) != max(deltas.values())):
        # Progress counts are not timings. Never compare rates over an ionic boundary.
        result.update(scf_step_deltas=deltas,
                      least_scf_advance_images=[i for i, n in deltas.items() if n == min(deltas.values())],
                      most_scf_advance_images=[i for i, n in deltas.items() if n == max(deltas.values())])
    return result


def _same_iteration(rows: list[dict[str, Any]]) -> bool:
    """Never attach a separately sampled older LOOP to a pending iteration."""
    if len({(r["ionic_step"], r["completed_ionic_steps"], r["electronic_step"]) for r in rows}) != 1:
        return False
    expected = rows[0].get("loop_iteration", [])
    if expected is None or any(row.get("loop_iteration", []) != expected for row in rows):
        return False
    if not expected:
        # Legacy compact tails may expose just the measured LOOP and OSZICAR.
        return True
    return (expected[0] == rows[0]["ionic_step"] and rows[0]["electronic_step"] in (None, expected[1]))


def summarize_band(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = dict(images=rows, intermediate_count=len(rows),
                  started_count=sum(r["started"] is True for r in rows),
                  unknown_images=[r["image_id"] for r in rows if r["started"] is None],
                  abnormal_images=[r["image_id"] for r in rows if r["errors"]])
    for key in ("ionic_step", "electronic_step", "completed_ionic_steps"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key + "_range"] = [min(values), max(values)] if values else None
    if (_ordered(rows) and not result["abnormal_images"] and result["started_count"] == len(rows)
            and _same_iteration(rows)
            and all(r["completed_ionic_steps"] is not None and r["last_loop_seconds"] is not None
                    and math.isfinite(r["last_loop_seconds"]) and r["last_loop_seconds"] > 0 for r in rows)):
        longest = max(r["last_loop_seconds"] for r in rows)
        shortest = min(r["last_loop_seconds"] for r in rows)
        result["fastest_last_loop_images"] = [r["image_id"] for r in rows if r["last_loop_seconds"] == shortest]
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
    aligned = (_ordered(rows) and not result["abnormal_images"] and len(steps) == 1
               and None not in steps and min(steps) > 0)
    if aligned and all(r.get("neb_optimizer_max_force_ev_per_ang") is not None
                       and r.get("optimizer_step_verified", r.get("force_step_aligned")) for r in rows):
        result["max_optimizer_force_ev_per_ang"] = max(r["neb_optimizer_max_force_ev_per_ang"] for r in rows)
    if steps and None not in steps and len(steps) > 1:
        result["lagging_images"] = [r["image_id"] for r in rows if r["completed_ionic_steps"] == min(steps)]
    failures = [r["image_id"] for r in rows if r.get("electronic_stop") == "failure_reported"]
    result["electronic_failure_images"] = failures
    result["electronic_unconfirmed_images"] = [
        r["image_id"] for r in rows if r.get("electronic_stop", "unconfirmed") == "unconfirmed"
    ]
    if aligned and not failures and all(r["energy_ev"] is not None for r in rows):
        peak = max(r["energy_ev"] for r in rows)
        result["highest_internal_images"] = [r["image_id"] for r in rows if r["energy_ev"] == peak]
    return result
