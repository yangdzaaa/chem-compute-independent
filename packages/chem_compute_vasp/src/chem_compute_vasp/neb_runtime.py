"""Checks for one clean NEB runtime retry, never an electronic or ionic restart."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from statistics import median

from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.live_log import OSZICAR_ELECTRONIC_PREFIX
from chem_compute_vasp.modeling import NebCandidatePath, review_neb_candidate_path
from chem_compute_vasp.neb_band_reader import (
    _ITER,
    _frames,
    ionic_footer,
    ionic_history,
    outcar_run,
)
from chem_compute_vasp.walltime_monitor import parse_outcar_loop_seconds


def retry_inputs(directory: Path, record: dict, strategy: str):
    if strategy not in {"stack", "combined", "disable_scalapack"}:
        raise ValueError("invalid_neb_retry_strategy")
    context = record["context"]
    path = NebCandidatePath.model_validate(context["neb_path"])
    reviewed = review_neb_candidate_path(path)
    if reviewed["status"] != "ok" or not 1 <= path.intermediate_image_count <= 32:
        raise ValueError("neb_path_invalid")
    identity = record["input_identity"]
    images = {row["image_id"] + "/POSCAR": row["poscar_content"].encode() for row in reviewed["images"]}
    expected = {"INCAR", "KPOINTS", "POTCAR", "POSCAR", *images}
    if set(identity) != expected or not re.fullmatch("[0-9a-f]{64}", identity["POTCAR"]["sha256"]):
        raise ValueError("neb_parent_identity_incomplete")
    if {p.name for p in directory.iterdir() if p.name.isdigit()} != {n.split("/")[0] for n in images}:
        raise ValueError("neb_parent_images_changed")
    contents = {}
    for name in sorted(expected - {"POTCAR"}):
        src = directory / name
        if (src.is_symlink() or src.parent.is_symlink() or not src.is_file()
                or not 0 < src.stat().st_size <= 16 * 1024 * 1024):
            raise ValueError("neb_parent_file_invalid")
        raw = src.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != identity[name]["sha256"] or raw != images.get(name, raw)
                or identity[name].get("bytes", len(raw)) != len(raw)):
            raise ValueError("neb_parent_input_changed")
        contents[name] = raw
    original = contents["INCAR"].decode()
    tags = incar_values(original)
    entries = [item for line in original.splitlines()
               for item in re.split(r"[#!]", line, maxsplit=1)[0].split(";") if item.strip()]
    if (tags.get("IMAGES") != str(path.intermediate_image_count) or len(tags) != len(entries)
            or contents["POSCAR"] != contents["00/POSCAR"]
            or any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) for key in tags)):
        raise ValueError("neb_parent_incar_or_root_invalid")
    if tags.get("ISTART", "0") != "0" or tags.get("ICHARG", "2") != "2":
        raise ValueError("clean_start_required")
    if strategy in {"disable_scalapack", "combined"} and tags.get("LSCALAPACK", "").upper() not in {
        "F", "FALSE", ".FALSE."
    }:
        if "LSCALAPACK" in tags:
            updated, n = re.subn(r"(?im)^([ \t]*LSCALAPACK[ \t]*=[ \t]*)(?:\.TRUE\.|TRUE|T)(?=[ \t]*(?:[!#]|$))",
                                 r"\g<1>.FALSE.", original)
            if n != 1:
                raise ValueError("scalapack_edit_ambiguous")
        else:
            updated = original + "\nLSCALAPACK = .FALSE.\n"
        if incar_values(updated) != {**tags, "LSCALAPACK": ".FALSE."}:
            raise ValueError("neb_retry_difference_not_allowed")
        contents["INCAR"] = updated.encode()
    changes = {}
    if original.encode() != contents["INCAR"]:
        changes["LSCALAPACK"] = ".FALSE."
    if strategy in {"stack", "combined"} and context.get("stack_limit") != "unlimited":
        changes["stack_limit"] = "unlimited"
    return contents, changes, path.intermediate_image_count


def launch_comparison(current, prior):
    return {key: {"current": current[key], "previous": prior[key]}
            for key in sorted(current.keys() & prior.keys()) if current[key] != prior[key]}


def job_log_progress(text: str, *, truncated: bool) -> dict[str, object]:
    """A job log can veto an early retry but cannot identify which image advanced."""
    starts = list(re.finditer(r"(?im)^[ \t]*vasp\.\d", text))
    counts = re.findall(OSZICAR_ELECTRONIC_PREFIX.pattern + r"[ \t]*(\d{1,9})\b", text, re.I | re.M)
    # A new cycle can restart at DAV:1. Even a damaged F footer conflicts
    # with a zero-step assumption; do not assign it to any particular image.
    ionic_seen = any(ionic_footer(line) is not None for line in text.splitlines())
    state = "unknown"
    if len(starts) == 1 and not truncated:
        # Input fingerprints and shared-library listings only express configuration.
        reports = re.findall(
            r"(?im)^[ \t]*scalapack[ \t]+(?:will[ \t]+(not[ \t]+)?be[ \t]+used"
            r"|is[ \t]+switched[ \t]+(off|on))[ \t]*[.]?[ \t]*\r?\n",
            text[starts[0].start():],
        )
        if len(reports) == 1:
            negative, switch = reports[0]
            state = "disabled" if negative or switch.lower() == "off" else "enabled"
    return dict(scalapack_log=state, job_log_truncated=truncated, multiple_launches=len(starts) > 1,
                job_log_scf_max=max(map(int, counts), default=None), job_log_ionic_footer_seen=ionic_seen)


def closed_image_timings(out: str, osz: str) -> list[float]:
    """For historical layout advice require a complete, single closed run, starting at step one."""
    state, run = outcar_run(out)
    if state != "closed" or not osz.endswith("\n"):
        raise ValueError("neb_timing_not_closed")
    history = ionic_history(osz, 4096, reject_restarts=True)
    summaries = re.findall(r"(?m)^[ \t]*\d+\s+F\s*=", osz)
    iterations = list(_ITER.finditer(out))
    if (not history or len(history) != len(summaries) or next(iter(history)) != 1
            or not iterations or int(iterations[-1][1]) != len(history)
            or not re.match(rf"\s*{len(history)}\s+F\s*=", osz.rstrip().splitlines()[-1])):
        raise ValueError("neb_timing_steps_invalid")
    timings: dict[str, str] = {}
    if not list(_frames(out, history, timings=timings, current_run=run)) or len(timings) != len(history):
        raise ValueError("neb_timing_steps_unmatched")
    values = []
    for step in history:
        sample = parse_outcar_loop_seconds(timings[str(step)])
        if not sample or sample[0] != "LOOP+":
            raise ValueError("neb_timing_invalid")
        values.append(sample[1])
    return values


def measured_layout(history, count, budget):
    """Compare only matching method and structure, under the current rank ceiling."""
    samples = {}
    for item in history:
        n = item.get("ntasks")
        seconds = item.get("seconds_per_ionic_step")
        if (item.get("same_inputs") is True and type(n) is int and n > 0 and n <= budget
                and n % count == 0 and type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0):
            samples.setdefault(n, []).append(seconds)
    if not samples:
        return {"status": "no_comparable_timing", "images": count, "rank_multiple": count}
    best = min(samples, key=lambda n: (median(samples[n]), n))
    return {"status": "observed_only", "ntasks": best, "ranks_per_image": best // count,
            "images": count, "median_seconds_per_ionic_step": median(samples[best]),
            "samples": len(samples[best]), "applied": False}
