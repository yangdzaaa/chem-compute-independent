"""Checks for one clean NEB runtime retry, never an electronic or ionic restart."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from statistics import median

from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.modeling import NebCandidatePath, review_neb_candidate_path


def retry_inputs(directory: Path, record: dict, strategy: str):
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
    contents = {}
    for name in sorted(expected - {"POTCAR"}):
        src = directory / name
        if (src.is_symlink() or src.parent.is_symlink() or not src.is_file()
                or not 0 < src.stat().st_size <= 16 * 1024 * 1024):
            raise ValueError("neb_parent_file_invalid")
        raw = src.read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity[name]["sha256"] or raw != images.get(name, raw):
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
    if strategy in {"disable_scalapack", "combined"} and tags.get("LSCALAPACK", "").upper() not in {"F", ".FALSE."}:
        if "LSCALAPACK" in tags:
            updated, n = re.subn(r"(?im)^([ \t]*LSCALAPACK[ \t]*=[ \t]*)(?:\.TRUE\.|T)(?=[ \t]*(?:[!#]|$))",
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


def measured_layout(history, count, budget):
    """Compare only matching method and structure, under the current rank ceiling."""
    samples = {}
    for item in history:
        n = item.get("ntasks")
        seconds = item.get("seconds_per_ionic_step")
        if (item.get("same_inputs") and type(n) is int and n > 0 and n <= budget
                and n % count == 0 and seconds and seconds > 0):
            samples.setdefault(n, []).append(seconds)
    if not samples:
        return {"status": "no_comparable_timing", "images": count, "rank_multiple": count}
    best = min(samples, key=lambda n: (median(samples[n]), n))
    return {"status": "observed_only", "ntasks": best, "ranks_per_image": best // count,
            "images": count, "median_seconds_per_ionic_step": median(samples[best]),
            "samples": len(samples[best]), "applied": False}
