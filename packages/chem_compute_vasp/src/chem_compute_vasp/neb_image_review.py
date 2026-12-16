"""Read each local NEB image independently and bind recovery to its latest geometry."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from chem_compute_core.log_stream import scan_text_log

from chem_compute_vasp.calculation_analysis import _check_relaxation_geometry
from chem_compute_vasp.force_metrics import poscar_mask_text
from chem_compute_vasp.modeling.specialized import replay_observation
from chem_compute_vasp.text_output import ElectronicCycleTracker, outcar_collector


def image_sequence(root: Path, images: str | None) -> tuple[dict[int, Path], list[int], list[str]]:
    """Return present, missing and unexpected image directories against the declared path."""
    if images is None or not re.fullmatch(r"[0-9]{1,2}", images) or not 1 <= int(images) <= 30:
        raise ValueError("neb_images_must_be_between_1_and_30")
    expected = range(int(images) + 2)
    found: dict[int, Path] = {}
    unexpected: list[str] = []
    for path in sorted(root.iterdir()):
        if not re.fullmatch(r"[0-9]{1,3}", path.name) or not (path.is_dir() or path.is_symlink()):
            continue
        index = int(path.name)
        if path.is_symlink() or index not in expected or index in found or len(path.name) != 2:
            unexpected.append(path.name)
            continue
        found[index] = path
    return found, [index for index in expected if index not in found], unexpected


def image_review_cache(reuse: bool) -> tuple[Path, str] | None:
    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not reuse or not root:
        return None
    folder = Path(root) / "vasp-neb-image-observations"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        return None
    return None if folder.is_symlink() else (folder, "neb-image-review.v2")


def review_image(directory: Path, *, cache: tuple[Path, str] | None) -> dict[str, Any]:
    """Report measured termination, last-frame identity and individually reusable files."""
    required = ("POSCAR", "OUTCAR")
    for name in (*required, "CONTCAR"):
        path = directory / name
        if path.is_symlink() or (name in required and not path.is_file()):
            return {"status": "needs_attention", "blockers": ["missing_or_invalid:" + name]}
    try:
        stamps = {}
        hashes = {}
        for name in (*required, "CONTCAR"):
            path = directory / name
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                stamps[name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if name != "OUTCAR" or cache is not None:
                    hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        result, reused = replay_observation(
            directory, hashes, cache, stamps, lambda: _measure_image(directory, hashes))
        if "CONTCAR" not in stamps and (directory / "CONTCAR").exists():
            raise ValueError("image_artifacts_changed_during_read")
        return {**result, "reused": reused}
    except (OSError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        return {"status": "needs_attention", "blockers": [str(exc) or "image_evidence_unreadable"]}


def _measure_image(directory: Path, hashes: dict[str, str]) -> dict[str, Any]:
    # Stream only the last force frame and the event order for the most recent ionic step.
    poscar = directory / "POSCAR"
    consume_outcar, take_summary = outcar_collector(poscar, capture_relaxation_step=True, history_limit=1)
    line_number = cycle_start = last_toten = terminal = 0
    settings = {}

    def consume(text: str) -> None:
        nonlocal line_number, cycle_start, last_toten, terminal
        consume_outcar(text)
        for line in text.splitlines():
            line_number += 1
            run_header = re.match(r"^\s*vasp\.\d", line)
            if run_header:
                settings.clear()
            if run_header or (
                (step := ElectronicCycleTracker.ITERATION.search(line)) and int(step[2]) == 1
            ):
                cycle_start = line_number
            settings.update(re.findall(
                r"\b(IMAGES|ISIF|IBRION|SPRING|LCLIMB|ENCUT|NELECT)\s*=\s*([^\s;]+)", line
            ))
            if re.search(r"free\s+energy\s+TOTEN\s*=", line, re.I):
                last_toten = line_number
            if re.search(r"general timing and accounting informations|voluntary context switches", line, re.I):
                terminal = line_number

    source = scan_text_log(directory / "OUTCAR", consume)
    if (not source["source_unchanged"] or source["truncated"]
            or hashes.get("OUTCAR", source["source_sha256"]) != source["source_sha256"]):
        raise ValueError("outcar_source_changed_or_truncated")
    summary = take_summary()
    step = summary["final_ionic_step"]
    blockers = []
    if summary["run_header_count"] > 1:
        blockers.append("outcar_contains_multiple_run_headers")
    if summary["error_markers"] or not summary["electronic_cycles"]["all_cycles_converged"]:
        blockers.append("electronic_convergence_unverified")
    if not cycle_start < last_toten < terminal or summary["total_energy_ev"] is None:
        blockers.append("final_ionic_energy_or_termination_unverified")
    if not step.get("force_table_complete") or not step.get("force_table_is_final"):
        blockers.append("final_ionic_force_frame_unavailable")
    if not step.get("ionic_accuracy_reached") or not summary["ionic_stop"]["final_accuracy"]:
        blockers.append("ionic_accuracy_unverified")
    geometry_verified = False
    if "CONTCAR" not in hashes:
        blockers.append("missing_or_invalid:CONTCAR")
    elif "final_ionic_force_frame_unavailable" not in blockers:
        initial = poscar.read_text(encoding="utf-8")
        final = (directory / "CONTCAR").read_text(encoding="utf-8")
        geometry = _check_image_geometry(initial, final, dict(step))
        blockers.extend(geometry)
        geometry_verified = not geometry
    return {
        "status": "needs_attention" if blockers else "ok", "blockers": blockers,
        "outcar_sha256": source["source_sha256"], "final_ionic_step": step.get("ionic_iteration"),
        "final_toten_ev": summary["total_energy_ev"] if cycle_start < last_toten else None,
        "max_force_ev_per_ang": summary["max_force_ev_per_ang"] if step.get("force_table_is_final") else None,
        "verified_contcar_sha256": hashes.get("CONTCAR") if geometry_verified else None,
        "effective_settings": settings,
    }


def _check_image_geometry(initial: str, final: str, step: dict[str, Any]) -> list[str]:
    from io import StringIO

    import numpy as np
    from ase.io.vasp import read_vasp

    start, end = (read_vasp(StringIO(text)) for text in (initial, final))
    if (not np.array_equal(start.numbers, end.numbers)
            or not np.allclose(start.cell, end.cell, atol=2e-5, rtol=0)
            or poscar_mask_text(initial) != poscar_mask_text(final)):
        return ["image_contcar_cell_species_or_constraints_mismatch"]
    active = np.asarray(poscar_mask_text(initial), dtype=bool)
    fixed_change = (end.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False))[~active]
    if np.any(abs(fixed_change - np.rint(fixed_change)) > 2e-6):
        return ["image_contcar_fixed_coordinates_changed"]
    return _check_relaxation_geometry(step, initial, final, allow_cell_change=False)
