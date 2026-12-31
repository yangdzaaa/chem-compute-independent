"""Read each local NEB image independently and bind recovery to its latest geometry."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any

from chem_compute_core.log_stream import scan_text_log

from chem_compute_vasp.calculation_analysis import _check_relaxation_geometry
from chem_compute_vasp.force_metrics import poscar_mask_text
from chem_compute_vasp.modeling.specialized import replay_observation
from chem_compute_vasp.terminal_energy import local_comparison_records
from chem_compute_vasp.text_output import ElectronicCycleTracker, outcar_collector


def image_sequence(root: Path, images: str | None) -> tuple[dict[int, Path], list[int], list[str]]:
    """Return present, missing and unexpected image directories against the declared path."""
    if images is None or not re.fullmatch(r"[0-9]{1,2}", images) or not 1 <= int(images) <= 32:
        raise ValueError("neb_images_must_be_between_1_and_32")
    expected = range(int(images) + 2)
    found: dict[int, Path] = {}
    unexpected: list[str] = []
    for path in sorted(root.iterdir()):
        if not re.fullmatch(r"[0-9]+", path.name) or not (path.is_symlink() or path.is_dir()):
            continue
        index = int(path.name)
        if path.is_symlink() or index not in expected or index in found or len(path.name) != 2:
            unexpected.append(path.name)
            continue
        found[index] = path
    return found, [index for index in expected if index not in found], unexpected


def compare_recovery_inputs(source: Path, initial: Path, final: Path, declared: dict, count: int | None) -> dict:
    """Check a fresh, same-geometry retry. Do not authorize or stage the candidate."""
    from chem_compute_vasp.calculation_analysis import incar_values

    root = initial.parent.parent
    if (not count or count > 32 or source.is_symlink() or root.is_symlink() or source.resolve() == root.resolve()
            or initial != root / "00/POSCAR" or final != root / f"{count + 1:02d}/POSCAR"):
        raise ValueError("neb_recovery_path_invalid")
    names = ["POSCAR", "KPOINTS", "POTCAR", *(f"{i:02d}/POSCAR" for i in range(count + 2))]

    def read(directory):
        _, missing, extra = image_sequence(directory, str(count))
        if missing or extra:
            raise ValueError("neb_recovery_images_invalid")
        digests = {}
        for name in [*names, "INCAR"]:
            path = directory / name
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError("neb_recovery_file_invalid")
            with path.open("rb") as stream:
                digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        raw = (directory / "INCAR").read_bytes()
        text = raw.decode("utf-8")
        if hashlib.sha256(raw).hexdigest() != digests["INCAR"]:
            raise ValueError("neb_recovery_incar_changed")
        tags = incar_values(text)
        entries = [item.strip() for line in text.splitlines()
                   for item in re.split("[#!]", line, maxsplit=1)[0].split(";") if item.strip()]
        if (len(tags) != len(entries) or tags.get("IMAGES") != str(count)
                or any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) for key in tags)):
            raise ValueError("neb_recovery_incar_invalid")
        return digests, tags

    old, before = read(source)
    new, after = read(root)
    changes = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    blockers = ["neb_recovery_file_changed:" + name for name in names if old[name] != new[name]]
    if new["POSCAR"] != new["00/POSCAR"]:
        blockers.append("neb_initial_root_poscar_mismatch")
    if any(after.get(k) != v for k, v in declared.items()):
        blockers.append("neb_recovery_declared_incar_mismatch")
    for key in changes:
        if key == "LSCALAPACK" and after.get(key, "").upper() in {"F", "FALSE", ".FALSE."}:
            continue
        if key == "NPAR" and re.fullmatch(r"[1-9][0-9]*", after.get(key, "")):
            continue
        blockers.append("neb_recovery_incar_changed:" + key)
    return dict(blockers=blockers, changed_tags=changes, source_sha256=old, candidate_sha256=new,
                unchanged_file_count=sum(old[k] == new[k] for k in names), submission_performed=False)


def image_review_cache(reuse: bool) -> tuple[Path, str] | None:
    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if not reuse or not root:
        return None
    folder = Path(root) / "vasp-neb-image-observations"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        return None
    return None if folder.is_symlink() else (folder, "neb-image-review.v6")


def review_image(directory: Path, *, cache: tuple[Path, str] | None) -> dict[str, Any]:
    """Report measured termination, last-frame identity and individually reusable files."""
    required = ("POSCAR", "OUTCAR")
    try:
        def snapshot():
            result = {}
            for name in (*required, "CONTCAR", "OSZICAR", "vasprun.xml"):
                try:
                    observed = (directory / name).lstat()
                except FileNotFoundError:
                    if name in required:
                        raise ValueError("missing_or_invalid:" + name) from None
                    continue
                if not stat.S_ISREG(observed.st_mode):
                    raise ValueError("missing_or_invalid:" + name)
                result[name] = (observed.st_dev, observed.st_ino, observed.st_size,
                                observed.st_mtime_ns, observed.st_ctime_ns)
            return result

        before = snapshot()
        # Local file identity invalidates on in-place writes, replacement and
        # restored mtime. The cold scan still records a content hash.
        key = [str(directory.resolve(strict=True)), before]
        result, reused = replay_observation(
            directory, key, cache, {name: stamp[1:] for name, stamp in before.items()},
            lambda: _measure_image(directory, has_contcar="CONTCAR" in before))
        if snapshot() != before:
            raise ValueError("image_artifacts_changed_during_read")
        return {**result, "reused": reused, "outcar_bytes_read": 0 if reused else result["outcar_size_bytes"]}
    except (OSError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        return {"status": "needs_attention", "blockers": [str(exc) or "image_evidence_unreadable"]}


def _measure_image(directory: Path, *, has_contcar: bool) -> dict[str, Any]:
    # Stream only the last force frame and the event order for the most recent ionic step.
    poscar = directory / "POSCAR"
    consume_outcar, take_summary = outcar_collector(
        poscar, capture_relaxation_step=True, project_lattice_forces=True, history_limit=1,
    )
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
    if not source["source_unchanged"] or source["truncated"]:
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
    if summary.get("force_mask_warning"):
        blockers.append(summary["force_mask_warning"])
    if not step.get("ionic_accuracy_reached") or not summary["ionic_stop"]["final_accuracy"]:
        blockers.append("ionic_accuracy_unverified")
    energy, _ = local_comparison_records(
        directory, summary, stage="neb", expected_step=step.get("ionic_iteration") or 0,
    )
    blockers.extend(energy["blockers"])
    verified_contcar = None
    if not has_contcar:
        blockers.append("missing_or_invalid:CONTCAR")
    elif "final_ionic_force_frame_unavailable" not in blockers:
        initial = poscar.read_text(encoding="utf-8")
        final = (directory / "CONTCAR").read_bytes()
        geometry = _check_image_geometry(initial, final.decode("utf-8"), dict(step))
        blockers.extend(geometry)
        if not geometry:
            verified_contcar = hashlib.sha256(final).hexdigest()
    return {
        "status": "needs_attention" if blockers else "ok", "blockers": blockers,
        "outcar_sha256": source["source_sha256"], "final_ionic_step": step.get("ionic_iteration"),
        "oszicar_sha256": energy["oszicar_sha256"], "terminal_energy_review": energy,
        "final_toten_ev": summary["total_energy_ev"] if cycle_start < last_toten else None,
        "max_force_ev_per_ang": summary["max_force_ev_per_ang"] if step.get("force_table_is_final") else None,
        "active_max_force_ev_per_ang": summary["active_max_force_ev_per_ang"]
        if step.get("force_table_is_final") else None,
        "verified_contcar_sha256": verified_contcar,
        "outcar_size_bytes": source["consumed_bytes"],
        "effective_settings": settings,
    }


def _check_image_geometry(initial: str, final: str, step: dict[str, Any]) -> list[str]:
    from io import StringIO

    import numpy as np
    from ase.io.vasp import read_vasp

    start, end = (read_vasp(StringIO(text)) for text in (initial, final))
    mask = poscar_mask_text(initial, project_lattice=True)
    if (not np.array_equal(start.numbers, end.numbers)
            or not np.allclose(start.cell, end.cell, atol=2e-5, rtol=0)
            or mask != poscar_mask_text(final, project_lattice=True)):
        return ["image_contcar_cell_species_or_constraints_mismatch"]
    active = np.asarray(mask, dtype=bool)
    fixed_change = (end.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False))[~active]
    if np.any(abs(fixed_change - np.rint(fixed_change)) > 2e-6):
        return ["image_contcar_fixed_coordinates_changed"]
    return _check_relaxation_geometry(step, initial, final, allow_cell_change=False)


def read_imaginary_mode(path: Path, atom_count: int, *, expected_sha256: str) -> Any:
    """Read one complete Cartesian eigenvector from the authenticated frequency output."""
    import numpy as np

    rows: list[list[float]] = []
    found = needs_header = False

    def consume(chunk: str) -> None:
        nonlocal found, needs_header
        for line in chunk.splitlines():
            if re.search(r"\bf/i\s*=", line):
                if found:
                    raise ValueError("multiple_imaginary_mode_vectors")
                found = needs_header = True
            elif needs_header:
                if line.split()[-3:] != ["dx", "dy", "dz"]:
                    raise ValueError("mode_vector_header_missing")
                needs_header = False
            elif found and len(rows) < atom_count:
                fields = line.split()
                if len(fields) != 6:
                    raise ValueError("mode_vector_incomplete")
                rows.append([float(field) for field in fields])

    source = scan_text_log(path, consume)
    if not source["source_unchanged"] or source["truncated"] or source["source_sha256"] != expected_sha256:
        raise ValueError("frequency_file_changed_or_truncated")
    if len(rows) != atom_count or not np.isfinite(rows).all():
        raise ValueError("mode_vector_incomplete")
    return np.asarray(rows, dtype=float)


def assert_periodic_atom_mapping(previous, current, cell, species) -> None:
    """Reject a path segment whose same-element permutation has shorter displacement."""
    import numpy as np
    from ase.geometry import get_distances
    from scipy.optimize import linear_sum_assignment

    for element in np.unique(species):
        group = species == element
        if group.sum() < 2:
            continue
        _, distances = get_distances(previous[group], current[group], cell=cell, pbc=True)
        indexed = distances.diagonal()
        if np.any(indexed > distances.min(axis=1) + 1e-6):
            best = distances[linear_sum_assignment(distances)].sum()
            if best + 1e-6 < indexed.sum():
                raise ValueError("ambiguous_atom_mapping")
