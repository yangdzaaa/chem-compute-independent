"""Read sampled NEB energies, without inferring optimizer convergence or a saddle."""

from __future__ import annotations

import math
import re
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

from chem_compute_vasp.neb_band_reader import image_declaration


def parse_neb_dat(path: Path) -> list[dict[str, Any]]:
    """Accept x,E pairs or VTST nebbarrier.pl's image,x,E,F[,label] records."""
    points: list[dict[str, Any]] = []
    width = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if width is None:
                width = len(fields)
            if width not in (2, 4, 5) or len(fields) != width:
                raise ValueError("neb_profile_columns_invalid")
            try:
                values = [float(f.replace("D", "E").replace("d", "e")) for f in fields]
            except ValueError:
                raise ValueError("neb_profile_value_invalid") from None
            if not all(map(math.isfinite, values)):
                raise ValueError("neb_profile_value_invalid")
            point: dict[str, Any] = {"raw": line.strip()}
            if width == 2:
                distance, energy = values
            else:
                if values[0] != len(points):
                    raise ValueError("neb_profile_image_sequence_invalid")
                distance, energy = values[1:3]
                point.update(image_index=len(points), tangent_force_ev_per_ang=values[3])
            point.update(reaction_coordinate=distance, energy=energy)
            points.append(point)
    return points


def sampled_neb_profile(workdir: Path, *, require_incar: bool) -> tuple[list[Path], dict[str, Any]]:
    """Bind profile rows to ordered images when present, and enforce the declared path size."""
    numeric = [p for p in workdir.iterdir() if re.fullmatch(r"[0-9]+", p.name)
               and (p.is_symlink() or p.is_dir())]
    dirs = sorted((p for p in numeric if len(p.name) >= 2 and not p.is_symlink()), key=lambda p: int(p.name))
    path = workdir / "neb.dat"
    if not path.is_file():
        path = workdir / "NEB.dat"
    blockers: list[str] = []
    if len(dirs) != len(numeric):
        blockers.append("neb_image_sequence_invalid")
    try:
        points = parse_neb_dat(path) if path.is_file() else []
    except ValueError as exc:
        blockers.append(str(exc))
        points = []
    except OSError:
        blockers.append("neb_profile_unreadable")
        points = []
    if dirs or require_incar:
        if len(dirs) < 3:
            blockers.append("neb_image_set_incomplete")
        if any(int(p.name) != i for i, p in enumerate(dirs)):
            blockers.append("neb_image_sequence_incomplete")
    incar = workdir / "INCAR"
    try:
        # Standalone sampled profiles can legitimately exceed the live monitor limit.
        images = image_declaration(incar.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        blockers.append("neb_images_invalid")
        images = None
    except FileNotFoundError:
        images = None
    except OSError:
        blockers.append("neb_incar_unreadable")
        images = None
    if (require_incar or images is not None) and (
        not images or not re.fullmatch(r"\d{1,6}", images)
        or int(images) < 1
        or int(images) + 2 != (len(dirs) if dirs or require_incar else len(points))
    ):
        blockers.append("neb_image_count_mismatch")
    if len(points) < 3 or (dirs and len(points) != len(dirs)):
        blockers.append("neb_energy_profile_incomplete")
    elif points[0]["reaction_coordinate"] != 0.0 or any(
        right["reaction_coordinate"] <= left["reaction_coordinate"]
        for left, right in pairwise(points)
    ):
        blockers.append("neb_reaction_coordinate_invalid")
    forward = reverse = None
    if not blockers:
        peak = max(p["energy"] for p in points)
        forward = peak - points[0]["energy"]
        reverse = peak - points[-1]["energy"]
        if not math.isfinite(forward) or not math.isfinite(reverse):
            blockers.append("neb_profile_value_invalid")
            forward = reverse = None
    indexed = bool(points and "image_index" in points[0])
    quality = {"status": "incomplete", "scientific_qualification_passed": False}
    if not blockers:
        maxima = [i for i, point in enumerate(points) if point["energy"] == peak]
        spacing = [b["reaction_coordinate"] - a["reaction_coordinate"] for a, b in pairwise(points)]
        typical = median(spacing)
        energies = [p["energy"] for p in points]
        minima = [i for i in range(1, len(points) - 1) if energies[i-1] > energies[i] < energies[i+1]]
        local_peaks = [i for i in range(1, len(points) - 1) if energies[i-1] < energies[i] > energies[i+1]]
        relative = [v - energies[0] for v in energies]
        if not all(map(math.isfinite, relative)):
            blockers.append("neb_profile_value_invalid")
            forward = reverse = None
            relative = []
        quality.update(
            status="sampled_only", highest_image_indices=maxima,
            internal_minima=minima, internal_maxima=local_peaks,
            possible_multistep=bool(minima and len(local_peaks) >= 2),
            spacing_outlier_after=[i for i, gap in enumerate(spacing)
                                   if gap > 2 * typical or gap < 0.5 * typical],
            spacing_ratio=max(spacing) / min(spacing) if math.isfinite(max(spacing) / min(spacing)) else None,
            transition_candidate_index=maxima[0] if len(maxima) == 1 and maxima[0] in local_peaks else None,
            endpoint_at_maximum=0 in maxima or len(points) - 1 in maxima,
            adjacent_spacing=spacing, spacing_unit="angstrom" if indexed else None,
            largest_gap_after_index=spacing.index(max(spacing)),
        )
    return dirs, {
        "path_quality": quality,
        "relative_energies_ev": relative if not blockers else None,
        "reaction_energy_ev": relative[-1] if not blockers else None,
        "neb_dat": {
            "path": str(path),
            "exists": path.is_file(),
            "points": points,
            "format": ("vtst_indexed" if indexed else "coordinate_energy") if points else None,
            "coordinate_unit": "angstrom" if indexed else None,
        },
        "barrier": forward,
        "reverse_barrier": reverse,
        "barrier_unit": "eV",
        "barrier_source": "sampled_neb_dat",
        "parser_blockers": blockers,
    }
