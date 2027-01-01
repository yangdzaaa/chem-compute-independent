from __future__ import annotations

import math
import re
from decimal import Decimal
from pathlib import Path

from chem_mcp_shared import JsonDict, ToolSpec, object_schema


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            "spectroscopy_profile",
            "Return spectroscopy parser/broadening boundaries.",
            object_schema({}),
            spectroscopy_profile,
        ),
        ToolSpec(
            "spectroscopy_parse_gaussian_freq",
            "Preview frequencies and optional IR intensities in the last Gaussian segment only. "
            "For Opt/Freq attribution use visualization_molecular_analysis import then ir; "
            "inspect source.optimization_link before assigning peaks to a parent geometry.",
            io_schema(),
            spectroscopy_parse_gaussian_freq,
        ),
        ToolSpec(
            "spectroscopy_broaden_ir",
            "Generate Gaussian-broadened IR data on x_min + i*step through x_max inclusive "
            "when aligned. Peak intensities are heights, not integrated areas. "
            "Omitting intensity uses height 1 for a position preview, not predicted IR strength. "
            "Check warnings for peak centers outside the sampled grid. Optional stretch_comparison "
            "screens an isotope shift (氘代伸缩峰): left/right each provide elements, positions_angstrom, "
            "masses_u; right.peaks vs top-level peaks each include every raw vibrational frequency "
            "(cm^-1) and displacement (Cartesian Nx3). Supply bond [i,j] on left and atom_map "
            "(left to right permutation), zero based. Same geometry only.",
            object_schema(
                {
                    "peaks": {"type": "array", "items": {"type": "object"}},
                    "stretch_comparison": {"type": "object"},
                    "fwhm": {"type": "number"},
                    "x_min": {"type": "number"},
                    "x_max": {"type": "number"},
                    "step": {"type": "number"},
                }
            ),
            spectroscopy_broaden_ir,
        ),
        ToolSpec(
            "spectroscopy_export_xy",
            "Write finite spectroscopy XY pairs to CSV without truncating extra columns.",
            object_schema(
                {
                    "xy": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number"},
                        },
                    },
                    "output_path": {"type": "string"},
                },
                required=["xy", "output_path"],
            ),
            spectroscopy_export_xy,
        ),
        ToolSpec(
            "spectroscopy_compare_experiment",
            "Compare each experiment to its nearest computed peak in the same units. Zero tolerance requires an exact match.",
            object_schema(
                {
                    "computed_peaks": {"type": "array", "items": {"type": "object"}},
                    "experimental_peaks": {"type": "array", "items": {"type": "number"}},
                    "tolerance": {"type": "number", "minimum": 0, "default": 25.0},
                }
            ),
            spectroscopy_compare_experiment,
        ),
    ]


def io_schema() -> JsonDict:
    return object_schema({"path": {"type": "string"}, "text": {"type": "string"}})


def spectroscopy_profile(_arguments: JsonDict) -> JsonDict:
    return boundary(
        {"tools": [tool.name for tool in tools()]}, status="ok", side_effect_level="P0_readonly"
    )


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value.replace("D", "E").replace("d", "e") if isinstance(value, str) else value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def spectroscopy_parse_gaussian_freq(arguments: JsonDict) -> JsonDict:
    text = str(arguments.get("text") or "")
    if arguments.get("path"):
        path = Path(str(arguments["path"])).resolve()
        text = path.read_text(encoding="utf-8", errors="replace")
    from chem_compute_gaussian.log_segments import GaussianLogBoundary

    scope = GaussianLogBoundary()
    peaks = []
    current = []
    for line in text.splitlines():
        if scope.consume_line(line):
            peaks, current = [], []
        if scope.terminated:
            current = []
            continue
        if match := re.match(r"\s*Frequencies\s+-{2,}\s+(.*)", line):
            values = match.group(1).split()
            current = [{"frequency": _number(item), "intensity": None} for item in values]
            peaks.extend(current)
        if current and (match := re.match(r"\s*IR Inten\s+-{2,}\s+(.*)", line)):
            values = match.group(1).split()
            for peak, intensity in zip(current, values, strict=False):
                peak["intensity"] = _number(intensity)
            current = []
    return boundary(
        {"peaks": peaks, "peak_count": len(peaks),
         "segment_index": scope.segment_count - 1, "segment_count": scope.segment_count,
         "warnings": ["last_segment_only_no_optimization_assignment"] if scope.segment_count > 1 else []},
        status="ok", side_effect_level="P0_readonly",
    )


def _stretch_review(left_peaks, spec):
    """Screen isolated bond stretches, never pair by frequency or by sorted index."""
    import numpy as np
    from ase.build.rotate import rotation_matrix_from_points
    from ase.data import atomic_numbers

    def array(values, shape):
        a = np.asarray(values)
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("invalid_mode_data")
        return a.astype(float)

    left, right = spec["left"], spec["right"]
    elements, mapping = left["elements"], spec["atom_map"]
    if not isinstance(elements, list) or not isinstance(right["elements"], list):
        raise ValueError("element_lists_required")
    n = len(elements)
    if (not 2 <= n <= 256 or len(right["elements"]) != n
            or any(type(i) is not int for i in mapping) or sorted(mapping) != list(range(n))
            or any(not atomic_numbers.get(s) or right["elements"][mapping[i]] != s
                   for i, s in enumerate(elements))):
        raise ValueError("element_preserving_left_to_right_permutation_required")
    i, j = spec["bond"]
    if i == j or any(type(k) is not int or not 0 <= k < n for k in (i, j)):
        raise ValueError("two_distinct_left_atom_indices_required")
    xyz = array(left["positions_angstrom"], (n, 3))
    ref = xyz - xyz.mean(axis=0)
    axis = xyz[j] - xyz[i]
    length = np.linalg.norm(axis)
    if length < 1e-6:
        raise ValueError("undefined_bond_direction")
    axis /= length
    count = 3 * n - (5 if np.linalg.matrix_rank(ref, tol=1e-6) == 1 else 6)
    modes, picks, masses = [], [], []
    for data, peaks, order in ((left, left_peaks, list(range(n))), (right, right["peaks"], mapping)):
        if len(peaks) != count:
            raise ValueError("complete_vibrational_mode_set_required")
        pos = array(data["positions_angstrom"], (n, 3))[order]
        pos -= pos.mean(axis=0)
        rotation = rotation_matrix_from_points(pos.T, ref.T).T
        if np.linalg.norm(pos @ rotation - ref, axis=1).max() > 1e-3:
            raise ValueError("mapped_geometry_mismatch")
        mass = array(data["masses_u"], (n,))[order]
        if not (mass > 0).all():
            raise ValueError("positive_masses_required")
        masses.append(mass)
        freq = array([p["frequency"] for p in peaks], (count,))
        if min(freq) <= 0:
            raise ValueError("positive_raw_frequencies_required")
        q = array([p["displacement"] for p in peaks], (count, n, 3))[:, order] @ rotation
        # PySCF harmonic_analysis norm_mode is Cartesian (includes M**-1/2).
        # Normalize in the mass metric before projecting onto the bond derivative.
        norms = np.sqrt(np.einsum("mai,a,mai->m", q, mass, q))
        if not (norms > 0).all():
            raise ValueError("nonzero_cartesian_displacements_required")
        score = abs((q[:, j] - q[:, i]) @ axis) / (norms * np.sqrt(1/mass[i] + 1/mass[j]))
        k = int(score.argmax())
        runner = np.delete(score, k).max(initial=0)
        if (not np.isfinite(score).all() or score[k] < .85 or runner > .5
                or (abs(freq - freq[k]) < 1e-3).sum() != 1):
            raise ValueError("mixed_or_degenerate_stretch")
        modes.append(q[k].ravel() / np.linalg.norm(q[k]))
        picks.append(dict(index=k, frequency_cm1=float(freq[k]), projection=float(score[k]),
                          runner_up=float(runner), bond=[order[i], order[j]]))
    overlap = float(abs(modes[0] @ modes[1]))
    if not .85 <= overlap <= 1.000001:
        raise ValueError("insufficient_cartesian_mode_overlap")
    changes = [dict(left_index=k, right_index=mapping[k], element=elements[k],
                    left_u=float(masses[0][k]), right_u=float(masses[1][k]))
               for k in range(n) if abs(masses[0][k] - masses[1][k]) > 1e-5]
    if not any(change["left_index"] in (i, j) for change in changes):
        raise ValueError("no_mass_change_on_mapped_bond")
    return dict(status="candidate", left=picks[0], right=picks[1], mass_changes=changes,
                absolute_cartesian_overlap=overlap,
                delta_frequency_cm1=picks[1]["frequency_cm1"] - picks[0]["frequency_cm1"],
                screening="isolated_stretch_v1: projection and overlap >=0.85, runner-up <=0.5",
                limitation="Supplied modes only; verify model, isotope attribution and IR activity separately.")


def spectroscopy_broaden_ir(arguments: JsonDict) -> JsonDict:
    peaks = [dict(peak) for peak in arguments.get("peaks") or []]
    fwhm = float(arguments.get("fwhm", 20.0))
    sigma = fwhm / 2.35482
    x_min = float(arguments.get("x_min", 0.0))
    x_max = float(arguments.get("x_max", 4000.0))
    step = float(arguments.get("step", 2.0))
    if (
        not all(math.isfinite(v) for v in (fwhm, x_min, x_max, step))
        or sigma <= 0
        or step <= 0
        or x_max < x_min
    ):
        return boundary(
            {"blockers": ["invalid_spectrum_grid"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    # Use the requested decimal grid for both the budget and coordinates.
    # Binary subtraction/division can drop an aligned endpoint (0.3 / 0.1).
    start, stop, spacing = (Decimal(str(v)) for v in (x_min, x_max, step))
    count_ratio = (stop - start) / spacing
    if (
        count_ratio >= 100_000
        or (int(count_ratio) + 1) * max(1, len(peaks)) > 10_000_000
    ):
        return boundary(
            {"blockers": ["spectrum_work_budget_exceeded"]},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    values = [(_number(p.get("frequency")), _number(p.get("intensity", 1))) for p in peaks]
    if any(f is None or intensity is None for f, intensity in values):
        return boundary(
            {"blockers": ["invalid_spectrum_peak"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    xy = []
    for index in range(int(count_ratio) + 1):
        x = float(start + index * spacing)
        if xy and x <= xy[-1][0]:
            return boundary(
                {"blockers": ["invalid_spectrum_grid"]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        y = 0.0
        for freq, intensity in values:
            z = (x - freq) / sigma
            y += intensity * math.exp(-0.5 * z * z)
        if not math.isfinite(y):
            return boundary(
                {"blockers": ["invalid_spectrum_peak"]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        xy.append([x, y])
    # Preserve exploratory curves, but distinguish supplied intensities (even zero)
    # from placeholders and report peaks whose centers are outside the actual grid.
    result = {"xy": xy, "point_count": len(xy), "warnings": []}
    for warning, indices in (
        ("missing_intensity_unit_height_preview",
         (i for i, peak in enumerate(peaks) if "intensity" not in peak)),
        ("peak_center_outside_sampled_grid",
         (i for i, (freq, _) in enumerate(values) if not xy[0][0] <= freq <= xy[-1][0])),
    ):
        sample = []
        count = 0
        for count, index in enumerate(indices, 1):
            if count <= 16:
                sample.append(index)
        if count:
            result["warnings"].append(warning)
            result[warning] = {"count": count, "first_indices_zero_based": sample}
    if "stretch_comparison" in arguments:
        spec = arguments["stretch_comparison"]
        try:
            other = spec["right"]["peaks"]
            if not isinstance(other, list) or not other or not all(isinstance(p, dict) for p in other):
                raise ValueError("right_peaks_required")
            result["right_spectrum"] = spectroscopy_broaden_ir(
                dict(peaks=other, x_min=x_min, x_max=x_max, step=step, fwhm=fwhm)
            )
            if result["right_spectrum"]["status"] != "ok":
                raise ValueError("right_spectrum_unavailable")
            result["stretch_review"] = _stretch_review(peaks, spec)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
            result["warnings"].append("stretch_not_assigned")
            reason = f"missing_field:{exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
            result["stretch_review"] = dict(status="unassigned", reason=reason)
    return boundary(result, status="ok", side_effect_level="P0_readonly")


def spectroscopy_export_xy(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["output_path"])).resolve()
    lines = ["x,y"]
    for row in arguments.get("xy") or []:
        if not isinstance(row, (list, tuple)) or len(row) != 2 or any(
            isinstance(v, str) or _number(v) is None for v in row
        ):
            return boundary(
                {"blockers": ["invalid_spectrum_xy"]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        lines.append(f"{row[0]},{row[1]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except FileExistsError:
        return boundary(
            {"blockers": ["local_output_exists"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    return boundary(
        {"output_path": str(path), "output_refs": [str(path)]},
        status="ok",
        side_effect_level="P1_local_file_write",
    )


def spectroscopy_compare_experiment(arguments: JsonDict) -> JsonDict:
    computed = [_number(row.get("frequency")) for row in arguments.get("computed_peaks") or []]
    experimental = [_number(value) for value in arguments.get("experimental_peaks") or []]
    tolerance = _number(arguments.get("tolerance", 25.0))
    if tolerance is None or tolerance < 0 or None in computed or None in experimental:
        return boundary(
            {"blockers": ["invalid_peak_comparison"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    matches = []
    for exp in experimental:
        nearest = min(computed, key=lambda value: abs(value - exp)) if computed else None
        matches.append(
            {
                "experimental": exp,
                "computed": nearest,
                "delta": None if nearest is None else nearest - exp,
                "matched": nearest is not None and abs(nearest - exp) <= tolerance,
            }
        )
    return boundary({"matches": matches}, status="ok", side_effect_level="P0_readonly")


def boundary(payload: JsonDict, *, status: str, side_effect_level: str) -> JsonDict:
    return {
        "status": status,
        "scheduler_completed": None,
        "gaussian_normal_termination": None,
        "scientific_gate_status": "unknown",
        "publication_ready": False,
        "can_promote_to_success": False,
        "side_effect_level": side_effect_level,
        "warnings": payload.pop("warnings", []),
        "blockers": payload.pop("blockers", []),
        "input_refs": payload.pop("input_refs", []),
        "output_refs": payload.pop("output_refs", []),
        "provenance": {
            "engine": "chem-spectroscopy",
            "boundary": "spectrum processing helper only",
        },
        **payload,
    }
