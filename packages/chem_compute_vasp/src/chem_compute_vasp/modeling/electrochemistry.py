"""Configuration-driven electrochemical reaction-energy labels.

This module consumes already parsed and explicitly qualified state energies. It
does not decide whether a calculation is scientifically converged; callers must
bind the relevant gate and source references before requesting a label.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal, cast

from chem_compute_core.electrochemical_bookkeeping import (
    ElectrochemicalBookkeepingSpec,
    evaluate_electrochemical_bookkeeping,
    evaluate_electrochemical_correction_accounting,
    validate_harmonic_corrections,
)
from chem_compute_core.electrochemical_uncertainty import evaluate_electrochemical_uncertainty
from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
    nernst_ev_per_ph,
)
from chem_compute_core.energy_corrections import (
    EnergyCorrectionAccountingResult,
    EnergyCorrectionAccountingSpec,
)
from chem_compute_core.linear_uncertainty import LinearUncertaintyResult, LinearUncertaintySpec
from chem_compute_core.reaction_bookkeeping import ReactionBookkeepingResult
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from chem_compute_vasp.modeling.common import ModelingRequestBase


def _fixed_charge_outcar(path: Path) -> dict[str, Any]:
    from chem_compute_core.log_stream import scan_text_log

    from chem_compute_vasp.execution_settings import OutcarSettings
    from chem_compute_vasp.input_validation import last_finite_record_float
    from chem_compute_vasp.text_output import ElectronicCycleTracker, outcar_collector

    fermi_marker = r"\bE-fermi[ \t]*:"
    vacuum_marker = re.compile(r"vacuum level on the upper side and lower side of the slab\s*[:=]?", re.I)
    fermi = upper = lower = nelect = None
    settings: dict[str, Any] = {}
    execution = OutcarSettings()
    titles: list[str] = []
    counts: list[int] = []
    consume_outcar, take_summary = outcar_collector(
        path.parent / "POSCAR", history_limit=1, capture_relaxation_step=True, capture_initial_geometry=True,
    )

    def consume(text: str) -> None:
        nonlocal nelect, fermi, upper, lower
        consume_outcar(text)
        execution.consume(text)
        for line in text.splitlines():
            if re.match(r"\s*vasp\.\d", line):
                settings.clear()
                nelect = fermi = upper = lower = None
            if match := re.match(r"\s*TITEL\s*=\s*(.+)", line):
                titles.append(" ".join(match[1].split()))
            if match := re.match(r"\s*ions per type\s*=([ 0-9\t]+)$", line):
                counts[:] = [int(n) for n in match[1].split()]
            if ElectronicCycleTracker.ITERATION.search(line):
                fermi = upper = lower = None
            if match := re.search(r"\bNELECT\s*=\s*(\S+)", line):
                nelect = float(match[1])
            if match := re.search(r"\bDIPOL\s*=\s*(\S+\s+\S+\s+\S+)", line):
                settings["DIPOL"] = list(map(float, match[1].split()))
            if re.search(r"\bEFERMI_REF\s*=", line):
                raise ValueError("constant_potential_control_in_fixed_charge_series")
            for key, raw in re.findall(
                r"\b(ENCUT|ISPIN|LSOL|EB_K|EFIELD|IDIPOL|LDIPOL|ISOL|LAMBDA_D_K|IVDW|NKPTS|NIONS|GGA|LHFCALC|HFSCREEN|NGXF|NGYF|NGZF|LVHAR|LVTOT|LNONCOLLINEAR|LSORBIT)\s*=\s*([^\s;]+)", line
            ):
                try:
                    settings[key] = float(raw)
                except ValueError:
                    settings[key] = raw.strip(".").upper()
            if re.search(fermi_marker, line, re.I):
                fermi = last_finite_record_float(line, fermi_marker)
            if match := vacuum_marker.search(line):
                upper, lower = None, None
                tokens = line[match.end():].split()
                if len(tokens) >= 2:
                    upper, lower = map(float, tokens[:2])

    source = scan_text_log(path, consume)
    summary = take_summary()
    if (not source["source_unchanged"] or source["truncated"] or summary["run_header_count"] > 1
            or not summary["completed"] or summary["error_markers"] or summary["nelm_reached"]
            or not summary["electronic_cycles"]["all_cycles_converged"]):
        raise ValueError(f"charge_point_incomplete_or_unconverged:{path}")
    # A shortened METAGGA display can only use the full same-run input echo.
    echo = execution.echo.get("METAGGA", "").upper()
    printed = execution.parameters.get("METAGGA", "").upper()
    abbreviated = execution.short_metagga_field and echo.startswith(printed)
    if ((echo and printed and echo != printed and not abbreviated)
            or "METAGGA" in execution.prior_echo or "METAGGA" in execution.prior_parameters):
        settings["METAGGA_conflict"] = {"incar_echo": echo, "parameters": printed}
    elif echo or printed:
        settings["METAGGA"] = echo or printed
    # Group by species, not POSCAR ordering: series members can have reordered blocks.
    composition = {}
    headers = {"VRHFIN": summary["initial_geometry"].get("species_blocks", [])}
    if counts and len(titles) == len(counts):
        headers["TITEL"] = list(zip(titles, counts, strict=True))
    for key, blocks in headers.items():
        if blocks:
            totals: Counter[str] = Counter()
            for label, n in blocks:
                totals[label] += n
            composition[key] = dict(totals)
    return {"composition": composition, "fermi": fermi, "upper": upper, "lower": lower, "nelect": nelect,
            "settings": settings, "sha256": source["source_sha256"],
            "frame": summary["final_ionic_step"], "input_cell": summary["initial_geometry"]["cell_ang"]}


# Same numerical separation as the series fit and interpolation below.
# An energy per electron in eV has the same numeric difference in volts.
_SERIES_POINT_SEPARATION_V = 1e-10


def _potential_profile(
    point: dict[str, Any], locpot: Path, *, axis: str, component: str,
    windows: dict[str, list[float]], origin: float, max_range: float | None, clearance: float = 0,
) -> dict[str, Any]:
    import numpy as np

    from chem_compute_vasp.electronic_field import (
        grid_sections,
        observed_grid,
        plane_geometry,
        read_grid_header,
    )
    from chem_compute_vasp.endpoint_identity import image_distances

    if not windows or any(not 0 <= start < stop <= 1 for start, stop in windows.values()):
        raise ValueError("invalid_locpot_fractional_window")
    if "lower" in windows and "upper" in windows and windows["lower"][1] > windows["upper"][0]:
        raise ValueError("ordered_disjoint_locpot_windows_required")
    if max_range is not None and not 0 <= max_range < math.inf:
        raise ValueError("invalid_vacuum_plateau_tolerance")
    idx = "abc".index(axis)
    tag = point["settings"]
    ionic_hartree = tag.get("LVHAR") in ("T", "TRUE", 1)
    total_local = tag.get("LVTOT") in ("T", "TRUE", 1)
    if ionic_hartree and total_local:
        raise ValueError("conflicting_locpot_definitions")
    if tag.get("LDIPOL") in ("T", "TRUE", 1) and tag.get("IDIPOL") != idx + 1:
        raise ValueError("locpot_dipole_axis_mismatch")
    if point["fermi"] is None or not math.isfinite(point["fermi"]):
        raise ValueError("final_outcar_fermi_required")
    identity: dict[str, Any] = {}
    field = "total" if component == "scalar" else component
    with observed_grid(locpot, identity) as stream:
        structure, shape = read_grid_header(stream)
        if any(key in tag and tag[key] != n for key, n in zip(("NGXF", "NGYF", "NGZF"), shape, strict=True)):
            raise ValueError("locpot_outcar_fine_grid_mismatch")
        if tag.get("NIONS", len(structure)) != len(structure):
            raise ValueError("locpot_outcar_atom_count_mismatch")
        frame = point["frame"]
        cell = frame.get("cell_ang") or point.get("input_cell")
        if cell is not None and not np.allclose(cell, structure.lattice.matrix, rtol=0, atol=2e-5):
            raise ValueError("locpot_outcar_lattice_mismatch")
        xyz = frame.get("positions_ang") if frame.get("force_table_is_final") else None
        if xyz and (len(xyz) != len(structure) or np.max(image_distances(
            structure.cart_coords - np.asarray(xyz), structure.lattice.matrix
        )) > 2e-5):
            raise ValueError("locpot_outcar_position_mismatch")
        sections, count = grid_sections(stream, shape, idx, None, [field], field="potential")
    if count == 2 and component == "scalar":
        raise ValueError("two_channel_locpot_requires_explicit_spin_selection")
    if field not in sections or (count == 2 and tag.get("ISPIN") == 1):
        raise ValueError("locpot_channel_mismatch")

    profile = np.asarray(sections[field]["profile"])
    geometry = plane_geometry(structure, idx)
    height = geometry["period_normal_angstrom"]
    # A fractional shift must not drop the first plane of [lo, hi) or
    # duplicate it in the preceding window (e.g. 0.3 - 0.1 < 0.2).
    # Work on the unwrapped grid and round only arithmetic noise at knots.
    size = len(profile)

    def grid_coordinate(fraction: float) -> float:
        scaled = (origin + fraction) * size
        nearest = round(scaled)
        return float(nearest) if abs(scaled - nearest) <= 2 * math.ulp(scaled) else scaled

    cut = grid_coordinate(0)
    first = math.ceil(cut)
    indices = np.arange(first, first + size)
    order = indices % size
    ordered = profile[order]
    ions = (structure.frac_coords[:, idx] - origin) % 1
    ions[ions >= 1 - 2 * math.ulp(1.)] = 0
    sides: dict[str, Any] = {}
    for side, (lo, hi) in windows.items():
        start = max(0, math.ceil(grid_coordinate(lo)) - first)
        stop = size if hi == 1 else min(size, math.ceil(grid_coordinate(hi)) - first)
        selected = ordered[start:stop]
        # Check the nearest slab across the periodic cut as well.
        distances = (ions.min() - hi, 1 + lo - ions.max()) if side == "lower" else (
            lo - ions.max(), 1 + ions.min() - hi
        )
        gap = float(min(distances) * height)
        vacuum = float(selected.mean()) if selected.size else None
        span = float(np.ptp(selected)) if selected.size else None
        # Allow a final-place error at each end of the range; this is not
        # a physical plateau tolerance or a claim about file print precision.
        resolution = _SERIES_POINT_SEPARATION_V + (
            2 * math.ulp(float(np.max(np.abs(selected)))) if selected.size else 0.
        )
        reason = None
        if gap < clearance - 1e-8 or (side == "upper" and ions.max() >= lo - 2 * math.ulp(1.)):
            reason = "vacuum_window_overlaps_or_too_close_to_slab"
        elif selected.size < 2 or not np.isfinite(selected).all():
            reason = "insufficient_vacuum_planes"
        elif span is not None and max_range is not None and span > max_range:
            reason = "nonflat_vacuum_window"
        elif span is not None and max_range is None and span > resolution:
            reason = "locpot_max_range_required"
        sides[side] = {
            "window": [lo, hi], "planes": int(selected.size), "clearance_angstrom": gap,
            "profile_slice_0based": [start, stop],
            "range_ev": span, "window_mean_ev": vacuum, "reason": reason,
            **({"numerical_resolution_ev": resolution} if max_range is None else {}),
            "vacuum_ev": vacuum if not reason else None,
            "range_review": (
                "tolerance_required" if reason == "locpot_max_range_required" else
                "rejected" if reason else "numerically_constant" if max_range is None else "explicit_range_passed"
            ),
            "work_function_ev": vacuum - point["fermi"] if not reason and vacuum is not None else None,
        }
    return {
        **geometry, **identity, "grid": list(shape), "component": component,
        "outcar_sha256": point["sha256"], "fermi_energy_ev": point["fermi"],
        "origin_fraction": origin, "max_range_ev": max_range, "sides": sides,
        **({
            "numerical_resolution_basis": "series_point_separation_per_electron_plus_two_endpoint_ulps",
            "series_point_separation_v": _SERIES_POINT_SEPARATION_V,
        } if max_range is None else {}),
        "potential_definition": "ionic_hartree" if ionic_hartree else "total_local" if total_local else None,
        "source_pairing": "caller_supplied", "vacuum_density_checked": False,
        "outcar_lattice_checked": cell is not None, "outcar_positions_checked": bool(xyz),
        "outcar_grid_checked": all(k in tag for k in ("NGXF", "NGYF", "NGZF")),
        "potential_tags": {k: tag.get(k) for k in ("LVHAR", "LVTOT", "LDIPOL", "IDIPOL", "EFIELD")},
        "distance_angstrom": ((indices - cut) / size * height).tolist(),
        "native_fraction": (order / size).tolist(), "planar_potential_ev": ordered.tolist(),
    }


def slab_work_function(outcar: Path, locpot: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Review each surface separately; a flat region alone is not proof of vacuum."""
    data = _potential_profile(
        _fixed_charge_outcar(outcar), locpot, axis=spec.get("axis", "c"),
        component=spec.get("component", "scalar"), windows=spec["windows"],
        origin=spec.get("origin_fraction", 0), max_range=spec["max_range_ev"],
        clearance=spec.get("minimum_clearance_angstrom", 0),
    )
    valid = sum(not side["reason"] for side in data["sides"].values())
    return {
        **data, "status": "review" if valid == len(data["sides"]) else "partial" if valid else "BLOCK",
        "definition": "mean_local_potential_minus_final_outcar_fermi",
        "scientific_qualification_status": "not_evaluated",
    }


def _charge_reference(reference_ev: float, options: dict[str, Any]) -> dict[str, Any]:
    """An unqualified absolute zero stays on the supplied electrode, as in legacy series."""
    source = options.get("reference_energy_scale", options.get("electrode"))
    destination = options.get("electrode")
    shift = 0.0
    if "reference_energy_scale" in options:
        if (destination not in {"SHE", "RHE"} or source not in {"SHE", "RHE"}
                or not options.get("reference_ref", "").strip() or reference_ev <= 0):
            raise ValueError("explicit_absolute_electrode_reference_required")
        if "RHE" in (source, destination):
            if not math.isfinite(options.get("ph", math.nan)) or not 0 < options.get("temperature_k", 0) < math.inf:
                raise ValueError("rhe_requires_ph_and_temperature")
            if source != destination:
                # U_RHE = U_SHE + (kT/e) ln(10) pH at the same solution conditions.
                shift = nernst_ev_per_ph(options["temperature_k"]) * options["ph"]
                if destination == "SHE":
                    shift = -shift
                if not 0 < reference_ev - shift < math.inf:
                    raise ValueError("invalid_converted_electrode_reference")
    fields = ("electrode", "reference_ref", "ph", "temperature_k", "energy_convention",
              "reference_uncertainty_v", "target_tolerance_v")
    return {
        "reference": {key: options[key] for key in fields if key in options},
        "reference_energy_scale": source,
        "potential_shift_v": shift,
        "effective_reference_energy_ev": reference_ev - shift,
        "potential_definition": (
            "vacuum_minus_fermi_minus_supplied_absolute_electrode_energy"
            if source == destination else "vacuum_minus_fermi_minus_supplied_absolute_electrode_energy_plus_ideal_shift"
        ),
    }


def fixed_charge_work_function_series(
    sources: list[tuple[float, Path, Path | None]], *, vacuum_side: str, reference_ev: float,
    locpot_windows: dict[str, list[float]] | None = None,
    target_potential_v: float | None = None,
    curve: dict[str, Any] | None = None,
    reference_options: dict[str, Any] | None = None,
    locpot_component: str = "scalar", max_range_ev: float | None = None,
) -> dict[str, Any]:
    """Read explicit vacuum levels and fit the charge series used in const_pot.py."""
    import numpy as np

    if not math.isfinite(reference_ev):
        raise ValueError("finite_potential_reference_required")
    if curve is not None and reference_options is not None:
        raise ValueError("one_fixed_charge_reference_required")
    options = curve if curve is not None else reference_options
    issues: list[str] = []
    unreadable = []
    rows = []
    windows = locpot_windows or {}
    series_context = None
    used_potentials: set[str] = set()
    reference_cell = None
    reference_composition: dict[str, dict[str, int]] = {}
    reference_lattice = None
    reference_grid = None
    for start, stop in windows.values():
        if not 0 <= start < stop <= 1:
            raise ValueError("invalid_locpot_fractional_window")
    for charge, path, locpot in sources:
        if not math.isfinite(charge):
            raise ValueError("finite_charge_required")
        try:
            point = _fixed_charge_outcar(path)
        except (OSError, ValueError) as exc:
            issues.append(str(exc))
            unreadable.append({"source_outcar": str(path), "charge_e": charge, "reason": str(exc)})
            continue
        fermi, upper, lower = point["fermi"], point["upper"], point["lower"]
        context = point["settings"]
        if "METAGGA_conflict" in context:
            issues.append(f"charge_point_conflicting_metagga:{path}")
        if context.get("EFIELD", 0) and (
            context.get("LDIPOL") not in ("T", "TRUE", 1) or context.get("IDIPOL") != 3
            or vacuum_side == "mean"
        ):
            raise ValueError("slab_field_requires_single_side_and_z_dipole_correction")
        if series_context is None:
            series_context = context
        elif context != series_context:
            issues.append("charge_series_inconsistent_settings:" + str(path))
        vacuum_source = "OUTCAR"
        evidence = {}
        if locpot_component != "scalar" and locpot is None:
            raise ValueError("explicit_spin_requires_locpot_for_every_point")
        if (upper is None or lower is None or locpot_component != "scalar") and locpot is not None:
            evidence = _potential_profile(
                point, locpot, axis="c", component=locpot_component, windows=windows,
                origin=0, max_range=max_range_ev,
            )
            digest = evidence["payload_sha256"]
            if digest in used_potentials:
                raise ValueError("distinct_charge_series_locpot_sources_required")
            used_potentials.add(digest)
            if reference_lattice is not None and not np.allclose(
                reference_lattice, evidence["lattice_angstrom"], rtol=0, atol=1e-6,
            ):
                issues.append("charge_series_locpot_lattice_mismatch")
            if reference_grid is not None and reference_grid != evidence["grid"]:
                issues.append("charge_series_locpot_grid_mismatch")
            reference_lattice = evidence["lattice_angstrom"]
            reference_grid = evidence["grid"]
            for name in ("distance_angstrom", "native_fraction", "planar_potential_ev"):
                evidence.pop(name)
            sides = evidence["sides"]
            for side, result in sides.items():
                if result["reason"] and vacuum_side in (side, "mean"):
                    return {
                        "status": "BLOCK", "blockers": ["fixed_charge_series_analysis_failed"],
                        "reason": result["reason"] + ":" + side,
                        "fit_available": False, "constant_potential_verified": False,
                        "failed_point": {
                            "charge_e": charge, "source_outcar": str(path), "vacuum_source": str(locpot),
                            "side": side, "locpot_review": evidence,
                        },
                        "next_action": (
                            "Review this point's c-axis profile with work_function. Check the vacuum "
                            "window and supply a justified max_range_ev before fitting."
                        ),
                    }
            upper = sides.get("upper", {}).get("vacuum_ev")
            lower = sides.get("lower", {}).get("vacuum_ev")
            vacuum_source = str(locpot)
        # Native vacuum levels bypass the LOCPOT checks. Compare all available
        # cells, including a mix of OUTCAR and LOCPOT, without freezing ion motion.
        cell = point["frame"].get("cell_ang") or point["input_cell"] or evidence.get("lattice_angstrom")
        if cell is not None:
            if reference_cell is not None and not np.allclose(cell, reference_cell, rtol=0, atol=2e-5):
                issues.append("charge_series_lattice_mismatch:" + str(path))
            if reference_cell is None:
                reference_cell = cell
        for key, observed in point["composition"].items():
            if reference_composition.setdefault(key, observed) != observed:
                issues.append(f"charge_series_composition_mismatch:{key}:{path}")
        needed_sides = {"upper": (upper,), "lower": (lower,), "mean": (upper, lower)}[vacuum_side]
        if any(value is None or not math.isfinite(value) for value in (fermi, *needed_sides)):
            raise ValueError(f"outcar_fermi_and_vacuum_levels_required:{path}")
        vacuum = sum(cast(tuple[float, ...], needed_sides)) / len(needed_sides)
        work_function = vacuum - cast(float, fermi)
        rows.append({
            "charge_e": charge, "nelect": point["nelect"], "source_outcar": str(path), "fermi_energy_ev": fermi,
            "lattice_angstrom": cell, "observed_composition": point["composition"],
            "upper_vacuum_ev": upper, "lower_vacuum_ev": lower,
            "vacuum_source": vacuum_source, "outcar_sha256": point["sha256"],
            **({"locpot_review": evidence} if evidence else {}),
            "work_function_ev": work_function, "observed_settings": context,
        })
    try:
        if issues:
            raise ValueError(issues[0])
        return _fit_fixed_charge_points(
            rows, reference_ev=reference_ev, options=options, curve=curve,
            target_potential_v=target_potential_v, vacuum_side=vacuum_side, windows=windows,
        )
    except (ValueError, KeyError) as exc:
        # Work functions are independent of the electrode zero. Do not attach
        # a shared potential axis or a target to incompatible point evidence.
        return {
            "status": "BLOCK", "blockers": ["fixed_charge_series_analysis_failed"],
            "reason": str(exc), "issues": issues or [str(exc)],
            "fit_available": False, "constant_potential_verified": False,
            "vacuum_side": vacuum_side, "point_readbacks": rows, "unreadable_points": unreadable,
            "next_action": "Check the electrode reference and each source's settings, cell, charge "
                           "and composition. Do not compare these observations on a common potential axis.",
        }


def _fit_fixed_charge_points(
    readbacks: list[dict[str, Any]], *, reference_ev: float, options: dict[str, Any] | None,
    curve: dict[str, Any] | None, target_potential_v: float | None,
    vacuum_side: str, windows: dict[str, list[float]],
) -> dict[str, Any]:
    import numpy as np

    basis = _charge_reference(reference_ev, options) if options else {}
    effective_ev = basis.get("effective_reference_energy_ev", reference_ev)
    rows = [dict(row, potential_v=row["work_function_ev"] - effective_ev) for row in readbacks]
    series_context = rows[0]["observed_settings"] if rows else None
    neutral = None
    if any(row["nelect"] is not None for row in rows):
        if any(row["nelect"] is None for row in rows):
            raise ValueError("partial_nelect_coverage")
        counts = [row["nelect"] + row["charge_e"] for row in rows]
        if not np.isfinite(counts).all() or np.ptp(counts) > 1e-6:
            raise ValueError("inconsistent_charge_and_nelect")
        neutral = counts[0]
    charges = np.asarray([row["charge_e"] for row in rows])
    potentials = np.asarray([row["potential_v"] for row in rows])
    if len(set(charges)) < 2 or not np.isfinite(potentials).all() or np.ptp(potentials) < _SERIES_POINT_SEPARATION_V:
        raise ValueError("distinct_fixed_charge_and_potential_points_required")
    slope, intercept = np.polyfit(potentials, charges, 1)
    residual = np.sum((charges - (slope * potentials + intercept)) ** 2)
    total = np.sum((charges - charges.mean()) ** 2)
    target = {}
    if curve is not None:
        if target_potential_v is not None or curve["energy_convention"] != "vacuum_minus_fermi":
            raise ValueError("choose_batch_only_with_absolute_vacuum_reference")
        if (curve["electrode"] not in {"SHE", "RHE", "custom"} or not curve["reference_ref"].strip()
                or reference_ev <= 0):
            raise ValueError("explicit_absolute_electrode_reference_required")
        if curve["electrode"] == "RHE" and (
            not math.isfinite(curve["ph"]) or not 0 < curve["temperature_k"] < math.inf
        ):
            raise ValueError("rhe_requires_ph_and_temperature")
        uncertainty = curve["reference_uncertainty_v"]
        tolerance = curve["target_tolerance_v"]
        if not 0 <= uncertainty < math.inf or not 0 < tolerance < math.inf:
            raise ValueError("invalid_charge_curve_uncertainty_or_tolerance")
        order = np.argsort(potentials)
        v, q = potentials[order], charges[order]
        if np.any(np.diff(v) < _SERIES_POINT_SEPARATION_V) or not (np.all(np.diff(q) > 0) or np.all(np.diff(q) < 0)):
            raise ValueError("target_requires_monotone_charge_potential_series")
        targets = []
        for requested in curve["target_potentials_v"]:
            if not math.isfinite(requested):
                raise ValueError("finite_target_potential_required")
            closest = int(np.argmin(abs(v - requested)))
            deviation = float(v[closest] - requested)
            lower, upper = requested - uncertainty, requested + uncertainty
            covered = bool(v[0] <= lower <= upper <= v[-1])
            if not all(map(math.isfinite, (deviation, lower, upper))):
                raise ValueError("target_and_uncertainty_outside_numeric_range")
            item = {"potential_v": requested, "nearest_charge_e": float(q[closest]),
                    "observed_minus_target_v": deviation,
                    "nominal_within_tolerance": abs(deviation) <= tolerance,
                    "within_tolerance": covered and abs(deviation) + uncertainty <= tolerance,
                    "target_interval_v": [lower, upper],
                    "status": "outside_range"}
            if v[0] <= requested <= v[-1]:
                item.update(status="interpolated" if covered else "uncertainty_outside_range",
                            estimated_charge_e=float(np.interp(requested, v, q)),
                            charge_interval_e=sorted(np.interp([lower, upper], v, q).tolist()) if covered else None)
            targets.append(item)
        target.update(targets=targets,
            uncertainty_scope="reference_shift_only_no_extrapolation",
            observed_potential_range_v=[float(v[0]), float(v[-1])],
            charge_curve=[rows[i] for i in order])
    if target_potential_v is not None:
        order = np.argsort(potentials)
        ordered = potentials[order]
        differences = np.diff(charges[order])
        if not ordered[0] <= target_potential_v <= ordered[-1]:
            raise ValueError("target_potential_outside_observed_range")
        if np.any(np.diff(ordered) < _SERIES_POINT_SEPARATION_V) or not (np.all(differences > 0) or np.all(differences < 0)):
            raise ValueError("target_requires_monotone_charge_potential_series")
        target["target"] = {
            "potential_v": target_potential_v,
            "estimated_charge_e": float(np.interp(target_potential_v, ordered, charges[order])),
            "method": "piecewise_linear_fixed_charge_interpolation",
            "constant_potential_verified": False,
        }
    return {
        **target, **basis,
        "constant_potential_verified": False, "evidence_kind": "fixed_charge",
        "status": "review", "method": "const_pot.fixed_charge_work_function_series.v1",
        "vacuum_side": vacuum_side, "reference_energy_ev": reference_ev, "points": rows,
        "observed_settings": series_context, "charge_binding": "caller_supplied",
        "neutral_electron_count": neutral, "charge_sign": "positive_removes_electrons",
        "locpot_fractional_c_windows": windows, "fit_available": True,
        "fit": {
            "slope_e_per_v": float(slope), "intercept_e": float(intercept),
            "zero_charge_potential_v": float(-intercept / slope) if abs(slope) >= 1e-12 else None,
            "r_squared": float(1 - residual / total),
        },
    }


class ElectrochemicalCorrection(BaseModel):
    """One explicitly named correction applied to a state or reaction edge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    correction_kind: str = Field(min_length=1)
    energy_ev: float
    evidence_ref: str = Field(min_length=1)

    @field_validator("energy_ev")
    @classmethod
    def require_finite_energy(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("correction energy must be finite")
        return value


class QualifiedEnergyState(BaseModel):
    """A parsed energy state with the identity and evidence needed for mixing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state_ref: str = Field(min_length=1)
    total_energy_ev: float
    structure_identity_ref: str = Field(min_length=1)
    energy_source_ref: str = Field(min_length=1)
    method_profile_ref: str = Field(min_length=1)
    convergence_gate_ref: str = Field(min_length=1)
    convergence_gate_status: Literal["pass", "fail", "blocked"]
    structure_identity_gate_ref: str = Field(min_length=1)
    structure_identity_gate_status: Literal["pass", "fail", "blocked"]
    reference_state_refs: tuple[str, ...] = Field(min_length=1)
    correction_terms: tuple[ElectrochemicalCorrection, ...] = ()

    @field_validator("total_energy_ev")
    @classmethod
    def require_finite_total_energy(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("state energy must be finite")
        return value

    @field_validator("reference_state_refs")
    @classmethod
    def require_unique_reference_states(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item for item in value):
            raise ValueError("reference_state_refs must contain non-empty refs")
        if len(set(value)) != len(value):
            raise ValueError("reference_state_refs must be unique")
        return value


class ElectrochemicalReactionRequest(ModelingRequestBase):
    """Inputs for a configurable reaction-edge free-energy derivation.

    ``protons_consumed`` and ``electrons_consumed`` are positive counts for
    particles consumed by the reaction. The v2 reservoir convention uses
    ``+n_e delta_U_SHE`` and ``+n_H kT ln(10) delta_pH``. A missing convention
    identifies historical v1 inputs, which require explicit legacy replay.
    Selecting reaction_bookkeeping explicitly adds baseline reservoirs and
    conservation checks under v3; v2 retains its baseline-inclusive convention.
    Selecting correction_accounting additionally checks physical coverage in v4.
    Selecting uncertainty requires that coverage and propagates declarations in v5.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    edge_ref: str = Field(min_length=1)
    stoichiometry: dict[str, float] = Field(min_length=2)
    states: tuple[QualifiedEnergyState, ...] = Field(min_length=2)
    method_profile_ref: str = Field(min_length=1)
    reference_state_refs: tuple[str, ...] = Field(min_length=1)
    protons_consumed: float = Field(default=0.0, ge=0)
    electrons_consumed: float = Field(default=0.0, ge=0)
    potential_v: float = 0.0
    potential_reference_v: float = 0.0
    potential_reference_ref: str = Field(min_length=1)
    potential_evidence_ref: str | None = None
    potential_reference_evidence_ref: str | None = None
    ph: float = 0.0
    ph_reference: float = 0.0
    ph_reference_ref: str = Field(min_length=1)
    ph_evidence_ref: str | None = None
    ph_reference_evidence_ref: str | None = None
    temperature_k: float = Field(default=298.15, gt=0)
    temperature_evidence_ref: str | None = None
    correction_terms: tuple[ElectrochemicalCorrection, ...] = ()
    reservoir_convention: ElectrochemicalReservoirConvention | None = None
    reaction_bookkeeping: ElectrochemicalBookkeepingSpec | None = None
    correction_accounting: EnergyCorrectionAccountingSpec | None = None
    uncertainty: LinearUncertaintySpec | None = None

    @field_validator("stoichiometry")
    @classmethod
    def validate_stoichiometry(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not key for key in value):
            raise ValueError("stoichiometry state refs must be non-empty")
        if any(not math.isfinite(coefficient) for coefficient in value.values()):
            raise ValueError("stoichiometry coefficients must be finite")
        if any(coefficient == 0 for coefficient in value.values()):
            raise ValueError("stoichiometry coefficients must be non-zero")
        if not any(coefficient > 0 for coefficient in value.values()):
            raise ValueError("stoichiometry must contain a product coefficient")
        if not any(coefficient < 0 for coefficient in value.values()):
            raise ValueError("stoichiometry must contain a reactant coefficient")
        return value

    @field_validator(
        "potential_v",
        "potential_reference_v",
        "ph",
        "ph_reference",
        "temperature_k",
        "protons_consumed",
        "electrons_consumed",
    )
    @classmethod
    def require_finite_conditions(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("electrochemical conditions must be finite")
        return value

    @field_validator("reference_state_refs")
    @classmethod
    def require_unique_edge_references(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item for item in value):
            raise ValueError("reference_state_refs must contain non-empty refs")
        if len(set(value)) != len(value):
            raise ValueError("reference_state_refs must be unique")
        return value

    @model_validator(mode="after")
    def validate_state_bindings(self) -> ElectrochemicalReactionRequest:
        validate_harmonic_corrections(
            temperature_k=self.temperature_k,
            edge_terms=[term.model_dump() for term in self.correction_terms],
            state_terms=([term.model_dump() for term in state.correction_terms] for state in self.states),
        )
        state_refs = [state.state_ref for state in self.states]
        if len(set(state_refs)) != len(state_refs):
            raise ValueError("reaction states must have unique state_ref values")
        if set(self.stoichiometry) != set(state_refs):
            raise ValueError("stoichiometry must bind exactly the supplied reaction states")
        if any(state.method_profile_ref != self.method_profile_ref for state in self.states):
            raise ValueError("all reaction states must use the declared method profile")
        if any(
            state.convergence_gate_status != "pass"
            or state.structure_identity_gate_status != "pass"
            for state in self.states
        ):
            raise ValueError(
                "reaction labels require passing convergence and structure identity gates"
            )
        edge_refs = set(self.reference_state_refs)
        if any(not set(state.reference_state_refs).issubset(edge_refs) for state in self.states):
            raise ValueError("reaction edge reference_state_refs do not cover state references")
        condition_refs = (
            self.potential_evidence_ref,
            self.potential_reference_evidence_ref,
            self.ph_evidence_ref,
            self.ph_reference_evidence_ref,
            self.temperature_evidence_ref,
        )
        if self.uncertainty is not None and any(not ref for ref in condition_refs):
            raise ValueError("v5 uncertainty requires source evidence for all reaction conditions")
        if self.uncertainty is None and any(ref is not None for ref in condition_refs):
            raise ValueError("condition evidence refs require explicit uncertainty input")
        return self


_ReactionLabelVersion = Literal[
    "chem_compute_vasp.electrochemical_reaction_label.v1",
    "chem_compute_vasp.electrochemical_reaction_label.v2",
    "chem_compute_vasp.electrochemical_reaction_label.v3",
    "chem_compute_vasp.electrochemical_reaction_label.v4",
    "chem_compute_vasp.electrochemical_reaction_label.v5",
]


class ElectrochemicalReactionLabel(BaseModel):
    """Deterministic, provenance-bound label suitable for a downstream dataset row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: Literal[
        "chem_compute_vasp.electrochemical_reaction_label.v1",
        "chem_compute_vasp.electrochemical_reaction_label.v2",
        "chem_compute_vasp.electrochemical_reaction_label.v3",
        "chem_compute_vasp.electrochemical_reaction_label.v4",
        "chem_compute_vasp.electrochemical_reaction_label.v5",
    ] = "chem_compute_vasp.electrochemical_reaction_label.v1"
    edge_ref: str
    method_profile_ref: str
    state_refs: tuple[str, ...]
    reference_state_refs: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    stoichiometry: dict[str, float]
    potential_v: float
    potential_reference_v: float
    potential_reference_ref: str
    ph: float
    ph_reference: float
    ph_reference_ref: str
    temperature_k: float
    state_energy_sum_ev: float
    state_correction_ev: float
    edge_correction_ev: float
    potential_correction_ev: float
    ph_correction_ev: float
    reaction_free_energy_ev: float
    baseline_reservoir_energy_ev: float | None = None
    reaction_bookkeeping_result: ReactionBookkeepingResult | None = None
    correction_accounting_result: EnergyCorrectionAccountingResult | None = None
    uncertainty_result: LinearUncertaintyResult | None = None
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    derivation_inputs: dict[str, object] = Field(default_factory=dict)
    qualification_ceiling: str = "engineering_validation"
    warnings: tuple[str, ...] = (
        "electrochemical_label_requires_independent_convergence_and_reference_review",
        "label_is_not_a_scientific_claim_or_model_validation",
    )

    @model_validator(mode="after")
    def require_versioned_bookkeeping(self) -> ElectrochemicalReactionLabel:
        if self.contract_version.endswith((".v3", ".v4", ".v5")):
            if (
                self.reaction_bookkeeping_result is None
                or self.baseline_reservoir_energy_ev is None
            ):
                raise ValueError(
                    "v3/v4/v5 labels require bookkeeping result and baseline reservoir energy"
                )
        elif (
            self.reaction_bookkeeping_result is not None
            or self.baseline_reservoir_energy_ev is not None
        ):
            raise ValueError("bookkeeping fields require a v3/v4/v5 label")
        if self.contract_version.endswith((".v4", ".v5")) != (
            self.correction_accounting_result is not None
        ):
            raise ValueError("correction accounting result requires and is required by v4/v5")
        if self.contract_version.endswith(".v5") != (self.uncertainty_result is not None):
            raise ValueError("uncertainty result requires and is required by v5")
        return self

    @model_serializer(mode="wrap")
    def omit_absent_bookkeeping(self, handler: SerializerFunctionWrapHandler) -> Any:
        payload = handler(self)
        if self.reaction_bookkeeping_result is None:
            payload.pop("reaction_bookkeeping_result", None)
            payload.pop("baseline_reservoir_energy_ev", None)
        if self.correction_accounting_result is None:
            payload.pop("correction_accounting_result", None)
        if self.uncertainty_result is None:
            payload.pop("uncertainty_result", None)
        return payload

    def as_dataset_row(self) -> dict[str, object]:
        """Return scalar features/target while retaining source identity fields."""
        row = {
            "dataset_row_contract_version": self.contract_version.replace(
                "electrochemical_reaction_label", "electrochemical_dataset_row"
            ),
            "reaction_edge_ref": self.edge_ref,
            "derivation_inputs": self.derivation_inputs,
            "structure_identity_refs": sorted(
                {
                    state["structure_identity_ref"]
                    for state in cast(
                        "list[dict[str, Any]]", self.derivation_inputs.get("states", [])
                    )
                }
            ),
            "method_profile_ref": self.method_profile_ref,
            "state_refs": list(self.state_refs),
            "reference_state_refs": list(self.reference_state_refs),
            "evidence_refs": list(self.evidence_refs),
            "stoichiometry": self.stoichiometry,
            "potential_v": self.potential_v,
            "potential_reference_v": self.potential_reference_v,
            "potential_reference_ref": self.potential_reference_ref,
            "ph": self.ph,
            "ph_reference": self.ph_reference,
            "ph_reference_ref": self.ph_reference_ref,
            "temperature_k": self.temperature_k,
            "reaction_free_energy_ev": self.reaction_free_energy_ev,
            "input_sha256": self.input_sha256,
            "qualification_ceiling": self.qualification_ceiling,
        }
        if self.reaction_bookkeeping_result is not None:
            row["baseline_reservoir_energy_ev"] = self.baseline_reservoir_energy_ev
            row["reaction_bookkeeping_result"] = self.reaction_bookkeeping_result.model_dump(
                mode="json"
            )
        if self.correction_accounting_result is not None:
            row["correction_accounting_result"] = self.correction_accounting_result.model_dump(
                mode="json"
            )
        if self.uncertainty_result is not None:
            row["uncertainty_result"] = self.uncertainty_result.model_dump(mode="json")
        row["label_sha256"] = hashlib.sha256(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        return row


def derive_electrochemical_reaction_label(
    request: ElectrochemicalReactionRequest,
    *,
    allow_legacy_v1_replay: bool = False,
) -> ElectrochemicalReactionLabel:
    """Derive ``G`` for a reaction edge using explicit CHE and correction inputs."""

    request = ElectrochemicalReactionRequest.model_validate(request.model_dump(mode="python"))
    request.validate_decisions()
    legacy = request.reservoir_convention is None
    if legacy and not allow_legacy_v1_replay:
        raise ValueError(
            "explicit reservoir_convention required; v1 requires allow_legacy_v1_replay"
        )
    bookkeeping = None
    if request.reaction_bookkeeping is not None:
        if request.reservoir_convention is None:
            raise ValueError("reaction bookkeeping requires an explicit reservoir_convention")
        bookkeeping = evaluate_electrochemical_bookkeeping(
            request.reaction_bookkeeping,
            stoichiometry=request.stoichiometry,
            state_bindings={
                state.state_ref: (state.structure_identity_ref, state.structure_identity_gate_ref)
                for state in request.states
            },
            reference_state_refs=request.reference_state_refs,
            convention=request.reservoir_convention,
            temperature_k=request.temperature_k,
            potential_reference_v=request.potential_reference_v,
            potential_reference_ref=request.potential_reference_ref,
            ph_reference=request.ph_reference,
            ph_reference_ref=request.ph_reference_ref,
            electrons_consumed=request.electrons_consumed,
            protons_consumed=request.protons_consumed,
        )
    correction_accounting = None
    if request.correction_accounting is not None:
        if request.reaction_bookkeeping is None:
            raise ValueError("correction accounting requires explicit reaction bookkeeping")
        correction_accounting = evaluate_electrochemical_correction_accounting(
            request.correction_accounting,
            edge_ref=request.edge_ref,
            states=[state.model_dump(mode="json") for state in request.states],
            edge_corrections=[term.model_dump(mode="json") for term in request.correction_terms],
            bookkeeping=request.reaction_bookkeeping,
            potential_reference_ref=request.potential_reference_ref,
            ph_reference_ref=request.ph_reference_ref,
        )
    states = {state.state_ref: state for state in request.states}
    state_energy_sum = sum(
        request.stoichiometry[state_ref] * states[state_ref].total_energy_ev for state_ref in states
    )
    state_correction = sum(
        request.stoichiometry[state_ref]
        * sum(term.energy_ev for term in states[state_ref].correction_terms)
        for state_ref in states
    )
    edge_correction = sum(term.energy_ev for term in request.correction_terms)
    if request.reservoir_convention is None:
        potential_correction = -request.electrons_consumed * (
            request.potential_v - request.potential_reference_v
        )
        ph_correction = (
            request.protons_consumed
            * 8.617333262145e-5
            * request.temperature_k
            * math.log(10.0)
            * (request.ph - request.ph_reference)
        )
    else:
        potential_correction, ph_correction = electrochemical_reservoir_corrections(
            convention=request.reservoir_convention,
            electrons_consumed=request.electrons_consumed,
            protons_consumed=request.protons_consumed,
            potential_v=request.potential_v,
            potential_reference_v=request.potential_reference_v,
            ph=request.ph,
            ph_reference=request.ph_reference,
            temperature_k=request.temperature_k,
        )
    reaction_free_energy = (
        state_energy_sum + state_correction + edge_correction + potential_correction + ph_correction
    )
    if bookkeeping is not None:
        reaction_free_energy += bookkeeping.baseline_reservoir_energy_ev
    if not math.isfinite(reaction_free_energy):
        raise ValueError("reaction free energy must remain finite")
    payload = request.model_dump(mode="json", exclude={"decision_context"})
    uncertainty = None
    if request.uncertainty is not None:
        if correction_accounting is None:
            raise ValueError("uncertainty requires explicit correction accounting")
        uncertainty = evaluate_electrochemical_uncertainty(
            request.uncertainty, derivation_inputs=payload
        )
    else:
        payload.pop("uncertainty")
        for field in (
            "potential_evidence_ref",
            "potential_reference_evidence_ref",
            "ph_evidence_ref",
            "ph_reference_evidence_ref",
            "temperature_evidence_ref",
        ):
            payload.pop(field)
    if correction_accounting is None:
        payload.pop("correction_accounting")
    if bookkeeping is None:
        payload.pop("reaction_bookkeeping")
    if legacy:
        payload.pop("reservoir_convention")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return ElectrochemicalReactionLabel(
        contract_version=cast(
            "_ReactionLabelVersion",
            f"chem_compute_vasp.electrochemical_reaction_label.v{5 if uncertainty else (4 if correction_accounting else (3 if bookkeeping else (1 if legacy else 2)))}",
        ),
        edge_ref=request.edge_ref,
        method_profile_ref=request.method_profile_ref,
        state_refs=tuple(sorted(states)),
        reference_state_refs=tuple(sorted(request.reference_state_refs)),
        stoichiometry=request.stoichiometry,
        potential_v=request.potential_v,
        potential_reference_v=request.potential_reference_v,
        potential_reference_ref=request.potential_reference_ref,
        ph=request.ph,
        ph_reference=request.ph_reference,
        ph_reference_ref=request.ph_reference_ref,
        temperature_k=request.temperature_k,
        evidence_refs=tuple(
            sorted(
                {
                    ref
                    for state in request.states
                    for ref in (
                        state.energy_source_ref,
                        state.convergence_gate_ref,
                        state.convergence_gate_status,
                        state.structure_identity_gate_ref,
                        state.structure_identity_gate_status,
                        state.structure_identity_ref,
                        *state.reference_state_refs,
                        *(term.evidence_ref for term in state.correction_terms),
                    )
                }
                | {term.evidence_ref for term in request.correction_terms}
                | {request.potential_reference_ref, request.ph_reference_ref}
                | (set(bookkeeping.gate.evidence_refs) if bookkeeping else set())
                | (
                    set(correction_accounting.gate.evidence_refs)
                    if correction_accounting
                    else set()
                )
                | (set(uncertainty.gate.evidence_refs) if uncertainty else set())
            )
        ),
        state_energy_sum_ev=state_energy_sum,
        state_correction_ev=state_correction,
        edge_correction_ev=edge_correction,
        potential_correction_ev=potential_correction,
        ph_correction_ev=ph_correction,
        reaction_free_energy_ev=reaction_free_energy,
        baseline_reservoir_energy_ev=(
            bookkeeping.baseline_reservoir_energy_ev if bookkeeping else None
        ),
        reaction_bookkeeping_result=bookkeeping,
        correction_accounting_result=correction_accounting,
        uncertainty_result=uncertainty,
        input_sha256=hashlib.sha256(encoded).hexdigest(),
        derivation_inputs=payload,
    )
