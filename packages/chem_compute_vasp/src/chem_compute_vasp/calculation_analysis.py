"""Project-defined structure, convergence and thermochemistry checks for project work."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Iterable
from fractions import Fraction
from importlib.resources import files
from itertools import chain, pairwise
from pathlib import Path
from typing import Any

from chem_compute_core.log_stream import scan_text_log
from chem_compute_core.runtime_support import JsonDict

from chem_compute_vasp.endpoint_identity import (
    check_metric_evidence,
    classify_endpoint,
    distance_roundoff,
    endpoint_images,
    hydrogen_assignments,
    image_distances,
    parent_geometry,
    surface_contacts,
    surface_periodicity,
)
from chem_compute_vasp.execution_settings import (
    METHOD_TAGS,
    OutcarSettings,
    canonical_precision,
    within_print_resolution,
)
from chem_compute_vasp.force_metrics import (
    check_hessian_subspace,
    poscar_free_mask,
    poscar_mask_text,
)
from chem_compute_vasp.input_validation import int_or_none
from chem_compute_vasp.terminal_energy import (
    oszicar_conflicts,
    read_terminal_oszicar,
    terminal_energy_review,
)
from chem_compute_vasp.text_output import (
    ElectronicCycleTracker,
    _finite_outcar_energy_number,
    collect_ionic_mode,
    ionic_stop_check,
    outcar_collector,
    stream_outcar_summary,
    stream_vasprun_summary,
)

_SIGMA_ENERGY_RECORD = re.compile(r"energy\(sigma->0\)[ \t]*=[ \t]*")


def outcar_scalar_setting_matches(requested: str, actual: str) -> bool:
    try:
        left_number, right_number = (float(s.upper().replace("D", "E")) for s in (requested, actual))
        return math.isfinite(left_number) and math.isclose(left_number, right_number, rel_tol=1e-6)
    except ValueError:
        flags = {"TRUE": "T", "FALSE": "F"}
        left, right = requested.strip(".").upper(), actual.strip(".").upper()
        return flags.get(left, left) == flags.get(right, right)


OUTCAR_METHOD_SCALARS = frozenset({
    "ENCUT", "ISPIN", "LSORBIT", "LNONCOLLINEAR", "LDAU", "LDAUTYPE", "LHFCALC", "HFSCREEN", "AEXX",
    "LSOL", "EFIELD", "EFERMI_REF", "ISIF", "IBRION", "NELECT", "LDIPOL", "IDIPOL", "EB_K", "ISOL",
    "LAMBDA_D_K", "TAU", "MDALGO", "POTIM", "TEBEG", "TEEND", "NSW", "NELM", "EDIFF", "EDIFFG", "ICHARG",
})
OUTCAR_METHOD_ARRAYS = frozenset({"LDAUL", "LDAUU", "LDAUJ", "DIPOL", "SAXIS"})


def outcar_method_setting_matches(key: str, requested: str, actual: str) -> bool:
    if key == "PREC":
        return canonical_precision(requested) == canonical_precision(actual)
    if key not in OUTCAR_METHOD_ARRAYS and key != "MAGMOM":
        return outcar_scalar_setting_matches(requested, actual)

    def numeric_array(value: str) -> list[float]:
        result: list[float] = []
        for token in value.split():
            count, separator, raw_number = token.partition("*")
            repeat = int(count) if separator else 1
            if not 0 < repeat <= (32768 if key == "MAGMOM" else 4096) - len(result):
                raise ValueError("unsupported_method_array_size")
            number = float((raw_number if separator else token).upper().replace("D", "E"))
            if not math.isfinite(number):
                raise ValueError("nonfinite_method_array")
            result.extend([number] * repeat)
        return result

    try:
        left, right = numeric_array(requested), numeric_array(actual)
    except ValueError:
        return False
    return bool(left) and len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=1e-6, abs_tol=5e-9 if key == "MAGMOM" else 1e-6)
        for a, b in zip(left, right, strict=True)
    )


def collect_outcar_method(
    handle: Iterable[str], observed: dict[str, str], *, ionic_settings: JsonDict | None = None
) -> None:
    keys, arrays = OUTCAR_METHOD_SCALARS, OUTCAR_METHOD_ARRAYS
    for line in handle:
        if re.match(r"\s*vasp\.\d", line):
            observed.clear()
            if ionic_settings is not None:
                ionic_settings.clear()
        if "=" in line:
            if ionic_settings is not None:
                collect_ionic_mode(line, ionic_settings)
            if (m := re.match(r"\s*([A-Z][A-Z0-9_]*)\s*=\s*([^;!#]+)", line)) and m[1] in arrays:
                observed[m[1]] = m[2].strip()
            for key, raw in re.findall(r"\b([A-Z][A-Z0-9_]*)\s*=\s*([^\s;]+)", line):
                if key in keys:
                    observed[key] = raw


def _finite_difference_steps(
    observed: dict[str, str], incar: dict[str, str], settings: JsonDict,
) -> dict[str, int] | None:
    requested = settings.get("requested_nsw")
    internal = settings.get("NSW")
    # The OUTCAR IOM schedule may expand a finite-difference calculation.
    # Keep both counts and require the original input echo from this run.
    if (
        settings.get("IBRION") in (5, 6)
        and str(settings["IBRION"]) == incar.get("IBRION") == observed.get("IBRION")
        and isinstance(requested, int) and isinstance(internal, int) and 0 < requested < internal
        and str(requested) == incar.get("NSW") and str(internal) == observed.get("NSW")
    ):
        return {"requested_nsw": requested, "internal_nsw": internal}
    return None


def review_outcar_method(
    observed: dict[str, str], incar: dict[str, str], result: JsonDict,
    *, ionic_settings: JsonDict | None = None,
) -> None:
    keys = OUTCAR_METHOD_SCALARS | OUTCAR_METHOD_ARRAYS
    result["details"]["effective_settings"] = observed
    if steps := _finite_difference_steps(observed, incar, ionic_settings or {}):
        result["details"]["finite_difference_steps"] = steps
        incar = {**incar, "NSW": str(steps["internal_nsw"])}
    for key in sorted(keys.intersection(incar, observed)):
        if not outcar_method_setting_matches(key, incar[key], observed[key]):
            result["blockers"].append("effective_setting_mismatch:" + key)
    missing = sorted(keys.intersection(incar) - set(observed))
    if missing:
        result["warnings"].append("settings_not_echoed:" + ",".join(missing))


def compare_outcar_method(handle: Iterable[str], incar: dict[str, str], result: JsonDict) -> None:
    observed: dict[str, str] = {}
    ionic_settings: dict[str, int] | None = {} if incar.get("IBRION") in ("5", "6") else None
    collect_outcar_method(handle, observed, ionic_settings=ionic_settings)
    review_outcar_method(observed, incar, result, ionic_settings=ionic_settings)


def check_executed_method(
    incar: dict[str, str] | None, log: OutcarSettings, settings: JsonDict, xml: JsonDict | None = None,
    *, duplicate_keys: set[str] | None = None,
) -> JsonDict:
    """Compare independent observations without merging defaults into the request."""
    parsed = (xml or {}).get("method_settings", {})
    prior = parsed.get("prior", {})
    declared = incar if incar is not None else log.echo
    steps = _finite_difference_steps(log.parameters, declared, settings)
    checked: set[str] = set()
    output_agreement: set[str] = set()
    echoed: set[str] = set()
    rounded: set[str] = set()
    abbreviated: list[JsonDict] = []
    conflicts: list[JsonDict] = [
        {"tag": key, "source": "incar", "reason": "conflicting_assignments"}
        for key in sorted(duplicate_keys or ())
    ]
    for source, evidence, previous in (
        ("outcar.incar", log.echo, log.prior_echo),
        ("outcar.parameters", log.parameters, log.prior_parameters),
        ("vasprun.incar", parsed.get("incar", {}), prior.get("incar", {})),
        ("vasprun.parameters", parsed.get("parameters", {}), prior.get("parameters", {})),
    ):
        echo = source.endswith(".incar")
        alternatives = ((k, v) for k, versions in previous.items() for v in versions)
        for tag, actual in chain(evidence.items(), alternatives):
            # ENMAX is the effective cutoff only under vasprun.xml/parameters.
            key = "ENCUT" if source == "vasprun.parameters" and tag == "ENMAX" else tag
            if key not in METHOD_TAGS:
                continue
            expected = declared.get(key)
            reference = "INCAR" if incar is not None else "outcar.incar"
            if expected is None and (not echo or incar is None):
                # Defaults aren't input claims. Independent outputs can still
                # contradict each other about the spin channel or Hamiltonian.
                if (source != "vasprun.parameters" or key not in log.parameters
                        or key not in {"ISPIN", "LSORBIT", "LNONCOLLINEAR", "ENCUT", "IBRION", "ISMEAR", "ISIF"}):
                    continue
                expected = log.parameters[key]
                reference = "outcar.parameters"
            if steps and key == "NSW" and not echo and outcar_scalar_setting_matches(
                str(steps["internal_nsw"]), actual,
            ):
                checked.add(key)
                continue
            if (key == "LREAL" and (expected or "").upper() in {"A", "AUTO", "ON", "O"}
                    and outcar_scalar_setting_matches("T", actual)):
                # A real-space projection flag alone doesn't encode the optimizer.
                continue
            if expected is not None and outcar_method_setting_matches(key, expected, actual):
                if reference == "outcar.parameters":
                    output_agreement.add(key)
                else:
                    (echoed if echo else checked).add(key)
                continue
            if (source == "outcar.parameters" and key == "METAGGA" and log.short_metagga_field
                    and expected and expected.upper() == log.echo.get(key, "").upper()
                    and key not in log.prior_echo and expected.upper().startswith(actual)):
                # Require the full, same-run input echo. Several functionals can share
                # a prefix; this field is neither contradictory nor full verification.
                abbreviated.append({"tag": key, "source": source, "observed": actual,
                                    "outcar_incar_echo": log.echo[key][:128]})
                rounded.add(key)
                continue
            if expected is not None and within_print_resolution(key, expected, actual, source):
                rounded.add(key)
                continue
            conflicts.append({
                "tag": key, "source": source, "reference": reference,
                "declared": expected if expected is None else expected[:128],
                "observed": actual[:128],
            })
    failed = {entry["tag"] for entry in conflicts}
    unverified = sorted(METHOD_TAGS.intersection(declared) - checked - failed)
    return {
        "status": "mismatch" if conflicts else "partial" if unverified or not checked or incar is None else "matched",
        "checked": sorted(checked - failed), "echo_only": sorted(echoed - checked - failed),
        "output_agreement": sorted(output_agreement - failed),
        "precision_limited": sorted(rounded),
        **({"abbreviated_fields": abbreviated} if abbreviated else {}),
        "unverified": unverified, "conflicts": conflicts,
        **({"finite_difference_steps": steps} if steps else {}),
    }


def parse_slow_growth_report(
    path: Path, *, coordinate_count: int, coordinate_index: int,
) -> dict[str, Any]:
    """Integrate the selected REPORT cc>/b_m> series as in AIMD-calculation."""
    from itertools import pairwise

    if not 1 <= coordinate_index <= coordinate_count:
        raise ValueError("slow_growth_coordinate_index_out_of_range")
    coordinates: list[float] = []
    mean_forces: list[float] = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0] not in {"cc>", "b_m>"}:
                continue
            if len(fields) < 2:
                raise ValueError("slow_growth_malformed_report_row")
            value = float(fields[1].replace("D", "E").replace("d", "e"))
            if not math.isfinite(value):
                raise ValueError("slow_growth_nonfinite_report_row")
            series = coordinates if fields[0] == "cc>" else mean_forces
            if len(series) >= 100_000:
                raise ValueError("slow_growth_report_row_limit")
            series.append(value)
    if (
        len(coordinates) != len(mean_forces)
        or len(coordinates) % coordinate_count or len(coordinates) < 2 * coordinate_count
    ):
        raise ValueError("slow_growth_unpaired_report_records")
    start = coordinate_index - 1
    x = coordinates[start::coordinate_count]
    y = mean_forces[start::coordinate_count]
    free_energy = [0.0]
    for (x0, y0), (x1, y1) in pairwise(zip(x, y, strict=True)):
        free_energy.append(free_energy[-1] + (x1 - x0) * (y1 + y0) / 2)
    if not all(map(math.isfinite, free_energy)):
        raise ValueError("slow_growth_nonfinite_integral")
    return {
        "status": "review", "method": "AIMD-calculation.blue_moon_trapezoid.v1",
        "source": str(path), "coordinate_index_1based": coordinate_index,
        "coordinate": x, "report_mean_force": y, "relative_free_energy_ev": free_energy,
    }


def harmonic_frequency_correction(energies: list[float], temperature: float) -> dict[str, float]:
    from ase.thermochemistry import HarmonicThermo

    thermo = HarmonicThermo(vib_energies=energies, potentialenergy=0, ignore_imag_modes=False)
    return {
        "zero_point_energy_ev": float(thermo.get_ZPE_correction()),
        "vibrational_entropy_ev_per_k": float(thermo.get_entropy(temperature, verbose=False)),
        "vibrational_internal_energy_ev": float(thermo.get_internal_energy(temperature, verbose=False)),
        "frequency_correction_ev": float(thermo.get_helmholtz_energy(temperature, verbose=False)),
    }


def read_outcar_spectrum(
    outcar: Path, *, summary_out: dict[str, Any] | None = None, capture_frequency_rows: bool = False,
) -> dict[str, Any]:
    """Parse frequency records and validate the execution envelope once."""
    poscar = outcar.parent / "POSCAR"
    consume_summary, get_summary = outcar_collector(
        poscar, history_limit=1, capture_initial_geometry=True,
        capture_frequency_rows=capture_frequency_rows,
    )
    parsed = electronic_and_modes(outcar, observe=consume_summary)
    summary = get_summary()
    if summary_out is not None:
        summary_out.update(summary, **parsed["source"])
    digest = parsed["source"]["source_sha256"]
    if (not summary["completed"] or summary["error_markers"] or summary["nelm_reached"]
            or summary["run_header_count"] > 1 or not parsed["source"]["source_unchanged"]
            or parsed["source"]["truncated"] or not parsed["all_cycles_converged"]):
        raise ValueError("frequency_outcar_incomplete_changed_or_unconverged")
    if summary["frequency_mode_blockers"]:
        raise ValueError(summary["frequency_mode_blockers"][0])
    if pair_issues := summary.get("central_difference_review", {}).get("blockers"):
        raise ValueError(pair_issues[0])
    if conflicts := frequency_frame_conflicts(summary, poscar):
        raise ValueError(conflicts[0])
    return {"outcar": str(outcar), "outcar_sha256": digest, "modes": parsed["modes"],
            "executed_ibrion": summary["ionic_settings"].get("IBRION"), "executed_nions": summary["nions"]}


def outcar_harmonic_thermochemistry(outcar: Path, **settings: Any) -> dict[str, Any]:
    return evaluate_outcar_spectrum(read_outcar_spectrum(outcar), **settings)


def _mode_energy_issue(wavenumber_cm1: float, energy_ev: float) -> str | None:
    """Compare the printed columns, allowing one-decimal meV rounding."""
    from scipy.constants import c, electron_volt, h

    if not math.isfinite(energy_ev) or energy_ev <= 0:
        return "nonpositive_or_nonfinite_frequency_energy"
    converted = abs(wavenumber_cm1) * 100 * c * h / electron_volt
    if not math.isclose(converted, energy_ev, abs_tol=0.00005, rel_tol=1e-5):
        return "frequency_wavenumber_and_mev_disagree"
    return None


def evaluate_outcar_spectrum(
    spectrum: dict[str, Any], *, temperature: float, expected_mode_count: int, transition_state: bool = False,
    temperatures: list[float] | None = None, minimum_frequency_cm1: float | None = None,
    pressure_volume_ev: float | None = None,
) -> dict[str, Any]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature_must_be_positive")
    if temperatures is not None and (
        not 1 <= len(temperatures) <= 64
        or any(not math.isfinite(value) or value <= 0 for value in temperatures)
        or any(left >= right for left, right in pairwise(temperatures))
    ):
        raise ValueError("harmonic_temperatures_must_be_positive_and_increasing")
    if minimum_frequency_cm1 is not None and (
        not math.isfinite(minimum_frequency_cm1) or minimum_frequency_cm1 <= 0
    ):
        raise ValueError("positive_soft_mode_threshold_required")
    modes, digest = spectrum["modes"], spectrum["outcar_sha256"]
    if not modes or [m["index"] for m in modes] != list(range(1, expected_mode_count + 1)):
        raise ValueError("frequency_mode_count_mismatch")
    if any(mode["cm1"] == 0 for mode in modes):
        raise ValueError("zero_frequency_requires_explicit_method")
    for mode in modes:
        if issue := _mode_energy_issue(mode["cm1"], mode["energy_ev"]):
            raise ValueError(issue)
    imaginary = [mode for mode in modes if mode["imaginary"]]
    if len(imaginary) != int(transition_state):
        raise ValueError("unexpected_imaginary_mode_count")
    if minimum_frequency_cm1 is not None and any(
        mode["cm1"] < minimum_frequency_cm1 for mode in modes if not mode["imaginary"]
    ):
        raise ValueError("soft_frequency_modes_require_review")
    energies = [mode["energy_ev"] for mode in modes if not mode["imaginary"]]
    if not energies:
        raise ValueError("positive_frequency_modes_required")
    thermal = harmonic_frequency_correction(energies, temperature)
    if not all(map(math.isfinite, thermal.values())):
        raise ValueError("nonfinite_harmonic_terms")
    result = {
        "status": "computed",
        "model": "ASE.HarmonicThermo.fixed_geometry.v1",
        "temperature_k": temperature,
        "outcar": spectrum["outcar"],
        "outcar_sha256": digest,
        "correction_term": {
            "correction_kind": "thermal",
            "energy_ev": thermal["frequency_correction_ev"],
            "evidence_ref": f"vasp-harmonic:{digest}:{temperature}K",
        },
        "includes_zero_point_energy": True,
        "modes": modes,
        "excluded_imaginary_mode_indices": [mode["index"] for mode in imaginary],
        **thermal,
    }
    if temperatures is not None or pressure_volume_ev is not None:
        rows = []
        for value in temperatures if temperatures is not None else [temperature]:
            terms = thermal if value == temperature else harmonic_frequency_correction(energies, value)
            if not all(map(math.isfinite, terms.values())):
                raise ValueError("nonfinite_harmonic_terms")
            row = {"temperature_k": value, **terms}
            if pressure_volume_ev is not None:
                enthalpy = row["vibrational_internal_energy_ev"] + pressure_volume_ev
                if not math.isfinite(enthalpy):
                    raise ValueError("nonfinite_fixed_cell_enthalpy")
                row["vibrational_internal_energy_plus_pv_ev"] = enthalpy
            rows.append(row)
        result.update(temperature_rows=rows, pressure_volume_ev=pressure_volume_ev,
                      temperature_grid_scope="fixed_geometry_vibrational_partition_function")
    return result


def _read_single_vasp(source: Any) -> Any:
    """Read one VASP structure; ASE types ``read`` as ``Atoms | list[Atoms]``."""
    from ase import Atoms
    from ase.io import read

    atoms = read(source, format="vasp")
    if not isinstance(atoms, Atoms):
        raise ValueError("vasp_structure_must_be_single_image")
    return atoms


def _read_endpoint(text: str) -> Any:
    from ase.io import ParseError

    if not text.strip():
        return None
    try:
        return _read_single_vasp(io.StringIO(text))
    except (ParseError, ValueError, IndexError, KeyError, StopIteration, AssertionError):
        # ASE read_velocities_if_present asserts the row length for each atom.
        # An incomplete CONTCAR does not invalidate independently read energies.
        return None


def _atom_index(value: Any, error: str) -> int:
    if type(value) is int or (isinstance(value, str) and re.fullmatch(r"[0-9]+", value)):
        return int(value) - 1
    raise ValueError(error)


def _pair_indices(rule: JsonDict, *, hydrogen: bool = False) -> tuple[int, int]:
    keys = ("h_1based", "owner_1based") if hydrogen else ("i_1based", "j_1based")
    error = "hydrogen_owner_index_invalid" if hydrogen else "bond_atom_index_invalid"
    if not isinstance(rule, dict):
        raise ValueError(error)
    return _atom_index(rule.get(keys[0]), error), _atom_index(rule.get(keys[1]), error)


def _geometry_tolerance(spec: JsonDict, key: str) -> float:
    raw = spec.get(key, 1e-8)
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key}_invalid") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key}_invalid")
    return value


def _distance_bounds(rule: JsonDict, *, hydrogen: bool = False) -> tuple[float, float]:
    lower, upper = 0 if hydrogen else rule.get("min_ang"), rule.get("max_ang")
    try:
        if lower is None or upper is None or isinstance(lower, bool) or isinstance(upper, bool):
            raise ValueError
        lo, hi = float(lower), float(upper)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("distance_range_invalid") from exc
    if not 0 <= lo <= hi or not math.isfinite(hi):
        raise ValueError("distance_range_invalid")
    # Hydrogen assignments retain the declared upper bound in their output.
    return (lo, hi) if hydrogen else (lo - distance_roundoff(lo), hi + distance_roundoff(hi))


def compare_geometry_text(
    reference: str, current: str, spec: dict[str, Any], *, allow_cell_change: bool = False,
    fixed_geometry: bool = False,
) -> dict[str, Any]:
    import numpy as np
    from ase.geometry import find_mic

    parent = _read_single_vasp(io.StringIO(reference))
    atoms = parent if current == reference else _read_endpoint(current)
    if atoms is None:
        return {"blockers": ["endpoint_structure_unreadable"]}
    cell_tol = _geometry_tolerance(spec, "cell_tolerance_ang")
    frozen_tol = _geometry_tolerance(spec, "frozen_tolerance_ang")
    blockers: list[str] = []
    mobile = poscar_mask_text(reference, project_lattice=True)
    if parent is not atoms and mobile != poscar_mask_text(current, project_lattice=True):
        blockers.append("selective_dynamics_mask_changed")
    if parent.get_chemical_symbols() != atoms.get_chemical_symbols():
        return {"blockers": ["structure_species_or_order_changed"]}
    if any(not math.isfinite(cell.volume) or cell.volume <= 0 for cell in (parent.cell, atoms.cell)):
        return {"blockers": ["structure_cell_invalid"]}
    if not allow_cell_change and not np.allclose(
        parent.cell, atoms.cell, atol=cell_tol, rtol=0
    ):
        return {"blockers": ["structure_cell_changed"]}
    if not np.isfinite(atoms.positions).all() or not np.isfinite(parent.positions).all():
        return {"blockers": ["structure_coordinates_nonfinite"]}
    # VASP fixes direct coordinates. In a skew cell the shortest image of
    # an allowed translation can contain an entire *frozen* lattice vector.
    # Remove mobile components first, then wrap only the frozen sublattice.
    delta = atoms.get_scaled_positions(wrap=False) - parent.get_scaled_positions(wrap=False)
    if fixed_geometry:
        motion = image_distances(delta @ atoms.cell.array, atoms.cell)
        if np.max(motion) > 2e-5:
            blockers.append("static_input_geometry_mismatch")
    frozen = np.logical_not(mobile)
    frozen_motion = 0.0
    for axes in np.unique(frozen, axis=0):
        if not axes.any():
            continue
        selected = delta[np.all(frozen == axes, axis=1)]
        forbidden = (selected * axes) @ atoms.cell.array
        _, distances_ang = find_mic(forbidden, atoms.cell, pbc=axes)  # type: ignore[no-untyped-call]
        frozen_motion = max(frozen_motion, float(distances_ang.max()))
    if frozen_motion > frozen_tol:
        blockers.append("frozen_parent_coordinates_changed")
    parent_mapping = spec.get("frozen_parent_map") or []
    if spec.get("frozen_parent_path") or spec.get("frozen_parent_text"):
        if not isinstance(parent_mapping, list):
            raise ValueError("explicit_frozen_parent_atom_mapping_required")
        if not parent_mapping:
            blockers.append("explicit_frozen_parent_atom_mapping_required")
        mother = _read_single_vasp(
            io.StringIO(spec["frozen_parent_text"])
            if spec.get("frozen_parent_text") else spec["frozen_parent_path"]
        )
        if not np.allclose(
            mother.cell, atoms.cell, atol=cell_tol, rtol=0
        ):
            blockers.append("frozen_mother_cell_changed")
        mapped_parent: set[int] = set()
        mapped_current: set[int] = set()
        for pair in parent_mapping:
            error = "frozen_parent_atom_mapping_invalid"
            if not isinstance(pair, dict):
                raise ValueError(error)
            i = _atom_index(pair.get("parent_1based"), error)
            j = _atom_index(pair.get("current_1based"), error)
            if (
                min(i, j) < 0
                or i >= len(mother)
                or j >= len(atoms)
                or mother[i].symbol != atoms[j].symbol
                or i in mapped_parent or j in mapped_current
            ):
                raise ValueError("frozen_parent_atom_mapping_invalid")
            mapped_parent.add(i)
            mapped_current.add(j)
            _, motion = find_mic(  # type: ignore[no-untyped-call]
                atoms.positions[j] - mother.positions[i], mother.cell, pbc=True
            )
            if not np.isfinite(motion) or float(motion) > frozen_tol:
                blockers.append(f"frozen_mother_coordinate_changed:{j + 1}")
    elif parent_mapping:
        blockers.append("frozen_parent_reference_missing")
    # Physical periodicity applies to chemistry, not to the earlier checks
    # that POSCAR, CONTCAR and the VASP frame describe the same simulation cell.
    pbc = surface_periodicity(spec)
    distances: list[dict[str, Any]] = []
    bonds = spec.get("bonds", [])
    if not isinstance(bonds, list) or not isinstance(spec.get("hydrogen_owners", []), list):
        raise ValueError("endpoint_checks_must_be_lists")
    pairs = [_pair_indices(rule) for rule in bonds]
    for i, j in pairs:
        if i == j or min(i, j) < 0 or max(i, j) >= len(atoms):
            raise ValueError("bond_atom_index_invalid")
    if pairs:
        first, second = np.asarray(pairs).T
        before = image_distances(parent.positions[second] - parent.positions[first], parent.cell, pbc=pbc)
        after = before if parent is atoms else image_distances(
            atoms.positions[second] - atoms.positions[first], atoms.cell, pbc=pbc
        )
    for n, (i, j) in enumerate(pairs):
        rule = bonds[n]
        distance, initial = float(after[n]), float(before[n])
        lo, hi = _distance_bounds(rule)
        if lo <= initial <= hi and distance > hi:
            state = "broken"
        elif initial > hi and lo <= distance <= hi:
            state = "formed"
        elif lo <= distance <= hi and lo <= initial <= hi:
            state = "retained"
        else:
            state = "out_of_range"
        distances.append({**rule, "distance_ang": distance, "initial_distance_ang": initial, "state": state})
        if state != "retained":
            blockers.append(f"chemical_bond_changed:{i + 1}:{j + 1}")
    owners = []
    assigned: set[int] = set()
    for rule in spec.get("hydrogen_owners", []):
        h, owner = _pair_indices(rule, hydrogen=True)
        if min(h, owner) < 0 or max(h, owner) >= len(atoms) or atoms[h].symbol != "H" or h == owner:
            raise ValueError("hydrogen_owner_index_invalid")
        if h in assigned:
            raise ValueError("duplicate_hydrogen_owner_rule")
        assigned.add(h)
        _, upper = _distance_bounds(rule, hydrogen=True)
        owners.append((h, owner, upper))
    assignments = list(hydrogen_assignments(parent, atoms, owners, pbc=pbc))
    for assignment in assignments:
        if assignment["state"] == "ambiguous":
            blockers.append(f"hydrogen_owner_ambiguous:{assignment['h_1based']}")
        elif assignment["state"] != "retained":
            blockers.append(f"hydrogen_owner_changed:{assignment['h_1based']}")
    result: JsonDict = {
        "blockers": blockers,
        "frozen_max_displacement_ang": frozen_motion,
        "bonds": distances,
        "hydrogen_assignments": assignments,
    }
    if "surface_contact" in spec:
        contact = surface_contacts(parent, atoms, spec)
        result["surface_contact"] = contact
        if contact["state"] not in {"retained", "declared_equivalent"}:
            blockers.append("surface_contact_" + contact["state"])
        if contact.get("internal_graph_connected") is False:
            blockers.append("incomplete_adsorbate_checks")
    return result


def align_endpoint(final: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Compare a mapped candidate to CONTCAR, translating only by the stable slab drift."""
    import numpy as np

    config = spec["endpoint_alignment"]
    text = config["candidate_poscar"]
    candidate = _read_single_vasp(io.StringIO(text))
    dft = _read_single_vasp(io.StringIO(final))
    n = len(dft)

    def indices(name: str) -> Any:
        ids = config[name]
        if (
            not ids
            or any(type(i) is not int or not 1 <= i <= n for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("endpoint_alignment_invalid_indices:" + name)
        return np.asarray(ids) - 1

    order = indices("candidate_indices_in_dft_order_1based")
    stable = indices("stable_substrate_1based")
    ads = indices("adsorbate_indices_1based")
    limit = float(config["max_stable_residual_ang"])
    normal = np.asarray(config["surface_normal"], dtype=float)
    cell_tol = _geometry_tolerance(spec, "cell_tolerance_ang")
    if (
        len(candidate) != n
        or len(order) != n
        or set(stable) & set(ads)
        or not math.isfinite(limit)
        or limit < 0
        or normal.shape != (3,)
        or not 0 < np.linalg.norm(normal) < math.inf
        or not np.array_equal(candidate.numbers[order], dft.numbers)
        or not np.array_equal(np.asarray(poscar_mask_text(text, project_lattice=True))[order],
                              poscar_mask_text(final, project_lattice=True))
        or not np.allclose(candidate.cell, dft.cell, atol=cell_tol, rtol=0)
        or not np.isfinite([candidate.positions, dft.positions]).all()
    ):
        raise ValueError("endpoint_alignment_mapping_cell_or_constraint_invalid")
    normal = normal / np.linalg.norm(normal)
    pbc = surface_periodicity(spec)
    delta = candidate.positions[order] - dft.positions
    # Unwrap all support shifts relative to one shift before averaging. An
    # absolute MIC per atom can cancel a drift close to half a lattice vector.
    anchor = delta[stable[0]]
    relative, _ = endpoint_images(delta[stable] - anchor, dft.cell, pbc=pbc)
    shift = anchor + relative.mean(axis=0)
    offsets, distance = endpoint_images(delta - shift, dft.cell, pbc=pbc)
    residual = float(distance[stable].max())
    result = {
        "method": "ASE.MIC.stable_substrate_translation.v1",
        "candidate_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "parameters": {k: v for k, v in config.items() if k != "candidate_poscar"},
        **({"periodic_boundary_flags": pbc} if pbc is not None else {}),
        "translation_removed_ang": shift.tolist(),
        "max_stable_residual_ang": residual,
        "dissociation_agreement": "not_evaluated",
    }
    if residual > limit:
        return {**result, "status": "not_evaluated", "reason": "stable_substrate_deformed"}
    drift = np.average(offsets[ads], axis=0, weights=dft.get_masses()[ads])
    height = float(drift @ normal)
    groups = {
        "all": np.arange(n),
        "adsorbate": ads,
        "stable_substrate": stable,
        "substrate": np.setdiff1d(np.arange(n), ads),
    }
    bonds = []
    for rule in spec.get("bonds", []):
        i, j = _pair_indices(rule)
        if i == j or min(i, j) < 0 or max(i, j) >= n:
            raise ValueError("bond_atom_index_invalid")
        candidate_bond = candidate.positions[order[j]] - candidate.positions[order[i]]
        dft_bond = dft.positions[j] - dft.positions[i]
        a = float(image_distances(candidate_bond[None, :], candidate.cell, pbc=pbc)[0])
        b = float(image_distances(dft_bond[None, :], dft.cell, pbc=pbc)[0])
        lo, hi = _distance_bounds(rule)
        bonds.append(
            {
                **rule,
                "candidate_ang": a,
                "dft_ang": b,
                "error_ang": a - b,
                "candidate_in_range": lo <= a <= hi,
                "dft_in_range": lo <= b <= hi,
            }
        )
    return {
        **result,
        "status": "compared",
        "bonds": bonds,
        "rmsd_ang": {k: float(np.sqrt(np.mean(distance[g] ** 2))) for k, g in groups.items()},
        "height_error_ang": height,
        "lateral_displacement_ang": float(np.linalg.norm(drift - height * normal)),
        "scope": "Candidate minus DFT, mass-weighted MIC displacement. Independent labels required for site and dissociation accuracy.",
    }


def incar_values(text: str, *, conflicts: set[str] | None = None) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        for entry in re.split(";", re.split(r"[#!]", line, maxsplit=1)[0]):
            if "=" in entry:
                key, value = entry.split("=", 1)
                tag = key.strip().upper()
                if (conflicts is not None and tag in METHOD_TAGS and tag in result
                        and not outcar_method_setting_matches(tag, result[tag], value.strip())):
                    conflicts.add(tag)
                result[tag] = value.strip()
    return result


def variable_cell(values: dict[str, str]) -> bool:
    """ISIF 3 through 8 permit changes to cell shape or volume."""
    return values.get("ISIF") in {"3", "4", "5", "6", "7", "8"}


def relaxation_overrides(arguments: dict[str, Any]) -> dict[str, int]:
    if "incar_overrides" not in arguments:
        return {}
    updates = arguments["incar_overrides"]
    if not isinstance(updates, dict) or not updates or set(updates) - {"IBRION", "NSW"}:
        raise ValueError("recovery_requires_IBRION_or_NSW")
    for tag, value in updates.items():
        if type(value) is not int or value < 1 or (tag == "IBRION" and value > 3):
            raise ValueError("invalid_relaxation_override:" + tag)
    if arguments.get("electronic_restart_mode"):
        raise ValueError("geometry_override_conflicts_with_electronic_restart")
    return updates


def adjust_relaxation_incar(raw: bytes, updates: dict[str, int]) -> tuple[bytes, dict[str, Any]]:
    """Patch only explicit integer tokens. Also shipped to the cluster helper."""
    if not updates:
        return raw, {}
    text = raw.decode("utf-8")
    if re.search(r"\\\s*(?:[#!].*)?$", text, re.MULTILINE):
        raise ValueError("recovery_multiline_incar_not_supported")
    seen = {}
    edits = []
    for match in re.finditer(r"[#!][^\r\n]*|[^;#!\r\n]+", text):
        field = match.group()
        key, sep, value = field.partition("=")
        tag = key.strip().upper()
        if not sep or tag not in ("IBRION", "NSW"):
            continue
        if tag in seen or not re.fullmatch(r"[+-]?[0-9]+", value.strip()):
            raise ValueError("ambiguous_recovery_incar:" + tag)
        seen[tag] = int(value)
        if tag in updates:
            end = match.start() + len(field.rstrip())
            edits.append((end - len(value.strip()), end, str(updates[tag])))
    for start, end, token in reversed(edits):
        text = text[:start] + token + text[end:]
    newline = "\r\n" if "\r\n" in text else "\n"
    for tag in ("IBRION", "NSW"):
        if tag in updates and tag not in seen:
            if not text.endswith(("\n", "\r")):
                text += newline
            text += tag + " = " + str(updates[tag]) + newline
    effective = incar_values(text)
    if (int(effective.get("NSW", 0)) < 1 or int(effective.get("IBRION", 0)) not in (1, 2, 3)
            or int(effective.get("IMAGES", 0)) != 0):
        raise ValueError("recovery_requires_explicit_relaxation_settings")
    changes = {tag: {"before": seen.get(tag), "after": int(effective[tag])} for tag in updates}
    if any(changes[tag]["after"] != value for tag, value in updates.items()):
        raise ValueError("recovery_incar_readback_mismatch")
    return text.encode("utf-8"), changes


def render_incar_stage(text: str, updates: dict[str, Any]) -> str:
    values = incar_values(text)
    for key, value in updates.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key) or any(
            c in str(value) for c in "\r\n;#!"
        ):
            raise ValueError("stage_incar_override_invalid")
        values[key.upper()] = str(value)
    return "\n".join(f"{key} = {value}" for key, value in values.items()) + "\n"


def _electronic_collector(
    observe: Callable[[str], None] | None = None,
) -> tuple[Callable[[str], None], Callable[[JsonDict], JsonDict]]:
    sigma = None
    cycles = ElectronicCycleTracker()
    modes: dict[int, dict[str, Any]] = {}

    def consume(text: str) -> None:
        nonlocal cycles, sigma
        if observe is not None:
            observe(text)
        for line in text.splitlines():
            if not line.strip(" \t0123456789.+-EeDd"):
                continue
            if "vasp." in line and re.match(r"^\s*vasp\.\d", line):
                cycles = ElectronicCycleTracker()
                modes.clear()
                sigma = None
            if ("TOTEN" in line or "FREE ENERGIE OF THE ION-ELECTRON SYSTEM" in line
                    or ("Iteration" in line and cycles.ITERATION.search(line))):
                sigma = None
            cycles.consume_line(line)
            if "sigma->0" not in line and "f" not in line:
                continue
            for energy in _SIGMA_ENERGY_RECORD.finditer(line):
                # A malformed final sigma record invalidates the old value;
                # neither its numeric prefix nor TOTEN may replace this energy.
                sigma = _finite_outcar_energy_number(line[energy.end() :].strip())
            if re.match(r"^\s*\d+\s+f(?:/i)?\s*=", line):
                mode = re.fullmatch(
                    r"\s*(\d+)\s+(f(?:/i)?)\s*=\s*[+\-\d.Ee]+\s+THz\b.*?"
                    r"\s([+\-\d.Ee]+)\s+cm-1\s+([+\-\d.Ee]+)\s+meV\s*", line
                )
                if not mode:
                    raise ValueError("invalid_frequency_mode_record")
                index = int(mode[1])
                if index in modes:
                    raise ValueError("duplicate_frequency_mode_index")
                modes[index] = {
                    "index": index,
                    "imaginary": mode[2] == "f/i" or float(mode[3]) < 0,
                    "cm1": float(mode[3]),
                    "energy_ev": float(mode[4]) / 1000,
                }

    def snapshot(source: JsonDict) -> JsonDict:
        return {**cycles.result(), "energy_sigma0_ev": sigma, "source": source,
                "modes": [modes[key] for key in sorted(modes)]}

    return consume, snapshot


def electronic_and_modes(path: Path, *, observe: Any = None) -> dict[str, Any]:
    consume, snapshot = _electronic_collector(observe)
    return snapshot(scan_text_log(path, consume))


def frequency_frame_conflicts(summary: JsonDict, poscar: Path) -> list[str]:
    """Reject contradictory local evidence, not standalone historical spectra."""
    observed = summary.get("initial_geometry") or {}
    if not summary.get("frequency_mode_count") or not any(v is not None for v in observed.values()):
        return []
    if not poscar.is_file():
        return []
    if poscar.is_symlink():
        return ["frequency_parent_executed_geometry_unavailable"]
    from ase.io import ParseError

    try:
        return frequency_reference_blockers(observed, poscar.read_text(encoding="utf-8"))
    except (ParseError, OSError, ValueError, IndexError, KeyError, StopIteration, AssertionError):
        return ["frequency_parent_executed_geometry_unavailable"]


def frequency_reference_blockers(observed: JsonDict, poscar: str) -> list[str]:
    """Check the undisplaced geometry only. The last force block can be a displacement."""
    import numpy as np

    atoms = _read_single_vasp(io.StringIO(poscar))
    cell, positions = observed.get("cell_ang"), observed.get("positions_direct")
    blockers = []
    # Compare ordered ions, allowing separate blocks of the same element.
    if blocks := observed.get("species_blocks"):
        symbols = atoms.get_chemical_symbols()
        if sum(n for _, n in blocks) != len(symbols) or symbols != [
            name for name, count in blocks for _ in range(count)
        ]:
            blockers.append("frequency_parent_executed_species_mismatch")
    if cell is not None and (
        np.shape(cell) != (3, 3) or not np.allclose(cell, atoms.cell, atol=2e-5, rtol=0)
    ):
        blockers.append("frequency_parent_executed_lattice_mismatch")
    if positions is not None:
        if np.shape(positions) != (len(atoms), 3) or not np.isfinite(positions).all():
            blockers.append("frequency_parent_executed_geometry_unavailable")
        else:
            distances = image_distances(np.asarray(positions) @ atoms.cell - atoms.positions, atoms.cell)
            if not np.isfinite(distances).all() or np.max(distances) > 2e-5:
                blockers.append("frequency_parent_executed_positions_mismatch")
    return blockers


def _check_relaxation_geometry(
    step: dict[str, Any], original: str, final: str, *, allow_cell_change: bool
) -> list[str]:
    import numpy as np

    atoms = _read_endpoint(final)
    if atoms is None or not math.isfinite(atoms.cell.volume) or atoms.cell.volume <= 0:
        step.pop("positions_ang", None)
        step.pop("input_positions_direct", None)
        return ["relaxation_final_force_geometry_unavailable"]
    inputs = _read_single_vasp(io.StringIO(original))
    blockers = []
    # Native OUTCAR prints force positions to five decimal places in angstroms.
    tolerance = 2e-5
    step["position_tolerance_ang"] = tolerance
    input_cell = step.get("input_cell_ang")
    if input_cell is None:
        step["input_cell_matches"] = None
    else:
        step["input_cell_matches"] = bool(np.allclose(input_cell, inputs.cell, atol=tolerance, rtol=0))
        if not step["input_cell_matches"]:
            blockers.append("relaxation_outcar_input_cell_mismatch")
    input_positions = step.pop("input_positions_direct")
    step["input_geometry_matches"] = None
    if input_positions is not None:
        if len(input_positions) != len(inputs):
            blockers.append("relaxation_outcar_input_geometry_incomplete")
        else:
            initial_distances = image_distances(
                np.asarray(input_positions) @ inputs.cell - inputs.positions,
                inputs.cell,
            )
            step["input_geometry_matches"] = bool(np.max(initial_distances) <= tolerance)
            if not step["input_geometry_matches"]:
                blockers.append("relaxation_outcar_input_geometry_mismatch")
    cell = step.get("cell_ang")
    if cell is None:
        step["cell_source"] = "CONTCAR"
    else:
        step["cell_source"] = "OUTCAR"
        if not np.allclose(cell, atoms.cell, atol=tolerance, rtol=0):
            blockers.append("relaxation_final_force_cell_mismatch")
    if allow_cell_change and (cell is None or not step["cell_from_force_iteration"]):
        blockers.append("relaxation_final_outcar_cell_missing")

    positions = step.pop("positions_ang")
    if len(positions) != len(atoms) or not np.isfinite(atoms.positions).all():
        return [*blockers, "relaxation_final_force_geometry_unavailable"]
    distances = image_distances(np.asarray(positions) - atoms.positions, atoms.cell)
    atom_index = int(np.argmax(distances))
    step["max_position_delta_ang"] = float(distances[atom_index])
    step["max_position_delta_atom_1based"] = atom_index + 1
    if distances[atom_index] > tolerance:
        blockers.append("relaxation_final_force_geometry_mismatch")
    return blockers


def terminal_geometry_review(
    outcar: JsonDict, step: JsonDict, incar: dict[str, str], original: str, final: str,
    *, log: OutcarSettings, method_check: JsonDict,
) -> JsonDict | None:
    """Only a terminal ionic stop ties CONTCAR to the evaluated force table.

    An interrupted or step-limited optimizer may have proposed a new geometry.
    Never reject that trial merely for differing from its preceding force frame.
    """
    settings = outcar.get("ionic_settings") or {}
    optimizer = settings.get("IBRION", incar.get("IBRION"))
    # A sparse archive may still contain a complete table followed by the
    # optimizer's stop marker. Expose contradictions, never infer success.
    unnumbered = not step.get("force_table_is_final")
    if (
        not outcar.get("completed") or not outcar.get("source_unchanged")
        or outcar.get("truncated") or outcar.get("run_header_count", 0) > 1
        or not step.get("ionic_accuracy_reached") or not step.get("force_table_complete")
        or (unnumbered and (step.get("ionic_iteration") is not None or outcar.get("last_ionic_iteration") is not None))
        or (optimizer is not None and str(optimizer) not in {"1", "2", "3"})
        or str(settings.get("NSW", incar.get("NSW"))) == "0" or "IMAGES" in incar
    ):
        return None
    frame = dict(step)
    health = outcar.get("trajectory_health") or {}
    segments = health.get("segments") or []
    # INCAR can have been replaced since the run. Only a native parameter
    # bound to the evaluated segment can explain a change of lattice.
    observed = log.parameters.get("ISIF") if (
        log.unique_native_isif and outcar.get("run_header_count") == 1 and not unnumbered
        and len(segments) == 1 and health.get("current_segment_has_frames")
        and not segments[0].get("discontinuities")
        and segments[0]["parameters"].get("ISIF") == log.parameters.get("ISIF")
    ) else None
    conflict = any(row["tag"] == "ISIF" for row in method_check["conflicts"])
    try:
        variable = observed is not None and variable_cell(log.parameters)
        require_frame_cell = variable or (observed is None and variable_cell(incar))
        if require_frame_cell and not frame.get("cell_from_force_iteration"):
            frame["cell_ang"] = None
        issues = compare_geometry_text(original, final, {}, allow_cell_change=variable)["blockers"]
        issues.extend(_check_relaxation_geometry(frame, original, final, allow_cell_change=require_frame_cell))
    except (ValueError, IndexError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ArithmeticError):
        issues = ["relaxation_final_force_geometry_unavailable"]
    if conflict:
        issues.append("effective_setting_mismatch:ISIF")
    if observed is None and "structure_cell_changed" in issues:
        issues.append("relaxation_cell_policy_unverified")
    if (unnumbered or optimizer is None) and not any(
        b in {"relaxation_final_force_geometry_mismatch", "relaxation_final_force_cell_mismatch"}
        for b in issues
    ):
        return None
    return {
        "status": "needs_review" if issues else "matched",
        "blockers": issues,
        "cell_policy": {"declared_isif": incar.get("ISIF"), "outcar_segment_isif": observed},
        **{key: frame.get(key) for key in (
            "ionic_iteration", "force_table_line", "cell_source", "position_tolerance_ang",
            "max_position_delta_ang", "max_position_delta_atom_1based",
        )},
    }


def static_mode_blockers(settings: JsonDict, source: str) -> list[str]:
    return [
        f"static_{source}_setting_mismatch:{key}"
        for key, value in (("NSW", 0), ("IBRION", -1))
        if key in settings and settings[key] != value
    ]


def static_output_alignment(outcar: JsonDict, oszicar: JsonDict) -> list[str]:
    """Compare single-point evidence across project and diagnostic parsers."""
    issues = static_mode_blockers(outcar.get("ionic_settings") or {}, "outcar")
    if ((outcar.get("trajectory_health") or {}).get("kpoints") or {}).get("status") == "mismatch":
        issues.append("outcar_kpoints_mismatch")
    if (outcar.get("electronic_cycles") or {}).get("cycles", 0) > 1:
        issues.append("static_outcar_step_count_mismatch")
    rows = oszicar.get("ionic_steps") or []
    if oszicar.get("ionic_step_count", 0) > 1 or (rows and rows[-1]["step"] != 1):
        issues.append("static_oszicar_step_count_mismatch")
    # OSZICAR prints fewer significant digits than OUTCAR.
    free = oszicar.get("last_free_energy")
    if oszicar.get("ionic_step_count") and free is None:
        issues.append("oszicar_last_free_energy_invalid")
    issues.extend(oszicar_conflicts(outcar, rows[-1] if rows else {"free_energy": free}))
    if oszicar.get("ionic_step_count") and oszicar.get("pending_electronic_steps"):
        issues.append("oszicar_newer_electronic_cycle_pending")
    last = oszicar.get("last_electronic_step")
    if oszicar.get("electronic_step_count") and not last:
        issues.append("oszicar_last_electronic_step_invalid")
    if last and outcar.get("last_electronic_iteration") and last["iteration"] != outcar["last_electronic_iteration"]:
        issues.append("static_oszicar_electronic_step_mismatch")
    return issues


def _collected_static_scf(data: JsonDict, values: dict[str, str], blockers: list[str]) -> None:
    last = data["last_electronic_step"]
    if data["blockers"] or not last:
        blockers.append("static_oszicar_cycle_unverified")
    else:
        ediff = _finite_outcar_energy_number(values.get("EDIFF", "").upper().replace("D", "E"))
        if last["iteration"] != data["last_cycle_iterations"]:
            blockers.append("static_oszicar_electronic_step_mismatch")
        if ediff and ediff > 0 and max(abs(last["delta_energy_ev"]), abs(last["delta_eigenvalue_ev"])) >= ediff:
            blockers.append("static_oszicar_ediff_not_satisfied")


def _check_static_execution(
    poscar: str, geometry: JsonDict, summary: JsonDict,
    xml: JsonDict | None,
) -> list[str]:
    """Bind a single-point energy to the input structure, even for nearly degenerate runs."""
    import numpy as np

    blockers = []
    step = summary.pop("final_ionic_step")
    settings = summary["ionic_settings"]
    parameters = (xml or {}).get("executed_ionic_settings", {})
    blockers.extend(static_mode_blockers(parameters, "vasprun"))
    # Older summaries can lack both an effective mode and the original structure.
    # Never use a companion CONTCAR as a replacement for the actual static input.
    geometry["static_outcar_max_position_delta_ang"] = None
    if step and ("NSW" in settings or "IBRION" in settings or step.get("input_positions_direct") is not None):
        if not step["force_table_complete"] or not step["force_table_is_final"]:
            blockers.append("static_final_force_geometry_unavailable")
        else:
            errors = _check_relaxation_geometry(step, poscar, poscar, allow_cell_change=False)
            blockers.extend(error.replace("relaxation_", "static_", 1) for error in errors)
            geometry["static_outcar_max_position_delta_ang"] = step.get("max_position_delta_ang")
    if not xml:
        return blockers
    if xml["calculation_count"] != 1:
        blockers.append("static_vasprun_step_count_mismatch")
    atoms = _read_single_vasp(io.StringIO(poscar))
    if xml["ordered_species"] is not None and xml["ordered_species"] != atoms.get_chemical_symbols():
        blockers.append("static_vasprun_species_mismatch")
    frame = xml["last_complete_ionic_frame"]
    if frame["electronic_steps"] and frame["electronic_steps"] != summary["last_electronic_iteration"]:
        blockers.append("static_vasprun_electronic_step_mismatch")
    cell = frame["cell_angstrom"]
    if cell is not None and (np.shape(cell) != (3, 3) or not np.allclose(cell, atoms.cell, atol=2e-5, rtol=0)):
        blockers.append("static_vasprun_cell_mismatch")
    positions = frame["fractional_positions"]
    if positions is not None and (
        np.shape(positions) != atoms.positions.shape
        or np.max(image_distances(np.asarray(positions) @ atoms.cell - atoms.positions, atoms.cell)) > 2e-5
    ):
        blockers.append("static_vasprun_geometry_mismatch")
    return blockers


def resolve_scientific_method(spec: dict[str, Any]) -> dict[str, Any] | None:
    if str(spec.get("method_profile")).strip() != "method.vasp.si-static-validation":
        return None
    data = files("chem_compute_vasp").joinpath("si_static_validation_v1.json").read_bytes()
    profile = json.loads(data)
    if str(spec.get("method_version", "")).strip() != profile["version"]:
        raise ValueError("scientific_method_version_unavailable")
    return {**profile, "sha256": hashlib.sha256(data).hexdigest()}


def _relaxation_threshold(spec: JsonDict, ediffg: float | None, source: str) -> tuple[float, str]:
    if "force_threshold_ev_per_ang" not in spec:
        if ediffg is None or ediffg >= 0:
            raise ValueError("force_threshold_required_without_negative_ediffg")
        return -ediffg, source
    threshold = spec["force_threshold_ev_per_ang"]
    if isinstance(threshold, bool):
        raise ValueError("force_threshold_invalid")
    try:
        value = float(threshold)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("force_threshold_invalid") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("force_threshold_invalid")
    return value, "scientific_spec"


def _check_parent_transfer(
    identity: object, reference: Path, child: Path, hashes: dict[str, str], stage: str,
) -> list[str]:
    """Bind both sides of the compiler's transfer, not a freshly rehashed child."""
    if stage not in {"static", "frequency"} or reference.samefile(child):
        return ["parent_structure_source_required"]
    if (not isinstance(identity, dict) or set(identity) != {"source_sha256", "planned_sha256"}
            or not all(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)
                       for value in identity.values())):
        return ["parent_structure_identity_invalid"]
    blockers = []
    if hashes[str(reference)] != identity["source_sha256"]:
        blockers.append("parent_source_sha256_mismatch")
    if hashes[str(child)] != identity["planned_sha256"]:
        blockers.append("child_poscar_sha256_mismatch")
    return blockers


def recovered_force_endpoint(summary: JsonDict, ediffg: float | None) -> bool:
    """Earlier failed electronic steps cannot qualify an energy-difference stop."""
    health = summary.get("trajectory_health") or {}
    return bool(
        ediffg is not None and ediffg < 0 and (summary.get("electronic_cycles") or {}).get("last_cycle_converged")
        and health.get("endpoint_scf_converged") is True and health.get("latest_frame_confirmed")
        and any(segment["nonconverged_steps"] for segment in health.get("segments", []))
    )


def assess_directory(
    directory: Path,
    spec: dict[str, Any],
    *,
    stage: str = "relax",
    input_directory: Path | None = None,
    verify_oszicar: bool | None = None,
    expected_poscar_sha256: str | None = None,
) -> dict[str, Any]:
    if stage not in {"relax", "static", "frequency"}:
        raise ValueError("scientific_stage_invalid")
    if any(not isinstance(spec.get(k), str) or not spec[k].strip() for k in ("method_profile", "method_version")):
        raise ValueError("explicit_method_profile_and_version_required")
    spec = {**spec, "method_profile": spec["method_profile"].strip(), "method_version": spec["method_version"].strip()}
    method = resolve_scientific_method(spec)
    inputs_directory = input_directory if input_directory is not None else directory
    for name, root in (
        ("POSCAR", inputs_directory),
        ("INCAR", inputs_directory),
        ("OUTCAR", directory),
    ):
        if (root / name).is_symlink() or not (root / name).is_file():
            raise ValueError("scientific_input_missing_or_symlink:" + name)
    reference = Path(spec.get("parent_path") or inputs_directory / "POSCAR")
    current = directory / "CONTCAR" if stage == "relax" else inputs_directory / "POSCAR"
    missing_endpoint = stage == "relax" and not current.exists()
    if current.is_symlink() or (not missing_endpoint and not current.is_file()):
        raise ValueError("scientific_input_missing_or_symlink:" + current.name)
    inputs = [reference, inputs_directory / "POSCAR", inputs_directory / "INCAR"]
    if not missing_endpoint:
        inputs.append(current)
    kpoints = inputs_directory / "KPOINTS"
    if kpoints.exists() or kpoints.is_symlink():
        if kpoints.is_symlink() or not kpoints.is_file():
            raise ValueError("scientific_input_missing_or_symlink:KPOINTS")
        inputs.append(kpoints)
    if spec.get("frozen_parent_path"):
        inputs.append(Path(spec["frozen_parent_path"]))
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in dict.fromkeys(inputs)}
    original_poscar = inputs_directory / "POSCAR"
    final = "" if missing_endpoint else current.read_text()
    if stage == "relax" and not missing_endpoint and not final.strip():
        raise ValueError("scientific_output_empty:CONTCAR")
    duplicate_keys: set[str] = set()
    values = incar_values((inputs_directory / "INCAR").read_text(), conflicts=duplicate_keys)
    thresholds = {}
    allow_cell_change = stage == "relax" and variable_cell(values)
    bind_transfer = "parent_structure_identity" in spec
    geometry = compare_geometry_text(
        reference.read_text(), final, spec, allow_cell_change=allow_cell_change,
        fixed_geometry=bind_transfer and stage != "relax",
    )
    if bind_transfer:
        # A site comparison alone permits mobile atoms to move. An inherited
        # single point must reproduce the reviewed endpoint at every site.
        geometry["blockers"] = [
            "parent_input_geometry_mismatch" if item == "static_input_geometry_mismatch" else item
            for item in geometry["blockers"]
        ]
        geometry["blockers"].extend(_check_parent_transfer(
            spec["parent_structure_identity"], reference, original_poscar, hashes, stage,
        ))
    if stage == "relax" and reference != original_poscar:
        # A second reference can add constraints, never replace those in the actual POSCAR.
        actual = compare_geometry_text(original_poscar.read_text(), final, spec,
                                       allow_cell_change=allow_cell_change)
        actual["input_frozen_max_displacement_ang"] = actual.get("frozen_max_displacement_ang")
        actual["additional_reference"] = geometry
        geometry = actual
    if missing_endpoint:
        geometry["blockers"].append("scientific_output_missing:CONTCAR")
    # A child POSCAR compared to itself cannot establish that the intended
    # adsorption site survived the parent relaxation, even with an exact digest.
    endpoint = classify_endpoint(
        geometry, spec, has_site_reference=stage == "relax" or (reference != current and not bind_transfer),
    )
    if "additional_reference" in geometry:
        # Classify each comparison before combining its blockers. A migration
        # before a restart must not turn into an intact final segment.
        extra = classify_endpoint(geometry["additional_reference"], spec)
        lost_before_restart = (
            not endpoint["changes"]
            and endpoint["evidence_gaps"] == ["surface_contact_reference_unbound"]
            and geometry["blockers"] == ["surface_contact_reference_unbound"]
            and extra["classification"] == "desorbed" and not extra["evidence_gaps"]
            and extra["geometry_blockers"] == ["surface_contact_desorbed"]
        )
        geometry["blockers"].extend(extra["geometry_blockers"])
        if lost_before_restart or (
            endpoint["retain_original_label"] is True and extra["retain_original_label"] is not True
        ):
            endpoint = extra
            endpoint["comparison_reference"] = "parent_path"
    comparison_source = original_poscar if stage == "relax" and "comparison_reference" not in endpoint else reference
    endpoint.update(reference_sha256=hashes[str(comparison_source)], source_poscar_sha256=hashes.get(str(current)))
    parent_verified = bind_transfer and not geometry["blockers"]
    if spec.get("vasp_parent_geometry") is not None:
        try:
            parent_geometry(original_poscar.read_bytes(), spec["vasp_parent_geometry"])
            parent_verified = parent_verified or not bind_transfer
        except ValueError as exc:
            parent_verified = False
            geometry["blockers"].append(str(exc))
    # Both observers see exactly the same stable byte stream and source digest.
    log = OutcarSettings()
    consume, electronic_snapshot = _electronic_collector(log.consume)
    identity: JsonDict = {}
    outcar = directory / "OUTCAR"
    initial_stat = outcar.stat()
    summary = stream_outcar_summary(
        outcar, poscar_path=original_poscar, capture_relaxation_step=stage in {"static", "relax"},
        capture_initial_geometry=stage == "frequency",
        require_observed_lattice=allow_cell_change,
        history_limit=1 if stage == "static" else None,
        health_options=spec if stage == "relax" else {} if kpoints in inputs or "KSPACING" in values else None,
        observe=consume, source_out=identity,
    )
    electronic = electronic_snapshot(identity)
    blockers = list(geometry["blockers"])
    prepared_check = None
    if expected_poscar_sha256 is not None:
        observed = hashes[str(original_poscar)]
        prepared_check = {
            "status": "matched" if observed == expected_poscar_sha256 else "mismatch",
            "expected_sha256": expected_poscar_sha256, "observed_sha256": observed,
            "scope": "prepared_local_bundle.POSCAR",
        }
        if observed != expected_poscar_sha256:
            blockers.append("upstream_input_identity_changed:POSCAR")
    warnings: list[str] = []
    if "surface_site_reference_missing" in endpoint["evidence_gaps"]:
        warnings.append("surface_site_reference_missing")
    frame_matches = False
    ionic_converged = None
    if summary["run_header_count"] > 1:
        blockers.append("outcar_multiple_run_headers")
    health = summary.get("trajectory_health") or {}
    if stage != "relax" and health:
        summary[f"{stage}_kpoints"] = summary.pop("trajectory_health")["kpoints"]
    if (health.get("kpoints") or {}).get("status") == "mismatch":
        blockers.append("outcar_kpoints_mismatch")
    if method:
        if stage != method["stage"]:
            blockers.append("scientific_method_stage_mismatch")
        atoms = _read_single_vasp(original_poscar)
        if sorted(set(atoms.get_chemical_symbols())) != method["species"]:
            blockers.append("scientific_method_species_mismatch")
        for tag, expected in method["required_incar"].items():
            if _finite_outcar_energy_number(values.get(tag, "")) != float(expected):
                blockers.append("scientific_method_incar_mismatch:" + tag)
    xml_path = directory / "vasprun.xml"
    require_xml = spec.get("require_vasprun_xml", False)
    if type(require_xml) is not bool:
        raise ValueError("require_vasprun_xml_must_be_boolean")
    if method and method["require_vasprun_xml"]:
        require_xml = True
    xml = {"status": "missing", "required": require_xml}
    parsed_xml = None
    if xml_path.is_symlink() or (xml_path.exists() and not xml_path.is_file()):
        xml["status"] = "invalid"
        blockers.append("vasprun_xml_not_regular_file")
    elif xml_path.is_file():
        parsed_xml = (stream_vasprun_summary(xml_path, ionic_steps=[]) if stage == "static"
                      else stream_vasprun_summary(xml_path))
        complete = bool(
            parsed_xml["status"] == "ok"
            and parsed_xml["source_unchanged"]
            and parsed_xml["xml_root_seen"]
            and parsed_xml["calculation_count"] > 0
        )
        xml.update(
            status="complete" if complete else "invalid",
            source_sha256=parsed_xml["source_sha256"],
            calculation_count=parsed_xml["calculation_count"],
        )
        if not complete:
            if not require_xml and parsed_xml["source_unchanged"]:
                warnings.append("optional_vasprun_xml_incomplete")
            else:
                blockers.append("vasprun_xml_incomplete_or_changed")
        elif stage == "static" and parsed_xml["free_energy_ev"] is not None and summary["free_energy_ev"] is None:
            blockers.append("static_final_vasprun_energy_mismatch")
    elif require_xml:
        blockers.append("vasprun_xml_required")
    complete_xml = parsed_xml if xml["status"] == "complete" else None
    # Only an unbound local assessment may discover a companion beside OUTCAR.
    # A retained collection names its own files even if inputs are in the same directory.
    oszicar = {}
    log_path = directory / "OSZICAR"
    if verify_oszicar or (
        verify_oszicar is None and input_directory == directory
        and (log_path.exists() or log_path.is_symlink())
    ):
        oszicar = read_terminal_oszicar(log_path)
        electronic["oszicar_sha256"] = oszicar["source_sha256"]
        if verify_oszicar and stage == "static":
            _collected_static_scf(oszicar, values, blockers)
    energy_review = terminal_energy_review(
        summary, complete_xml, oszicar, stage, summary.get("last_ionic_iteration") or electronic["cycles"],
    )
    blockers.extend(energy_review["blockers"])
    method_check = check_executed_method(
        values, log, summary["ionic_settings"], complete_xml, duplicate_keys=duplicate_keys,
    )
    for conflict in method_check["conflicts"]:
        tag = conflict["tag"]
        origin = conflict["source"].split(".")[0]
        prefix = "relaxation" if stage == "relax" else stage
        if origin == "incar":
            blockers.append("conflicting_incar_setting:" + tag)
        elif stage == "relax" and origin == "outcar" and tag == "EDIFFG":
            blockers.append("relaxation_ediffg_mismatch")
        else:
            blockers.append(f"{prefix}_{origin}_setting_mismatch:{tag}")
    if method_check["unverified"]:
        warnings.append("settings_not_verified:" + ",".join(method_check["unverified"]))
    if stage == "static":
        blockers.extend(static_output_alignment(summary, oszicar))
        blockers.extend(_check_static_execution(
            final, geometry, summary, complete_xml,
        ))
        frame_matches = geometry["static_outcar_max_position_delta_ang"] is not None and not any(
            b.startswith(("static_final_force_", "static_outcar_input_", "static_vasprun_cell_mismatch",
                          "static_vasprun_geometry_mismatch", "static_vasprun_species_mismatch")) for b in blockers
        )
        if parent_verified and not frame_matches:
            blockers.append("static_parent_geometry_unverified")
    # A companion XML scan can outlast the completed OUTCAR scan.
    final_stat = outcar.stat()
    if not summary["source_unchanged"] or any(
        getattr(initial_stat, field) != getattr(final_stat, field)
        for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    ):
        blockers.append("scientific_output_changed_during_assessment")
    if not summary["completed"] or summary["error_markers"]:
        blockers.append("normal_termination_missing_or_error")
    recovered = False
    if not electronic["last_cycle_converged"]:
        blockers.append("final_electronic_cycle_not_converged")
    if stage in {"static", "frequency"} and (
        electronic["energy_sigma0_ev"] is None or not math.isfinite(electronic["energy_sigma0_ev"])
    ):
        blockers.append("final_static_energy_missing_or_nonfinite")
    if stage == "relax":
        xml_parameters = (complete_xml or {}).get("method_settings", {}).get("parameters", {})
        if "IBRION" in xml_parameters and int_or_none(xml_parameters["IBRION"]) not in {1, 2, 3}:
            blockers.append("relaxation_vasprun_setting_mismatch:IBRION")
        if int_or_none(xml_parameters.get("NSW")) == 0:
            blockers.append("relaxation_vasprun_setting_mismatch:NSW")
        settings = summary["ionic_settings"]
        if "IBRION" in settings and (
            settings["IBRION"] not in {1, 2, 3}
            or ("IBRION" in values and not outcar_scalar_setting_matches(values["IBRION"], str(settings["IBRION"])))
        ):
            blockers.append("relaxation_outcar_setting_mismatch:IBRION")
        if settings.get("NSW") == 0:
            blockers.append("relaxation_outcar_setting_mismatch:NSW")
        observed = {**log.echo, **log.parameters}
        effective = observed.get("EDIFFG", values.get("EDIFFG"))
        source = "OUTCAR.EDIFFG" if "EDIFFG" in observed else "INCAR.EDIFFG"
        if ("EDIFFG" in method_check["precision_limited"] and "EDIFFG" in values
                and effective is not None and not outcar_scalar_setting_matches(values["EDIFFG"], effective)
                and within_print_resolution("EDIFFG", values["EDIFFG"], effective, "outcar.parameters")):
            # A one-digit stopping criterion cannot replace a more precise
            # threshold, e.g. -0.046 printed as -.5E-01.
            effective = values["EDIFFG"]
            source = "INCAR.EDIFFG"
        ediffg = _finite_outcar_energy_number((effective or "").upper().replace("D", "E"))
        threshold, source = _relaxation_threshold(spec, ediffg, source)
        if any(segment["nonconverged_steps"] for segment in health.get("segments", [])):
            # Negative EDIFFG tests the terminal forces. An energy-difference
            # stop, in contrast, also depends on a preceding electronic solve.
            recovered = recovered_force_endpoint(summary, ediffg)
            (warnings if recovered else blockers).append("unconverged_electronic_steps_in_relaxation")
        thresholds = {"force_threshold_ev_per_ang": threshold, "force_threshold_source": source}
        if summary["complete_force_blocks"] > electronic["cycles"]:
            blockers.append("final_force_electronic_cycle_unverified")
        ionic_converged = True
        if effective is not None:
            if ediffg is None:
                raise ValueError("force_threshold_invalid_ediffg")
            stop = ionic_stop_check(ediffg, summary["ionic_stop"], summary)
            blockers.extend(stop["blockers"])
            ionic_converged = not stop["blockers"]
        force = summary["active_max_force_ev_per_ang"]
        step = summary["final_ionic_step"]
        if not any(any(row) for row in poscar_free_mask(original_poscar, project_lattice=True)):
            blockers.append("relaxation_has_no_active_degrees_of_freedom")
            ionic_converged = False
        if (
            force is None
            or force > threshold
            or not step.get("ionic_accuracy_reached")
            or not summary["latest_force_block_complete"]
        ):
            blockers.append("ionic_or_active_force_not_converged")
            ionic_converged = False
        if not step.get("force_table_complete") or not step.get("force_table_is_final"):
            step.pop("positions_ang", None)
            step.pop("input_positions_direct", None)
            blockers.append("relaxation_final_ionic_step_incomplete")
            ionic_converged = False
        else:
            frame_errors = _check_relaxation_geometry(
                step, original_poscar.read_text(), final, allow_cell_change=allow_cell_change
            )
            blockers.extend(frame_errors)
            frame_matches = not frame_errors and not {
                "relaxation_outcar_setting_mismatch:IBRION", "relaxation_outcar_setting_mismatch:NSW",
                "relaxation_vasprun_setting_mismatch:IBRION", "relaxation_vasprun_setting_mismatch:NSW",
            }.intersection(blockers)
            energies = step["energies_ev"]
            energy = energies.get("free_energy_ev")
            if step["energy_footer_count"] != 1 or energy is None:
                blockers.append("relaxation_final_ionic_energy_unverified")
            elif energy != summary["free_energy_ev"] or (
                energies.get("energy_sigma0_ev") != electronic["energy_sigma0_ev"]
            ):
                blockers.append("relaxation_final_outcar_energy_mismatch")
            if parsed_xml is not None and xml["status"] == "complete":
                xml_energy = parsed_xml["free_energy_ev"]
                if step["ionic_iteration"] != parsed_xml["calculation_count"]:
                    blockers.append("relaxation_vasprun_ionic_step_mismatch")
                if xml_energy is None:
                    xml["status"] = "missing_final_energy"
                    (blockers if require_xml else warnings).append("relaxation_final_vasprun_energy_missing")
    thermochemistry = None
    if stage == "frequency":
        initial = summary.pop("initial_geometry")
        geometry_errors = frequency_reference_blockers(initial, final)
        blockers.extend(geometry_errors)
        geometry["frequency_reference_verified"] = (
            not geometry_errors and initial["cell_ang"] is not None and initial["positions_direct"] is not None
        )
        frame_matches = geometry["frequency_reference_verified"]
        if parent_verified and not frame_matches:
            blockers.append("frequency_parent_geometry_unverified")
        if not geometry_errors and not geometry["frequency_reference_verified"]:
            warnings.append("frequency_reference_geometry_unverified")
        blockers.extend(summary["frequency_mode_blockers"])
        if values.get("IBRION") != "5":
            blockers.append("local_frequency_requires_ibrion_5")
        mask = poscar_free_mask(inputs_directory / "POSCAR", project_lattice=True)
        try:
            check_hessian_subspace(mask, _read_single_vasp(original_poscar).cell, values.get("IBRION"))
        except ValueError as exc:
            blockers.append(str(exc))
        expected = sum(sum(row) for row in mask)
        if not expected or len(electronic["modes"]) != expected:
            blockers.append("frequency_mode_count_mismatch")
        nfree = int_or_none(values.get("NFREE", "2"))
        if nfree not in (2, 4):
            blockers.append("frequency_invalid_nfree")
        elif not electronic["all_cycles_converged"] or electronic["cycles"] < 1 + nfree * expected:
            blockers.append("frequency_displacement_cycles_incomplete")
        policy = spec["small_imaginary_policy"]
        if policy not in {"reject", "absolute_below_threshold"}:
            raise ValueError("imaginary_policy_invalid")
        maximum = float(spec["small_imaginary_threshold_cm1"])
        temperature = float(spec["temperature_k"])
        if (
            not math.isfinite(temperature)
            or temperature <= 0
            or not math.isfinite(maximum)
            or maximum < 0
        ):
            raise ValueError("thermochemistry_profile_invalid")
        energies, corrections = [], []
        for mode in electronic["modes"]:
            if not all(math.isfinite(mode[key]) for key in ("cm1", "energy_ev")):
                blockers.append("frequency_mode_nonfinite")
                continue
            energy = mode["energy_ev"]
            if mode["imaginary"]:
                energy = abs(energy)
                if policy == "reject" or abs(mode["cm1"]) > maximum:
                    blockers.append("imaginary_mode_rejected")
                corrections.append({**mode, "policy": policy, "used_energy_ev": energy})
            if energy == 0:
                blockers.append("zero_frequency_requires_explicit_method")
            elif issue := _mode_energy_issue(mode["cm1"], energy):
                blockers.append(issue)
            energies.append(energy)
        if not blockers:
            thermal = harmonic_frequency_correction(energies, temperature)
            thermochemistry = {
                **thermal,
                "includes_zero_point_energy": True,
                "correction_term": {
                    "correction_kind": "thermal",
                    "energy_ev": thermal["frequency_correction_ev"],
                    "evidence_ref": f"vasp-harmonic:{electronic['source']['source_sha256']}:{temperature}K",
                },
                "temperature_k": temperature,
                "imaginary_corrections": corrections,
                "model": "ASE.HarmonicThermo.adsorbate",
                "expected_modes": expected,
            }
    if any(
        hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
        for path, digest in hashes.items()
    ):
        blockers.append("scientific_geometry_or_parameters_changed")
        thermochemistry = None
    comparison = {}
    if "endpoint_alignment" in spec:
        if stage != "relax":
            raise ValueError("endpoint_alignment_requires_relaxation")
        if "endpoint_structure_unreadable" not in blockers:
            comparison["endpoint_alignment"] = {
                **align_endpoint(final, spec), "dft_gate_passed": not blockers
            }
    stable = (
        summary["source_unchanged"] and "scientific_output_changed_during_assessment" not in blockers
        and "scientific_geometry_or_parameters_changed" not in blockers and summary["run_header_count"] <= 1
    )
    readable = bool(stable and electronic["energy_sigma0_ev"] is not None
                    and math.isfinite(electronic["energy_sigma0_ev"]))
    frame_matches = bool(frame_matches and stable and "bonds" in geometry)
    electronic_converged = bool(
        electronic["last_cycle_converged"] and (electronic["all_cycles_converged"] or recovered)
        and "unconverged_electronic_steps_in_relaxation" not in blockers
    )
    eligible = bool(
        not blockers and readable and stage != "frequency" and frame_matches and electronic_converged
        and endpoint["retain_original_label"] is True
    )
    return {
        "status": "accepted" if not blockers else "blocked",
        "blockers": sorted(set(blockers)),
        "warnings": warnings,
        "result_readable": readable,
        "terminal_energy_review": energy_review,
        "original_species_status": endpoint["original_species_status"],
        "retain_original_label": endpoint["retain_original_label"],
        "endpoint_identity": endpoint,
        "endpoint_structure": {
            "name": current.name, "sha256": hashes.get(str(current)),
            "matches_output_frame": frame_matches, "reusable_as_new_structure": frame_matches,
            "parent_geometry_verified": (
                bool(parent_verified and frame_matches)
                if stage != "relax" and (bind_transfer or spec.get("vasp_parent_geometry") is not None) else None
            ),
        },
        "numerical_convergence": {"electronic": electronic_converged, "ionic": ionic_converged},
        "original_species_metric_eligible": eligible,
        "project_original_species_metric_eligible": False,
        "original_species_energy_ev": electronic["energy_sigma0_ev"] if eligible else None,
        "original_species_energy_source": "OUTCAR.energy_sigma0_ev" if eligible else None,
        "complete_free_energy_available": False,
        "method_profile_source": "registered" if method else "caller_declared",
        "method_check": method_check,
        **thresholds,
        **({"prepared_poscar_check": prepared_check} if prepared_check else {}),
        "input_sha256": hashes,
        "stage": stage,
        "method_profile": spec["method_profile"],
        "method_version": spec["method_version"],
        **({"applied_method": method} if method else {}),
        "geometry": geometry,
        **comparison,
        "summary": summary,
        "electronic": electronic,
        "vasprun_xml": xml,
        "thermochemistry": thermochemistry,
        "publication_ready": False,
    }


def _reference_coefficients(value: object) -> dict[str, Fraction]:
    if not isinstance(value, dict) or not value:
        raise ValueError("free_energy_reference_and_evidence_required")
    result = {}
    for ref, amount in value.items():
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("free_energy_reference_invalid")
        try:
            coefficient = Fraction(str(amount))
            numeric = float(coefficient)
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ValueError("free_energy_reference_invalid") from exc
        if not math.isfinite(numeric) or (coefficient and not numeric):
            raise ValueError("free_energy_reference_invalid")
        result[ref] = coefficient
    return result


def free_energy_components(
    states: list[dict[str, Any]],
    stoichiometry: dict[str, Any],
    *,
    method_profile: str,
    temperature_k: float,
) -> dict[str, Any]:
    """Explicit VASP eV components; reference coefficients carry their own signs."""
    if (not states or not isinstance(method_profile, str) or not method_profile.strip()
            or not isinstance(stoichiometry, dict) or type(temperature_k) not in (int, float)
            or not math.isfinite(temperature_k) or temperature_k <= 0):
        raise ValueError("free_energy_context_required")
    rows, ids = [], set()
    for state in states:
        name = state.get("state_id")
        if (
            not isinstance(name, str) or not name.strip() or name in ids
            or isinstance(state.get("temperature_k"), bool)
            or state.get("unit") != "eV"
            or state.get("method_profile") != method_profile
            or state.get("temperature_k") != temperature_k
        ):
            raise ValueError("free_energy_comparability_or_unit_mismatch")
        # Plain signed component arithmetic remains available. Once an endpoint
        # assessment accompanies a row, a failed or incomplete check is binding.
        check_metric_evidence(state)
        ids.add(name)
        keys = ("delta_static_ev", "delta_frequency_ev", "delta_reference_ev")
        if any(type(state.get(key)) not in (int, float, str) for key in keys):
            raise ValueError("free_energy_numeric_components_required")
        try:
            parts = {key: float(state[key]) for key in keys}
            total = math.fsum(parts.values())
        except (ValueError, OverflowError) as exc:
            raise ValueError("free_energy_numeric_components_required") from exc
        if not math.isfinite(total):
            raise ValueError("free_energy_nonfinite")
        evidence = state.get("evidence")
        if isinstance(evidence, str):
            evidence = [evidence]
        if (not isinstance(evidence, list) or not evidence
                or any(not isinstance(item, str) or not item.strip() for item in evidence)):
            raise ValueError("free_energy_reference_and_evidence_required")
        refs = _reference_coefficients(stoichiometry.get(name))
        if ("reference_stoichiometry" in state
                and _reference_coefficients(state["reference_stoichiometry"]) != refs):
            raise ValueError(f"free_energy_reference_conflict:{name}")
        rows.append(
            {**state, **parts, "evidence": evidence,
             "reference_stoichiometry": {ref: float(v) for ref, v in refs.items()}, "delta_g_ev": total}
        )
    return {
        "status": "ok",
        "unit": "eV",
        "method_profile": method_profile,
        "temperature_k": temperature_k,
        "rows": rows,
        "publication_ready": False,
    }
