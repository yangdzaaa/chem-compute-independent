"""Read Wannier90 BoltzWann transport tables on their native (mu, T) grid."""

import json
import math
import re
from itertools import product
from pathlib import Path

from chem_compute_vasp.electronic_native import numbers, spectral_lines
from chem_compute_vasp.electronic_transport_tensors import conductivity_dissipation

_SYMMETRIC = ("xx", "xy", "yy", "xz", "yz", "zz")
_FULL = tuple(a + b for a, b in product("xyz", repeat=2))
_TABLES = {
    "conductivity": ("ElCond", _SYMMETRIC, "S/m"),
    "seebeck": ("Seebeck", _FULL, "V/K"),
    "heat_current_coefficient": ("Kappa", _SYMMETRIC, "W/(m K)"),
}
_COORDINATE_TOLERANCE = 5e-4
_SUFFIX = {
    "conductivity": "_elcond.dat",
    "seebeck": "_seebeck.dat",
    "heat_current_coefficient": "_kappa.dat",
}


def output_table(path, quantity):
    prefix, axes, unit = _TABLES[quantity]
    layouts = {axes, _FULL}
    reported_axes = None
    records = {}
    with spectral_lines(path) as rows:
        for fields in rows:
            if fields[0] == "#":
                if fields[1:3] == ["Mu(eV)", "Temp(K)"]:
                    columns = tuple(field.removeprefix(prefix + "_") for field in fields[3:])
                    if (
                        columns not in layouts or any(not field.startswith(prefix + "_") for field in fields[3:])
                        or (reported_axes is not None and columns != reported_axes)
                    ):
                        raise ValueError("invalid_boltzwann_header_or_row:" + quantity)
                    reported_axes = columns
                continue
            if reported_axes is None or len(fields) != len(reported_axes) + 2 or len(records) >= 100000:
                raise ValueError("invalid_boltzwann_header_or_row:" + quantity)
            mu, temperature, *values = numbers(fields)
            coordinate = (mu, temperature)
            if temperature <= 0 or coordinate in records:
                raise ValueError("invalid_or_repeated_boltzwann_coordinate:" + quantity)
            records[coordinate] = values
    if not records:
        raise ValueError("boltzwann_table_missing:" + quantity)
    return records, list(reported_axes), unit


def run_controls(path):
    """Bind the output chemical-potential and temperature grids to postw90's log."""
    names = {
        "Relaxation Time (fs)": "tau_fs",
        "Minimum Value of Chemical Potential (eV)": "mu_min",
        "Maximum Value of Chemical Potential (eV)": "mu_max",
        "Step size for Chemical Potential (eV)": "mu_step",
        "Minimum Value of Temperature (K)": "temperature_min",
        "Maximum Value of Temperature (K)": "temperature_max",
        "Step size for Temperature (K)": "temperature_step",
    }
    values = {}
    with spectral_lines(path) as rows:
        for fields in rows:
            line = " ".join(fields)
            if match := re.fullmatch(
                r"k-grid used for band interpolation in BoltzWann:\s*(\d+)x(\d+)x(\d+)", line, re.I,
            ):
                grid = [int(value) for value in match.groups()]
                if any(value < 1 for value in grid) or values.setdefault("interpolated_k_grid", grid) != grid:
                    raise ValueError("conflicting_boltzwann_interpolated_k_grid")
            if match := re.search(r"the non-periodic direction is ([xyz])\b", line, re.I):
                axis = match[1].lower()
                if values.setdefault("two_dimensional_nonperiodic_axis", axis) != axis:
                    raise ValueError("conflicting_boltzwann_two_dimensional_axis")
            if match := re.fullmatch(r"\|\s*(.*?)\s*:\s*(\S+)\s*\|", line):
                label, token = match.groups()
                if label in names:
                    name = names[label]
                    value = numbers([token])[0]
                    if values.setdefault(name, value) != value:
                        raise ValueError("conflicting_boltzwann_setting:" + name)
            if match := re.fullmatch(r"Relaxation time \(fs\):\s*(\S+)", line, re.I):
                value = numbers([match[1]])[0]
                if values.setdefault("tau_fs_precise", value) != value:
                    raise ValueError("conflicting_boltzwann_setting:tau_fs_precise")
            if line == "Transport properties calculated.":
                values["completed"] = True
            if match := re.fullmatch(r"Number of electrons per state:\s*(\d+)", line):
                value = int(match[1])
                if value not in (1, 2) or values.setdefault("electrons_per_state", value) != value:
                    raise ValueError("conflicting_boltzwann_spin_occupation")
    return values


def transport(path, item, *, cache=None):
    if not path.name.removesuffix(".gz").endswith(".wpout"):
        raise ValueError("boltzwann_wpout_required")
    if cache is None:
        controls = run_controls(path)
    else:
        controls = json.loads(cache.get(
            ["boltzwann_log.v3", item["source_sha256"].lower(), path.suffix],
            lambda: json.dumps(run_controls(path), allow_nan=False),
        ))
    tau = controls.get("tau_fs_precise", controls.get("tau_fs"))
    tau_issue = None
    if tau is not None and tau <= 0:
        raise ValueError("boltzwann_relaxation_time_invalid")
    if tau is None:
        tau_issue = "boltzwann_relaxation_time_missing"
    if tau is not None and "tau_fs" in controls and not math.isclose(tau, controls["tau_fs"], abs_tol=0.00051, rel_tol=0):
        raise ValueError("boltzwann_relaxation_time_conflict")

    def grid(prefix):
        try:
            lo, hi, step = (controls[f"{prefix}_{key}"] for key in ("min", "max", "step"))
        except KeyError as exc:
            raise ValueError("boltzwann_grid_controls_missing:" + prefix) from exc
        if step <= 0 or lo > hi or (hi - lo) / step >= 100000:
            raise ValueError("invalid_boltzwann_grid_controls:" + prefix)
        return lo, step, math.floor((hi - lo) / step) + 1

    mu, dmu, nmu = grid("mu")
    temperature, dt, nt = grid("temperature")
    if temperature <= 0 or nmu * nt > 100000:
        raise ValueError("invalid_boltzwann_grid_controls")
    tables = {}
    issues = {} if controls.get("completed") else {"completion": "boltzwann_calculation_completion_unverified"}
    if tau_issue:
        issues["relaxation_time"] = tau_issue
    common = None
    references = item["transport_tables"]
    for quantity in _TABLES:
        if quantity not in references:
            continue
        reference = references[quantity]
        try:
            table_path = Path(reference["path"])
            if cache is None:
                records, axes, unit = output_table(table_path, quantity)
            else:
                def read(table_path=table_path, quantity=quantity):
                    records, axes, unit = output_table(table_path, quantity)
                    return json.dumps([[[*key, values] for key, values in records.items()], axes, unit], allow_nan=False)

                rows, axes, unit = json.loads(cache.get(
                    ["boltzwann_table.v2", quantity, reference["source_sha256"].lower(), table_path.suffix],
                    read,
                ))
                records = {(x, t): values for x, t, values in rows}
        except (OSError, ValueError) as exc:
            issues[quantity] = str(exc)
            continue
        if len(records) != nmu * nt or any(
            not math.isclose(x, mu + i * dmu, rel_tol=0, abs_tol=_COORDINATE_TOLERANCE)
            or not math.isclose(t, temperature + j * dt, rel_tol=0, abs_tol=_COORDINATE_TOLERANCE)
            for ((x, t), (i, j)) in zip(sorted(records), product(range(nmu), range(nt)), strict=True)
        ):
            issues[quantity] = "boltzwann_grid_incomplete_or_inconsistent"
            continue
        if common is not None and records.keys() != common:
            issues[quantity] = "boltzwann_table_coordinate_mismatch"
            continue
        common = records.keys()
        tables[quantity] = {
            "axes": axes, "unit": unit, "source_sha256": reference["source_sha256"],
            "values": [records[key] for key in sorted(records)],
        }
    ordered = sorted(common or ())
    seed = path.name.removesuffix(".gz").removesuffix(".wpout")
    companion_names_match = all(
        Path(entry["path"]).name.removesuffix(".gz") == seed + _SUFFIX[quantity]
        for quantity, entry in item["transport_tables"].items()
    )
    active_axes = tuple(axis for axis in "xyz" if axis != controls.get("two_dimensional_nonperiodic_axis"))
    quality = conductivity_dissipation(tables["conductivity"], active_axes) if "conductivity" in tables else None
    if quality and quality["row_counts"].get("indefinite"):
        issues["conductivity_dissipation"] = "indefinite_conductivity"
    return {
        "response_status": "partial" if issues or set(tables) != set(_TABLES) else "observed",
        "convergence_status": "not_assessed",
        "scientific_qualification": "not_established",
        "backend": "Wannier90 BoltzWann",
        "relaxation_time_model": "constant" if tau is not None else "unreported",
        "relaxation_time_fs": tau,
        "relaxation_time_reason": tau_issue,
        "same_seed_names": bool(item["transport_tables"]) and companion_names_match,
        "same_run_verified": False,
        "electrons_per_state_as_reported": controls.get("electrons_per_state"),
        "completion_reported": controls.get("completed", False),
        "interpolated_k_grid_as_reported": controls.get("interpolated_k_grid"),
        "two_dimensional_nonperiodic_axis_as_reported": controls.get("two_dimensional_nonperiodic_axis"),
        "periodicity_mode": (
            "two_dimensional_axis_printed"
            if controls.get("two_dimensional_nonperiodic_axis")
            else "three_dimensional_default_assumed"
        ),
        "chemical_potential_reference": "native Wannier Hamiltonian energy zero",
        "carrier_concentration": None,
        "carrier_concentration_reason": "chemical_potential_grid_does_not_establish_carrier_concentration",
        "open_circuit_thermal_conductivity_computed": False,
        "conductivity_dissipation": quality,
        "coordinates": [{"chemical_potential_ev": x, "temperature_k": t} for x, t in ordered],
        "table_rows": len(ordered),
        "transport": tables,
        "issues": issues | {q: "boltzwann_companion_missing" for q in _TABLES if q not in references},
    }
