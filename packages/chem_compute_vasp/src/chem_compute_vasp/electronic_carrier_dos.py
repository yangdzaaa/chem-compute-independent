"""Infer temperature-dependent carrier references from a hash-bound total DOS."""

import csv
import json
import math

import numpy as np
from scipy.constants import physical_constants
from scipy.optimize import brentq
from scipy.special import expit

from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

_KB_EV = physical_constants["Boltzmann constant in eV/K"][0]
_MAX_TARGETS = 1000


def _read(path, recipe):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"energy_ev", "density_states_per_ev"} <= set(rows.fieldnames or ()):
            raise ValueError("carrier_dos_columns_missing")
        pairs = []
        for row in rows:
            if len(pairs) >= 250_000:
                raise ValueError("carrier_dos_grid_point_limit")
            try:
                pairs.append((float(row["energy_ev"]), float(row["density_states_per_ev"])))
            except (TypeError, ValueError) as exc:
                raise ValueError("carrier_dos_values_invalid") from exc
    if len(pairs) < 2:
        raise ValueError("carrier_dos_grid_invalid")
    energy, density = np.asarray(pairs, dtype=float).T
    if (energy.ndim != 1 or len(energy) < 2 or not np.isfinite(energy).all()
            or not np.isfinite(density).all() or np.any(density < 0)
            or np.any(np.diff(energy) <= 0) or not np.any(density > 0)):
        raise ValueError("carrier_dos_grid_invalid")
    volume = float(recipe["volume_angstrom3"])
    fermi_ev = float(recipe.get("fermi_ev", 0.0))
    spin_degeneracy = float(recipe.get("spin_degeneracy", 1.0))
    if not math.isfinite(volume) or volume * 1e-24 <= 0 or not energy[0] < fermi_ev < energy[-1]:
        raise ValueError("carrier_dos_normalization_invalid")
    if spin_degeneracy not in (1.0, 2.0):
        raise ValueError("carrier_dos_spin_degeneracy_invalid")
    return energy, density, volume, fermi_ev, spin_degeneracy


def _targets(recipe):
    """Expand explicit targets and bounded concentration scans in stable order."""
    expanded = []
    for target in recipe["targets"]:
        concentrations = target.get("concentrations_cm3")
        scan = target.get("concentration_scan")
        if sum(name in target for name in ("concentration_cm3", "concentrations_cm3", "concentration_scan")) != 1:
            raise ValueError("carrier_dos_scan_controls_conflict")
        if concentrations is None and scan is None:
            concentrations = [target["concentration_cm3"]]
        if scan is not None:
            if not isinstance(scan, dict) or scan.get("count", 0) < 2:
                raise ValueError("carrier_dos_scan_invalid")
            start = float(scan.get("start_cm3", 0))
            stop = float(scan.get("stop_cm3", 0))
            count = int(scan["count"])
            spacing = scan.get("spacing", "log")
            if (not math.isfinite(start) or not math.isfinite(stop) or start < 0 or stop < start
                    or count > 1000 or spacing not in {"linear", "log"}
                    or (spacing == "log" and start <= 0)):
                raise ValueError("carrier_dos_scan_invalid")
            concentrations = (np.linspace if spacing == "linear" else np.geomspace)(start, stop, count).tolist()
        if not isinstance(concentrations, list) or not concentrations or len(expanded) + len(concentrations) > _MAX_TARGETS:
            raise ValueError("carrier_dos_scan_invalid")
        for concentration in concentrations:
            expanded.append((float(target["temperature_k"]), target["carrier_type"], float(concentration)))
    return dict.fromkeys(expanded)


def carrier_reference_from_dos(root, recipe, *, cache=None):
    source = recipe["source"]
    path, stamp = verified_file(root, source, 64_000_000, incremental=cache is not None)
    digest = source["source_sha256"].lower()

    def read():
        energy, density, volume, fermi_ev, spin_degeneracy = _read(path, recipe)
        return json.dumps({
            "energy_ev": energy.tolist(),
            "density_states_per_ev": density.tolist(),
            "volume_angstrom3": volume,
            "fermi_ev": fermi_ev,
            "spin_degeneracy": spin_degeneracy,
        }, allow_nan=False)

    key = ["carrier_dos.v2", digest, recipe["volume_angstrom3"], recipe.get("fermi_ev", 0.0), recipe.get("spin_degeneracy", 1.0)]
    def solve():
        raw = cache.get(key, read, count=False) if cache is not None else read()
        report = _solve(json.loads(raw), recipe)
        return json.dumps(report, allow_nan=False)

    solve_key = ["carrier_dos_scan.v1", key, recipe.get("offset_to_wannier_ev", 0.0), recipe["targets"]]
    raw = cache.get(solve_key, solve, count=False) if cache is not None else solve()
    unchanged([(path, stamp)])
    return json.loads(raw) | {"source": source, "source_sha256": digest}


def _solve(payload, recipe):
    energy = np.asarray(payload["energy_ev"], dtype=float) - payload["fermi_ev"]
    density = np.asarray(payload["density_states_per_ev"], dtype=float) * payload["spin_degeneracy"]
    volume_cm3 = payload["volume_angstrom3"] * 1e-24
    offset = recipe.get("offset_to_wannier_ev", 0.0)
    if not math.isfinite(offset) or not np.isfinite(energy).all() or not np.isfinite(density).all():
        raise ValueError("carrier_dos_normalization_invalid")
    counts = {}
    values = []
    issues = []
    accepted_coordinates = set()
    for temperature, carrier_type, concentration in _targets(recipe):
        scale = _KB_EV * temperature
        if scale <= 0 or concentration < 0 or not math.isfinite(temperature + concentration):
            raise ValueError("carrier_dos_target_invalid")
        if carrier_type not in {"electron", "hole", "intrinsic"}:
            raise ValueError("carrier_dos_carrier_type_invalid")
        target = {
            "temperature_k": temperature,
            "carrier_type": carrier_type if concentration else "intrinsic",
            "concentration_cm3": concentration,
        }
        if carrier_type == "intrinsic" and concentration:
            issues.append(target | {"reason": "intrinsic_target_requires_zero_net_doping"})
            continue
        if temperature not in counts:
            counts[temperature] = _charge_delta(energy, density, scale)
        charge_delta, low_delta, high_delta = counts[temperature]
        delta = concentration * volume_cm3 * (-1 if carrier_type == "hole" else 1)
        if not math.isfinite(delta) or not low_delta <= delta <= high_delta:
            issues.append(target | {"reason": "carrier_dos_target_outside_energy_grid"})
            continue
        if delta:
            mu = brentq(
                lambda chemical_potential, evaluate, target_delta: evaluate(chemical_potential) - target_delta,
                energy[0], energy[-1], args=(charge_delta, delta), xtol=1e-14,
            )
        else:
            mu = 0.0
        if (mu == 0 and delta != 0) or (concentration != 0 and delta == 0):
            issues.append(target | {"reason": "carrier_dos_target_below_resolution"})
            continue
        row = {"chemical_potential_ev": mu, **target}
        coordinate = (temperature, mu + offset)
        if coordinate not in accepted_coordinates:
            values.append(row)
            accepted_coordinates.add(coordinate)
        elif concentration != 0:
            issues.append(target | {"reason": "carrier_dos_target_below_resolution"})
    return {
        "unit": "cm^-3",
        "energy_reference": "relative_to_fermi",
        "offset_to_wannier_ev": offset,
        "interpolation": "linear_mu",
        "values": values,
        "target_issues": issues,
        "normalization": {
            "volume_angstrom3": payload["volume_angstrom3"],
            "spin_degeneracy": payload["spin_degeneracy"],
            "neutral_electron_count_is_integrated_at_fermi": True,
        },
    }


def _charge_delta(energy, density, scale):
    """Integrate N(mu,T) - N(E_F,T) without subtracting two total populations."""
    relative = energy / scale
    occupied = expit(-relative)
    vacant = expit(relative)

    def delta(mu):
        shift = abs(mu) / scale
        if mu >= 0:
            change = expit(mu / scale - relative) * vacant * -np.expm1(-shift)
        else:
            change = -occupied * expit(relative - mu / scale) * -np.expm1(-shift)
        return float(np.trapezoid(density * change, energy))

    return delta, delta(energy[0]), delta(energy[-1])
