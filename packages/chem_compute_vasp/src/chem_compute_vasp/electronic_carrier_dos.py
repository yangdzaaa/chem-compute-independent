"""Infer temperature-dependent carrier references from a hash-bound total DOS."""

import csv
import json
import math

import numpy as np

from chem_compute_vasp.electronic_descriptors import unchanged, verified_file


def _fermi(energy, chemical_potential, temperature):
    scale = 8.617333262145e-5 * temperature
    argument = np.clip((energy - chemical_potential) / scale, -700, 700)
    return 1.0 / (np.exp(argument) + 1.0)


def _count(energy, density, chemical_potential, temperature, spin_degeneracy):
    return float(np.trapezoid(density * spin_degeneracy * _fermi(energy, chemical_potential, temperature), energy))


def _read(path, recipe):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"energy_ev", "density_states_per_ev"} <= set(rows[0]):
        raise ValueError("carrier_dos_columns_missing")
    try:
        energy = np.asarray([float(row["energy_ev"]) for row in rows], dtype=float)
        density = np.asarray([float(row["density_states_per_ev"]) for row in rows], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("carrier_dos_values_invalid") from exc
    if (energy.ndim != 1 or len(energy) < 2 or not np.isfinite(energy).all()
            or not np.isfinite(density).all() or np.any(density < 0)
            or np.any(np.diff(energy) <= 0)):
        raise ValueError("carrier_dos_grid_invalid")
    volume = float(recipe["volume_angstrom3"])
    fermi_ev = float(recipe.get("fermi_ev", 0.0))
    spin_degeneracy = float(recipe.get("spin_degeneracy", 1.0))
    if not math.isfinite(volume) or volume <= 0 or not math.isfinite(fermi_ev):
        raise ValueError("carrier_dos_normalization_invalid")
    if spin_degeneracy not in (1.0, 2.0):
        raise ValueError("carrier_dos_spin_degeneracy_invalid")
    return energy, density, volume, fermi_ev, spin_degeneracy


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

    key = ["carrier_dos.v1", digest, recipe["volume_angstrom3"], recipe.get("fermi_ev", 0.0), recipe.get("spin_degeneracy", 1.0)]
    raw = cache.get(key, read, count=False) if cache is not None else read()
    unchanged([(path, stamp)])
    payload = json.loads(raw)
    energy = np.asarray(payload["energy_ev"], dtype=float)
    density = np.asarray(payload["density_states_per_ev"], dtype=float)
    volume_cm3 = payload["volume_angstrom3"] * 1e-24
    neutral = {}
    values = []
    for target in recipe["targets"]:
        temperature = float(target["temperature_k"])
        concentration = float(target["concentration_cm3"])
        carrier_type = target["carrier_type"]
        if temperature <= 0 or concentration < 0 or not math.isfinite(temperature + concentration):
            raise ValueError("carrier_dos_target_invalid")
        if carrier_type not in {"electron", "hole", "intrinsic"}:
            raise ValueError("carrier_dos_carrier_type_invalid")
        key_temperature = str(temperature)
        neutral_count = neutral.setdefault(
            key_temperature,
            _count(energy, density, payload["fermi_ev"], temperature, payload["spin_degeneracy"]),
        )
        target_count = neutral_count + concentration * volume_cm3 * (1 if carrier_type == "electron" else -1 if carrier_type == "hole" else 0)
        if target_count < 0:
            raise ValueError("carrier_dos_target_below_zero_electrons")
        low, high = float(energy[0]), float(energy[-1])
        for _ in range(80):
            middle = (low + high) / 2
            if _count(energy, density, middle, temperature, payload["spin_degeneracy"]) < target_count:
                low = middle
            else:
                high = middle
        chemical_potential = (low + high) / 2
        values.append({
            "chemical_potential_ev": chemical_potential - payload["fermi_ev"],
            "temperature_k": temperature,
            "carrier_type": carrier_type,
            "concentration_cm3": concentration,
        })
    return {
        "unit": "cm^-3",
        "energy_reference": "relative_to_fermi",
        "offset_to_wannier_ev": 0.0,
        "interpolation": "linear_mu",
        "source": source,
        "source_sha256": digest,
        "values": values,
        "normalization": {
            "volume_angstrom3": payload["volume_angstrom3"],
            "spin_degeneracy": payload["spin_degeneracy"],
            "neutral_electron_count_is_integrated_at_fermi": True,
        },
    }
