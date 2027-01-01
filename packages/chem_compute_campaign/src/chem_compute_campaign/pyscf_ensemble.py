"""Read one pinned final-geometry PySCF RHF calculation, not arbitrary script summaries."""

import hashlib
import math
import re

from ase.data import atomic_numbers
from scipy.constants import Avogadro, Planck, atm, c, physical_constants

from .external_observation import _parse, fragment_hash

_EH = physical_constants["Hartree energy"][0]
_JMOL = _EH * Avogadro


def _numbers(line, prefix, count):
    if not line.startswith(prefix):
        raise ValueError("pyscf_expected_" + prefix.split()[0].lower())
    values = [float(x) for x in line[len(prefix):].split()]
    if len(values) != count or not all(math.isfinite(x) for x in values):
        raise ValueError("pyscf_incomplete_or_nonfinite_table")
    return values


def _matrix(lines, symbols, columns):
    peak = 0.0
    for i, symbol in enumerate(symbols):
        fields = next(lines).split()
        if fields[:2] != [str(i), symbol]:
            raise ValueError("pyscf_gradient_or_mode_atom_mismatch")
        values = _numbers(" ".join(fields[2:]), "", columns)
        peak = max(peak, max(map(abs, values)))
    return peak


def _thermal(text, symbols, electronic):
    def one(pattern):
        matches = re.findall(pattern, text, re.M)
        if len(matches) != 1:
            raise ValueError("pyscf_unique_gradient_modes_and_rrho_required")
        return matches[0]

    version = one(r"^PySCF version ([\d.]+)$")
    gradient = one(r"^-+ RHF gradients -+$")
    before, after = text.split(gradient)
    if "converged SCF energy" not in before or "unit = Eh/Bohr" not in before:
        raise ValueError("pyscf_final_gradient_required")
    lines = iter(after.strip().splitlines())
    if next(lines).split() != ["x", "y", "z"]:
        raise ValueError("pyscf_gradient_columns_missing")
    peak = _matrix(lines, symbols, 3)
    if peak >= 1e-5 or set(next(lines)) != {"-"}:
        raise ValueError("pyscf_final_gradient_not_small")
    line = next((line for line in lines if line.startswith("Mode ")), None)
    if line is None:
        raise ValueError("pyscf_normal_modes_required")
    frequencies = []
    while line.startswith("Mode "):
        ids = line.split()[1:]
        if not 1 <= len(ids) <= 3 or ids != [str(len(frequencies)+i) for i in range(len(ids))]:
            raise ValueError("pyscf_mode_sequence_invalid")
        if next(lines) != "Irrep":
            raise ValueError("pyscf_incomplete_mode_table")
        frequencies.extend(_numbers(next(lines), "Freq [cm^-1]", len(ids)))
        for prefix in ("Reduced mass [au]", "Force const [Dyne/A]", "Char temp [K]"):
            _numbers(next(lines), prefix, len(ids))
        if next(lines).split() != ["Normal", "mode", *(["x", "y", "z"] * len(ids))]:
            raise ValueError("pyscf_normal_modes_required")
        if not _matrix(lines, symbols, 3 * len(ids)):
            raise ValueError("pyscf_empty_normal_modes")
        line = next(lines)
    if line != one(r"^temperature \S+ \[K\]$") or next(lines) != one(r"^pressure \S+ \[Pa\]$"):
        raise ValueError("pyscf_thermal_conditions_required")
    temperature = float(line.split()[1])
    pressure = float(one(r"^pressure (\S+) \[Pa\]$"))
    symmetry = int(one(r"^Symmetry number (\d+)$"))
    zpe = float(one(r"^Zero-point energy \(ZPE\) (\S+) \[Eh\].*$"))
    scf = float(one(r"^Internal energy \[Eh\] +\S+ +(\S+)$"))
    if not (abs(scf - electronic) <= 5.01e-6 and symmetry > 0
            and abs(zpe - sum(frequencies) * 50 * Planck * c / _EH) <= 5.01e-6):
        raise ValueError("pyscf_thermal_scf_or_mode_mismatch")
    result = {}
    corrections = {}
    for name, key in (("Enthalpy", "enthalpy"), ("Gibbs free energy", "freeenergy")):
        components = one(r"^" + name + r" \[J/mol\] .+$")
        value = float(one(r"^" + name + r" \[Eh\] +(\S+)$"))
        correction = sum(_numbers(components, name + " [J/mol]", 3)) / _JMOL
        if not abs(value - electronic - correction) <= 5.01e-6:
            raise ValueError("pyscf_thermal_components_mismatch")
        result[key] = value
        corrections[key] = correction * _JMOL
    entropy = _numbers(one(r"^Entropy \[J/mol/K\] .+$"), "Entropy [J/mol/K]", 5)[0]
    # PySCF prints the component terms in J/mol with three decimals.
    if not abs(corrections["enthalpy"] - corrections["freeenergy"] - temperature * entropy) <= (
        0.005 + 0.0005 * temperature + 0.00005 * abs(entropy)
    ):
        raise ValueError("pyscf_inconsistent_thermal_totals")
    if not text.rstrip().splitlines()[-1].startswith("Gibbs free energy [Eh]"):
        raise ValueError("pyscf_ambiguous_thermal_tail")
    return dict(**result, temperature=temperature, pressure=pressure / atm, frequencies_cm1=frequencies,
                rotational_symmetry_number=symmetry), dict(
        pyscf_version=version, max_gradient_ha_bohr=peak, printed_input_check="matched",
        thermal_model="RRHO", thermal_precision_hartree=1e-5, krylov_fallback="Falling back to per-root" in text,
    )


def _recompute_rrho(data, symbols, xyz, electronic, temperature):
    """Cross-check source thermochemistry before changing only the temperature."""
    import numpy as np
    from ase import Atoms, units
    from ase.thermochemistry import IdealGasThermo

    source = data["temperature"]
    pressure = data["pressure"] * atm
    if not (math.isfinite(source) and source > 0 and pressure == atm):
        raise ValueError("pyscf_rrho_requires_positive_source_temperature_and_one_atm")
    atoms = Atoms(symbols, positions=xyz)
    linear = np.linalg.matrix_rank(atoms.positions - atoms.positions.mean(axis=0), tol=1e-5) == 1
    modes = data["frequencies_cm1"]
    if len(atoms) < 2 or len(modes) != 3 * len(atoms) - (5 if linear else 6) or min(modes) <= 0:
        raise ValueError("stationary_point_modes_invalid")
    model = IdealGasThermo(
        vib_energies=[v * units.invcm for v in modes], vib_selection="exact",
        geometry="linear" if linear else "nonlinear", atoms=atoms,
        symmetrynumber=data["rotational_symmetry_number"], spin=0,
        potentialenergy=electronic * units.Hartree,
    )

    def at(t):
        h = float(model.get_enthalpy(t, verbose=False)) / units.Hartree
        g = float(model.get_gibbs_energy(t, pressure, verbose=False)) / units.Hartree
        if not math.isfinite(g) or not math.isfinite(h):
            raise ValueError("pyscf_nonfinite_rrho")
        return g, h

    g0, h0 = at(source)
    # dump_thermo prints totals rounded to five decimals in Eh. Do not
    # propagate a mismatched mass, symmetry, geometry or mode convention.
    if max(abs(g0 - data["freeenergy"]), abs(h0 - data["enthalpy"])) > 5.1e-6:
        raise ValueError("pyscf_rrho_cannot_reproduce_source_totals")
    g, h = at(temperature)
    return dict(method="ASE.IdealGasThermo", source_temperature_k=source, temperature_k=temperature,
                pressure_atm=data["pressure"], masses_amu=atoms.get_masses().tolist(),
                source_g_hartree=g0, source_h_hartree=h0, g_hartree=g, h_hartree=h)


def ensemble_reader(params):
    """Scope the reader to this request and its explicit, independent final geometries."""
    if (params.get("ensemble_only") is not True or params.get("environment") != "gas"
            or params.get("method") != "RHF" or len(params["species"]) != 1
            or set(params) - {"ensemble_only", "species", "temperature_k", "method", "basis", "environment",
                              "reference", "target", "reactions", "plot_ensemble", "recompute_rrho_at_temperature"}):
        raise ValueError("pyscf_gas_rhf_rrho_ensemble_only")
    recalculate = params.get("recompute_rrho_at_temperature", False)
    if type(recalculate) is not bool or (recalculate and (params["reference"], params["target"]) != ("1atm", "1atm")):
        raise ValueError("pyscf_temperature_recalculation_requires_same_one_atm_standard")
    species = next(iter(params["species"].values()))
    if (species["multiplicity"] != 1 or type(species["charge"]) is not int
            or set(species) - {"multiplicity", "charge", "atomnos", "role", "smiles", "rmsd_angstrom", "conformers"}):
        raise ValueError("pyscf_closed_shell_required")
    inputs = {}
    for conf in species["conformers"]:
        if (set(conf) - {"path", "expected_sha256", "exit_code", "pyscf_fragment", "degeneracy", "atom_map"}
                or not conf.get("expected_sha256") or type(conf.get("exit_code")) is not int
                or conf["exit_code"] != 0 or "pyscf_fragment" not in conf):
            raise ValueError("pyscf_pinned_successful_final_geometry_required")
        path, fragment = conf["path"], conf["pyscf_fragment"]
        if inputs.setdefault(path, fragment) != fragment:
            raise ValueError("pyscf_conflicting_source_geometries")

    def reader(path, raw, *, segment_index, irc_role):
        if segment_index is not None or irc_role != "stationary":
            raise ValueError("pyscf_single_thermal_record_required")
        fragment = inputs[path]
        if (not isinstance(fragment, dict) or set(fragment) != {"atom", "unit", "charge", "spin"}
                or fragment["unit"] != "Angstrom" or fragment["charge"] != species["charge"]
                or fragment["spin"] != 0 or type(fragment["spin"]) is not int):
            raise ValueError("pyscf_fragment_state_or_units_mismatch")
        symbols, xyz = zip(*fragment["atom"], strict=True)
        if not all(len(row) == 3 and all(type(v) in (float, int) and math.isfinite(v) for v in row) for row in xyz):
            raise ValueError("pyscf_numeric_geometry_required")
        text = raw.decode().replace("\r\n", "\n")
        obs = _parse("pyscf", text, len(symbols), pyscf_fragment=fragment)
        model = obs.get("printed_model", {})
        if (obs["printed_input_check"] != "matched" or model.get("method") != "RHF"
                or model.get("basis", "").casefold() != params["basis"].casefold()
                or re.findall(r"^ecp = (.*)$", text, re.M) != ["{}"]
                or re.search(r"(?i)solvent|pcm|ddcosmo|quasi-rrho|xc functionals|dispersion|traceback", text)):
            raise ValueError("pyscf_printed_gas_rhf_model_required")
        try:
            data, evidence = _thermal(text, symbols, obs["source_value"])
        except StopIteration as exc:
            raise ValueError("pyscf_incomplete_gradient_or_modes") from exc
        if recalculate:
            data["recomputed_rrho"] = _recompute_rrho(data, symbols, xyz, obs["source_value"], params["temperature_k"])
        return dict(**data, state=[fragment["charge"], 1], electronic=obs["source_value"],
                    frames=[([atomic_numbers[s] for s in symbols], list(xyz))],
                    route="RHF " + model["basis"],
                    segment=dict(segment_index=0, segment_sha256=hashlib.sha256(raw).hexdigest(),
                                 fragment_sha256=fragment_hash(fragment), **evidence))

    return "pyscf.rhf.rrho.v1", reader
