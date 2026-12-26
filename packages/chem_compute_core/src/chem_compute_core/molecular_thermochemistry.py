"""Explicit frequency-floor entropy and balanced relative solution cycles."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.constants import (
    Avogadro,
    Boltzmann,
    Planck,
    R,
    atomic_mass,
    c,
    electron_volt,
    physical_constants,
)
from scipy.special import logsumexp

from .molecular_analysis import finite

EH = physical_constants["Hartree energy"][0]


def thermal_reference(data):
    """Verify G/H minus printed corrections at the precision used by molecular_reactions."""
    if data.get("energy_scope") in ("qmmm", "fragment_or_layer"):
        return {}
    printed = data.get("printed_thermochemistry", {})
    if printed.get("reason"):
        return {"correction_reference": printed["reason"]}
    checks = []
    for key, name in (("freeenergy", "gibbs"), ("enthalpy", "enthalpy")):
        total = printed.get(f"sum_electronic_thermal_{name}_hartree")
        correction = printed.get(f"thermal_correction_{name}_hartree")
        if finite(total) and finite(data.get(key)) and abs(total - data[key]) > 2e-6:
            return {"correction_reference": "printed_thermal_total_mismatch"}
        if finite(total) and finite(correction):
            checks.append(total - correction)

    electronic = data.get("printed_electronic", {})
    if electronic.get("composite_totals") or electronic.get("multireference"):
        return {"correction_reference": "specialized_electronic_reference_required"}
    correlated = electronic.get("correlated_total_hartree", {})
    candidates = {}
    for source in ("scfenergies", "mpenergies", "ccenergies"):
        if not data.get(source):
            continue
        from cclib.parser.utils import convertor

        # cclib stores MP energies by geometry, then by perturbation order.
        last = data[source][-1]
        for index, value in enumerate(last if isinstance(last, list) else [last]):
            if finite(value):
                label = f"{source}[-1][{index}]" if isinstance(last, list) else f"{source}[-1]"
                candidates[label] = float(convertor(value, "eV", "hartree"))
    if not checks and (correlated or data.get("mpenergies") or data.get("ccenergies")):
        return {"correction_reference": "printed_thermal_correction_required"}
    if not candidates and not correlated:
        return {}
    for method, value in correlated.items():
        if finite(value) and not any(abs(value - other) < 1e-10 for other in candidates.values()):
            candidates[method] = value
    matches = [(label, value) for label, value in candidates.items()
               if all(abs(value - check) <= 2e-6 for check in checks)]
    if len(matches) != 1:
        return {"correction_reference": "ambiguous_or_inconsistent_electronic_reference"}
    label, energy = matches[0]
    return {"electronic_energy_hartree": energy, "correction_reference": (
        f"{label}, verified against printed thermal correction" if checks
        else "last SCF energy, inverse of cclib's own eV conversion"
    )}


def classical_rotor(points, frequency_cm1, temperature_k, rotor):
    """Replace the quantum RRHO mode (including ZPE) with a classical 1-D rotor."""
    if (
        not finite(rotor["moment_amu_angstrom2"])
        or rotor["moment_amu_angstrom2"] <= 0
        or type(rotor["symmetry_number"]) is not int
        or rotor["symmetry_number"] <= 0
    ):
        raise ValueError("rotor_requires_positive_inertia_and_symmetry")
    if rotor.get("separate_conformer_wells") is not False:
        raise ValueError("rotor_wells_must_not_be_counted_as_separate_conformers")
    if "replacement_minus_rrho_kj_mol" in rotor:
        raise ValueError("rotor_external_and_integrated_corrections_are_exclusive")

    angles, energies = points.T
    widths = np.diff(angles)
    closure = abs(energies[-1] - energies[0])
    reference_offset = energies[0] - energies.min()
    # The first scan geometry must be the reference well. These bounds are part of v1.
    if widths.max() > 30 or closure > 0.5 or reference_offset > 0.5:
        raise ValueError("rotor_scan_spacing_closure_or_reference_out_of_range")

    rt_kj_mol = R * temperature_k / 1000
    potentials = (energies - energies[0]) / rt_kj_mol
    low = np.minimum(potentials[:-1], potentials[1:])
    steps = np.abs(np.diff(potentials))
    # Integrate each piecewise-linear interval analytically, including flat intervals.
    interval_average = np.ones_like(steps)
    np.divide(-np.expm1(-steps), steps, out=interval_average, where=steps > 0)
    log_intervals = np.log(widths / 360) + np.log(interval_average) - low
    log_angle_average = logsumexp(log_intervals)
    log_inertia = math.log(rotor["moment_amu_angstrom2"]) + math.log(atomic_mass * 1e-20)
    log_rotor = (
        0.5 * (math.log(8 * math.pi**3 * Boltzmann * temperature_k) + log_inertia)
        - math.log(Planck)
        - math.log(rotor["symmetry_number"])
        + float(log_angle_average)
    )
    x = Planck * c * 100 * frequency_cm1 / (Boltzmann * temperature_k)
    log_rrho = -0.5 * x - math.log(-math.expm1(-x))
    correction = -rt_kj_mol * (log_rotor - log_rrho)
    # Mean energy of the piecewise-linear Boltzmann potential relative to the reference.
    mean_offset = steps / 2
    resolved = steps > 1e-4
    moderate = resolved & (steps < 50)
    mean_offset[resolved] = 1
    mean_offset[moderate] -= steps[moderate] / np.expm1(steps[moderate])
    mean_potential = float(np.exp(log_intervals - log_angle_average) @ (low + mean_offset))
    rrho_thermal = x * math.exp(-x) / -math.expm1(-x)
    enthalpy = Boltzmann * temperature_k / EH * (0.5 + mean_potential - 0.5 * x - rrho_thermal)
    if not finite(correction):
        raise ValueError("finite_rotor_correction_required")
    return dict(
        model="classical_1d_v1",
        log_q_rotor=log_rotor,
        log_q_rrho=log_rrho,
        reference_offset_kj_mol=float(reference_offset),
        replacement_minus_rrho_kj_mol=correction,
        replacement_minus_rrho_hartree=correction * 1000 / (EH * Avogadro),
        replacement_minus_rrho_enthalpy_hartree=enthalpy,
    )


def entropy_floor(data, cutoff, confirmed):
    if reason := data.get("printed_thermochemistry", {}).get("reason"):
        raise ValueError(reason)
    t, g = data.get("temperature"), data.get("freeenergy")
    modes = data.get("vibfreqs")
    if confirmed is not True or not finite(cutoff) or cutoff <= 0:
        raise ValueError("confirmed_rrho_and_positive_cutoff_required")
    if (
        not finite(t)
        or t <= 0
        or not finite(g)
        or not modes
        or any(not finite(v) or v <= 0 for v in modes)
    ):
        raise ValueError("minimum_positive_modes_temperature_and_gibbs_required")

    def entropy(v):
        x = Planck * c * 100 * v / (Boltzmann * t)
        return x * math.exp(-x) / -math.expm1(-x) - math.log(-math.expm1(-x))

    changed = [v for v in modes if v < cutoff]
    delta = Boltzmann * t / EH * math.fsum(entropy(v) - entropy(cutoff) for v in changed)
    return {
        "method": "rrho_entropy_floor_v1",
        "cutoff_cm1": cutoff,
        "affected_cm1": changed,
        "delta_g_hartree": delta,
        "freeenergy_hartree": g + delta,
    }


def reservoir_exchange(
    initial, final, *, kind, electrons, protons, reference, temperature_k, solvent, ph=None
):
    """Absolute solution cycle using supplied proton and zero-volt electron chemical potentials."""
    if (
        not isinstance(reference.get("source"), str)
        or not reference["source"].strip()
        or not isinstance(reference.get("label"), str)
        or not reference["label"].strip()
        or not finite(temperature_k)
        or temperature_k <= 0
    ):
        raise ValueError("incompatible_absolute_reference")
    for field, expected in (
        ("standard_state", "1M"), ("solvent", solvent), ("temperature_k", temperature_k),
    ):
        if reference.get(field) != expected:
            raise ValueError("absolute_reference_mismatch:" + field)
    if (
        type(electrons) is not int
        or type(protons) is not int
        or not (
            (kind == "pka" and protons == -1 and electrons == 0 and ph is None)
            or (kind == "reduction" and electrons > 0 and protons == 0 and ph is None)
            or (kind == "pcet" and electrons > 0 and protons > 0 and finite(ph))
        )
    ):
        raise ValueError("invalid_absolute_exchange")
    delta = Counter(final["atomnos"])
    delta.subtract(initial["atomnos"])
    if (
        any(v for z, v in delta.items() if z != 1)
        or delta[1] != protons
        or final["charge"] - initial["charge"] != protons - electrons
    ):
        raise ValueError("exchange_atom_or_charge_imbalance")
    mu_e = reference.get("electron_ev_at_zero_v") if electrons else 0
    mu_h = reference.get("proton_ev_at_ph_zero") if protons else 0
    if mu_e is None or mu_h is None:
        raise ValueError("required_reservoir_chemical_potential_unavailable")
    if not all(finite(v) for v in (mu_e, mu_h, final["freeenergy"], initial["freeenergy"])):
        raise ValueError("finite_chemical_potentials_required")
    slope = Boltzmann * temperature_k * math.log(10) / electron_volt
    dg = math.fsum(
        [
            (final["freeenergy"] - initial["freeenergy"]) * EH / electron_volt,
            -electrons * mu_e,
            -protons * mu_h,
            protons * slope * (ph or 0),
        ]
    )
    result = dict(
        kind=kind,
        ph=ph,
        electrons=electrons,
        protons=protons,
        reference_label=reference["label"],
        reference=reference,
        solvent=solvent,
        standard_state="1M",
        temperature_k=temperature_k,
        cycle_delta_g_ev=dg,
        reference_mode="absolute",
    )
    uncertainties = {
        "electron_sigma_ev": abs(electrons),
        "proton_sigma_ev": abs(protons),
    }
    active = {key: count for key, count in uncertainties.items() if count}
    if all(reference.get(key) is not None for key in active):
        if any(not finite(reference[key]) or reference[key] < 0 for key in active):
            raise ValueError("invalid_reservoir_uncertainty")
        result["reference_sigma_ev"] = math.hypot(
            *(count * reference[key] for key, count in active.items())
        )
    else:
        result["reference_sigma_ev"] = None
    if kind == "pka":
        result["pka"] = dg / slope
    else:
        result["reduction_potential_v"] = -dg / electrons
    return result


def relative_exchange(
    initial,
    *,
    final,
    reference_initial,
    reference_final,
    kind,
    reference_value,
    reference_label,
    solvent,
    standard_state,
    electrons=0,
    protons=0,
    reference_ph=None,
    ph=None,
):
    """Target forward change minus reference forward change, per molecule."""
    docs = [initial, final, reference_initial, reference_final]
    if not all(
        isinstance(s, str) and s.strip() for s in (solvent, standard_state, reference_label)
    ):
        raise ValueError("explicit_solution_and_reference_required")
    if not finite(reference_value) or type(electrons) is not int or type(protons) is not int:
        raise ValueError("invalid_exchange_parameters")
    if kind == "pka":
        if electrons or protons != -1:
            raise ValueError("pka_requires_single_deprotonation")
    elif kind in ("reduction", "pcet"):
        if electrons <= 0 or (protons != 0 if kind == "reduction" else protons <= 0):
            raise ValueError("invalid_reduction_stoichiometry")
    else:
        raise ValueError("unknown_exchange_kind")
    if kind == "pcet":
        if not finite(ph) or not finite(reference_ph):
            raise ValueError("pcet_requires_ph_and_reference_ph")
    elif ph is not None or reference_ph is not None:
        raise ValueError("ph_adjustment_only_for_pcet")
    t = initial["data"].get("temperature")
    values = []
    for doc in docs:
        d = doc["data"]
        if reason := d.get("printed_thermochemistry", {}).get("reason"):
            raise ValueError(reason)
        if d.get("energy_scope") in ("qmmm", "fragment_or_layer"):
            raise ValueError("exchange_requires_unambiguous_molecular_energy")
        if (
            not finite(t)
            or t <= 0
            or d.get("temperature") != t
            or not finite(d.get("freeenergy"))
            or doc["units"].get("freeenergy") != "hartree"
        ):
            raise ValueError("matched_temperature_and_gibbs_hartree_required")
        if not d.get("atomnos") or type(d.get("charge")) is not int:
            raise ValueError("exchange_composition_and_charge_required")
        values.append(d["freeenergy"])
    for left, right in ((initial, final), (reference_initial, reference_final)):
        a, b = left["data"], right["data"]
        change = Counter(b["atomnos"])
        change.subtract(a["atomnos"])
        if (
            any(n for z, n in change.items() if z != 1)
            or change[1] != protons
            or (b["charge"] - a["charge"] != protons - electrons)
        ):
            raise ValueError("exchange_atom_or_charge_imbalance")
    dg = math.fsum([-values[0], values[1], values[2], -values[3]]) * EH
    rtln10 = Boltzmann * t * math.log(10)
    result = {
        "kind": kind,
        "reference_label": reference_label,
        "reference_value": reference_value,
        "solvent": solvent,
        "standard_state": standard_state,
        "temperature_k": t,
        "electrons": electrons,
        "protons": protons,
        "delta_delta_g_ev": dg / electron_volt,
        "analysis_ids": [d["analysis_id"] for d in docs],
        "scientifically_qualified": False,
    }
    if kind == "pka":
        result["pka"] = reference_value + dg / rtln10
    else:
        if kind == "pcet":
            result.update(ph=ph, reference_ph=reference_ph)
            dg += protons * rtln10 * (ph - reference_ph)
        result["reduction_potential_v"] = reference_value - dg / (electrons * electron_volt)
    return result
