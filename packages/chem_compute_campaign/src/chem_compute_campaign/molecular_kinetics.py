"""Unimolecular IRC-verified paths from molecular.reaction.v1."""

import math
from collections import Counter

import numpy as np
from scipy.constants import Avogadro, Boltzmann, R, atm, elementary_charge, physical_constants
from scipy.linalg import expm
from scipy.special import logsumexp

from .kinetic_handoff import eyring_pair

EH = physical_constants["Hartree energy"][0]


def _receipt(report):
    if "result" in report:
        if report.get("status") != "ok" or report.get("blockers"):
            raise ValueError("molecular_analysis_blocked")
        return report["result"]
    return report


def _cycle(report, case):
    matches = [run for run in report["runs"] if run["id"] == case]
    if len(matches) != 1 or not report["analysis_id"] or matches[0]["status"] != "complete":
        raise ValueError("one_complete_molecular_case_required")
    run = matches[0]
    energies = {}
    kinetic = []
    for row in run["reactions"]:
        label = row["label"]
        coeff = Counter(row["products"])
        coeff.subtract(row["reactants"])
        if (
            row["status"] != "complete"
            or not label
            or label in energies
            or dict(coeff) != row["stoichiometry"]
            or any(
                type(v) is not int or v <= 0
                for side in ("reactants", "products")
                for v in row[side].values()
            )
        ):
            raise ValueError("invalid_cycle_stoichiometry")
        value = (
            math.fsum(v * run["ensembles"][k]["g_hartree"] for k, v in coeff.items())
            * EH
            * Avogadro
            / 1000
        )
        if not all(
            math.isclose(value, row[k], abs_tol=1e-6, rel_tol=0)
            for k in ("cycle_energy_kj_mol", "delta_g_kj_mol")
        ):
            raise ValueError("cycle_energy_mismatch")
        energies[label] = (coeff, value)
        if row.get("ts"):
            kinetic.append(row)
    covered = set()
    for closure in run["closures"]:
        terms = closure["terms"]
        total = Counter()
        if len(terms) < 2 or any(type(w) is not int or not w for w in terms.values()):
            raise ValueError("signed_cycle_terms_required")
        for label, w in terms.items():
            total.update({k: v * w for k, v in energies[label][0].items()})
        residual = math.fsum(energies[k][1] * v for k, v in terms.items())
        if (
            any(total.values())
            or abs(residual) > 1e-6
            or not math.isclose(residual, closure["residual_kj_mol"], rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError("nonclosing_thermochemical_cycle")
        covered.update(terms)
    if not kinetic or any(r["label"] not in covered for r in run["reactions"] if not r.get("ts")):
        raise ValueError("missing_barrier_or_closure")
    return dict(run, reactions=kinetic), dict(
        case_id=case,
        analysis_id=report["analysis_id"],
        closures=run["closures"],
        kinetic_channels=[r["label"] for r in kinetic],
    )


def bind_thermal(data):
    """Transfer a verified conformer correction to an explicitly aligned electronic zero."""
    request = dict(data)
    binding = request.pop("molecular_thermal")
    receipt = _receipt(binding["report"])
    cycle = None
    if receipt["schema_version"] == "molecular.cycles.v1":
        receipt, cycle = _cycle(receipt, binding["case_id"])
    conditions = receipt["conditions"]
    name = binding["species"]
    row = request["species"][name]
    targets = [r for r in receipt["conformers"] if r["species"] == name]
    if (
        len(targets) != 1
        or targets[0]["imaginary_cm1"]
        or targets[0]["degeneracy"] != 1
        or "single_point" in targets[0]
        or row["sites"]
        or "g_ev" in row
        or binding.get("energy_kind", "electronic") != "electronic"
        or binding.get("applied_corrections")
        or row["charge"] != targets[0]["state"][0]
        or row["temperature_k"] != conditions["temperature_k"]
        or row["reference_state"] != {"1atm": "gas-1atm", "1M": "solution-1M"}[conditions["target"]]
        or binding["formula"] != row["formula"]
        or binding["method_profile"] != row["method_profile"]
        or binding["sha256"] != targets[0]["sha256"]
        or not binding["alignment_ref"]
    ):
        raise ValueError("molecular_reference_or_species_mismatch")
    names = sorted(
        {k for r in receipt["reactions"] for side in ("reactants", "products") for k in r[side]}
    )
    if name not in names:
        raise ValueError("molecular_species_not_in_reaction")
    molecular_transient(
        dict(molecular=receipt, initial={k: float(k == name) for k in names}, time_s=0.0),
        validate_only=True,
    )
    correction = (
        (receipt["ensembles"][name]["g_hartree"] - targets[0]["electronic_hartree"])
        * EH
        / elementary_charge
    )
    request["species"] = {
        **request["species"],
        name: dict(row, g_ev=binding["aligned_electronic_ev"] + correction),
    }
    return request, dict(
        species=name,
        cycle=cycle,
        aligned_electronic_ev=binding["aligned_electronic_ev"],
        components_ev={
            k.removesuffix("_hartree"): targets[0][k] * EH / elementary_charge
            for k in (
                "thermal_correction_hartree",
                "standard_shift_hartree",
                "qh_shift_hartree",
                "bsse_hartree",
            )
        },
        analysis_id=receipt["analysis_id"],
        conditions=conditions,
        correction_ev=correction,
        alignment_ref=binding["alignment_ref"],
        sha256=binding["sha256"],
    )


def _electronic_shift(row, conditions):
    model = conditions.get("single_point_model")
    point = row.get("single_point")
    if model is None and point is None and "electronic_shift_hartree" not in row:
        return 0.0
    if (
        not model or not point or row.get("energy_scope") != "molecular"
        or row["bsse_hartree"] != 0
        or any(point[k] != model[k] for k in ("method", "basis", "environment"))
        or point["state"] != row["state"]
        or not point["sha256"] or point["sha256"] == row["sha256"]
        or not 0 <= row["single_point_rmsd_angstrom"] <= model["max_rmsd_angstrom"]
    ):
        raise ValueError("inconsistent_single_point_evidence")
    delta = point["energy_hartree"] - row["electronic_hartree"]
    if not math.isfinite(delta) or not math.isclose(
        delta, row["electronic_shift_hartree"], rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("inconsistent_single_point_energy")
    return delta


def molecular_transient(data, *, validate_only=False):
    report = _receipt(data["molecular"])
    if report["schema_version"] == "molecular.cycles.v1":
        request = dict(data)
        request["molecular"], audit = _cycle(report, request.pop("case_id"))
        return dict(molecular_transient(request), cycle=audit)
    c = report["conditions"]
    t = c["temperature_k"]
    if (
        set(data) != {"initial", "time_s", "molecular"}
        or report["schema_version"] != "molecular.reaction.v1"
        or report["status"] != "complete"
        or not report["analysis_id"]
        or not report["reactions"]
        or not math.isfinite(t)
        or t <= 0
        or not math.isfinite(data["time_s"])
        or (not validate_only and data["time_s"] <= 0)
        or {c["target"], c["reference"]} - {"1atm", "1M"}
    ):
        raise ValueError("complete_molecular_analysis_required")
    rt = Boltzmann * t / EH
    shift = rt * math.log(R * t * 1000 / atm) * ((c["target"] == "1M") - (c["reference"] == "1M"))
    initial = data["initial"]
    idx = {k: i for i, k in enumerate(initial)}
    if not all(0 <= v <= 1 for v in initial.values()) or abs(sum(initial.values()) - 1) > 1e-10:
        raise ValueError("invalid_molecular_fractions")
    energies = {}
    sources = {}
    seen = set()
    for name, entry in report["ensembles"].items():
        rows = [r for r in report["conformers"] if r["species"] == name]
        if (
            not rows
            or entry["status"] != "complete"
            or not len(rows) == entry["requested"] == entry["used"]
        ):
            raise ValueError("incomplete_ensemble")
        terms = []
        for row in rows:
            key = (row["sha256"], row["segment_index"])
            if key in seen or row["status"] != "used" or row["degeneracy"] < 1:
                raise ValueError("invalid_conformer_source")
            seen.add(key)
            g = row["printed_g_hartree"]
            electronic_shift = _electronic_shift(row, c)
            if (
                not math.isclose(row["standard_shift_hartree"], shift, abs_tol=1e-10)
                or not math.isclose(
                    g,
                    row["electronic_hartree"] + row["thermal_correction_hartree"],
                    rel_tol=0,
                    abs_tol=1e-9,
                )
                or not math.isclose(
                    row["g_hartree"],
                    g + shift + row["qh_shift_hartree"] + row["bsse_hartree"] + electronic_shift,
                    rel_tol=0,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError("inconsistent_thermal_components")
            terms.append(math.log(row["degeneracy"]) - row["g_hartree"] / rt)
        energies[name] = float(-rt * logsumexp(terms))
        if not math.isclose(energies[name], entry["g_hartree"], rel_tol=0, abs_tol=1e-9):
            raise ValueError("inconsistent_ensemble_energy")
        sources[name] = rows
    generator = np.zeros((len(idx), len(idx)))
    rates = []
    saddles = set()
    for r in report["reactions"]:
        if (
            r["status"] != "complete"
            or list(r["reactants"].values()) != [1]
            or list(r["products"].values()) != [1]
        ):
            raise ValueError("complete_unimolecular_step_required")
        a, b, ts = next(iter(r["reactants"])), next(iter(r["products"])), r["ts"]
        if (
            a == b
            or ts in saddles
            or ts in idx
            or len({x["state"][0] for n in (a, b, ts) for x in sources[n]}) != 1
        ):
            raise ValueError("invalid_molecular_step")
        saddles.add(ts)
        for row in sources[ts]:
            if len(row["imaginary_cm1"]) != 1 or row["irc"]["status"] != "matched":
                raise ValueError("unverified_saddle")
            for side, key in (("reactant", a), ("product", b)):
                end = row["irc"]["records"][side]
                if not any(
                    not x["imaginary_cm1"]
                    and x["sha256"] == end["sha256"]
                    and x["segment_index"] == end["segment"]["segment_index"]
                    for x in sources[key]
                ):
                    raise ValueError("irc_endpoint_mismatch")
        fwd, rev = [(energies[ts] - energies[n]) * EH / elementary_charge for n in (a, b)]
        for field, value in (
            ("forward_barrier", fwd),
            ("reverse_barrier", rev),
            ("delta_g", fwd - rev),
        ):
            if not math.isclose(
                r[field + "_kj_mol"], value * elementary_charge * Avogadro / 1000, abs_tol=1e-6
            ):
                raise ValueError("inconsistent_reaction_energy")
        forward, reverse = eyring_pair(Boltzmann * t, fwd, rev)
        i, j = idx[a], idx[b]
        generator[[i, j], i] += [-forward, forward]
        generator[[i, j], j] += [reverse, -reverse]
        rates.append(
            dict(
                reactant=a,
                product=b,
                ts=ts,
                forward_barrier_ev=fwd,
                reverse_barrier_ev=rev,
                forward_s_inv=forward,
                reverse_s_inv=reverse,
                reaction_ev=fwd - rev,
            )
        )
    if set(idx) != {r[k] for r in rates for k in ("reactant", "product")}:
        raise ValueError("molecular_species_mismatch")
    if validate_only:
        return
    x = expm(generator * data["time_s"]) @ np.array(list(initial.values()))
    if not np.isfinite(x).all() or min(x) < -1e-12 or abs(sum(x) - 1) > 1e-8:
        raise ValueError("molecular_balance_failure")
    return dict(
        kind="prediction",
        analysis_id=report["analysis_id"],
        conditions=c,
        rates=rates,
        time_s=data["time_s"],
        fractions=dict(zip(idx, x.tolist(), strict=True)),
        residual_s_inv=float(max(abs(generator @ x))),
    )
