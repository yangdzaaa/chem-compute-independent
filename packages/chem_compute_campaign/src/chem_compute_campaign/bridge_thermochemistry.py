"""Independent standard-state enthalpy evidence used by the kinetic bridges."""

import math
import re

from chem_compute_core.energy_evidence import energy_evidence_issue
from scipy.constants import Avogadro, elementary_charge, physical_constants

EV_TO_KJ_MOL = elementary_charge * Avogadro / 1000
_UNIT_TO_KJ_MOL = {
    "kJ/mol": 1.0,
    "eV": EV_TO_KJ_MOL,
    "hartree": physical_constants["Hartree energy"][0] * Avogadro / 1000,
}


def checked_gibbs_entropy(evidence, enthalpy, *, temperature, reference, source, gibbs):
    """Validate separately sourced G and S for the same standard state as H."""
    if isinstance(evidence, dict) and (issue := energy_evidence_issue(evidence)):
        raise ValueError(f"gibbs_entropy_source_invalid:{issue}")
    values = {}
    for key, kind, unit in (
        ("gibbs", "standard_gibbs", "kJ/mol"),
        ("entropy", "standard_entropy", "J/mol/K"),
    ):
        row = evidence.get(key) if isinstance(evidence, dict) else None
        if isinstance(row, dict) and (issue := energy_evidence_issue(row)):
            raise ValueError(f"gibbs_entropy_source_invalid:{key}:{issue}")
        if (
            not isinstance(row, dict)
            or row.get("kind") != kind
            or row.get("unit") != unit
            or row.get("temperature_k") != temperature
            or row.get("reference_state") != reference
            or row.get("source_sha256") != source
            or not isinstance(row.get("evidence_ref"), str)
            or not row["evidence_ref"].strip()
            or type(row.get("value")) not in (int, float)
            or not math.isfinite(row["value"])
        ):
            raise ValueError("gibbs_entropy_source_temperature_or_standard_state_mismatch")
        values[key] = row["value"]
    if not math.isclose(values["gibbs"], gibbs, abs_tol=1e-4, rel_tol=0):
        raise ValueError("independent_gibbs_disagrees_with_stationary_state")
    if not math.isclose(
        enthalpy - temperature * values["entropy"] / 1000, gibbs, abs_tol=1e-4, rel_tol=0
    ):
        raise ValueError("enthalpy_gibbs_entropy_closure_failed")
    return values["entropy"]


def checked_enthalpy(evidence, *, temperature, reference, source, electronic_kj_mol=None):
    """Read H or an explicit E + ZPE + thermal enthalpy ledger at one temperature."""
    fields = {"kind", "temperature_k", "reference_state", "source_sha256", "evidence_ref", "unit"}
    if (
        not isinstance(evidence, dict)
        or evidence.get("kind") != "standard_enthalpy"
        or evidence.get("temperature_k") != temperature
        or evidence.get("reference_state") != reference
        or evidence.get("source_sha256") != source
        or not isinstance(source, str)
        or not re.fullmatch("[a-f0-9]{64}", source)
        or not isinstance(evidence.get("evidence_ref"), str)
        or not evidence["evidence_ref"].strip()
        or not isinstance(evidence.get("unit"), str)
        or evidence.get("unit") not in _UNIT_TO_KJ_MOL
    ):
        raise ValueError("enthalpy_source_temperature_or_standard_state_mismatch")
    factor = _UNIT_TO_KJ_MOL[evidence["unit"]]
    if evidence.keys() == fields | {"value"}:
        parts = [evidence["value"]]
    elif evidence.keys() == fields | {"components"}:
        terms = evidence["components"]
        if not isinstance(terms, dict) or terms.keys() != {
            "electronic",
            "zero_point",
            "thermal_enthalpy_excluding_zpe",
        }:
            raise ValueError("enthalpy_requires_distinct_electronic_zpe_and_thermal_terms")
        parts = list(terms.values())
    else:
        raise ValueError("choose_total_or_component_enthalpy")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in parts):
        raise ValueError("nonfinite_enthalpy_term")
    if "components" in evidence and (
        type(electronic_kj_mol) not in (int, float)
        or not math.isfinite(electronic_kj_mol)
        or not math.isclose(
            evidence["components"]["electronic"] * factor, electronic_kj_mol, rel_tol=0, abs_tol=1e-5
        )
    ):
        raise ValueError("enthalpy_electronic_reference_mismatch")
    try:
        total = math.fsum(parts) * factor
    except OverflowError as exc:
        raise ValueError("nonfinite_enthalpy_total") from exc
    if not math.isfinite(total):
        raise ValueError("nonfinite_enthalpy_total")
    return total


def directional_enthalpy(initial, transition, final):
    return dict(
        reaction_enthalpy_kj_mol=final - initial,
        forward_activation_enthalpy_kj_mol=transition - initial,
        reverse_activation_enthalpy_kj_mol=transition - final,
        reaction_enthalpy_status="source_bound",
    )
