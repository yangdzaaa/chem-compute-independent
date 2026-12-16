"""Independent standard-state enthalpy evidence used by the kinetic bridges."""

import math
import re

from scipy.constants import Avogadro, elementary_charge, physical_constants

EV_TO_KJ_MOL = elementary_charge * Avogadro / 1000
_UNIT_TO_KJ_MOL = {
    "kJ/mol": 1.0,
    "eV": EV_TO_KJ_MOL,
    "hartree": physical_constants["Hartree energy"][0] * Avogadro / 1000,
}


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
        if electronic_kj_mol is None or not math.isclose(
            terms["electronic"] * factor, electronic_kj_mol, rel_tol=0, abs_tol=1e-5
        ):
            raise ValueError("enthalpy_electronic_reference_mismatch")
    else:
        raise ValueError("choose_total_or_component_enthalpy")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in parts):
        raise ValueError("nonfinite_enthalpy_term")
    total = math.fsum(parts) * factor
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
