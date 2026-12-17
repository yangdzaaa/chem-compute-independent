"""Electronic interaction and deformation energies for mapped molecular fragments."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.constants import Avogadro, electron_volt, physical_constants

EH = physical_constants["Hartree energy"][0]
FACTORS = {
    "hartree": 1.0,
    "eV": EH / electron_volt,
    "kJ/mol": EH * Avogadro / 1000,
    "kcal/mol": EH * Avogadro / 4184,
}
SUMMARY_TOLERANCE = 1e-6
XYZ_TOLERANCE = 1e-5


class _Input(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
        str_min_length=1,
    )


class Energy(_Input):
    source: str
    energy: float
    unit: Literal["hartree", "eV", "kJ/mol", "kcal/mol"]
    method: str
    basis: str
    environment: str
    solvation_model: str | None = None
    charge: int
    multiplicity: int = Field(ge=1)
    atom_indices: list[int] = Field(min_length=1)
    atomnos: list[int]
    xyz_angstrom: list[list[float]]
    ghost_indices: list[int] = Field(default_factory=list)
    optimized: bool = False

    @property
    def eh(self):
        return self.energy / FACTORS[self.unit]

    @property
    def state(self):
        return self.charge, self.multiplicity


class Fragment(_Input):
    label: str
    frozen: Energy
    ghost: Energy | None = None
    relaxed: Energy | None = None


class Components(_Input):
    complex_energy_kind: Literal["uncorrected_electronic"]
    complex: Energy
    fragments: list[Fragment] = Field(min_length=2)


def _units(value):
    return {
        "hartree": value,
        "eV": value * FACTORS["eV"],
        "kj_mol": value * FACTORS["kJ/mol"],
        "kcal_mol": value * FACTORS["kcal/mol"],
    }


def _validate(inputs):
    total = inputs.complex
    fragments = inputs.fragments
    indices = list(range(len(total.atomnos)))
    if (
        total.atom_indices != indices
        or sorted(i for f in fragments for i in f.frozen.atom_indices) != indices
    ):
        raise ValueError("fragments_must_partition_complex")
    if len({f.label for f in fragments}) != len(fragments):
        raise ValueError("duplicate_fragment_label")
    if sum(f.frozen.charge for f in fragments) != total.charge:
        raise ValueError("fragment_charge_sum_mismatch")
    spins = [f.frozen.multiplicity - 1 for f in fragments]
    if not max(0, 2 * max(spins) - sum(spins)) <= total.multiplicity - 1 <= sum(spins):
        raise ValueError("invalid_fragment_spin_coupling")
    sources = set()

    def check(row, ids, ghosts, role):
        if row.source in sources:
            raise ValueError("reused_component_source")
        sources.add(row.source)
        if (row.method, row.basis, row.environment) != (
            total.method,
            total.basis,
            total.environment,
        ):
            raise ValueError("inconsistent_method_basis_or_environment")
        if row.solvation_model != total.solvation_model or (
            row.solvation_model is not None and row.environment.casefold() == "gas"
        ):
            raise ValueError("inconsistent_fragment_solvation_model")
        if (
            row.atom_indices != ids
            or row.atomnos != [total.atomnos[i] for i in ids]
            or sorted(row.ghost_indices) != ghosts
        ):
            raise ValueError("fragment_or_ghost_mapping_mismatch")
        nel = sum(row.atomnos) - row.charge
        if (
            any(z < 1 or z > 118 for z in row.atomnos)
            or nel < 1
            or row.multiplicity > nel + 1
            or (nel - row.multiplicity + 1) % 2
        ):
            raise ValueError("electron_count_or_spin_invalid")
        if len(row.xyz_angstrom) != len(ids) or any(len(x) != 3 for x in row.xyz_angstrom):
            raise ValueError("invalid_cartesian_geometry")
        if role == "relaxed":
            if not row.optimized:
                raise ValueError("optimized_monomer_required")
        elif not np.allclose(
            row.xyz_angstrom, [total.xyz_angstrom[i] for i in ids], atol=XYZ_TOLERANCE, rtol=0
        ):
            raise ValueError("frozen_geometry_mismatch")

    check(total, indices, [], "complex")
    for role in ("ghost", "relaxed"):
        if sum(getattr(f, role) is not None for f in fragments) not in (0, len(fragments)):
            raise ValueError("partial_" + role + "_set")
    for f in fragments:
        ids = f.frozen.atom_indices
        check(f.frozen, ids, [], "frozen")
        for role in ("ghost", "relaxed"):
            row = getattr(f, role)
            if row is not None:
                if row.state != f.frozen.state:
                    raise ValueError("fragment_electronic_state_mismatch")
                check(row, ids, sorted(set(indices) - set(ids)) if role == "ghost" else [], role)


def analyze_fragments(engine, parameters, evidence=None):
    if engine not in ("gaussian", "orca"):
        raise ValueError("unknown_molecular_engine")
    result = fragment_energies(parameters, evidence if engine == "gaussian" else None)
    result.update(engine=engine, component_identity="caller_supplied", native_check="none")
    if evidence is not None:
        if engine == "orca":
            from .molecular_irc import _rmsd, check_model

            complex_ref = Energy.model_validate(parameters["complex"])
            if not math.isclose(
                complex_ref.eh,
                evidence["complex_energy_hartree"],
                abs_tol=SUMMARY_TOLERANCE,
                rel_tol=0,
            ):
                raise ValueError("orca_complex_energy_mismatch")
            model = complex_ref.model_dump(include={"method", "basis", "environment", "solvation_model"}, exclude_none=True)
            check_model(evidence["route"], model)
            if evidence["state"] != list(complex_ref.state) or evidence["atomnos"] != complex_ref.atomnos:
                raise ValueError("orca_complex_state_or_atom_order_mismatch")
            xyz = np.asarray(evidence["coordinates_angstrom"], dtype=float)
            if (
                xyz.shape != (len(complex_ref.atomnos), 3) or not np.isfinite(xyz).all()
                or _rmsd(complex_ref.atomnos, xyz, complex_ref.xyz_angstrom) > XYZ_TOLERANCE
            ):
                raise ValueError("orca_complex_geometry_mismatch")
            result.update(native_check="orca_complex_single_point_only", single_point=evidence)
        else:
            result["native_check"] = "gaussian_counterpoise_summary"
    return result


def fragment_energies(parameters, summary=None):
    inputs = Components.model_validate(parameters)
    _validate(inputs)
    fragments = inputs.fragments
    total = inputs.complex.eh
    frozen = math.fsum(f.frozen.eh for f in fragments)
    raw = total - frozen
    result = {
        "interaction_raw": _units(raw),
        "components": inputs.model_dump(),
        "quantity": "electronic_energy",
        "scientifically_qualified": False,
        "geometry_tolerance_angstrom": XYZ_TOLERANCE,
        "warnings": [],
    }
    bsse = None
    if fragments[0].ghost:
        bsse = math.fsum(f.frozen.eh - f.ghost.eh for f in fragments)
        result["bsse_source"] = "explicit_ghost_components"
    if summary is not None:
        if "route" in summary:
            from .molecular_irc import check_model

            model = inputs.complex.model_dump(
                include={"method", "basis", "environment", "solvation_model"}, exclude_none=True,
            )
            check_model(summary["route"], model)
            if summary["fragment_count"] != len(fragments):
                raise ValueError("gaussian_counterpoise_fragment_count_mismatch")
        printed = summary["bsse_energy_hartree"]
        checks = [(summary["counterpoise_corrected_energy_hartree"], total + printed)]
        if summary.get("fragment_sum_hartree") is not None:
            checks.append((summary["fragment_sum_hartree"], frozen))
        if bsse is not None:
            checks.append((bsse, printed))
        else:
            result["bsse_source"] = "gaussian_summary"
            bsse = printed
        if any(not math.isclose(x, y, abs_tol=SUMMARY_TOLERANCE, rel_tol=0) for x, y in checks):
            raise ValueError("counterpoise_summary_inconsistent_or_double_correction")
        result["summary"] = summary
        result["summary_tolerance_hartree"] = SUMMARY_TOLERANCE
    if bsse is not None:
        result.update(bsse=_units(bsse), interaction_cp=_units(raw + bsse))
        if bsse < 0:
            result["warnings"].append("negative_bsse_check_basis_and_states")
    if fragments[0].relaxed:
        costs = {f.label: f.frozen.eh - f.relaxed.eh for f in fragments}
        deformation = math.fsum(costs.values())
        result["fragment_deformation"] = {label: _units(value) for label, value in costs.items()}
        result.update(deformation=_units(deformation), binding_raw=_units(raw + deformation))
        if bsse is not None:
            result["binding_cp"] = _units(raw + bsse + deformation)
        if min(costs.values()) < 0:
            result["warnings"].append("negative_deformation_check_relaxed_reference")
    return result
