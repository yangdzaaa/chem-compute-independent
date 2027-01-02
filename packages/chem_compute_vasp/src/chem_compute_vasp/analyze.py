from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from typing import Annotated

from chem_compute_core.contracts import (
    AnalysisResult,
    ArtifactRole,
    ClaimEligibility,
    DomainRef,
    EvidenceLevel,
    EvidenceRecord,
    GateResult,
    GateStatus,
    ParsedResult,
    ProvenanceEvent,
    ProvenanceEventKind,
    Severity,
)
from pydantic import BaseModel, Field

from chem_compute_vasp.parse import VaspRealOutputPackage


class VaspRealAdsorptionAnalysisRequest(BaseModel):
    """Three collected VASP runs needed for a bounded adsorption analysis."""

    task_id: str = Field(min_length=1)
    clean_slab: VaspRealOutputPackage
    isolated_adsorbate: VaspRealOutputPackage
    slab_adsorbate: VaspRealOutputPackage
    isolated_reference_units: (
        Annotated[int, Field(strict=True, ge=1, le=1_000_000)]
        | Annotated[str, Field(strict=True, max_length=13, pattern=r"^[1-9][0-9]{0,5}/[1-9][0-9]{0,5}$")]
    ) = 1
    reference_state_ref: str | None = Field(default=None, min_length=1)
    method_profile_ref: str | None = Field(default=None, min_length=1)
    structure_package_ref: str | None = Field(default=None, min_length=1)
    vacuum_angstrom: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vacuum_minimum_angstrom: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    coverage_known: bool = False
    kpoint_density_ok: bool = False
    force_threshold_ev_per_ang: float = Field(default=0.05, gt=0, allow_inf_nan=False)


class VaspRealAdsorptionAnalysisPackage(BaseModel):
    analysis_result: AnalysisResult
    qualification_gate: GateResult
    provenance_event: ProvenanceEvent
    evidence_record: EvidenceRecord | None = None
    report: dict[str, object]
    publication_ready: bool = False


def analyze_vasp_parsed_result(
    parsed_result: ParsedResult,
    *,
    reference_state_ref: str | None = None,
    method_profile_ref: str | None = None,
) -> AnalysisResult:
    convergence_summary = parsed_result.data.get("convergence_summary", {})
    energy_summary = parsed_result.data.get("energy_summary", {})
    force_summary = parsed_result.data.get("force_summary", {})
    blockers = ["authorized_real_compute_required"]
    if reference_state_ref is None:
        blockers.append("reference_state_required")
    if method_profile_ref is None:
        blockers.append("method_profile_required")
    if not convergence_summary.get("ionic_converged", False):
        blockers.append("ionic_convergence_not_proven")
    if energy_summary and energy_summary.get("selected_total_energy_ev") is None:
        blockers.append("total_energy_missing")
    if force_summary and force_summary.get("selected_max_force_ev_per_ang") is None:
        blockers.append("max_force_missing")

    gate = GateResult(
        gate_id="vasp.analysis.scientific_readiness",
        status=GateStatus.BLOCKED,
        severity=Severity.HIGH,
        message=(
            "VASP parsed fixture data is engineering evidence only and cannot support "
            "scientific readiness."
        ),
        evidence_refs=list(parsed_result.artifact_refs),
        blockers=blockers,
        recommendations=[
            "bind explicit reference state before scientific reporting",
            "use authorized real compute evidence before claim review",
            "review method profile and convergence gates before publication claims",
        ],
    )
    return AnalysisResult(
        task_id=parsed_result.task_id,
        analyzer_id="vasp.analysis.fixture_boundary.v1",
        summary={
            "parser_id": parsed_result.parser_id,
            "latest_free_energy_ev": parsed_result.data.get("latest_free_energy_ev"),
            "latest_delta_energy_ev": parsed_result.data.get("latest_delta_energy_ev"),
            "total_energy_ev": energy_summary.get("selected_total_energy_ev"),
            "max_force_ev_per_ang": force_summary.get("selected_max_force_ev_per_ang"),
            "convergence_summary": convergence_summary,
            "claim_eligibility_ceiling": "engineering_validation",
            "qualification_ceiling": "fixture_validated_only",
        },
        gate_results=[gate],
    )


def build_vasp_adsorption_energy_fixture_analysis(
    *,
    adsorbed_system_result: ParsedResult,
    slab_result: ParsedResult,
    adsorbate_reference_result: ParsedResult,
    reference_state_ref: str | None,
    method_profile_ref: str | None,
) -> AnalysisResult:
    energies = {
        "adsorbed_system": _selected_total_energy(adsorbed_system_result),
        "slab": _selected_total_energy(slab_result),
        "adsorbate_reference": _selected_total_energy(adsorbate_reference_result),
    }
    blockers = ["fixture_evidence_not_scientific", "authorized_real_compute_required"]
    if reference_state_ref is None:
        blockers.append("reference_state_required")
    if method_profile_ref is None:
        blockers.append("method_profile_required")
    if any(energy is None for energy in energies.values()):
        blockers.append("adsorption_energy_inputs_incomplete")
    adsorption_energy = None
    if not any(energy is None for energy in energies.values()):
        adsorption_energy = (
            _require_energy(energies["adsorbed_system"])
            - _require_energy(energies["slab"])
            - _require_energy(energies["adsorbate_reference"])
        )
    evidence_refs = list(
        dict.fromkeys(
            [
                *adsorbed_system_result.artifact_refs,
                *slab_result.artifact_refs,
                *adsorbate_reference_result.artifact_refs,
            ]
        )
    )
    gate = GateResult(
        gate_id=f"vasp.adsorption_energy.fixture.{adsorbed_system_result.task_id}",
        status=GateStatus.BLOCKED,
        severity=Severity.HIGH,
        message="Fixture-derived VASP adsorption energy remains blocked from scientific use.",
        evidence_refs=evidence_refs,
        blockers=blockers,
        recommendations=[
            "use authoritative structures, reference state, method profile, and real compute evidence",
            "route only qualified results to scientific claim review",
        ],
    )
    return AnalysisResult(
        task_id=adsorbed_system_result.task_id,
        analyzer_id="vasp.adsorption_energy.fixture_boundary.v1",
        summary={
            "adsorption_energy_ev": adsorption_energy,
            "energy_terms_ev": energies,
            "reference_state_ref": reference_state_ref,
            "method_profile_ref": method_profile_ref,
            "source_task_ids": [
                adsorbed_system_result.task_id,
                slab_result.task_id,
                adsorbate_reference_result.task_id,
            ],
            "claim_eligibility_ceiling": "engineering_validation",
            "qualification_ceiling": "fixture_validated_only",
        },
        gate_results=[gate],
    )


def _reference_balance(compositions: dict[str, Counter[str]], units: int | str) -> dict[str, object]:
    """Explain the signed cell balance without choosing a chemical reservoir."""
    missing = {"clean_slab", "slab_adsorbate", "isolated_adsorbate"} - compositions.keys()
    if missing - {"isolated_adsorbate"}:
        return {"status": "unavailable", "missing_compositions": sorted(missing)}
    # Counter subtraction with '-' would silently discard substrate deficits.
    excess = compositions["slab_adsorbate"].copy()
    excess.subtract(compositions["clean_slab"])
    added = {k: v for k, v in excess.items() if v}
    if missing:
        return {
            "status": "unavailable", "missing_compositions": sorted(missing),
            "covered_minus_clean_atoms": added, "declared_units": units,
            "next_check": "Supply the isolated reference for the declared reaction; counts alone do not identify it.",
        }
    gas = compositions["isolated_adsorbate"]
    residual = excess.copy()
    coefficient = Fraction(units)
    residual.subtract({element: count * coefficient for element, count in gas.items()})
    report: dict[str, object] = {
        "status": "mismatch" if any(residual.values()) else "balanced",
        "covered_minus_clean_atoms": added,
        "isolated_atoms_per_unit": dict(gas),
        "declared_units": units,
        "residual_atoms": {k: int(v) if v.denominator == 1 else str(v) for k, v in residual.items() if v},
        "scope": "Atom counts per cell: covered minus clean minus declared units of isolated reference. "
                 "Positive = excess on covered side. One isolated reference, exact signed balance.",
    }
    if report["status"] == "mismatch":
        ratios = {Fraction(excess[k], n) for k, n in gas.items() if n}
        if any(v < 0 for v in excess.values()):
            report["next_check"] = "Recheck the clean slab or account for removed atoms in a separate reaction."
        elif (len(ratios) == 1 and all(gas[k] for k, v in excess.items() if v)
              and (ratio := next(iter(ratios))) > 0):
            report["units_for_atom_balance"] = str(ratio)
            report["next_check"] = (
                "Check the declared isolated_reference_units; atom balance does not identify the molecule."
                if ratio.denominator == 1 else
                "Confirm the reservoir first. Use an explicit top-level fraction for single runs or a common site series; never round."
            )
        else:
            report["next_check"] = (
                "Changing the count alone cannot balance this reference. Check the clean slab and supply "
                "a matching isolated composition or specify separate reservoirs for the signed residual."
            )
    return report


def analyze_vasp_real_adsorption_outputs(
    request: VaspRealAdsorptionAnalysisRequest,
) -> VaspRealAdsorptionAnalysisPackage:
    """Qualify three real VASP output directories without releasing a claim."""

    runs = {
        "clean_slab": request.clean_slab,
        "isolated_adsorbate": request.isolated_adsorbate,
        "slab_adsorbate": request.slab_adsorbate,
    }
    expected_labels = {
        "clean_slab": "clean_slab",
        "isolated_adsorbate": "isolated_adsorbate",
        "slab_adsorbate": "slab_adsorbate",
    }
    blockers: list[str] = []
    parser_gate_refs: list[str] = []
    artifact_refs: list[str] = []
    execution_refs: list[str] = []
    energies: dict[str, float | None] = {}
    force_values: dict[str, float | None] = {}
    structure_hashes: dict[str, str | None] = {}
    compositions: dict[str, Counter[str]] = {}
    inputs_verified = True

    for name, package in runs.items():
        parser_gate_refs.append(package.parser_quality_gate.gate_id)
        artifact_refs.extend(item.artifact_id for item in package.artifact_receipts)
        if package.parser_quality_gate.status != GateStatus.PASS:
            inputs_verified = False
            for blocker in package.parser_quality_gate.blockers or ["parser_gate_not_passed"]:
                blockers.append(f"{name}:{blocker}")
        if package.run_label != expected_labels[name]:
            inputs_verified = False
            blockers.append(f"{name}:run_label_mismatch")
        if package.parser_receipt is None:
            blockers.append(f"{name}:parser_receipt_missing")
        if package.evidence_record is None:
            blockers.append(f"{name}:evidence_record_missing")
        evidence_ref = package.provenance_event.metadata.get("execution_evidence_ref")
        if isinstance(evidence_ref, str) and evidence_ref:
            execution_refs.append(evidence_ref)
        else:
            blockers.append(f"{name}:execution_evidence_missing")

        data = package.parsed_result.data
        structure = data.get("contcar_summary", {})
        if structure.get("valid"):
            composition: Counter[str] = Counter()
            for species, count in zip(structure["species"], structure["counts"], strict=True):
                composition[species] += count
            compositions[name] = composition
        energy = data.get("energy_summary", {}).get("selected_total_energy_ev")
        force_summary = data.get("force_summary", {})
        force = force_summary.get("outcar_active_max_force_ev_per_ang")
        if force is None:
            force = force_summary.get("selected_max_force_ev_per_ang")
        energies[name] = float(energy) if isinstance(energy, (int, float)) and math.isfinite(energy) else None
        force_values[name] = float(force) if isinstance(force, (int, float)) else None
        convergence = data.get("convergence_summary", {})
        if convergence.get("ionic_converged") is not True:
            blockers.append(f"{name}:ionic_convergence_not_proven")
        force_value = force_values[name]
        if force_value is None:
            blockers.append(f"{name}:max_force_missing")
        elif not math.isfinite(force_value):
            force_values[name] = None
            blockers.append(f"{name}:max_force_non_finite")
        elif force_value > request.force_threshold_ev_per_ang:
            blockers.append(f"{name}:max_force_above_threshold")

        hashes = data.get("structure_hashes", {})
        actual_hash = hashes.get("contcar_sha256")
        expected_hash = data.get("expected_contcar_sha256")
        structure_hashes[name] = actual_hash if isinstance(actual_hash, str) else None
        if not isinstance(expected_hash, str) or not expected_hash:
            inputs_verified = False
            blockers.append(f"{name}:structure_hash_unbound")
        elif actual_hash != expected_hash.lower():
            inputs_verified = False
            blockers.append(f"{name}:structure_hash_mismatch")

    if not (request.reference_state_ref or "").strip():
        inputs_verified = False
        blockers.append("reference_state_required")
    if request.method_profile_ref is None:
        blockers.append("method_profile_required")
    if request.structure_package_ref is None:
        blockers.append("structure_package_required")
    if request.vacuum_angstrom is None or request.vacuum_minimum_angstrom is None:
        blockers.append("surface_vacuum_evidence_missing")
    elif request.vacuum_angstrom < request.vacuum_minimum_angstrom:
        blockers.append("surface_vacuum_below_minimum")
    if not request.coverage_known:
        blockers.append("surface_coverage_unknown")
    if not request.kpoint_density_ok:
        blockers.append("kpoint_density_not_proven")
    units = request.isolated_reference_units
    coefficient = Fraction(units)
    balance = _reference_balance(compositions, units)
    if balance["status"] == "unavailable":
        inputs_verified = False
        blockers.append("adsorption_reference_composition_missing")
    elif balance["status"] == "mismatch":
        inputs_verified = False
        blockers.append("adsorption_reference_composition_mismatch")

    from chem_compute_vasp.adsorption_method import adsorption_method_review, surface_review

    method_review = adsorption_method_review(runs)
    surface = surface_review(runs)
    for review in (method_review, surface):
        if review["blockers"]:
            inputs_verified = False
            blockers.extend(review["blockers"])
    adsorption_energy = None
    if any(energy is None for energy in energies.values()):
        blockers.append("adsorption_energy_inputs_incomplete")
    elif inputs_verified:
        adsorption_energy = (
            _require_energy(energies["slab_adsorbate"])
            - _require_energy(energies["clean_slab"])
            - coefficient * _require_energy(energies["isolated_adsorbate"])
        )
        if not math.isfinite(adsorption_energy):
            adsorption_energy = None
            blockers.append("adsorption_energy_non_finite")

    blockers = list(dict.fromkeys(blockers))
    status = GateStatus.PASS if not blockers else GateStatus.BLOCKED
    evidence_refs = list(dict.fromkeys([*artifact_refs, *parser_gate_refs]))
    gate = GateResult(
        gate_id=f"vasp.adsorption_energy.real.{request.task_id}",
        status=status,
        severity=Severity.INFO if status == GateStatus.PASS else Severity.HIGH,
        message=(
            "Three real VASP output runs passed the bounded adsorption-energy qualification gate."
            if status == GateStatus.PASS
            else "VASP adsorption-energy qualification is blocked by missing, inconsistent, or unproven evidence."
        ),
        evidence_refs=evidence_refs,
        blockers=blockers,
        recommendations=(
            []
            if status == GateStatus.PASS
            else ["resolve every listed blocker before internal scientific review"]
        ),
    )
    evidence_level = EvidenceLevel.REMOTE_RECEIPT
    # A passing calculation gate is not itself a claim-release gate.  The
    # current parser evidence is a remote receipt, whose ceiling is engineering
    # validation until a product evidence package and independent review exist.
    claim_ceiling = ClaimEligibility.ENGINEERING_VALIDATION
    analysis_id = f"analysis.vasp.adsorption.real.{request.task_id}"
    report: dict[str, object] = {
        "schema_version": "vasp.adsorption.report.real.v1",
        "analysis_id": analysis_id,
        "task_id": request.task_id,
        "energy_terms_ev": energies,
        "endpoint_frame": request.slab_adsorbate.parsed_result.data["outcar_summary"].get("endpoint_frame"),
        "method_review": method_review,
        "surface_review": surface,
        "isolated_reference_units": units,
        "reference_balance": balance,
        "energy_convention": "electronic_free_energy_TOTEN_or_e_fr_energy",
        "adsorption_energy_ev": adsorption_energy,
        "adsorption_energy_ev_per_reference_unit": (
            adsorption_energy / coefficient if adsorption_energy is not None else None
        ),
        "energy_basis": {
            "formula": f"E(slab_adsorbate) - E(clean_slab) - ({units}) * E(isolated_adsorbate)",
            "adsorption_energy_ev": "eV per covered cell",
            "adsorption_energy_ev_per_reference_unit": "eV per whole isolated reference cell, not per adsorbed atom",
            "scope": "Declared reservoir and spin state require independent confirmation. No thermal corrections.",
        },
        "force_values_ev_per_ang": force_values,
        "force_threshold_ev_per_ang": request.force_threshold_ev_per_ang,
        "structure_hashes": structure_hashes,
        "compositions": {role: dict(composition) for role, composition in compositions.items()},
        "reference_state_ref": request.reference_state_ref,
        "method_profile_ref": request.method_profile_ref,
        "structure_package_ref": request.structure_package_ref,
        "qualification_status": status.value,
        "claim_eligibility_ceiling": claim_ceiling.value,
        "evidence_level": evidence_level.value,
        "publication_ready": False,
        "claim_release_allowed": False,
        "blockers": blockers,
    }
    analysis = AnalysisResult(
        task_id=request.task_id,
        analyzer_id="vasp.adsorption_energy.real_directory.v1",
        summary={
            **report,
            "scientific_claims_permitted": False,
            "qualification_ceiling": (
                "internal_review" if status == GateStatus.PASS else "blocked"
            ),
        },
        gate_results=[gate],
    )
    provenance = ProvenanceEvent(
        event_id=f"prov.vasp.adsorption.real.{request.task_id}",
        kind=ProvenanceEventKind.ANALYSIS_COMPLETED,
        task_ref=DomainRef(ref_id=request.task_id, ref_type="calculation_task"),
        artifact_refs=[DomainRef(ref_id=item, ref_type="artifact") for item in artifact_refs],
        gate_refs=[DomainRef(ref_id=gate.gate_id, ref_type="gate_result")],
        metadata={
            "analyzer_id": "vasp.adsorption_energy.real_directory.v1",
            "parser_gate_refs": parser_gate_refs,
            "execution_evidence_refs": execution_refs,
            "isolated_reference_units": units,
            "adsorption_energy_ev": adsorption_energy,
            "publication_ready": False,
        },
    )
    evidence = None
    if artifact_refs:
        evidence = EvidenceRecord(
            evidence_id=f"evidence.vasp.adsorption.real.{request.task_id}",
            level=evidence_level,
            claim_eligibility=claim_ceiling,
            artifact_refs=[DomainRef(ref_id=item, ref_type="artifact") for item in artifact_refs],
            artifact_roles=[ArtifactRole.RAW_OUTPUT] * len(artifact_refs),
            gate_refs=[DomainRef(ref_id=gate.gate_id, ref_type="gate_result")],
            gate_statuses=[gate.status],
            provenance_event_refs=[
                DomainRef(ref_id=provenance.event_id, ref_type="provenance_event")
            ],
            extraction_method="vasp.adsorption_energy.real_directory.v1",
            confidence="three_run_energy_and_structure_gate",
            summary="Three collected VASP output directories were combined into a bounded adsorption-energy report.",
            limitations=[
                "publication_ready=false",
                "scientific claim release is not permitted by this package",
                "product-level authority, independent review, and reproducibility gates remain separate",
            ],
            metadata={
                "analysis_id": analysis_id,
                "blockers": blockers,
                "execution_evidence_refs": execution_refs,
            },
        )
    return VaspRealAdsorptionAnalysisPackage(
        analysis_result=analysis,
        qualification_gate=gate,
        provenance_event=provenance,
        evidence_record=evidence,
        report=report,
        publication_ready=False,
    )


def _selected_total_energy(parsed_result: ParsedResult) -> float | None:
    energy_summary = parsed_result.data.get("energy_summary", {})
    selected_energy = energy_summary.get("selected_total_energy_ev")
    if selected_energy is not None:
        return float(selected_energy)
    energy_without_entropy = parsed_result.data.get("latest_energy_without_entropy_ev")
    return float(energy_without_entropy) if energy_without_entropy is not None else None


def _require_energy(value: float | None) -> float:
    # Callers only reach this after checking that every energy is present.
    if value is None:
        raise ValueError("adsorption_energy_input_missing")
    return float(value)
