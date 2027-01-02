"""Existing VASP qualification gates; parsing does not promote scientific status."""

from __future__ import annotations

from pathlib import Path

from chem_compute_vasp.analyze import (
    VaspRealAdsorptionAnalysisRequest,
    analyze_vasp_real_adsorption_outputs,
)
from chem_compute_vasp.calculation_analysis import assess_directory
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.parse import VaspRealOutputDirectoryRequest, parse_vasp_real_output_directory
from chem_mcp_shared import JsonDict, optional_string
from pydantic import ValidationError

from servers.vasp_incar_profiles import VASP_TASK_FAMILY_MATRIX


def vasp_acceptance_by_family(arguments: JsonDict) -> JsonDict:
    from servers.vasp_compute_audit import vasp_task_readiness_audit
    from servers.vasp_family_checks import vasp_family_result
    from servers.vasp_output_routes import build_postprocess_route, parse_family_output

    workdir = Path(str(arguments["workdir"])).resolve()
    family = normalize_task_family(str(arguments["task_family"]))
    profile = optional_string(arguments.get("profile"))
    result_qualification = build_vasp_result_qualification_gate(arguments)
    family_result = vasp_family_result(
        workdir,
        family,
        "acceptance",
        profile=profile,
        runbook=arguments.get("runbook"),
    )
    parser_result = parse_family_output(family, workdir, arguments.get("runbook"))
    if family in {"relax", "slab", "adsorption"}:
        # POSCAR and CONTCAR can both carry the same replacement mask. Local
        # force diagnostics remain readable but do not attest to the original input.
        from servers.vasp_input_contracts import validate_vasp_input_identity_manifest

        bundle = arguments.get("input_bundle_summary") or {}
        review = {"status": "not_requested", "blockers": []}
        if "input_identity_manifest" in bundle:
            published = bundle["input_identity_manifest"]
            current = (parser_result.get("input_summary") or {}).get("input_manifest")
            if not isinstance(published, dict) or not published.get("structure_identity_sha256"):
                review = {"status": "BLOCK", "blockers": ["published_structure_identity_unavailable"]}
            elif not current:
                review = {"status": "BLOCK", "blockers": ["current_input_manifest_unavailable"]}
            else:
                review = validate_vasp_input_identity_manifest(
                    expected_manifest=published, actual_manifest=current, workdir=workdir, task_family=family,
                )
                # The local parser's manifest may be family-neutral. Show the
                # POSCAR byte identities separately from the two envelope hashes.
                review.update(
                    expected_poscar_sha256=published["structure_identity_sha256"],
                    actual_poscar_sha256=current.get("structure_identity_sha256"),
                    actual_manifest_task_family=current.get("task_family"),
                )
            if review["status"] != "PASS":
                result_qualification["status"] = "BLOCK"
                result_qualification["blockers"].extend(review["blockers"])
        result_qualification["published_input_check"] = review
    postprocess = build_postprocess_route(workdir, family)
    task_readiness_audit = vasp_task_readiness_audit(
        {
            "workdir": str(workdir),
            "task_family": family,
            "stage": "acceptance",
            "runbook": arguments.get("runbook"),
        }
    )
    blockers = list(family_result["blockers"])
    scientific_assessment = None
    if arguments.get("scientific_spec") is not None:
        stage = {"adsorption": "relax", "slab": "relax"}.get(family, family)
        try:
            scientific_assessment = assess_directory(
                workdir, arguments["scientific_spec"], stage=stage,
                input_directory=Path(arguments.get("input_directory") or workdir).resolve(),
            )
            blockers.extend(scientific_assessment["blockers"])
        except (KeyError, OSError, TypeError, ValueError) as exc:
            blockers.append("scientific_assessment_unavailable:" + str(exc))
    # Specialized readers return "ok"; the common acceptance check returns "accepted".
    if parser_result.get("status") not in {"ok", "accepted"}:
        blockers.append(f"{family}_parser_result_incomplete")
    matrix = VASP_TASK_FAMILY_MATRIX.get(family, {})
    remote_file_metadata = arguments.get("remote_file_metadata")
    for output in matrix.get("expected_outputs", []):
        if not vasp_output_present(workdir, output, remote_file_metadata):
            blockers.append(f"missing_expected_output_{output.lower().replace('.', '_')}")
    if task_readiness_audit["status"] in {"BLOCK", "FAIL"}:
        blockers.append("task_readiness_audit_blocked")
    if result_qualification["status"] != "PASS":
        blockers.extend(result_qualification.get("blockers") or [])
    status = "accepted" if not blockers else "rejected"
    return {
        "status": status,
        "workdir": str(workdir),
        "task_family": family,
        "family_check": family_result,
        "parser_result": parser_result,
        "postprocess_route": postprocess,
        "task_readiness_audit": task_readiness_audit,
        "result_qualification": result_qualification,
        **({"scientific_assessment": scientific_assessment} if scientific_assessment is not None else {}),
        "blockers": sorted(set(blockers)),
        "evidence_ceiling": "developer_tool_result_qualification_gate_only",
        "qualification_boundary": (
            "VASP acceptance remains parser/postprocess/readiness evidence only unless "
            "structure, input, method, reference-state, convergence, and evidence-packet "
            "refs are supplied by upstream systems"
        ),
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        "publication_ready": False,
    }


def _adsorption_inputs(arguments: JsonDict, *, parsed: JsonDict | None = None) -> JsonDict:
    def get_run(role):
        if parsed is not None:
            return parsed[role]
        return parse_vasp_real_output_directory(VaspRealOutputDirectoryRequest.model_validate(arguments[role]))

    return dict(
        clean_slab=get_run("clean_slab"),
        isolated_adsorbate=get_run("isolated_adsorbate"),
        reference_state_ref=optional_string(arguments.get("reference_state_ref")),
        method_profile_ref=optional_string(arguments.get("method_profile_ref")),
        structure_package_ref=optional_string(arguments.get("structure_package_ref")),
        vacuum_angstrom=(
            float(arguments["vacuum_angstrom"])
            if arguments.get("vacuum_angstrom") is not None
            else None
        ),
        vacuum_minimum_angstrom=(
            float(arguments["vacuum_minimum_angstrom"])
            if arguments.get("vacuum_minimum_angstrom") is not None
            else None
        ),
        coverage_known=bool(arguments.get("coverage_known", False)),
        kpoint_density_ok=bool(arguments.get("kpoint_density_ok", False)),
        force_threshold_ev_per_ang=float(arguments.get("force_threshold_ev_per_ang", 0.05)),
    )


def _linked_clean_review(arguments: JsonDict, parsed: JsonDict) -> JsonDict:
    """Only a single explicit calculation can reuse a reviewed relaxation → static link."""
    from servers.vasp_adsorption_comparison import review_references

    review = review_references(arguments, energy_runs=parsed)
    link = review["clean_geometry_transfer"]
    problems = []
    if link["status"] != "matched":
        problems.append("clean_geometry_transfer:" + link["status"])
    for role, row in review["observations"].items():
        ref = (row.get("execution_evidence_ref") or "").strip()
        if not ref or (ref.startswith("inventory-") and ref == row["task_id"]):
            problems.append(f"{role}:execution_evidence_missing")
        problems.extend(f"{role}:{issue}" for issue in row["parser_blockers"])
    for key in ("reference_state_ref", "method_profile_ref", "structure_package_ref", "isolated_reference_units"):
        if not optional_string(arguments.get(key)):
            problems.append(key + "_required")
    flags = arguments.get("periodic_boundary_flags", [])
    if sum(flags) != 2:
        problems.append("surface_periodic_axes_required")
    else:
        axis = flags.index(False)
        for role in ("slab_adsorbate", "clean_slab"):
            settings = review["method_review"]["runs"][role]["energy_settings"]
            mesh, offsets = settings.get("mesh"), settings.get("offsets")
            if (mesh and mesh[axis] != 1) or (offsets and abs(offsets[axis] - round(offsets[axis])) > 1e-8):
                problems.append(f"{role}:nonperiodic_sampling_conflict")
    return dict(observations=review["observations"], clean_geometry_transfer=link,
                periodic_boundary_flags=flags, blockers=problems)


def vasp_real_adsorption_qualify(arguments: JsonDict) -> JsonDict:
    """Bridge the real-output parser and adsorption qualification into MCP."""

    try:
        if arguments.get("reference_review_only") is True:
            from servers.vasp_adsorption_comparison import review_references

            return review_references(arguments)
        if arguments.get("configuration_only") is True:
            from servers.vasp_adsorption_comparison import compare_configurations

            return compare_configurations(arguments)
        parsed = None
        linked = {}
        if "clean_relaxation" in arguments or "expected_relaxation_sha256" in arguments["clean_slab"]:
            if not isinstance(arguments["slab_adsorbate"], dict) or "compare_surface" in arguments:
                raise ValueError("linked_relaxation_requires_single_analysis")
            # Check and analyze the same parsed bytes. No labels or evidence refs are invented.
            parsed = {}
            linked = _linked_clean_review(arguments, parsed)
            if linked["blockers"]:
                return dict(status="BLOCK", tool="vasp_real_adsorption_qualify",
                            report=dict(**linked, adsorption_energy_ev=None), blockers=linked["blockers"],
                            publication_ready=False, can_promote_to_success=False, can_promote_to_claim_evidence=False)
            linked.pop("blockers")
        common = _adsorption_inputs(arguments, parsed=parsed)
        if "compare_surface" in arguments:
            from servers.vasp_adsorption_comparison import compare_surfaces

            other = arguments["compare_surface"]
            return compare_surfaces(arguments, common, other, _adsorption_inputs(other))
        if isinstance(arguments["slab_adsorbate"], list):
            from servers.vasp_adsorption_comparison import comparison

            return comparison(arguments, common)
        slab_adsorbate = parsed["slab_adsorbate"] if parsed is not None else parse_vasp_real_output_directory(
            VaspRealOutputDirectoryRequest.model_validate(arguments["slab_adsorbate"])
        )
        request = VaspRealAdsorptionAnalysisRequest(
            task_id=str(arguments["task_id"]),
            slab_adsorbate=slab_adsorbate,
            isolated_reference_units=arguments.get("isolated_reference_units", 1),
            **common,
        )
        package = analyze_vasp_real_adsorption_outputs(request)
    except (KeyError, TypeError, ValueError, ValidationError) as error:
        return {
            "status": "BLOCK",
            "tool": "vasp_real_adsorption_qualify",
            "blockers": ["real_adsorption_request_invalid"],
            "error": str(error),
            "publication_ready": False,
            "can_promote_to_success": False,
            "can_promote_to_claim_evidence": False,
        }
    return {
        "status": package.qualification_gate.status.value.upper(),
        "tool": "vasp_real_adsorption_qualify",
        "report": {**package.report, **linked},
        **({"final_site": {
            "assessment": "unverified",
            "reason": "endpoint_check_requires_series",
            "next_check": "The gate covers energy inputs, not site identity. Use a one-item slab_adsorbate "
                          "array with the builder manifest and hashes, or structure_adsorption_preflight "
                          "with explicit groups and ranges for final contacts only.",
        }} if "endpoint_check" in arguments else {}),
        "qualification_gate": package.qualification_gate.model_dump(mode="json"),
        "provenance_event": package.provenance_event.model_dump(mode="json"),
        "evidence_record": (
            package.evidence_record.model_dump(mode="json")
            if package.evidence_record is not None
            else None
        ),
        "publication_ready": False,
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
    }


def build_vasp_result_qualification_gate(arguments: JsonDict) -> JsonDict:
    from servers.vasp_submit_input_gates import build_vasp_chain_consistency_gate

    required_ref_fields = [
        "structure_package_ref",
        "input_bundle_ref",
        "method_profile_ref",
        "reference_state_ref",
        "convergence_gate_ref",
        "evidence_packet_ref",
    ]
    refs = {field: optional_string(arguments.get(field)) for field in required_ref_fields}
    missing = [field for field, value in refs.items() if not value]
    convergence_gate_status = (
        optional_string(arguments.get("convergence_gate_status")) or ""
    ).upper()
    blockers = []
    if missing:
        blockers.append("result_qualification_refs_missing")
    if convergence_gate_status not in {"PASS", "OK"}:
        blockers.append("convergence_gate_not_passed")
    chain_consistency = build_vasp_chain_consistency_gate(
        structure_package_ref=refs["structure_package_ref"],
        input_bundle_ref=refs["input_bundle_ref"],
        method_profile_ref=refs["method_profile_ref"],
        structure_package_summary=arguments.get("structure_package_summary"),
        input_bundle_summary=arguments.get("input_bundle_summary"),
        mismatch_prefix="result_qualification",
    )
    if chain_consistency["status"] != "PASS":
        blockers.append("result_qualification_chain_mismatch")
        blockers.extend(chain_consistency["blockers"])
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "structure_package_ref": refs["structure_package_ref"],
        "input_bundle_ref": refs["input_bundle_ref"],
        "method_profile_ref": refs["method_profile_ref"],
        "reference_state_ref": refs["reference_state_ref"],
        "convergence_gate_ref": refs["convergence_gate_ref"],
        "convergence_gate_status": convergence_gate_status or None,
        "evidence_packet_ref": refs["evidence_packet_ref"],
        "chain_consistency": chain_consistency,
        "result_qualification_gate_ref": optional_string(
            arguments.get("result_qualification_gate_ref")
        ),
        "missing_refs": missing,
        "blockers": blockers,
        "evidence_ceiling": "developer_tool_result_qualification_gate_only",
        "qualification_boundary": (
            "Result qualification only verifies handoff refs and convergence gate status; "
            "it does not resolve refs, compute reference states, build evidence packets, "
            "approve final scientific success, or release claims"
        ),
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        "publication_ready": False,
    }


def vasp_output_present(workdir: Path, output: str, remote_file_metadata: object | None) -> bool:
    if (workdir / output).exists() or (workdir / f"{output}.tail").exists():
        return True
    if isinstance(remote_file_metadata, dict):
        metadata = remote_file_metadata.get(output)
        return bool(isinstance(metadata, dict) and metadata.get("exists"))
    return False
