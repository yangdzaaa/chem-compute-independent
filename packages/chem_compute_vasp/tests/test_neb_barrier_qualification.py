from __future__ import annotations

import importlib
import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest
from chem_compute_core.contracts import (
    ClaimEligibility,
    DomainRef,
    GateResult,
    GateStatus,
    Severity,
)
from chem_compute_core.structure_review import (
    StructureReviewOutcome,
    canonical_model_sha256,
)
from chem_compute_core.transport_observation import (
    TransportExecutionLocation,
    TransportKind,
    TransportObservationReceipt,
    TransportOperation,
    TransportPathDomain,
    TransportReceiptStatus,
)
from chem_compute_vasp.neb_barrier_qualification import (
    VaspNebBackendAnalysisEvidence,
    VaspNebBarrierQualification,
    VaspNebBarrierQualificationCeiling,
    VaspNebBarrierQualificationProfile,
    VaspNebBarrierQualificationRequest,
    VaspNebInputQualificationEvidence,
    VaspNebStructureReviewQualificationBinding,
    qualify_vasp_neb_barrier,
)
from chem_compute_vasp.neb_observation import (
    VaspNebImageObservation,
    VaspNebObservation,
    VaspNebObservationOperation,
    VaspNebObservationStatus,
    VaspStructureFingerprint,
)
from chem_compute_vasp.neb_structure_review import (
    VaspNebAdjacentStepMetric,
    VaspNebImageMetric,
    VaspNebPathEvidence,
)
from chem_compute_vasp.scientific_gates import (
    VaspMethodProfileBinding,
    VaspPathQualityGateInput,
    evaluate_path_quality_gate,
)
from pydantic import ValidationError

import chem_compute_vasp as vasp

EVALUATED_AT = datetime(2026, 7, 27, 1, 0, tzinfo=UTC)
REMOTE_ROOT = "/home/gengzi/yzw/vasp/projects/neb-qualification"
IMAGE_IDS = ("00", "01", "02")
SEQUENCE_SHA256 = "a" * 64
METHOD_PROFILE = VaspMethodProfileBinding(
    profile_id="vasp.h.diffusion.ci-neb",
    profile_version="1",
    profile_sha256="1" * 64,
)
BACKEND_ID = "pymatgen.analysis.transition_state.NEBAnalysis"


def _ref(ref_id: str, ref_type: str) -> DomainRef:
    return DomainRef(ref_id=ref_id, ref_type=ref_type)


def _gate(gate_id: str, status: GateStatus = GateStatus.PASS) -> GateResult:
    blockers = [] if status is GateStatus.PASS else [f"{gate_id}_blocked"]
    return GateResult(
        gate_id=gate_id,
        status=status,
        severity=Severity.INFO if not blockers else Severity.HIGH,
        message="passed" if not blockers else "blocked",
        evidence_refs=[f"evidence.{gate_id}"],
        blockers=blockers,
    )


def _transport() -> TransportObservationReceipt:
    return TransportObservationReceipt(
        operation=TransportOperation.SNAPSHOT,
        execution_location=TransportExecutionLocation.FIXTURE,
        transport=TransportKind.FIXTURE,
        target="yzw-cluster",
        client_workdir=None,
        observed_at=EVALUATED_AT,
        status=TransportReceiptStatus.COMPLETED,
    )


def _fingerprint(image_id: str) -> VaspStructureFingerprint:
    digit = str(int(image_id) + 2)
    return VaspStructureFingerprint(
        source_file="POSCAR" if image_id in {"00", "02"} else "CONTCAR",
        atom_count=2,
        species=("H",),
        counts=(2,),
        coordinate_mode="direct",
        selective_dynamics=False,
        cell_representation_sha256=digit * 64,
        species_order_sha256="e" * 64,
        structure_representation_sha256=(str(int(image_id) + 5) * 64)[:64],
    )


def _observation(
    *,
    energies: tuple[float | None, ...] = (-10.0, -9.2, -9.8),
    internal_force: float | None = 0.03,
    required_accuracy: str = "reached",
    fatal: bool = False,
    status: VaspNebObservationStatus = VaspNebObservationStatus.COMPLETED,
    parser_blockers: tuple[str, ...] = (),
) -> VaspNebObservation:
    roles = ("initial", "internal", "final")
    images = tuple(
        VaspNebImageObservation(
            image_id=image_id,
            role=role,
            requested_workdir=f"{REMOTE_ROOT}/{image_id}",
            resolved_workdir=f"{REMOTE_ROOT}/{image_id}",
            ionic_step=4,
            final_energy_ev=energy,
            max_force_ev_per_ang=(internal_force if role == "internal" else 0.0),
            required_accuracy=required_accuracy,
            runtime_fatal_markers=(
                ("ZBRENT: fatal error",) if fatal and role == "internal" else ()
            ),
            runtime_fatal_status=("observed" if fatal and role == "internal" else "none_observed"),
            structure=_fingerprint(image_id),
            local_moments=(),
            local_moments_status="missing",
            parser_blockers=(),
        )
        for image_id, role, energy in zip(IMAGE_IDS, roles, energies, strict=True)
    )
    return VaspNebObservation(
        request_id="neb-observation:qualification",
        operation=VaspNebObservationOperation.CHECK,
        source_snapshot_id="monitor-snapshot:qualification",
        observed_at=EVALUATED_AT,
        target="yzw-cluster",
        requested_workdir=REMOTE_ROOT,
        path_domain=TransportPathDomain.REMOTE_POSIX,
        transport_receipt=_transport(),
        status=status,
        images=images,
        snapshot_runtime_fatal_markers=(),
        snapshot_runtime_fatal_status="none_observed",
        parser_blockers=parser_blockers,
    )


def _path_evidence(*, image_ids: tuple[str, ...] = IMAGE_IDS, risky: bool = False) -> VaspNebPathEvidence:
    return VaspNebPathEvidence.issue(
        profile_ref=_ref("vasp.neb.structure-review@1", "structure_review_profile"),
        profile_version="1",
        sequence_semantic_sha256=SEQUENCE_SHA256,
        image_ids=image_ids,
        image_metrics=tuple(
            VaspNebImageMetric(image_id=image_id, minimum_distance_angstrom=0.74)
            for image_id in image_ids
        ),
        adjacent_steps=tuple(
            VaspNebAdjacentStepMetric(
                from_image_id=left,
                to_image_id=right,
                max_mic_displacement_angstrom=0.2,
                mean_mic_displacement_angstrom=0.1,
            )
            for left, right in pairwise(image_ids)
        ),
        rule_flags=("vasp.neb.adjacent_displacement",) if risky else (),
        risk_image_ids=("01",) if risky else (),
    )


def _profile() -> VaspNebBarrierQualificationProfile:
    return VaspNebBarrierQualificationProfile.issue(
        profile_id="vasp.h.diffusion.neb-barrier-qualification",
        profile_version="1",
        method_profile=METHOD_PROFILE,
        minimum_total_images=3,
        maximum_tangent_force_ev_per_ang=0.05,
        maximum_observed_cartesian_force_ev_per_ang=0.05,
        maximum_adjacent_energy_jump_ev=1.0,
        require_internal_required_accuracy=True,
        require_climbing_image=True,
        require_internal_energy_peak=True,
        allow_structure_review_warnings=False,
        allowed_analysis_backends=(BACKEND_ID,),
    )


def _input_evidence(
    *,
    image_ids: tuple[str, ...] = IMAGE_IDS,
    lclimb: bool = True,
    gate_status: GateStatus = GateStatus.PASS,
) -> VaspNebInputQualificationEvidence:
    return VaspNebInputQualificationEvidence.issue(
        input_set_ref=_ref("vasp-neb-input.fixture", "materialized_input_bundle"),
        input_set_sha256="2" * 64,
        incar_sha256="3" * 64,
        method_profile=METHOD_PROFILE,
        image_ids=image_ids,
        neb_images=len(image_ids) - 2,
        isif=2,
        ibrion=3,
        iopt=3,
        lclimb=lclimb,
        spring=-5.0,
        potim=0.0,
        lwave=False,
        lcharg=False,
        input_consistency_gate=_gate("vasp.neb.input", gate_status),
        parameter_reason_gate=_gate("vasp.neb.parameter-reasons", gate_status),
    )


def _analysis(
    observation: VaspNebObservation,
    *,
    energies: tuple[float, ...] | None = None,
    tangent_force: float = 0.02,
    full_readback: bool = True,
) -> VaspNebBackendAnalysisEvidence:
    image_ids = tuple(image.image_id for image in observation.images)
    parsed_energies = tuple(float(image.final_energy_ev) for image in observation.images)
    return VaspNebBackendAnalysisEvidence.issue(
        backend_id=BACKEND_ID,
        backend_version="2026.5.4",
        source_snapshot_id=observation.source_snapshot_id,
        observation_sha256=canonical_model_sha256(observation),
        image_ids=image_ids,
        reaction_coordinates_angstrom=tuple(i * 0.5 for i in range(len(image_ids))),
        energies_ev=energies or parsed_energies,
        tangent_forces_ev_per_ang=(0.0,) + (tangent_force,) * (len(image_ids) - 2) + (0.0,),
        structure_artifact_refs=tuple(
            _ref(f"artifact.structure.{image_id}", "artifact") for image_id in image_ids
        ),
        outcar_artifact_refs=tuple(
            _ref(f"artifact.outcar.{image_id}", "artifact") for image_id in image_ids
        ),
        artifact_manifest_sha256="4" * 64,
        full_artifact_readback_verified=full_readback,
    )


def _review_binding(
    path_evidence: VaspNebPathEvidence,
    *,
    outcome: StructureReviewOutcome = StructureReviewOutcome.PASS,
    valid_until: datetime | None = None,
) -> VaspNebStructureReviewQualificationBinding:
    return VaspNebStructureReviewQualificationBinding.issue(
        receipt_ref=_ref("structure-review.fixture", "structure_review_receipt"),
        receipt_sha256="5" * 64,
        outcome=outcome,
        issued_at=EVALUATED_AT - timedelta(minutes=5),
        valid_until=valid_until or EVALUATED_AT + timedelta(days=1),
        path_evidence_ref=_ref(path_evidence.evidence_id, "vasp_neb_path_evidence"),
        path_evidence_sha256=path_evidence.content_sha256,
        image_ids=path_evidence.image_ids,
        sequence_semantic_sha256=path_evidence.sequence_semantic_sha256,
    )


def _request(
    *,
    observation: VaspNebObservation | None = None,
    path_evidence: VaspNebPathEvidence | None = None,
    input_evidence: VaspNebInputQualificationEvidence | None = None,
    analysis: VaspNebBackendAnalysisEvidence | None = None,
    review_binding: VaspNebStructureReviewQualificationBinding | None = None,
    path_gate_force: float = 0.02,
) -> VaspNebBarrierQualificationRequest:
    observation = observation or _observation()
    path_evidence = path_evidence or _path_evidence()
    input_evidence = input_evidence or _input_evidence()
    analysis = analysis or _analysis(observation)
    review_binding = review_binding or _review_binding(path_evidence)
    path_quality = evaluate_path_quality_gate(
        VaspPathQualityGateInput(
            method_profile=METHOD_PROFILE,
            image_count=len(observation.images),
            rmsd_max=0.2,
            rmsd_limit=0.5,
            spacing_cv=0.1,
            spacing_cv_limit=0.25,
            force_path_max=path_gate_force,
            force_path_limit=0.05,
            evidence_refs=(path_evidence.evidence_id, analysis.analysis_id),
        )
    )
    return VaspNebBarrierQualificationRequest(
        request_id="neb-barrier-qualification:test",
        task_ref=_ref("task.neb.fixture", "task"),
        evaluated_at=EVALUATED_AT,
        profile=_profile(),
        input_evidence=input_evidence,
        observation=observation,
        analysis_evidence=analysis,
        path_evidence=path_evidence,
        structure_review=review_binding,
        path_quality_assessment=path_quality,
    )


def test_neb_barrier_qualification_passes_only_as_internal_review_candidate() -> None:
    result = qualify_vasp_neb_barrier(_request())

    assert result.gate.status is GateStatus.PASS
    assert (
        result.qualification_ceiling is VaspNebBarrierQualificationCeiling.INTERNAL_REVIEW_CANDIDATE
    )
    assert result.claim_eligibility is ClaimEligibility.INTERNAL_REVIEW
    assert result.transition_image_id == "01"
    assert result.relative_energies_ev == pytest.approx((0.0, 0.8, 0.2))
    assert result.forward_barrier_ev == pytest.approx(0.8)
    assert result.reverse_barrier_ev == pytest.approx(0.6)
    assert result.reaction_energy_ev == pytest.approx(0.2)
    assert result.maximum_tangent_force_ev_per_ang == pytest.approx(0.02)
    assert result.maximum_observed_cartesian_force_ev_per_ang == pytest.approx(0.03)
    assert result.barrier_analysis_method == "discrete_maximum_image"
    assert result.interpolated_barrier_ev is None
    assert result.scientific_success is False
    assert result.accepted_candidate is False
    assert result.publication_ready is False
    assert result.claim_release_performed is False
    assert result.capability_promotion_performed is False
    assert VaspNebBarrierQualification.model_validate(result.model_dump(mode="json")) == result


def test_neb_barrier_qualification_is_exported_from_vasp_package() -> None:
    assert vasp.qualify_vasp_neb_barrier is qualify_vasp_neb_barrier
    assert vasp.VaspNebBarrierQualification is VaspNebBarrierQualification


def test_neb_barrier_qualification_mcp_projection_preserves_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    sys.modules.pop("servers.vasp", None)
    mcp_vasp = importlib.import_module("servers.vasp")
    request = _request()

    result = mcp_vasp.vasp_neb_qualify_barrier({"request": request.model_dump(mode="json")})
    expected = qualify_vasp_neb_barrier(request).model_dump(mode="json")

    assert result == expected
    assert result["qualification_ceiling"] == "internal_review_candidate"
    assert result["scientific_success"] is False
    spec = next(item for item in mcp_vasp.tools() if item.name == "vasp_neb_qualify_barrier")
    assert spec.input_schema["required"] == ["request"]
    assert spec.input_schema["properties"]["request"]["type"] == "object"
    with pytest.raises(ValidationError):
        mcp_vasp.vasp_neb_qualify_barrier({"request": {}})


def test_neb_barrier_qualification_source_mcp_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        result = call_mcp_tool(
            process,
            "vasp_neb_qualify_barrier",
            {"request": _request().model_dump(mode="json")},
        )
    finally:
        process.kill()

    assert result["gate"]["status"] == "pass"
    assert result["qualification_ceiling"] == "internal_review_candidate"
    assert result["scientific_success"] is False


def test_neb_thermal_endpoint_closure_stdio(tmp_path, monkeypatch):
    import hashlib

    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    binding = {"tolerance_ev": 1e-5}
    example = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_qualify_barrier", case="neb_enthalpy")
    correction = example["arguments"]["harmonic_correction"]
    enthalpy = correction.pop("fixed_cell_enthalpy")
    temperatures = correction.pop("temperatures_k")
    correction["endpoint_comparison"] = binding
    from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint

    obs = _observation()
    images = []
    structures = []
    for image, x in zip(obs.images, (9.8,0,.2), strict=True):
        geom = tmp_path / (image.image_id + ".vasp")
        geom.write_text(f"H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n2\nCartesian\n{x} 0 0\n5 5 5\n")
        structures.append(str(geom))
        fingerprint = parse_neb_structure_fingerprint(geom.read_text(), source_file=image.structure.source_file)
        images.append(image.model_copy(update={"structure": fingerprint}))
    req = _request(observation=obs.model_copy(update={"images": tuple(images)}))
    correction["direction"] = dict(image_structures=structures, min_overlap=.9, displacement_angstrom=.05)
    frequency_structures = correction["frequency_structures"]
    for state, image, geometry in zip(frequency_structures, req.observation.images, structures, strict=True):
        directory = tmp_path / "frequency" / state
        directory.mkdir(parents=True)
        poscar = directory / "POSCAR"
        poscar.write_bytes(Path(geometry).read_bytes())
        frequency_structures[state] = str(poscar)
        path = directory / "OUTCAR"
        label = "f/i" if state == "transition" else "f"
        path.write_text("Iteration 1( 1)\naborting loop because EDIFF is reached\n"
                        f"1 {label} = 2 THz 66.7 cm-1 8.3 meV\n X Y Z dx dy dz\n"
                        "0 0 0 -1 0 0\n5 5 5 0 0 0\n2 f = 3 THz 100 cm-1 12.4 meV\n"
                        "General timing and accounting informations\n")
        correction[state + "_outcar"] = str(path)
        if state != "transition":
            binding[state] = dict(
                structure_representation_sha256=image.structure.structure_representation_sha256,
                frequency_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                energy_ev=image.final_energy_ev, adsorption_free_energy_ev_per_cell=image.final_energy_ev + 9,
                conditions={"temperature_k": 300}, fixed_settings={"ENCUT": 500},
                clean_reference="relaxed_clean", reference_states={"clean": "same"},
            )
    args = {"request": req.model_dump(mode="json"), "harmonic_correction": correction}
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
           "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "cache"),
           "CHEM_COMPUTE_AUTHORITY_DB": str(tmp_path / "cache" / "authority.sqlite3"),
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
    (tmp_path / "cache").mkdir()
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": "vasp_neb_qualify_barrier", "detail": "full",
        })
        harmonic_schema = schema["tools"][0]["inputSchema"]["properties"]["harmonic_correction"]
        assert "temperatures_k" in harmonic_schema["properties"]
        assert "required" not in harmonic_schema["properties"]["frequency_input_sha256"]

        def run():
            reply = call_mcp_tool(process, "chem_compute_call_tool", {
                **example, "arguments": args,
            })
            assert reply["call_status"] == "ok" and not reply["can_promote_to_success"], reply
            return reply["result"]
        report = run()
        assert report["endpoint_comparison"]["closure_error_ev"] == pytest.approx(0)
        binding["initial"]["conditions"] = {"temperature_k": 300, "che": {"electrons_consumed": 1}}
        binding["final"]["conditions"] = {"temperature_k": 300, "che": {"electrons_consumed": 0}}
        assert run()["endpoint_comparison"]["blockers"] == ["endpoint_mismatch:conditions"]
        binding["final"]["conditions"]["che"]["electrons_consumed"] = 1
        assert run()["endpoint_comparison"]["conditions"] == binding["initial"]["conditions"]
        direction_paths = correction["direction"]["image_structures"]
        correction["direction"]["image_structures"] = direction_paths[:2]
        assert run()["harmonic_barriers"]["direction"]["expected_image_ids"] == ["00", "01", "02"]
        correction["direction"]["image_structures"] = [str(tmp_path / "missing"), direction_paths[1], direction_paths[0]]
        blocked = run()
        assert set(blocked["harmonic_barriers"]["direction"]["retry_images"]) == {"00", "02"}
        assert blocked["endpoint_comparison"]["status"] == "blocked"
        correction["direction"]["image_structures"] = direction_paths
        assert run()["endpoint_comparison"]["status"] == "review"
        assert report["harmonic_barriers"]["state_frequency_binding"] == "observed_frequency_poscar"
        binding["initial"]["frequency_poscar_sha256"] = hashlib.sha256(Path(structures[0]).read_bytes()).hexdigest()
        assert run()["endpoint_comparison"]["status"] == "review"
        correction["frequency_structures"]["initial"] = structures[-1]
        original_final_geometry = correction["frequency_structures"]["final"]
        correction["frequency_structures"]["final"] = str(tmp_path / "missing-final-poscar")
        mismatch = run()["harmonic_barriers"]
        assert mismatch["reason"] == "frequency_geometry_mismatch:initial"
        assert mismatch["ready_frequency_states"] == ["transition"]
        assert mismatch["retry_frequency_artifacts"]["initial"][0]["path"] == structures[-1]
        assert mismatch["retry_frequency_artifacts"]["final"][0]["reason"] == "frequency_geometry_missing:final"
        assert "forward" not in mismatch
        correction["frequency_structures"]["final"] = original_final_geometry
        correction["frequency_structures"]["initial"] = structures[0]
        binding["initial"]["frequency_poscar_sha256"] = "0" * 64
        assert "endpoint_frequency_geometry_mismatch:initial" in run()["endpoint_comparison"]["blockers"]
        del binding["initial"]["frequency_poscar_sha256"]
        assert report["endpoint_comparison"]["reaction_free_energy_ev"] == pytest.approx(.2)
        rates = report["endpoint_comparison"]["tst"]
        assert rates["mode_direction_verified"]
        assert rates["downhill_evidence_status"] == "unavailable"
        assert rates["direction"]["forward_displacement_angstrom"][0] == pytest.approx([.05,0,0])
        assert [row["image_id"] for row in rates["direction"]["image_bindings"]] == ["00", "01", "02"]
        correction["temperatures_k"] = temperatures
        correction["fixed_cell_enthalpy"] = enthalpy
        assert run()["harmonic_barriers"]["reason"] == "enthalpy_requires_frequency_poscar_beside_outcar:initial"
        correction["frequency_structures"]["initial"] = str(tmp_path / "frequency/initial/POSCAR")
        qualified = run()
        thermal_report = qualified["harmonic_barriers"]
        grid = thermal_report["temperature_rows"]
        from chem_compute_campaign.bridge_thermochemistry import EV_TO_KJ_MOL, checked_enthalpy
        from scipy.constants import electron_volt

        assert thermal_report["fixed_cell_enthalpy_conditions"]["pressure_volume_ev"] == pytest.approx(
            1000 * 1e-21 / electron_volt)
        for row in grid:
            evidence = row["enthalpy_evidence"]
            h = {role: checked_enthalpy(
                source, temperature=row["temperature_k"], reference=enthalpy["reference_state"],
                source=thermal_report["states"][role]["outcar_sha256"],
            ) / EV_TO_KJ_MOL for role, source in evidence.items()}
            assert row["forward"]["fixed_cell_activation_enthalpy_ev"] == pytest.approx(h["transition"] - h["initial"])
            assert row["reverse"]["fixed_cell_activation_enthalpy_ev"] == pytest.approx(h["transition"] - h["final"])
            assert row["fixed_cell_reaction_enthalpy_ev"] == pytest.approx(.2)
        for side in ("forward", "reverse"):
            assert grid[1][side]["harmonic_free_energy_barrier_ev"] == pytest.approx(
                report["harmonic_barriers"][side]["harmonic_free_energy_barrier_ev"])
        assert all(row["reaction_harmonic_free_energy_ev"] == pytest.approx(.2) for row in grid)
        correction["reuse_frequency_observations"] = True
        method_inputs = {}
        for role, name in correction["frequency_structures"].items():
            directory = Path(name).parent
            files = {"INCAR": b"ENCUT=500\nIBRION=5\n", "KPOINTS": b"Gamma\n0\nGamma\n1 1 1\n", "POTCAR": b"fixture H\n"}
            for file, body in files.items():
                (directory / file).write_bytes(body)
            method_inputs[role] = {file: hashlib.sha256(body).hexdigest() for file, body in files.items()}
        correction["frequency_input_sha256"] = method_inputs
        first = run()["harmonic_barriers"]
        assert first["frequency_input_binding"] == "collected_files_match_declared_sha256"
        assert not any(row["reused"] for row in first["frequency_replay"].values())
        assert all(row["outcar_bytes_read"] > 0 for row in first["frequency_replay"].values())
        correction["temperatures_k"] = [250, 300, 450]
        updated_grid = run()["harmonic_barriers"]
        assert all(row == {"reused": True, "outcar_bytes_read": 0}
                   for row in updated_grid["frequency_replay"].values())
        assert updated_grid["temperature_rows"][1] == first["temperature_rows"][1]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        after_restart = run()["harmonic_barriers"]
        assert after_restart == updated_grid
        final_freq = Path(correction["final_outcar"])
        with final_freq.open("a") as stream:
            stream.write("\n")
        replay = run()["harmonic_barriers"]["frequency_replay"]
        assert [role for role, row in replay.items() if not row["reused"]] == ["final"]
        next((tmp_path / "cache/vasp-neb-frequency").glob("*.json")).write_text("corrupt")
        assert run()["harmonic_barriers"]["status"] == "review"
        method = final_freq.parent / "INCAR"
        original_method = method.read_bytes()
        method.write_bytes(b"ENCUT=450\nIBRION=5\n")
        transition_kpoints = Path(correction["transition_outcar"]).with_name("KPOINTS")
        original_kpoints = transition_kpoints.read_bytes()
        transition_kpoints.unlink()
        mismatch = run()["harmonic_barriers"]
        assert mismatch["reason"] == "frequency_input_missing:transition:KPOINTS"
        assert mismatch["ready_frequency_states"] == ["initial"]
        final_artifact, = mismatch["retry_frequency_artifacts"]["final"]
        assert final_artifact["reason"] == "frequency_input_mismatch:final:INCAR"
        assert final_artifact["expected_sha256"] == method_inputs["final"]["INCAR"]
        assert all(row["reused"] for row in mismatch["frequency_replay"].values())
        transition_kpoints.write_bytes(original_kpoints)
        method.write_bytes(original_method)
        transition_expected = correction["frequency_input_sha256"].pop("transition")
        missing_expectation = run()["harmonic_barriers"]
        assert missing_expectation["reason"] == "frequency_input_expectation_missing:transition"
        assert missing_expectation["ready_frequency_states"] == ["initial", "final"]
        assert missing_expectation["retry_frequency_artifacts"]["transition"][0]["artifact"] == "INCAR/KPOINTS/POTCAR"
        correction["frequency_input_sha256"]["transition"] = transition_expected
        method.write_bytes(original_method)
        assert run()["harmonic_barriers"]["frequency_input_binding"] == "collected_files_match_declared_sha256"
        original_final = final_freq.read_bytes()
        final_freq.unlink()
        missing = run()["harmonic_barriers"]
        assert missing["ready_frequency_states"] == ["initial", "transition"]
        assert missing["retry_frequency_states"] == {
            "final": {"reason": "frequency_outcar_missing_or_unreadable", "outcar": str(final_freq.resolve())},
        }
        assert all(row["reused"] and row["outcar_bytes_read"] == 0 for row in missing["frequency_replay"].values())
        final_freq.write_text("Iteration 1( 1)\n")
        partial = run()["harmonic_barriers"]
        assert partial["retry_frequency_states"]["final"]["reason"] == "frequency_outcar_incomplete_changed_or_unconverged"
        assert partial["ready_frequency_states"] == ["initial", "transition"]
        final_freq.write_bytes(original_final)
        recovered = run()["harmonic_barriers"]
        assert recovered["status"] == "review"
        assert not recovered["frequency_replay"]["final"]["reused"]
        del correction["reuse_frequency_observations"]
        del correction["frequency_input_sha256"]
        final_freq.write_bytes(original_final.rstrip() + b"\n")
        from test_periodic_neb_handoff import network

        campaign = "chem_compute_campaign_plan_followups"
        campaign_schema = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tool": campaign, "detail": "full",
        })
        assert campaign_schema["status"] == "ok"
        data = network(qualified)
        for state in [*data["species"].values(), *data["steps"]]:
            state["reference_state"] = enthalpy["reference_state"]
        handoff = data["steps"][-1]["neb"]
        handoff["reference_state"] = enthalpy["reference_state"]
        handoff["enthalpy_evidence"] = thermal_report["enthalpy_evidence"]
        followups = {"task": {"task_id": "neb-enthalpy", "task_family": "microkinetics",
                             "gate_status": "PASS", "handoff": data}}
        kinetics = call_mcp_tool(process, campaign, followups)
        assert kinetics["status"] == "ok", kinetics
        rate_step = kinetics["required_followups"][0]["rates"][-1]
        assert rate_step["neb_evidence"]["enthalpy"]["reaction_enthalpy_kj_mol"] == pytest.approx(.2 * EV_TO_KJ_MOL)
        handoff["enthalpy_evidence"]["final"]["zero_point_energy_ev"] = .01
        duplicate = call_mcp_tool(process, campaign, followups)
        assert duplicate["caveats"] == ["choose_total_or_component_enthalpy"]
        del correction["temperatures_k"]
        del correction["fixed_cell_enthalpy"]
        for state in ("initial", "final"):
            endpoint = binding[state]
            endpoint["neb_reference"] = {"energy_convention": "toten", "energy_ev": endpoint["energy_ev"]}
            endpoint["energy_convention"] = "sigma_to_zero"
        assert run()["endpoint_comparison"]["status"] == "review"
        del binding["final"]["neb_reference"]
        assert "endpoint_energy_convention_mismatch:final" in run()["endpoint_comparison"]["blockers"]
        for state in ("initial", "final"):
            binding[state].pop("neb_reference", None)
            del binding[state]["energy_convention"]
        assert report["harmonic_barriers"]["forward"]["closure_error_ev"] == pytest.approx(0)
        correction["direction"]["image_structures"] = structures[::-1]
        assert run()["endpoint_comparison"]["status"] == "blocked"
        correction["direction"]["image_structures"] = structures
        assert rates["direction"]["downhill_relaxations_verified"] is False
        runs = {}
        for side, sign in (("forward", 1), ("reverse", -1)):
            directory = tmp_path / side
            directory.mkdir()
            runs[side] = [str(directory)]
            for name, x in (("POSCAR", sign*.05), ("CONTCAR", sign*.2)):
                (directory/name).write_text(Path(structures[1]).read_text().replace(
                    "Cartesian\n0 0 0", f"Cartesian\n{x%10} 0 0"))
            (directory/"INCAR").write_text("ENCUT=500\nIBRION=2\nNSW=5\nEDIFFG=-0.02\n")
            (directory/"POTCAR").write_text("fixture H\n")
            (directory/"KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
            records = []
            for i, u in enumerate((sign*.25, sign),1):
                # Tilted double well with extrema at -1, 0, +1.
                energy = -9.2 + .7*(u**4-2*u**2) + .05*(5*u**3-3*u**5)
                records.append(f"Iteration {i}( 1)\naborting loop because EDIFF is reached\n"
                               "POSITION TOTAL-FORCE (eV/Angst)\n----------\n"
                               f"{u*.2} 0 0 0 0 0\n5 5 5 0 0 0\ntotal drift: 0 0 0\n"
                               f"free energy TOTEN = {energy:.8f} eV\n")
            (directory/"OUTCAR").write_text("".join(records)+"reached required accuracy\nGeneral timing and accounting informations\n")
        correction["direction"]["downhill"] = dict(**runs, distance_tolerance_angstrom=.001,
                                                     energy_tolerance_ev=.001, energy_kind="TOTEN")
        def review():
            return run()["harmonic_barriers"]["direction"]
        assert review()["downhill_relaxations_verified"]
        assert run()["endpoint_comparison"]["tst"]["downhill_evidence_status"] == (
            "verified_geometry_and_energy_executed_cell_unknown"
        )
        reverse = Path(runs["reverse"][0]) / "OUTCAR"
        reverse_bytes = reverse.read_bytes()
        reverse.unlink()
        reverse.hardlink_to(Path(runs["forward"][0]) / "OUTCAR")
        assert review()["downhill"]["reverse"]["reason"] == "repeated_relaxation_outcar"
        reverse.unlink()
        reverse.write_bytes(reverse_bytes)
        correction["direction"]["downhill"]["reuse_observations"] = True
        assert review()["downhill_relaxations_verified"]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides=env)
        initialize_mcp(process)
        warm = review()["downhill"]
        assert all(row["segments"][0]["reused"] for row in warm.values())
        assert all(row["segments"][0]["outcar_bytes_read"] == 0 for row in warm.values())
        next((tmp_path/"cache"/"neb-relaxations").glob("*.json")).unlink()
        assert sum(row["segments"][0]["reused"] for row in review()["downhill"].values()) == 1
        original = (directory/"OUTCAR").read_text()
        (directory/"OUTCAR").write_text(original+"\n")
        changed = review()["downhill"]
        assert changed["forward"]["segments"][0]["reused"]
        assert changed["forward"]["segments"][0]["outcar_bytes_read"] == 0
        assert not changed["reverse"]["segments"][0]["reused"]
        assert changed["reverse"]["segments"][0]["outcar_bytes_read"] == (directory/"OUTCAR").stat().st_size
        (directory/"OUTCAR").write_text(original.replace("Iteration 2", "Iteration 3"))
        assert review()["downhill"]["reverse"]["reason"] == "nonconsecutive_ionic_iterations"
        for endpoint in ("initial","final"):
            binding[endpoint]["fixed_settings"]["ENCUT"] = 520
        assert run()["endpoint_comparison"]["status"] == "blocked"
        for endpoint in ("initial","final"):
            binding[endpoint]["fixed_settings"]["ENCUT"] = 500
        for invalid in (original+"vasp.6.4\n", original.replace("-10.00000000 eV","-9.5 eV"),
                        original.replace("5 5 5 0 0 0\n","")):
            assert invalid != original
            (directory/"OUTCAR").write_text(invalid)
            assert review()["status"] == "blocked"
        (directory/"OUTCAR").write_text(original)
        incar_path = directory/"INCAR"
        original_incar = incar_path.read_text()
        incar_path.write_text(original_incar+"\nISIF=3\n")
        assert review()["downhill"]["reverse"]["reason"] == "downhill_requires_fixed_cell"
        incar_path.write_text(original_incar+"\nICHARG=11\n")
        assert review()["downhill"]["reverse"]["reason"] == "downhill_requires_self_consistent_charge"
        incar_path.write_text(original_incar)
        (directory/"OUTCAR").write_text("ISIF = 3\n"+original)
        assert review()["downhill"]["reverse"]["reason"] == "downhill_executed_setting_mismatch:ISIF"
        for side in ("forward", "reverse"):
            with (Path(runs[side][0]) / "INCAR").open("a") as handle:
                handle.write("LSORBIT=F\n")
        (directory/"OUTCAR").write_text("LSORBIT = T\n"+original)
        mixed_method = review()["downhill"]
        assert mixed_method["reverse"]["reason"] == "downhill_executed_setting_mismatch:LSORBIT"
        assert mixed_method["forward"]["segments"][0]["outcar_bytes_read"] == 0
        (directory/"OUTCAR").write_text(original)
        swapped = original.split("Iteration 2")[0].replace("Iteration 1","Iteration 2").replace(
            "-0.05 0 0 0 0 0\n5 5 5 0 0 0", "5 5 5 0 0 0\n-0.05 0 0 0 0 0")
        (directory/"OUTCAR").write_text(original.replace("Iteration 2", swapped+"Iteration 3"))
        assert review()["downhill"]["reverse"]["reason"] == "ambiguous_atom_mapping"
        (directory/"OUTCAR").write_text(original)
        final = directory/"CONTCAR"
        pos = final.read_text()
        final.write_text(pos.replace("9.8 0 0\n5 5 5", "5 5 5\n9.8 0 0"))
        assert review()["status"] == "blocked"
        final.write_text(pos)
        import shutil

        restart = tmp_path/"reverse-restart"
        shutil.copytree(directory,restart)
        first, _ = original.split("Iteration 2")
        (directory/"OUTCAR").write_text(first+"General timing and accounting informations\n")
        final.write_bytes((directory/"POSCAR").read_bytes())
        correction["direction"]["downhill"]["reverse"].append(str(restart))
        assert review()["downhill_relaxations_verified"]
        correction["direction"]["downhill"]["reverse"].reverse()
        assert review()["downhill"]["reverse"]["reason"] == "geometry_or_index_mismatch"
        correction["direction"]["downhill"]["reverse"].reverse()
        (restart/"OUTCAR").write_text(original.replace("TOTEN = -9.", "TOTEN = -8.",1))
        broken = review()["downhill"]
        assert broken["reverse"]["reason"] == "restart_energy_mismatch"
        assert broken["forward"]["status"] == "review"
        bad_lattice = "direct lattice vectors     reciprocal lattice vectors\n10 0 0\n0 11 0\n0 0 10\n"
        (restart/"OUTCAR").write_text(original.replace("Iteration 2", bad_lattice + "Iteration 2"))
        review_with_wrong_lattice = review()["downhill"]
        assert review_with_wrong_lattice["reverse"]["reason"] == "downhill_executed_cell_mismatch"
        assert review_with_wrong_lattice["reverse"]["retry_from_segment"] == 1
        assert review_with_wrong_lattice["reverse"]["retry_directory"] == str(restart)
        assert review_with_wrong_lattice["forward"]["segments"][0]["reused"]
        (restart/"OUTCAR").write_text(original.replace("reached required accuracy",""))
        assert review()["downhill"]["reverse"]["retry_from_segment"] == 1
        (restart/"OUTCAR").write_text(original)
        (restart/"OUTCAR").unlink()
        missing_segment = review()["downhill"]
        assert missing_segment["reverse"]["review_artifacts"] == [str(restart / "OUTCAR")]
        assert missing_segment["forward"]["segments"][0]["reused"]
        (restart/"OUTCAR").write_text(original)
        (restart/"POSCAR").write_text((restart/"POSCAR").read_text().replace(
            "Cartesian","Selective Dynamics\nCartesian").replace("0 0\n5 5 5","0 0 F T T\n5 5 5 T T T"))
        assert review()["status"] == "blocked"
        del correction["direction"]["downhill"]
        assert rates["forward_s_inv"] / rates["reverse_s_inv"] == pytest.approx(
            __import__("math").exp(-.2 / (8.617333262145e-5 * 300)))
        from chem_compute_core.scientific_plot import ScientificPlot
        from chem_compute_core.scientific_plot_render import render_plot

        diagram = ScientificPlot.model_validate(report["endpoint_comparison"]["scientific_plot"])
        assert diagram.datasets[0].points[-1].y == pytest.approx(.2)
        assert render_plot(diagram, format="pdf").startswith(b"%PDF")
        assert render_plot(diagram, format="png").startswith(b"\x89PNG")
        binding["final"]["adsorption_free_energy_ev_per_cell"] += .2
        assert "reaction_barriers_do_not_close" in run()["endpoint_comparison"]["blockers"]
        Path(correction["transition_outcar"]).write_text(Path(correction["initial_outcar"]).read_text())
        assert run()["harmonic_barriers"]["status"] == "unavailable"
    finally:
        process.kill()
        process.wait()


def test_projected_force_in_skew_cell():
    from chem_compute_vasp.force_metrics import max_mobile_force

    assert max_mobile_force([[0,2,0],[5,5,5]], [[True,False,False],[False]*3],
                            [[1,1,0],[0,1,0],[0,0,1]]) == pytest.approx(2**.5)


def test_neb_barrier_installed_acceptance_reissues_drift_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    acceptance = importlib.import_module("neb_barrier_runtime_acceptance")
    request = _request()

    drift_request = acceptance._build_drift_request(
        request,
        VaspNebBackendAnalysisEvidence,
        VaspNebBarrierQualificationRequest,
    )
    drift = qualify_vasp_neb_barrier(drift_request)

    assert drift_request.analysis_evidence.content_sha256 != (
        request.analysis_evidence.content_sha256
    )
    assert "analysis_energy_observation_mismatch" in drift.gate.blockers
    assert drift.qualification_ceiling is VaspNebBarrierQualificationCeiling.BLOCKED


@pytest.fixture
def acceptance_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    return importlib.import_module("neb_barrier_runtime_acceptance")


def test_neb_protocol_preserves_venv_and_searches_path_for_git(tmp_path, acceptance_module):
    venv = tmp_path / "venv-python"
    try:
        venv.symlink_to(sys.executable)
    except OSError:
        pytest.skip("symlinks unavailable")
    args = acceptance_module._build_parser().parse_args([
        "preflight", "--source-root", ".", "--installation-root", ".",
        "--request-json", "request.json", "--config-path", "config.toml",
        "--code-commit", "HEAD", "--protocol-python", str(venv), "--output", "out.json",
    ])
    paths = acceptance_module._runtime_paths(args)
    assert paths.protocol_python == venv
    assert shutil.which(str(paths.git_executable)) == shutil.which("git")


@pytest.mark.parametrize("portable", [True, False])
def test_neb_acceptance_checks_both_manifest_layouts(tmp_path, acceptance_module, portable):
    a = acceptance_module
    root = Path(__file__).resolve().parents[3]
    paths = a.RuntimePaths(root, tmp_path, Path(sys.executable), tmp_path, tmp_path)
    files = {}
    for relative in a.REQUIRED_SOURCE_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
        files[relative] = {"sha256": a._sha256_file(target), "bytes": target.stat().st_size}
    if portable:
        launcher = tmp_path / "launch.py"
        launcher.write_text("# isolated launcher fixture")
        files["launch.py"] = {"sha256": a._sha256_file(launcher), "bytes": launcher.stat().st_size}
        manifest = dict(schema_version="chem.compute.portable-install.v1", files=files)
    else:
        manifest = dict(
            schema_version="chem_compute_mcp.independent_install_manifest.v1",
            layout="self_contained_source_snapshot",
            files=[dict(relative_path=k, **v) for k, v in files.items()],
            file_count=len(files),
        )
    path = tmp_path / "install-manifest.json"
    path.write_text(json.dumps(manifest))
    audit = a._manifest_audit(paths)
    assert audit["manifest_file_count"] == len(files)
    handler = "tools/mcp/servers/vasp_neb_observation.py"
    assert handler in audit["required_files"]
    (tmp_path / handler).write_text("# stale handler")
    with pytest.raises(a.NebBarrierAcceptanceError, match="vasp_neb_observation"):
        a._manifest_audit(paths)
    shutil.copyfile(root / handler, tmp_path / handler)
    if portable:
        assert a._installed_server_parameters(paths).args == ["-I", str(launcher)]
        launcher.write_text("# changed")
        with pytest.raises(a.NebBarrierAcceptanceError, match=r"launch\.py"):
            a._manifest_audit(paths)
        launcher.write_text("# isolated launcher fixture")
    else:
        manifest["files"].append(manifest["files"][0])
        path.write_text(json.dumps(manifest))
        with pytest.raises(a.NebBarrierAcceptanceError, match="duplicate"):
            a._manifest_audit(paths)
        manifest["files"].pop()
        path.write_text(json.dumps(manifest))
    (tmp_path / a.REQUIRED_SOURCE_FILES[0]).write_text("# changed")
    with pytest.raises(a.NebBarrierAcceptanceError, match="hash mismatch"):
        a._manifest_audit(paths)


def test_neb_preflight_binds_exact_request_before_loading_runtime(tmp_path, acceptance_module):
    a = acceptance_module
    request = tmp_path / "request.json"
    request.write_text(_request().model_dump_json())
    before = a._sha256_file(request)
    request.write_text(request.read_text() + "\n")
    paths = a.RuntimePaths(tmp_path, tmp_path, Path(sys.executable), tmp_path, request)
    with pytest.raises(a.NebBarrierAcceptanceError, match="request changed"):
        a._load_request(paths, installed=True, expected_digest=before)


def test_neb_barrier_installed_acceptance_validates_discovery_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    acceptance = importlib.import_module("neb_barrier_runtime_acceptance")

    result = acceptance._validate_discovery(
        {
            "status": "ok",
            "server": "vasp",
            "tool_count": 1,
            "tools": [
                {
                    "name": "vasp_neb_qualify_barrier",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"request": {"type": "object"}},
                        "required": ["request"],
                    },
                }
            ],
        }
    )

    assert result["status"] == "pass"
    assert result["required_arguments"] == ["request"]


def test_neb_barrier_acceptance_protocol_validates_source_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    acceptance = importlib.import_module("neb_barrier_runtime_acceptance")
    request = _request()
    drift_request = acceptance._build_drift_request(
        request,
        VaspNebBackendAnalysisEvidence,
        VaspNebBarrierQualificationRequest,
    )
    paths = acceptance.RuntimePaths(
        source_root=root,
        installation_root=root,
        protocol_python=Path(sys.executable),
        config_path=root / "pyproject.toml",
        request_path=root / "pyproject.toml",
    )

    result = acceptance.anyio.run(
        acceptance._run_protocol_session,
        paths,
        request,
        drift_request,
    )

    assert result["discovery"]["status"] == "pass"
    assert result["candidate"]["qualification_ceiling"] == ("internal_review_candidate")
    assert result["drift"]["router_status"] == "blocked"
    assert "analysis_energy_observation_mismatch" in result["drift"]["blockers"]


def test_neb_barrier_qualification_blocks_parser_and_backend_energy_drift() -> None:
    observation = _observation(energies=(-10.0, None, -9.8), parser_blockers=("partial",))
    missing_energy = qualify_vasp_neb_barrier(
        _request(
            observation=observation,
            analysis=_analysis(
                _observation(),
                energies=(-10.0, -9.2, -9.8),
            ),
        )
    )
    assert missing_energy.gate.status is GateStatus.BLOCKED
    assert "observation_parser_blockers" in missing_energy.gate.blockers
    assert "image:01:missing_final_energy" in missing_energy.gate.blockers
    assert missing_energy.forward_barrier_ev is None

    complete = _observation()
    drifted = qualify_vasp_neb_barrier(
        _request(
            observation=complete,
            analysis=_analysis(complete, energies=(-10.0, -9.1, -9.8)),
        )
    )
    assert "analysis_energy_observation_mismatch" in drifted.gate.blockers
    assert drifted.qualification_ceiling is VaspNebBarrierQualificationCeiling.BLOCKED


@pytest.mark.parametrize(
    ("outcome", "valid_until", "expected_blocker"),
    [
        (
            StructureReviewOutcome.FAIL,
            EVALUATED_AT + timedelta(days=1),
            "structure_review_not_passing",
        ),
        (
            StructureReviewOutcome.PASS,
            EVALUATED_AT - timedelta(seconds=1),
            "structure_review_stale",
        ),
    ],
)
def test_neb_barrier_qualification_blocks_failed_or_stale_visual_review(
    outcome: StructureReviewOutcome,
    valid_until: datetime,
    expected_blocker: str,
) -> None:
    path_evidence = _path_evidence()
    result = qualify_vasp_neb_barrier(
        _request(
            path_evidence=path_evidence,
            review_binding=_review_binding(
                path_evidence,
                outcome=outcome,
                valid_until=valid_until,
            ),
        )
    )

    assert result.gate.status is GateStatus.BLOCKED
    assert expected_blocker in result.gate.blockers
    assert result.claim_eligibility is ClaimEligibility.ENGINEERING_VALIDATION


def test_neb_barrier_qualification_blocks_input_path_and_force_failures() -> None:
    observation = _observation(internal_force=0.08, required_accuracy="not_reached", fatal=True)
    path_evidence = _path_evidence(risky=True)
    result = qualify_vasp_neb_barrier(
        _request(
            observation=observation,
            path_evidence=path_evidence,
            input_evidence=_input_evidence(lclimb=False, gate_status=GateStatus.BLOCKED),
            analysis=_analysis(observation, tangent_force=0.09, full_readback=False),
            review_binding=_review_binding(path_evidence),
            path_gate_force=0.09,
        )
    )

    assert result.gate.status is GateStatus.BLOCKED
    assert {
        "input_consistency_gate_not_passing",
        "parameter_reason_gate_not_passing",
        "climbing_image_not_enabled",
        "analysis_artifact_readback_unverified",
        "path_evidence_has_risks",
        "path_quality_gate_not_passing",
        "image:01:required_accuracy_not_reached",
        "image:01:runtime_fatal_markers_observed",
        "tangent_force_exceeds_profile_limit",
        "observed_cartesian_force_exceeds_profile_limit",
    }.issubset(result.gate.blockers)
    assert result.scientific_success is False


def test_neb_barrier_qualification_rejects_tampering_and_overclaim() -> None:
    result = qualify_vasp_neb_barrier(_request())
    tampered = result.model_dump(mode="json")
    tampered["forward_barrier_ev"] = 9.9
    with pytest.raises(ValidationError, match="qualification hash mismatch"):
        VaspNebBarrierQualification.model_validate(tampered)

    overclaim = result.model_dump(mode="json")
    overclaim["scientific_success"] = True
    with pytest.raises(ValidationError):
        VaspNebBarrierQualification.model_validate(overclaim)


def test_tied_peak_cannot_select_a_transition_hessian_by_path_direction(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    settings = dict(neb_workdir=str(tmp_path), output_directory="fd", potim_angstrom=0.015)
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        for i, energies in enumerate([(-10, -9.2, -9.2), (-9.2, -9.2, -10), (-10, -9.2, -9.2001)], 2):
            request = _request(observation=_observation(energies=energies))
            payload = dict(request=request.model_dump(mode="json"), prepare_ts_frequency=settings)
            result = call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "vasp", "tool": "vasp_neb_qualify_barrier", "arguments": payload,
            }, i)["result"]
            assert result["absolute_energies_ev"] == list(energies)
            if i == 4:
                assert result["transition_image_id"] == "01"
                assert result["gate"]["status"] == "pass"
                continue
            assert result["transition_image_id"] is result["forward_barrier_ev"] is result["reverse_barrier_ev"] is None
            assert set(result["gate"]["blockers"]) == {"barrier_peak_not_unique", "barrier_peak_not_internal"}
            assert result["ts_frequency_input"]["reason"] == "neb_barrier_review_required_before_ts_frequency"
            assert not (tmp_path / "fd").exists()


def _write_checked_band(tmp_path: Path, energies: tuple[float, ...] = (-10, -9.2, -9.8)) -> None:
    (tmp_path / "INCAR").write_text(f"IMAGES={len(energies)-2}\n")
    for index, energy in enumerate(energies):
        folder = tmp_path / f"{index:02d}"
        folder.mkdir()
        x = 1 + index * 0.5
        structure = f"H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\nCartesian\n{x} 0 0\n"
        for name in ("POSCAR", "CONTCAR"):
            (folder / name).write_text(structure)
        (folder / "OSZICAR").write_text(f" 1 F= {energy} E0= {energy}\n")
        output = (
            "vasp.6.4.3\n executed on Linux\n Iteration 1( 1)\n aborting loop because EDIFF is reached\n"
            f" POSITION TOTAL-FORCE\n ---\n {x} 0 0 0.02 0 0\n ---\n total drift: 0 0 0\n"
            f" free energy TOTEN = {energy} eV\n"
        )
        if 0 < index < len(energies) - 1:
            output += (
                " NEB: projections on to tangent (spring, REAL)     0.01  0.02\n"
                " FORCES: max atom, RMS 0.02 0.001\n"
            )
        (folder / "OUTCAR").write_text(
            output + " reached required accuracy - stopping structural energy minimisation\n"
            " General timing and accounting informations\n Voluntary context switches: 5\n"
        )


def test_checked_band_explicit_terminal_scf_failure_blocks_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    api = importlib.import_module("servers.vasp_neb_observation")
    _write_checked_band(tmp_path)

    def evaluate() -> tuple[VaspNebObservation, VaspNebBarrierQualification]:
        obs = VaspNebObservation.model_validate(api.vasp_neb_check({"workdir": str(tmp_path)}))
        # Reuse fixture backend and gate evidence, retaining the real parsed observations.
        response = api.vasp_neb_qualify_barrier({"request": _request(observation=obs).model_dump(mode="json")})
        return obs, VaspNebBarrierQualification.model_validate(response)

    positive, result = evaluate()
    assert result.forward_barrier_ev == pytest.approx(0.8)
    assert all(image.electronic_stop == "ediff_reported" for image in positive.images)
    # Old transmitted observations do not gain new keys when re-serialized.
    assert "electronic_stop" not in _observation().images[0].model_dump(mode="json")
    for index in (1, 0, 2):
        path = tmp_path / f"{index:02d}/OUTCAR"
        original = path.read_text()
        path.write_text(original.replace("EDIFF is reached", "EDIFF was not reached"))
        observation, blocked = evaluate()
        assert observation.status == VaspNebObservationStatus.PARTIAL
        image = observation.images[index]
        assert image.required_accuracy == "reached" and image.max_force_ev_per_ang == .02
        assert image.electronic_stop == "failure_reported"
        assert "outcar_final_electronic_failure" in image.parser_blockers
        assert f"image:{index:02d}:parser:outcar_final_electronic_failure" in blocked.gate.blockers
        assert blocked.gate.status == GateStatus.BLOCKED
        assert blocked.forward_barrier_ev is blocked.reverse_barrier_ev is blocked.transition_image_id is None
        assert not blocked.relative_energies_ev and blocked.absolute_energies_ev == (-10, -9.2, -9.8)
        path.write_text(original.replace(
            " Iteration 1( 1)", " Iteration 1( 1)\n aborting loop because NELM was reached\n Iteration 1( 2)"
        ))
        recovered, result = evaluate()
        assert recovered.images[index].electronic_stop == "ediff_reported"
        assert result.forward_barrier_ev == pytest.approx(0.8)
        path.write_text(original.replace("aborting loop because EDIFF is reached", "NELM = 60"))
        unknown, result = evaluate()
        assert unknown.images[index].electronic_stop == "unconfirmed"
        assert result.forward_barrier_ev == pytest.approx(0.8) and not result.scientific_success


def test_checked_peak_with_post_update_contcar_cannot_seed_frequency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    api = importlib.import_module("servers.vasp_neb_observation")
    _write_checked_band(tmp_path)
    (tmp_path / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n")
    (tmp_path / "POTCAR").write_text("TITEL = PAW_PBE H 2005\nVRHFIN = H: s1\nEnd of Dataset\n")
    incar = tmp_path / "INCAR"
    incar.write_text("IMAGES=1\nISIF=2\nLCLIMB=.TRUE.\nENCUT=500\nSPRING=-5\nPOTIM=0\nIBRION=3\n")
    inp = _input_evidence()
    values = inp.model_dump(exclude={"evidence_id", "content_sha256", "incar_sha256"})
    evidence = inp.issue(incar_sha256=hashlib.sha256(incar.read_bytes()).hexdigest(), **values)
    source = tmp_path / "01/CONTCAR"
    original = source.read_text()
    for name, x in (("post-update", 4.5), ("periodic", 11.5), ("matched", 1.5)):
        source.write_text(original.replace("1.5 0 0", f"{x} 0 0"))
        obs = VaspNebObservation.model_validate(api.vasp_neb_check({"workdir": str(tmp_path)}))
        assert obs.status == VaspNebObservationStatus.COMPLETED
        frame = obs.images[1].contcar_force_frame
        assert frame is not None and frame.atom_1based == 1
        result = api.vasp_neb_qualify_barrier({
            "request": _request(observation=obs, input_evidence=evidence).model_dump(mode="json"),
            "prepare_ts_frequency": {
                "neb_workdir": str(tmp_path), "output_directory": name, "potim_angstrom": 0.015,
            },
        })
        assert result["relative_energies_ev"] == pytest.approx([0, 0.8, 0.2])
        stage = result["ts_frequency_input"]
        if name == "post-update":
            assert frame.maximum_position_difference_angstrom == pytest.approx(3)
            assert result["forward_barrier_ev"] is result["transition_image_id"] is None
            assert stage["reason"] == "image:01:contcar_force_frame_mismatch"
            assert not (tmp_path / name).exists()
        else:
            assert frame.status == "matching_positions"
            assert stage["status"] == "inputs_prepared" and not stage["submission_performed"]
            assert (tmp_path / name / "POSCAR").read_bytes() == source.read_bytes()
