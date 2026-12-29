"""Reuse only the selected electronic and structural observations, through source MCP."""
from copy import deepcopy

import pytest
from _mcp_test_helpers import skill_example
from test_campaign_molecular_kinetics import model
from test_che_candidate_replay import check_prediction, components, item
from test_che_candidate_replay import network as surface
from test_che_path_thermodynamics import FREE, TOOL, peroxide
from test_che_path_thermodynamics import invoke as invoke
from test_kinetic_replay_boundaries import run as run
from test_kinetic_support_cost_replay import path_receipt
from test_periodic_neb_handoff import network

SCF = dict(electronic_cycles=dict(cycles=2, last_cycle_converged=False))
FORCE = dict(stage="relax", force_criterion_status="criterion_not_met_at_terminal_output")
FAILED = dict(energy_source=dict(status="failed"))


def test_selected_source_and_recovered_attempt_are_distinct(invoke):
    args = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                         case="che-profile", reference="methods.md")["available_resources"]["free_energy"]
    reference = invoke(FREE, args)
    assert reference["che_profile"]["series"][0]["energies_ev"] == pytest.approx([0, 0.2, 0])
    for change, reason in (
        (SCF, "electronic_not_converged"), (FORCE, "force_criterion_not_confirmed"),
        (FAILED, "periodic_source_not_verified"),
        (dict(exit_code=1), "source_process_not_successful"),
        (dict(species_preserved=False), "target_species_changed"),
        (dict(geometry_changed=True), "target_species_changed_or_unverified"),
        (dict(stage="static", geometry_changed=True, species_preserved=True), "endpoint_structure_mismatch"),
        (dict(energy_source=dict(unit="Ha")), "free_energy_comparability_or_unit_mismatch"),
        (dict(energy_source=dict(method_profile="other")), "periodic_energy_source_mismatch:method_profile"),
        (dict(summary=SCF), "electronic_not_converged"),
        (dict(electronic_cycles=dict(cycles=0, last_cycle_converged=True)), "electronic_not_converged"),
        (dict(electronic_cycles=dict(last_cycle_converged=True, all_cycles_converged=False)),
         "electronic_not_converged"),
        (dict(all_electronic_cycles_converged=False), "electronic_not_converged"),
        (dict(numerical_evidence=dict(status="observed", electronic_status="criterion_not_confirmed")),
         "electronic_not_converged"),
        (dict(energy_source=dict(stage="relax", force_to_threshold_ratio=True)), "force_criterion_not_confirmed"),
        (dict(stage="relax", numerical_evidence=dict(status="observed", force_criterion_status="last_complete_step_only")),
         "force_criterion_not_confirmed"),
        (dict(stage="relax", summary=dict(ionic_stop=dict(final_force_seen=True, final_accuracy=False))),
         "final_ionic_step_not_converged"),
        (dict(stage="relax", summary=dict(latest_force_block_complete=False)), "final_force_block_incomplete"),
        (dict(stage="relax", summary=dict(final_ionic_step=dict(force_table_is_final=False))),
         "final_ionic_step_not_converged"),
    ):
        bad = deepcopy(args)
        bad["states"][1].update(status="completed", **change)
        blocked = invoke(FREE, bad)
        assert blocked["status"] == "blocked" and blocked["blockers"] == [reason + ":H*"], change
        assert "rows" not in blocked and "che_profile" not in blocked
    for good in (
        dict(status="completed", scheduler_state="FAILED", energy_source="OUTCAR.energy_sigma0_ev"),
        dict(stage="static", summary=dict(latest_force_block_complete=False, active_max_force_ev_per_ang=2),
             numerical_evidence=dict(status="observed", force_criterion_status="not_applicable")),
        dict(stage="relax", geometry_changed=True, species_preserved=True, energy_source=dict(
            exit_code=0, status="accepted", history=[SCF, FORCE, FAILED], warnings=["early SCF retry"],
            electronic_cycles=dict(cycles=2, last_cycle_converged=True, all_cycles_converged=True))),
    ):
        restored = deepcopy(args)
        restored["states"][1].update(good)
        assert invoke(FREE, restored)["che_profile"] == reference["che_profile"]


def test_active_force_uses_final_constrained_frame_and_strict_threshold(invoke):
    args = peroxide()
    state = args["states"][1]
    state.update(stage="relax", force_threshold_ev_per_ang=0.05, force_criterion_status="below_threshold")
    summary = dict(active_max_force_ev_per_ang=0.04, max_force_ev_per_ang=0.8,
                   latest_force_block_complete=True, force_history=[{"active_max_force_ev_per_ang": 0.8}])
    state["summary"] = summary
    before = invoke(FREE, args)
    assert before["status"] == "ok"
    for force in (0.05, 0.06, True, -0.1, None):
        summary["active_max_force_ev_per_ang"] = force
        reply = invoke(FREE, args)
        assert reply["status"] == "partial" and "OOH*" in reply["unavailable_states"]
        paths = reply["che_profile"]["series"][0]["pathways"]
        assert paths[0]["limiting_potential_v"] is None
        assert paths[-1]["limiting_potential_v"] == pytest.approx(0.7)
    summary["active_max_force_ev_per_ang"] = 0.04
    state["force_to_threshold_ratio"] = 0.2
    assert invoke(FREE, args)["unavailable_states"]["OOH*"] == "force_ratio_mismatch"
    state["force_to_threshold_ratio"] = 0.8
    assert invoke(FREE, args)["che_profile"] == before["che_profile"]
    del state["force_to_threshold_ratio"]
    del state["force_threshold_ev_per_ang"]
    evidence = state["numerical_evidence"] = dict(status="observed", force_threshold_ev_per_ang=0.05)
    summary["active_max_force_ev_per_ang"] = 0.06
    assert invoke(FREE, args)["unavailable_states"]["OOH*"] == "force_criterion_not_confirmed"
    summary["active_max_force_ev_per_ang"] = 0.04
    evidence["force_to_threshold_ratio"] = 0.2
    assert invoke(FREE, args)["unavailable_states"]["OOH*"] == "force_ratio_mismatch"
    evidence["force_to_threshold_ratio"] = 0.8
    state.update(force_threshold_ev_per_ang=0.04, force_threshold_source="scientific_spec")
    assert invoke(FREE, args)["che_profile"] == before["che_profile"]
    del state["summary"]
    evidence["active_max_force_ev_per_ang"] = 0.045
    evidence["force_to_threshold_ratio"] = 0.9
    assert invoke(FREE, args)["unavailable_states"]["OOH*"] == "force_criterion_not_confirmed"


def test_failed_source_does_not_reappear_in_kinetic_consumers(invoke, run):
    clean = invoke(FREE, components())
    name = "reaction_profile_energy_table"
    template = skill_example("chem-reaction-kinetics", name, case="matched-thermal-table")
    for change, issue in ((SCF, "electronic_not_converged"), (FORCE, "force_criterion_not_confirmed"),
                          (FAILED, "periodic_source_not_verified")):
        failed = deepcopy(clean)
        failed["rows"][0]["static_sources"]["references"]["H2"].update(change)
        run(surface(failed), issue)
        molecular = model()
        molecular["molecular"]["conformers"][-1].update(change)
        run(molecular, issue)
        args = deepcopy(template)
        args["arguments"]["nodes"][1].update(change)
        result = invoke("chem_compute_call_tool", args)["result"]
        assert result["status"] == "BLOCK" and not result["table"]
        report = path_receipt()
        report["harmonic_barriers"]["states"]["transition"].update(change)
        run(network(report), issue)
        task = item("review", dict(system_ref="test", neb_qualification=report))
        assert invoke(TOOL, {"task": task})["status"] == "BLOCK"
    check_prediction(run(surface(clean)), clean)


def test_thermal_quantity_matches_selected_source_not_the_underlying_scf(invoke):
    spec = skill_example("chem-reaction-kinetics", "reaction_profile_energy_table", case="matched-thermal-table")
    node = spec["arguments"]["nodes"][1]
    node["parsed"] = dict(last_scf_energy_hartree=-2.1)
    source = {k: node[k] for k in ("energy_kind", "method", "temperature_k", "energy_hartree")}
    for key, bad in (("energy_kind", "electronic"), ("method", "other"), ("temperature_k", 200),
                     ("energy_hartree", -2.1), ("energy_hartree", True)):
        node["energy_source"] = dict(source, **{key: bad})
        result = invoke("chem_compute_call_tool", spec)["result"]
        assert result["status"] == "BLOCK" and result["missing"] == ["B"] and not result["table"]
    node["energy_source"] = source
    result = invoke("chem_compute_call_tool", spec)["result"]
    assert result["status"] == "ok" and result["table"][1]["relative_kj_mol"] == pytest.approx(26.2549962)


def test_electronic_source_preserves_named_frame_and_quantity(invoke):
    args = components()
    point = args["states"][0]["static_sources"]["adsorbed"]
    for key, value in (("method_profile", "other"), ("state_id", "other"), ("frame_id", "other"),
                       ("energy_unit", "Ha"), ("energy_ev", -1000), ("artifact_sha256", "9" * 64)):
        point["energy_source"] = {key: value}
        assert invoke(FREE, args)["status"] == "blocked"
    point["energy_source"] = {k: point[k] for k in ("energy_ev", "artifact_sha256", "state_id")}
    assert invoke(FREE, args)["rows"][0]["delta_g_ev"] == pytest.approx(-0.01)


def test_reference_identity_and_method_are_checked_before_and_after_assembly(invoke, run):
    args = components()
    points = args["states"][0]["static_sources"]
    points["support"]["method_version"] = "1"
    reference = points["references"]["H2"]
    reference["settings"] = dict(ENCUT=420, mask=[True, False])
    reference["energy_source"] = dict(state_id="H2", scientific_assessment=dict(
        method_version="1", summary=dict(total_energy_ev=reference["energy_ev"])))
    clean = invoke(FREE, args)
    assert clean["status"] == "ok"
    for change, reason in (
        (dict(state_id="O2", energy_source=dict(state_id="O2")), "periodic_static_reference_mismatch"),
        (dict(energy_source=dict(state_id="O2")), "periodic_static_reference_mismatch"),
        (dict(method_version="2"), "periodic_energy_source_mismatch:method_version"),
        (dict(energy_source=dict(method_version="2")), "reaction_reference_mismatch:method_version"),
        (dict(energy_source=dict(scientific_assessment=dict(method_profile="other"))),
         "periodic_energy_source_mismatch:method_profile"),
        (dict(energy_source=dict(scientific_assessment=dict(summary=dict(total_energy_ev=-20)))),
         "periodic_static_energy_mismatch"),
        (dict(energy_source=dict(settings=dict(ENCUT=420, mask=[1, 0]))), "periodic_energy_source_mismatch:settings"),
    ):
        changed = deepcopy(args)
        changed["states"][0]["static_sources"]["references"]["H2"].update(change)
        rejected = invoke(FREE, changed)
        assert rejected["status"] == "blocked" and reason in str(rejected["blockers"])
        replay = deepcopy(clean)
        replay["rows"][0]["static_sources"]["references"]["H2"].update(change)
        run(surface(replay), reason)
    check_prediction(run(surface(clean)), clean)


def test_typed_shared_reference_and_absent_controls(invoke):
    name = "reaction_profile_missing_nodes"
    spec = skill_example("chem-reaction-kinetics", name, case="path-evidence")
    doc = spec["arguments"]
    doc["nodes"].append(dict(label="C", verified=True, evidence_ref="C.log"))
    doc["hypotheses"].append(dict(doc["hypotheses"][0], name="alternative"))

    def call(arguments, route=name):
        return invoke("chem_compute_call_tool", dict(spec, tool=route, arguments=arguments))["result"]

    complete = call(doc)
    assert complete["status"] == "PASS" and complete["mechanism"] == "not_evaluated"
    affected = ["path", "alternative"]
    assert complete["reference_usage"] == {
        "ref": dict(hypotheses=affected, verified=True, requirements_matched=True),
    }
    for failure in (dict(retain_original_label=False), dict(original_species_metric_eligible=False),
                    dict(dissociated=True), dict(energy_source=dict(endpoint_identity=dict(classification="desorbed")))):
        changed = deepcopy(doc)
        next(row for row in changed["nodes"] if row["label"] == "P").update(failure)
        result = call(changed)
        assert result["missing"] == ["P"] and result["mechanism_evidence"] == "insufficient_evidence"
    intended = deepcopy(doc)
    next(row for row in intended["nodes"] if row["label"] == "P").update(dissociated=True, identity_valid=True)
    assert call(intended)["status"] == "PASS"
    for field, expected in (("barriers", "TS"), ("controls", "C"), ("solvation", "S")):
        gap = deepcopy(doc)
        gap["nodes"] = [row for row in gap["nodes"] if row["label"] != expected]
        result = call(gap)
        assert result["mechanism_evidence"] == "insufficient_evidence"
        assert result["unverified_evidence"] == {expected: affected}
        assert result["hypotheses"][0]["review"][field]["unverified"] == [expected]
    for layer, key, value in (("parsed", "geometry_hash", "other"), ("energy_source", "method", "MP2"),
                              ("energy_source", "charge", False), ("source", "multiplicity", True)):
        altered = deepcopy(doc)
        ref = next(n for n in altered["nodes"] if n["label"] == "ref")
        ref[layer] = {key: value}
        blocked = call(altered)
        assert blocked["status"] == "BLOCK" and blocked["missing"] == ["ref"]
        assert blocked["affected_hypotheses"] == {"ref": affected}
        assert blocked["reference_conflicts"] == {"ref": [key]}
        assert not blocked["reference_usage"]["ref"]["verified"]
    for key, expected, wrong in (
        ("constraints", [[True, False, False]], [[1, 0, 0]]),
        ("atom_order", [1, 2, 3], [True, 2, 3]),
        ("atom_order", ["H", "C", "O"], ["H", "O", "C"]),
        ("settings", {"spin": 1}, {"spin": True}),
    ):
        altered = deepcopy(doc)
        altered["reference_requirements"]["ref"][key] = expected
        ref = next(n for n in altered["nodes"] if n["label"] == "ref")
        ref[key] = wrong
        assert call(altered)["reference_conflicts"] == {"ref": [key]}
        ref[key] = expected
        assert call(altered)["status"] == "PASS"
    ref = next(n for n in doc["nodes"] if n["label"] == "ref")
    raw = dict(nodes=[dict(ref, energy_hartree=-10)], reference_requirements=doc["reference_requirements"])
    for route in ("reaction_profile_energy_table", "reaction_profile_from_gaussian_gates", "reaction_profile_plot_data"):
        schema = invoke("chem_compute_list_tools", dict(server=spec["server"], tool=route, detail="full"))
        assert "reference_requirements" in schema["tools"][0]["inputSchema"]["properties"]
        raw["nodes"][0]["geometry_changed"] = True
        result = call(raw, route)
        assert result["status"] == "BLOCK" and result["reference_conflicts"] == {"ref": ["geometry_hash"]}
        raw["nodes"][0]["geometry_changed"] = False
        assert call(raw, route)["status"] == "ok"


def test_neb_internal_images_step_binding_and_projection(invoke):
    report = path_receipt()
    report.update(image_ids=["00", "01", "02", "03"], energy_convention="toten",
                  absolute_energies_ev=[-2.8, -2.0, -2.2, -2.6], relative_energies_ev=[0, 0.8, 0.6, 0.2])
    band = dict(status="ok", common_step=2, threshold_ev_per_ang=0.02,
                max_optimizer_force_ev_per_ang=0.01, force_ratio=0.5, images=[
                    dict(image_id=name, step=2, optimizer_max_ev_per_ang=0.01, energy_ev=energy,
                         atoms=[dict(atom_1based=1, projected_ev_per_ang=0.01)],
                         history=[dict(step=1, status="failed"),
                                  dict(step=2, energy_ev=energy, optimizer_max_ev_per_ang=0.01)],
                         projection_status="verified_against_optimizer_max")
                    for name, energy in (("01", -2.0), ("02", -2.2))
                ])

    def compare(r, diagnostic=None, *, error=None):
        review = dict(neb_qualification=r, system_ref="test")
        net = network(r)
        if diagnostic is not None:
            review["band_diagnostics"] = diagnostic
            net["steps"][-1]["neb"]["band_diagnostics"] = diagnostic
        replies = [invoke(TOOL, {"task": task}) for task in (
            item("review", review), item("rate", net, "microkinetics"),
        )]
        if error:
            for reply in replies:
                assert reply["status"] == "BLOCK" and not reply["required_followups"]
                assert error in str(reply["caveats"]), reply["caveats"]
            return None
        assert all(row["status"] == "ok" for row in replies)
        parent, solution = [row["required_followups"][0] for row in replies]
        rate = solution["rates"][-1]
        assert rate["forward_barrier_ev"] == pytest.approx(0.83)
        assert rate["reverse_barrier_ev"] == pytest.approx(0.63)
        assert rate["neb_evidence"]["path_review"] == parent["path_review"]
        return parent["path_review"]

    legacy = compare(report)
    assert not legacy["optimizer_projection_checked"] and legacy["common_internal_step"] is None
    for changed, reason in (
        (dict(missing_image_dirs=["01"]), "neb_path_incomplete"),
        (dict(path_converged=False), "neb_path_incomplete"),
        (dict(image_ids=["00", "01", "03", "04"]), "neb_image_path_identity"),
        (dict(maximum_tangent_force_ev_per_ang=None), "neb_force_unavailable"),
        (dict(maximum_observed_cartesian_force_ev_per_ang=False), "neb_force_unavailable"),
        (dict(tangent_forces_ev_per_ang=[0, 0.01, -0.02, 0], maximum_tangent_force_ev_per_ang=0.01),
         "neb_tangent_force_mismatch"),
        (dict(image_steps=[1, 2]), "neb_internal_step_mismatch"),
        (dict(image_observations={"01": dict(status="ok", final_ionic_step=2)}), "neb_image_observations"),
    ):
        compare(dict(report, **changed), error=reason)
    for change, reason in (
        (dict(projection_status="tangent_unavailable"), "neb_band_projection"),
        (dict(step=1), "neb_band_unmatched"),
        (dict(energy_ev=-2.6), "neb_band_toten_mismatch"),
        (dict(optimizer_max_ev_per_ang=True), "neb_band_projection"),
        (dict(atoms=[dict(atom_1based=1, projected_ev_per_ang=0.3)]), "neb_band_projection_mismatch"),
        (dict(history=[dict(step=1)]), "neb_band_history_mismatch"),
        (SCF, "electronic_not_converged"),
    ):
        wrong = deepcopy(band)
        wrong["images"][1].update(change)
        compare(report, wrong, error=reason)
    compare(report, dict(band, force_ratio=0.1), error="neb_band_force")
    compare(report, dict(band, threshold_ev_per_ang=0.01, force_ratio=1), error="neb_band_force")
    report["image_observations"] = {name: dict(status="ok", final_ionic_step=2) for name in ("01", "02")}
    matched = compare(report, band)
    assert matched["optimizer_projection_checked"] and matched["common_internal_step"] == 2
    second = report["image_observations"]["02"]
    second.update(final_toten_ev=-2)
    compare(report, band, error="neb_image_toten_mismatch")
    second.update(final_toten_ev=-2.2, active_max_force_ev_per_ang=True)
    compare(report, band, error="neb_force_unavailable")
    second.update(active_max_force_ev_per_ang=0.01)
    assert compare(report, band) == matched
    report["image_observations"]["02"]["final_ionic_step"] = 3
    compare(report, band, error="neb_internal_step_mismatch")
