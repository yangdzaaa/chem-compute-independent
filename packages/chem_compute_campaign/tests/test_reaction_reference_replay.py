"""Cross-consumer checks on mapped products, independent controls and shared references."""

from copy import deepcopy
from itertools import count, permutations

import pytest
from chem_compute_campaign.result_cost import evaluate_efficiency
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)

FREE = "chem_compute_project_free_energy"
FOLLOW = "chem_compute_campaign_plan_followups"
MATRIX = "chem_compute_campaign_evidence_matrix"
MISSING = "reaction_profile_missing_nodes"
TABLE = "reaction_profile_energy_table"


@pytest.fixture(scope="module")
def invoke(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("reaction"))
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=root, CHEM_COMPUTE_EVIDENCE_ROOT=root,
               CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(2)

        def call(name, args):
            return call_mcp_tool(server, name, args, next(ids))

        assert call("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        for name in (FREE, FOLLOW, MATRIX, MISSING, TABLE):
            domain = "reaction-profile" if name in (MISSING, TABLE) else "compute"
            schema = call("chem_compute_list_tools", dict(server=domain, tool=name, detail="full"))
            assert schema["tools"][0]["inputSchema"]["properties"]

        def route(name, args):
            if name in (MISSING, TABLE):
                spec = dict(server="reaction-profile", tool=name, arguments=args)
                return call("chem_compute_call_tool", spec)["result"]
            return call(name, args)

        yield route


def pathways():
    doc = skill_example("chem-reaction-kinetics", MISSING, case="path-evidence")["arguments"]
    doc["nodes"].append(dict(label="C", verified=True, evidence_ref="C.log"))
    return doc


def mapped():
    return skill_example("chem-electrocatalysis", FREE, case="mapped-peroxide")


def test_prescreen_cannot_be_promoted_to_reaction_evidence(invoke):
    doc = pathways()
    product = doc["nodes"][1]
    frame = dict(balanced=True, excluded_from_target=False, target_graph_eligible=False)
    product["attempts"] = [frame]
    product["energy_hartree"] = -2.0
    assert invoke(MISSING, doc)["status"] == "PASS"
    assert invoke(TABLE, dict(nodes=[product]))["table"]
    for update in (
        frame, dict(parsed=frame), dict(energy_source={"summary": {"identity_review": frame}}),
        dict(source={"species_screen": {"reaction_balance": "not_assessed"}}),
        dict(target_graph_eligible=1), dict(summary={"excluded_from_target": True}),
        dict(parsed={"identity_review": {"excluded_from_target": True}}),
    ):
        dirty = deepcopy(doc)
        dirty["nodes"][1].update(update)
        result = invoke(MISSING, dirty)
        assert result["status"] == "BLOCK" and result["missing"] == ["P"]
        assert result["identity_issues"] == {"P": "target_reaction_identity_unverified"}
        table = invoke(TABLE, dict(nodes=[dirty["nodes"][1]]))
        assert table["status"] == "BLOCK" and not table["table"]


@pytest.mark.parametrize(("numbers", "bonds", "issue"), [
    ([8, 8, 1, 1], [[0, 2], [1, 3]], "dissociated"),
    ([8, 8, 1, 1], [[1, 2], [1, 3]], "water_formed"),
    ([8, 8, 1, 1], [[0, 1], [1, 2], [1, 3]], "hydrogen_transfer"),
    ([8, 8, 1], [[0, 1], [0, 2]], "missing_hydrogen"),
    ([8, 1, 8, 1], [[0, 1], [0, 2], [1, 3]], "atom_order_changed"),
    ([8, 8, True, 1], [], "atom_mapping_unverified"),
    ([8, 8, 1, 1], [[0, 4]], "atom_mapping_unverified"),
])
def test_mapped_product_matches_before_consumption(invoke, numbers, bonds, issue):
    doc = mapped()
    assert invoke(FREE, doc)["rows"][0]["delta_g_ev"] == pytest.approx(-0.875)
    trajectory = doc["states"][0]["trajectory"]
    # Stale graph_preserved cannot override a changed endpoint.
    trajectory["final"].update(atomic_numbers=numbers, bonds=bonds)
    rejected = invoke(FREE, doc)
    assert rejected["status"] == "blocked" and rejected["blockers"] == [f"target_{issue}:peroxide"]
    inventory = pathways()
    inventory["nodes"][1].update(trajectory=trajectory)
    response = invoke(MISSING, inventory)
    assert response["missing"] == ["P"] and response["identity_issues"] == {"P": f"target_{issue}:P"}
    trajectory["final"] = deepcopy(trajectory["initial"])
    assert invoke(MISSING, inventory)["mechanism_evidence"] == "ready_for_review"


def test_anchor_motion_is_distinct_from_chemical_change_and_site_assignment(invoke):
    inventory = pathways()
    node = inventory["nodes"][0]
    node.update(site="top", endpoint_contact_state="no_contact")
    assert invoke(MISSING, inventory)["identity_issues"] == {node["label"]: "target_surface_contact_lost"}
    doc = skill_example("chem-electrocatalysis", FREE, case="adsorption-backfill")
    row = doc["states"][0]
    t = row["trajectory"]
    t.update(events=[dict(frame=1, changes=["anchor_switch", "site_migration"])],
             endpoint_contact_state="contacted")
    t["final"]["site"] = "bridge"
    assert invoke(FREE, doc)["status"] == "ok"
    row["site"] = "top"
    assert "target_site_mismatch" in str(invoke(FREE, doc)["blockers"])
    row["site"] = "bridge"
    good = invoke(FREE, doc)
    assert good["status"] == "ok"
    for change in (dict(events=[dict(frame=1, changes=["possible_proton_transfer"])]),
                   dict(endpoint_contact_state="no_contact"), dict(final=dict(bonds=[], short=[[1, 2]]))):
        copy = deepcopy(doc)
        copy["states"][0]["trajectory"].update(change)
        assert invoke(FREE, copy)["status"] == "blocked"
    task = skill_example("chem-reaction-kinetics", FOLLOW, case="adsorption-che-grid")
    task["task"]["handoff"]["periodic_state"]["free_energy"] = good
    signed = good["rows"][0]
    for change in (dict(charge=True), dict(sites={"M": True}), dict(sites={"other": 1}),
                   dict(endpoint_contact_state="no_contact"), dict(acceptance_withdrawn=True)):
        signed["energy_source"] = change
        result = invoke(FOLLOW, task)
        assert result["status"] == "BLOCK" and not result["required_followups"]
    del signed["energy_source"]
    assert invoke(FOLLOW, task)["required_followups"][0]["evaluated_conditions"] == 4


def test_raw_observation_does_not_restore_withdrawn_reference(invoke):
    doc = skill_example("chem-electrocatalysis", FREE, case="adsorption-backfill")
    refs = doc["states"][0]["static_sources"]["references"]
    original = refs["H2"]
    for kind in ("total_energy", "e_0_energy"):
        point = dict(original, energy_kind=kind, source={"acceptance_withdrawn": True})
        request = dict(task=dict(task_id="ref", gate_status="PASS", task_family="periodic_review", handoff=point))
        obs = invoke(FOLLOW, request)["required_followups"][0]
        key = "energy_ev" if kind == "total_energy" else "energy_sigma0_ev"
        assert obs[key] == original["energy_ev"]
        assert obs["acceptance_withdrawn"] and not obs["original_species_metric_eligible"]
        assert not obs["scientific_qualification_passed"]
        if kind == "total_energy":
            refs["H2"] = obs
            assert invoke(FREE, doc)["status"] == "blocked"
        point["electronic_converged"] = False
        assert invoke(FOLLOW, request)["status"] == "BLOCK"
    refs["H2"] = original
    assert invoke(FREE, doc)["status"] == "ok"


def test_static_summary_retains_limits_on_original_species(invoke):
    summary = dict(completed=True, source_sha256="a" * 64, error_markers=[], energy_sigma0_ev=-1)
    assessment = dict(stage="static", status="accepted", scientific_qualification_passed=True,
                      electronic=dict(last_cycle_converged=True, energy_sigma0_ev=-1), summary=summary)
    request = dict(task=dict(task_id="sample", gate_status="PASS", task_family="periodic_review",
                             handoff=assessment))
    assert invoke(FOLLOW, request)["required_followups"][0]["scientific_qualification_passed"]
    for change in (dict(acceptance_withdrawn=True), dict(original_species_metric_eligible=False),
                   dict(identity_retained=False), dict(accepted=0)):
        assessment["summary"] = summary | change
        observation = invoke(FOLLOW, request)["required_followups"][0]
        assert observation["energy_sigma0_ev"] == -1
        assert not observation["scientific_qualification_passed"]
        assert not observation["original_species_metric_eligible"]
    assessment["summary"] = summary | dict(electronic_converged=False)
    assert invoke(FOLLOW, request)["status"] == "BLOCK"


def test_three_paths_share_one_reference_and_have_separate_controls(invoke):
    doc = pathways()
    names = ["path-A", "path-B", "path-C"]
    doc["hypotheses"] = [dict(doc["hypotheses"][0], name=n) for n in names]
    ref = doc["nodes"][2]
    for change in (dict(acceptance_withdrawn=True), dict(source={"accepted": False}),
                   dict(source={"accepted": 1}), dict(summary={"acceptance_withdrawn": True}),
                   dict(parsed={"geometry_hash": "different"}), dict(energy_source={"charge": False})):
        dirty = deepcopy(doc)
        dirty["nodes"][2].update(change)
        result = invoke(MISSING, dirty)
        assert result["status"] == "BLOCK" and result["missing"] == ["ref"]
        assert result["affected_hypotheses"] == {"ref": names}
        assert result["reference_usage"]["ref"] == dict(
            hypotheses=names, verified=False, requirements_matched=False,
        )
        table = invoke(TABLE, dict(nodes=[dict(dirty["nodes"][2], energy_hartree=-2)],
                                   reference_requirements=dirty["reference_requirements"]))
        assert table["status"] == "BLOCK" and not table["table"]
    ref["attempts"] = [dict(acceptance_withdrawn=True)]
    result = invoke(MISSING, doc)
    assert result["status"] == "PASS" and result["mechanism"] == "not_evaluated"
    for key in ("barriers", "solvation", "controls"):
        missing = deepcopy(doc)
        del missing["hypotheses"][1][key]
        partial = invoke(MISSING, missing)
        assert partial["status"] == "REVIEW" and partial["mechanism_evidence"] == "insufficient_evidence"
        assert partial["hypotheses"][1]["review"][key]["status"] == "not_specified"
    for n in (0, 2, True):
        invalid = deepcopy(doc)
        next(r for r in invalid["nodes"] if r["label"] == "TS")["imaginary_modes"] = n
        result = invoke(MISSING, invalid)
        assert result["status"] == "REVIEW" and result["invalid_barrier_modes"] == ["TS"]
    doc["hypotheses"][0].update(barriers=["R"], controls=["R"], solvation=["R"])
    ambiguous = invoke(MISSING, doc)
    assert ambiguous["ambiguous_evidence_roles"] == {"R": ["barriers", "controls", "solvation"]}
    assert ambiguous["status"] == "REVIEW" and ambiguous["mechanism"] == "not_evaluated"


def test_reuse_denominator_and_withdrawal_scope(invoke):
    doc = skill_example("chem-reaction-kinetics", MATRIX, case="reference-replacement")
    first, second, _ = doc["efficiency"]["reuse"]
    assert invoke(MATRIX, doc)["efficiency"]["verified_reuse"]["final_rate"] == 0.5
    second["replaced"] = True
    doc["efficiency"]["reuse"].extend([deepcopy(first), dict(first, demand_id="other", source_system_id="independent")])
    assert invoke(MATRIX, doc)["efficiency"]["verified_reuse"]["yes"] == 3
    doc["tasks"] = [dict(system_id="radical", task_id="old", attempt=1, acceptance_withdrawn=True,
                         result_id=first["result_id"], withdrawal_source_ref="review", state="DONE",
                         submitted=True, accepted=True, gate_status="PASS")]
    withdrawn = invoke(MATRIX, doc)["efficiency"]
    assert withdrawn["verified_reuse"]["n"] == 3 and withdrawn["verified_reuse"]["yes"] == 1
    doc["tasks"][0]["system_id"] = "other"
    assert invoke(MATRIX, doc)["efficiency"]["verified_reuse"]["yes"] == 3
    doc["tasks"][0]["scheduler_state"] = "RUNNING"
    assert invoke(MATRIX, doc)["efficiency"]["verified_reuse"]["pending"] == 1
    doc["tasks"] = []
    second["source"] = dict(summary={"acceptance_withdrawn": True})
    assert invoke(MATRIX, doc)["efficiency"]["verified_reuse"]["yes"] == 1
    del second["source"]
    del second["result_id"]
    pending = invoke(MATRIX, doc)["efficiency"]
    assert pending["reuse"]["yes"] == 3 and pending["verified_reuse_with_result_id"] == 2
    assert pending["verified_reuse"]["bounds"] == [2 / 3, 1]
    assert pending["verified_reuse"]["final_rate"] is None
    assert evaluate_efficiency([], dict(closed=True, reuse=[]))["verified_reuse"]["final_rate"] is None


def test_reuse_rejects_ambiguous_geometry_and_ineligible_species_in_any_order():
    first = dict(demand_id="a", result_id="r", source_system_id="p", eligible=True, verified=True,
                 replaced=True, geometry_hash="g", settings={"mask": [True]})
    second = dict(first, demand_id="b", settings={"mask": [1]})
    third = dict(first, demand_id="c", result_id="independent")
    for rows in permutations([first, second, third]):
        result = evaluate_efficiency([], dict(closed=True, reuse=rows))
        assert result["reuse_source_conflicts"] == ["a", "b"]
        assert result["verified_reuse"]["bounds"] == [1 / 3, 1]
    for change in (dict(original_species_metric_eligible=False), dict(source={"geometry_hash": "other"}),
                   dict(identity_retained=False), dict(state="withdrawn"), dict(electronic_converged=False)):
        result = evaluate_efficiency([], dict(closed=True, reuse=[first | change]))
        assert result["verified_reuse"]["final_rate"] == 0
    pending = evaluate_efficiency([], dict(closed=True, reuse=[dict(first, accepted_s=11, observed_s=10)]))
    assert pending["verified_reuse"]["pending"] == 1
    unchecked = evaluate_efficiency([], dict(closed=True, reuse=[dict(first, replaced=False, verified=None)]))
    assert unchecked["reuse"]["pending"] == unchecked["verified_reuse"]["pending"] == 1
    with pytest.raises(ValueError, match="ambiguous_reuse"):
        evaluate_efficiency([dict(system_id="a", state="DONE", accepted=True, attempt=1, result_id="fresh")],
                            dict(reuse=[first]))


def test_selected_species_change_blocks_inventory_table_and_free_energy(invoke):
    from chem_compute_core.molecular_irc import species_changes

    doc = mapped()
    inventory = pathways()
    product = inventory["nodes"][1]
    product["energy_hartree"] = -2.0
    expected = [8, 8, 1, 1]
    bonds = [[0, 1], [0, 2], [1, 3]]
    altered = [
        species_changes(expected, bonds, [8, 8, 1], [[0, 1], [0, 2]]),
        species_changes(expected, bonds, [8, 1, 8, 1], [[0, 1], [0, 2], [2, 3]]),
        species_changes(expected, bonds, expected, [[0, 1], [1, 2], [1, 3]]),
    ]
    assert [entry["status"] for entry in altered] == [
        "composition_changed", "atom_order_changed", "attachment_changed"
    ]
    for row in (doc["states"][0], product):
        row["attempts"] = altered
        row["frame_sha256"] = "a" * 64
    assert invoke(FREE, doc)["rows"][0]["delta_g_ev"] == pytest.approx(-0.875)
    assert invoke(MISSING, inventory)["status"] == "PASS"
    assert invoke(TABLE, dict(nodes=[product]))["table"]
    for evidence in (
        *(dict(identity_review=change) for change in altered),
        dict(selected_frame=dict(altered[0], excluded_from_target=True, target_graph_eligible=False)),
        dict(selected_frame=dict(acceptance_withdrawn=True)),
        dict(selected_frame={"retain_original_label": False}),
        dict(selected_frame={"parsed": {"original_species_metric_eligible": False}}),
        dict(species_screen={"balanced": False}),
        dict(selected_frame={"status": "proton_transfer_suspected", "balanced": True}),
        dict(selected_frame={"frame_sha256": "b" * 64}),
    ):
        for row in (doc["states"][0], product):
            row["source"] = evidence
        result = invoke(FREE, doc)
        assert result["status"] == "blocked" and not result.get("rows"), evidence
        assert invoke(MISSING, inventory)["missing"] == ["P"], evidence
        assert not invoke(TABLE, dict(nodes=[product]))["table"], evidence
    for row in (doc["states"][0], product):
        row.pop("source")
    assert invoke(FREE, doc)["rows"][0]["delta_g_ev"] == pytest.approx(-0.875)
    assert invoke(MISSING, inventory)["status"] == "PASS"


def test_current_reference_required_for_inventory_table_and_replacement(invoke):
    inventory = pathways()
    names = ["A", "B", "C"]
    inventory["hypotheses"] = [dict(inventory["hypotheses"][0], name=n) for n in names]
    expected = inventory["reference_requirements"]["ref"]
    expected.update(energy_kind="G", temperature_k=300)
    ref = inventory["nodes"][2]
    ref.update(expected, energy_hartree=-2)
    table = dict(nodes=[ref], reference_requirements={"ref": expected})
    matrix = skill_example("chem-reaction-kinetics", MATRIX, case="reference-replacement")
    demand = matrix["efficiency"]["reuse"][0]
    demand.update(expected)
    for source in (
        dict(state=" STALE "), dict(state="expired"), dict(integrity_passed=False),
        dict(artifact_sha256="a" * 64, observed_sha256="b" * 64),
        dict(selected_frame={"status": "withdrawn"}), dict(selected_frame={"verified": False}),
        dict(selected_frame={"status": "same_connectivity", "electronic_converged": False}),
        dict(method="other"), dict(geometry_hash="other"), dict(charge=1),
        dict(multiplicity=2), dict(temperature_k=310),
    ):
        ref["source"] = demand["source"] = source
        result = invoke(MISSING, inventory)
        assert result["missing"] == ["ref"] and result["affected_hypotheses"] == {"ref": names}, source
        assert not invoke(TABLE, table)["table"], source
        assert invoke(MATRIX, matrix)["efficiency"]["verified_reuse"]["final_rate"] == 0, source
    ref["source"] = demand["source"] = dict(
        attempts=[dict(state="expired")], selected_frame={"status": "same_connectivity"},
        integrity_passed=True, artifact_sha256="a" * 64, observed_sha256="a" * 64,
    )
    assert invoke(MISSING, inventory)["status"] == "PASS"
    assert invoke(TABLE, table)["table"][0]["energy_hartree"] == -2
    assert invoke(MATRIX, matrix)["efficiency"]["verified_reuse"]["final_rate"] == 0.5


def test_dissociated_product_cannot_fill_intact_adsorption_branch(invoke):
    intact = dict(label="OH*", intact_target=True, energy_hartree=-10, verified=True,
                  evidence_ref="a.log", parsed=dict(dissociated=False))
    split = dict(label="O*+H*", intact_target=False, energy_hartree=-10.1, verified=True,
                 evidence_ref="b.log", identity_valid=True, parsed=dict(dissociated=True))
    wrong = dict(split, label="OH*-bridge", intact_target=True)
    paths = [
        dict(name="adsorption", required_labels=["OH*", "OH*-bridge"],
             barriers=["TS"], solvation=["solv"], controls=["control"]),
        dict(name="split", required_labels=["OH*", "O*+H*"]),
    ]
    for source in (
        wrong,
        dict(wrong, parsed={}, energy_source={"selected_frame": split["parsed"]}),
        dict(wrong, parsed={"printed_electronic": dict(
            dissociated=True, correlated_total_hartree={"MP2": -10.1})}, level="MP2"),
    ):
        inventory = invoke(MISSING, dict(nodes=[intact, source, split], hypotheses=paths))
        assert inventory["missing"] == ["OH*-bridge"]
        assert inventory["identity_issues"] == {"OH*-bridge": "dissociated_endpoint_for_intact_target"}
        assert inventory["affected_hypotheses"] == {"OH*-bridge": ["adsorption"]}
        assert inventory["unverified_evidence"] == {k: ["adsorption"] for k in ("TS", "solv", "control")}
        assert inventory["mechanism"] == "not_evaluated"
        assert invoke(TABLE, dict(nodes=[source]))["table"] == []
    intact["attempts"] = [split]
    table = invoke(TABLE, dict(nodes=[intact, split]))["table"]
    assert [(row["label"], row["energy_hartree"]) for row in table] == [("OH*", -10), ("O*+H*", -10.1)]


def test_preoptimization_split_is_a_lead_not_a_verified_product(invoke):
    intact = dict(label="OH*", intact_target=True, verified=True, evidence_ref="intact.log",
                  energy_hartree=-10, energy_source={"method": "PBE"})
    split = dict(label="O*+H*", identity_valid=True, dissociated=True, verified=True,
                 evidence_ref="candidate.log", energy_hartree=-11)
    paths = [dict(name="adsorption", required_labels=["OH*"]),
             dict(name="split", required_labels=["O*+H*"], references=["ref"], barriers=["TS"])]
    for marker in (
        dict(role="preoptimization_seed_only"),
        dict(warnings=["preoptimization_is_candidate_screening_and_not_vasp_evidence"]),
        dict(evidence_boundary="MLIP prescreen only; not final DFT/scientific evidence"),
    ):
        candidate = dict(split, source={"summary": marker})
        result = invoke(MISSING, dict(nodes=[intact, candidate], hypotheses=paths))
        assert result["identity_issues"] == {"O*+H*": "preoptimization_candidate_only"}
        good, incomplete = result["hypotheses"]
        assert not good["missing"] and not good["unverified_nodes"]
        assert incomplete["missing_states"] == ["O*+H*"]
        assert incomplete["missing_references"] == ["ref"]
        assert incomplete["review"]["barriers"]["not_supplied"] == ["TS"]
        assert not invoke(TABLE, dict(nodes=[candidate]))["table"]
    # A separately selected endpoint can replace the candidate. Compare only
    # with the same method, not a different method hidden in a nested summary.
    product = dict(split, attempts=[candidate], source={"summary": {"method": "PBE"}})
    assert len(invoke(TABLE, dict(nodes=[intact, product]))["table"]) == 2
    product["source"]["summary"]["method"] = "MLIP"
    rejected = invoke(TABLE, dict(nodes=[intact, product]))
    assert rejected["fields"] == ["method"] and not rejected["table"]
    a = dict(intact, source={"fidelity": "refined"})
    b = dict(split, energy_source={"method": "PBE", "fidelity": "screen"})
    assert invoke(TABLE, dict(nodes=[a, b]))["fields"] == ["fidelity"]


def test_cp2k_optimization_endpoint_is_not_segment_stop_or_scf(invoke):
    role = dict(role="converged_numbered_step", last_numbered_step=2, program_ended=True)
    frame = dict(source_calculation_mode="ionic_steps", source_optimization_termination="converged",
                 scf="converged", native_step=2, cp2k_optimization_frame=role,
                 source={"format": "cp2k_xyz"}, geometry_hash="endpoint")
    sp = dict(source_calculation_mode="single_point", scf="converged", geometry_hash="endpoint")
    state = dict(label="CO*", verified=True, converged=True, intact_target=True,
                 evidence_ref="synthetic.log", energy_hartree=-10)
    good = dict(state, label="other", energy_source=frame)
    hypotheses = [dict(name=n, required_labels=[n]) for n in ("CO*", "other")]
    for source, issue in (
        (dict(frame, source_optimization_termination="step_limit"), "optimization_termination_unverified"),
        (dict(frame, cp2k_optimization_frame=dict(role, role="intermediate"), native_step=1),
         "optimization_endpoint_frame_unverified"),
        (dict(frame, native_step=True), "optimization_endpoint_frame_unverified"),
        (dict(frame, scf="unknown"), "native_frame_scf_unverified"),
        (sp, "single_point_not_optimization_endpoint"),
        (dict(sp, selected_frame=dict(frame, geometry_hash="other")), "single_point_endpoint_geometry_unverified"),
    ):
        bad = dict(state, energy_source=source)
        result = invoke(MISSING, dict(nodes=[bad, good], hypotheses=hypotheses))
        assert result["identity_issues"] == {"CO*": issue}
        assert result["affected_hypotheses"] == {"CO*": ["CO*"]}
        assert not invoke(TABLE, dict(nodes=[bad]))["table"]
    raw = dict(label="point", energy_source=sp, energy_hartree=-10, verified=True, evidence_ref="sp.log")
    assert invoke(TABLE, dict(nodes=[raw]))["table"]
    assert invoke(MISSING, dict(nodes=[raw], hypotheses=[dict(name="path", required_labels=["point"])]))[
        "missing"] == ["point"]
    refined = dict(state, energy_source=dict(sp, selected_frame=dict(frame, source_calculation_mode="mixed")),
                   attempts=[dict(frame, source_optimization_termination="step_limit")])
    assert invoke(MISSING, dict(nodes=[refined, good], hypotheses=hypotheses))["missing"] == []
    assert invoke(TABLE, dict(nodes=[refined]))["table"][0]["energy_hartree"] == -10


def test_relative_thermal_energies_require_matching_single_point_layers(invoke):
    model = dict(method="MP2", basis="def2-TZVP", environment="gas")
    raw = dict(status="used", stationary_identity="A", route="HF/def2-SVP Freq", g_hartree=-150.99)
    refined = dict(raw, single_point=model, electronic_shift_hartree=-0.2,
                   single_point_rmsd_angstrom=0.0, g_hartree=-151.19)

    def table(a, b):
        return invoke(TABLE, dict(nodes=[
            dict(label=row["stationary_identity"], energy_kind="G", temperature_k=298.15,
                 energy_hartree=row["g_hartree"], energy_source=row) for row in (a, b)
        ]))

    other = dict(refined, stationary_identity="B", g_hartree=-151.18, electronic_shift_hartree=-0.19)
    assert table(refined, other)["table"][1]["relative_kj_mol"] == pytest.approx(26.2549962)
    assert table(raw, other)["fields"] == ["single_point_model"]
    for key, value in (("basis", "def2-SVP"), ("method", "HF"), ("environment", "water")):
        result = table(refined, dict(other, single_point={**model, key: value}))
        assert result["fields"] == [f"single_point.{key}"] and result["table"] == []


def test_missing_branch_barrier_is_distinct_from_unverified_results_and_controls(invoke):
    doc = pathways()
    direct = dict(doc["hypotheses"][0], required_labels=["R", "P"])
    relay = dict(direct, name="relay", required_labels=["R", "I", "P"], barriers=["TS", "TS-I"])
    doc["hypotheses"] = [direct, relay]
    doc["nodes"] = [r for r in doc["nodes"] if r["label"] not in {"TS", "S", "C"}]
    initial = invoke(MISSING, doc)
    assert initial["reference_usage"]["ref"]["verified"]
    assert initial["distinct_node_priority"] == [dict(label="I", contrasting_pairs=1)]
    contrast, = initial["hypothesis_contrasts"]
    assert contrast["shared_missing_barriers"] == ["TS"]
    assert contrast["missing_distinct_barriers"] == ["TS-I"]

    doc["nodes"].extend(dict(label=k, verified=True, evidence_ref=k + ".log") for k in ("I", "TS"))
    second = invoke(MISSING, doc)
    assert not second["missing"] and not second["distinct_node_priority"]
    assert second["distinct_barrier_priority"] == [dict(label="TS-I", contrasting_pairs=1)]
    assert second["hypotheses"][1]["review"]["barriers"]["not_supplied"] == ["TS-I"]
    saddle = dict(label="TS-I", verified=True, evidence_ref="relay.log", imaginary_modes=0)
    doc["nodes"].append(saddle)
    review = invoke(MISSING, doc)
    assert review["invalid_barrier_modes"] == ["TS-I"] and not review["distinct_barrier_priority"]
    assert review["unverified_evidence"]["TS-I"] == ["relay"]
    assert review["hypotheses"][1]["review"]["barriers"]["supplied_for_review"] == ["TS-I"]
    assert not review["hypotheses"][1]["review"]["barriers"]["not_supplied"]
    saddle["imaginary_modes"] = 1
    final = invoke(MISSING, doc)
    assert not final["distinct_barrier_priority"] and not final["distinct_node_priority"]
    assert final["unverified_evidence"] == {"S": ["path", "relay"], "C": ["path", "relay"]}
    assert final["status"] == "REVIEW" and final["mechanism"] == "not_evaluated"


def test_stationary_mode_records_locate_only_missing_refinement(invoke):
    # molecular.reaction.v1 conformers carry an indexed spectrum, not a mode count.
    a = dict(species="TS-A", index=0, status="used", stationary_identity="a" * 64, sha256="1" * 64,
             frequencies_cm1=[-100., 200., 300.], imaginary_cm1=[-100.], expected_mode_count=3,
             imaginary_modes=[dict(mode_index=0, frequency_cm1=-100.)],
             irc=dict(status="matched", assignment=dict(forward="product", reverse="reactant")))
    b = dict(a, species="TS-B", status="blocked", reason="explicit_single_point_source_required",
             stationary_identity="b" * 64, sha256="2" * 64)
    del b["irc"]
    a["single_point"] = dict(method="MP2", basis="def2-TZVP", environment="gas")
    paths = [dict(name=k, required_labels=["R"], barriers=["TS-" + k]) for k in ("A", "B", "C")]
    nodes = [dict(label="R", verified=True, evidence_ref="R.log")]
    nodes.extend(dict(label=row["species"], verified=True, evidence_ref=row["sha256"], energy_source=row)
                 for row in (a, b))
    inventory = invoke(MISSING, dict(nodes=nodes, hypotheses=paths))
    assert inventory["barrier_issues"] == {"TS-B": ["explicit_single_point_source_required"]}
    assert inventory["unverified_evidence"] == {"TS-B": ["B"], "TS-C": ["C"]}
    assert inventory["distinct_barrier_priority"] == [dict(label="TS-C", contrasting_pairs=2)]
    assert inventory["hypotheses"][1]["review"]["barriers"]["supplied_for_review"] == ["TS-B"]
    run = dict(schema_version="molecular.reaction.v1", status="partial", conformers=[a, b], id="paths")
    batch = dict(schema_version="molecular.cycles.v1", analysis_id="cycles", runs=[run])
    for handoff in (dict(molecular=run), dict(molecular=batch, case_id="paths")):
        reply = invoke(FOLLOW, dict(task=dict(task_id="synthetic", task_family="microkinetics",
                                              gate_status="PASS", handoff=handoff)))
        assert reply["status"] == "BLOCK" and not reply["required_followups"]
        assert reply["caveats"][0].endswith(":explicit_single_point_source_required:TS-B[0]")
    b["reason"] = "single_point_geometry_mismatch"
    wrong = invoke(MISSING, dict(nodes=nodes, hypotheses=paths))
    assert wrong["barrier_issues"] == {"TS-B": ["single_point_geometry_mismatch"]}
    assert wrong["unverified_evidence"] == inventory["unverified_evidence"]
    del a["status"]
    assert "molecular_stationary_record_unverified" in invoke(
        MISSING, dict(nodes=nodes, hypotheses=paths))["barrier_issues"]["TS-A"]
    a["status"] = "used"
    a["imaginary_modes"][0]["mode_index"] = 1
    del a["irc"]
    flags = invoke(MISSING, dict(nodes=nodes, hypotheses=paths))["barrier_issues"]["TS-A"]
    assert "invalid_barrier_modes" in flags and "irc_not_supplied" in flags


def test_one_imaginary_mode_does_not_verify_optimization_or_irc(invoke):
    from chem_compute_gaussian.toolkit import parse_gaussian_text

    doc = pathways()
    doc["hypotheses"].append(dict(doc["hypotheses"][0], name="other", barriers=["estimate"]))
    doc["nodes"].append(dict(label="estimate", verified=True, evidence_ref="reviewed estimate"))
    ts = next(r for r in doc["nodes"] if r["label"] == "TS")
    assignment = dict(forward="product", reverse="reactant")
    matched = dict(status="matched", assignment=assignment, blockers=[])

    def log(completed):
        text = ("#p HF/STO-3G Opt=(TS,CalcFC) Freq\n-----\n Charge = 0 Multiplicity = 1\n"
                " SCF Done: E(RHF) = -10.01 A.U.\n"
                + (" Optimization completed.\n Stationary point found.\n" if completed else "")
                + " Frequencies -- -512.2 109.0 222.1\n Normal termination of Gaussian 16\n")
        parsed = parse_gaussian_text(text)
        assert parsed["imaginary_frequency_count"] == 1 and parsed["optimization_completed"] is completed
        return parsed

    ts.update(imaginary_modes=1, parsed=log(True), irc=matched)
    assert invoke(MISSING, doc)["status"] == "PASS"
    for update, reason in (
        (dict(parsed=log(False)), "optimization_completion_unverified"),
        (dict(parsed=dict(log(True), imaginary_frequency_count=2)), "invalid_barrier_modes"),
        (dict(irc=dict(status="blocked", observed_assignment=assignment,
                       blockers=["irc_endpoint_assignment_mismatch"])), "irc_endpoint_assignment_mismatch"),
        (dict(irc=dict(matched, assignment=dict(forward="product", reverse="product"))),
         "irc_endpoint_assignment_unverified"),
        (dict(irc=None), "irc_not_matched"),
        (dict(source={"selected_frame": {"optimization_completed": False}}), "optimization_completion_unverified"),
    ):
        request = deepcopy(doc)
        next(r for r in request["nodes"] if r["label"] == "TS").update(update)
        result = invoke(MISSING, request)
        assert result["status"] == "REVIEW" and reason in result["barrier_issues"]["TS"]
        assert result["unverified_evidence"] == {"TS": ["path"]}
        review = result["hypotheses"][0]["review"]["barriers"]
        assert review["supplied_for_review"] == ["TS"] and not review["not_supplied"]
        assert not result["distinct_barrier_priority"]
    del ts["irc"]
    assert invoke(MISSING, doc)["barrier_issues"] == {"TS": ["irc_not_supplied"]}
