"""Source MCP, selected static frames and independent signed state replay."""
from copy import deepcopy
from itertools import count
from math import exp

import pytest
from chem_compute_campaign.free_energy_checks import support_ratio
from chem_compute_campaign.free_energy_profile import che_profile, site_comparison
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from scipy.constants import Boltzmann, elementary_charge

FREE = "chem_compute_project_free_energy"
FOLLOW = "chem_compute_campaign_plan_followups"


@pytest.fixture(scope="module")
def call(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("aggregation"))
    env = {"CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": root,
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(1)

        def invoke(name, args):
            return call_mcp_tool(server, name, args, next(ids))

        assert invoke("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        for tool in (FREE, FOLLOW):
            result = invoke("chem_compute_list_tools", dict(server="compute", tool=tool, detail="full"))
            assert result["call_with"] == "direct" and result["tools"][0]["inputSchema"]["required"]
        yield invoke


def example(case="supported-aggregation"):
    return skill_example("chem-electrocatalysis", FREE, case=case)


def test_supported_aggregation_and_conditional_formula(call):
    doc = example()
    good = call(FREE, doc)
    assert good["status"] == "ok" and not good["publication_ready"]
    comparison = good["site_comparison"]
    assert not comparison["kinetics_evaluated"]
    single, pair = comparison["rows"]
    assert single["formation_ev"] == pytest.approx(-0.47)
    assert pair["formation_ev"] == pytest.approx(-1.20)
    assert pair["aggregation_ev"] == pytest.approx(-0.26)
    assert pair["relative_to_monomer_per_atom_ev"] == pytest.approx(-0.13)
    evidence = comparison["evidence"]
    assert evidence["formula_matched_states"] == ["single", "pair"]
    assert evidence["common_support_frame"] is None and not evidence["thermal_calculation_verified"]
    for formula in ("not-a-formula", "X", "Ti0O2", "TiO2+", "Ti()O2", "Ni-1", "Qq2", "CO"):
        changed = deepcopy(doc)
        changed["site_comparison"]["support_formula"] = formula
        result = call(FREE, changed)
        assert result["status"] == "blocked" and "site_comparison" not in result
    assert call(FREE, doc) == good
    del doc["states"][0]["support_formula"]
    partial = call(FREE, doc)["site_comparison"]
    assert partial["evidence"]["formula_unconfirmed_states"] == ["single"]
    del doc["states"][1]["support_formula"]
    doc["site_comparison"]["support_formula"] = "CO"
    declared = call(FREE, doc)["site_comparison"]
    assert declared["support_formula"] == "CO" and declared["rows"] == comparison["rows"]
    assert declared["evidence"]["formula_unconfirmed_states"] == ["single", "pair"]


def test_occupancy_ratios_are_exact_and_not_shared_mutable_evidence():
    assert support_ratio("Ti(O)2") == support_ratio("O4Ti2")
    assert support_ratio("Fe0.75Ni0.25O") == support_ratio("Fe3NiO4")
    assert support_ratio("Fe0.75Ni0.25001O") != support_ratio("Fe3NiO4")
    support_ratio("TiO2")["O"] = 9
    assert support_ratio("TiO2") == {"Ti": 1, "O": 2}


def test_replay_rechecks_components_labels_and_references(call):
    doc = example()
    config = doc["site_comparison"]
    original = call(FREE, doc)
    for patch in (
        {"energy_kind": "electronic"}, {"reference_state": "gas"},
        {"reference_formulas": {"bulk-Ni": "Cu"}}, {"energy_source": {"temperature_k": 305}},
        {"support_formula": "MgO2"}, {"energy_source": {"support_formula": "MgO2"}},
        {"evidence": []}, {"reference_stoichiometry": {"bulk-Ni": False}},
    ):
        data = deepcopy(doc)
        data["states"][1].update(patch)
        assert call(FREE, data)["status"] == "blocked"
        replay = deepcopy(original)
        replay["rows"][1].update(patch)
        with pytest.raises(ValueError):
            site_comparison(replay, config)
    assert site_comparison(original, config) == original["site_comparison"]
    for row in doc["states"]:
        row["delta_frequency_ev"] = 0
    result = call(FREE, doc)["site_comparison"]
    assert result["evidence"]["zero_frequency_correction_states"] == ["single", "pair"]
    assert result["rows"][1]["aggregation_ev"] == pytest.approx(-0.30)
    doc["site_comparison"]["energy_kind"] = "electronic"
    assert call(FREE, doc)["status"] == "blocked"
    for row in doc["states"]:
        row["energy_kind"] = "electronic"
    assert call(FREE, doc)["site_comparison"]["rows"] == result["rows"]
    del doc["states"][1]["delta_frequency_ev"]
    assert call(FREE, doc)["status"] == "blocked"


def static_example():
    doc = example()

    def point(energy, tag, **fields):
        return dict(energy_unit="eV", energy_ev=energy, energy_kind="total_energy",
                    method_profile="fixture", energy_reference="PBE", electronic_converged=True,
                    artifact_sha256=tag * 64, **fields)

    for i, row in enumerate(doc["states"], 1):
        del row["support_formula"]
        row.update(system_ref="sheet", delta_reference_ev=0, evidence=[c * 64 for c in (str(i), "d", "b")])
        row["static_sources"] = {
            "adsorbed": point(-100 + row["delta_static_ev"], str(i), system_ref="sheet", state_id=row["state_id"]),
            "support": point(-100, "d", system_ref="sheet", formula="Mg4O4", settings={"ENCUT": 400}),
            "references": {"bulk-Ni": point(-4, "b", formula="Ni")},
        }
        row["delta_static_ev"] += 4 * i
    return doc


def test_algebraic_closure_alone_is_not_a_common_reference(call):
    doc = static_example()
    original = call(FREE, doc)
    comparison = original["site_comparison"]
    assert comparison["evidence"]["formula_matched_states"] == ["single", "pair"]
    assert comparison["evidence"]["common_support_frame"] is True
    assert comparison["rows"][1]["aggregation_ev"] == pytest.approx(-0.26)
    for role, edit, shift in [
        ("support", dict(energy_ev=-99), -1), ("reference", dict(energy_ev=-5), 2),
        ("support", dict(settings={"ENCUT": 500}), 0), ("support", dict(formula="CaO"), 0),
        ("reference", dict(formula="Ni2"), 0), ("support", dict(temperature_k=333), 0),
        ("adsorbed", dict(artifact_sha256="1" * 64), 0),
        ("support", dict(parsed={"energy_ev": -99}), 0), ("support", dict(source={"frame_id": "a"}), 0),
    ]:
        data, receipt = deepcopy(doc), deepcopy(original)
        for row in (data["states"][1], receipt["rows"][1]):
            raw = row["static_sources"]
            (raw["references"]["bulk-Ni"] if role == "reference" else raw[role]).update(edit)
            row["delta_static_ev"] += shift
            row["evidence"].append("1" * 64)
        receipt["rows"][1]["delta_g_ev"] += shift
        assert call(FREE, data)["status"] == "blocked"
        with pytest.raises(ValueError):
            site_comparison(receipt, doc["site_comparison"])
    for i, row in enumerate(doc["states"]):
        row["static_sources"]["adsorbed"].update(artifact_sha256="a" * 64, frame_id=f"frame-{i}")
        row["evidence"].extend(["a" * 64, f"frame-{i}"])
    assert call(FREE, doc)["site_comparison"] == comparison
    del doc["states"][0]["static_sources"]["adsorbed"]["frame_id"]
    assert call(FREE, doc)["status"] == "blocked"


def test_bad_reference_on_replay_is_local_to_participating_steps(call):
    doc = example("peroxide-paths")
    config = doc["che_profile"]
    config["pathways"].append({"path_id": "direct", "steps": [
        {"step_id": "net", "stoichiometry": {"O2+*": -1, "H2O2+*": 1}},
    ]})
    receipt = call(FREE, doc)
    altered = deepcopy(receipt)
    mid = altered["rows"][1]
    ref = next(iter(mid["reference_stoichiometry"]))
    mid["reference_formulas"] = {**mid.get("reference_formulas", {}), ref: "Na"}
    stepwise, _, direct = che_profile(altered, config)["series"][0]["pathways"]
    assert stepwise["status"] == "unresolved" and stepwise["limiting_potential_v"] is None
    assert direct["limiting_potential_v"] == pytest.approx(0.70)
    assert che_profile(receipt, config) == receipt["che_profile"]


def test_plain_che_does_not_reassign_a_declared_reference(call):
    doc = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                        case="che-profile", reference="methods.md")["available_resources"]["free_energy"]
    reference = doc["che_profile"]["reference_ref"]
    nested = deepcopy(doc)
    nested["states"][1]["energy_source"] = {"reference_state": "foreign"}
    assert "che_reference_state_mismatch" in call(FREE, nested)["blockers"]
    for state in doc["states"]:
        state.update(reference_state=reference, support_id="one", support_formula="TiO2")
    good = call(FREE, doc)
    assert good["status"] == "ok"
    for change in (dict(reference_state="foreign"), dict(support_formula="MgO")):
        changed = deepcopy(doc)
        changed["states"][1].update(change)
        assert call(FREE, changed)["status"] == "blocked"
        replay = deepcopy(good)
        replay["rows"][1].update(change)
        with pytest.raises(ValueError, match=r"reference.*mismatch"):
            che_profile(replay, doc["che_profile"])
    assert call(FREE, doc) == good


def test_same_reference_cannot_change_only_the_product_coverage(call):
    data = skill_example("chem-reaction-kinetics", FREE, case="fast-isomerization-free-energies")
    task = skill_example("chem-reaction-kinetics", FOLLOW, case="fast-isomerization")
    for i, row in enumerate(data["states"]):
        raw = static_example()["states"][0]["static_sources"]
        raw["adsorbed"].update(state_id=row["state_id"], artifact_sha256=str(i) * 64,
                               energy_ev=-104 + row["delta_static_ev"])
        raw["references"] = {"H2": dict(raw["references"]["bulk-Ni"], formula="H2")}
        for point in (raw["adsorbed"], raw["support"], raw["references"]["H2"]):
            point["method_profile"] = data["method_profile"]
        row.update(system_ref="sheet", static_sources=raw, support_formula="MgO")
        row["evidence"].extend([str(i) * 64, "d" * 64, "b" * 64])

    def solve(args):
        receipt = call(FREE, args)
        # Each state still closes when taken independently.
        assert receipt["status"] == "ok"
        task["task"]["handoff"]["free_energy"] = receipt
        return call(FOLLOW, task)

    clean = solve(data)
    out = clean["required_followups"][0]
    equilibrium = 1 / (1 + exp(0.02 * elementary_charge / (Boltzmann * 300)))
    assert out["coverage"]["B"] == pytest.approx(equilibrium, abs=1e-10)
    assert out["rates"][0]["forward_barrier_ev"] == pytest.approx(0.2)
    assert out["rates"][0]["reverse_barrier_ev"] == pytest.approx(0.18)
    for key in ("support", "reference", "settings", "frame"):
        changed = deepcopy(data)
        product = changed["states"][1]
        sources = product["static_sources"]
        if key == "frame":
            sources["adsorbed"]["artifact_sha256"] = "0" * 64
            product["evidence"].append("0" * 64)
        elif key == "settings":
            del sources["support"]["settings"]
            sources["support"]["parsed"] = {"settings": {"ENCUT": 500}}
        else:
            point = sources["support"] if key == "support" else sources["references"]["H2"]
            point["energy_ev"] += 0.1
            product["delta_static_ev"] -= 0.1
        failed = solve(changed)
        assert failed["status"] == "BLOCK" and "site_static_" in str(failed["caveats"])
        assert not failed["required_followups"]
    assert solve(data)["required_followups"] == clean["required_followups"]


def test_electronic_observation_survives_but_cannot_supply_gibbs_rates(call):
    doc = example("adsorption-backfill")
    state = doc["states"][0]
    state["energy_kind"] = "electronic"
    assert call(FREE, doc)["status"] == "blocked"
    state["delta_frequency_ev"] = 0
    receipt = call(FREE, doc)
    assert receipt["status"] == "ok" and receipt["rows"][0]["delta_static_ev"] == -0.05
    grid = skill_example("chem-reaction-kinetics", FOLLOW, case="adsorption-che-grid")
    grid["task"]["handoff"]["periodic_state"]["free_energy"] = receipt
    blocked = call(FOLLOW, grid)
    assert blocked["status"] == "BLOCK" and "free_energy_requires_gibbs_basis" in blocked["caveats"]
    state.update(energy_kind="gibbs", delta_frequency_ev=0.03)
    grid["task"]["handoff"]["periodic_state"]["free_energy"] = call(FREE, doc)
    result = call(FOLLOW, grid)["required_followups"][0]
    assert result["evaluated_conditions"] == 4 and not result["failed_conditions"]
    for condition in result["conditions"]:
        assert sum(condition["prediction"]["coverage"].values()) == pytest.approx(1.0, abs=1e-10)


def test_selected_layers_cannot_hide_the_energy_basis_or_conflict_on_replay(call):
    doc = example()
    receipt = call(FREE, doc)
    for invalid in (None, [], {"missing": []}):
        with pytest.raises(ValueError, match="free_energy_evidence_mismatch"):
            site_comparison(dict(receipt, unavailable_states=invalid), doc["site_comparison"])
    for row in doc["states"]:
        del row["energy_kind"]
        row["delta_frequency_ev"] = 0
    doc["states"][1]["source"] = {"energy_kind": "electronic"}
    assert "site_energy_kind_mismatch:pair" in call(FREE, doc)["blockers"]
    doc["site_comparison"]["energy_kind"] = "electronic"
    assert call(FREE, doc)["status"] == "ok"

    inputs = example("adsorption-backfill")
    state = inputs["states"][0]
    state["energy_source"] = {"energy_kind": "electronic"}
    assert call(FREE, inputs)["status"] == "blocked"
    state["delta_frequency_ev"] = 0
    receipt = call(FREE, inputs)
    assert receipt["status"] == "ok"
    grid = skill_example("chem-reaction-kinetics", FOLLOW, case="adsorption-che-grid")
    grid["task"]["handoff"]["periodic_state"]["free_energy"] = receipt
    assert "free_energy_requires_gibbs_basis" in call(FOLLOW, grid)["caveats"]
    restored = call(FREE, example("adsorption-backfill"))
    grid["task"]["handoff"]["periodic_state"]["free_energy"] = restored
    row = restored["rows"][0]
    row["attempts"] = [{"status": "failed", "energy_kind": "electronic"}]
    row["parsed"] = {"settings": {"ENCUT": 500}}
    row["source"] = {"settings": {"ENCUT": 400}}
    assert "periodic_energy_source_mismatch:settings" in call(FOLLOW, grid)["caveats"]
    row["source"]["settings"]["ENCUT"] = 500
    assert call(FOLLOW, grid)["status"] == "ok"


def test_reviewed_reference_retains_observation_and_reuse_limits(call):
    doc = example("adsorption-backfill")
    references = doc["states"][0]["static_sources"]["references"]
    original = references["H2"]

    def review(point):
        return call(FOLLOW, {"task": dict(task_id="raw", gate_status="PASS",
                                          task_family="periodic_review", handoff=point)})

    def observe(point):
        response = review(point)
        assert response["status"] == "ok"
        obs = response["required_followups"][0]
        assert obs["energy_ev"] == original["energy_ev"]
        assert not obs["scientific_qualification_passed"]
        return obs

    for patch in (
        {"dissociated": True}, {"original_species_metric_eligible": False},
        {"source": {"retain_original_label": False}}, {"formula": "H"},
        {"parsed": {"formula": "H"}}, {"temperature_k": 305}, {"state_id": "N2"},
    ):
        references["H2"] = dict(original, **patch)
        assert call(FREE, doc)["status"] == "blocked"
        for _ in range(2):
            obs = observe(references["H2"])
            if "formula" in patch or "parsed" in patch:
                assert obs["formula"] == "H"
            elif "temperature_k" not in patch and "state_id" not in patch:
                assert obs["original_species_metric_eligible"] is False
            references["H2"] = obs
            assert call(FREE, doc)["status"] == "blocked"
    for change in ({"electronic_converged": False}, {"parsed": {"missing_output": True}}):
        invalid = review(dict(original, dissociated=True, **change))
        assert invalid["status"] == "BLOCK" and not invalid["required_followups"]
    references["H2"] = observe(dict(original, formula="H2", state_id="H2"))
    assert call(FREE, doc)["status"] == "ok"
