"""CHE paths, explicit evidence ceilings and kinetic handoffs via the source MCP."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, elementary_charge
from test_kinetic_replay_boundaries import FREE, TOOL, example
from test_kinetic_replay_boundaries import run as run
from test_periodic_neb_handoff import network, receipt
from test_reaction_bookkeeping import _evaluate, _spec


@pytest.fixture(scope="module")
def invoke(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("pathways"))
    env = {"CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": root}
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(3)

        def call(name, args):
            return call_mcp_tool(process, name, args, next(ids))

        assert call("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        for tool in (FREE, TOOL):
            schema = call("chem_compute_list_tools", {
                "server": "compute", "tool": tool, "detail": "full",
            })["tools"][0]["inputSchema"]
            assert schema["required"]
            if tool == FREE:
                assert "pathways" in schema["properties"]["che_profile"]["properties"]
        yield call


def peroxide():
    doc = skill_example("chem-electrocatalysis", FREE, case="peroxide-paths")
    paths = doc["che_profile"]["pathways"]
    paths.append({"path_id": "concerted", "steps": [
        {"step_id": "two", "stoichiometry": {"O2+*": -1, "H2O2+*": 1}},
    ]})
    return doc


@pytest.mark.parametrize(("shift", "limit", "limiting"), [
    (0, 0.70, ["form", "release"]), (-0.2, 0.50, ["release"]), (0.2, 0.50, ["form"]),
])
def test_peroxide_and_reverse(invoke, shift, limit, limiting):
    doc = peroxide()
    doc["states"][1]["delta_static_ev"] += shift
    config = doc["che_profile"]
    steps = config["pathways"][0]["steps"]
    config["pathways"].append({"path_id": "back", "steps": [
        dict(s, stoichiometry={k: -v for k, v in s["stoichiometry"].items()})
        for s in reversed(steps)
    ]})
    offset = 7 * Boltzmann * doc["temperature_k"] / elementary_charge * math.log(10)
    config["conditions"].append({"scale": "SHE", "potential_v": 0.6 - offset, "ph": 7})
    result = invoke(FREE, doc)
    assert result["status"] == "ok" and not result["publication_ready"]
    assert result["rows"][1]["delta_g_ev"] == pytest.approx(4.22 + shift)
    profile = result["che_profile"]
    assert not profile["kinetics_evaluated"] and not profile["selectivity_evaluated"]
    assert len(profile["series"]) == 3
    for row in profile["series"]:
        forward, other, direct, reverse = row["pathways"]
        expected = limit - (offset if row["condition"]["scale"] == "SHE" else 0)
        assert forward["limiting_potential_v"] == pytest.approx(expected, abs=1e-10)
        assert forward["limiting_steps"] == limiting and forward["bound"] == "upper"
        assert [s["delta_g_ev"] for s in forward["steps"]] == pytest.approx(
            [-0.1 + shift, -0.1 - shift], abs=1e-10
        )
        assert reverse["limiting_potential_v"] == pytest.approx(
            expected + 2 * abs(shift), abs=1e-10
        )
        assert reverse["bound"] == "lower"
        for direction, path in ((1, forward), (-1, reverse)):
            assert path["net_electrons_consumed"] == path["net_protons_consumed"] == 2 * direction
            for step in path["steps"]:
                proton = offset if row["condition"]["ph"] else 0
                assert step["proton_shift_ev"] == pytest.approx(direction * proton)
                assert step["electron_shift_ev"] == pytest.approx(direction * (0.6 - proton))
                assert step["reference_delta_g_ev"] + direction * 0.6 == pytest.approx(step["delta_g_ev"])
        assert reverse["net_delta_g_ev"] == pytest.approx(0.2)
        assert forward["net_stoichiometry"] == direct["net_stoichiometry"] == {"O2+*": -1, "H2O2+*": 1}
        assert direct["net_delta_g_ev"] == pytest.approx(-0.2)
        assert direct["steps"][0]["electrons_consumed"] == 2
        assert other["status"] == "unresolved" and other["limiting_potential_v"] is None
        assert other["steps"][0]["state_issues"] == {"O*+H2O": "missing_state"}


def test_cancellation_does_not_create_a_spurious_electrode_response(invoke):
    doc = peroxide()
    doc["states"] = [
        dict(doc["states"][1], state_id=k, delta_static_ev=x, evidence=[k])
        for k, x in zip("ABC", [1, 1.1, 1.3], strict=True)
    ]
    doc["reference_stoichiometry"] = {k: doc["reference_stoichiometry"]["OOH*"] for k in "ABC"}
    doc["che_profile"].update(
        counts={k: dict(electrons=1, protons=1) for k in "ABC"},
        pathways=[dict(path_id="reorder", steps=[
            dict(step_id="mix", stoichiometry=dict(A=-0.1, B=-0.2, C=0.1 + 0.2)),
        ])],
    )
    result = invoke(FREE, doc)["che_profile"]["series"][0]["pathways"][0]
    step = result["steps"][0]
    assert step["electrons_consumed"] == step["protons_consumed"] == 0
    assert step["delta_g_ev"] == pytest.approx(0.07)
    assert result["limiting_potential_v"] is None and result["status"] == "no_feasible_potential"


def test_small_extent_and_mixed_directions(invoke):
    doc = peroxide()
    steps = doc["che_profile"]["pathways"][0]["steps"]
    doc["che_profile"]["pathways"] = [
        dict(path_id="cycle", steps=[steps[0], dict(step_id="back", stoichiometry={"OOH*": -1, "O2+*": 1})]),
        dict(path_id="small", steps=[dict(step_id="form", stoichiometry={"O2+*": -1e-18, "OOH*": 1e-18})]),
    ]
    cycle, small = invoke(FREE, doc)["che_profile"]["series"][0]["pathways"]
    assert cycle["limiting_potential_v"] is None and cycle["net_stoichiometry"] == {}
    assert cycle["potential_interval_v"] == pytest.approx([0.7, 0.7])
    assert small["steps"][0]["electrons_consumed"] == 1e-18
    assert small["limiting_potential_v"] == pytest.approx(0.7)


def test_che_barrier_review_keeps_distinct_surface_hops(invoke):
    from test_recorded_surface_paths import minima

    data = minima()
    for row in data["states"]:
        row["converged"] = True
    data["che_profile"]["pathways"] = [
        dict(path_id=end, steps=[dict(step_id="hop", stoichiometry={"H*": -1, end: 1})])
        for end in ("H_bridge*", "H_hollow*", "missing*")
    ]
    review = invoke(FREE, data)["che_profile"]["barrier_review"]
    bridge, hollow, missing = review["steps"]
    assert bridge["next_check"] == hollow["next_check"] == "review_fixed_composition_hop"
    assert bridge["stoichiometry"] != hollow["stoichiometry"]
    assert missing["next_check"] == "resolve_step_evidence"
    assert not review["atom_mapping_verified"] and review["new_calculations_required"] is None


def test_separate_proton_and_electron_and_chemical_limit(invoke):
    doc = peroxide()
    names = ["*", "H*+", "H*"]
    doc["reference_stoichiometry"] = {
        "*": {"Pt": -1}, "H*+": {"Pt": -1, "H2": -0.5}, "H*": {"Pt": -1, "H2": -0.5},
    }
    for i, state in enumerate(doc["states"]):
        state.update(state_id=names[i], net_formula="PtH" if i else "Pt", charge=int(i == 1),
                     delta_static_ev=[0, -0.1, -0.5][i], delta_frequency_ev=0)
    doc["che_profile"].update(
        counts={k: {"electrons": int(i == 2), "protons": int(i > 0)} for i, k in enumerate(names)},
        conditions=[{"scale": "SHE", "potential_v": 0.2, "ph": x} for x in (0, 7)],
        pathways=[{"path_id": "split", "steps": [
            {"step_id": "p", "stoichiometry": {"*": -1, "H*+": 1}},
            {"step_id": "e", "stoichiometry": {"H*+": -1, "H*": 1}},
        ]}],
    )
    import csv
    import io

    from chem_compute_campaign.free_energy_plot import path_levels_csv
    from chem_compute_core.scientific_plot import ScientificPlot

    doc["che_profile"]["plot_path_id"] = "split"
    profile = invoke(FREE, doc)["che_profile"]
    acid, neutral = [s["pathways"][0] for s in profile["series"]]
    plot = ScientificPlot.model_validate(profile["document"])
    assert "max dG: p" in plot.datasets[-1].label
    assert "U-independent uphill: p" in plot.datasets[-1].label
    rows = list(csv.DictReader(io.StringIO(path_levels_csv(plot))))
    start, proton, electron = rows[-3:]
    assert start["potential_independent_uphill"] == start["is_largest_step"] == ""
    assert proton["potential_scale"] == "SHE" and float(proton["ph"]) == 7
    assert proton["is_largest_step"] == proton["potential_independent_uphill"] == "True"
    assert float(proton["electrons_consumed"]) == 0 and float(electron["electrons_consumed"]) == 1
    assert electron["potential_independent_uphill"] == electron["is_largest_step"] == "False"
    old = plot.model_copy(deep=True)
    for series in old.datasets:
        for point in series.source.point_sources.values():
            point.pop("electrons_consumed", None)
    legacy = list(csv.DictReader(io.StringIO(path_levels_csv(old))))
    assert legacy[-2]["is_largest_step"] == "True"
    assert legacy[-2]["potential_independent_uphill"] == legacy[-2]["electrons_consumed"] == ""
    plot.datasets[-1].source.point_sources["1"]["electrons_consumed"] = 1
    with pytest.raises(ValueError, match="che_path_plot_source_mismatch"):
        path_levels_csv(plot)
    assert [s["delta_g_ev"] for s in acid["steps"]] == pytest.approx([-0.1, -0.2])
    assert acid["limiting_potential_v"] == pytest.approx(0.4)
    assert neutral["status"] == "no_feasible_potential" and neutral["limiting_potential_v"] is None
    assert neutral["potential_independent_uphill"] == ["p"]
    doc["che_profile"]["potential_comparison"] = dict(condition_index=1, window_v=[-1, 1])
    report = invoke(FREE, doc)["che_profile"]["potential_comparison"]
    assert report["pathways"][0]["feasible_window_v"] is None
    assert report["pathways"][0]["potential_independent_uphill"] == ["p"]
    fixed = report["pathways"][0]["step_responses"][0]
    assert fixed["zero_in_window_v"] is fixed["uphill_side_of_zero"] is None
    assert neutral["steps"][0]["delta_g_sign"] == "uphill"
    offset = 7 * Boltzmann * doc["temperature_k"] / elementary_charge * math.log(10)
    assert [s["delta_g_ev"] for s in neutral["steps"]] == pytest.approx([-0.1 + offset, -0.2])


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("delta_frequency_ev", None, "missing_frequency_correction"),
    ("converged", False, "source_not_converged"),
    ("scf_converged", False, "electronic_not_converged"),
    ("numerical_convergence", {"electronic": False}, "electronic_not_converged"),
    ("numerical_convergence", {"electronic": True, "ionic": False}, "source_not_converged"),
    ("status", "error", "periodic_source_not_verified"),
    ("imaginary_modes", 1, "minimum_not_verified"),
    ("reference_state", "foreign", "che_reference_state_mismatch"),
    ("unit", "Ha", "free_energy_comparability_or_unit_mismatch"),
    ("energy_unit", "Ha", "free_energy_comparability_or_unit_mismatch"),
    ("status", "failed", "periodic_source_not_verified"),
    ("net_formula", "PtO2", "target_atom_balance_mismatch"),
    ("dissociated", True, "target_species_changed"),
])
def test_candidate_issues_are_local(invoke, key, value, reason):
    doc = peroxide()
    middle = doc["states"][1]
    if value is None:
        del middle[key]
    else:
        middle[key] = value
    result = invoke(FREE, doc)
    assert result["status"] == "partial"
    assert reason in result["unavailable_states"]["OOH*"]
    assert set(result["state_checks"]) == {"O2+*", "H2O2+*"}
    target, _, direct = result["che_profile"]["series"][0]["pathways"]
    assert target["status"] == "unresolved" and "net_delta_g_ev" not in target
    assert direct["limiting_potential_v"] == pytest.approx(0.7)


@pytest.mark.parametrize("kind", ["charge", "site", "element"])
def test_stoichiometry_not_silently_repaired(invoke, kind):
    doc = peroxide()
    if kind == "charge":
        doc["states"][1]["charge"] = 1
    elif kind == "site":
        doc["states"][1]["sites"] = {"N": 1}
    else:
        doc["che_profile"]["counts"]["OOH*"].update(electrons=0, protons=0)
    for step in doc["che_profile"]["pathways"][0]["steps"]:
        step["stoichiometry"] = {k: n / 2 for k, n in step["stoichiometry"].items()}
    path, _, direct = invoke(FREE, doc)["che_profile"]["series"][0]["pathways"]
    assert path["status"] == "unresolved" and direct["status"] == "resolved"
    for step in path["steps"]:
        assert step["blockers"] == [f"reaction_{kind}_imbalance"]
        assert "delta_g_ev" not in step


@pytest.mark.parametrize("field", ["support_id", "energy_reference", "method_version", "system_ref", "standard_state"])
def test_conflicting_identity_excludes_only_affected_paths(invoke, field):
    doc = peroxide()
    for index, row in enumerate(doc["states"]):
        row[field] = "foreign" if index == 1 else "common"
    stepwise, _, direct = invoke(FREE, doc)["che_profile"]["series"][0]["pathways"]
    assert stepwise["status"] == "unresolved"
    assert stepwise["steps"][0]["blockers"] == [f"reaction_reference_mismatch:{field}"]
    assert direct["limiting_potential_v"] == pytest.approx(0.70)


@pytest.mark.parametrize(("source", "field"), [
    ("energy_source", "support_id"), ("energy_source", "system_ref"),
    ("selected_frame", "energy_reference"), ("summary", "method_version"),
])
def test_selected_source_cannot_hide_an_incompatible_reaction_context(invoke, source, field):
    doc = peroxide()
    first, middle, last = doc["states"]
    first[field] = last[field] = "common"
    middle["source"] = {source: {field: "foreign"}, "attempts": [{field: "foreign"}]}
    profile = invoke(FREE, doc)["che_profile"]
    stepwise, _, direct = profile["series"][0]["pathways"]
    assert stepwise["status"] == "unresolved" and stepwise["limiting_potential_v"] is None
    assert all(step["blockers"] == [f"reaction_reference_mismatch:{field}"] for step in stepwise["steps"])
    assert direct["limiting_potential_v"] == pytest.approx(0.70)
    assert "document" not in profile
    middle["source"][source][field] = "common"
    recovered = invoke(FREE, doc)["che_profile"]
    assert recovered["series"][0]["pathways"][0]["limiting_potential_v"] == pytest.approx(0.70)
    assert recovered["document"]


def test_selected_frame_reference_state_must_match_signed_row(invoke):
    doc = peroxide()
    doc["states"][1]["selected_frame"] = {"reference_state": "foreign"}
    result = invoke(FREE, doc)
    assert result["unavailable_states"] == {"OOH*": "periodic_energy_source_mismatch:reference_state"}
    stepwise, _, direct = result["che_profile"]["series"][0]["pathways"]
    assert stepwise["status"] == "unresolved" and stepwise["limiting_potential_v"] is None
    assert direct["limiting_potential_v"] == pytest.approx(0.70)


def test_missing_states_and_missing_reservoir_counts_are_distinct(invoke):
    doc = peroxide()
    doc["che_profile"]["counts"]["O*+H2O"] = dict(electrons=2, protons=2)
    path, incomplete, _ = invoke(FREE, doc)["che_profile"]["series"][0]["pathways"]
    assert path["status"] == "resolved"
    assert incomplete["steps"][0]["state_issues"] == {"O*+H2O": "missing_state"}
    for missing in ("state", "counts"):
        data = deepcopy(doc)
        if missing == "state":
            del data["states"][1]
        else:
            del data["che_profile"]["counts"]["OOH*"]
        response = invoke(FREE, data)
        profile = response["che_profile"]
        assert profile["state_order"] == ["O2+*", "H2O2+*"]
        path, _, direct = profile["series"][0]["pathways"]
        reason = "missing_state" if missing == "state" else "che_counts_missing"
        assert path["steps"][0]["state_issues"] == {"OOH*": reason}
        assert direct["limiting_potential_v"] == pytest.approx(0.7)
        if missing == "counts":
            assert response["rows"][1]["delta_g_ev"] == pytest.approx(4.22)
            assert profile["unshifted_states"] == ["OOH*"]
    doc["che_profile"]["counts"]["typo"] = dict(electrons=0, protons=0)
    assert "che_counts_must_match_states" in invoke(FREE, doc)["blockers"]


def test_extreme_json_coefficient():
    import numpy as np

    with pytest.raises(ValueError, match="finite"):
        _evaluate(_spec(), {"water": 1 << 1500, "oxygen": -1, "hydrogen": -2})
    coefficients = {"water": np.float64(2), "oxygen": -1, "hydrogen": -2}
    assert _evaluate(_spec(), coefficients).gate.status == "pass"


def test_reference_and_convergence_checked_at_both_boundaries(invoke):
    doc = skill_example("chem-electrocatalysis", FREE, case="adsorption-backfill")
    original = invoke(FREE, doc)

    def review(row):
        return invoke(TOOL, {"task": {"task_family": "periodic_review", "gate_status": "PASS",
                                     "task_id": "ads", "handoff": row}})

    assert review(original)["status"] == "ok"
    for key in ("adsorbed", "support", "references"):
        request, replay = deepcopy(doc), deepcopy(original)
        for row in (request["states"][0], replay["rows"][0]):
            source = row["static_sources"][key]
            if key == "references":
                source = source["H2"]
            source["scf_converged"] = False
        assert invoke(FREE, request)["status"] == "blocked"
        assert review(replay)["status"] == "BLOCK"
    doc["states"][0]["delta_static_ev"] += 0.01
    assert "periodic_static_component_mismatch" in invoke(FREE, doc)["blockers"]


def test_final_state_evidence_controls_mechanism_review(invoke):
    name = "reaction_profile_missing_nodes"
    doc = skill_example("chem-reaction-kinetics", name, case="path-evidence")
    assert invoke("chem_compute_list_tools", {
        "server": doc["server"], "tool": name, "detail": "full",
    })["tools"][0]["inputSchema"]["properties"]["hypotheses"]
    nodes = doc["arguments"]["nodes"]
    call = "chem_compute_call_tool"
    assert invoke(call, doc)["result"]["missing"] == ["C"]
    nodes.append(dict(label="C"))
    assert invoke(call, doc)["result"]["status"] == "REVIEW"
    nodes[-1].update(verified=True, evidence_ref="C.log")
    product = next(n for n in nodes if n["label"] == "P")
    for flag in ({"missing_output": True}, {"output_present": False}, {"connectivity_verified": False},
                 {"excluded_from_target": True}, {"scf_converged": False}):
        product["parsed"] = flag
        result = invoke(call, doc)["result"]
        assert result["status"] == "BLOCK" and result["excluded_nodes"] == ["P"]
        assert result["mechanism_evidence"] == "insufficient_evidence"
    del product["parsed"]
    product["dissociated"] = True  # The intended product can be a dissociated state.
    product["identity_valid"] = True
    ready = invoke(call, doc)["result"]
    assert ready["status"] == "PASS" and ready["mechanism"] == "not_evaluated"


def test_thermal_table_rejects_conflicting_metadata(invoke):
    name = "reaction_profile_energy_table"
    args = skill_example("chem-reaction-kinetics", name, case="matched-thermal-table")
    assert invoke("chem_compute_list_tools", {
        "server": args["server"], "tool": name, "detail": "full",
    })["tools"][0]["inputSchema"]["properties"]["nodes"]
    call = "chem_compute_call_tool"
    for change in ({"reference_state": "1M"}, {"energy_unit": "eV"}, {"status": "failed"},
                   {"blockers": ["missing"]}, {"parsed": {"reference_state": "1M"}},
                   {"parsed": {"verified": False}}, {"parsed": {"scientific_gate_status": "BLOCK"}},
                   {"scf_converged": False}, {"parsed": {"normal_termination": False}}):
        bad = deepcopy(args)
        bad["arguments"]["nodes"][1].update(change)
        result = invoke(call, bad)["result"]
        assert result["status"] == "BLOCK" and not result["table"]
    good = invoke(call, args)["result"]
    assert good["table"][1]["relative_kj_mol"] == pytest.approx(26.2549962)


def test_neb_frequency_failure_and_direction(invoke):
    report = receipt()
    for key, state in report["harmonic_barriers"]["states"].items():
        state["modes"] = [dict(index=1, imaginary=False, cm1=161.31, energy_ev=0.02)]
        if key == "transition":
            state["modes"].append(dict(index=2, imaginary=True, cm1=80.65, energy_ev=0.01))
            state["excluded_imaginary_mode_indices"] = [2]

    def run(doc):
        return invoke(TOOL, {"task": {"task_family": "microkinetics", "gate_status": "PASS",
                                     "task_id": "migrate", "handoff": doc}})

    def review(doc):
        return invoke(TOOL, {"task": {"task_family": "periodic_review", "gate_status": "PASS",
                                     "task_id": "path", "handoff": {
                                         "system_ref": "H-site", "neb_qualification": doc,
                                     }}})

    assert review(report)["status"] == "ok"
    for change in ("failed", "blocked", "zero", "barrier", "source", "harmonic"):
        broken = deepcopy(report)
        harmonic = broken["harmonic_barriers"]
        ts = harmonic["states"]["transition"]
        if change == "zero":
            ts["modes"][1]["cm1"] = 0
        elif change == "barrier":
            harmonic["reverse"]["harmonic_free_energy_barrier_ev"] += 0.04
        elif change == "blocked":
            ts["blockers"] = ["unresolved"]
        else:
            {"source": broken, "harmonic": harmonic, "failed": ts}[change]["scf_converged"] = False
        assert review(broken)["status"] == "BLOCK"
        assert run(network(broken))["status"] == "BLOCK"
    for reverse in (False, True):
        doc = network(report)
        step = doc["steps"][-1]
        if reverse:
            step["neb"]["direction"] = "reverse"
            step["reactants"], step["products"] = step["products"], step["reactants"]
        rate = run(doc)["required_followups"][0]["rates"][-1]
        assert rate["forward_barrier_ev"] == pytest.approx(0.63 if reverse else 0.83)
        assert rate["reverse_barrier_ev"] == pytest.approx(0.83 if reverse else 0.63)


def test_closed_network_does_not_drop_failed_source_flags(invoke):
    skill = "chem-reaction-kinetics"
    doc = skill_example(skill, TOOL, case="fast-isomerization")
    result = invoke(FREE, skill_example(skill, FREE, case="fast-isomerization-free-energies"))
    doc["task"]["handoff"]["free_energy"] = result
    for row in result["rows"]:
        row["support_id"] = "Pt-111"
    for change in ({"energy_unit": "kJ/mol"}, {"scf_converged": False}, {"converged": False},
                   {"blockers": ["unresolved"]}, {"static_sources": {}}, {"support_id": "Pt-100"}):
        broken = deepcopy(doc)
        ts = broken["task"]["handoff"]["free_energy"]["rows"][-1]
        assert ts["state_id"] == "TS"
        ts.update(change)
        blocked = invoke(TOOL, broken)
        assert blocked["status"] == "BLOCK" and not blocked["required_followups"]
    valid = invoke(TOOL, doc)["required_followups"][0]
    rate = valid["rates"][0]
    assert rate["forward_barrier_ev"] - rate["reverse_barrier_ev"] == pytest.approx(0.02)
    assert sum(valid["coverage"].values()) == pytest.approx(1.0)
    ratio = math.exp(0.02 * elementary_charge / (300 * Boltzmann))
    assert valid["coverage"]["B"] == pytest.approx(1 / (1 + ratio))


def test_cantera_dissociation_from_balanced_thermodynamics(invoke, run):
    pytest.importorskip("cantera")
    assert "network" in run({"cantera_schema": "mapped"})["properties"]
    doc = peroxide()
    refs = {"H2_g": {"H2": -1}, "s": {"Pt": -1}, "H_s": {"Pt": -1, "H2": -0.5}}
    doc.update(temperature_k=300, reference_stoichiometry=refs)
    for row, key, formula in zip(doc["states"], refs, ["H2", "Pt", "PtH"], strict=True):
        row.update(state_id=key, net_formula=formula, sites={} if key == "H2_g" else {"M": 1},
                   reference_state="1 bar", temperature_k=300, delta_frequency_ev=0,
                   delta_static_ev=-0.015 if key == "H_s" else 0)
    doc["che_profile"].update(
        reference_ref="1 bar", counts={k: dict(electrons=0, protons=0) for k in refs},
        pathways=[dict(path_id="dissociation", steps=[
            dict(step_id="split", stoichiometry={"s": -2, "H2_g": -1, "H_s": 2}),
        ])],
    )
    result = invoke(FREE, doc)
    path = result["che_profile"]["series"][0]["pathways"][0]
    assert path["status"] == "resolved" and path["limiting_potential_v"] is None
    step = path["steps"][0]
    assert step["delta_g_ev"] == pytest.approx(-0.03)
    # Remove the Pt site marker, already represented by M in the kinetic model.
    pressure = 10**-0.2
    species = {}
    context = dict(unit="eV", temperature_k=300, reference_state="1 bar", method_profile=doc["method_profile"])
    for row in result["rows"]:
        species[row["state_id"]] = dict(
            context, formula=row["net_formula"].removeprefix("Pt"), sites=row["sites"],
            charge=row["charge"], g_ev=row["delta_g_ev"], evidence=row["evidence"][0],
        )
    species["H2_g"].update(pressure_bar=pressure, standard_pressure_bar=1)
    terms = step["stoichiometry"]
    saddle = dict(context, ts=step["step_id"], imaginary_modes=1, forward_barrier_ev=0.76,
                  reactants={k: int(-v) for k, v in terms.items() if v < 0},
                  products={k: int(v) for k, v in terms.items() if v > 0},
                  connectivity_evidence="independent synthetic H-H saddle")
    net = dict(model="open", pools={"M": 1}, initial={"s": 1, "H_s": 0}, species=species,
               steps=[saddle], time_s=50, sample_times_s=[0, 45, 50], residual_tolerance_s_inv=1e-8)
    native = run({"cantera_mapped": dict(
        network=net, site_density_mol_cm2=2e-9, site_density_ref="synthetic", source="H2 dissociation",
    )})
    internal = run(net)
    assert internal["rates"][0]["reverse_barrier_ev"] == pytest.approx(0.79)
    assert native["steady"]["status"] == "within_endpoint_tolerance"
    assert internal["steady_window"] == "within_tolerance"
    ratio = math.sqrt(pressure) * math.exp(0.015 * elementary_charge / (300 * Boltzmann))
    for state in (native["endpoint"], internal):
        assert state["coverage"]["H_s"] == pytest.approx(ratio / (1 + ratio), abs=1e-9)
        assert sum(state["coverage"].values()) == pytest.approx(1, abs=1e-10)


def test_catmap_disputed_reference_never_implies_full_selectivity(run):
    assert "comparison" in run({"catmap_schema": "readback"})["properties"]
    args = example("catmap-data-export")
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    for gas in ("A", "B"):
        net["species"][gas].update(standard_pressure_bar=1, pressure_bar=1)
    net.update(sample_times_s=[0, 45, 50])
    args["catmap_export"].update(
        species_names=list(net["species"]), coverage_species=["X"], temperature_k=300,
        pressure_bar=2, gas_partial_pressures_bar={"A": 1, "B": 1},
        descriptor_values=[[-0.2], [0.3]], selectivity_products=["B"],
        steps=[dict(id=s["ts"], reactants=s["reactants"], products=s["products"],
                    forward_barrier_ev=s["forward_barrier_ev"], reverse_barrier_ev=s["forward_barrier_ev"],
                    evidence="analytic") for s in net["steps"]],
    )
    export = run(args)
    receipt = {k: export[k] for k in ("payload", "payload_sha256")}
    receipt["comparison"] = dict(network=net, flux_tolerance_per_site_s=1e-7)
    for theta, product, reason in (
        (0.12, 0.1, "comparison_unresolved"), (0.5, 0.1, "comparison_unresolved"),
        (0.5, 1e-12, "unresolved_denominator"),
    ):
        point = dict(descriptor=[-0.2], coverage={"X": theta}, net_gas_flux_per_site_s={"A": -product, "B": product})
        receipt["result"] = dict(source_version="fixture", source_sha256="1" * 64, points=[point])
        result = run({"catmap_readback": receipt})
        flow = result["readback"]["non_equilibrium"]
        assert result["result"]["points"] == [point]
        assert flow["status"] == "net_flux_unresolved"
        assert flow["selectivity"][0]["status"] == reason
        assert flow["selectivity"][0]["values"] is None
        if reason == "comparison_unresolved":
            assert flow["excluded_descriptor"] == [-0.2]
        else:
            assert result["comparison"]["flow_status"] == "within_tolerance"
            assert result["comparison"]["flux_discrepancy_floor_per_site_s"]["B"] >= product
    receipt["result"]["points"].append(dict(
        descriptor=[0.3], coverage={"X": 0.4}, net_gas_flux_per_site_s={"A": -0.1, "B": 0.1},
    ))
    rows = run({"catmap_readback": receipt})["readback"]["non_equilibrium"]["selectivity"]
    assert rows[0]["values"] is None and rows[1]["values"] == {"B": 1.0}


@pytest.mark.parametrize("field", ["energy_reference", "method_version", "system_ref", "support_id", "standard_state"])
def test_intermediate_without_metadata_cannot_bridge_two_reference_scales(invoke, field):
    doc = peroxide()
    first, _, last = doc["states"]
    first[field], last[field] = "scale-a", "scale-b"
    result = invoke(FREE, doc)
    pathway, incomplete, direct = result["che_profile"]["series"][0]["pathways"]
    assert pathway["status"] == "unresolved", pathway
    assert pathway["blockers"] == [f"reaction_reference_mismatch:{field}"]
    assert pathway["limiting_potential_v"] is None and "net_delta_g_ev" not in pathway
    # The individual comparisons have no explicit conflict. Keep their evidence.
    assert [step["delta_g_ev"] for step in pathway["steps"]] == pytest.approx([-0.1, -0.1])
    assert direct["status"] == incomplete["status"] == "unresolved"
    last[field] = first[field]
    recovered = invoke(FREE, doc)["che_profile"]["series"][0]["pathways"]
    assert recovered[0]["net_delta_g_ev"] == pytest.approx(-0.2)
    assert recovered[2]["limiting_potential_v"] == pytest.approx(0.7)


def test_stoichiometric_path_plateaus_are_order_independent_and_reversible(invoke, tmp_path):
    doc = peroxide()
    cfg = doc["che_profile"]
    cfg["plot_path_id"] = "peroxide"
    steps = cfg["pathways"][0]["steps"]
    for step in steps:
        step["stoichiometry"] = {k: 2 * n for k, n in step["stoichiometry"].items()}
    cfg["pathways"].append(dict(path_id="back", steps=[
        dict(s, stoichiometry={k: -v for k, v in s["stoichiometry"].items()}) for s in reversed(steps)
    ]))
    profile = invoke(FREE, doc)["che_profile"]
    path = profile["path_plot"]
    assert path["status"] == "ok" and path["unit"] == "eV"
    assert [s["amounts"] for s in path["levels"]] == [
        {"O2+*": 2}, {"OOH*": 2}, {"H2O2+*": 2},
    ]
    mid = path["levels"][1]
    assert mid["delta_static_ev"] == pytest.approx(2 * (4.12 - 4.92))
    assert mid["delta_frequency_ev"] == pytest.approx(0.2)
    assert mid["reference_ev"] == pytest.approx(-1.4)
    baseline, acidic, neutral = path["series"]
    assert baseline["condition"] == cfg["reference"]
    assert baseline["energies_ev"] == pytest.approx([0, -1.4, -2.8])
    for shifted in (acidic, neutral):
        assert shifted["energies_ev"] == pytest.approx([0, -0.2, -0.4])
        assert shifted["electron_ev"][1] + shifted["proton_ev"][1] == pytest.approx(1.2)
    assert neutral["proton_ev"][1] == pytest.approx(14 * Boltzmann * 298.15 * math.log(10) / elementary_charge)
    plot = profile["document"]
    assert plot["y_axis"]["unit"] == "eV"
    points = plot["datasets"][1]["points"]
    assert [p["y"] for p in points if p["point_id"]] == pytest.approx([0, -0.2, -0.4])
    assert [i for i, p in enumerate(points) if p["y"] is None] == [2, 5]
    assert plot["datasets"][1]["source"]["analysis_input_identity"]["OOH*"]["evidence"] == ["fixture-1"]
    checked = invoke("chem_compute_call_tool", dict(
        server="visualization", tool="visualization_scientific_plot",
        arguments=dict(operation="validate", document=plot),
    ))
    assert checked["result"]["figure_identity"] == profile["figure_identity"]
    for operation, arguments in (
        ("save", dict(document=plot)), ("export", dict(output_stem="path", formats=["svg"])),
    ):
        saved = invoke("chem_compute_call_tool", dict(
            server="visualization", tool="visualization_scientific_plot",
            arguments=dict(operation=operation, path="path.plot.json", project_root=str(tmp_path), **arguments),
        ))["result"]
        assert saved["figure_identity"] == profile["figure_identity"], saved
    assert b"<svg" in (tmp_path / "path.svg").read_bytes()
    doc["states"].reverse()
    shuffled = invoke(FREE, doc)["che_profile"]
    assert shuffled["path_plot"] == path and shuffled["figure_identity"] == profile["figure_identity"]
    cfg["plot_path_id"] = "back"
    reverse = invoke(FREE, doc)["che_profile"]["path_plot"]
    assert [s["amounts"] for s in reverse["levels"]] == [s["amounts"] for s in reversed(path["levels"])]
    for forward, back in zip(path["series"], reverse["series"], strict=True):
        assert back["energies_ev"] == pytest.approx([v - forward["energies_ev"][-1]
                                                     for v in reversed(forward["energies_ev"])])


def test_path_uses_actual_nonzero_reference_and_signed_corrections(invoke):
    doc = peroxide()
    cfg = doc["che_profile"]
    cfg["reference"]["potential_v"] = 0.1
    cfg["plot_path_id"] = "peroxide"
    doc["states"][1]["delta_reference_ev"] = -0.05
    profile = invoke(FREE, doc)["che_profile"]
    baseline, acidic, neutral = profile["path_plot"]["series"]
    assert baseline["energies_ev"] == pytest.approx([0, -0.75, -1.4])
    for shifted in (acidic, neutral):
        assert shifted["energies_ev"] == pytest.approx([0, -0.25, -0.4])
    mid = profile["document"]["datasets"][2]["source"]["point_sources"]["1"]
    assert mid["delta_reference_ev"] == -0.05
    assert mid["electron_ev"] + mid["proton_ev"] == pytest.approx(0.5)


def test_path_includes_late_reactants_and_loop_visits_at_distinct_positions(invoke):
    doc = peroxide()
    cfg = doc["che_profile"]
    first, second = cfg["pathways"][0]["steps"]
    second["stoichiometry"] = {"OOH*": -1.5, "H2O2+*": 1.5}
    cfg.update(plot_path_id="peroxide", conditions=[cfg["reference"]])
    profile = invoke(FREE, doc)["che_profile"]
    path = profile["path_plot"]
    assert [s["amounts"] for s in path["levels"]] == [
        {"O2+*": 1, "OOH*": 0.5}, {"OOH*": 1.5}, {"H2O2+*": 1.5},
    ]
    curve, = path["series"]
    assert curve["energies_ev"] == pytest.approx([0, -0.7, -1.75])
    assert curve["energies_ev"][-1] == profile["series"][0]["pathways"][0]["net_delta_g_ev"]
    cfg["pathways"][0]["steps"] = [first, dict(step_id="return", stoichiometry={"OOH*": -1, "O2+*": 1})]
    loop = invoke(FREE, doc)["che_profile"]
    assert loop["path_plot"]["series"][0]["energies_ev"] == pytest.approx([0, -0.7, 0])
    assert list(loop["document"]["datasets"][0]["source"]["point_sources"]) == ["0", "1", "2"]


def test_no_path_chart_across_a_missing_intermediate_or_incompatible_reference(invoke):
    doc = peroxide()
    cfg = doc["che_profile"]
    cfg["plot_path_id"] = "cleavage"
    missing = invoke(FREE, doc)["che_profile"]
    assert missing["path_plot"]["unresolved_steps"] == ["split"] and "document" not in missing
    cfg["plot_path_id"] = "peroxide"
    doc["states"][1]["unit"] = "kJ/mol"
    bad = invoke(FREE, doc)
    assert bad["status"] == "partial" and "unit_mismatch" in bad["unavailable_states"]["OOH*"]
    assert "document" not in bad["che_profile"]
    cfg["plot_path_id"] = "concerted"
    assert invoke(FREE, doc)["che_profile"]["path_plot"]["status"] == "ok"
    doc["states"][1]["unit"] = "eV"
    cfg["plot_path_id"] = "peroxide"
    doc["states"][0]["energy_reference"] = "isolated"
    doc["states"][2]["energy_reference"] = "solvated"
    conflict = invoke(FREE, doc)["che_profile"]
    assert conflict["path_plot"]["blockers"] == ["reaction_reference_mismatch:energy_reference"]
    assert "document" not in conflict
    doc["states"][2]["energy_reference"] = "isolated"
    assert invoke(FREE, doc)["che_profile"]["document"]


@pytest.mark.parametrize("metric", ["largest_step_delta_g_ev", "net_delta_g_ev"])
def test_window_response_over_written_steps(invoke, metric):
    doc = peroxide()
    doc["states"][1]["delta_static_ev"] -= 0.1
    cfg = doc["che_profile"]
    steps = cfg["pathways"][0]["steps"]
    # Deliberately double only release. Lines: -0.8+U and -1.2+2U.
    steps[1]["stoichiometry"] = {"OOH*": -2, "H2O2+*": 2}
    cfg["pathways"].append(dict(path_id="doubled", steps=[
        dict(s, stoichiometry={k: 2 * v for k, v in s["stoichiometry"].items()}) for s in steps
    ]))
    cfg["potential_comparison"] = dict(condition_index=1, window_v=[0.1, 0.7], plot=metric)
    report = invoke(FREE, doc)["che_profile"]["potential_comparison"]
    assert not report["kinetics_evaluated"] and report["basis"] == "as_written"
    assert report["condition"] == cfg["conditions"][1]
    first, missing, direct, doubled = report["pathways"]
    assert missing["status"] == "unresolved" and "points" not in missing
    assert first["switches_v"] == pytest.approx([0.4])
    form, release = first["step_responses"]
    assert form["zero_in_window_v"] is None
    assert release["zero_in_window_v"] == pytest.approx(.6)
    assert release["uphill_side_of_zero"] == "above"
    assert "step_responses" not in missing
    assert first["limiting_steps"] == ["release"]
    assert first["feasible_window_v"] == pytest.approx([0.1, 0.6])
    assert [i["largest_steps"] for i in first["intervals"]] == [["form"], ["release"]]
    assert [p["largest_step_delta_g_ev"] for p in first["points"]] == pytest.approx([-0.7, -0.4, 0.2])
    assert first["points"][1]["largest_steps"] == ["form", "release"]
    assert [p["net_delta_g_ev"] for p in first["points"]] == pytest.approx([-1.7, -0.8, 0.1])
    assert direct["switches_v"] == [] and direct["limiting_potential_v"] == pytest.approx(0.7)
    assert doubled["limiting_potential_v"] == pytest.approx(0.6)
    assert doubled["points"][0]["largest_step_delta_g_ev"] == pytest.approx(-1.4)
    plot = report["document"]
    assert plot["x_axis"]["unit"] == "V" and "RHE" in plot["x_axis"]["label"]
    assert len(plot["datasets"]) == 3
    assert [p["y"] for p in plot["datasets"][0]["points"]] == [p[metric] for p in first["points"]]
    checked = invoke("chem_compute_call_tool", dict(
        server="visualization", tool="visualization_scientific_plot",
        arguments=dict(operation="validate", document=plot),
    ))
    assert checked["result"]["figure_identity"] == report["figure_identity"]
    cfg["potential_comparison"] = dict(condition_index=0, window_v=[0.45, 0.5])
    report = invoke(FREE, doc)["che_profile"]["potential_comparison"]
    assert "document" not in report
    first = report["pathways"][0]
    assert first["switches_v"] == [] and not first["limit_in_window"]
    assert first["feasible_window_v"] == [0.45, 0.5]
    cfg["potential_comparison"]["window_v"] = [0.4, 0.6]
    edge = invoke(FREE, doc)["che_profile"]["potential_comparison"]["pathways"][0]
    assert edge["switches_v"] == [] and edge["limit_in_window"]
    assert edge["feasible_window_v"] == [0.4, 0.6]
    assert edge["points"][0]["largest_steps"] == ["form", "release"]


def test_window_response_bounds_mixed_directions_and_she(invoke):
    doc = peroxide()
    cfg = doc["che_profile"]
    forward = cfg["pathways"][0]["steps"][0]
    reverse = dict(step_id="back", stoichiometry={"OOH*": -1, "O2+*": 1})
    cfg["pathways"] = [
        dict(path_id="cycle", steps=[forward, reverse]),
        dict(path_id="reverse", steps=[reverse]),
    ]
    cfg["conditions"][1]["scale"] = "SHE"
    cfg["potential_comparison"] = dict(condition_index=1, window_v=[0, 1])
    report = invoke(FREE, doc)["che_profile"]["potential_comparison"]
    offset = 7 * Boltzmann * doc["temperature_k"] / elementary_charge * math.log(10)
    cycle, back = report["pathways"]
    assert cycle["limiting_potential_v"] is None
    assert cycle["switches_v"] == pytest.approx([0.7 - offset])
    assert [x["zero_in_window_v"] for x in cycle["step_responses"]] == pytest.approx([.7-offset]*2)
    assert [x["uphill_side_of_zero"] for x in cycle["step_responses"]] == ["above", "below"]
    assert cycle["feasible_window_v"] == pytest.approx([0.7 - offset] * 2)
    assert back["bound"] == "lower" and back["feasible_window_v"] == pytest.approx([0.7 - offset, 1])


def test_shared_reference_withdrawal_follows_frame_not_gas_name(invoke):
    from hashlib import sha256

    doc = skill_example("chem-electrocatalysis", FREE, case="adsorption-backfill")
    template = doc["states"].pop()
    doc["reference_stoichiometry"] = {}
    profile = doc["che_profile"] = dict(
        basis="cumulative_from_common_reference", reference_ref="CHE",
        reference=dict(scale="RHE", potential_v=0, ph=0),
        conditions=[dict(scale="RHE", potential_v=0.15, ph=0)],
        counts={}, pathways=[], plot_path_id="C",
    )
    for surface in "ABC":
        names = [f"{surface}-{i}" for i in range(3)]
        for i, name in enumerate(names):
            row = deepcopy(template)
            src = row["static_sources"]
            row.update(state_id=name, system_ref=surface, sites={surface: 1}, converged=True)
            src["adsorbed"].update(state_id=name, system_ref=surface, artifact_sha256=sha256(name.encode()).hexdigest())
            src["support"].update(system_ref=surface, artifact_sha256=sha256(surface.encode()).hexdigest())
            frame = "shared" if i == 0 and surface != "C" else "other"
            src["references"]["H2"]["frame_id"] = frame
            row["evidence"][:2] = [src["adsorbed"]["artifact_sha256"], src["support"]["artifact_sha256"], frame]
            doc["states"].append(row)
            doc["reference_stoichiometry"][name] = {"H2": -0.5}
            profile["counts"][name] = dict(electrons=1, protons=1)
        profile["pathways"].append(dict(path_id=surface, steps=[
            dict(step_id=f"hop{i}", stoichiometry={names[i]: -1, names[i + 1]: 1}) for i in range(2)
        ]))
    point = doc["states"][0]["static_sources"]["references"]["H2"]
    point["attempts"] = [dict(acceptance_withdrawn=True)]
    clean = invoke(FREE, doc)
    assert clean["status"] == "ok"
    point["source"] = dict(acceptance_withdrawn=True)
    result = invoke(FREE, doc)
    assert result["status"] == "partial"
    assert set(result["unavailable_states"]) == {"A-0", "B-0"}
    assert len(result["rows"]) == len(result["state_checks"]) == 7
    impact, = result["reference_impacts"]
    assert impact["frame_id"] == "shared"
    assert impact["affected_steps"] == [dict(path_id=k, step_id="hop0") for k in "AB"]
    a, b, c = result["che_profile"]["series"][0]["pathways"]
    for path in (a, b):
        assert path["status"] == "unresolved" and "net_delta_g_ev" not in path
        assert "delta_g_ev" not in path["steps"][0]
        assert path["steps"][1]["delta_g_ev"] == pytest.approx(0)
    assert c["status"] == "resolved"
    assert result["che_profile"]["document"] == clean["che_profile"]["document"]


def test_surface_conventions_follow_potential_comparison(invoke):
    doc = peroxide()
    cfg = doc["che_profile"]
    cfg["pathways"] = cfg["pathways"][:1]
    cfg["potential_comparison"] = dict(condition_index=1, window_v=[0, 1], plot="largest_step_delta_g_ev")
    for row in doc["states"]:
        row.update(standard_state="H2 1 bar", system_ref="Pt")
    for row in deepcopy(doc["states"]):
        name = row["state_id"]
        alt = f"Pd:{name}"
        row.update(state_id=alt, system_ref="Pd", sites={"Pd": 1}, net_formula=row["net_formula"].replace("Pt", "Pd"),
                   evidence=[alt])
        if name == "OOH*":
            row["delta_static_ev"] += 0.2
        doc["states"].append(row)
        cfg["counts"][alt] = cfg["counts"][name]
        doc["reference_stoichiometry"][alt] = {
            k.replace("Pt", "Pd"): v for k, v in doc["reference_stoichiometry"][name].items()
        }
    cfg["pathways"].append(dict(path_id="Pd", steps=[
        dict(step_id=s["step_id"], stoichiometry={f"Pd:{k}": v for k, v in s["stoichiometry"].items()})
        for s in cfg["pathways"][0]["steps"]
    ]))

    def compare():
        return invoke(FREE, doc)["che_profile"]["potential_comparison"]

    matched = compare()
    assert [p["limiting_potential_v"] for p in matched["pathways"]] == pytest.approx([0.7, 0.5])
    assert matched["reference"] == cfg["reference"] and matched["condition"] == cfg["conditions"][1]
    assert matched["differing_surface_conventions"] == [] and not matched["selectivity_evaluated"]
    for row in doc["states"][3:]:
        row["standard_state"] = "H2 10 bar"
    other = compare()
    assert other["differing_surface_conventions"] == ["standard_state"]
    assert other["figure_identity"] != matched["figure_identity"]
    pd = other["document"]["datasets"][1]["source"]["analysis_input_identity"]["response"]
    assert pd["state_sources"]["Pd:OOH*"]["standard_state"] == "H2 10 bar"
    assert pd["state_sources"]["Pd:OOH*"]["system_ref"] == "Pd"
    doc["states"][4]["reference_state"] = "foreign"
    partial = compare()
    assert partial["pathways"][1]["status"] == "unresolved"
    assert partial["document"]["datasets"] == matched["document"]["datasets"][:1]


def test_saved_che_alignment_uses_reaction_not_step_label(invoke):
    schema = invoke(TOOL, {"task": {"task_family": "periodic_review", "schema": "che_step_comparison"}})
    assert "state_map" in schema["schema"]["required"]
    doc = peroxide()
    cfg = doc["che_profile"]
    cfg["conditions"].append(dict(scale="RHE", potential_v=.4, ph=7))
    for row in doc["states"]:
        row.update(system_ref="Pt", standard_state="H2 1 bar")
    pt = invoke(FREE, doc)
    cfg["conditions"].pop(0)
    cfg["pathways"][0]["steps"][0]["step_id"] = "bind"
    cfg["pathways"][-1]["steps"][0]["step_id"] = "form"
    for row in doc["states"]:
        row.update(system_ref="Pd", net_formula=row["net_formula"].replace("Pt", "Pd"))
        ref = doc["reference_stoichiometry"][row["state_id"]]
        ref["Pd"] = ref.pop("Pt")
    doc["states"][1]["delta_static_ev"] += .2
    pd = invoke(FREE, doc)
    request = dict(left=dict(receipts={"Pt table": pt}, path_id="peroxide", included_support="Pt"),
                   right=dict(receipts={"Pd table": pd}, path_id="peroxide", included_support="Pd"),
                   state_map={k: k for k in cfg["counts"]})

    def compare():
        task = dict(task_id="compare", task_family="periodic_review", gate_status="PASS",
                    handoff=dict(che_step_comparison=request))
        result = invoke(TOOL, {"task": task})
        assert result["status"] == "ok", result
        return result["required_followups"][0]

    result = compare()
    assert result["solver_invocations"] == 0 and not result["kinetics_evaluated"]
    assert len(result["pairs"]) == 4 and len(result["unmatched"]) == 2
    assert [r["right_minus_left_ev"] for r in result["pairs"]] == pytest.approx([.2, -.2, .2, -.2])
    assert result["pairs"][0]["right"]["step_id"] == "bind"
    assert {r["reason"] for r in result["unmatched"]} == {"no_usable_matching_condition"}
    request["right"]["path_id"] = "concerted"
    different = compare()
    assert not different["pairs"] and "missing_reaction" in {r["reason"] for r in different["unmatched"]}
    request["right"]["path_id"] = "peroxide"
    for row in doc["states"]:
        row.update(standard_state="H2 10 bar")
    request["right"]["receipts"]["Pd table"] = invoke(FREE, doc)
    mismatch = compare()
    assert not mismatch["pairs"] and "method_or_reference_mismatch" in {r["reason"] for r in mismatch["unmatched"]}
    request["right"]["receipts"]["Pd table"] = pd
    pd["che_profile"]["series"][0]["pathways"][0]["steps"][0]["delta_g_ev"] += .3
    stale = compare()
    assert len(stale["pairs"]) == 3 and any(r["reason"] == "step_energy_mismatch" for r in stale["unmatched"])


def test_saved_che_segment_compares_checked_contiguous_steps(invoke):
    receipt = invoke(FREE, peroxide())
    left = dict(path_id="peroxide", receipts={"saved": receipt}, segment_steps=["form", "release"])
    right = dict(path_id="concerted", receipts={"saved": receipt}, segment_steps=["two"])
    request = dict(left=left, right=right, state_map={k: k for k in ("O2+*", "H2O2+*")})

    def compare():
        task = dict(task_id="segment", task_family="periodic_review", gate_status="PASS",
                    handoff=dict(che_step_comparison=request))
        return invoke(TOOL, {"task": task})["required_followups"][0]

    report = compare()
    assert report["status"] == "ok" and report["solver_invocations"] == 0
    assert not report["kinetics_evaluated"]
    for row in report["pairs"]:
        a, b = row["left"], row["right"]
        assert [s["step_id"] for s in a["components"]] == ["form", "release"]
        assert a["stoichiometry"] == b["stoichiometry"] == {"O2+*": -1, "H2O2+*": 1}
        assert a["electrons_consumed"] == a["protons_consumed"] == 2
        assert row["right_minus_left_ev"] == pytest.approx(0)
        assert a["largest_step_delta_g_ev"] == pytest.approx(a["delta_g_ev"] / 2)
    left["segment_steps"] = ["release", "form"]
    assert not compare()["pairs"]
    left["segment_steps"] = ["form"]
    assert not compare()["pairs"]
    left["segment_steps"] = ["form", "release"]
    receipt["che_profile"]["series"][0]["pathways"][0]["steps"][1]["delta_g_ev"] += .3
    changed = compare()
    assert len(changed["pairs"]) == len(report["pairs"]) - 1
    assert any(x["reason"] == "step_energy_mismatch" for x in changed["unmatched"])


def test_saved_che_prefix_uses_mapped_state_not_step_numbers(invoke):
    doc = peroxide()
    first = doc["che_profile"]["pathways"][0]["steps"][0]
    back = dict(step_id="back", stoichiometry={k: -v for k, v in first["stoichiometry"].items()})
    doc["che_profile"]["pathways"].append(dict(
        path_id="loop", steps=[first, back, dict(first, step_id="again")]))
    receipt = invoke(FREE, doc)
    other = deepcopy(receipt)
    left = dict(path_id="peroxide", receipts={"A": receipt})
    right = dict(path_id="concerted", receipts={"B": other})
    request = dict(left=left, right=right, state_map={k: k for k in doc["che_profile"]["counts"]})

    def compare(endpoint):
        task = dict(task_id="prefix", task_family="periodic_review", gate_status="PASS",
                    handoff=dict(che_step_comparison=dict(request, segment_to=endpoint)))
        return invoke(TOOL, {"task": task})["required_followups"][0]

    full = compare("H2O2+*")
    assert full["status"] == "ok" and full["solver_invocations"] == 0
    assert full["pairs"][0]["left"]["segment_steps"] == ["form", "release"]
    assert full["pairs"][0]["right"]["segment_steps"] == ["two"]
    assert not compare("OOH*")["pairs"]
    right["path_id"] = "loop"
    loop = compare("OOH*")
    assert not loop["pairs"] and any(r["reason"] == "ambiguous_segment_endpoint" for r in loop["unmatched"])
    right["path_id"] = "peroxide"
    assert compare("OOH*")["pairs"][0]["right"]["segment_steps"] == ["form"]
    other["rows"][1]["sites"] = {"M": 2}
    assert not compare("OOH*")["pairs"]


def test_saved_che_distinguishes_extent_direction_and_scale(invoke):
    doc = peroxide()
    cfg = doc["che_profile"]
    cfg["conditions"] = [dict(scale="RHE", potential_v=.6, ph=7)]
    original = invoke(FREE, doc)
    offset = 7 * Boltzmann * doc["temperature_k"] / elementary_charge * math.log(10)
    for multiplier, scale, voltage, reason in [
        (2, "RHE", .6, "different_reaction_extent"),
        (.5, "RHE", .6, "different_reaction_extent"),
        (-1, "RHE", .6, "opposite_reaction_direction"),
        (1, "SHE", .6 - offset, "equivalent_potential_different_scale"),
        (1, "SHE", .6, "no_usable_matching_condition"),
    ]:
        changed = deepcopy(doc)
        profile = changed["che_profile"]
        profile["conditions"][0].update(scale=scale, potential_v=voltage)
        steps = profile["pathways"][0]["steps"]
        for step in steps:
            step["stoichiometry"] = {name: n * multiplier for name, n in step["stoichiometry"].items()}
        if multiplier < 0:
            steps.reverse()
        request = dict(left=dict(receipts={"a": original}, path_id="peroxide"),
                       right=dict(receipts={"b": invoke(FREE, changed)}, path_id="peroxide"),
                       state_map={k: k for k in cfg["counts"]})
        task = dict(task_id="basis", task_family="periodic_review", gate_status="PASS",
                    handoff=dict(che_step_comparison=request))
        report, = invoke(TOOL, {"task": task})["required_followups"]
        assert not report["pairs"] and len(report["unmatched"]) == 4
        for point in report["unmatched"]:
            assert point["reason"] == reason
            if point["side"] == "right":
                assert point["condition"]["scale"] == scale
                assert point["condition"]["potential_v"] == voltage
            if reason == "different_reaction_extent":
                factor = multiplier if point["side"] == "right" else 1
                assert point["extent_relative_to_left"] == factor
                assert point["delta_g_ev"] == pytest.approx(-.1 * factor)
                assert point["delta_g_per_left_extent_ev"] == pytest.approx(-.1)
            else:
                assert "delta_g_per_left_extent_ev" not in point
