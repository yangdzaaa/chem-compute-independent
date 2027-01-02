"""Exercise CHE profiles from the same state records used in molecular handoffs."""

from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_campaign.autonomous_planning import (
    AutonomousResearchRequest,
    build_autonomous_research_plan,
    replan_autonomous_research,
)


def test_site_comparison_through_research_and_energy_tools(tmp_path):
    args = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                         case="site-comparison", reference="methods.md")
    args["project_root"] = str(tmp_path)
    energy = args["available_resources"]["free_energy"]
    request = AutonomousResearchRequest(
        research_question=args["research_question"], available_resources={"project_root": str(tmp_path)}
    )
    initial = build_autonomous_research_plan(request)
    assert initial.needs_information == ["site_comparison_required"]
    revised = replan_autonomous_research(
        initial, [{"request_id": initial.clarification_requests[0].request_id, "value": energy}]
    )
    assert revised.steps[0].arguments == energy
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        call = call_mcp_tool(proc, "chem_compute_research_orchestrate", args, 2)
        assert call["status"] == "completed"
        result = call["completed_steps"][0]["result"]["site_comparison"]
        assert result["kinetics_evaluated"] is False
        cu, cu2, ag, ag2 = result["rows"]
        assert cu["aggregation_ev"] is ag["aggregation_ev"] is None
        assert cu2["formation_per_atom_ev"] == pytest.approx(-0.35)
        assert cu2["aggregation_ev"] == pytest.approx(-0.3)
        assert ag2["aggregation_ev"] == pytest.approx(0.2)
        for index, edit in enumerate([
            {"support_id": "other"}, {"delta_reference_ev": 9}, {"delta_frequency_ev": 0.1},
            {"net_formula": "Cu3"}, {"net_formula": None},
        ], 3):
            broken = deepcopy(energy)
            broken["states"][1].update(edit)
            failure = call_mcp_tool(proc, "chem_compute_project_free_energy", broken, index)
            assert failure["status"] == "blocked"
        for i, question in enumerate(["Cu 和 Au 在 TiO2", "Cu 和 Ag 在 MgO"], 8):
            args["research_question"] = "比较 " + question + " 上的单原子稳定性和团簇形成能"
            response = call_mcp_tool(proc, "chem_compute_research_orchestrate", args, i)
            assert response["plan"]["needs_information"] == ["site_comparison_required"]
            assert not response.get("completed_steps")


@pytest.mark.parametrize(("requested", "declared", "compatible"), [
    ("TiO2", "O4Ti2", True), ("O4Ti2", "TiO2", True), ("TiO₂", "TiO2", True),
    ("Ti0.5O1", "TiO2", True), ("Ca(OH)2", "CaH2O2", True), ("Al₂O₃", "Al4O6", True),
    ("TiO3", "O4Ti2", False), ("TiO₂", "TiO3", False), ("Ti0.5O2", "TiO2", False),
    ("Ti0O2", "TiO2", False), ("QqO2", "TiO2", False), ("TiO2 和 MgO", "TiO2", False),
])
def test_site_plan_and_replan_match_support_proportions(requested, declared, compatible):
    doc = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                        case="site-comparison", reference="methods.md")
    energy = doc["available_resources"]["free_energy"]
    energy["site_comparison"]["support_formula"] = declared
    question = doc["research_question"].replace("TiO2", requested)
    request = AutonomousResearchRequest(research_question=question, available_resources={"project_root": "/project"})
    plan = build_autonomous_research_plan(request)
    revised = replan_autonomous_research(
        plan, [{"request_id": plan.clarification_requests[0].request_id, "value": energy}],
    )
    if compatible:
        step, = revised.steps
        assert step.tool_name == "chem_compute_project_free_energy" and step.arguments == energy
        assert not revised.needs_information
    else:
        assert not revised.steps and revised.needs_information == ["site_comparison_required"]


def test_che_plan_requests_only_missing_profile():
    request = AutonomousResearchRequest(
        research_question="做一张 CHE 自由能图",
        available_resources={"project_root": "/project"},
    )
    plan = build_autonomous_research_plan(request)
    assert plan.needs_information == ["che_profile_required"]
    assert not plan.steps
    answer = profile()
    revised = replan_autonomous_research(plan, [
        {"request_id": plan.clarification_requests[0].request_id, "value": answer}
    ])
    assert revised.planning_status == "ready"
    assert revised.steps[0].tool_name == "chem_compute_project_free_energy"
    assert revised.steps[0].arguments == answer


def profile():
    return skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                         case="che-profile", reference="methods.md")["available_resources"]["free_energy"]


def test_comparisons_reject_conflicting_references_without_losing_components(tmp_path):
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        counter = iter(range(2, 30))
        for case, operation in [("site-comparison", "site_comparison"), ("che-profile", "che_profile")]:
            doc = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                                case=case, reference="methods.md")["available_resources"]["free_energy"]
            for field in ("energy_reference", "method_version"):
                request = deepcopy(doc)
                for row in request["states"]:
                    row[field] = "same"
                result = call_mcp_tool(proc, "chem_compute_project_free_energy", request, next(counter))
                assert result["status"] == "ok" and operation in result
                request["states"][1][field] = "other"
                result = call_mcp_tool(proc, "chem_compute_project_free_energy", request, next(counter))
                assert result["status"] == "blocked" and f"reaction_reference_mismatch:{field}" in result["blockers"]
                del request[operation]
                result = call_mcp_tool(proc, "chem_compute_project_free_energy", request, next(counter))
                assert len(result["rows"]) == len(request["states"])


def test_source_flags_survive_component_and_project_handoff(tmp_path):
    from chem_compute_campaign.periodic_handoff import check_energy_flags
    from chem_compute_vasp.calculation_analysis import free_energy_components

    row = dict(state_id="OH", unit="eV", method_profile="test", temperature_k=300,
               delta_static_ev=.5, delta_frequency_ev=-.1, delta_reference_ev=.2, evidence=["example"])
    common = dict(method_profile="test", temperature_k=300)
    refs = {"OH": {"H2": -.5}}
    bad = [
        {"numerical_convergence": {"electronic": False}, "converged": True},
        {"stage": "relax", "numerical_convergence": {"electronic": True, "ionic": False}},
        {"stage": "relax", "numerical_convergence": {"electronic": True}},
        {"numerical_convergence": {"electronic": 1}}, {"numerical_convergence": None},
        {"electronic_converged": False, "numerical_convergence": {"electronic": True}},
        {"ionic_converged": False}, {"stage": "relax", "ionic_converged": None},
        {"status": "error"}, {"status": "completed_unverified"}, {"verified": False},
    ]
    good = [{}, {"stage": "static", "numerical_convergence": {"electronic": True, "ionic": None}},
            {"stage": "relax", "numerical_convergence": {"electronic": True, "ionic": True}}]
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        for index, flags in enumerate(bad + good, 2):
            state = {**row, **flags}
            reply = call_mcp_tool(proc, "chem_compute_project_free_energy",
                                  dict(states=[state], reference_stoichiometry=refs, **common), index)
            if index < len(bad) + 2:
                assert reply["status"] == "blocked" and not reply.get("rows"), flags
                with pytest.raises(ValueError):
                    check_energy_flags(state)
                with pytest.raises(ValueError):
                    free_energy_components([state], refs, **common)
            else:
                check_energy_flags(state)
                assert reply["rows"][0]["delta_g_ev"] == pytest.approx(.6)


def test_che_in_research_and_plot_mcp(tmp_path):
    request = skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                            case="che-profile", reference="methods.md")
    request.update(project_root=str(tmp_path), execute=True)
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        receipt = call_mcp_tool(proc, "chem_compute_research_orchestrate", request, 2)
        assert receipt["status"] == "completed"
        step, = receipt["completed_steps"]
        assert step["tool_name"] == "chem_compute_project_free_energy"
        result = step["result"]
        assert "publication_ready" in result and not result["publication_ready"]
        first, second = result["che_profile"]["series"]
        assert first["energies_ev"] == pytest.approx([0.0, 0.2, 0.0])
        assert second["energies_ev"] == pytest.approx([0.0, -0.1, -0.6])
        assert [row["delta_g_ev"] for row in result["rows"]] == pytest.approx([0.0, 0.2, 0.0])
        document = result["che_profile"]["document"]
        assert document["y_axis"]["unit"] == "eV"
        assert len(document["datasets"]) == 2
        left, right = document["datasets"]
        assert left["points"][1]["x"] < right["points"][0]["x"]
        assert left["points"][2]["y"] is None
        checked = call_mcp_tool(proc, "chem_compute_call_tool", {
            "server": "visualization", "tool": "visualization_scientific_plot",
            "arguments": {"operation": "validate", "project_root": str(tmp_path), "document": document},
        }, 3)
        assert checked["result"]["status"] == "valid"
        assert checked["result"]["figure_identity"] == result["che_profile"]["figure_identity"]


def test_che_shift_reference_and_input_checks():
    from chem_compute_campaign.free_energy_profile import che_profile

    data = profile()
    options = data["che_profile"]
    baseline = {"temperature_k": data["temperature_k"], "method_profile": data["method_profile"],
                "rows": [dict(row, delta_g_ev=row["delta_static_ev"]) for row in data["states"]]}
    original = deepcopy(baseline)
    options["conditions"][0].update(scale="SHE", ph=1.0)
    corrected = che_profile(baseline, options)
    assert corrected["series"][0]["energies_ev"][1] == pytest.approx(0.259159, abs=1e-6)
    assert baseline == original
    for wrong in [
        {"counts": {}}, {"counts": {**options["counts"], "alien": {"electrons": 1, "protons": 0}}},
        {"conditions": options["conditions"][:1] * 2}, {"conditions": []},
        {"basis": "already_shifted"}, {"reference": dict(options["reference"], potential_v=True)},
        {"conditions": [{"scale": "RHE", "ph": 7, "potential_v": float("nan")}]},
    ]:
        with pytest.raises(ValueError):
            che_profile(baseline, {**options, **wrong})


def test_potential_step_clarifies_before_using_archived_che_profile(tmp_path):
    from test_free_energy_archive import create, example

    data = example(tmp_path)
    data.pop("project_root")
    for row in data["states"]:
        row.update(delta_frequency_ev=0, delta_reference_ev=0)
    question = "H* 到 H2* 在 0.15 V vs RHE 下这步自由能多少?"
    args = dict(project_root=str(tmp_path), research_question=question, execute=True)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "ev"))
    with start_mcp_server("compute", env_overrides=env) as proc:
        def call(i, inputs, goal=question):
            return call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                args, research_question=goal, available_resources={"free_energy": inputs},
            ), i)

        initialize_mcp(proc)
        missing = deepcopy(data)
        missing["states"][1].pop("delta_frequency_ev")
        missing["che_profile"]["reference"].pop("scale")
        missing["vasp_sources"]["references"].pop("H2")
        reply = call(2, missing)
        assert reply["status"] == "needs_information" and not reply.get("completed_steps")
        prompt = reply["clarification_requests"][0]["question"]
        assert all(x in prompt for x in ("H2", "SHE/RHE", "delta_frequency_ev"))
        assert "delta_reference_ev" not in prompt
        levels = deepcopy(data)
        levels["che_profile"].pop("pathways")
        levels["che_profile"].pop("plot_path_id")
        assert "pathways" in call(3, levels)["clarification_requests"][0]["question"]
        response = call(4, levels, "只画 CHE 自由能图")
        assert response["status"] == "completed", response.get("completed_steps")
        chart = response["completed_steps"][0]["result"]["che_profile"]
        assert chart["document"] and "pathways" not in chart["series"][0]
        response = call(5, data)
        assert response["status"] == "completed"
        result = response["completed_steps"][0]["result"]
        step = result["che_profile"]["series"][0]["pathways"][0]["steps"][0]
        assert step["status"] == "balanced" and step["delta_g_ev"] == pytest.approx(-.25)
        assert result["rows"][1]["static_sources"]["adsorbed"]["source_dir"] == "two"
        data["che_profile"]["conditions"] = [dict(scale="RHE", ph=7, potential_v=v) for v in (.15, .4, .6)]
        goal = "不同 RHE 电位下哪一步从下坡变为上坡?"
        assert "pathways" in call(6, levels, goal)["clarification_requests"][0]["question"]
        sweep = call(7, data, goal)["completed_steps"][0]["result"]
        assert sweep["rows"] == result["rows"]
        steps = [s["pathways"][0]["steps"][0] for s in sweep["che_profile"]["series"]]
        assert [s["delta_g_ev"] for s in steps] == pytest.approx([-.25, 0, .20])
        assert [s["delta_g_sign"] for s in steps] == ["downhill", "near_zero", "uphill"]
        assert abs(steps[1]["delta_g_ev"]) <= steps[1]["sign_tolerance_ev"]

        # Same endpoints; the proton-only branch is flat at fixed pH, unlike direct PCET.
        goal = "两条竞争路径的分叉随电位变化时哪条上坡?"
        assert "pathways" in call(8, levels, goal)["clarification_requests"][0]["question"]
        create(tmp_path, "charged", {"Pt": 2, "H": 2}, -110.5)
        ion = deepcopy(data["states"][-1])
        ion.update(state_id="H2*+", charge=1)
        ion["vasp_static"]["source_dir"] = "charged"
        data["states"].append(ion)
        data["reference_stoichiometry"]["H2*+"] = {"H2": -1}
        profile = data["che_profile"]
        profile["counts"]["H2*+"] = dict(electrons=1, protons=2)
        profile["pathways"].append(dict(path_id="split", steps=[
            dict(step_id="proton", stoichiometry={"H*": -1, "H2*+": 1}),
            dict(step_id="electron", stoichiometry={"H2*+": -1, "H2*": 1}),
        ]))
        paired = call(9, data, goal)["completed_steps"][0]["result"]["che_profile"]
        assert not paired["kinetics_evaluated"] and not paired["selectivity_evaluated"]
        for point in paired["series"]:
            direct, split = point["pathways"]
            assert direct["net_delta_g_ev"] == pytest.approx(split["net_delta_g_ev"])
            proton, electron = split["steps"]
            assert proton["electron_shift_ev"] == 0
            assert electron["proton_shift_ev"] == 0
        gap = "两条 VASP 路径哪个快? 还缺哪些计算?"
        assert "pathways" in call(10, levels, gap)["clarification_requests"][0]["question"]
        evidence = call(11, data, gap)["completed_steps"][0]["result"]["che_profile"]["barrier_review"]
        for i, query in enumerate((
            "两条竞争路径在不同电位下哪条反应更快?还缺什么证据?",
            "改变电位后,两个反应分支的速率比较还需哪些势垒证据?",
        ), 12):
            answer = call_mcp_tool(proc, "chem_compute_list_tools", dict(query=query, detail="index"), i)
            assert answer["tools"][0]["name"] == "chem_compute_research_orchestrate"
        assert "pathways" in call(14, {}, query)["clarification_requests"][0]["question"]
        result = call(15, data, query)["completed_steps"][0]["result"]["che_profile"]
        assert not result["kinetics_evaluated"] and result["barrier_review"] == evidence
        unrelated = call(16, data, "气相异构化的两条路径哪个更快, 缺哪些计算?")
        assert unrelated["plan"]["research_task_kind"] != "che_free_energy"
        assert not unrelated.get("completed_steps")
        for i, goal in enumerate(("CHE 限制电位", "两条反应路径在不同电位下哪条更有利?"), 17):
            tools = call_mcp_tool(proc, "chem_compute_list_tools", dict(query=goal), i)
            names = [tool["name"] for tool in tools["tools"]]
            assert "chem_compute_project_free_energy" in names[:2]
            assert names[0] in {"chem_compute_project_free_energy", "chem_compute_research_orchestrate"}
            assert "pathways" in call(i+2, levels, goal)["clarification_requests"][0]["question"]
            reviewed = call(i+4, data, goal)["completed_steps"][0]["result"]["che_profile"]
            assert reviewed["series"] == paired["series"] and not reviewed["kinetics_evaluated"]
        for i, goal in enumerate(("不用 CHE 算限制电位", "不同电位下哪条反应路径更快?"), 23):
            assert call(i, data, goal)["plan"]["research_task_kind"] != "che_free_energy"
        goal = "电位调到哪,哪一步还要补动力学证据?"
        assert "pathways" in call(25, levels, goal)["clarification_requests"][0]["question"]
        review = deepcopy(data)
        review["che_profile"]["potential_comparison"] = dict(condition_index=0, window_v=[0, .6])
        answer = call(26, review, goal)["completed_steps"][0]["result"]["che_profile"]
        assert answer["barrier_review"] == evidence and not answer["kinetics_evaluated"]
        assert answer["potential_comparison"]["window_v"] == [0, .6]
        review["che_profile"].pop("conditions")
        assert "conditions" in call(27, review, goal)["clarification_requests"][0]["question"]
        assert not call(28, data, goal + "并计算速率").get("completed_steps")
        for i, goal in enumerate(("究竟哪条反应更快?", "两条路径,哪一条速率更快?"), 29):
            response = call(i, data, goal)
            assert response["plan"]["normalized_question"] == "CHE path barrier evidence gaps, not rates"
            profile = response["completed_steps"][0]["result"]["che_profile"]
            assert not profile["kinetics_evaluated"] and profile["barrier_review"] == evidence
            assert "Not determined" in evidence["rate_comparison"]
        assert not call(31, levels, goal).get("completed_steps")
        assert not call(32, data, "提交计算,哪条反应更快?").get("completed_steps")
        assert evidence["new_calculations_required"] is None
        assert not evidence["activation_barriers_supplied"]
        assert [s["next_check"] for s in evidence["steps"]] == ["carrier_transfer_model"] * 3
        assert [(s["electrons_consumed"], s["protons_consumed"]) for s in evidence["steps"]] == [
            (1, 1), (0, 1), (1, 0),
        ]


def test_step_question_does_not_assume_an_electrode_or_a_hydrogen_source():
    def plan(question):
        return build_autonomous_research_plan(AutonomousResearchRequest(
            research_question=question, available_resources={"project_root": "/project"}
        ))

    for goal in ("气相异构化的反应自由能是多少?", "0.15 V 恒电位模拟这步自由能", "静电位和反应自由能"):
        assert plan(goal).research_task_kind != "che_free_energy"
    assert plan("两条 VASP 路径哪个快? 还缺哪些计算?").research_task_kind != "che_free_energy"
    step = plan("O*→OH* 在 0.15 V 的自由能是多少?")
    assert step.needs_information == ["che_profile_required"]
    assert "氢库" in step.clarification_requests[0].question
    assert not step.steps


def test_archived_h_adsorption_is_one_che_analysis(tmp_path):
    from test_clean_support_profile import clean_path

    inputs = clean_path(tmp_path)
    inputs.pop("project_root")
    inputs["states"].pop()
    del inputs["reference_stoichiometry"]["H2*"]
    profile = inputs["che_profile"]
    del profile["counts"]["H2*"]
    profile["pathways"].pop()
    profile["pathways"][0]["steps"].pop()
    goal = "我有清洁金属面、吸氢面和 H₂ 的旧输出,想按位点比较不同电位下的氢吸附自由能"
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "ev"))
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)

        def call(i, query, data, execute=False):
            return call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                project_root=str(tmp_path), research_question=query, execute=execute,
                available_resources={"free_energy": data},
            ), i)

        result = call(2, goal, inputs, True)
        assert result["status"] == "completed" and not result["side_effects_executed"]
        assert [s["tool_name"] for s in result["plan"]["steps"]] == ["chem_compute_project_free_energy"]
        energy = result["completed_steps"][0]["result"]
        assert energy["rows"][0]["delta_static_ev"] == pytest.approx(-.2)
        che = energy["che_profile"]
        assert che["series"][0]["pathways"][0]["net_delta_g_ev"] == pytest.approx(.06)
        assert not che["kinetics_evaluated"]
        missing = deepcopy(inputs)
        del missing["states"][0]["delta_frequency_ev"]
        response = call(3, "已有吸氢面旧档,比较各位点不同电位下的吸附自由能", missing, True)
        assert "delta_frequency_ev" in response["clarification_requests"][0]["question"]
        assert not response.get("completed_steps")
        for i, suffix in enumerate(("并新建模型", "还要重算", "并提交任务", "并比较动力学速率"), 4):
            assert call(i, goal + suffix, inputs)["plan"]["research_task_kind"] != "che_free_energy"
