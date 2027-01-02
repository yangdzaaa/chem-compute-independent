"""Exercise the researcher's requested operation independently of method keywords."""
import pytest
from chem_compute_campaign.autonomous_planning import (
    AutonomousResearchRequest,
    build_autonomous_research_plan,
)


@pytest.mark.parametrize(("question", "projection"), [
    ("只读取本地 DOSCAR", "total"),
    ("只读取本地 DOSCAR\uff0c画 DOS\uff0c不要画 PDOS", "total"),
    ("不读 vasprun.xml\uff0c只读取已有 DOSCAR 的投影态密度", "spd"),
    ("只读取本地 DOSCAR\uff0c画 DOS 和 PDOS", "spd"),
])
def test_explicit_doscar_read_is_local_and_excludes_negated_components(question, projection):
    result = plan(question, vasp_output_dir="si")
    step, = result.steps
    assert step.tool_name == "chem_compute_project_analyze"
    assert step.arguments["analysis_kind"] == "dos"
    assert step.arguments["parser"] == "doscar"
    assert step.arguments.get("dos_projection", "total") == projection
    assert step.arguments["backend"] == "local"


def plan(question, materials=(), **scope):
    return build_autonomous_research_plan(
        AutonomousResearchRequest(
            research_question=question, materials=list(materials), execute_requested=True,
            available_resources={"project_root": "/project", **scope},
        )
    )


@pytest.mark.parametrize(("question", "kind"), [
    ("检查一下这个 VASP 作业是不是卡住了", "project_status"),
    ("看一下结构是否正常\uff0cvef.pl 看力有没有下降\uff0cOSZICAR 每个离子步电子步是否跑满", "quantum_output_analysis"),
    ("检查 VASP 的 OUTCAR 和 OSZICAR 收敛情况", "quantum_output_analysis"),
    ("Ag(111) 上 NO3 的吸附能怎么计算", "surface_adsorption"),
    ("用 VASP 优化 Ag(111) 上的 NO3\uff0c完成后接静态单点\uff0c再算频率", "vasp_relax_static_frequency"),
    ("将这个 CONTCAR 续算 100 步", "project_recovery"),
    ("把没有收敛的任务接着跑\uff0c已经完成的不要重投", "project_recovery"),
    ("只读取本地 DOSCAR\uff0c画 DOS 和 PDOS", "quantum_output_analysis"),
    ("计算吸附能\uff0c不要跑 NEB", "surface_adsorption"),
    ("比较 Cu 和 Ag 在 TiO2 上的单原子稳定性和团簇形成能", "site_stability"),
    ("用 NEB 算表面扩散势垒", "diffusion"),
    ("用 Gaussian 优化这个分子并计算频率", "thermochemistry"),
    ("用 ORCA 做一个单点能", "single_point_energy"),
    ("把已有的 Gaussian 日志提取成自由能", "quantum_output_analysis"),
    ("用 GROMACS 跑一段分子动力学", "molecular_dynamics"),
    ("对已有的轨迹计算扩散系数", "md_trajectory_analysis"),
    ("用 MACE 对 20 个构型预优化\uff0c然后挑 3 个用 VASP 精修", "ml_dft_screening"),
    ("计算不同电位和 pH 下的覆盖度与选择性", "surface_coverage"),
    ("做一张 CHE 自由能图", "che_free_energy"),
    ("只看 Slurm 队列\uff0c不要提交计算", "scheduler_status"),
])
def test_chinese_request_route(question, kind):
    result = plan(question)
    assert result.research_task_kind == kind
    assert not any(step.stage_kind == "submit" for step in result.steps)
    assert result.steps or result.needs_information


CHAIN = "用 VASP 优化 Ag(111) 上的 NO3\uff0c完成后接静态单点\uff0c再算频率"


def _chain_scope():
    return {
        "project_root": "/project", "workflow_id": "adsorption", "max_seconds": 3600,
        "stages": [
            {"task_id": "opt", "stage": "relax", "remote_workdir": "/scope/calculations/ag_relax_01"},
            {"task_id": "sp", "stage": "static", "remote_workdir": "/scope/calculations/ag_static_01",
             "stage_incar_overrides": {"NSW": 0, "IBRION": -1}},
            {"task_id": "freq", "stage": "frequency", "remote_workdir": "/scope/calculations/ag_frequency_01",
             "stage_incar_overrides": {"IBRION": 5, "NSW": 1}},
        ],
    }


def test_vasp_chain_requests_only_missing_bindings_and_saves_without_launching():
    missing = plan(CHAIN)
    assert "vasp_workflow_stages_required" in missing.needs_information
    assert "materials_or_structure_source" not in missing.needs_information
    scope = _chain_scope()
    result = plan(CHAIN, **scope)
    assert not result.needs_information
    create, = result.steps
    assert create.tool_name == "chem_compute_project_workflow"
    assert create.arguments["branches"] == [{"engine": "vasp", "stages": scope["stages"]}]
    assert create.arguments["start_on_create"] is False
    assert not plan(CHAIN, **scope, task_id="other").steps
    assert not plan(CHAIN, **scope, engine="orca").steps
    assert not plan(CHAIN, **scope, start_on_create="true").steps
    assert not plan(CHAIN, **scope, backend="local").steps
    scope["stages"][1]["task_id"] = "opt"
    assert not plan(CHAIN, **scope).steps


@pytest.mark.parametrize("question", [
    "VASP 的几何弛豫结束了\uff0c沿用末态先求单点能\uff0c然后求振动频率",
    "After the VASP relaxation, use the final geometry for a single point and then compute vibrational frequencies.",
    "Continue from a relaxed VASP cell with a static calculation followed by a frequency analysis.",
])
def test_chain_preserves_selected_stages_and_does_not_repeat_relaxation(question):
    scope = _chain_scope()
    result = plan(question, **scope)
    assert result.research_task_kind == "vasp_relax_static_frequency"
    assert not result.needs_information
    create, = result.steps
    assert create.tool_name == "chem_compute_project_workflow"
    assert create.arguments["branches"][0]["stages"] == scope["stages"]
    assert create.arguments["start_on_create"] is False


@pytest.mark.parametrize("question", [
    "VASP 弛豫后做单点\uff0c不需要振动频率",
    "After VASP relaxation run a single point without calculating frequencies",
    "VASP 优化结束后跑静态\uff0c不再计算振动频率",
    "VASP 优化后先算频率\uff0c再算静态单点",
])
def test_chain_does_not_add_excluded_stages_or_reorder_them(question):
    result = plan(question, **_chain_scope(), start_on_create=True)
    assert not any(step.tool_name == "chem_compute_project_workflow" for step in result.steps)


@pytest.mark.parametrize("question", [
    "VASP 弛豫结束后\uff0c不需要静态单点\uff0c直接算频率",
    "After VASP relaxation, skip the static calculation and compute frequencies",
    "After VASP relaxation run a single point but skip vibrational frequencies",
    "Do not optimize. VASP static and frequency only.",
    "VASP 优化后先算频率再做静态单点",
])
def test_excluded_or_reordered_stage_does_not_use_stale_chain(question):
    from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research

    scope = dict(_chain_scope(), start_on_create=True)
    old = plan(CHAIN, **scope)
    result = plan(question, **scope)
    assert not result.steps
    assert result.needs_information == ["vasp_workflow_stage_conflict"]
    stale = AutonomousResearchRequest(research_question=question, steps=old.steps,
                                      available_resources=scope, execute_requested=True)
    assert not build_autonomous_research_plan(stale).steps
    receipt = orchestrate_autonomous_research(stale, lambda *_: pytest.fail("stale workflow launched"))
    assert receipt.status == "blocked"


@pytest.mark.parametrize("suffix", ["只做预览", "仅列出计划", "preview only", "just show the plan"])
def test_preview_overrides_stale_workflow_start_flag(suffix):
    from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research

    scope = dict(_chain_scope(), start_on_create=True)
    question = CHAIN + ", " + suffix
    result = plan(question, **scope)
    step, = result.steps
    assert step.arguments["execute"] is step.arguments["start_on_create"] is False
    assert scope["start_on_create"] is True
    stale = AutonomousResearchRequest(research_question=question, steps=plan(CHAIN, **scope).steps,
                                      available_resources=scope, execute_requested=True)
    receipt = orchestrate_autonomous_research(stale, lambda *_: pytest.fail("preview launched"))
    assert receipt.status == "blocked"


@pytest.mark.parametrize("suffix", [
    "先把计划列出来\uff0c不要启动计算", "只给我看看方案\uff0c先别跑", "暂不提交\uff0c等我确认",
    "do not submit or start anything", "show me the plan, don't run it yet",
    "不允许提交\uff0c也不要执行", "仅限预览\uff0c禁止执行", "先不要自动提交",
    "hold off on submitting until I confirm", "请先别启动", "do not submit",
])
def test_new_restriction_covers_saved_steps_and_queue(suffix):
    from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research
    from chem_compute_campaign.research_goal_classification import research_execution_conflict

    scope = dict(_chain_scope(), start_on_create=True)
    question = CHAIN + ", " + suffix
    previous = plan(CHAIN, **scope)
    assert previous.steps[0].arguments["start_on_create"] is True
    stale = AutonomousResearchRequest(research_question=question, steps=previous.steps,
                                      available_resources=scope, execute_requested=True)
    calls = []

    def record(name, args):
        calls.append((name, args))
        return {"status": "blocked"}

    receipt = orchestrate_autonomous_research(stale, record)
    assert calls == []
    assert receipt.blockers == ["read_only_request_excludes_execution"]
    assert research_execution_conflict(question) == receipt.blockers[0]
    assert not build_autonomous_research_plan(stale).steps
    assert all(not step.arguments.get("execute") and not step.arguments.get("start_on_create")
               for step in plan(question, **scope).steps)


def test_no_submission_still_permits_reading_the_queue():
    from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research

    q = "只看 Slurm 队列\uff0c不要提交计算"
    steps = plan(q, task_id="current", target="cluster").steps
    calls = []
    request = AutonomousResearchRequest(research_question=q, execute_requested=True, steps=steps,
                                        available_resources={"project_root": "/project"})
    orchestrate_autonomous_research(request, lambda name, args: calls.append(name) or {"status": "completed"})
    assert calls == ["chem_compute_project_status"]


@pytest.mark.parametrize("question", [
    "同一载体为何一种金属保持分散、另一种聚集\uff0c给比较锚定和聚集的方案",
    "Compare isolated metal anchoring versus aggregation on the same support",
])
def test_comparing_dispersion_and_aggregation_needs_compatible_references(question):
    result = plan(question)
    assert result.research_task_kind == "site_stability"
    assert "site_comparison_required" in result.needs_information and not result.steps


@pytest.mark.parametrize(("terminal", "expected"), [
    ("completed", "completed"), ("finished_with_blocks", "blocked"), ("expired", "blocked"),
])
def test_vasp_chain_resumes_only_observation(terminal, expected):
    from chem_compute_campaign.autonomous_orchestration import (
        continue_autonomous_research,
        orchestrate_autonomous_research,
    )

    request = AutonomousResearchRequest(
        research_question=CHAIN, execute_requested=True,
        available_resources={**_chain_scope(), "start_on_create": True},
    )
    calls = []

    def invoke(tool, arguments):
        assert tool == "chem_compute_project_workflow"
        calls.append(arguments["action"])
        if arguments["action"] == "create":
            return {"status": "started", "workflow_dir": "/workflows/adsorption"}
        return {"status": "ok", "progression_status": "running" if len(calls) == 2 else terminal}

    planned = build_autonomous_research_plan(request)
    assert not planned.needs_information
    request = request.model_copy(update={"steps": planned.steps})
    first = orchestrate_autonomous_research(request, invoke)
    assert first.status == "waiting"
    end = continue_autonomous_research(request, first, invoke)
    assert end.status == expected
    if expected == "blocked":
        assert end.failed_steps == ["observe_vasp_chain"]
        assert end.completed_steps[-1].result["progression_status"] == terminal
    assert calls == ["create", "status", "status"]
    assert end.qualification_ceiling == "engineering_check"


@pytest.mark.parametrize("question", [
    "用 ORCA 做一个单点能", "Calculate single-point energy with ORCA", "计算单点能",
])
def test_orca_native_input_and_all_downstream_steps(question):
    result = plan(question, ["orca.inp"], engine="orca", input_path="orca.inp",
                  target="cluster", backend="remote", remote_workdir="/jobs/orca")
    assert not result.needs_information
    assert [step.stage_kind for step in result.steps] == ["prepare", "submit", "monitor", "collect", "analyze"]
    assert all(step.arguments["engine"] == "orca" for step in result.steps)
    assert result.steps[0].arguments["input_path"] == "orca.inp"
    assert all("input_path" not in step.arguments for step in result.steps[1:])
    assert {route.engine for route in result.route_candidates} == {"orca"}
    assert {method.engine for method in result.candidate_methods} == {"orca"}


@pytest.mark.parametrize("q,engine,path", [
    ("ORCA 单点能", "gaussian", "a.inp"),
    ("用 Gaussian 算单点能", "orca", "a.inp"),
    ("用 ORCA 计算单点能", "orca", "a.gjf"),
    ("用 VASP 计算单点能", "vasp", "a.com"),
])
def test_conflicts_never_dispatch(q, engine, path):
    result = plan(q, [path], engine=engine)
    assert not result.steps and result.needs_information


@pytest.mark.parametrize(("question", "engine", "action"), [
    ("用 ORCA 计算水分子的单点能", "gaussian", "prepare"),
    ("从已有 Gaussian 日志提取自由能", "gaussian", "submit"),
    ("计算已有 MD 轨迹的扩散系数", "vasp", "submit"),
    ("检查 VASP 作业状态", "vasp", "submit"),
    ("查看 Slurm 队列", "gaussian", "submit"),
    ("检查 VASP 静态单点输入", "vasp", "prepare"),
    ("用 ORCA 计算单点能", "vasp", "submit"),
])
def test_caller_steps_cannot_change_explicit_operation_or_engine(question, engine, action):
    result = build_autonomous_research_plan(AutonomousResearchRequest(
        research_question=question, materials=["input.inp"],
        available_resources={"project_root": "/project"}, execute_requested=True,
        steps=[{"step_id": "user-supplied", "tool_name": "chem_compute_project_" + action,
                "arguments": {"engine": engine, "execute": True}}],
    ))
    assert not result.steps
    assert set(result.needs_information) & {"requested_engine_conflict", "requested_operation_conflict"}


@pytest.mark.parametrize("q", [
    "不要提交\uff0c只检查 VASP 静态单点能输入",
    "只检查 VASP 静态单点输入",
    "Check VASP single point input only, do not submit",
])
def test_preflight_only(q):
    result = plan(q, ["slab/POSCAR"], engine="vasp", input_path="slab/POSCAR")
    assert not result.needs_information
    step, = result.steps
    assert step.tool_name == "chem_compute_project_prepare"
    assert step.arguments["engine"] == "vasp" and step.arguments["execute"] is False
    assert step.arguments["input_path"] == "slab/POSCAR"


@pytest.mark.parametrize("q", [
    "从已有 Gaussian 日志提取自由能", "把已有的 Gaussian 日志提取成自由能",
    "Extract Gibbs free energy from an existing Gaussian log",
])
def test_thermochemistry_from_existing_log(q):
    result = plan(q, ["water.gjf"], log_path="water.log")
    step, = result.steps
    assert step.tool_name == "chem_compute_project_analyze"
    assert step.arguments["engine"] == "gaussian"
    assert step.arguments["log_path"] == "water.log"
    assert not result.needs_information


@pytest.mark.parametrize("question", [
    "对已有的轨迹计算扩散系数", "Compute diffusion coefficient from existing MD trajectory",
    "从已有 GROMACS 轨迹估算 diffusivity\uff0c不再启动模拟",
    "Estimate diffusivity from my GROMACS trajectory. Do not start a new simulation.",
    "不要重新运行 GROMACS\uff0c从现有轨迹算扩散系数",
    "Estimate diffusivity from existing GROMACS trajectories without running another simulation",
])
def test_trajectory_not_surface_neb(question):
    result = plan(question, ["traj.xtc"], engine="md", analysis_source_path="traj.xtc", analysis_kind="msd")
    assert not result.steps and "gromacs_tpr_path_required" in result.needs_information
    assert "materials_or_structure_source" not in result.needs_information
    assert result.research_task_kinds == ["md_trajectory_analysis"]
    complete = plan(question, ["traj.xtc"], engine="md", analysis_source_path="traj.xtc",
                    target="cluster", resources={"ntasks": 1}, tpr_path="run.tpr",
                    remote_workdir="/scratch/run", analysis_output_name="msd.xvg",
                    analysis_selection="System", analysis_start_ps=0.0, analysis_end_ps=100.0,
                    msd_restart_ps=1.0, msd_max_lag_ps=50.0, msd_fit_start_ps=5.0, msd_fit_end_ps=45.0)
    assert not complete.needs_information
    step, = complete.steps
    assert step.stage_kind == "analyze" and step.arguments["analysis_kind"] == "msd"


def test_fresh_simulation_is_not_silently_replaced_by_postprocessing():
    result = plan("Run a new GROMACS simulation then analyze trajectory MSD")
    assert result.research_task_kind == "molecular_dynamics"


@pytest.mark.parametrize("question", [
    "从已有 GROMACS 轨迹估算 diffusivity\uff0c不再启动模拟",
    "Do not launch a simulation. Estimate diffusivity from my GROMACS trajectory.",
])
def test_no_simulation_with_supplied_submission_step(question):
    result = build_autonomous_research_plan(AutonomousResearchRequest(
        research_question=question, available_resources={"project_root": "/project"}, execute_requested=True,
        steps=[{"step_id": "bad", "tool_name": "chem_compute_project_submit",
                "arguments": {"engine": "md", "execute": True}}],
    ))
    assert not result.steps and "requested_operation_conflict" in result.needs_information


@pytest.mark.parametrize("q", ["计算吸附能\uff0c不要跑 NEB", "Calculate adsorption energy without NEB"])
def test_excluded_neb(q):
    result = plan(q, ["adsorbate/POSCAR"])
    assert result.research_task_kinds == ["surface_adsorption"]
    assert result.steps and result.steps[0].arguments["engine"] == "vasp"


@pytest.mark.parametrize("q", ["只看 Slurm 队列\uff0c不要提交计算", "检查一下这个 VASP 作业是不是卡住了"])
def test_read_only_status(q):
    step, = plan(q, task_id="current", target="cluster").steps
    assert step.tool_name == "chem_compute_project_status"
    assert step.arguments["task_id"] == "current"
    assert step.arguments["include_progress"] is ("Slurm" not in q)


@pytest.mark.parametrize(("ready", "analysis_change"), [
    (False, {}), (None, {}), ("true", {}), (1, {}), (True, {}),
    (True, {"output_parsed": False}), (True, {"integrity_passed": False}),
    (True, {"output_identity": {}}), (True, {"blockers": ["incomplete"]}),
])
def test_only_verified_native_prepare_can_enter_submission(ready, analysis_change):
    from chem_compute_campaign.autonomous_orchestration import orchestrate_autonomous_research

    request = AutonomousResearchRequest(
        research_question="用 ORCA 做一个单点能",
        available_resources={"engine": "orca", "input_path": "water.inp",
                             "project_root": "/project", "project_lease_path": "/scope",
                             "background_monitor": False},
        execute_requested=True,
    )
    planned = build_autonomous_research_plan(request)
    assert planned.steps[0].arguments["task_family"] == "single_point"
    assert planned.steps[1].arguments["background_monitor"] is False
    assert all("background_monitor" not in s.arguments for s in planned.steps if s.stage_kind != "submit")
    seen = []

    def invoke(name, args):
        assert args["engine"] == "orca"
        assert ("project_lease_path" in args) == (name != "chem_compute_project_status")
        seen.append(name.removeprefix("chem_compute_project_"))
        return {
            "prepare": {"status": "prepared", "can_submit": ready, "prepare_executed": True,
                        "input_identity": {"water.inp": {"sha256": "a" * 64}}},
            "submit": {"status": "submitted", "job_id": "50"},
            "status": {"status": "completed"},
            "collect": {"status": "collected"},
            "analyze": {"status": "analyzed", "output_parsed": True, "integrity_passed": True,
                        "output_identity": {"water.out": {"sha256": "b" * 64}}, **analysis_change},
        }[seen[-1]]

    receipt = orchestrate_autonomous_research(request.model_copy(update={"steps": planned.steps}), invoke)
    if ready is True:
        assert seen == ["prepare", "submit", "status", "collect", "analyze"]
        assert (receipt.status == "completed") is (not analysis_change)
    else:
        assert seen == ["prepare"]
        assert receipt.status != "completed"


def test_conformer_comparison_does_not_launch_from_logs_or_unbound_scope():
    question = "Compare the relative stability of two gas-phase conformers at 320 K"
    materials = ["anti.xyz", "gauche.xyz"]
    result = plan(question, materials, scientific_spec={"temperature": 298.15, "pressure": 1})
    assert not result.steps
    assert "conformer_settings_conflict" in result.needs_information
    assert "conformer_execution_scope_required" in result.needs_information
    existing = question + " from existing logs"
    result = plan(existing, materials, log_path="a.log")
    assert "quantum_output_engine_required" in result.needs_information and not result.steps
    result = plan(existing, materials, engine="gaussian", log_path="a.log")
    step, = result.steps
    assert step.tool_name == "chem_compute_project_analyze"
    assert step.arguments["analyze_arguments"]["checks"] == ["thermochemistry"]


def test_gas_conformer_comparison_respects_declared_units_and_observable():
    goal = "Compare relative stability of two gas-phase conformers"
    for pressure in ("2 atmospheres", "1 bar", "100 kPa", "0.2 MPa", "1000 mbar"):
        result = plan(f"{goal} at 320 Kelvin and {pressure}", ["a.xyz", "b.xyz"],
                      scientific_spec={"temperature": 320, "pressure": 1})
        assert "conformer_settings_conflict" in result.needs_information and not result.steps
    for pressure in ("1 atm", "760 torr", "101325 Pa"):
        result = plan(f"{goal} at 320 K and {pressure}", ["a.xyz", "b.xyz"],
                      scientific_spec={"temperature": 320, "pressure": 1})
        assert "conformer_settings_conflict" not in result.needs_information
    result = plan(goal + " using electronic energies only, no free energy", ["a.xyz", "b.xyz"])
    assert result.research_task_kind == "single_point_energy"
    result = plan(goal + " from Gaussian logs, without calculating free energy", log_path="a.log")
    read, = result.steps
    assert read.tool_name == "chem_compute_project_analyze"
    assert "thermochemistry" not in read.arguments.get("analyze_arguments", {}).get("checks", [])


@pytest.mark.parametrize("restriction", [
    "without frequencies", "do not run a frequency calculation", "skip vibrational frequencies",
    "不要做频率", "不做频率", "不用再跑振动频率",
])
def test_frequency_exclusion_is_not_an_implicit_single_point(restriction):
    goal = f"Compare relative stability of gas-phase conformers at 320 K, {restriction}."
    result = plan(goal, ["a.xyz", "b.xyz"])
    assert not result.steps and result.research_task_kind == "ambiguous"
    existing = plan(goal + " Read existing Gaussian logs.", log_path="a.log")
    step, = existing.steps
    assert step.tool_name == "chem_compute_project_analyze"


def test_pressure_si_prefixes_remain_distinct(monkeypatch):
    import sys

    from chem_compute_campaign.autonomous_analysis_scope import conformer_conditions_match

    monkeypatch.setitem(sys.modules, "scipy.constants", None)
    assert conformer_conditions_match("0.101325 MPa", 320, 1)
    assert not conformer_conditions_match("0.101325 mPa", 320, 1)
    assert conformer_conditions_match("101325000 mPa", 320, 1)


@pytest.mark.parametrize("changes", [
    {"local_outputs": {"a": "a.log"}},
    {"local_outputs": {"a": "a.log", "b": "./a.log"}},
    {"local_outputs": {"a": "../a.log", "b": "b.log"}},
    {"local_outputs": {"a": "a.log", "b": ["b.log"]}},
    {"log_path": "unexpected.log"}, {"backend": "remote"}, {"engine": "orca"},
])
def test_paired_conformer_logs_reject_ambiguous_or_conflicting_sources(changes):
    scope = {"local_outputs": {"a": "a.log", "b": "b.log"}, **changes}
    result = plan("Compare relative stability of gas-phase conformers from Gaussian logs", **scope)
    assert result.needs_information and not result.steps


@pytest.mark.parametrize("restriction", [
    "本轮不要做声子计算\uff0c除非后续发现稳定性判断确实依赖它并重新提出理由。",
    "先不算声子\uff0c必要时再讨论声子。",
    "声子计算这次暂缓。",
    "Do not run phonons.",
])
def test_excluded_phonons_do_not_replace_ground_state_path_review(restriction):
    question = "先完成基态吸附、脱卤和偶联路径分析; " + restriction
    result = plan(question, materials=["slab.vasp"])
    assert result.research_question == question
    assert set(result.research_task_kinds) == {"surface_adsorption", "reaction_mechanism"}
    assert all(route.task_family != "phonon" for route in result.route_candidates)
    assert not result.steps


def test_phonon_exclusion_is_local_to_the_requested_method_and_round():
    assert plan("不做声子\uff0c分析分子红外光谱").research_task_kinds == ["spectroscopy"]
    assert plan("本轮需要计算声子色散").research_task_kinds == ["phonon"]
    assert plan("不要计算吸附能\uff0c改算声子").research_task_kinds == ["phonon"]


def test_existing_phonon_output_review_does_not_suggest_new_displacements():
    unknown = plan("只查已有声子输出\uff0c不重新计算")
    assert unknown.research_task_kinds == ["quantum_output_analysis"]
    assert "quantum_output_engine_required" in unknown.needs_information
    result = plan("仅检查 VASP 声子计算结果", vasp_output_dir="saved")
    assert result.research_task_kinds == ["quantum_output_analysis"]
    assert [step.tool_name for step in result.steps] == ["chem_compute_project_analyze"]
