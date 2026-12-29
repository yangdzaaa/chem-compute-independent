"""Classify existing research goals without generating or executing routes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chem_compute_campaign.autonomous_models import AutonomousToolStep


@dataclass(frozen=True)
class _GoalClassification:
    research_task_kind: str
    normalized_question: str
    target_system: Mapping[str, object]
    target_properties: list[str]


def _positive_goal(text: str) -> str:
    """Remove excluded methods only. Preserve the user's positive request in the same clause."""
    return re.sub(
        r"(?:不要|不用|无需|不需要|不再|不必|禁止|不做|不跑|不算|不使用|不读取?|不画|排除|"
        r"\b(?:without|no|exclude|do not|don't)\b)\s*"
        r"(?:(?:再|重新)?(?:跑|算|做|计算|进行|运行|使用|提交|读取?|绘制|画|分析)|"
        r"(?:running|using|run|use|read|plot|calculating|calculate|computing|compute)\s+)?\s*"
        r"(?:ci[- ]?neb|neb|gaussian|orca|vasp|gromacs|扩散(?:势垒)?|单点(?:能)?|(?:振动)?频率|吸附能|选择性|"
        r"(?:vibrational\s+)?frequenc(?:y|ies)|"
        r"selectivity|doscar|vasprun\.xml|pdos|投影态密度|分波态密度)"
        r"(?![a-z0-9_])", " ", text.casefold(),
    )


_EXCLUDED_RUN = re.compile(
    r"(?:不要|不需要|不必|不再|无需|不用|别|禁止|不得|不)\s*(?:再|重新|再次)?\s*"
    r"(?:启动|运行|执行|开展|进行|重启|续算|重跑)|"
    r"\b(?:do not|don['\u2019]t|never|without|no need to)\s+(?:re)?"
    r"(?:run(?:ning)?|start(?:ing)?|launch(?:ing)?|simulat(?:e|ing)|resum(?:e|ing))\b",
    re.I,
)


def preview_only(question: str) -> bool:
    """An explicit preview limits execution even when reusing a saved resource scope."""
    return bool(re.search(
        r"(?:只|仅)(?:做|需|要|限|列出|给出|生成|看|给我看看?)?(?:预览|计划|方案)|"
        r"\b(?:(?:preview|plan)\s+only|(?:just|only)\s+(?:show\s+(?:the\s+)?plan|preview)|dry[- ]run)\b",
        question, re.I,
    ))


_STAGE_EXCLUSION = re.compile(
    r"(?:不(?:要|用|需要|再|必)?|无需|跳过|略过|取消|省略|别|禁止)\s*"
    r"(?:(?:再|重新)?(?:做|算|跑|计算|进行|运行))?\s*(?:结构|几何|振动)?\s*$|"
    r"\b(?:skip|omit|without|exclude|no|do not|don['\u2019]t|never)\s+"
    r"(?:(?:the|a|an|performing|running|calculating|compute|calculate|geometry|vibrational)\s+)*$"
)


def _vasp_stages(goal: str) -> tuple[list[str], bool]:
    """Read stage order and exclusions together before removing negated method names."""
    stages: list[str] = []
    excluded = False
    for match in re.finditer(
        r"(?P<relax>优化|弛豫|\b(?:relax(?:ed|ation)?|optimi[sz](?:ation|ed|e))\b)|"
        r"(?P<static>静态|单点|\b(?:static|single[- ]point)\b)|"
        r"(?P<frequency>频率|\bfrequenc(?:y|ies)\b)", goal,
    ):
        if _STAGE_EXCLUSION.search(goal[max(0, match.start() - 64):match.start()]):
            excluded = True
        if match.lastgroup and (not stages or stages[-1] != match.lastgroup):
            stages.append(match.lastgroup)
    return stages, excluded


def submission_conflict(
    question: str, steps: Sequence[AutonomousToolStep] | None, *, workflow_preview: bool = False,
    planning_sweep: bool = False,
) -> bool:
    """Apply the same restriction to newly planned steps and persisted dispatches.

    A queued recipe has no inspectable project steps at this boundary. It can
    still be observed, but never dispatched on a no-submission instruction.
    """
    if not (_EXCLUDED_RUN.search(question) or re.search(
        r"(?:不要|不允许|无需|禁止|不得|不再|不用|不必|不需要|别|不)\s*(?:重新|再次|自动|再)?\s*(?:提交|投递|重投|运行计算)|"
        r"只(?:分析|检查|查看|读|看|提取|解析|生成输入|预览)|怎么计算|如何计算|"
        r"(?:不要|不必|禁止|不再|不要再|不用|别|无需)\s*(?:跑|重算|重做|计算|执行)(?!\s*(?:ci-?)?neb)|"
        r"\b(?:do not|don['\u2019]t|never|without|no|hold off on)\s+(?:submit(?:ting)?|submission|running|rerun)|"
        r"\b(?:read[- ]only|dry[- ]run|how (?:do I|to) calculate)\b", question, re.I,
    )):
        return False
    if steps is None:
        return True
    return any(
        step.tool_name not in {"chem_compute_project_analyze", "chem_compute_project_status",
                               "chem_compute_project_tasks", "chem_compute_project_free_energy"}
        and not (workflow_preview and step.tool_name == "chem_compute_project_workflow"
                 and step.arguments.get("execute") is False and step.arguments.get("start_on_create") is False)
        and not (planning_sweep and step.tool_name == "chem_compute_campaign_plan_followups")
        and not (step.tool_name in {"chem_compute_project_prepare", "chem_compute_project_recover"}
                 and step.arguments.get("execute") is False)
        for step in steps
    )


def research_execution_conflict(
    question: str, *, steps: Sequence[AutonomousToolStep] | None = None, planning_sweep: bool = False,
) -> str | None:
    """Recheck explicit restrictions on previously persisted plans before dispatch."""
    if preview_only(question) or submission_conflict(question, steps, planning_sweep=planning_sweep):
        return "read_only_request_excludes_execution"
    if "vasp" in question.casefold() and "requested_stages" in _classify_goal(question).target_system:
        return "vasp_workflow_stage_conflict"
    return None


def _operation_kind(goal: str) -> str | None:
    """Recognize project operations before matching method words like 'single point'."""
    if re.search(r"(?:只看|查看|检查|查询|列出|show|inspect|check).{0,16}(?:队列|queue|squeue)", goal):
        return "scheduler_status"
    if re.search(r"续算|接着跑|继续计算|重启计算|\b(?:resume|restart)\b", goal):
        return "project_recovery"
    if re.search(r"卡住|作业状态|任务进度|\b(?:stalled|job status)\b", goal):
        return "project_status"
    if re.search(r"检查|核对|验证|预检|\b(?:check|validate|preflight)\b", goal) and re.search(
        r"输入|incar|kpoints|potcar|\binputs?\b", goal
    ):
        return "input_check"
    return None


def _classify_goal(user_goal_text: str) -> _GoalClassification:
    """Recognize planning topics, without inferring final models or parameters.

    Specific topics precede their generic parents. Latin terms are matched at word
    boundaries so e.g. "dosage" and "circuit" cannot select DOS and IRC routes.
    Multiple independent topics remain visible to the planning entry point.
    """
    goal = _positive_goal(user_goal_text)
    operation = _operation_kind(_EXCLUDED_RUN.sub(" ", goal))
    if operation:
        return _GoalClassification(operation, operation, {"system_class": "project"}, [operation])
    trajectory_diffusion = bool(
        re.search(r"轨迹|trajectory|trajectories|\.xtc|\.trr", goal)
        and re.search(r"扩散系数|diffusion coefficient|diffusivity", goal)
    )
    if trajectory_diffusion:
        goal = re.sub(r"扩散系数|diffusion coefficients?|diffusivity", " msd ", goal)
    if re.search(r"gaussian|orca", goal) and re.search(
        r"优化.{0,12}频率|optimi[sz].{0,24}frequenc", goal
    ):
        goal += " thermochemistry"
    if _goal_has_term(goal, "vasp"):
        stages, excluded = _vasp_stages(user_goal_text.casefold())
        if not excluded and stages == ["relax", "static", "frequency"]:
            return _GoalClassification("vasp_relax_static_frequency", "relax → static → frequency",
                                       {"system_class": "periodic_solid"}, ["structure", "energy", "frequencies"])
        if len(set(stages)) == 3:
            return _GoalClassification("ambiguous", "confirm VASP stage order",
                                       {"system_class": "periodic_solid", "requested_stages": stages}, [])
    supported_metal = (
        re.search(r"载体|基底|\b(?:support|substrate)\b", goal)
        and re.search(r"锚定|分散|单原子|\b(?:anchoring|dispersion|isolated atoms?)\b", goal)
        and re.search(r"聚集|团聚|团簇|\b(?:aggregation|clustering|clusters?)\b", goal)
    )
    if supported_metal or ("团簇" in goal and "形成能" in goal and "稳定性" in goal):
        return _GoalClassification("site_stability", "site and cluster stability",
                                   {"system_class": "surface"}, ["formation_energy", "site_stability"])
    if "vasp" in goal and re.search(r"mace|sevennet|mlip|机器学习势", goal) and re.search(
        r"预优化|筛选|筛查|screen|pre.?relax", goal
    ):
        return _GoalClassification("ml_dft_screening", "ML screening and DFT refinement",
                                   {"system_class": "candidate_set"}, ["ranking", "dft_energy"])
    if _goal_has_term(goal, "che") and re.search(r"自由能|free energy", goal):
        return _GoalClassification("che_free_energy", "computational hydrogen electrode",
                                   {"system_class": "electrochemistry"}, ["free_energy_diagram"])
    rules = (
        (
            "md_trajectory_analysis",
            "molecular_dynamics_trajectory",
            (
                "trajectory analysis",
                "rdf",
                "msd",
                "radial distribution",
                "mean square displacement",
                "mean squared displacement",
                "轨迹分析",
                "径向分布",
                "均方位移",
            ),
            ("trajectory_statistics", "radial_distribution", "coordination_number"),
        ),
        (
            "charged_defect",
            "charged_defect",
            (
                "charged defect",
                "charged defects",
                "charged vacancy",
                "带电缺陷",
                "带电空位",
                "缺陷电荷态",
            ),
            ("charged_defect_formation_energy", "charge_state_stability"),
        ),
        (
            "transition_state_irc",
            "molecular_or_reaction",
            ("transition state", "transition-state", "irc", "过渡态", "内禀反应坐标"),
            ("transition_state", "reaction_path", "imaginary_frequency"),
        ),
        (
            "electronic_structure",
            "periodic_solid",
            (
                "dos",
                "pdos",
                "density of states",
                "band structure",
                "electronic structure",
                "能带",
                "态密度",
                "电子结构",
            ),
            ("density_of_states", "projected_density_of_states", "band_structure"),
        ),
        (
            "phonon",
            "periodic_solid",
            ("phonon", "phonons", "声子"),
            ("phonon_frequencies", "phonon_dispersion", "imaginary_modes"),
        ),
        (
            "elastic",
            "periodic_solid",
            (
                "elastic",
                "elasticity",
                "bulk modulus",
                "shear modulus",
                "弹性",
                "杨氏模量",
                "体积模量",
                "剪切模量",
            ),
            ("elastic_tensor", "bulk_modulus", "shear_modulus"),
        ),
        (
            "aimd",
            "finite_temperature_system",
            (
                "aimd",
                "ab initio molecular dynamics",
                "first-principles molecular dynamics",
                "从头算分子动力学",
                "第一性原理分子动力学",
            ),
            ("finite_temperature_stability", "trajectory_observables"),
        ),
        (
            "spectroscopy",
            "molecular_or_periodic_system",
            ("raman", "infrared", "ir spectrum", "红外", "拉曼"),
            ("infrared_spectrum", "raman_activity", "mode_assignment"),
        ),
        (
            "surface_coverage",
            "surface",
            ("surface coverage", "adsorbate coverage", "coverage-dependent", "coverage and selectivity",
             "覆盖度", "表面覆盖"),
            ("coverage_dependent_energy", "site_occupancy"),
        ),
        (
            "solvent_interface",
            "solvated_or_interface",
            (
                "solvent",
                "solvation",
                "electrolyte interface",
                "solid-liquid interface",
                "溶剂",
                "固液界面",
                "电解液界面",
            ),
            ("solvation_effect", "interface_structure", "environment_dependent_energy"),
        ),
        (
            "surface_adsorption",
            "surface",
            ("adsorption", "adsorb", "adsorbate", "吸附"),
            ("adsorption_energy", "adsorption_sites"),
        ),
        (
            "reaction_mechanism",
            "molecular_or_reaction",
            (
                "reaction mechanism", "reaction pathway", "reaction pathways",
                "radical coupling", "cross-coupling mechanism", "反应机理", "反应机制",
                "反应路径", "反应历程", "自由基偶联", "脱卤到偶联",
            ),
            ("reaction_path", "competing_pathways", "activation_barriers"),
        ),
        (
            "diffusion",
            "solid_state",
            ("diffusion", "migration barrier", "neb", "扩散", "迁移势垒"),
            ("diffusion_barrier",),
        ),
        (
            "defect_stability",
            "defect",
            ("defect", "defects", "vacancy", "vacancies", "缺陷", "空位"),
            ("defect_formation_energy",),
        ),
        (
            "single_point_energy",
            "molecular_system",
            (
                "single-point energy",
                "single point energy",
                "single-point",
                "single point",
                "sp energy",
                "单点能",
                "静态单点",
                "orca 单点",
                "orca单点",
                "单点计算",
                "单点能量",
            ),
            ("electronic_energy",),
        ),
        (
            "thermochemistry",
            "molecular_or_reaction",
            (
                "thermochemistry",
                "reaction energy",
                "formation energy",
                "free energy",
                "热化学",
                "反应能",
                "自由能",
            ),
            ("reaction_energy",),
        ),
        (
            "ml_screening",
            "dataset_or_candidate_set",
            (
                "ml",
                "machine learning",
                "screen",
                "screening",
                "surrogate",
                "机器学习",
                "筛选",
                "代理模型",
            ),
            ("candidate_ranking",),
        ),
        (
            "molecular_dynamics",
            "finite_temperature_system",
            ("molecular dynamics", "gromacs", "openmm", "lammps", "分子动力学"),
            ("finite_temperature_stability", "trajectory_observables"),
        ),
    )
    matches: list[tuple[str, str, tuple[str, ...]]] = [
        (kind, system_class, properties)
        for kind, system_class, terms, properties in rules
        if any(_goal_has_term(goal, term) for term in terms)
    ]
    if (
        _md_energy_analysis_requested(goal)
        and not _new_md_run_requested(goal)
        and not any(kind == "md_trajectory_analysis" for kind, _, _ in matches)
    ):
        matches.insert(
            0,
            (
                "md_trajectory_analysis",
                "molecular_dynamics_output",
                ("energy_time_series", "sampling_diagnostics"),
            ),
        )
    requested_md_analyses = [
        name
        for name, terms in (
            ("rdf", ("rdf", "radial distribution", "径向分布")),
            ("msd", ("msd", "mean square displacement", "mean squared displacement", "均方位移")),
        )
        if any(_goal_has_term(goal, term) for term in terms)
    ] + (["energy"] if _md_energy_analysis_requested(goal) else [])
    md_properties = {
        "rdf": ("radial_distribution",),
        "msd": ("mean_squared_displacement",),
        "energy": ("energy_time_series", "sampling_diagnostics"),
    }
    if requested_md_analyses:
        matches = [
            (
                kind,
                system_class,
                tuple(
                    prop
                    for observable in requested_md_analyses
                    for prop in md_properties[observable]
                ),
            )
            if kind == "md_trajectory_analysis"
            else (kind, system_class, properties)
            for kind, system_class, properties in matches
        ]
    output_engines, output_analyses = _quantum_output_request(goal)
    existing_quantum_output = bool(
        output_engines is not None and not _new_quantum_run_requested(goal)
    )
    if existing_quantum_output:
        matches.insert(
            0,
            ("quantum_output_analysis", "existing_quantum_output", ("calculation_output",)),
        )
    kinds = {item[0] for item in matches}
    # Keep the more specific route; do not infer an unrelated extra calculation.
    suppressed: set[str] = set()
    if (existing_quantum_output and {"gaussian", "orca"}.intersection(output_engines or [])
            and re.search(r"自由能|free energy|gibbs|热化学|thermochemistry", goal)):
        suppressed.add("thermochemistry")
    if (
        existing_quantum_output
        and "dos" in output_analyses
        and not any(
            _goal_has_term(goal, term)
            for term in ("band", "bands", "electronic structure", "能带", "电子结构")
        )
    ):
        suppressed.add("electronic_structure")
    if "charged_defect" in kinds:
        suppressed.update({"defect_stability", "thermochemistry"})
    if "defect_stability" in kinds:
        suppressed.add("thermochemistry")
    if "thermochemistry" in kinds or "quantum_output_analysis" in kinds:
        suppressed.add("single_point_energy")
    if "surface_coverage" in kinds:
        suppressed.add("surface_adsorption")
    if "aimd" in kinds:
        suppressed.add("molecular_dynamics")
    elif "md_trajectory_analysis" in kinds:
        if "molecular_dynamics" in kinds and _new_md_run_requested(goal):
            suppressed.add("md_trajectory_analysis")
        else:
            suppressed.add("molecular_dynamics")
    matches = [item for item in matches if item[0] not in suppressed]
    if not matches:
        return _GoalClassification(
            research_task_kind="ambiguous",
            normalized_question="ambiguous question: clarification required before route planning",
            target_system={"system_class": "unknown"},
            target_properties=[],
        )
    primary_kind, system_class, _ = matches[0]
    properties = list(dict.fromkeys(prop for _, _, props in matches for prop in props))
    return _GoalClassification(
        research_task_kind=primary_kind,
        normalized_question=f"{primary_kind} question: " + ", ".join(properties),
        target_system={
            "system_class": system_class,
            "requested_task_kinds": [kind for kind, _, _ in matches],
            "requested_md_analysis_kinds": requested_md_analyses,
            **(
                {
                    "requested_quantum_output_engines": output_engines,
                    "requested_quantum_output_analyses": output_analyses,
                }
                if existing_quantum_output
                else {}
            ),
        },
        target_properties=properties,
    )


def _quantum_output_request(goal: str) -> tuple[list[str] | None, list[str]]:
    """Recognize output inspection, without interpreting a path or choosing physics."""
    engines = [
        engine
        for engine, terms in (
            ("vasp", ("vasp", "outcar", "oszicar", "vasprun.xml", "doscar")),
            ("gaussian", ("gaussian",)),
            ("orca", ("orca",)),
        )
        if any(_goal_has_term(goal, term) for term in terms)
    ]
    context = bool(engines) or any(
        _goal_has_term(goal, term)
        for term in ("quantum chemistry", "quantum calculation", "量化计算", "量子化学")
    )
    analysis = bool(re.search(
        r"(?:输出|日志|结果)(?:文件)?中?\s*(?:取|读出|获取)|"
        r"\b(?:get|retrieve|report)\b.{0,60}\bfrom\b", goal,
    )) or any(
        _goal_has_term(goal, term)
        for term in (
            "analyze",
            "analyse",
            "analysis",
            "plot",
            "inspect",
            "check",
            "分析",
            "解析",
            "查看",
            "检查",
            "绘制",
            "展示",
            "看看",
            "看一下",
            "读取",
            "提取",
            "抽取",
            "extract",
            "read",
            "绘图",
        )
    )
    output = any(
        _goal_has_term(goal, term)
        for term in (
            "output",
            "outputs",
            "log",
            "logs",
            "results",
            "result",
            "outcar",
            "oszicar",
            "vasprun.xml",
            "doscar",
            "输出",
            "日志",
            "结果",
        )
    )
    observables = [
        name
        for name, terms in (
            ("dos", ("dos", "pdos", "doscar", "density of states", "态密度")),
            ("convergence", ("convergence", "收敛")),
        )
        if any(_goal_has_term(goal, term) for term in terms)
    ]
    return (engines if context and analysis and (output or observables) else None), observables


def _new_quantum_run_requested(goal: str) -> bool:
    # A request to inspect output "without running again" remains postprocessing.
    positive = re.sub(
        r"\bwithout\s+(?:recalculating|running|submitting)\b[^,.;]*|"
        r"\b(?:do not|don't|no need to)\s+(?:recalculate|calculate|run|submit)\b[^,.;]*|"
        r"(?:不需要|不必|不要|无需|不再|不)\s*(?:重新|再次)?(?:计算|运行|提交)[^,\uff0c。;\uff1b]*",
        "",
        _EXCLUDED_RUN.sub(" ", goal),
    )
    return bool(
        re.search(
            r"\b(?:calculate|recalculate|optimize|optimise|submit)\b|"
            r"\b(?:run|start|launch)\s+(?:(?:a|new)\s+)*(?:vasp|gaussian|orca|calculation)\b|"
            r"(?:重新|再次|新建)\s*(?:进行)?\s*(?:计算|优化)|"
            r"(?:运行|提交|启动|执行)\s*(?:新的?|一次)?\s*(?:vasp|gaussian|orca|计算)|"
            r"计算[^\uff0c。;\uff1b]*(?:并|然后)(?:分析|查看|绘制)",
            positive,
        )
    )


def _md_energy_analysis_requested(goal: str) -> bool:
    """Recognize output analysis without consuming an explicit new MD run."""
    edr = re.search(r"\.edr(?![a-z0-9_])", goal) is not None
    md_context = edr or any(
        _goal_has_term(goal, term) for term in ("gromacs", "molecular dynamics", "分子动力学")
    )
    energy = edr or any(
        _goal_has_term(goal, term) for term in ("energy", "potential", "能量", "势能")
    )
    analysis = any(
        _goal_has_term(goal, term)
        for term in ("analyze", "analyse", "analysis", "plot", "分析", "解析", "绘制")
    )
    return bool(md_context and energy and analysis)


def _new_md_run_requested(goal: str) -> bool:
    return (
        re.search(
            r"\bsimulate\b|\b(?:run|start|launch)\s+(?:(?:a|new|classical)\s+)*"
            r"(?:simulation|molecular dynamics|gromacs(?!\s+(?:energy|analysis)\b))\b|"
            r"(?:运行|启动|开展|进行|执行)\s*(?:新的?|一次|经典)?\s*"
            r"(?:分子动力学|模拟|gromacs(?!\s*(?:能量分析|势能分析|energy|analysis)))",
            _EXCLUDED_RUN.sub(" ", goal),
        )
        is not None
    )


def _goal_has_term(goal: str, term: str) -> bool:
    if term.isascii():
        return re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", goal) is not None
    return term in goal


def _ambiguity_flags(classification: _GoalClassification) -> list[str]:
    if classification.research_task_kind != "ambiguous":
        return []
    if "requested_stages" in classification.target_system:
        return ["vasp_workflow_stage_conflict"]
    return [
        "target_system_missing",
        "target_property_missing",
        "research_task_kind_unclear",
    ]
