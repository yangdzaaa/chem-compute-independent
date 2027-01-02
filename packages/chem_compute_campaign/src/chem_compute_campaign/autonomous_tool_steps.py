"""Construct existing project-tool steps from explicitly supplied scope."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from chem_compute_campaign.autonomous_analysis_scope import (
    _MD_ANALYSIS_FIELDS,
    _MD_MSD_FIELDS,
    _MD_RDF_FIELDS,
    _QUANTUM_OUTPUT_FIELDS,
    _md_existing_analysis_needs_information,
    _md_input_locations,
    _quantum_material_scopes,
    _quantum_stage_arguments,
)
from chem_compute_campaign.autonomous_models import AutonomousResearchRequest, AutonomousToolStep
from chem_compute_campaign.autonomous_values import _scope_string, _unique_strings
from chem_compute_campaign.research_goal_classification import (
    _che_step_goal,
    _positive_goal,
    preview_only,
)

_PROJECT_OPERATIONS = {
    "scheduler_status", "project_status", "project_recovery", "input_check",
    "vasp_relax_static_frequency", "che_free_energy", "ml_dft_screening", "site_stability",
}


def _vasp_chain(
    request: AutonomousResearchRequest, root: str, task: str | None, engine: str | None,
) -> tuple[list[AutonomousToolStep], list[str]]:
    """Bind a confirmed relaxation to the existing project worker, never resubmit it."""
    scope = request.available_resources
    if engine not in {None, "vasp"} or scope.get("backend", "remote") != "remote":
        return [], ["vasp_remote_workflow_required"]
    if _resolve_materials(request):
        return [], ["workflow_requires_confirmed_initial_job"]
    workflow = _scope_string(scope, "workflow_id")
    seconds = scope.get("max_seconds")
    poll = scope.get("poll_seconds", 60)
    start = scope.get("start_on_create", False)
    stages = scope.get("stages")
    missing = []
    if not workflow:
        missing.append("workflow_id_required")
    if type(seconds) is not int or not 1 <= seconds <= 604800 or type(poll) is not int or not 1 <= poll <= 3600:
        missing.append("bounded_workflow_limits_required")
    if type(start) is not bool:
        missing.append("workflow_start_flag_invalid")
    if not isinstance(stages, list) or len(stages) != 3 or not all(isinstance(s, dict) for s in stages):
        return [], [*missing, "vasp_workflow_stages_required"]
    if [s.get("stage") for s in stages] != ["relax", "static", "frequency"]:
        missing.append("workflow_stage_order_invalid")
    ids = [_scope_string(s, "task_id") for s in stages]
    paths = [_scope_string(s, "remote_workdir") for s in stages]
    if None in ids or len(set(ids)) != 3 or None in paths or len(set(paths)) != 3:
        missing.append("distinct_workflow_tasks_and_paths_required")
    if (task and task != ids[0]) or scope.get("remote_workdir", paths[0]) != paths[0]:
        missing.append("workflow_initial_task_conflict")
    if not all(isinstance(s.get("stage_incar_overrides"), dict) and s["stage_incar_overrides"] for s in stages[1:]):
        missing.append("explicit_stage_incar_parameters_required")
    if missing:
        return [], missing
    if preview_only(request.research_question):
        start = False
    context = {"project_root": root, "workflow_id": workflow}
    branch = {"engine": "vasp", "stages": deepcopy(stages)}
    if target := _scope_string(scope, "target", "cluster"):
        branch["target"] = target
    if remote_root := _scope_string(scope, "remote_root"):
        branch["remote_root"] = remote_root
    create = AutonomousToolStep(
        step_id="continue_vasp_chain", stage_kind="workflow_create",
        tool_name="chem_compute_project_workflow",
        arguments={**context, "action": "create", "branches": [branch],
                   "max_seconds": seconds, "poll_seconds": poll,
                   "start_on_create": start, "execute": request.execute_requested},
    )
    if not start:
        return [create], []
    return [create, AutonomousToolStep(
        step_id="observe_vasp_chain", stage_kind="monitor", depends_on=[create.step_id],
        tool_name="chem_compute_project_workflow", arguments={**context, "action": "status"},
        poll_after_seconds=poll,
    )], []


def _wants_selectivity(request: AutonomousResearchRequest, task_kind: str) -> bool:
    return task_kind == "surface_coverage" and bool(
        re.search(r"选择性|\bselectivity\b", _positive_goal(request.research_question))
    )


def _cantera_window_step(request: AutonomousResearchRequest) -> AutonomousToolStep | None:
    """Bind a temperature/amount question only to a supplied pair of pinned project histories."""
    scope = request.available_resources
    task = scope.get("kinetic_task")
    if not isinstance(task, dict) or task.get("task_family") != "microkinetics":
        return None
    data = task.get("handoff")
    if not isinstance(data, dict) or set(data) != {"cantera_history_window"}:
        return None
    from hashlib import sha256

    from .cantera_archive import ArchiveReference
    from .cantera_rate_plot import CanteraHistoryWindow
    from .task_evidence import source_issue

    root = _scope_string(scope, "project_root")
    if (not root or source_issue(task) or task.get("warnings")
            or any(scope.get(k, task["task_id"]) != task["task_id"] for k in ("task_id", "logical_task_id"))):
        return None
    try:
        window = CanteraHistoryWindow.model_validate(data["cantera_history_window"])
        files = [ArchiveReference.model_validate(ref).archive
                 for ref in (window.prediction, window.compare_prediction)]
    except (TypeError, ValueError):
        return None
    project = sha256(root.encode()).hexdigest()
    pair = set(window.product_pair or [])
    if (len(pair) != 2 or not pair <= set(window.species) or window.start_s >= window.end_s
            or any(not f.sha256 or f.project_root_sha256 != project for f in files)
            or files[0].path == files[1].path or files[0].sha256 == files[1].sha256):
        return None
    goal = request.research_question.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    if (not re.search(r"温度|升温|降温", goal) or not re.search(r"比较|对比|哪个|哪种|选|变化|提高", goal)
            or not re.search(r"单位面积|累计净量|累计产量|净生成量", goal)
            or not re.search(r"比例|占比|份额|分配|瞬时", goal)
            or re.search(r"出口|收率|稳态|转化|提交|运行|模拟|求解|重算|重新|不要|禁止|不用|别用|不读|不比|不使用|忽略|排除|不看|另算|改用|改为|换成", goal)):
        return None
    # Do not drop conflicting formulae, charges or numeric condition overrides.
    tokens = set(re.findall(r"[A-Za-z0-9_⁺⁻]+(?:[+\u2212-])?", re.sub(r"(?i)\bCantera\b", "", goal)))
    if not tokens or not tokens <= pair:
        return None
    return AutonomousToolStep(
        step_id="cantera_window_comparison", stage_kind="analyze",
        tool_name="chem_compute_campaign_plan_followups", arguments={"task": deepcopy(task)},
    )


def _selectivity_step(request: AutonomousResearchRequest) -> AutonomousToolStep | None:
    """Use only a supplied, reviewed open network. Never manufacture a passing task."""
    from chem_compute_campaign.kinetic_sweep import SweepNetwork

    scope = request.available_resources
    task = scope.get("kinetic_task")
    if not isinstance(task, dict) or task.get("task_family") != "microkinetics":
        return None
    task_id = _scope_string(task, "task_id")
    if not task_id or any(scope.get(k, task_id) != task_id for k in ("task_id", "logical_task_id")):
        return None
    gate = task.get("gate", {})
    if not isinstance(gate, dict) or gate.get("warnings"):
        return None
    if gate.get("status", task.get("gate_status")) != "PASS" or task.get("gate_status", "PASS") != "PASS":
        return None
    data = task.get("handoff")
    if not isinstance(data, dict) or data.get("model") != "open" or "periodic_state" in data:
        return None
    try:
        network = SweepNetwork.model_validate(data)
    except (ValueError, TypeError):
        return None
    grid = network.condition_sweep
    review = network.steady_review
    if (not grid.potentials_v or not grid.ph_values or network.che is None
            or review is None or len(set(review.products)) < 2):
        return None
    return AutonomousToolStep(
        step_id="coverage_selectivity", stage_kind="analyze",
        tool_name="chem_compute_campaign_plan_followups", arguments={"task": deepcopy(task)},
    )


def _prescreen_step(request: AutonomousResearchRequest) -> tuple[list[AutonomousToolStep], list[str]]:
    """Only the locally executable part of an ML-to-DFT request is automatic."""
    from chem_compute_vasp.modeling import StructureScreeningRequest

    raw = request.available_resources.get("screening")
    if not isinstance(raw, dict) or type(raw.get("top_k")) is not int:
        return [], ["screening_request_required"]
    try:
        screen = StructureScreeningRequest.model_validate(raw)
    except (TypeError, ValueError):
        return [], ["screening_request_required"]
    model = screen.local_mlip
    goal = _positive_goal(request.research_question)
    if (screen.mode != "execute_local" or model is None or model.optimizer_id == "none"
            or any(name in goal and name != model.model_id for name in ("mace", "sevennet", "chgnet"))):
        return [], ["screening_request_required"]
    entries = screen.manifest.candidates
    counts = re.findall(r"(\d+)\s*个?\s*(?:构型|结构|candidates?|structures?)", goal)
    selected = re.findall(r"(?:挑选?|选出|筛出|前|top[- ]?|select)\s*(\d+)", goal)
    if ((counts and int(counts[0]) != len(entries))
            or any(int(value) != screen.top_k for value in selected)
            or len({tuple(sorted(item.structure.species)) for item in entries}) != 1
            or any(not all(item.structure.pbc) for item in entries)
            or _resolve_materials(request)):
        return [], ["screening_scope_conflict"]
    return [AutonomousToolStep(
        step_id="ml_dft_prescreen", tool_name="chem_compute_project_structure_screen",
        stage_kind="screen", arguments=deepcopy(raw),
    )], []


def _site_chemistry_matches(question: str, config: dict[str, Any]) -> bool:
    """Resolve explicit metals and the support with the energy tool's composition rules."""
    from chem_compute_campaign.free_energy_checks import support_ratio
    from chem_compute_campaign.free_energy_profile import SiteComparison

    text = question.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    element = r"[A-Z][a-z]?(?:[0-9]+(?:\.[0-9]+)?)?"
    names = re.finditer(rf"(?<![A-Za-z0-9])(?:{element}|\((?:{element})+\)[0-9]+)+(?![A-Za-z0-9])", text)
    try:
        series = SiteComparison.model_validate(config)
        support = support_ratio(series.support_formula)
        for match in names:
            token = match.group()
            if token in {"VASP", "DFT"} or token in series.monomers:
                continue
            if support_ratio(token) != support:
                return False
    except ValueError:
        return False
    return True


def _che_path_goal(text: str) -> bool:
    """Only thermodynamic path comparisons, never a request to compute kinetics."""
    goal = _positive_goal(text)
    if re.search(r"(?:不用|不采用|不使用|不要|without)\s*che|非电化学|恒电位|静电位|"
                 r"势垒|过渡态|快慢|更快|速率|动力学|选择性|\b(?:neb|rates?|kinetics|barriers?)\b", goal):
        return False
    return bool(re.search(r"限制电位|limiting potential", goal) or (
        re.search(r"反应路径|竞争路径|反应分支|竞争分支", goal)
        and re.search(r"电位(?!能)|(?<![a-z])(?:rhe|she)(?![a-z])", goal)
        and re.search(r"有利|热力学|自由能|δg", goal)
    ))


def _che_step_gap_goal(text: str) -> bool:
    """A potential-dependent step evidence review, not a kinetic calculation."""
    goal = _positive_goal(text)
    return bool(
        re.search(r"电位(?!能)|(?<![a-z])(?:she|rhe)(?![a-z])", goal)
        and re.search(r"哪(?:一|些|几)?步|步骤|基元反应", goal)
        and re.search(r"(?:缺|补|还需).{0,10}(?:动力学|势垒|过渡态|活化自由能)(?:的)?(?:证据|数据|依据)", goal)
        and not re.search(r"(?:不用|不采用|不使用|不要|without)\s*che|非电化学|气相反应|恒电位|静电位|"
                          r"速率|更快|快慢|控速|选择性|提交|补算|重算|运行|\b(?:neb|rates?|kinetics)\b", goal)
    )


def _che_route_speed_review(request: AutonomousResearchRequest) -> bool:
    """Only a bare comparison bound to multiple supplied CHE routes, never a rate calculation."""
    scope = request.available_resources
    energy = scope.get("free_energy")
    profile = energy.get("che_profile") if isinstance(energy, dict) else None
    paths = profile.get("pathways") if isinstance(profile, dict) else None
    return (isinstance(paths, list) and len(paths) >= 2 and "kinetic_task" not in scope
            and bool(re.fullmatch(
                r"(?:这?两条(?:反应)?(?:路径|分支|反应)[,\uff0c]?)?(?:究竟|到底)?"
                r"哪一?条(?:反应)?(?:路径|分支)?(?:的)?(?:反应)?(?:速率)?(?:更|最|比较)快[\uff1f?。]?",
                re.sub(r"\s+", "", request.research_question),
            )))


def _archived_h_adsorption(request: AutonomousResearchRequest) -> bool:
    """Bind an existing hydrogen adsorption table, not a new surface calculation."""
    data = request.available_resources.get("free_energy")
    if not isinstance(data, dict) or not isinstance(data.get("che_profile"), dict):
        return False
    states = data.get("states")
    if not isinstance(states, list) or not any(
        isinstance(s, dict) and s.get("net_formula") == "H" and s.get("vasp_static") for s in states
    ):
        return False
    goal = request.research_question.casefold()
    return bool(
        re.search(r"已有|现有|旧(?:档|输出|数据|结果)|归档|保存的", goal)
        and re.search(r"吸氢|氢吸附|吸附氢|δg[_ ]?h", goal)
        and re.search(r"电位(?!能)|(?<![a-z])(?:rhe|she)(?![a-z])", goal)
        and re.search(r"自由能|δg[_ ]?h", goal)
        and not re.search(r"建模|搭建|构建|建一?个|搭模型|生成|新建|优化|弛豫|[重补再]算|重新|再计算|计算频率|跑|提交|运行|"
                          r"恒电位|静电位|势垒|过渡态|速率|动力学|更快|选择性|(?:不要|不用|不使用|不采用)\s*che", goal)
    )


def _che_step_missing(request: AutonomousResearchRequest) -> list[str]:
    """Clarify a requested reaction, never infer a step from the order of plotted states."""
    if not (_che_route_speed_review(request) or _archived_h_adsorption(request)) and not any(
        check(request.research_question) for check in (_che_step_goal, _che_path_goal, _che_step_gap_goal)
    ):
        return []

    def mapping(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    data = mapping(request.available_resources.get("free_energy"))
    profile = mapping(data.get("che_profile"))
    missing = []
    if not profile.get("pathways"):
        missing.append("che_profile.pathways 的反应方向与各态有符号计量(能级相邻不代表配平)")
    conditions = profile.get("conditions")
    if not isinstance(conditions, list) or not conditions or any(
        any(mapping(point).get(k) is None for k in ("potential_v", "scale", "ph"))
        for point in [profile.get("reference"), *conditions]
    ) or not profile.get("reference_ref"):
        missing.append("共同基准 reference_ref、reference 和目标 conditions 的电位、SHE/RHE 标尺与 pH")
    if not profile.get("counts"):
        missing.append("各态累计质子和电子消耗数 counts")
    coefficients = mapping(data.get("reference_stoichiometry"))
    if not coefficients:
        missing.append("氢库或其他物质参照来源及有符号计量 reference_stoichiometry")
    states = data.get("states")
    if not isinstance(states, list) or not states:
        missing.append("同方法同温度的各态静态能、振动与参照校正及来源(缺失不等于零)")
        return missing
    # Preserve independent partial paths: their state-level diagnostics belong to the reader.
    paths = profile.get("pathways")
    participants = set()
    if isinstance(paths, list) and paths:
        steps = mapping(paths[0]).get("steps")
        if len(paths) > 1 or not isinstance(steps, list) or len(steps) != 1:
            return missing
        participants.update(mapping(mapping(steps[0]).get("stoichiometry")))
    references = mapping(mapping(data.get("vasp_sources")).get("references"))
    for state in states:
        row = mapping(state)
        name = row.get("state_id")
        if not isinstance(name, str) or (participants and name not in participants):
            continue
        refs = mapping(coefficients.get(name))
        if coefficients and not refs:
            missing.append(name + " 的参考计量 reference_stoichiometry")
        elif refs and row.get("net_formula"):
            from .free_energy_checks import check_elements

            try:
                check_elements(name, row["net_formula"], row.get("reference_formulas", {}), refs)
            except (ValueError, ArithmeticError) as exc:
                # A non-formula alias can be supplied by a checked thermal archive.
                if str(exc).startswith("target_atom_balance_mismatch:"):
                    missing.append(name + " 元素不平衡: 核对氢库或其他参照及有符号计量")
        archive = "vasp_static" in row
        if archive and refs.keys() - references.keys():
            missing.append(name + " 缺少参照档案 " + ", ".join(sorted(refs.keys() - references.keys())))
        if row.get("delta_frequency_ev") is None and not row.get("vasp_adsorbate_harmonics"):
            missing.append(name + " 振动校正 delta_frequency_ev 或频率档案")
        if row.get("delta_reference_ev") is None and not (
            archive and refs and all(mapping(references.get(key)).get("thermal_correction") for key in refs)
        ):
            missing.append(name + " 参照校正 delta_reference_ev 或完整的参照热校正")
    return missing


def _project_operation(
    request: AutonomousResearchRequest, task_kind: str, *, engine: str | None, plan_id: str
) -> tuple[list[AutonomousToolStep], list[str]]:
    """Reuse recorded tasks for observation. Input checks and recovery are previews."""
    scope = request.available_resources
    root = _scope_string(scope, "project_root", "workspace_root")
    if not root:
        return [], ["project_root_required"]
    task = _scope_string(scope, "task_id", "logical_task_id")
    if task_kind == "ml_dft_screening":
        return _prescreen_step(request)
    if _wants_selectivity(request, task_kind):
        step = _selectivity_step(request)
        return ([step], []) if step else ([], ["kinetic_task_required"])
    if task_kind == "vasp_relax_static_frequency":
        return _vasp_chain(request, root, task, engine)
    if task_kind in {"che_free_energy", "site_stability"}:
        inputs = scope.get("free_energy")
        key = "che_profile" if task_kind == "che_free_energy" else "site_comparison"
        if not isinstance(inputs, dict) or not isinstance(inputs.get(key), dict):
            return [], [key + "_required"]
        required = {"method_profile", "temperature_k", "states", "reference_stoichiometry", key}
        if key == "che_profile":
            if _che_step_missing(request):
                return [], ["che_energy_inputs_required"]
            if "vasp_sources" in inputs:
                if inputs.get("project_root", root) != root:
                    return [], ["che_energy_inputs_required"]
                inputs = dict(inputs, project_root=root)
                required.update({"project_root", "vasp_sources"})
        if set(inputs) != required:
            return [], ["che_energy_inputs_required" if key == "che_profile" else "site_comparison_required"]
        if key == "site_comparison" and not _site_chemistry_matches(request.research_question, inputs[key]):
            return [], ["site_comparison_required"]
        return [AutonomousToolStep(
            step_id=key, tool_name="chem_compute_project_free_energy",
            arguments=deepcopy(inputs), stage_kind="analyze",
        )], []
    args: dict[str, Any] = {"project_root": root, "execute": False}
    if task:
        args["task_id"] = task
    if task_kind == "input_check":
        if not engine:
            return [], ["input_engine_required"]
        if engine not in {"vasp", "gaussian", "orca"}:
            return [], ["input_engine_unsupported"]
        names = _resolve_materials(request)
        if len(names) > 1:
            return [], ["single_input_selection_required"]
        for key in ("backend", "target", "remote_root", "remote_workdir", "resources",
                    "task_family", "source_directory", "local_bundle_dir", "input_bundle_arguments"):
            if scope.get(key) is not None:
                args[key] = deepcopy(scope[key])
        if names:
            args["input_path"] = names[0]
        elif not any(args.get(key) for key in ("source_directory", "local_bundle_dir", "input_bundle_arguments")):
            return [], ["input_path_required"]
        args.update(engine=engine, task_id=task or "check-" + plan_id.rsplit(".", 1)[-1][:12])
        if engine == "vasp" and re.search(r"静态|单点|single[- ]point|static", request.research_question, re.I):
            args.setdefault("task_family", "static")
        operation = "prepare"
    elif task_kind == "project_recovery":
        if not task:
            return [], ["source_task_id_required"]
        if not scope.get("new_task_id"):
            return [], ["new_task_id_required"]
        for key in ("new_task_id", "new_remote_workdir", "recovery_mode", "incar_overrides",
                    "parameter_reasons", "electronic_restart_mode"):
            if scope.get(key) is not None:
                args[key] = deepcopy(scope[key])
        if "contcar" in request.research_question.casefold():
            if args.get("recovery_mode", "final_geometry") != "final_geometry":
                return [], ["requested_recovery_mode_conflict"]
            args.setdefault("recovery_mode", "final_geometry")
            count = re.search(r"续算\s*([1-9][0-9]*)\s*步", request.research_question)
            if count:
                nsw = int(count[1])
                overrides = args.setdefault("incar_overrides", {})
                if not isinstance(overrides, dict) or overrides.get("NSW", nsw) != nsw:
                    return [], ["requested_recovery_steps_conflict"]
                overrides["NSW"] = nsw
                args.setdefault("parameter_reasons", {}).setdefault("NSW", count[0])
        if not args.get("recovery_mode"):
            return [], ["recovery_mode_required"]
        operation = "recover"
    else:
        if not task and task_kind == "project_status" and not scope.get("task_ids"):
            return [], ["task_id_required"]
        if scope.get("task_ids"):
            args["task_ids"] = scope["task_ids"]
        elif not task:
            args["status_scope"] = "project"
        if engine or not task:
            args["engine"] = engine or "all"
        args.update(execute=request.execute_requested, include_progress=task_kind == "project_status")
        if target := _scope_string(scope, "target", "cluster"):
            args["target"] = target
        operation = "status"
    return [AutonomousToolStep(step_id=task_kind, stage_kind=task_kind, arguments=args,
                               tool_name="chem_compute_project_" + operation)], []


def _requested_engine(request: AutonomousResearchRequest) -> tuple[str | None, list[str]]:
    """A caller-supplied engine cannot silently override a different named engine."""
    goal = _positive_goal(request.research_question)
    named = set(re.findall(r"(?<![a-z0-9_])(vasp|gaussian|orca)(?![a-z0-9_])", goal))
    declared = _scope_string(request.available_resources, "engine")
    if declared:
        named.add(declared.casefold())
    if len(named) > 1:
        return None, ["requested_engine_conflict"]
    return next(iter(named), None), []


def _explicit_step_conflict(
    request: AutonomousResearchRequest, task_kind: str, engine: str | None
) -> str | None:
    """Check the concrete tool and arguments, independently of the caller's stage labels."""
    read_tools = {"chem_compute_project_status", "chem_compute_project_tasks"}
    analysis_tools = read_tools | {
        "chem_compute_project_collect", "chem_compute_project_analyze", "chem_compute_project_vasp_assess",
    }
    for step in request.steps:
        name = step.tool_name
        if _wants_selectivity(request, task_kind) or task_kind in {"ml_dft_screening", "site_stability"}:
            return "requested_operation_conflict"
        if task_kind == "che_free_energy" and (
            name != "chem_compute_project_free_energy" or not step.arguments.get("che_profile")
        ):
            return "requested_operation_conflict"
        if task_kind in {"scheduler_status", "project_status"} and name not in read_tools:
            return "requested_operation_conflict"
        if task_kind in {"quantum_output_analysis", "md_trajectory_analysis"} and name not in analysis_tools:
            return "requested_operation_conflict"
        if task_kind == "input_check" and name not in read_tools and (
            name != "chem_compute_project_prepare" or step.arguments.get("execute") is not False
        ):
            return "requested_operation_conflict"
        selected = _scope_string(step.arguments, "engine")
        if engine in {"orca", "vasp", "gaussian"} and selected and selected.casefold() != engine:
            return "requested_engine_conflict"
    return None


_EXECUTABLE_TASK_FAMILIES = frozenset(
    {
        "surface_adsorption",
        "diffusion",
        "thermochemistry",
        "single_point_energy",
        "defect_stability",
        "ml_screening",
        "molecular_dynamics",
        "md_trajectory_analysis",
        "quantum_output_analysis",
    }
)


def _default_tool_steps(
    request: AutonomousResearchRequest,
    *,
    research_task_kind: str,
    plan_id: str,
    materials: Sequence[str] | None = None,
    calculation_engine: str | None = None,
) -> list[AutonomousToolStep]:
    """Build a conservative project-tool chain when Codex did not spell it out.

    The generated chain uses the existing project facade for preparation, submission,
    observation, collection, and analysis. It supplies only caller-declared scope and
    identifiers; engine methods and resource parameters remain the responsibility of
    the existing project facade. A running job is represented as a resumable wait,
    never as permission to enter collection or analysis early.
    """

    if research_task_kind == "ambiguous" or research_task_kind not in _EXECUTABLE_TASK_FAMILIES:
        return []
    scope = request.available_resources
    base_task_id = _scope_string(scope, "task_id", "logical_task_id") or (
        "research-" + plan_id.rsplit(".", 1)[-1][:12]
    )
    project_root = _scope_string(scope, "project_root", "workspace_root")
    arguments: dict[str, Any]
    if research_task_kind == "quantum_output_analysis":
        return _quantum_output_analysis_steps(
            request, base_task_id=base_task_id, project_root=project_root, plan_id=plan_id
        )
    if research_task_kind == "md_trajectory_analysis":
        return _md_trajectory_analysis_steps(
            request, base_task_id=base_task_id, project_root=project_root, plan_id=plan_id
        )
    engine = calculation_engine or {
        "surface_adsorption": "vasp",
        "diffusion": "vasp",
        "thermochemistry": "gaussian",
        "single_point_energy": "gaussian",
        "defect_stability": "vasp",
        "ml_screening": "ml",
        "molecular_dynamics": "md",
    }[research_task_kind]
    target = _scope_string(scope, "target", "cluster")
    backend = _scope_string(scope, "backend")
    steps: list[AutonomousToolStep] = []
    materials = [
        material.strip() for material in (materials or request.materials) if material.strip()
    ]
    md_locations = (
        _md_input_locations(scope, materials)[0] if engine == "md" and len(materials) > 1 else []
    )
    quantum_scopes = (
        _quantum_material_scopes(request, materials, engine=engine)[0]
        if engine in {"vasp", "gaussian", "orca"}
        else []
    )
    for index, material in enumerate(materials):
        branch_scope = quantum_scopes[index] if quantum_scopes else scope
        task_id = f"{base_task_id}-{index + 1}" if len(materials) > 1 else base_task_id
        suffix = f"-{index + 1}" if len(materials) > 1 else ""
        prepare_id = f"prepare{suffix}"
        submit_id = f"submit{suffix}"
        monitor_id = f"monitor{suffix}"
        collect_id = f"collect{suffix}"
        analyze_id = f"analyze{suffix}"
        arguments = {
            "task_id": task_id,
            "engine": engine,
            "task_family": research_task_kind,
            "execute": request.execute_requested,
        }
        if research_task_kind == "single_point_energy" and engine in {"vasp", "orca"}:
            arguments["task_family"] = "static" if engine == "vasp" else "single_point"
        for key, value in (
            ("project_root", project_root),
            ("target", target),
            ("backend", backend),
        ):
            if value:
                arguments[key] = value
        branch_workdir = _scope_string(branch_scope, "workdir", "task_workdir")
        if branch_workdir and (len(materials) == 1 or quantum_scopes):
            arguments["workdir"] = branch_workdir
        branch_resources = branch_scope.get("resources")
        if isinstance(branch_resources, dict):
            arguments["resources"] = dict(branch_resources)
        if engine == "md":
            arguments["backend"] = backend or "remote"
            declared_run_id = _scope_string(scope, "run_id")
            arguments["run_id"] = (
                declared_run_id + suffix
                if declared_run_id
                else f"{task_id}-{plan_id.rsplit('.', 1)[-1][:12]}"
            )
            for key in (
                "remote_workdir",
                "deffnm",
                "module",
                "executable",
                "job_name",
                "execution_mode",
                "timeout_seconds",
            ):
                if scope.get(key) is not None:
                    arguments[key] = scope[key]
        material_field = {
            "vasp": "structure_path",
            "gaussian": "input_file",
            "orca": "input_path",
            "ml": "structure",
            "md": "tpr_path",
        }.get(engine)
        if material_field:
            arguments[material_field] = (
                posixpath.basename(material)
                if engine == "gaussian" and quantum_scopes
                else material
            )
        if engine in {"vasp", "gaussian"} and (
            scope.get("input_path") == material or (
                engine == "vasp" and research_task_kind == "single_point_energy"
            )
        ):
            arguments.pop("input_file", None)
            arguments.pop("structure_path", None)
            arguments["input_path"] = material
        if engine == "gaussian" and (
            material.startswith("smiles:")
            or posixpath.splitext(material)[1].lower() in {".xyz", ".mol", ".sdf"}
        ):
            arguments["input_file"] = "input.gjf"
            arguments["input_bundle_arguments"] = {
                "smiles" if material.startswith("smiles:") else "structure_path": material[
                    len("smiles:") :
                ]
                if material.startswith("smiles:")
                else material
            }
        if md_locations:
            arguments["remote_workdir"], arguments["tpr_path"] = md_locations[index]
        submit_arguments = {**arguments, "execute": request.execute_requested}
        submit_dependencies = [prepare_id]
        resource_dependencies = []
        if md_locations or quantum_scopes:
            # Prepare every task authority before the first wait. Pending submits
            # hydrate their directory there, never from a redacted derived plan.
            submit_arguments.pop("remote_workdir", None)
            concurrency = scope.get("max_concurrent_tasks", 1)
            if index >= concurrency:
                resource_dependencies.append(f"monitor-{index + 1 - concurrency}")
        arguments, submit_arguments, status_arguments, collect_arguments, analyze_arguments = (
            _project_stage_arguments(
                request,
                arguments,
                submit_arguments,
                engine=engine,
                branch_scope=branch_scope,
                quantum_scopes=quantum_scopes,
                material_count=len(materials),
                suffix=suffix,
            )
        )
        branch_steps = _material_project_steps(
            prepare_id=prepare_id,
            submit_id=submit_id,
            monitor_id=monitor_id,
            collect_id=collect_id,
            analyze_id=analyze_id,
            arguments=arguments,
            submit_arguments=submit_arguments,
            status_arguments=status_arguments,
            collect_arguments=collect_arguments,
            analyze_arguments=analyze_arguments,
            submit_dependencies=submit_dependencies,
            resource_dependencies=resource_dependencies,
        )
        steps.extend(
            branch_steps[:-1] if engine == "md" and not scope.get("analysis_kind") else branch_steps
        )
    if md_locations or quantum_scopes:
        # Persist every independent task context before the first remote wait;
        # a failed preparation must not become another branch's data dependency.
        return [step for step in steps if step.stage_kind == "prepare"] + [
            step for step in steps if step.stage_kind != "prepare"
        ]
    return steps


def _resolve_materials(request: AutonomousResearchRequest) -> list[str]:
    """Resolve explicitly supplied material handles without scanning or guessing paths."""

    candidates: list[Any] = list(request.materials)
    for key in ("materials", "material_sources", "structure_sources"):
        value = request.available_resources.get(key)
        if isinstance(value, str):
            candidates.append(value)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            candidates.extend(value)
    for key in ("structure_path", "input_path", "input_file", "structure", "material", "tpr_path"):
        value = request.available_resources.get(key)
        if isinstance(value, str):
            candidates.append(value)
    return _unique_strings(candidates)


def _quantum_output_analysis_steps(
    request: AutonomousResearchRequest, *, base_task_id: str, project_root: str | None, plan_id: str
) -> list[AutonomousToolStep]:
    scope = request.available_resources
    arguments = {
        key: deepcopy(scope[key]) for key in _QUANTUM_OUTPUT_FIELDS if scope.get(key) is not None
    }
    arguments.update(
        task_id=base_task_id,
        project_root=project_root,
        execute=request.execute_requested,
        run_id=_scope_string(scope, "run_id")
        or f"{base_task_id}-{plan_id.rsplit('.', 1)[-1][:12]}",
    )
    target = _scope_string(scope, "target", "cluster")
    if target:
        arguments["target"] = target
    if "local_outputs" in scope:
        return [
            AutonomousToolStep(
                step_id=task_id, tool_name="chem_compute_project_analyze", stage_kind="analyze",
                arguments=dict(deepcopy(arguments), task_id=task_id, log_path=path,
                               run_id=f"{arguments['run_id']}-{index}"),
                result_requirements=["parsed_result_or_scientific_review"],
            )
            for index, (task_id, path) in enumerate(sorted(scope["local_outputs"].items()))
        ]
    return [
        AutonomousToolStep(
            step_id="analyze",
            tool_name="chem_compute_project_analyze",
            arguments=arguments,
            stage_kind="analyze",
            terminal_statuses=["planned", "ok", "analyzed", "completed", "review", "blocked", "failed"],
            result_requirements=["parsed_result_or_scientific_review"],
        )
    ]


def _md_trajectory_analysis_steps(
    request: AutonomousResearchRequest, *, base_task_id: str, project_root: str | None, plan_id: str
) -> list[AutonomousToolStep]:
    scope = request.available_resources
    if _md_existing_analysis_needs_information(request):
        return []
    arguments = {
        key: deepcopy(scope[key])
        for key in (
            "remote_workdir",
            "tpr_path",
            "module",
            "executable",
            "runtime_prefix",
            "resources",
            "timeout_seconds",
            "execution_mode",
            "local_dir",
            "analysis_index_path",
            *_MD_ANALYSIS_FIELDS,
            *_MD_RDF_FIELDS,
            *_MD_MSD_FIELDS,
        )
        if scope.get(key) is not None
    }
    arguments.update(
        task_id=base_task_id,
        engine="md",
        backend=_scope_string(scope, "backend") or "remote",
        target=_scope_string(scope, "target", "cluster"),
        execute=request.execute_requested,
        run_id=_scope_string(scope, "run_id")
        or f"{base_task_id}-{plan_id.rsplit('.', 1)[-1][:12]}",
    )
    if project_root:
        arguments["project_root"] = project_root
    return [
        AutonomousToolStep(
            step_id="analyze",
            tool_name="chem_compute_project_analyze",
            arguments=arguments,
            stage_kind="analyze",
            terminal_statuses=["planned", "ok", "completed", "review", "blocked", "failed"],
            result_requirements=["parsed_result_or_scientific_review"],
        )
    ]


def _project_stage_arguments(
    request: AutonomousResearchRequest,
    arguments: dict[str, Any],
    submit_arguments: dict[str, Any],
    *,
    engine: str,
    branch_scope: dict[str, Any],
    quantum_scopes: list[dict[str, Any]],
    material_count: int,
    suffix: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    scope = request.available_resources
    status_arguments = {
        key: arguments[key]
        for key in ("project_root", "task_id", "engine", "workdir", "target", "backend")
        if key in arguments
    }
    status_arguments["execute"] = request.execute_requested
    if engine == "md":
        # Later stages resolve the remote directory from the existing external
        # task authority. The derived research plan never stores that path.
        for key in (
            "tpr_path",
            "deffnm",
            "module",
            "executable",
            "job_name",
            "run_id",
            "timeout_seconds",
            "execution_mode",
        ):
            if key in arguments:
                status_arguments[key] = arguments[key]
    collect_arguments = dict(status_arguments)
    if engine == "md" and scope.get("artifact_names") is not None:
        collect_arguments["artifact_names"] = scope["artifact_names"]
    analyze_arguments = dict(status_arguments)
    if engine == "md":
        analyze_arguments.pop("deffnm", None)
        analyze_arguments.pop("job_name", None)
        for key in (
            *_MD_ANALYSIS_FIELDS,
            *_MD_RDF_FIELDS,
            *_MD_MSD_FIELDS,
            "analysis_index_path",
        ):
            if scope.get(key) is not None:
                analyze_arguments[key] = scope[key]
    if engine in {"vasp", "gaussian", "orca"}:
        (
            arguments,
            submit_arguments,
            status_arguments,
            collect_arguments,
            analyze_arguments,
        ) = _quantum_stage_arguments(branch_scope, arguments)
        if quantum_scopes and material_count > 1 and scope.get("run_id"):
            for stage_arguments in (
                arguments,
                submit_arguments,
                status_arguments,
                collect_arguments,
                analyze_arguments,
            ):
                stage_arguments["run_id"] = str(scope["run_id"]) + suffix
    return arguments, submit_arguments, status_arguments, collect_arguments, analyze_arguments


def _material_project_steps(
    *,
    prepare_id: str,
    submit_id: str,
    monitor_id: str,
    collect_id: str,
    analyze_id: str,
    arguments: dict[str, Any],
    submit_arguments: dict[str, Any],
    status_arguments: dict[str, Any],
    collect_arguments: dict[str, Any],
    analyze_arguments: dict[str, Any],
    submit_dependencies: list[str],
    resource_dependencies: list[str],
) -> list[AutonomousToolStep]:
    return [
        AutonomousToolStep(
            step_id=prepare_id,
            tool_name="chem_compute_project_prepare",
            arguments=arguments,
            stage_kind="prepare",
            terminal_statuses=["planned", "prepared", "ok", "completed", "blocked", "failed"],
            result_requirements=["input_ready_or_explicit_blocker"],
        ),
        AutonomousToolStep(
            step_id=submit_id,
            tool_name="chem_compute_project_submit",
            arguments=submit_arguments,
            depends_on=submit_dependencies,
            after_terminal=resource_dependencies,
            stage_kind="submit",
            terminal_statuses=[
                "planned",
                "submitted",
                "ok",
                "completed",
                "blocked",
                "failed",
            ],
            result_requirements=["submission_or_explicit_blocker"],
        ),
        AutonomousToolStep(
            step_id=monitor_id,
            tool_name="chem_compute_project_status",
            arguments=status_arguments,
            depends_on=[submit_id],
            stage_kind="monitor",
            resume_policy="continue_until_terminal",
            terminal_statuses=[
                "completed",
                "collected",
                "failed",
                "blocked",
                "cancelled",
                "review",
            ],
            poll_after_seconds=30,
            result_requirements=["scheduler_or_engine_terminal_observation"],
        ),
        AutonomousToolStep(
            step_id=collect_id,
            tool_name="chem_compute_project_collect",
            arguments=collect_arguments,
            depends_on=[monitor_id],
            stage_kind="collect",
            terminal_statuses=[
                "planned",
                "collected",
                "ok",
                "completed",
                "blocked",
                "failed",
            ],
            result_requirements=["declared_artifacts_collected_or_explicit_blocker"],
        ),
        AutonomousToolStep(
            step_id=analyze_id,
            tool_name="chem_compute_project_analyze",
            arguments=analyze_arguments,
            depends_on=[collect_id],
            stage_kind="analyze",
            terminal_statuses=["planned", "ok", "analyzed", "completed", "review", "blocked", "failed"],
            result_requirements=["parsed_result_or_scientific_review"],
        ),
    ]
