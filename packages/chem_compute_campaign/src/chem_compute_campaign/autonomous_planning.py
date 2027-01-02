"""Build and revise existing research plans without executing tool steps."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, Literal

from chem_compute_campaign.autonomous_analysis_scope import (
    _conformer_comparison_missing,
    _md_existing_analysis_needs_information,
    _md_scope_needs_information,
    _quantum_existing_analysis_scope,
    _quantum_scope_needs_information,
)
from chem_compute_campaign.autonomous_models import (
    AutonomousPlanningStep,
    AutonomousResearchPlan,
    AutonomousResearchRequest,
    AutonomousToolStep,
    CandidateMethod,
    ResearchClarificationAnswer,
    ResearchClarificationRequest,
    RouteCandidate,
    ScientificObservation,
)
from chem_compute_campaign.autonomous_tool_steps import (
    _EXECUTABLE_TASK_FAMILIES,
    _PROJECT_OPERATIONS,
    _archived_h_adsorption,
    _cantera_window_step,
    _che_path_goal,
    _che_route_speed_review,
    _che_step_gap_goal,
    _che_step_missing,
    _default_tool_steps,
    _explicit_step_conflict,
    _project_operation,
    _requested_engine,
    _resolve_materials,
    _wants_selectivity,
)
from chem_compute_campaign.autonomous_values import (
    _optional_unit,
    _plan_id_for_request,
    _safe_observation_key,
    _scope_string,
    _unique_strings,
)
from chem_compute_campaign.research_decision import (
    ResearchQuestionModel,
    build_research_question_from_mission,
    route_specs_for_question,
)
from chem_compute_campaign.research_goal_classification import (
    _barrier_gap_goal,
    launch_restricted,
    preview_only,
    submission_conflict,
)
from chem_compute_campaign.workflow_recipe_registry import (
    WorkflowRecipeRegistry,
    get_default_workflow_recipe_registry,
    validate_recipe_inputs,
)


def _batch_fe_clarification(text: str) -> str | None:
    """Ask about a measured time series, never infer a correction or dispatch a calculation."""
    if "电流" not in text or not re.search(r"效率|(?<![A-Za-z])FE(?![A-Za-z])", text):
        return None
    if not (re.search(r"累计|累积|取样|采样|样品|浓度", text)
            and re.search(r"产量|产物|净量|生成量|浓度|取样量|样品体积", text)
            and re.search(r"分段|各段|哪段|时段|窗口|哪一段|每段|区间", text)):
        if (re.search(r"分电流密度|产物电流密度", text)
                and re.search(r"电位|比较|对比|兼顾|取舍|权衡", text)
                and not re.search(r"建模|构建|结构|模拟|预测|拟合|动力学|机理|势垒|求解|提交|重算|DFT|Cantera", text, re.I)):
            return "partial_current_fe_records_required"
        return None
    if (not re.search(r"(?:累计|累积)(?:净)?(?:生成量|产量|产物|量)", text)
            or re.search(r"浓度|体积|取样量|样品量|(?:未|没|没有|不曾)(?:做过|做|经|经过)?(?:校正|扣|修正|纠正)", text)):
        return "batch_amount_basis_required"
    return "cumulative_fe_tables_required"


def build_autonomous_research_plan(
    request: AutonomousResearchRequest,
    *,
    recipe_registry: WorkflowRecipeRegistry | None = None,
) -> AutonomousResearchPlan:
    """Translate a user request into an internal, deterministic project-tool chain."""
    preview = preview_only(request.research_question)
    automatic = not request.steps and request.recipe_id is None
    hold = preview or launch_restricted(
        request.research_question, None if request.recipe_id else request.steps,
    )
    if hold and request.available_resources.get("start_on_create") is True:
        # A stored launch preference is not part of this restricted plan.
        # Derive identity from the effective scope without mutating the caller.
        request = request.model_copy(update={
            "available_resources": {**request.available_resources, "start_on_create": False},
        })
    if preview and request.execute_requested:
        request = request.model_copy(update={"execute_requested": False})
    registry = recipe_registry or get_default_workflow_recipe_registry()
    recipe = (
        registry.recipe(request.recipe_id, mode="preview", inputs=request.recipe_inputs)
        if request.recipe_id is not None
        else None
    )
    recipe_inputs = validate_recipe_inputs(recipe, request.recipe_inputs) if recipe else {}
    plan_id = _plan_id_for_request(request)
    mission_id = "mission." + plan_id.rsplit(".", 1)[-1]
    question = build_research_question_from_mission(
        {
            "mission_id": mission_id,
            "user_goal_text": request.research_question,
            "source_refs": ["source:user-research-question"],
            "operator_ref": "operator:codex",
            "method_refs": ["method:autonomous-orchestration.v1"],
            "evidence_refs": ["evidence:user-characterization"],
        }
    )
    # A supplied CHE table can answer an evidence-gap question, not which route is faster.
    energy = request.available_resources.get("free_energy")
    if automatic and isinstance(energy, dict) and isinstance(energy.get("che_profile"), dict):
        generic = (question.target_system.get("research_task_kind") == "ambiguous"
                   and question.ambiguity_flags == [
                       "target_system_missing", "target_property_missing", "research_task_kind_unclear",
                   ])
        reaction_only = question.target_system.get("requested_task_kinds") == ["reaction_mechanism"]
        gap = generic and (
            _barrier_gap_goal(request.research_question) or _che_step_gap_goal(request.research_question)
            or _che_route_speed_review(request)
        )
        archived_h = (
            question.target_system.get("research_task_kind") == "surface_adsorption"
            and set(question.target_system.get("requested_task_kinds") or []) <= {"surface_adsorption", "thermochemistry"}
            and _archived_h_adsorption(request)
        )
        if gap or archived_h or ((generic or reaction_only) and _che_path_goal(request.research_question)):
            question = question.model_copy(update={
                "target_system": {"research_task_kind": "che_free_energy", "system_class": "electrochemistry"},
                "normalized_question": ("CHE path barrier evidence gaps, not rates" if gap else
                                        "CHE reaction free energies and limiting potential"),
                "target_properties": ["barrier_review" if gap else "free_energy_diagram"], "ambiguity_flags": [],
                "blocks_taskgraph_compilation": False, "clarification_required": False,
            })
    window = batch_question = None
    if (automatic and question.target_system.get("research_task_kind") == "ambiguous"
            and question.ambiguity_flags == [
                "target_system_missing", "target_property_missing", "research_task_kind_unclear",
            ]):
        window = _cantera_window_step(request)
        if window:
            question = question.model_copy(update={
                "target_system": {"research_task_kind": "cantera_history_window", "system_class": "microkinetics"},
                "normalized_question": "Compare recorded net amounts per area, endpoint rates and pair shares",
                "target_properties": ["net_amount_per_area", "end_net_rate_per_area", "pair_distribution"],
                "ambiguity_flags": [], "blocks_taskgraph_compilation": False, "clarification_required": False,
            })
        elif batch_question := _batch_fe_clarification(request.research_question):
            question = question.model_copy(update={
                "normalized_question": "Clarify observed electrolysis products and interval charge",
                "ambiguity_flags": [batch_question],
            })
    observations = _extract_characterization_observations(request.characterization)
    candidate_methods = _candidate_methods_for_question(
        str(question.target_system.get("research_task_kind") or "ambiguous")
    )
    research_task_kind = str(question.target_system.get("research_task_kind") or "ambiguous")
    # target_system is untrusted JSON-shaped data; keep the original duck-typed access.
    requested_task_kinds: Any = question.target_system.get("requested_task_kinds")
    task_kinds = list(requested_task_kinds or [research_task_kind])
    if automatic and hold and research_task_kind == "vasp_relax_static_frequency":
        preview = True
        request = request.model_copy(update={"execute_requested": False})
    explicit_engine, engine_errors = _requested_engine(request)
    sweep = window is not None or _wants_selectivity(request, research_task_kind)
    operation = automatic and (research_task_kind in _PROJECT_OPERATIONS or sweep)
    engine: str | None = None
    preconditions: list[str] = []
    if request.steps:
        conflict = _explicit_step_conflict(request, research_task_kind, explicit_engine)
        if conflict:
            preconditions.append(conflict)
        if research_task_kind in {"single_point_energy", "thermochemistry", "input_check"}:
            preconditions.extend(engine_errors)
    if operation:
        preconditions.extend(engine_errors)
        if sweep and (explicit_engine or len(task_kinds) != 1):
            preconditions.append("requested_operation_conflict")
    if automatic and research_task_kind in {
        "single_point_energy", "thermochemistry", "diffusion", "surface_adsorption", "defect_stability",
    }:
        preconditions.extend(engine_errors)
        engine = explicit_engine or (
            "gaussian" if research_task_kind in {"single_point_energy", "thermochemistry"} else "vasp"
        )
        if research_task_kind == "single_point_energy":
            sources = _resolve_materials(request)
            if engine not in {"gaussian", "vasp", "orca"}:
                preconditions.append("requested_engine_route_unavailable")
            if engine == "orca" and (len(sources) != 1 or not sources[0].lower().endswith(".inp")):
                preconditions.append("orca_input_path_required")
            if any((name.lower().endswith((".gjf", ".com")) and engine != "gaussian")
                   or (name.lower().endswith(".inp") and engine != "orca")
                   or (name.lower().endswith((".vasp", ".poscar", "/poscar", "/contcar")) and engine != "vasp")
                   for name in sources):
                preconditions.append("input_engine_conflict")
            if explicit_engine:
                question = question.model_copy(update={"target_system": {
                    **question.target_system, "single_point_engine": engine,
                }})
                candidate_methods = [method for method in candidate_methods if method.engine == engine]
        elif engine != ("gaussian" if research_task_kind == "thermochemistry" else "vasp"):
            preconditions.append("requested_engine_route_unavailable")
    quantum_output_analysis = research_task_kind == "quantum_output_analysis"
    if automatic and "local_outputs" in request.available_resources and not quantum_output_analysis:
        preconditions.append("quantum_output_source_scope_conflict")
    output_scope, output_missing = (
        _quantum_existing_analysis_scope(request, question)
        if quantum_output_analysis and not request.steps and recipe is None
        else ({}, [])
    )
    requested_md_observables: Any = question.target_system.get("requested_md_analysis_kinds") or []
    if automatic and research_task_kind == "md_trajectory_analysis":
        if explicit_engine and explicit_engine not in {"gromacs", "md"}:
            preconditions.append("md_analysis_engine_conflict")
        if requested_md_observables == ["msd"] and not request.available_resources.get("analysis_kind"):
            request = request.model_copy(update={"available_resources": {
                **request.available_resources, "analysis_kind": "msd",
            }})
    multiple_md_observables = len(requested_md_observables) > 1
    md_observable_mismatch = bool(
        requested_md_observables
        and request.available_resources.get("analysis_kind")
        and request.available_resources["analysis_kind"] not in requested_md_observables
    )
    route_candidates = [
        candidate
        for task_kind in task_kinds
        for candidate in _route_candidates_for_question(
            question,
            research_task_kind=task_kind,
            composite=bool(
                len(task_kinds) > 1
                or multiple_md_observables
                or md_observable_mismatch
                or output_missing
                or preconditions
            ),
            md_analysis_kind=_scope_string(request.available_resources, "analysis_kind"),
            quantum_output_engine=_scope_string(output_scope, "engine"),
        )
    ]
    if not candidate_methods:
        candidate_methods = [
            CandidateMethod(
                method_id=profile,
                engine=candidate.engine,
                task_family=candidate.task_family,
                rationale=candidate.rationale,
            )
            for candidate in route_candidates
            for profile in candidate.method_profile_candidates
        ]
    needs_information = list(question.ambiguity_flags)
    trajectory_analysis = research_task_kind == "md_trajectory_analysis"
    analysis_source_path = _scope_string(request.available_resources, "analysis_source_path")
    resolved_materials: list[str] = (
        [analysis_source_path]
        if trajectory_analysis and analysis_source_path
        else []
        if trajectory_analysis
        else []
        if quantum_output_analysis
        else _resolve_materials(request)
    )
    needs_materials = not (
        quantum_output_analysis or operation or sweep or trajectory_analysis or research_task_kind == "ml_dft_screening"
    )
    if not resolved_materials and needs_materials and not batch_question and (
        engine != "orca" or "orca_input_path_required" not in preconditions
    ):
        needs_information.append("materials_or_structure_source")
    needs_information.extend(preconditions)
    needs_information.extend(output_missing)
    blockers: list[str] = []
    md_missing = (
        _md_scope_needs_information(request, resolved_materials)
        if research_task_kind == "molecular_dynamics" and not request.steps and recipe is None
        else []
    )
    needs_information.extend(md_missing)
    analysis_missing = (
        _md_existing_analysis_needs_information(request)
        if trajectory_analysis and not request.steps and recipe is None
        else []
    )
    if multiple_md_observables and not request.steps and recipe is None:
        analysis_missing.append("multiple_md_analysis_routes_required")
    if md_observable_mismatch and not request.steps and recipe is None:
        analysis_missing.append("md_requested_observable_conflicts_with_analysis_kind")
    needs_information.extend(analysis_missing)
    quantum_missing = (
        _quantum_scope_needs_information(
            request,
            resolved_materials,
            engine=engine or "vasp",
        )
        if research_task_kind
        in {
            "surface_adsorption",
            "diffusion",
            "defect_stability",
            "thermochemistry",
            "single_point_energy",
        }
        and not request.steps
        and recipe is None
        else []
    )
    if (automatic and research_task_kind == "thermochemistry" and engine == "gaussian"
            and "relative_conformer_stability" in question.target_properties and not quantum_missing):
        quantum_missing.extend(_conformer_comparison_missing(request, resolved_materials))
    needs_information.extend(quantum_missing)
    if recipe is not None:
        needs_information = []
    steps = (
        [
            AutonomousToolStep(
                step_id=stage.stage_id,
                tool_name=stage.tool_name,
                depends_on=list(stage.depends_on),
                stage_kind=stage.stage_kind,
            )
            for stage in recipe.stages
        ]
        if recipe
        else list(request.steps)
        or (
            []
            if len(task_kinds) > 1
            or preconditions
            or md_missing
            or analysis_missing
            or quantum_missing
            or output_missing
            else _default_tool_steps(
                request.model_copy(update={"available_resources": output_scope})
                if quantum_output_analysis
                else request,
                research_task_kind=research_task_kind,
                plan_id=plan_id,
                materials=resolved_materials,
                calculation_engine=engine,
            )
        )
    )
    if operation:
        if not preconditions:
            steps, missing = ([window], []) if window else _project_operation(
                request, research_task_kind, engine=explicit_engine, plan_id=plan_id
            )
            needs_information.extend(missing)
        route_candidates = []
        candidate_methods = []
    elif automatic:
        for task_kind in task_kinds:
            if (
                task_kind not in _EXECUTABLE_TASK_FAMILIES
                or (
                    task_kind == "md_trajectory_analysis"
                    and request.available_resources.get("analysis_kind")
                    not in {"rdf", "energy", "msd"}
                )
            ) and task_kind != "ambiguous":
                needs_information.append(f"execution_route_unavailable:{task_kind}")
        if len(task_kinds) > 1:
            needs_information.append("composite_execution_route_unavailable")
    if request.steps and preconditions:
        steps = []
    if "vasp_workflow_stage_conflict" in question.ambiguity_flags:
        steps = []
        needs_information = ["vasp_workflow_stage_conflict"]
    # An explicit step may predate the execution flag. Only accept an
    # explicitly disabled operation in a caller-provided preview.
    if preview and request.steps and any(
        step.arguments.get("execute") is not False or step.arguments.get("start_on_create") is True
        for step in steps
    ):
        steps = []
        needs_information.append("read_only_request_excludes_execution")
    if submission_conflict(
        request.research_question, None if recipe is not None else steps,
        workflow_preview=preview and automatic, planning_sweep=automatic and sweep,
    ):
        steps = []
        needs_information.append("read_only_request_excludes_execution")
    if (research_task_kind == "vasp_relax_static_frequency"
            and "read_only_request_excludes_execution" in needs_information):
        # A continuation binds the original relaxation. Asking for a new
        # structure here would conflict with that binding on replanning.
        needs_information = [item for item in needs_information if item != "materials_or_structure_source"]
    if preconditions or preview or {"vasp_workflow_stage_conflict", "read_only_request_excludes_execution"}.intersection(
        needs_information
    ):
        route_candidates = [route.model_copy(update={"execution_available": False}) for route in route_candidates]
    planning_steps = _build_planning_steps(
        request,
        route_candidates=route_candidates,
        needs_information=_unique_strings(needs_information),
        observations=observations,
    )
    clarification_requests = _clarification_requests_for_information(
        _unique_strings(needs_information), route_candidates=route_candidates,
        che_missing=_che_step_missing(request) if research_task_kind == "che_free_energy" else (),
    )
    planning_status: Literal["ready", "needs_information", "blocked"] = (
        "needs_information" if needs_information else "ready"
    )
    return AutonomousResearchPlan(
        plan_id=plan_id,
        research_question=request.research_question,
        planning_context=request.planning_context,
        research_task_kind=str(question.target_system.get("research_task_kind") or "ambiguous"),
        research_task_kinds=task_kinds,
        normalized_question=question.normalized_question,
        resource_scope=deepcopy(request.available_resources),
        planning_steps=planning_steps,
        clarification_requests=clarification_requests,
        steps=steps,
        blockers=blockers,
        needs_information=_unique_strings(needs_information),
        observations=observations,
        candidate_methods=candidate_methods,
        route_candidates=route_candidates,
        planning_status=planning_status,
        recipe_id=recipe.recipe_id if recipe else None,
        recipe_inputs=recipe_inputs,
        **(
            {
                "automatic_boundary": "已准备的 GROMACS 输入:只推进到结果收回;未声明分析,不自动选择分析项或判断科学合格。"
            }
            if research_task_kind == "molecular_dynamics"
            and not request.available_resources.get("analysis_kind")
            and not request.steps
            else {}
        ),
    )


def replan_autonomous_research(
    previous_plan: AutonomousResearchPlan | Mapping[str, Any],
    answers: Sequence[ResearchClarificationAnswer | Mapping[str, Any]],
) -> AutonomousResearchPlan:
    """Validate answers for one persisted plan and derive a new read-only plan.

    This function deliberately accepts only clarification requests from the parent
    plan. It does not create decision objects, authorization, executable steps, or
    a continuation token.
    """

    import hashlib
    import json

    parent = AutonomousResearchPlan.model_validate(previous_plan)
    if not parent.plan_id.strip():
        raise ValueError("research_plan_parent_identity_missing")
    if parent.planning_status != "needs_information":
        raise ValueError("research_plan_clarification_window_expired")
    if not parent.clarification_requests:
        raise ValueError("research_plan_has_no_clarification_requests")
    if len({item.request_id for item in parent.clarification_requests}) != len(
        parent.clarification_requests
    ):
        raise ValueError("research_plan_clarification_identity_invalid")
    expected = {item.request_id: item for item in parent.clarification_requests}
    if len(answers) > 64:
        raise ValueError("clarification_answers_too_many")
    supplied: list[ResearchClarificationAnswer] = []
    seen: set[str] = set()
    for raw in answers:
        answer = (
            raw
            if isinstance(raw, ResearchClarificationAnswer)
            else ResearchClarificationAnswer.model_validate(raw)
        )
        if answer.request_id in seen:
            raise ValueError("clarification_answer_duplicate_request_id")
        if answer.request_id not in expected:
            raise ValueError("clarification_answer_request_id_unknown")
        seen.add(answer.request_id)
        request = expected[answer.request_id]
        _validate_clarification_answer_shape(request, answer.value)
        supplied.append(answer)
    if seen != set(expected):
        raise ValueError("clarification_answer_missing_request_id")

    canonical_answers = [
        {"request_id": answer.request_id, "value": answer.value}
        for answer in sorted(supplied, key=lambda item: item.request_id)
    ]
    canonical = json.dumps(
        canonical_answers, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    answer_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    resources = deepcopy(parent.resource_scope)
    materials: list[str] = []
    context: list[dict[str, Any]] = []
    for answer in supplied:
        request = expected[answer.request_id]
        if request.reason_code == "materials_or_structure_source":
            values = answer.value if isinstance(answer.value, list) else [answer.value]
            materials.extend(str(value).strip() for value in values)
        elif request.reason_code in {"che_profile_required", "che_energy_inputs_required", "site_comparison_required"}:
            resources["free_energy"] = deepcopy(answer.value)
        elif request.reason_code == "kinetic_task_required":
            resources["kinetic_task"] = deepcopy(answer.value)
        elif request.reason_code in {"screening_request_required", "screening_scope_conflict"}:
            resources["screening"] = deepcopy(answer.value)
        else:
            context.append({"request_id": answer.request_id, "value": answer.value})
    materials = _unique_strings(materials)
    clarification_text = json.dumps(
        context, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    research_question = parent.research_question or {
        "surface_adsorption": "Calculate adsorption energy on a surface and report adsorption sites.",
        "diffusion": "Calculate a diffusion barrier on a surface.",
        "defect_stability": "Calculate defect formation energy.",
        "thermochemistry": "Calculate thermochemistry.",
        "single_point_energy": "Calculate a single-point energy.",
        "molecular_dynamics": "Run a molecular dynamics simulation.",
        "md_trajectory_analysis": "Analyze a molecular dynamics trajectory for energy.",
        "quantum_output_analysis": "Analyze existing quantum chemistry output.",
        "ml_screening": "Screen materials with machine learning.",
    }.get(parent.research_task_kind, parent.normalized_question)
    if context:
        research_question += (
            "\n用户澄清信息 (仅作为重新规划输入, 仍需独立科学决策): " + clarification_text
        )
    child_request = AutonomousResearchRequest(
        research_question=research_question,
        materials=materials,
        available_resources=resources,
        planning_context={
            **parent.planning_context,
            "parent_plan_id": parent.plan_id,
            "clarification_answer_digest": answer_digest,
        },
        execute_requested=False,
    )
    child = build_autonomous_research_plan(child_request)
    return child.model_copy(
        update={
            "parent_plan_id": parent.plan_id,
            "replan_source": "clarification_answers",
            "clarification_answer_digest": answer_digest,
            # Preserve the parent's source-labelled characterization facts while
            # keeping clarification answers out of scientific decision objects.
            "observations": deepcopy(parent.observations),
        }
    )


def _validate_clarification_answer_shape(request: ResearchClarificationRequest, value: Any) -> None:
    if request.answer_type in {"text", "selection"}:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("clarification_answer_type_mismatch")
    elif request.answer_type == "path":
        values = value if isinstance(value, list) else [value]
        if not values or any(not isinstance(item, str) or not item.strip() for item in values):
            raise ValueError("clarification_answer_type_mismatch")
        if any("\x00" in item for item in values):
            raise ValueError("clarification_answer_path_invalid")
    elif request.answer_type == "mapping":
        if not isinstance(value, dict):
            raise ValueError("clarification_answer_type_mismatch")
    elif request.answer_type == "boolean" and type(value) is not bool:
        raise ValueError("clarification_answer_type_mismatch")


def _route_engine(route_spec: Mapping[str, Any]) -> str:
    """Derive engine ownership from method families, not arbitrary route prefixes."""
    engines = set()
    for profile in route_spec.get("method_profile_candidates", []):
        parts = str(profile).split(".")
        if len(parts) > 1:
            engines.add(
                {"structure_preview": "structure", "literature": "literature"}.get(
                    parts[1], parts[1]
                )
            )
    return next(iter(engines)) if len(engines) == 1 else "multi_engine" if engines else "unknown"


def _route_candidates_for_question(
    question: ResearchQuestionModel,
    *,
    research_task_kind: str,
    composite: bool = False,
    md_analysis_kind: str | None = None,
    quantum_output_engine: str | None = None,
) -> list[RouteCandidate]:
    if research_task_kind == "ambiguous":
        return []
    routed_question = question.model_copy(
        update={
            "target_system": {
                **question.target_system,
                "research_task_kind": research_task_kind,
                "md_analysis_kind": md_analysis_kind,
                "quantum_output_engine": quantum_output_engine,
            }
        }
    )
    # Only these exact routes correspond to the existing default project chain.
    # A catalogue entry or a tool name alone never proves a runner is available.
    connected_routes = {
        "surface_adsorption": "vasp_surface_adsorption",
        "diffusion": "vasp_neb",
        "thermochemistry": "gaussian_sp_opt_freq",
        "single_point_energy": "gaussian_single_point",
        "defect_stability": "vasp_defect_formation_energy",
        "ml_screening": "ml_screening",
        "molecular_dynamics": "md_molecular_dynamics",
    }
    if md_analysis_kind in {"rdf", "energy", "msd"}:
        connected_routes["md_trajectory_analysis"] = f"gromacs_{md_analysis_kind}_analysis"
    if quantum_output_engine in {"vasp", "gaussian", "orca"}:
        connected_routes["quantum_output_analysis"] = (
            f"{quantum_output_engine}_existing_output_analysis"
        )
    if question.target_system.get("single_point_engine") in {"orca", "vasp"}:
        connected_routes["single_point_energy"] = f"{question.target_system['single_point_engine']}_single_point"
    candidates = []
    for spec in route_specs_for_question(routed_question):
        workflow_type = str(spec["workflow_type"])
        connected = not composite and connected_routes.get(research_task_kind) == workflow_type
        candidates.append(
            RouteCandidate.model_validate(
                {
                    **spec,
                    "task_family": research_task_kind,
                    "engine": _route_engine(spec),
                    "rationale": (
                        "现有项目工具可编排此任务族;执行前仍须核验输入、方法、软件和资源。"
                        if connected
                        else "候选方法与产物用于路线预览;该路线尚未接通自动执行链。"
                    ),
                    "execution_available": connected,
                }
            )
        )
    return candidates


def _build_planning_steps(
    request: AutonomousResearchRequest,
    *,
    route_candidates: Sequence[RouteCandidate],
    needs_information: Sequence[str],
    observations: Sequence[ScientificObservation],
) -> list[AutonomousPlanningStep]:
    """Compile a reviewable candidate tree without creating executable steps.

    Caller-supplied tool steps are already an explicit execution contract. The
    planning tree is therefore only generated for the autonomous planning path,
    where it records what remains to be reviewed before a future decision package
    or project-tool chain can be admitted.
    """

    if request.steps:
        return []
    steps = [
        AutonomousPlanningStep(
            step_id="identify-question",
            stage_kind="identify_question",
            label="识别科研问题与目标体系",
            required_information=[
                item
                for item in needs_information
                if item
                in {
                    "target_system_missing",
                    "target_property_missing",
                    "research_task_kind_unclear",
                }
            ],
        ),
        AutonomousPlanningStep(
            step_id="review-characterization",
            stage_kind="review_characterization",
            label="审查已有表征与用户观察",
            depends_on=["identify-question"],
            required_information=[] if observations else ["characterization_observations_optional"],
        ),
    ]
    if not route_candidates:
        steps.append(
            AutonomousPlanningStep(
                step_id="route-selection",
                stage_kind="route_selection",
                label="补充路线选择所需信息",
                depends_on=["review-characterization"],
                required_information=list(needs_information),
            )
        )
        return steps
    for index, candidate in enumerate(route_candidates, start=1):
        route_id = f"candidate-route-{index}"
        input_id = f"input-readiness-{index}"
        gate_id = f"decision-gate-{index}"
        steps.extend(
            [
                AutonomousPlanningStep(
                    step_id=route_id,
                    stage_kind="candidate_route",
                    label=f"审查候选路线 {candidate.workflow_type}",
                    depends_on=["review-characterization"],
                    route_workflow_type=candidate.workflow_type,
                    required_information=[candidate.expected_evidence_level],
                ),
                AutonomousPlanningStep(
                    step_id=input_id,
                    stage_kind="input_readiness",
                    label=f"核对路线 {candidate.workflow_type} 的输入与资源",
                    depends_on=[route_id],
                    route_workflow_type=candidate.workflow_type,
                    required_information=list(needs_information),
                ),
                AutonomousPlanningStep(
                    step_id=gate_id,
                    stage_kind="decision_gate",
                    label=f"等待路线 {candidate.workflow_type} 的科学决策与授权门禁",
                    depends_on=[input_id],
                    route_workflow_type=candidate.workflow_type,
                    required_information=[
                        "research_decision_package",
                        "method_modeling_parameter_decisions",
                        "authorization_if_controlled",
                    ],
                ),
            ]
        )
    return steps


def _clarification_requests_for_information(
    needs_information: Sequence[str], *, route_candidates: Sequence[RouteCandidate], che_missing: Sequence[str] = (),
) -> list[ResearchClarificationRequest]:
    route_stage_ids = [
        f"{stage}-{index}"
        for index, _candidate in enumerate(route_candidates, start=1)
        for stage in ("input-readiness", "decision-gate")
    ]
    requests: list[ResearchClarificationRequest] = []
    for reason_code in _unique_strings(needs_information):
        answer_type: Literal["text", "path", "selection", "mapping", "boolean"]
        if reason_code == "materials_or_structure_source":
            question = "请提供要研究的材料或结构文件路径\uff0c并说明每个路径对应的材料。"
            answer_type = "path"
            required_for = route_stage_ids or ["route-selection"]
        elif reason_code == "partial_current_fe_records_required":
            question = (
                "请按条件 ID 提供目标产物、电位与参比、同一电极和共同采集时间窗的起止、"
                "校正进料与取样后的净生成量和单位、产物电子数与依据。"
                "另需同窗总电流时间表(时钟对齐、极性、单位及来源)或实测总电荷量(C)与来源。"
                "请注明每个电极的面积(cm²)、定义和依据; 几何面积与 ECSA 不混比。"
                "已有数据用 chem_compute_campaign_plan_followups 的 microkinetics schema=flow_review, "
                "按 flow_table.operation=list_conditions 核对条件后用 bridge_batch 逐条件读取。"
                "并列比较目标产物的窗均分电流密度幅值和法拉第效率; 若两者取舍相反, 请指定最低要求或优先项。"
            )
            answer_type = "mapping"
            required_for = ["flow_review"]
        elif reason_code == "cumulative_fe_tables_required":
            from .kinetic_flow_review import CumulativeNet

            question = (
                "先确认取样修正口径。请提供同批次同一电极的数值表, 不从图片猜读。"
                "入口 chem_compute_campaign_plan_followups: task_family=microkinetics, schema=flow_review, "
                "参见 $defs.CumulativeNet。\n" + CumulativeNet.model_json_schema()["description"]
            )
            answer_type = "mapping"
            required_for = ["flow_review"]
        elif reason_code == "batch_amount_basis_required":
            question = (
                "先核实产物记录是浓度、单次取样量还是分段净量。不能直接当作已校正的累计净生成量。"
                "库存法需初末浓度和体积、取样及补液时间、体积和浓度。另请提供同窗总电流和产物电子数依据。"
            )
            answer_type = "text"
            required_for = ["flow_review"]
        elif reason_code == "conformer_execution_scope_required":
            question = (
                "请核实远端运行环境并提供 backend=remote、target、remote_root 和按各结构路径"
                "设置独立 remote_workdir 的 material_settings。"
            )
            answer_type = "mapping"
            required_for = route_stage_ids or ["route-selection"]
        elif reason_code == "conformer_geometries_required":
            question = "请为各构象分别提供不同的三维结构文件 (XYZ、MOL 或 SDF)。"
            answer_type = "path"
            required_for = route_stage_ids or ["route-selection"]
        elif reason_code in {"conformer_conditions_required", "conformer_settings_conflict"}:
            question = (
                "请在 scientific_spec 中统一各构象的计算设置及与研究问题一致的"
                " temperature (K)、pressure (atm)。"
            )
            answer_type = "mapping"
            required_for = route_stage_ids or ["route-selection"]
        elif reason_code == "target_system_missing":
            question = "请说明研究对象\u3001组成和必要的结构或体系范围。"
            answer_type = "text"
            required_for = ["identify-question", "route-selection"]
        elif reason_code == "target_property_missing":
            question = "请说明希望计算或分析的目标性质\uff0c以及需要的输出形式。"
            answer_type = "text"
            required_for = ["identify-question", "route-selection"]
        elif reason_code == "research_task_kind_unclear":
            question = (
                "请明确要进行的任务类型\uff0c例如结构优化\u3001吸附能\u3001轨迹分析或已有输出解析。"
            )
            answer_type = "selection"
            required_for = ["identify-question", "route-selection"]
        elif reason_code == "read_only_request_excludes_execution":
            question = (
                "当前指令限制执行。请保留预览或改用只读查询。"
                "如需启动任务,请明确新的执行范围并重新规划。"
            )
            answer_type = "text"
            required_for = route_stage_ids or ["route-selection"]
        elif reason_code == "vasp_workflow_stage_conflict":
            question = (
                "当前工作流按弛豫、静态单点、频率的顺序接续。请求已排除阶段或改变顺序。"
                "请按实际需要单独选择下一步和相应输入结构。"
            )
            answer_type = "selection"
            required_for = ["route-selection"]
        elif reason_code == "site_comparison_required":
            question = (
                "请提供同一载体、方法和能量定义的 free_energy 数据。用 site_comparison 指明载体及各元素"
                "的单原子参考构型。逐态列出净增元素、每原子参考态的有符号计量、能量分项和来源。"
            )
            answer_type = "mapping"
            required_for = ["site_comparison"]
        elif reason_code in {"che_profile_required", "che_energy_inputs_required"}:
            question = (
                "请提供 free_energy 对象\uff0c包括同一方法和温度的各状态能量分项、来源与参考计量\uff0c"
                "以及 che_profile 的基准、各状态累计质子和电子消耗数、目标电位标尺和 pH。"
            )
            answer_type = "mapping"
            if che_missing:
                question = "若采用固定电荷 CHE\uff0c请在 free_energy 中补充\uff1a" + "\uff1b".join(che_missing) + "。"
            required_for = ["che_profile"]
        elif reason_code in {"screening_request_required", "screening_scope_conflict"}:
            question = (
                "请给出 screening 对象。按 project_structure_screen 填入同组候选清单、"
                "已核实的本机势函数及优化参数、选择数量与排序规则。不要另传冲突结构。"
            )
            answer_type = "mapping"
            required_for = ["ml_dft_prescreen"]
        elif reason_code == "kinetic_task_required":
            question = (
                "请提供已通过检查的微观动力学源任务 kinetic_task\uff0c包括开放网络、CHE 标尺、"
                "电位和 pH 网格及至少两种待比较产物。"
            )
            answer_type = "mapping"
            required_for = ["coverage_selectivity"]
        elif reason_code.startswith("execution_route_unavailable:"):
            task_kind = reason_code.split(":", 1)[1]
            question = (
                f"当前任务类型 {task_kind} 只有候选路线\uff0c没有接通的自动执行链。"
                "请确认是否只需要路线预览\uff0c或提供经过批准的执行路线。"
            )
            answer_type = "selection"
            required_for = route_stage_ids or ["route-selection"]
        else:
            question = f"请补充规划所需信息\uff1a{reason_code}。"
            answer_type = "text"
            required_for = route_stage_ids or ["route-selection"]
        request_id = "clarification." + re.sub(r"[^A-Za-z0-9_.-]+", "_", reason_code)
        requests.append(
            ResearchClarificationRequest(
                request_id=request_id,
                reason_code=reason_code,
                question=question,
                answer_type=answer_type,
                required_for=required_for,
            )
        )
    return requests


def _extract_characterization_observations(
    characterization: str | list[str] | dict[str, Any],
) -> list[ScientificObservation]:
    """Extract small, typed observations while preserving the original source text.

    This deliberately does not interpret observations as method parameters. It only
    makes user-provided evidence searchable and visible to later scientific routing.
    """

    import hashlib

    rows: list[tuple[str, Any, str | None, str]] = []
    if isinstance(characterization, Mapping):
        for key, value in characterization.items():
            if isinstance(value, Mapping) and "value" in value:
                rows.append((str(key), value.get("value"), _optional_unit(value), str(value)))
            elif isinstance(value, (str, int, float, bool)):
                rows.append((str(key), value, None, str(value)))
    else:
        pieces = characterization if isinstance(characterization, list) else [characterization]
        for piece in pieces:
            if not isinstance(piece, str) or not piece.strip():
                continue
            text = piece.strip()
            match = re.match(
                r"^\s*([^:=]{1,64})\s*[:=]\s*([-+]?\d+(?:\.\d+)?)\s*([A-Za-zµÅ/%^0-9.-]+)?\s*$",
                text,
            )
            if match:
                number = float(match.group(2))
                parsed_value: int | float = int(number) if number.is_integer() else number
                rows.append((match.group(1).strip(), parsed_value, match.group(3), text))
            else:
                rows.append(("observation", text, None, text))
    observations: list[ScientificObservation] = []
    for key, value, unit, raw in rows:
        if not isinstance(value, (str, int, float, bool)) or isinstance(value, bytes):
            continue
        canonical = f"{key}|{value}|{unit or ''}|{raw}"
        observation_id = "obs." + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        observations.append(
            ScientificObservation(
                observation_id=observation_id,
                key=_safe_observation_key(key),
                value=value,
                unit=unit,
                raw=raw,
            )
        )
    return observations


def _candidate_methods_for_question(research_task_kind: str) -> list[CandidateMethod]:
    routes: dict[str, list[tuple[str, str, str]]] = {
        "surface_adsorption": [
            (
                "vasp",
                "method.vasp.surface_adsorption.v1",
                "比较表面吸附构型和吸附能,需要先审查表面模型、覆盖度和参考态。",
            ),
            (
                "vasp",
                "method.vasp.site_coverage_screen.v1",
                "对多个位点或覆盖度做候选筛选,筛选结果仍需独立收敛和资格检查。",
            ),
        ],
        "diffusion": [
            (
                "vasp",
                "method.vasp.neb_diffusion.v1",
                "迁移势垒通常需要端点审查和 NEB,不能仅凭两个静态能量得出能垒。",
            )
        ],
        "single_point_energy": [
            (
                "gaussian",
                "method.gaussian.single_point.v1",
                "固定几何的单点能;方法、基组、电荷和自旋需要显式给出。",
            )
        ],
        "thermochemistry": [
            (
                "gaussian",
                "method.gaussian.thermochemistry.v1",
                "适用于分子几何、频率和热化学候选,方法和基组需要按体系复核。",
            ),
            (
                "vasp",
                "method.vasp.reaction_energy.v1",
                "固体或表面反应能量可以走 DFT 反应能路线,参考态必须显式绑定。",
            ),
        ],
        "defect_stability": [
            (
                "vasp",
                "method.vasp.defect_formation_energy.v1",
                "缺陷形成能需要化学势、超胞、有限尺寸和电荷修正信息。",
            )
        ],
        "ml_screening": [
            (
                "ml",
                "method.ml.candidate_screening.v1",
                "用于候选排序和预筛选,预测不能替代独立高等级计算或实验验证。",
            )
        ],
    }
    return [
        CandidateMethod(
            method_id=method_id,
            engine=engine,
            task_family=research_task_kind,
            rationale=rationale,
        )
        for engine, method_id, rationale in routes.get(research_task_kind, [])
    ]
