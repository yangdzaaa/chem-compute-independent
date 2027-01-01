"""Persisted and queued research execution through existing project tools."""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from chem_compute_core.execution_mode import active_execution_mode, configured_execution_mode
from chem_mcp_shared import JsonDict
from mcp_invocation import invoke_mcp_tool as invoke_mcp_tool
from mcp_research_context import (
    _research_bind_task,
    _research_blocked,
    _research_persistence_error,
    _research_plan_view,
    _research_validate_arguments_scope,
    _revised_research_scope,
)
from mcp_tool_registry import build_tools

_NEW_COMPUTE_TOOLS = {
    "chem_compute_project_prepare",
    "chem_compute_project_submit",
    "chem_compute_project_structure_screen",
    "chem_compute_project_workflow",
}


def _run_queued_research(
    store, plan: JsonDict, *, dispatch_limit: int, consumed_token: str | None = None,
    observe_only: bool = False,
) -> JsonDict:
    from chem_compute_campaign.queued_recipe import (
        PROFILE,
        advance_queued_recipe,
        registered_recipe_engine,
        restore_recipe_context,
    )
    from chem_compute_campaign.workflow_recipe_registry import get_default_workflow_recipe_registry
    from chem_compute_core.durable_state import (
        DurableStateKey,
        DurableStateWriteRequest,
        durable_state_payload_sha256,
    )
    from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore

    from chem_compute_core import SqliteQueueConsumer

    saved = store.read(plan["plan_id"])
    if saved is None:
        raise ValueError("research_plan_missing")
    # The derived plan deliberately redacts remote locations. Keep first-call
    # operational inputs, then recover them from the existing durable adapter
    # state on later calls; never dispatch the redacted view as real input.
    plan = {**saved, **plan, "plan_content_sha256": saved["plan_content_sha256"]}
    if dispatch_limit and (revision := _revised_research_scope(store, saved)) is not None:
        return revision
    tools = build_tools("compute")
    root = store.project_root
    recipe = get_default_workflow_recipe_registry().recipe(
        plan["recipe_id"], mode="execute", inputs=plan.get("recipe_inputs") or {}
    )
    stage_ids = {stage.stage_id for stage in recipe.stages}

    def authorize_operation(source, action):
        # A queue operation authorizes only invoking this saved finite recipe.
        # Each domain tool retains its current project/remote authorization gate.
        if action not in {"queue.enqueue", "queue.dispatch", "runner.dispatch"} or (
            source.campaign_id != plan["plan_id"]
            or source.runner_profile_ref != PROFILE
            or source.engine_family != registered_recipe_engine(recipe.recipe_id)
            or source.task_payload.get("plan_sha256") != plan["plan_content_sha256"]
            or source.task_payload.get("recipe_id") != plan["recipe_id"]
            or source.task_payload.get("stage_id") not in stage_ids
            or source.task_id != f"{plan['plan_id']}.{source.task_payload.get('stage_id')}"
            or source.task_payload.get("recipe_sha256")
            != durable_state_payload_sha256(recipe.model_dump(mode="json"))
        ):
            raise ValueError("workflow_queue_operation_scope_mismatch")

    def invoke(tool_name, tool_arguments):
        _research_validate_arguments_scope(tool_arguments, root)
        tool_arguments = _research_bind_task(plan, tool_name, tool_arguments)
        if tool_name in _NEW_COMPUTE_TOOLS and (
            revision := _revised_research_scope(store, saved, tool_arguments.get("branch_ref"))
        ) is not None:
            return revision
        if "project_root" in tools[tool_name].input_schema.get("properties", {}):
            tool_arguments = {**tool_arguments, "project_root": str(root)}
        result = invoke_mcp_tool(
            "compute",
            tool_name,
            tools,
            tool_arguments,
            execution_mode=active_execution_mode() or configured_execution_mode(),
        )
        payload = result.get("payload")
        if result.get("call_status") != "ok":
            error = dict(result.get("error") or {})
            failure = RuntimeError(error.get("message") or "project_tool_call_failed")
            failure.details = {
                **dict(error.get("details") or {}),
                "error_code": error.get("code") or "project_tool_call_failed",
                "handler_executed": result.get("handler_executed"),
            }
            raise failure
        return dict(payload) if isinstance(payload, dict) else {"status": "unknown"}

    directory = root / ".chem-compute" / "workbench"
    queue = SqliteQueueConsumer(
        database_path=directory / "research-queue.sqlite3",
        skip_authorization=False,
        operation_authorizer=authorize_operation,
    )
    state = SqliteDurableStateStore(database_path=directory / "research-dispatch.sqlite3")
    plan = restore_recipe_context(plan, state)
    key = DurableStateKey(
        scope="campaign.recipe_advance",
        entity_id=hashlib.sha256(
            f"{plan['plan_id']}:{consumed_token or 'initial'}".encode()
        ).hexdigest(),
    )
    prior = state.read(key)
    if prior is not None and "outcome" in prior.payload:
        payload = {**prior.payload["outcome"], "side_effects_executed": False}
    else:
        if prior is None:
            marker = state.compare_and_set(
                DurableStateWriteRequest(
                    key=key,
                    schema_ref="chem_compute_campaign.recipe_advance.v1",
                    expected_revision=0,
                    payload={"status": "advancing"},
                    recorded_at=datetime.now(UTC),
                )
            )
            if marker.record is None:
                raise ValueError("workflow_queue_advance_marker_failed")
        payload = advance_queued_recipe(
            plan=plan,
            registry=get_default_workflow_recipe_registry(),
            queue=queue,
            state_store=state,
            invoke_tool=invoke,
            operation_authorizer=authorize_operation,
            limit=dispatch_limit,
            reconcile_only=prior is not None,
            observe_only=observe_only,
        )
        payload["continuation_request_ref"] = consumed_token
    try:
        state.compare_and_set(
            DurableStateWriteRequest(
                key=key,
                schema_ref="chem_compute_campaign.recipe_advance.v1",
                expected_revision=prior.revision if prior else 1,
                payload={"outcome": payload},
                recorded_at=datetime.now(UTC),
            )
        )
        store.write_receipt(plan["plan_id"], payload)
    except (ValueError, OSError, TypeError) as exc:
        return {
            **payload,
            "status": "blocked",
            "execution_outcome": payload["status"],
            "blockers": [*payload.get("blockers", []), "research_receipt_persistence_failed"],
            "plan_persistence": _research_persistence_error(exc),
            "next_action": "队列已保存真实执行状态;先对账,不要重新提交。",
            "needs_user_intervention": True,
        }
    return {
        **payload,
        **{
            key: value
            for key, value in {
                "objective_ref": saved.get("objective_ref"),
                "branch_ref": (saved.get("planning_context") or {}).get("branch_ref"),
            }.items() if value is not None
        },
        "plan": _research_plan_view(plan),
        "plan_persistence": {"status": "saved", "recoverable": True},
    }


def _run_persisted_research(
    store, plan: JsonDict, request, *, previous=None, dispatch_limit: int = 1,
    reused_analyses=(),
) -> JsonDict:
    if plan.get("execution_backend") == "queue":
        return _run_queued_research(store, plan, dispatch_limit=dispatch_limit)
    from chem_compute_campaign.autonomous_orchestration import (
        continue_autonomous_research,
        orchestrate_autonomous_research,
    )
    from chem_compute_campaign.workflow_recipe_registry import get_default_workflow_recipe_registry

    recipe_registry = get_default_workflow_recipe_registry()
    saved = store.read(plan["plan_id"]) or plan
    if (revision := _revised_research_scope(store, saved)) is not None:
        return revision

    plan_id = plan["plan_id"]
    marker = {
        "status": "executing",
        "plan_id": plan_id,
        "completed_steps": [step.model_dump(mode="json") for step in previous.completed_steps]
        if previous
        else [step.model_dump(mode="json") for step in reused_analyses],
        "current_stage": previous.current_stage if previous else None,
        "next_action": "正在推进;进程中断后先对账,禁止自动重放。",
    }
    # This write must succeed before creating or invoking any operation.
    store.write_receipt(plan_id, marker)
    tools = build_tools("compute")
    side_effects = False

    def invoke_project_tool(tool_name: str, tool_arguments: dict[str, Any]) -> JsonDict:
        nonlocal side_effects
        _research_validate_arguments_scope(tool_arguments, store.project_root)
        tool_arguments = _research_bind_task(plan, tool_name, tool_arguments)
        if tool_name in _NEW_COMPUTE_TOOLS and (
            revision := _revised_research_scope(store, saved, tool_arguments.get("branch_ref"))
        ) is not None:
            return revision
        if "project_root" in tools[tool_name].input_schema.get("properties", {}):
            tool_arguments = {**tool_arguments, "project_root": str(store.project_root)}
        result = invoke_mcp_tool(
            "compute",
            tool_name,
            tools,
            tool_arguments,
            execution_mode=active_execution_mode() or configured_execution_mode(),
        )
        payload = result.get("payload")
        if isinstance(payload, dict):
            side_effects |= (
                payload.get("side_effects_executed") is True
                or payload.get("mutating_side_effects_executed") is True
            )
        if result.get("call_status") != "ok":
            error = dict(result.get("error") or {})
            return {
                "status": result.get("result_status") or "failed",
                "blockers": [error.get("code") or "project_tool_call_failed"],
                "details": error.get("details") or {},
            }
        return dict(payload) if isinstance(payload, dict) else {"status": "unknown"}

    receipt = (
        continue_autonomous_research(
            request, previous, invoke_project_tool, recipe_registry=recipe_registry
        )
        if previous
        else orchestrate_autonomous_research(
            request,
            invoke_project_tool,
            plan_id=plan_id,
            initial_completed_steps=reused_analyses,
            recipe_registry=recipe_registry,
        )
    )
    compact = {
        **receipt.model_dump(mode="json"),
        "side_effects_executed": side_effects,
        "can_promote_to_success": False,
        "publication_ready": False,
    }
    if reused_analyses:
        # Seeding the executor with a subset must not reorder the returned batch.
        from chem_compute_campaign.autonomous_orchestration import _topological_order

        order = {step.step_id: i for i, step in enumerate(_topological_order(request.steps))}
        compact["completed_steps"].sort(key=lambda row: order[row["step_id"]])
        compact["reused_analysis_steps"] = [step.step_id for step in reused_analyses]
    payload = {**compact, "plan": _research_plan_view(plan)}
    try:
        store.write_receipt(plan_id, compact)
    except (ValueError, OSError, TypeError) as exc:
        # Keep the on-disk executing marker. The returned outcome is evidence,
        # not permission to replay operations whose final save failed.
        return {
            **payload,
            **_research_blocked(
                "research_receipt_persistence_failed",
                plan=_research_plan_view(plan),
                receipt=compact,
            ),
            "execution_outcome": receipt.status,
            "side_effects_executed": side_effects,
            "next_action": "工具已调用,但保存回执失败;先核对现有作业,不要重新提交。",
            "plan_persistence": _research_persistence_error(exc),
        }
    payload["plan_persistence"] = {"status": "saved", "recoverable": True}
    return payload


def compare_local_conformers(root: str, arguments: JsonDict, receipt: JsonDict) -> JsonDict:
    """Derive a paired Gibbs comparison from two verified local parser receipts."""
    from chem_compute_campaign.autonomous_analysis_scope import conformer_conditions_match
    from chem_compute_campaign.research_goal_classification import (
        _conformer_thermal_excluded,
        _positive_goal,
    )

    scope = arguments["available_resources"]
    sources = scope["local_outputs"]
    base = {"status": "blocked", "scientifically_qualified": False}
    if receipt["status"] != "completed" or len(receipt["completed_steps"]) != 2:
        return {**base, "blockers": ["both_conformer_logs_required"]}
    if _conformer_thermal_excluded(_positive_goal(arguments["research_question"])):
        return {**base, "blockers": ["thermal_comparison_excluded"]}
    engine = receipt["completed_steps"][0]["result"].get("engine")
    allowed = {"method", "basis", "temperature_k", "environment", "reference",
               "target", "species", "spin_tolerance", "ensemble_only"}
    if engine == "orca":
        allowed.add("select_thermal_by_temperature")
    params = scope.get("parameters")
    if (not isinstance(params, dict) or not isinstance(params.get("species"), dict)
            or len(params["species"]) != 1 or set(params) - allowed):
        return {**base, "blockers": ["single_species_ensemble_parameters_required"]}
    name, species = next(iter(params["species"].items()))
    if (not isinstance(species, dict) or set(species) - {
            "smiles", "charge", "multiplicity", "atomnos", "role", "rmsd_angstrom", "isotope_masses_amu"
    } or params.get("ensemble_only", True) is not True):
        return {**base, "blockers": ["unbound_minimum_species_required"]}
    temperature = params.get("temperature_k")
    if (params.get("environment") != "gas" or params.get("reference") != "1atm"
            or params.get("target") != "1atm" or type(temperature) not in (int, float)
            or scope.get("temperature_k", temperature) != temperature
            or scope.get("pressure_atm", 1) != 1
            or not conformer_conditions_match(arguments["research_question"], temperature, 1.0)):
        return {**base, "blockers": ["conformer_settings_conflict"],
                "next_action": "先对照原问题核对 parameters.temperature_k、气相和 1 atm 参考态。"
                               "仅更正误填的分析参数,不要为匹配日志改变研究条件或重投计算。"}

    members = []
    for step in receipt["completed_steps"]:
        result = step["result"]
        identities = result.get("output_identity") or {}
        task = step["step_id"]
        if (task not in sources or result.get("task_id") != task or not result.get("output_parsed")
                or not result.get("integrity_passed") or len(identities) != 1
                or not result.get("analysis_id") or result.get("engine") != engine
                or result.get("recording_error") or result.get("persistence_status") == "failed"):
            return {**base, "blockers": ["conformer_log_identity_required"]}
        # Unit degeneracy counts each individual structure once. Do not
        # report populations or infer any physical degeneracies from files.
        members.append(dict(task_id=task, analysis_id=result["analysis_id"], path=sources[task], degeneracy=1,
                            expected_sha256=next(iter(identities.values()))["sha256"]))
    invocation = invoke_mcp_tool(
        "visualization", "visualization_molecular_analysis", build_tools("visualization"),
        {"project_root": str(root), "operation": "reaction_free_energies", "engine": engine,
         "parameters": {**params, "ensemble_only": True,
                        "species": {name: {**species, "conformers": members}}}},
        execution_mode=active_execution_mode() or configured_execution_mode(),
    )
    payload = invocation.get("payload") or {}
    report = payload.get("result") or {}
    rows = report.get("conformers") or []
    if report.get("status") != "complete" or len(rows) != 2:
        failures = {
            member["task_id"]: row["reason"] for member, row in zip(members, rows, strict=False)
            if row.get("reason")
        }
        review = _comparison_review(receipt["completed_steps"], rows, params, failures)
        return {**base, **review, "rejected": failures, "blockers": list(dict.fromkeys(failures.values())) or payload.get("blockers")
                or [(invocation.get("error") or {}).get("code", "conformer_comparison_incomplete")]}
    ranking = sorted(rows, key=lambda row: row["relative_g_kj_mol"])
    fields: tuple[str, ...] = ("task_id", "task_analysis_id", "path", "sha256", "segment_index",
              "g_hartree", "relative_g_kj_mol")
    if params.get("select_thermal_by_temperature") is True:
        fields += ("thermal_block", "observed_temperature_k", "observed_pressure_atm")
    return {
        **base, "status": "complete", "analysis_id": report["analysis_id"],
        "conditions": report["conditions"], "species": name, "engine": engine,
        "tied": ranking[0]["relative_g_kj_mol"] == ranking[1]["relative_g_kj_mol"],
        "ranking": [{k: row[k] for k in fields} for row in ranking],
    }


def _comparison_review(steps, rows, params, failures) -> JsonDict:
    """Expose existing source evidence, not a fallback ranking or permission to run."""
    if not failures or len(rows) != len(steps):
        return {}
    target = params["temperature_k"]
    evidence = {}
    mode_sources = []
    for step, row in zip(steps, rows, strict=True):
        result = step["result"]
        parsed = result["analysis_result"]
        thermal = parsed.get("thermochemistry") or {}
        modes = parsed.get("vibrations") or {}
        evidence[step["step_id"]] = {
            "analysis_id": result["analysis_id"],
            "sha256": next(iter(result["output_identity"].values()))["sha256"],
            **{k: thermal[k] for k in ("printed_temperatures_k", "temperature_inventory_reason",
                                       "temperature_kelvin", "pressure_atm") if k in thermal},
            **{k: row[k] for k in ("observed_temperature_k", "observed_pressure_atm", "thermal_block")
               if k in row},
            "vibrations": {k: modes[k] for k in ("status", "reason", "frequency_count") if k in modes},
        }
        if failures.get(step["step_id"]) == "stationary_point_modes_invalid":
            # Use the checked frequency inventory, not the optimizer's mode count.
            witness = evidence[step["step_id"]]
            witness["vibrations"].update({k: row[k] for k in ("expected_mode_count", "imaginary_modes") if k in row})
            if row.get("imaginary_modes") and result["engine"] in {"gaussian", "orca"}:
                mode_sources.append(dict(task_id=step["step_id"], analysis_id=witness["analysis_id"],
                                         expected_sha256=witness["sha256"], segment_index=row["segment_index"],
                                         level="SCF" if result["engine"] == "gaussian" else "FINAL"))
    review: JsonDict = {"requested_temperature_k": target, "requested_pressure_atm": 1,
                        "source_evidence": evidence}
    reasons = set(failures.values())
    if "orca_single_vibrational_block_required" in reasons:
        review["next_action"] = (
            "核对被拒构象的原始频率段和优化终态,先查是否另有完整频率输出。"
            "只有确认未做频率计算后才评估补算,不要重投优化。"
        )
    elif any(item.get("temperature_inventory_reason") for item in evidence.values()):
        review["next_action"] = (
            "温度表标记重复或无法核实。核对被拒构象的原始表头、温度行和频率段,不要按表序选择或重投。"
        )
    elif (reasons <= {"orca_thermal_temperature_mismatch", "orca_single_thermal_block_required"}
          and "select_thermal_by_temperature" not in params
          and all(sum(abs(t - target) <= .001 for t in item.get("printed_temperatures_k", [])) == 1
                  and item["vibrations"].get("status") == "available" for item in evidence.values())):
        review["parameters_patch"] = {"select_thermal_by_temperature": True}
        review["next_action"] = (
            f"两份日志均已列出 {target} K。核对来源后仅将 parameters_patch 合入 available_resources.parameters,"
            "用原问题和原日志重读。仍需核对压力、方法及驻点,无需重投计算。"
        )
    elif reasons & {"temperature_or_reference_pressure_mismatch", "orca_unique_matching_thermal_temperature_required",
                    "orca_thermal_temperature_mismatch", "orca_single_thermal_block_required",
                    "gaussian_single_thermal_block_required"}:
        review["next_action"] = (
            f"对照 source_evidence 查找被拒构象在 {target} K、1 atm 下的原始热化学表,不要用其他温度替代。"
            "若确无匹配表,先评估能否用已有频率数据补热化学分析,不要直接重投计算。"
        )
    if mode_sources:
        review["imaginary_review_request"] = {
            "operation": "output_summaries",
            "parameters": {"sources": mode_sources, "imaginary_review": True, "detail": "compact"},
        }
        review["next_action"] = review.get("next_action", "") + (
            "用 visualization_molecular_analysis 调用 imaginary_review_request 复核虚频。"
            "先看 leading_atoms 和 vibration_request 的振型;无位移时先找回配套数据。"
            "若目标是极小值且振型适合调整,用 mode_extrema 导出正负位移,同条件优化后再验频。"
            "虚频本身不能证明过渡态。"
        )
    return review
