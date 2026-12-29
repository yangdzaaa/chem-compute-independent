"""Research project scope and nonexecution response values."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from chem_mcp_shared import JsonDict


def _research_blocked(
    reason: str,
    *,
    plan: JsonDict | None = None,
    receipt: JsonDict | None = None,
) -> JsonDict:
    plan_payload = plan if isinstance(plan, dict) else {}
    receipt_payload = receipt if isinstance(receipt, dict) else {}
    plan_id = receipt_payload.get("plan_id") or plan_payload.get("plan_id")
    information_requests = list(
        receipt_payload.get("information_requests") or plan_payload.get("needs_information") or []
    )
    blockers = list(receipt_payload.get("blockers") or [])
    if reason not in blockers:
        blockers.append(reason)
    return {
        "status": "blocked",
        "blockers": blockers,
        "plan": plan,
        "plan_id": plan_id,
        "planning_status": plan_payload.get("planning_status"),
        "execution_skipped_reason": reason,
        "failure_reason": reason,
        "next_action": "核对已保存的研究计划和当前作业状态后继续,不要重复提交。",
        "side_effects_executed": False,
        "can_promote_to_success": False,
        "publication_ready": False,
        "information_requests": information_requests,
        "clarification_requests": list(plan_payload.get("clarification_requests") or []),
        "current_stage": receipt_payload.get("current_stage"),
        "waiting_stages": list(receipt_payload.get("waiting_stages") or []),
        "failed_steps": list(receipt_payload.get("failed_steps") or []),
        "skipped_steps": list(receipt_payload.get("skipped_steps") or []),
        "needs_continuation": False,
        "needs_user_intervention": True,
        "resume_token": None,
        "qualification_ceiling": receipt_payload.get("qualification_ceiling", "not_qualified"),
    }


def _declared_root(value: object) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("research_project_root_required")
    try:
        path = Path(value).expanduser()
    except RuntimeError as exc:
        raise ValueError("project_root_invalid") from exc
    if path.is_symlink():
        raise ValueError("project_root_invalid")
    return path.resolve()


def _research_project_root(arguments: JsonDict) -> str:
    resources = arguments.get("available_resources", {})
    if not isinstance(resources, dict):
        raise ValueError("available_resources_invalid")
    # Explicit empty or malformed declarations cannot fall through to a
    # different project inherited from the server process.
    declared = [source[key] for source, key in (
        (arguments, "project_root"), (resources, "project_root"), (resources, "workspace_root"),
    ) if key in source]
    if not declared:
        declared = [os.environ.get("CHEM_COMPUTE_PROJECT_ROOT") or ""]
    if len({_declared_root(value) for value in declared}) != 1:
        raise ValueError("research_project_root_conflict")
    return str(declared[0])


def _research_persistence_error(exc: Exception) -> JsonDict:
    return {"status": "failed", "recoverable": False, "error": type(exc).__name__}


def _research_plan_view(plan: JsonDict) -> JsonDict:
    return {key: value for key, value in plan.items() if key != "latest_receipt"}


def _research_nonexecution_metadata(plan: JsonDict, *, execute_requested: bool) -> JsonDict:
    """Explain why a derived plan was returned without dispatching a project tool."""
    from chem_compute_campaign.research_goal_classification import preview_only, submission_conflict

    needs_information = list(plan.get("needs_information") or [])
    blockers = list(plan.get("blockers") or [])
    question = str(plan.get("research_question") or "")
    if blockers:
        reason = "blocked"
        next_action = "先处理 blockers 中的阻塞项,再重新生成研究计划;当前没有调用项目工具。"
    elif "read_only_request_excludes_execution" in needs_information:
        reason = "needs_information"
        next_action = (
            "当前指令限制执行。本次未派发任务,没有生成续做令牌。可以只读查看已有回执。"
            "若执行范围已改变,请先核对已有作业并按新指令重新规划。"
        )
    elif needs_information:
        reason = "needs_information"
        next_action = (
            "补充 information_requests 中列出的信息后重新调用科研入口;"
            "当前没有调用项目工具,也没有生成可继续执行的 resume_token。"
        )
    elif preview_only(question) or submission_conflict(question, None):
        reason = "preview_only"
        next_action = "已按要求仅生成预览。若要执行, 请另行明确要执行的步骤并重新生成计划。"
    elif execute_requested:
        reason = "execution_not_started"
        next_action = "计划尚未进入执行阶段;先核对已保存计划和资源范围,再决定是否重新执行。"
    else:
        reason = "preview_only"
        next_action = "这是只读计划预览;确认资源和输入后以 execute=true 重新调用科研入口。"
    return {
        "plan_id": plan.get("plan_id"),
        "planning_status": plan.get("planning_status"),
        "execution_skipped_reason": reason,
        "next_action": next_action,
        "clarification_requests": list(plan.get("clarification_requests") or []),
        "resume_token": None,
        "needs_continuation": False,
        "can_promote_to_success": False,
        "publication_ready": False,
    }


def _research_local_output_identity(arguments: JsonDict, root: Path) -> JsonDict:
    """Recheck local parser inputs on a cache hit. Never read paths from a saved receipt."""
    from chem_compute_ops.project_execution import file_identity
    from mcp_project_context import _project_facade_resolve_local_path
    from mcp_vasp_parse import local_vasp_output_names

    field = "log_path" if arguments["engine"] in {"gaussian", "orca"} else "vasp_output_dir"
    path, problem = _project_facade_resolve_local_path(
        arguments.get(field), project_root=root, field=field
    )
    if problem or path is None:
        raise ValueError("analysis_source_outside_project")
    if field == "log_path":
        return {path.name: file_identity(path)}
    names = local_vasp_output_names(
        path, neb=arguments.get("analysis_kind") == "neb", parser=arguments.get("parser")
    )
    if len(names) > 1024:
        raise ValueError("neb_output_artifact_names_invalid")
    identity = {}
    for name in names:
        source = path / name
        if source.parent.is_symlink():
            raise ValueError("output_symlink_forbidden")
        if source.exists() or source.is_symlink():
            identity[name] = file_identity(source)
    if not identity:
        raise ValueError("output_parser_source_missing")
    return identity


def _research_validate_arguments_scope(arguments: JsonDict, root: Path) -> None:
    if "project_root" in arguments and _declared_root(arguments["project_root"]) != root:
        raise ValueError("research_project_root_conflict")


def _research_validate_step_scope(steps: list[Any], project_root: str) -> None:
    root = Path(project_root).expanduser().resolve()
    for step in steps:
        _research_validate_arguments_scope(step.arguments, root)


def _research_contains_redacted(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_research_contains_redacted(item) for item in value.values())
    if isinstance(value, list):
        return any(_research_contains_redacted(item) for item in value)
    return isinstance(value, str) and "[redacted]" in value


def _research_bind_task(plan: JsonDict, tool_name: str, arguments: JsonDict) -> JsonDict:
    """Bind a local operation to its scientific question without granting authority."""
    if not plan.get("objective_ref") or tool_name not in {
        "chem_compute_project_prepare", "chem_compute_project_submit",
        "chem_compute_project_status", "chem_compute_project_collect", "chem_compute_project_analyze",
    }:
        return arguments
    branches = (plan.get("scope_manifest") or {}).get("branches") or []
    ref = arguments.get("branch_ref") or (plan.get("planning_context") or {}).get("branch_ref")
    if not ref and len(branches) == 1:
        ref = branches[0]["branch_ref"]
    branch = next((branch for branch in branches if branch["branch_ref"] == ref), None)
    if branch is None:
        raise ValueError("research_step_branch_binding_required")
    expected = {"objective_ref": plan["objective_ref"], "branch_ref": ref,
                "research_question_ref": branch["research_question_ref"]}
    if any(arguments.get(key) and arguments[key] != value for key, value in expected.items()):
        raise ValueError("research_step_branch_binding_mismatch")
    return {**arguments, **expected}


def _revised_research_scope(
    store: Any, plan: JsonDict, branch_ref: str | None = None, *, require_same_goal: bool = False,
) -> JsonDict | None:
    """Check the saved scientific scope before dispatching another stage."""
    from chem_compute_campaign.research_goal_classification import research_execution_conflict

    objective_ref = plan.get("objective_ref")
    if not objective_ref:
        return None
    objective = store.read_objective(objective_ref)
    saved = plan.get("scope_manifest") or {}
    scope = (objective or {}).get("scope_manifest") or {}
    branch_ref = branch_ref or (plan.get("planning_context") or {}).get("branch_ref")

    def branch_scope(manifest: JsonDict) -> JsonDict:
        if not branch_ref:
            return manifest
        return {
            **manifest,
            "branches": [item for item in manifest.get("branches", []) if item["branch_ref"] == branch_ref],
        }

    reason = None
    if objective is None:
        reason = "research_objective_missing"
    elif branch_ref and (objective["branch_states"].get(branch_ref) or {}).get("status") == "deferred":
        reason = "research_plan_branch_deferred"
    elif (require_same_goal and saved != scope) or branch_scope(saved) != branch_scope(scope):
        reason = "research_plan_scope_revised"
    elif plan.get("goal_revision") != objective["goal_revision"] and (
        require_same_goal or not branch_ref or saved == scope
        or research_execution_conflict(objective["user_goal_text"])
    ):
        # Only a localized change to sibling branches can leave this branch
        # runnable after a goal revision. Reusing the entire old manifest
        # does not demonstrate which branch the user changed.
        reason = "research_plan_scope_revised"
    if reason is None:
        return None
    latest = plan.get("latest_receipt") or {}
    return {
        **_research_blocked(reason, plan=_research_plan_view(plan)),
        "objective_ref": objective_ref,
        "branch_ref": branch_ref,
        "plan_goal_revision": plan.get("goal_revision"),
        "current_goal_revision": (objective or {}).get("goal_revision"),
        "stage_bindings": latest.get("stage_bindings", []),
        "next_action_handoffs": latest.get("next_action_handoffs", []),
        "next_action": "请核对已保存的任务与作业回执。后续派发需要按当前目标建立修订计划。",
    }
