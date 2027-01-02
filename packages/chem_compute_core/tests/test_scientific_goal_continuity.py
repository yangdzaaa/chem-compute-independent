"""Continuity acceptance uses temporary projects and never dispatches chemistry."""

# ruff: noqa: RUF001 -- User punctuation must survive the canonical round trip.
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from chem_compute_ops.research_plan_store import (
    MAX_GOAL_BYTES,
    ResearchPlanStore,
    ResearchPlanStoreError,
)

pytest_plugins = ["test_project_execution_flow"]

GOAL_A = (
    "证明ED-Zn-1催化剂相比对比催化剂Ni能够稳定苯乙基自由基中间体状态，"
    "使其与环己基自由基产生速率相匹配最终实现高产率的交叉偶联；"
    "检验自由基形成、供给、消耗与竞争路径，允许证据反对初始解释。"
    " Compare both catalysts under the same conditions and preserve all unanswered questions."
)
GOAL_B = "对比Zn Fe Ni Pb Cu Sn Al 的金属箔对底物的吸附以及脱卤性能，以及加入 Zn Ni的脱卤到偶联的整个路径计算"


def manifest_a():
    return {
        "comparisons": ["ED-Zn-1", "Ni"],
        "causal_relationships": [
            "苯乙基自由基稳定性 -> 环己基自由基供给/消耗 -> 交叉偶联与竞争路径 -> 高产率机理解释"
        ],
        "branches": [
            {
                "branch_ref": name,
                "research_question_ref": "question." + name,
                "question": question,
                "depth": "mechanism",
                "required": True,
            }
            for name, question in [
                ("stability", "比较苯乙基自由基稳定性"),
                ("supply", "环己基自由基形成、供给和消耗"),
                ("competition", "交叉偶联与竞争去向"),
                ("yield", "高产率机理解释"),
            ]
        ],
        "uncovered_scope": ["自由基供给/消耗的动力学与竞争路径尚未由局部能力覆盖"],
        "blocking_unknowns": ["ED-Zn-1结构、底物身份、电子态、溶剂及实验条件缺失"],
        "exclusions": [],
    }


def manifest_b():
    return {
        "branches": [
            {
                "branch_ref": "screen",
                "research_question_ref": "question.screen",
                "question": "七金属吸附和脱卤比较",
                "materials": ["Zn", "Fe", "Ni", "Pb", "Cu", "Sn", "Al"],
                "depth": "screening",
                "required": True,
            },
            {
                "branch_ref": "path",
                "research_question_ref": "question.path",
                "question": "Zn/Ni脱卤到偶联完整路径",
                "materials": ["Zn", "Ni"],
                "depth": "full_path",
                "required": True,
            },
        ],
        "uncovered_scope": ["脱卤和偶联路径不能被吸附路线替代"],
        "blocking_unknowns": ["晶面、结构、底物和条件待确认"],
    }


def test_adsorption_screening_and_follow_up_mechanism_both_have_routes(tmp_path):
    server = load_chem_mcp_server()
    result = server.chem_compute_research_orchestrate({
        "project_root": str(tmp_path), "research_question": GOAL_B,
        "materials": ["Zn", "Fe", "Ni", "Pb", "Cu", "Sn", "Al"],
        "available_resources": {"project_root": str(tmp_path)}, "scope_manifest": manifest_b(),
        "execute": False,
    })
    plan = result["plan"]
    assert set(plan["research_task_kinds"]) == {"surface_adsorption", "reaction_mechanism"}
    routes = {item["task_family"]: item for item in plan["route_candidates"]}
    assert routes["reaction_mechanism"]["workflow_type"] == "reaction_path_preview"
    assert "parameter.reaction.reference_states" in routes["reaction_mechanism"]["parameter_decision_candidates"]
    assert plan["scope_manifest"]["branches"] == manifest_b()["branches"]
    assert "execution_route_unavailable:reaction_mechanism" in plan["needs_information"]


def capture(root, goal=GOAL_A, manifest=None):
    return load_chem_mcp_server().chem_compute_research_orchestrate(
        {
            "project_root": str(root),
            "research_question": goal,
            "available_resources": {"project_root": str(root)},
            "scope_manifest": manifest if manifest is not None else manifest_a(),
            "user_goal_summary": "比较催化剂并解释完整机理",
            "execute": False,
        }
    )


def test_long_goal_is_canonical_before_any_task(tmp_path):
    assert len(GOAL_A) > 160
    result = capture(tmp_path)
    objective_ref = result["objective_ref"]
    objective = ResearchPlanStore(tmp_path).read_objective(objective_ref)
    assert objective["user_goal_text"] == GOAL_A
    assert objective["goal_revision"] == 1
    assert objective["active_plan_id"] == result["plan"]["plan_id"]
    assert objective["scope_manifest"] == manifest_a()


@pytest.mark.parametrize("goal,manifest", [(GOAL_A, manifest_a()), (GOAL_B, manifest_b())])
def test_route_classification_never_shrinks_scope(tmp_path, goal, manifest):
    result = capture(tmp_path, goal, manifest)
    plan = result["plan"]
    assert plan["scope_manifest"] == manifest
    assert plan["uncovered_scope"] == manifest["uncovered_scope"]
    assert plan["research_question"] == goal
    assert len(
        ResearchPlanStore(tmp_path).read_objective(result["objective_ref"])["branch_states"]
    ) == len(manifest["branches"])


def test_new_session_reads_only_explicit_objective_without_dispatch(tmp_path, monkeypatch):
    first = capture(tmp_path)
    second = capture(tmp_path, GOAL_B, manifest_b())
    monkeypatch.setattr(
        load_mcp_module("mcp_research_execution"),
        "invoke_mcp_tool",
        lambda *a, **k: pytest.fail("recovery dispatched a tool"),
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = load_chem_mcp_server().chem_compute_research_list_plans(
        {
            "project_root": str(tmp_path),
            "objective_ref": first["objective_ref"],
        }
    )
    assert result["objective"]["user_goal_text"] == GOAL_A
    assert all(p["objective_ref"] == first["objective_ref"] for p in result["plans"])
    assert second["objective_ref"] != first["objective_ref"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_compact_keeps_objective_and_task_identity(project, monkeypatch):
    from chem_compute_ops.project_task_store import save_task_event

    server, args, _ = project
    goal = capture(args["project_root"])
    from chem_compute_ops.project_task_store import task_integrations_scope
    from project_background import sdk_monitor_thread_binding
    from project_host import mcp_task_integrations

    with (
        sdk_monitor_thread_binding("continuity-session"),
        task_integrations_scope(mcp_task_integrations()),
    ):
        save_task_event(
            {
                **args,
                "objective_ref": goal["objective_ref"],
                "branch_ref": "stability",
                "research_question_ref": "question.stability",
            },
            action="submit",
            result={"status": "submitted", "job_id": "123"},
        )
    response = server.build_tools("compute")["chem_compute_project_tasks"].handler(
        {**args, "view": "compact", "session_id": "continuity-session"}
    )
    context = response["hookSpecificOutput"]["additionalContext"]
    assert goal["objective_ref"] in context
    assert "user_goal_summary" in context and "branch_counts" in context
    assert args["task_id"] in context and "123" in context
    assert "observe_existing_jobs" in context
    assert GOAL_A not in json.dumps(response, ensure_ascii=False)


def test_goal_limit_is_utf8_bytes_and_never_truncates(tmp_path):
    store = ResearchPlanStore(tmp_path)
    text = "中" * (MAX_GOAL_BYTES // 3)
    objective = store.capture_objective(text)
    assert store.read_objective(objective["objective_ref"])["user_goal_text"] == text
    with pytest.raises(ResearchPlanStoreError, match="research_goal_too_large"):
        store.capture_objective(text + "中")
    assert len(store.list_objectives()) == 1


def test_user_revision_and_agent_scope_have_separate_history(tmp_path):
    first = capture(tmp_path)
    store = ResearchPlanStore(tmp_path)
    ref = first["objective_ref"]
    revised = store.update_objective(
        ref, user_goal_text=GOAL_A + " 本轮暂缓高产率解释。", source="user_message:revision-2"
    )
    assert revised["goal_revision"] == 2
    assert revised["goal_history"][0]["user_goal_text"] == GOAL_A
    assert revised["goal_history"][1]["source"] == "user_message:revision-2"
    before_text = revised["user_goal_text"]
    interpreted = store.update_objective(ref, scope_manifest=manifest_a())
    assert interpreted["user_goal_text"] == before_text
    assert interpreted["goal_revision"] == 2
    assert interpreted["scope_history"]


def test_defer_one_branch_preserves_other_branches_and_original_goal(tmp_path):
    goal = capture(tmp_path, GOAL_B, manifest_b())
    store = ResearchPlanStore(tmp_path)
    before = store.read_objective(goal["objective_ref"])
    result = load_chem_mcp_server().chem_compute_research_orchestrate(
        {
            "project_root": str(tmp_path),
            "objective_ref": goal["objective_ref"],
            "research_question": GOAL_B,
            "objective_update_only": True,
            "execute": False,
            "branch_updates": [
                {
                    "branch_ref": "path",
                    "research_question_ref": "question.path",
                    "status": "deferred",
                    "source": "user",
                    "reason": "本轮暂缓深入路径",
                }
            ],
        }
    )
    assert result["status"] == "saved"
    after = store.read_objective(goal["objective_ref"])
    assert after["branch_states"]["screen"] == before["branch_states"]["screen"]
    assert after["branch_states"]["path"]["status"] == "deferred"
    assert after["user_goal_text"] == before["user_goal_text"]
    assert after["scope_manifest"] == before["scope_manifest"]


@pytest.mark.parametrize(
    "action,result",
    [
        ("status", {"status": "completed", "scheduler_terminal_confirmed": True}),
        ("collect", {"status": "collected"}),
        ("analyze", {"status": "ok", "analysis_id": "analysis." + "a" * 64}),
        ("assess", {"status": "accepted", "scientific_qualification_passed": True}),
    ],
)
def test_local_result_links_only_its_question_and_cannot_close_objective(project, action, result):
    from chem_compute_ops.project_task_store import (
        latest_task,
        read_task_authority,
        save_task_event,
    )

    _, args, _ = project
    first = capture(args["project_root"])
    bound = {
        **args,
        "objective_ref": first["objective_ref"],
        "branch_ref": "stability",
        "research_question_ref": "question.stability",
    }
    reference = save_task_event(bound, action=action, result={**result, "job_id": "123"})
    task = latest_task(args)
    assert task["objective_ref"] == first["objective_ref"]
    assert "user_goal_text" not in json.dumps(read_task_authority(args), ensure_ascii=False)
    assert GOAL_A not in json.dumps(task, ensure_ascii=False)
    objective = ResearchPlanStore(args["project_root"]).read_objective(first["objective_ref"])
    evidence = objective["branch_states"]["stability"]["task_evidence"][args["task_id"]]
    assert evidence["record_ref"] == reference
    assert evidence["research_question_ref"] == "question.stability"
    assert objective["branch_states"]["supply"]["status"] == "pending"
    assert objective["branch_states"]["stability"]["status"] != "answered"
    assert objective["objective_status"] == "active"


def test_completion_requires_answers_user_deferrals_and_covered_scope(tmp_path):
    goal = capture(tmp_path, GOAL_B, manifest_b())
    store = ResearchPlanStore(tmp_path)
    ref = goal["objective_ref"]
    with pytest.raises(ResearchPlanStoreError, match="research_objective_unanswered_scope"):
        store.update_objective(ref, complete=True)
    updates = [
        {
            "branch_ref": "screen",
            "research_question_ref": "question.screen",
            "status": "answered",
            "evidence_refs": ["fixture:evidence"],
            "conclusion": "初始假设被反驳",
            "remaining_gaps": [],
        },
        {
            "branch_ref": "path",
            "research_question_ref": "question.path",
            "status": "deferred",
            "source": "user",
            "reason": "用户本轮暂缓深入研究",
        },
    ]
    store.update_objective(ref, branch_updates=updates)
    with pytest.raises(ResearchPlanStoreError, match="research_objective_unanswered_scope"):
        store.update_objective(ref, complete=True)
    scope = manifest_b()
    scope["uncovered_scope"] = []
    scope["blocking_unknowns"] = []
    completed = store.update_objective(ref, scope_manifest=scope, complete=True)
    assert completed["objective_status"] == "completed"
    reopened = store.update_objective(
        ref, user_goal_text=GOAL_B + " 补充新的比较条件。", source="user:next"
    )
    assert reopened["objective_status"] == "active"


def test_answer_and_deferral_require_explicit_evidence_and_user_reason(tmp_path):
    first = capture(tmp_path)
    store = ResearchPlanStore(tmp_path)
    base = {"branch_ref": "stability", "research_question_ref": "question.stability"}
    for update, reason in [
        (
            {"status": "answered", "conclusion": "assumed"},
            "research_branch_answer_requires_evidence",
        ),
        (
            {"status": "deferred", "source": "agent", "reason": "unsupported"},
            "research_branch_deferral_requires_user_reason",
        ),
    ]:
        with pytest.raises(ResearchPlanStoreError, match=reason):
            store.update_objective(first["objective_ref"], branch_updates=[{**base, **update}])


def test_overview_rebuilds_goals_gaps_tasks_and_preserves_human_instructions(project):
    from chem_compute_ops.project_layout import update_overview
    from chem_compute_ops.project_task_store import save_task_event

    _, args, _ = project
    first = capture(args["project_root"], GOAL_B, manifest_b())
    save_task_event(
        {
            **args,
            "objective_ref": first["objective_ref"],
            "branch_ref": "screen",
            "research_question_ref": "question.screen",
        },
        action="submit",
        result={"status": "submitted", "job_id": "123"},
    )
    path = Path(args["project_root"]) / "00_项目概览.md"
    human = "人工新指令：本轮只观察现有作业，后续先读取本段。\n"
    path.write_text(human, encoding="utf-8")
    update_overview(args)
    first_projection = path.read_text(encoding="utf-8")
    assert first_projection.startswith(human)
    for value in (
        first["objective_ref"],
        "screening",
        "full_path",
        "吸附和脱卤",
        "Zn/Ni脱卤到偶联",
        "条件待确认",
        "123",
    ):
        assert value in first_projection
    path.write_text(human, encoding="utf-8")
    update_overview(args)
    assert path.read_text(encoding="utf-8") == first_projection


def test_uncertain_submission_recovery_is_read_only_and_recommends_reconcile(project, monkeypatch):
    from chem_compute_ops.project_task_store import save_task_event

    server, args, _ = project
    first = capture(args["project_root"])
    save_task_event(
        {
            **args,
            "objective_ref": first["objective_ref"],
            "branch_ref": "stability",
            "research_question_ref": "question.stability",
        },
        action="submit",
        result={"status": "blocked", "submission_uncertain": True},
    )
    monkeypatch.setattr(
        load_mcp_module("mcp_research_execution"),
        "invoke_mcp_tool",
        lambda *a, **k: pytest.fail("restore attempted to submit"),
    )
    recovered = server.chem_compute_research_list_plans(
        {"project_root": args["project_root"], "objective_ref": first["objective_ref"]}
    )
    assert recovered["tasks"][0]["next_action"] == "reconcile"
    assert recovered["objective"]["objective_status"] == "active"


def test_old_records_are_legacy_unbound_and_not_fabricated(tmp_path):
    from chem_compute_ops.project_task_store import task_recovery_card

    store = ResearchPlanStore(tmp_path)
    plan_id = "research-plan.legacy12345"
    store.write({"plan_id": plan_id, "research_question": "Historical plan"})
    assert store.read(plan_id)["objective_binding"] == "legacy_unbound"
    assert store.list_objectives() == []
    assert task_recovery_card({"task_id": "legacy"})["objective_binding"] == "legacy_unbound"


def test_scope_cannot_silently_drop_a_branch(tmp_path):
    first = capture(tmp_path)
    scope = deepcopy(manifest_a())
    scope["branches"].pop()
    with pytest.raises(ResearchPlanStoreError, match="branch_removal"):
        ResearchPlanStore(tmp_path).update_objective(first["objective_ref"], scope_manifest=scope)


def test_capture_original_words_then_interpret_before_first_task(tmp_path):
    store = ResearchPlanStore(tmp_path)
    first = store.capture_objective(GOAL_A)
    saved = store.update_objective(first["objective_ref"], scope_manifest=manifest_a())
    assert saved["user_goal_text"] == GOAL_A
    assert set(saved["branch_states"]) == {"stability", "supply", "competition", "yield"}


def test_task_goal_limit_fails_explicitly_and_legacy_text_still_recovers():
    from chem_compute_ops.project_task_store import _safe_task_intent, task_recovery_card

    with pytest.raises(ValueError, match="task_intent_goal_too_long_use_research_objective"):
        _safe_task_intent({"goal": GOAL_A})
    assert task_recovery_card({"task_intent": {"goal": GOAL_A}})["goal"] == GOAL_A


def test_user_edit_inside_overview_machine_block_is_never_overwritten(project):
    from chem_compute_ops.project_layout import update_overview

    _, args, _ = project
    capture(args["project_root"])
    path = Path(args["project_root"]) / "00_项目概览.md"
    edited = path.read_text(encoding="utf-8").replace(
        "## 科研目标", "用户新指令：先暂缓深入研究。\n## 科研目标"
    )
    path.write_text(edited, encoding="utf-8")
    with pytest.raises(ValueError, match="human_revision_requires_sync"):
        update_overview(args)
    assert path.read_text(encoding="utf-8") == edited


def test_unified_catalog_can_discover_canonical_objectives():
    tools = load_chem_mcp_server().build_tools("compute")
    assert {
        "chem_compute_research_list_plans",
        "chem_compute_research_orchestrate",
        "chem_compute_research_continue",
        "chem_compute_research_replan",
    } <= tools.keys()


def test_read_only_analysis_binds_to_its_question_without_copying_goal(tmp_path):
    first = capture(tmp_path)
    bind = load_mcp_module("mcp_research_context")._research_bind_task
    plan = first["plan"]
    arguments = {"task_id": "fixture-output", "branch_ref": "stability"}
    bound = bind(plan, "chem_compute_project_analyze", arguments)
    assert bound["objective_ref"] == first["objective_ref"]
    assert bound["research_question_ref"] == "question.stability"
    assert GOAL_A not in json.dumps(bound, ensure_ascii=False)
    with pytest.raises(ValueError, match="branch_binding_required"):
        bind(plan, "chem_compute_project_prepare", {"task_id": "unbound"})


def test_replanning_scope_keeps_objective_and_plan_lineage(tmp_path):
    first = capture(tmp_path)
    scope = manifest_a()
    scope["uncovered_scope"].append("新增证据审阅待办")
    second = load_chem_mcp_server().chem_compute_research_orchestrate(
        {
            "project_root": str(tmp_path),
            "objective_ref": first["objective_ref"],
            "research_question": GOAL_A,
            "scope_manifest": scope,
            "available_resources": {"project_root": str(tmp_path)},
            "execute": False,
        }
    )
    assert second["objective_ref"] == first["objective_ref"]
    assert second["plan"]["parent_plan_id"] == first["plan"]["plan_id"]
    assert second["plan"]["plan_id"] != first["plan"]["plan_id"]
    objective = ResearchPlanStore(tmp_path).read_objective(first["objective_ref"])
    assert len(objective["plan_refs"]) == 2
    assert objective["goal_revision"] == 1


def test_compact_retains_captured_goal_before_any_task(project):
    server, args, _ = project
    app = SimpleNamespace(request_context=SimpleNamespace(meta={"threadId": "goal-only.session"}))
    first = anyio.run(
        load_mcp_module("mcp_sdk_requests")._handle_sdk_call_tool,
        app,
        "compute",
        server.build_tools("compute"),
        "chem_compute_research_orchestrate",
        {
            "project_root": args["project_root"],
            "research_question": GOAL_A,
            "available_resources": {"project_root": args["project_root"]},
            "scope_manifest": manifest_a(),
            "execute": False,
        },
    ).structuredContent
    tool = server.build_tools("compute")["chem_compute_project_tasks"]
    response = tool.handler(
        {"project_root": args["project_root"], "view": "compact", "session_id": "goal-only.session"}
    )
    assert first["objective_ref"] in response["hookSpecificOutput"]["additionalContext"]
    assert "no_current_task" in response["hookSpecificOutput"]["additionalContext"]


def test_compact_does_not_report_older_batch_as_absent(project, monkeypatch):
    from chem_compute_ops.project_task_store import save_task_event, task_integrations_scope
    from chem_compute_ops.sqlite_durable_state_store import SqliteDurableStateStore
    from project_background import sdk_monitor_thread_binding
    from project_host import mcp_task_integrations

    server, args, _ = project
    session = "batch-reopen"
    root = args["project_root"]
    store = ResearchPlanStore(root)
    older, newer = [
        store.capture_objective(goal, scope_manifest=manifest_a(), session_id=session)["objective_ref"]
        for goal in ("first batch", "second batch")
    ]
    with sdk_monitor_thread_binding(session), task_integrations_scope(mcp_task_integrations()):
        for i in range(6):
            save_task_event(
                {**args, "task_id": f"task-{i}", "objective_ref": newer if i else older,
                 "branch_ref": "stability", "research_question_ref": "question.stability"},
                action="status",
                result={"status": "running", "job_id": str(110 + i), "logs": {"text": "z" * 32_768}},
            )

        other = Path(root).parent / "other"
        other.mkdir()
        save_task_event(
            {**args, "project_root": str(other), "task_id": "task-0"},
            action="status", result={"status": "failed", "job_id": "995"},
        )
    tool = server.build_tools("compute")["chem_compute_project_tasks"]
    reads = []
    original = ResearchPlanStore.read_objective

    def tracked(self, ref):
        reads.append(ref)
        return original(self, ref)

    with monkeypatch.context() as patch:
        patch.setattr(ResearchPlanStore, "read_objective", tracked)
        patch.setattr(SqliteDurableStateStore, "read", lambda *_: pytest.fail("redundant current lookup"))
        compact = tool.handler({"project_root": root, "view": "compact", "session_id": session})
    assert sorted(reads) == sorted([older, newer])
    context = compact["hookSpecificOutput"]["additionalContext"]
    assert "z" * 1024 not in context
    cards = json.loads(context.removeprefix("Chem Compute 持久任务恢复 "))
    assert [c["task_id"] for c in cards if "task_id" in c] == [f"task-{i}" for i in (5, 4, 3, 2)]
    (hidden,) = [c for c in cards if c["objective_ref"] == older]
    assert hidden["stage"] == "tasks_not_expanded"
    details = dict(hidden["objective_context"]["details"])
    assert details.pop("tool") == "chem_compute_research_list_plans"
    results = server.chem_compute_research_list_plans(details)
    assert [(t["task_id"], t["stage"]) for t in results["tasks"]] == [("task-0", "running")]
    second = tool.handler({"project_root": str(other), "view": "compact", "session_id": session})
    (other_card,) = json.loads(second["hookSpecificOutput"]["additionalContext"].removeprefix(
        "Chem Compute 持久任务恢复 "
    ))
    assert other_card["task_id"] == "task-0" and other_card["job_ids"] == ["995"]


def test_recover_research_without_an_id_keeps_ambiguous_goals_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    root = tmp_path / "project"
    root.mkdir()
    server = load_chem_mcp_server()
    name = "chem_compute_research_list_plans"

    def discover(query):
        result = server.chem_compute_list_tools({"query": query, "detail": "index"})
        return [item["name"] for item in result["tools"]]

    assert discover("继续昨天催化剂A、B的路径，C只做初筛")[0] == name
    assert discover("恢复上次研究目标")[0] == name
    for query in ("给催化剂做初筛", "研究催化剂的偶联路径", "昨天完成的作业哪些还没收回"):
        assert name not in discover(query)

    # Identical summaries are not a selection. Inspect each card's own original question.
    first = capture(root)
    second = capture(root, GOAL_B, manifest_b())
    listing = server.chem_compute_research_list_plans({"project_root": str(root)})
    cards = listing["objectives"]
    assert len(cards) == 2 and cards[0]["user_goal_summary"] == cards[1]["user_goal_summary"]
    assert not listing["side_effects_executed"]
    goals = {}
    for card in cards:
        details = dict(card["details"])
        assert details.pop("tool") == name
        result = server.chem_compute_research_list_plans(details)
        assert len(result["objectives"]) == 1
        assert not result["side_effects_executed"]
        goals[card["objective_ref"]] = result["objective"]["user_goal_text"]
    assert goals == {first["objective_ref"]: GOAL_A, second["objective_ref"]: GOAL_B}


def test_submission_uncertainty_survives_summary_and_session_compaction(project):
    from chem_compute_ops.project_task_store import (
        TaskIntegrations,
        save_task_event,
        task_integrations_scope,
    )

    server, args, _ = project
    read = server.build_tools("compute")["chem_compute_project_tasks"].handler
    scope = {"project_root": args["project_root"]}
    reason = "submission_connection_interrupted"

    def cards():
        summary = read(scope)["tasks"]
        context = read(dict(scope, view="compact", session_id="capture"))["hookSpecificOutput"]["additionalContext"]
        compact = json.loads(context.removeprefix("Chem Compute 持久任务恢复 "))
        return [{row["task_id"]: row for row in rows} for rows in (summary, compact)]

    with task_integrations_scope(TaskIntegrations(thread_identity=lambda: "capture")):
        save_task_event(dict(args, task_id="other"), action="prepare", result={"status": "planned"})
        save_task_event(args, action="submit", result={
            "status": "uncertain", "submission_uncertain": True, "blockers": [reason, "detail: /path"],
        })
        summary, compact = cards()
        key = args["task_id"]
        assert summary[key]["submission_state"] == "uncertain"
        assert compact[key]["next_call"]["tool"] == "chem_compute_project_reconcile"
        for rows in (summary, compact):
            row = rows[key]
            assert row["stage"] == "planned" and row["job_ids"] == []
            assert row["submission_uncertain"] and not row["retry_permitted"]
            assert row["next_action"] == "reconcile" and row["blockers"] == [reason]
            assert not rows["other"]["job_ids"] and "submission_uncertain" not in rows["other"]

        save_task_event(args, action="reconcile", result={
            "status": "observed", "job_ids": ["779"], "submission_uncertain": False,
        })
        for stage in ("submitted", "cancelled"):
            if stage == "cancelled":
                save_task_event(args, action="status", result={
                    "status": "cancelled", "job_ids": ["779"], "scheduler_terminal_confirmed": True,
                })
            summary, compact = cards()
            assert summary[key]["submission_state"] == stage
            for rows in (summary, compact):
                assert rows[key]["job_ids"] == ["779"] and "submission_uncertain" not in rows[key]
                assert rows[key]["stage"] == stage and "blockers" not in rows[key]
