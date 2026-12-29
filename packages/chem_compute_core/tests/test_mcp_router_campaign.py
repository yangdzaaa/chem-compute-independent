from __future__ import annotations

from pathlib import Path

import pytest
from _mcp_router_cases import router_project_identity as router_project_identity
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_request,
    skill_example,
    start_mcp_server,
)
from chem_compute_core.recovery_receipts import build_completion_output_receipt


def test_compute_router_exposes_generic_campaign_tools() -> None:
    from jsonschema import Draft202012Validator

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        catalog = {
            tool["name"]: tool
            for tool in mcp_request(
                process,
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )["result"]["tools"]
        }
    finally:
        process.kill()

    matrix = catalog["chem_compute_campaign_evidence_matrix"]["inputSchema"]["properties"]
    assert matrix["tasks"]["items"]["properties"]["cost_only"]["type"] == "boolean"
    overhead = matrix["paired"]["properties"]["overhead_system_ids"]
    assert set(overhead["properties"]) == {"shared", "A", "B", "C"}
    assert all(group["items"]["type"] == "string" for group in overhead["properties"].values())
    allocation = matrix["paired"]["properties"]["overhead_allocation"]
    Draft202012Validator.check_schema(allocation)
    weights = Draft202012Validator(allocation)
    weights.validate({"shared": {"usage": {"A": 1, "B": 2, "C": 1}}, "B": {"usage": {"B": 3}}})
    weights.validate({"shared": {"usage": {"A": 1, "B": 2}}})  # Partial evidence.
    for invalid in (
        {"shared": {"usage": {"A": 0}}},
        {"shared": {"usage": {"B": True}}},
        {"B": {"usage": {"A": 1}}},
        {"unknown": {"usage": {"A": 1}}},
    ):
        assert not weights.is_valid(invalid)
    help_text = catalog["chem_compute_campaign_plan_followups"]["description"]
    assert "cantera_schema" in help_text and "catmap_schema" in help_text
    names = catalog.keys()
    assert "chem_compute_campaign_validate_ledger" in names
    assert "chem_compute_campaign_evaluate_resource_policy" in names
    assert "chem_compute_campaign_idempotency_check" in names
    assert "chem_compute_campaign_discover_artifacts" in names
    assert "chem_compute_campaign_plan_followups" in names
    assert "chem_compute_campaign_record_recovery_lineage" in names
    assert "chem_compute_campaign_plan_dag" in names
    assert "chem_compute_campaign_evaluate_triggers" in names
    assert "chem_compute_campaign_evidence_matrix" in names
    assert "chem_compute_campaign_hash_manifest" in names
    assert "chem_compute_campaign_plan_candidate_structures" in names
    assert "chem_compute_text_input_hygiene" in names
    assert "chem_compute_side_effect_policy" in names


def test_mixed_quantum_archive_uses_engine_identity_and_manifest_root(tmp_path):
    import hashlib

    gaussian = tmp_path / "sample.out"
    orca = tmp_path / "sample.log"
    gaussian.write_text(" Entering Gaussian System, Link 0=g16\n")
    orca.write_text(" * O   R   C   A *\n")
    (tmp_path / "sample.inp").write_text("! HF STO-3G\n")
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        for engine, expected in (("gaussian", gaussian), ("orca", orca)):
            result = call_mcp_tool(
                process, "chem_compute_campaign_discover_artifacts",
                {"workdir": str(tmp_path), "engine": engine}, 1,
            )
            assert result["artifacts"]["log"]["path"] == str(expected)
            if engine == "orca":
                assert result["artifacts"]["input"]["path"] == str(tmp_path / "sample.inp")
        manifest = call_mcp_tool(
            process, "chem_compute_campaign_hash_manifest",
            {"source_root": str(tmp_path), "paths": ["sample.log", str(gaussian)]}, 2,
        )
        assert [entry["sha256"] for entry in manifest["files"]] == [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in (orca, gaussian)
        ]
        (tmp_path / "second.log").write_bytes(gaussian.read_bytes())
        ambiguous = call_mcp_tool(
            process, "chem_compute_campaign_discover_artifacts",
            {"workdir": str(tmp_path), "engine": "gaussian"}, 3,
        )
        assert "log" not in ambiguous["artifacts"]
        assert set(ambiguous["ambiguous_roles"]["log"]) == {str(gaussian), str(tmp_path / "second.log")}
        assert "log" in ambiguous["missing_core_roles"]


@pytest.mark.parametrize("name", ["plan_dag", "validate_ledger"])
def test_campaign_ambiguous_parent_never_releases_child_or_runs_twice(name):
    parent = {
        "task_id": "parent", "workdir": "/parent", "engine": "vasp", "state": "COMPLETED",
        "run_id": "run-parent", "attempt_id": "attempt-parent",
        "completion_receipt": build_completion_output_receipt(
            task_id="parent", run_id="run-parent", attempt_id="attempt-parent",
            output_refs=["/parent/OUTCAR"],
        ).model_dump(mode="json"),
    }
    sibling = {"task_id": "sibling", "workdir": "/sibling", "engine": "vasp", "state": "STAGED"}
    child = {**sibling, "task_id": "child", "workdir": "/child", "deps": ["parent"]}
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        for i, tasks in enumerate((
            [{**parent, "state": "FAILED"}, parent, child, sibling],
            [parent, child, child, sibling],
        ), 1):
            args = {"tasks": tasks}
            payload = call_mcp_tool(
                process, f"chem_compute_campaign_{name}",
                {"ledger": args} if name == "validate_ledger" else args, i,
            )
            assert payload["ready_task_ids"] == ["sibling"]
            assert payload["duplicate_task_ids"] == (["parent"] if i == 1 else ["child"])


@pytest.mark.parametrize("name", ["plan_dag", "validate_ledger"])
def test_campaign_readiness_honors_scheduler_conflicts_and_keeps_independent_tasks(name):
    ready = dict(task_id="sibling", engine="vasp", state="PREPARED", workdir="/sibling")
    parent = dict(ready, task_id="parent", workdir="/parent", state="COMPLETED",
                  run_id="run-parent", attempt_id="attempt-parent")
    parent["completion_receipt"] = build_completion_output_receipt(
        task_id="parent", run_id="run-parent", attempt_id="attempt-parent", output_refs=["/parent/OUTCAR"],
    ).model_dump(mode="json")
    child = dict(ready, task_id="child", workdir="/child", deps=["parent"])
    with start_mcp_server("compute") as proc:
        initialize_mcp(proc)
        for index, (upstream, downstream) in enumerate((
            ({"submission_uncertain": True}, {}),
            ({"scheduler_identity_verified": False}, {}),
            ({"JobState": "RUNNING"}, {}),
            ({"state": "DONE", "JobState": "FAILED"}, {}),
            ({"monitor_snapshot": {"JobState": "PENDING"}}, {}),
            ({}, {"submission_uncertain": True}),
            ({}, {"job_id": "101"}),
            ({}, {"deps": {"parent": False}}),
            ({}, {"monitor_snapshot": {"snapshot_stale": True}}),
            ({}, {}),
        ), 2):
            args = {"tasks": [{**parent, **upstream}, {**child, **downstream}, ready]}
            reply = call_mcp_tool(proc, f"chem_compute_campaign_{name}",
                                  {"ledger": args} if name == "validate_ledger" else args, index)
            expected = ["sibling"] if upstream or downstream else ["child", "sibling"]
            assert reply["ready_task_ids"] == expected, (upstream, downstream)


def test_candidate_ids_distinguish_sites_and_isolate_repeated_candidates():
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        tool = "chem_compute_campaign_plan_candidate_structures"
        example = skill_example("chem-real-compute-orchestration", tool, case="distinct-sites", reference="methods.md")
        local = call_mcp_tool(process, tool, example, 10)
        assert local["candidate_count"] == 2
        assert all(row["workdir"] is None for row in local["candidate_manifest"])
        for i, sites in enumerate((["顶位", "桥位"], ["top_A", "top A"], ["top", "top", "bridge"]), 1):
            data = call_mcp_tool(process, "chem_compute_campaign_plan_candidate_structures", {
                "remote_root": "/test", "seeds": [{"seed_id": "slab", "engine": "vasp",
                "task_family": "adsorption", "adsorbates": ["CO"], "sites": sites}],
            }, i)
            rows = data["candidate_manifest"]
            assert len({r["workdir"] for r in rows}) == len(rows)
            if i == 3:
                assert data["duplicate_task_ids"] == ["slab__CO__top"]
                assert [r["site"] for r in rows] == ["bridge"]
            else:
                assert [r["site"] for r in rows] == sites
            if i == 1:
                assert [r["task_id"] for r in rows] == [r["task_id"] for r in local["candidate_manifest"]]


def test_campaign_selection_requires_idle_and_numeric_observations():
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        result = call_mcp_tool(process, "chem_compute_campaign_evaluate_resource_policy", {
            "nodes": [{"node": s, "state": s, "cpus": 4} for s in ("IDLE", "idle*", "nonidle", "idle+drain")],
            "policy": {"only_idle_nodes": True},
        }, 1)
        assert [row["node"] for row in result["eligible_nodes"]] == ["IDLE"]
        tool = "chem_compute_campaign_evaluate_triggers"
        args = skill_example("chem-real-compute-orchestration", tool, case="force-followup", reference="methods.md")
        triggers = call_mcp_tool(process, tool, args, 2)
        assert [row["metric"] for row in triggers["triggered"]] == ["residual", "unfinished"]
        args["triggers"] = [{"metric": "residual", "op": "??", "value": 0.05}]
        assert not call_mcp_tool(process, tool, args, 3)["triggered"]


def test_invalid_ledger_entries_do_not_authorize_dispatch_or_hide_valid_siblings(tmp_path):
    valid = dict(task_id="ok", engine="orca", workdir="/batch/ok", state="READY", gate={"status": "PENDING"})
    rejected = [
        dict(valid, task_id=False),
        dict(valid, task_id="non-id", job_id=True),
        dict(valid, task_id="bad-snapshot", monitor_snapshot="RUNNING"),
        dict(valid, task_id="gate", gate={"status": "SCIENTIFIC_BLOCK"}),
        dict(valid, task_id="blocked", blockers=["missing_source"]),
        dict(valid, task_id="list", job_ids=[None]),
    ]
    tasks = [*rejected, dict(valid, task_id="no-engine", engine=[]),
             dict(valid, task_id="no-dir", workdir={}), None, valid]
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        ledger = call_mcp_tool(proc, "chem_compute_campaign_validate_ledger", {"ledger": {"tasks": tasks}}, 2)
        assert ledger["status"] == "BLOCK" and ledger["ready_task_ids"] == ["ok"]
        assert len(ledger["blocked_tasks"]) == len(tasks) - 1
        dag = call_mcp_tool(proc, "chem_compute_campaign_plan_dag", {"tasks": [*rejected, valid]}, 3)
        assert dag["ready_task_ids"] == ["ok"]
        assert dag["task_blockers"]["gate"] == ["task_gate_not_ready"]
        for index, task in enumerate([rejected[1], rejected[2], rejected[5]], 4):
            result = call_mcp_tool(proc, "chem_compute_campaign_idempotency_check", {"task": task}, index)
            assert result["can_submit"] is False


def test_compute_campaign_validate_ledger_finds_ready_and_blocked_tasks() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_validate_ledger",
            {
                "ledger": {
                    "campaign_id": "generic-campaign",
                    "tasks": [
                        {
                            "task_id": "parent",
                            "engine": "gaussian",
                            "workdir": "/remote/parent",
                            "job_id": "41001",
                            "run_id": "run-parent",
                            "attempt_id": "attempt-parent",
                            "state": "COMPLETED",
                            "gate": {"status": "PASS"},
                            "evidence": [{"kind": "log", "path": "/remote/parent/a.log"}],
                            "completion_receipt": build_completion_output_receipt(
                                task_id="parent",
                                run_id="run-parent",
                                attempt_id="attempt-parent",
                                output_refs=["/remote/parent/a.log"],
                            ).model_dump(mode="json"),
                        },
                        {
                            "task_id": "child",
                            "engine": "vasp",
                            "deps": ["parent"],
                            "workdir": "/remote/child",
                            "state": "STAGED",
                            "gate": {"status": "PENDING"},
                        },
                        {
                            "task_id": "blocked",
                            "engine": "gaussian",
                            "deps": ["missing"],
                            "workdir": "/remote/blocked",
                            "state": "STAGED",
                        },
                    ],
                }
            },
            1,
        )
    finally:
        process.kill()

    assert payload["status"] == "ok"
    assert payload["ready_task_ids"] == ["child"]
    assert payload["blocked_tasks"][0]["task_id"] == "blocked"
    assert payload["blocked_tasks"][0]["missing_deps"] == ["missing"]
    assert payload["schema"]["required_task_fields"] == [
        "task_id",
        "engine",
        "workdir",
        "state",
    ]


def test_compute_campaign_validate_ledger_reports_unknown_task_state() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_validate_ledger",
            {
                "ledger": {
                    "campaign_id": "unknown-state-campaign",
                    "tasks": [
                        {
                            "task_id": "typo-task",
                            "engine": "vasp",
                            "workdir": "/remote/typo-task",
                            "state": "RREAY",
                        }
                    ],
                }
            },
            1,
        )
    finally:
        process.kill()

    assert payload["ready_task_ids"] == []
    assert payload["blocked_tasks"] == [
        {
            "task_id": "typo-task",
            "state": "RREAY",
            "blockers": ["task_state_unrecognized"],
        }
    ]


def test_compute_campaign_resource_policy_evaluator_explains_rejections() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_evaluate_resource_policy",
            {
                "nodes": [
                    {
                        "node": "cn2",
                        "state": "idle",
                        "node_class": 52,
                        "eligible_partitions": ["52cores2"],
                        "eligible_for_full_node_submit": True,
                    },
                    {
                        "node": "cn5",
                        "state": "alloc",
                        "node_class": 64,
                        "eligible_partitions": ["64cores"],
                        "eligible_for_full_node_submit": False,
                    },
                    {
                        "node": "cn10",
                        "state": "idle",
                        "node_class": 104,
                        "eligible_partitions": ["104cores"],
                        "eligible_for_full_node_submit": True,
                    },
                ],
                "active_jobs": [
                    {
                        "job_id": "40655",
                        "name": "parent_dual_relax",
                        "state": "RUNNING",
                        "reason": "cn10",
                    }
                ],
                "policy": {
                    "allowed_node_classes": [52, 104],
                    "only_idle_nodes": True,
                    "avoid_nodes_with_running_jobs": True,
                    "avoid_job_name_regex": "vasp|relax",
                },
            },
            1,
        )
    finally:
        process.kill()

    assert payload["status"] == "ok"
    assert [node["node"] for node in payload["eligible_nodes"]] == ["cn2"]
    rejected = {node["node"]: node["reasons"] for node in payload["rejected_nodes"]}
    assert "node_has_avoided_running_job" in rejected["cn10"]
    assert "node_class_not_allowed" in rejected["cn5"]


def test_campaign_checks_transitions_before_considering_a_retry(tmp_path):
    name = "chem_compute_campaign_idempotency_check"
    example = skill_example("chem-real-compute-orchestration", name,
                            case="displaced-task", reference="methods.md")
    task = example["task"]
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    }) as proc:
        initialize_mcp(proc)
        transition = call_mcp_tool(proc, name, example, 2)
        assert transition["status"] == "existing_active_job" and not transition["can_submit"]
        for index, job in enumerate((
            {"JobName": task["task_id"], "JobState": "REQUEUED"},
            {"WorkDir": task["workdir"], "State": "SUSPENDED"},
            {"task_id": task["task_id"], "state": " stage_out "},
            {"task_id": task["task_id"], "state": "COMPLET+"},
            {"task_id": task["task_id"], "state": "SUBMISSION_UNCERTAIN"},
            {"task_id": task["task_id"]},
        ), 3):
            result = call_mcp_tool(proc, name, {"task": task, "active_jobs": [job]}, index)
            assert result["can_submit"] is False and result["existing_job"] == job
        ledger = [dict(task, state="READY"), dict(task, state="COMPLETED")]
        ok = call_mcp_tool(proc, name, {"task": task, "ledger_tasks": ledger}, 10)
        assert ok["status"] == "clear" and ok["can_submit"]
        lost = call_mcp_tool(proc, name, {"task": task, "ledger_tasks": [
            dict(task, state="UNKNOWN"), dict(task, state="COMPLETED"),
        ]}, 11)
        assert not lost["can_submit"] and lost["status"] == "blocked"
        pending = dict(task, state="SUBMITTED")
        match = call_mcp_tool(proc, name, {
            "task": task, "ledger_tasks": [dict(task, state="UNKNOWN"), pending],
        }, 12)
        assert match["existing_job"] == pending and not match["can_submit"]
        for index, invalid in enumerate(({}, {"task_id": "   "}, {"description": "none"}), 13):
            reply = mcp_request(proc, {
                "jsonrpc": "2.0", "id": index, "method": "tools/call",
                "params": {"name": name, "arguments": {"task": invalid}},
            })
            assert reply["result"]["isError"]


def test_retry_checks_task_state_and_job_identity_before_clearing(tmp_path):
    name = "chem_compute_campaign_idempotency_check"
    task = {"task_id": "old", "target": "alpha"}
    failed = dict(task, job_id="44", state="FAILED")
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        for index, args in enumerate((
            dict(task=dict(task, job_id="44", state="RUNNING")),
            dict(task=dict(task, state="SUBMISSION_UNCERTAIN")),
            dict(task=dict(task, status="submission_result_unknown")),
            dict(task=dict(task, job_id="44")),
            dict(task=failed, active_jobs=[{"JobId": 44, "target": "alpha", "state": "RUNNING"}]),
            dict(task=failed, active_jobs=[{"JobID": "44_2", "state": "PENDING"}]),
            dict(task=task, ledger_tasks=[dict(task, State="READY", state="RUNNING")]),
            dict(task=task, ledger_tasks=[dict(task, state="PREPARED", job_id="44")]),
            dict(task=task, active_jobs=[dict(task, JobState="COMPLETED", scheduler_identity_verified=None)]),
            dict(task=dict(task, job_ids=["45", "44"]), active_jobs=[{"JobID": "44", "state": "RUNNING"}]),
        ), 2):
            result = call_mcp_tool(proc, name, args, index)
            assert not result["can_submit"] and result["existing_job"], args
        for index, args in enumerate((
            dict(task=task),
            dict(task=dict(task, state="PREPARED")),
            dict(task=failed, active_jobs=[{"JobId": "44", "target": "beta", "state": "RUNNING"}]),
            dict(task=failed, active_jobs=[{"JobId": "440", "target": "alpha", "state": "RUNNING"}]),
            dict(task=dict(task, job_id="44"), ledger_tasks=[dict(task, job_id="44", state="FAILED")]),
        ), 20):
            result = call_mcp_tool(proc, name, args, index)
            assert result["status"] == "clear" and result["can_submit"], args


def test_submission_receipts_guard_both_retry_and_batch_release(tmp_path):
    task = dict(task_id="trial", target="alpha")
    flags = [
        dict(scheduler_submit_outcome_known=False),
        dict(next_action="reconcile"),
        dict(blockers=["scheduler_receipt_unconfirmed"]),
        dict(status="partial", submission=dict(status="submission_result_unknown")),
        dict(action="submit", details=dict(submission=dict(job_id="12", status="submitted"))),
        dict(persistence_status="failed"),
        dict(job_id="12", monitor_snapshot=dict(job_id="13", state="COMPLETED")),
        dict(job_id="12", monitor_snapshot=dict(job_id="12", state="COMPLETED", target="beta")),
    ]
    name = "chem_compute_campaign_idempotency_check"
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as proc:
        initialize_mcp(proc)
        for index, row in enumerate(flags, 2):
            assert not call_mcp_tool(proc, name, {"task": dict(task, **row)}, index)["can_submit"], row
        jobs = [dict(task, task_id=f"bad{i}", state="READY", **row) for i, row in enumerate(flags)]
        result = call_mcp_tool(proc, "chem_compute_campaign_plan_dag",
                               {"tasks": [*jobs, dict(task, state="READY")]}, 21)
        assert result["ready_task_ids"] == ["trial"]
        confirmed = dict(task, job_id="12", monitor_snapshot=dict(job_id="12", target="alpha", state="FAILED"))
        assert call_mcp_tool(proc, name, {"task": confirmed}, 22)["can_submit"]


def test_compute_campaign_idempotency_check_detects_existing_active_job() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_idempotency_check",
            {
                "task": {
                    "task_id": "task-a",
                    "workdir": "/remote/task-a",
                    "input_hash": "abc123",
                    "job_name": "task-a",
                },
                "active_jobs": [
                    {
                        "job_id": "41002",
                        "name": "task-a",
                        "state": "RUNNING",
                        "workdir": "/remote/task-a",
                        "input_hash": "abc123",
                    }
                ],
            },
            1,
        )
    finally:
        process.kill()

    assert payload["status"] == "existing_active_job"
    assert payload["can_submit"] is False
    assert payload["existing_job"]["job_id"] == "41002"


def test_compute_campaign_artifact_followup_recovery_and_evidence_tools(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "task"
    workdir.mkdir()
    log = workdir / "task.log"
    chk = workdir / "task.chk"
    log.write_text(
        "Step number 1\n Error termination via Lnk1e in l9999.exe\n"
        "Normal termination of Gaussian 16\n",
        encoding="utf-8",
    )
    chk.write_bytes(b"chk")
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        artifacts = call_mcp_tool(
            process,
            "chem_compute_campaign_discover_artifacts",
            {"workdir": str(workdir), "engine": "gaussian"},
            1,
        )
        followups = call_mcp_tool(
            process,
            "chem_compute_campaign_plan_followups",
            {
                "task": {
                    "task_id": "ts1",
                    "task_family": "ts",
                    "engine": "gaussian",
                    "gate": {"status": "PASS"},
                }
            },
            2,
        )
        lineage = call_mcp_tool(
            process,
            "chem_compute_campaign_record_recovery_lineage",
            {
                "parent_task": {"task_id": "irc1", "route": "# irc"},
                "recovery_task": {"task_id": "irc1_recovery", "route": "# irc"},
                "failure_class": "irc_stepsize",
                "changed_parameters": {"StepSize": 5},
            },
            3,
        )
        evidence = call_mcp_tool(
            process,
            "chem_compute_campaign_evidence_matrix",
            {
                "tasks": [
                    {
                        "task_id": "ts1",
                        "claim": "TS validated",
                        "gate": {"status": "PASS_WITH_CAVEAT", "warnings": ["irc_required"]},
                        "evidence": [{"kind": "log", "path": str(log)}],
                    }
                ]
            },
            4,
        )
        hashes = call_mcp_tool(
            process,
            "chem_compute_campaign_hash_manifest",
            {"paths": [str(log), str(chk)], "source_root": str(workdir)},
            5,
        )
    finally:
        process.kill()

    assert artifacts["status"] == "ok"
    assert artifacts["artifacts"]["log"]["path"].endswith("task.log")
    assert artifacts["artifacts"]["chk"]["confidence"] == "high"
    assert followups["gate_status"] == "PASS_WITH_CAVEAT"
    assert {item["type"] for item in followups["required_followups"]} == {"irc", "endpoint"}
    assert lineage["status"] == "ok"
    assert lineage["scientific_system_changed"] is False
    assert evidence["rows"][0]["gate_status"] == "PASS_WITH_CAVEAT"
    assert hashes["files"][0]["sha256"]
    assert hashes["files"][0]["relative_path"] == "task.log"


def test_compute_campaign_dag_triggers_and_side_effect_policy() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        dag = call_mcp_tool(
            process,
            "chem_compute_campaign_plan_dag",
            {
                "tasks": [
                    {
                        "task_id": "scan",
                        "run_id": "run-scan",
                        "attempt_id": "attempt-scan",
                        "state": "COMPLETED",
                        "gate": {"status": "PASS"},
                        "completion_receipt": build_completion_output_receipt(
                            task_id="scan",
                            run_id="run-scan",
                            attempt_id="attempt-scan",
                            output_refs=["scan.out"],
                        ).model_dump(mode="json"),
                    },
                    {"task_id": "ts", "deps": ["scan"], "state": "STAGED"},
                    {"task_id": "irc", "deps": ["ts"], "state": "STAGED"},
                ]
            },
            1,
        )
        triggers = call_mcp_tool(
            process,
            "chem_compute_campaign_evaluate_triggers",
            {
                "metrics": {"barrier_ev": 0.82, "model_conflict": True},
                "triggers": [
                    {"name": "high_barrier", "metric": "barrier_ev", "op": ">=", "threshold": 0.8},
                    {
                        "name": "model_conflict",
                        "metric": "model_conflict",
                        "op": "==",
                        "value": True,
                    },
                ],
            },
            2,
        )
        policy = call_mcp_tool(process, "chem_compute_side_effect_policy", {}, 3)
    finally:
        process.kill()

    assert dag["ready_task_ids"] == ["ts"]
    assert dag["blocked_task_ids"] == ["irc"]
    assert {trigger["name"] for trigger in triggers["triggered"]} == {
        "high_barrier",
        "model_conflict",
    }
    assert policy["levels"]["P0_readonly"]["writes"] is False
    assert policy["levels"]["P5_remote_scheduler_write"]["requires_authorization"] is True


@pytest.mark.parametrize(
    ("state", "extra", "expected_blocker"),
    [
        ("FAILED", {}, "dependency_parent_failed"),
        ("CANCELLED", {}, "dependency_parent_cancelled"),
        ("UNKNOWN", {}, "dependency_parent_unknown"),
        ("COMPLETED", {}, "dependency_completion_receipt_missing"),
        (
            "COMPLETED",
            {"monitor_snapshot": {"freshness_status": "stale"}},
            "dependency_snapshot_stale",
        ),
        (
            "COMPLETED",
            {"receipt_task_id": "other-parent"},
            "dependency_completion_task_mismatch",
        ),
        (
            "COMPLETED",
            {"receipt_run_id": "other-run"},
            "dependency_completion_run_mismatch",
        ),
        (
            "COMPLETED",
            {"receipt_attempt_id": "other-attempt"},
            "dependency_completion_attempt_mismatch",
        ),
        (
            "COMPLETED",
            {"completion_receipt": {"receipt_id": "malformed"}},
            "dependency_completion_receipt_invalid",
        ),
    ],
)
def test_compute_campaign_dependency_gate_blocks_without_fresh_completion_receipt(
    state: str,
    extra: dict[str, object],
    expected_blocker: str,
) -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        parent = {
            "task_id": "parent",
            "engine": "gaussian",
            "workdir": "/remote/parent",
            "run_id": "run-parent",
            "attempt_id": "attempt-parent",
            "state": state,
        }
        if (
            state == "COMPLETED"
            and expected_blocker != "dependency_completion_receipt_missing"
            and "completion_receipt" not in extra
        ):
            parent["completion_receipt"] = build_completion_output_receipt(
                task_id=str(extra.get("receipt_task_id") or "parent"),
                run_id=str(extra.get("receipt_run_id") or "run-parent"),
                attempt_id=str(extra.get("receipt_attempt_id") or "attempt-parent"),
                output_refs=["/remote/parent/out.log"],
            ).model_dump(mode="json")
        parent.update(extra)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_validate_ledger",
            {
                "ledger": {
                    "campaign_id": "dependency-gate-campaign",
                    "tasks": [
                        parent,
                        {
                            "task_id": "child",
                            "engine": "vasp",
                            "workdir": "/remote/child",
                            "state": "STAGED",
                            "deps": ["parent"],
                        },
                    ],
                }
            },
            1,
        )
        dag_payload = call_mcp_tool(
            process,
            "chem_compute_campaign_plan_dag",
            {
                "tasks": [
                    parent,
                    {"task_id": "child", "state": "STAGED", "deps": ["parent"]},
                ]
            },
            2,
        )
    finally:
        process.kill()

    assert payload["ready_task_ids"] == []
    blocked = next(item for item in payload["blocked_tasks"] if item["task_id"] == "child")
    assert expected_blocker in blocked["dependency_blockers"]["parent"]
    assert "child" in dag_payload["blocked_task_ids"]
    assert expected_blocker in dag_payload["dependency_blockers"]["child"]["parent"]


def test_compute_campaign_dependency_gate_accepts_matching_completion_receipt() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        receipt = build_completion_output_receipt(
            task_id="parent",
            run_id="run-parent",
            attempt_id="attempt-parent",
            output_refs=["/remote/parent/out.log"],
        ).model_dump(mode="json")
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_plan_dag",
            {
                "tasks": [
                    {
                        "task_id": "parent",
                        "state": "COMPLETED",
                        "run_id": "run-parent",
                        "attempt_id": "attempt-parent",
                        "completion_receipt": receipt,
                    },
                    {"task_id": "child", "state": "STAGED", "deps": ["parent"]},
                ]
            },
            1,
        )
    finally:
        process.kill()

    assert payload["ready_task_ids"] == ["child"]
    assert payload["dependency_blockers"] == {}


def test_compute_campaign_plan_candidate_structures_builds_engine_neutral_manifest() -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_campaign_plan_candidate_structures",
            {
                "campaign_id": "generic-candidates",
                "remote_root": "/remote/campaign",
                "seeds": [
                    {
                        "seed_id": "slab-a",
                        "engine": "vasp",
                        "task_family": "adsorption",
                        "parent_task_id": "clean-slab",
                        "structure_source": "clean_slab.vasp",
                        "adsorbates": ["CO", "benzaldehyde"],
                        "sites": ["top", "bridge"],
                        "selection_rationale": "cover symmetry-distinct sites",
                    },
                    {
                        "seed_id": "frag-a",
                        "engine": "gaussian",
                        "task_family": "fragment",
                        "fragments": ["radical_pair", "closed_shell_product"],
                    },
                    {
                        "seed_id": "scan-a",
                        "engine": "gaussian",
                        "task_family": "scan",
                        "scan_coordinate": "B",
                        "atoms": [1, 18],
                        "scan_values": [5.8, 5.7],
                    },
                ],
            },
            1,
        )
    finally:
        process.kill()

    assert payload["status"] == "ok"
    assert payload["campaign_id"] == "generic-candidates"
    assert payload["candidate_count"] == 8
    assert payload["candidate_manifest"][0]["task_id"] == "slab-a__CO__top"
    assert payload["candidate_manifest"][0]["engine"] == "vasp"
    assert payload["candidate_manifest"][0]["workdir"] == "/remote/campaign/slab-a__CO__top"
    assert payload["candidate_manifest"][0]["selection_rationale"] == [
        "cover symmetry-distinct sites"
    ]
    scan_candidates = [
        item for item in payload["candidate_manifest"] if item["task_family"] == "scan"
    ]
    assert scan_candidates[0]["scan"]["coordinate"] == "B"
    assert scan_candidates[0]["scan"]["value"] == 5.8
    assert payload["can_promote_to_success"] is False
