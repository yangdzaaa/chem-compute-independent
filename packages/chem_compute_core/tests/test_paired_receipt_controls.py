"""Independent controls for matched screening trials and recovery accounting."""

from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from chem_compute_campaign.historical_cost import recoveries
from chem_compute_campaign.paired_screening import _receipt_digest, evaluate_pairs
from chem_compute_core.runtime_support import JsonDict


def _trial() -> JsonDict:
    origins = [
        dict(
            pair_id=str(i),
            parent_id=f"parent-{i}",
            initial_hash=sha256(f"geom-{i}".encode()).hexdigest(),
            metal="Cu", facet="111", adsorbate="NO",
            dft_settings_hash="pbe", acceptance_rule="intact", environment="build",
        )
        for i in range(3)
    ]
    runs = [
        dict(
            origin, arm=arm, state="COMPLETED", hardware="cpu", accepted=True,
            result_id=arm + str(i), identity_retained=True, top_k_recall=1,
            false_elimination_rate=0, dft_core_hours=hours,
            first_force=1.0, scf_iterations=60, ionic_steps=8, human_interventions=0,
            execution_started_s=i * 2, execution_stopped_s=i * 2 + 10,
        )
        for i, origin in enumerate(origins)
        for arm, hours in zip("ABC", (8, 4, 2 + i), strict=True)
    ]
    return dict(
        origins=origins, holdout_metals=["Cu"], runs=runs,
        limits=dict(min_recall=1, max_false_elimination=0, max_acceptance_loss=0,
                    max_identity_loss=0),
    )


def test_three_arm_recovery_and_retry_stdio(tmp_path: Path) -> None:
    tool = "chem_compute_campaign_evidence_matrix"
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    })
    try:
        initialize_mcp(server)
        schema = call_mcp_tool(
            server, "chem_compute_list_tools", dict(server="compute", tool=tool, detail="full"), 2
        )
        assert "paired" in schema["tools"][0]["inputSchema"]["properties"]
        plan = _trial()
        tasks = [dict(r, system_id=r["result_id"], attempt=1) for r in plan.pop("runs")]
        plan.update(from_tasks=True, closed=True)

        def replay(index: int) -> JsonDict:
            return call_mcp_tool(server, tool, dict(paired=plan, tasks=tasks), index)

        b, c = replay(3)["paired"]["comparisons"][:2]
        assert b["decision"] == "prioritize_height_test"
        assert c["decision"] == "prioritize_preoptimization_test"
        assert c["metrics"]["dft_core_hours"]["parent_mean_t95"] == pytest.approx(
            [-5 - 4.30265272975 / 3**0.5, -5 + 4.30265272975 / 3**0.5]
        )
        assert c["arm_summary"]["C"]["execution_wall_time"]["busy_union_s_bounds"] == [14, 14]
        tasks[2]["incar_changes"] = {
            "ALGO": {"before": "Fast", "after": "Normal"},
            "MAGMOM": {"before": [0, 0], "after": [1, -1]},
        }
        rescued = replay(4)["paired"]["comparisons"]
        assert rescued[0]["decision"] == "prioritize_height_test"
        assert rescued[1]["decision"] == "insufficient_evidence"
        assert "uncontrolled_parameter_change" in rescued[1]["decision_reasons"]
        tasks[2].pop("incar_changes")
        tasks[2]["initial_hash"] = "b" * 64
        assert replay(5)["reason"] == "unmatched_pair"
        tasks[2]["initial_hash"] = plan["origins"][0]["initial_hash"]
        assert replay(6)["paired"]["comparisons"][:2] == [b, c]
        tasks[0]["allocated_cpus"] = 8
        tasks[1]["allocated_cpus"] = 4
        mixed, control = replay(7)["paired"]["comparisons"][:2]
        assert mixed["decision_reasons"] == ["mixed_dft_cost_basis"]
        assert control["decision"] == "prioritize_preoptimization_test"
        tasks[1]["allocated_cpus"] = 8
        tasks[1]["execution_performed"] = False
        assert replay(8)["reason"] == "unexecuted_pair_outcome"
        tasks[1]["execution_performed"] = True
        assert replay(9)["paired"]["comparisons"][:2] == [b, c]
        tasks[2]["task_record"] = dict(task_id="first", dft_core_hours=50)
        assert replay(10)["reason"] == "unmatched_pair"
        tasks[2]["task_record"] = dict(task_id="first", top_k_recall=0)
        assert replay(11)["reason"] == "unmatched_pair"
        tasks[2].pop("task_record")
        tasks.append(dict(tasks[2], attempt=2, state="FAILED", accepted=False,
                          identity_retained=False, dft_core_hours=0.1,
                          execution_started_s=11, execution_stopped_s=20))
        tasks[2]["top_k_recall"] = 0
        control = replay(12)["paired"]["comparisons"][1]
        assert control["decision"] == "retain_direct_control"
        assert control["arm_summary"]["C"]["dft_core_hours_bounds"] == pytest.approx([9.1, 9.1])
        tasks[2]["top_k_recall"], tasks[-1]["top_k_recall"] = 1, 0
        restored = replay(13)["paired"]["comparisons"][1]
        assert restored["decision"] == "prioritize_preoptimization_test"
        assert restored["arm_summary"]["C"]["dft_core_hours_bounds"] == pytest.approx([9.1, 9.1])
    finally:
        server.terminate()
        server.wait(timeout=10)


@pytest.mark.parametrize("field", ["parent_id", "initial_hash", "rotation_group"])
def test_held_out_metals_are_independent_even_in_the_same_split(field: str) -> None:
    plan = _trial()
    del plan["runs"]
    plan["holdout_metals"].append("Ag")
    first, second = plan["origins"][:2]
    first.setdefault(field, "shared")
    second.update(metal="Ag", **{field: first[field]})
    with pytest.raises(ValueError, match="parent_or_geometry_leakage"):
        evaluate_pairs(plan)


@pytest.mark.parametrize("key", ["first_force", "ionic_steps", "scf_iterations", "human_interventions"])
@pytest.mark.parametrize("value", [-1, True])
def test_invalid_observation_cannot_enter_paired_statistics(key: str, value: int) -> None:
    plan = _trial()
    plan["runs"][0][key] = value
    with pytest.raises(ValueError, match="invalid_cost_or_count"):
        evaluate_pairs(plan)


def test_other_arm_cannot_borrow_screen_even_with_same_roster() -> None:
    plan = _trial()
    for run in plan["runs"]:
        if run["arm"] == "A":
            continue
        run.update(screen_sha256="a" * 64)
        if run["arm"] == "B":
            run.update(
                batch_sha256="b" * 64, screening_status="census",
                pool_top_k_recall=1, pool_false_elimination_rate=0,
            )
            run["evidence_sha256"] = _receipt_digest(run)
        else:
            run.update(top_k_recall=0, false_elimination_rate=1)
    b, c = evaluate_pairs(plan)["comparisons"][:2]
    assert b["decision"] == "prioritize_height_test"
    assert "screening_pool_scope_unresolved" in c["decision_reasons"]
    assert c["decision"] == "insufficient_evidence"


def test_preview_and_pending_do_not_create_cost_savings() -> None:
    plan = _trial()
    plan["runs"][1]["preview"] = True
    plan["runs"][2].update(state="RUNNING", accepted=None, identity_retained=None)
    result = evaluate_pairs(plan)
    assert result["missing"] == [["0", "B"]]
    b, c = result["comparisons"][:2]
    assert b["decision"] == c["decision"] == "insufficient_evidence"
    assert b["arm_summary"]["B"]["observations"]["ionic_steps"]["unknown"] == 1
    assert c["arm_summary"]["C"]["attempt_states"] == {"RUNNING": 1, "COMPLETED": 2}
    assert c["arm_summary"]["C"]["dft_core_hours_bounds"] == [9, None]
    assert c["arm_summary"]["C"]["observations"]["ionic_steps"]["unknown"] == 1


def test_original_file_must_not_drift_between_branches_or_retries() -> None:
    plan = _trial()
    plan["origins"][0]["source_sha256"] = "d" * 64
    for run in plan["runs"][:3]:
        run["source_sha256"] = "d" * 64
    plan["runs"][1]["source_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="unmatched_pair"):
        evaluate_pairs(plan)
    tasks = [dict(r, system_id=r["result_id"], attempt=1) for r in plan.pop("runs")]
    plan.update(from_tasks=True, closed=True)
    tasks.append(dict(tasks[1], attempt=2, source_sha256="d" * 64))
    with pytest.raises(ValueError, match="unmatched_or_incomplete_attempt_history"):
        evaluate_pairs(plan, tasks)


def test_input_identity_and_intervention_in_task_record_are_binding() -> None:
    plan = _trial()
    row = plan["runs"][2]
    record: JsonDict = dict(task_id="t", initial_hash="f" * 64)
    row["task_record"] = record
    with pytest.raises(ValueError, match="unmatched_pair"):
        evaluate_pairs(plan)
    record.update(initial_hash=row["initial_hash"], lineage=None)
    assert evaluate_pairs(plan)["comparisons"][1]["decision"] == "prioritize_preoptimization_test"
    record.update(incar_changes={"NELM": {"before": 50, "after": 80}})
    c = evaluate_pairs(plan)["comparisons"][1]
    assert c["decision"] == "insufficient_evidence"
    assert c["arm_summary"]["C"]["parameter_interventions"] == {"single_parameter": 1}


def test_parameter_changes_and_manual_time_survive_an_unsuccessful_attempt() -> None:
    plan = _trial()
    tasks = [dict(r, system_id=r["result_id"], attempt=1) for r in plan.pop("runs")]
    plan.update(from_tasks=True, closed=True)
    retry = dict(tasks[1], attempt=2, execution_started_s=8, execution_stopped_s=12,
                 task_id="retry", intervention_events=[], first_force=0.2)
    tasks[1].update(
        task_id="failed", state="FAILED", accepted=False, identity_retained=None,
        incar_changes={"ALGO": {"before": "Fast", "after": "Normal"}},
        intervention_events=[
            dict(task_id="failed", event_id="1", source_ref="log-1", reason="SCF", human_s=32)
        ],
    )
    del tasks[1]["human_interventions"]
    tasks.insert(0, retry)
    report = evaluate_pairs(plan, tasks)
    b = report["comparisons"][0]
    assert b["decision"] == "insufficient_evidence"
    assert b["arm_summary"]["B"]["attempt_states"] == {"FAILED": 1, "COMPLETED": 3}
    assert b["arm_summary"]["B"]["dft_core_hours_bounds"] == [16, 16]
    row = next(r for r in report["runs"] if r["system_id"] == "B0")
    assert row["parameter_interventions"] == [
        dict(kind="single_parameter", attempt=1, incar_changes=tasks[2]["incar_changes"])
    ]
    assert row["wall_s"] == 12 and row["human_s"] == 32
    assert row["first_force"] == 1 and row["human_interventions"] == 1
    assert row["scf_iterations"] == 120 and row["ionic_steps"] == 16
    assert report["causal_savings"] is None


def test_screen_cannot_fill_missing_task_identity_or_acceptance_evidence() -> None:
    plan = _trial()
    tasks = [dict(r, system_id=r["result_id"], attempt=1) for r in plan.pop("runs")]
    plan.update(from_tasks=True, closed=True, runs=[dict(plan["origins"][0], arm="B")])
    original = tasks[1].pop("initial_hash")
    with pytest.raises(ValueError, match="incomplete_matching_fields"):
        evaluate_pairs(plan, tasks)
    tasks[1]["initial_hash"] = original
    del tasks[1]["identity_retained"]
    plan["runs"][0]["identity_retained"] = True
    with pytest.raises(ValueError, match="unbound_paired_task_evidence"):
        evaluate_pairs(plan, tasks)
    with pytest.raises(ValueError, match="unbound_paired_task_evidence"):
        evaluate_pairs(plan, [])


def test_pool_point_must_agree_with_its_bounds_even_when_rehashed() -> None:
    plan = _trial()
    for run in plan["runs"]:
        if run["arm"] == "B":
            run.update(
                screen_sha256="a" * 64, batch_sha256="b" * 64,
                pool_top_k_recall=0, pool_false_elimination_rate=0,
                top_k_recall_bounds={"lower": 1, "upper": 1}, screening_status="census",
            )
            run["evidence_sha256"] = _receipt_digest(run)
    with pytest.raises(ValueError, match="invalid_paired_screen_bounds"):
        evaluate_pairs(plan)


def test_mixed_acceptance_rule_and_recall_degradation_cannot_promote_arm() -> None:
    plan = _trial()
    plan["runs"][2]["top_k_recall"] = 0.5
    c = evaluate_pairs(plan)["comparisons"][1]
    assert c["decision"] == "retain_direct_control"
    assert c["decision_reasons"] == ["reliability_limit_exceeded"]
    for row in [plan["origins"][0], *plan["runs"][:3]]:
        row["acceptance_rule"] = "other"
    assert evaluate_pairs(plan)["comparisons"][0]["decision"] == "insufficient_evidence"


def test_retry_lineage_preserves_before_after_and_blocks_single_factor_attribution() -> None:
    plan = _trial()
    tasks = [dict(r, system_id=r["result_id"], attempt=1) for r in plan.pop("runs")]
    plan.update(from_tasks=True, closed=True)
    old, new = "a" * 64, "b" * 64
    changes = {
        "ALGO": {"before": "Fast", "after": "Normal"},
        "MAGMOM": {"before": [0, 0], "after": [1, -1]},
    }
    parent = dict(POSCAR=old, INCAR="c" * 64)
    child = dict(POSCAR=new, INCAR="d" * 64)
    report = dict(
        parent_task_id="parent", source_contcar_sha256=new, geometry_checked=True,
        readback_verified=True, submission_performed=False,
        incar_changes=changes, parent_sha256=parent, child_sha256=child,
    )
    lineage: JsonDict = dict(
        parent_task_id="parent", recovery_mode="final_geometry", recovery_report=report,
        source_artifact=dict(name="CONTCAR", sha256=new),
        parent_input_identity={k: dict(sha256=v) for k, v in parent.items()},
        child_input_identity={k: dict(sha256=v) for k, v in child.items()},
    )
    tasks.append(dict(tasks[2], attempt=2, task_id="child", lineage=lineage))
    tasks[2].update(task_id="parent", accepted=False, state="FAILED", result_id=None)
    recovered = recoveries(tasks)[0]
    assert recovered["parameter_intervention"] == dict(
        kind="multi_parameter_rescue", incar_changes=changes
    )
    assert recovered["causal_effect"] is None
    c = evaluate_pairs(plan, tasks)["comparisons"][1]
    assert c["decision_reasons"] == ["uncontrolled_parameter_change"]
    assert c["arm_summary"]["C"]["dft_core_hours_bounds"] == [11, 11]
    assert c["arm_summary"]["C"]["parameter_interventions"] == {"multi_parameter_rescue": 1}
    lineage["source_artifact"]["sha256"] = old
    with pytest.raises(ValueError, match="recovery_lineage_mismatch"):
        evaluate_pairs(plan, tasks)
    lineage["source_artifact"]["sha256"] = new
    tasks[-1]["incar_changes"] = {}
    with pytest.raises(ValueError, match="conflicting_incar_changes"):
        evaluate_pairs(plan, tasks)


def test_interval_and_allocation_elapsed_are_different_wall_time_bases() -> None:
    plan = _trial()
    run = plan["runs"][1]
    del run["execution_started_s"], run["execution_stopped_s"]
    run.update(job_id="77", remote_workdir="/sandbox/run",
               scheduler_receipt=dict(JobId="77", WorkDir="/sandbox/run", JobState="COMPLETED",
                                      ElapsedRaw=3600, AllocCPUS=4), engine="vasp")
    data = evaluate_pairs(plan)
    b = data["comparisons"][0]
    assert data["runs"][1]["wall_s"] == 3600
    assert b["arm_summary"]["B"]["wall_s_bases"] == ["observed_execution_union", "scheduler_elapsed"]
    assert b["arm_summary"]["B"]["observations"]["wall_s"]["mean"] is None
    assert b["metrics"]["wall_s"]["pairs"] == 2
    assert b["metrics"]["wall_s"]["delta"] == 0


@pytest.mark.parametrize("key", ["null", "NaN", "slab\u200b", "slab\ufe0f", "slab "])
def test_missing_or_invisible_group_ids_cannot_create_extra_independent_parents(key: str) -> None:
    plan = _trial()
    del plan["runs"]
    plan["origins"][1]["parent_id"] = key
    with pytest.raises(ValueError, match="incomplete_matching_fields"):
        evaluate_pairs(plan)
    plan["origins"][1]["parent_id"] = "Na"
    assert evaluate_pairs(plan)["design"][1]["parent_id"] == "Na"


@pytest.mark.parametrize("flag,value", [
    ("execution_skipped", True), ("execution_performed", False), ("state", "NOT_RUN"),
])
def test_nonexecution_cannot_supply_a_valid_endpoint(flag: str, value: bool | str) -> None:
    plan = _trial()
    row = plan["runs"][1]
    del row["execution_started_s"], row["execution_stopped_s"]
    row[flag] = value
    with pytest.raises(ValueError, match="unexecuted_pair_outcome"):
        evaluate_pairs(plan)
    del row[flag]
    row["cost_only"] = True
    with pytest.raises(ValueError, match="cost_only_attempt"):
        evaluate_pairs(plan)


def test_nested_preview_withdrawal_and_intervention_receipts() -> None:
    plan = _trial()
    row = plan["runs"][1]
    del row["human_interventions"]
    record: JsonDict = dict(task_id="job", preview=True)
    row["task_record"] = record
    assert evaluate_pairs(plan)["missing"] == [["0", "B"]]
    record.update(preview=False, acceptance_withdrawn=True, withdrawal_source_ref="check",
                  intervention_events=[dict(task_id="job", event_id="1", source_ref="log", human_s=28)])
    b = evaluate_pairs(plan)["comparisons"][0]
    assert b["decision"] == "insufficient_evidence"
    assert b["arm_summary"]["B"]["human_seconds_bounds"] == [28, None]
    assert b["arm_summary"]["B"]["observations"]["human_interventions"]["sum"] == 1
    record.update(acceptance_withdrawn=False, scheduler_state="FAILED")
    assert evaluate_pairs(plan)["comparisons"][0]["decision"] == "retain_direct_control"


def test_retry_cannot_hide_a_different_resource_basis() -> None:
    plan = _trial()
    tasks = [dict(r, system_id=r["result_id"], attempt=1, allocated_gpus=0) for r in plan.pop("runs")]
    plan.update(from_tasks=True, closed=True)
    tasks.append(dict(tasks[1], attempt=2))
    tasks[1].update(state="FAILED", accepted=False, allocated_gpus=1, dft_core_hours=0.1)
    b, c = evaluate_pairs(plan, tasks)["comparisons"][:2]
    assert b["arm_summary"]["B"]["dft_core_hours_bounds"] == pytest.approx([12.1, 12.1])
    assert b["decision_reasons"] == ["mixed_dft_cost_basis"]
    assert c["decision"] == "prioritize_preoptimization_test"
    tasks[1]["allocated_gpus"] = 0
    assert evaluate_pairs(plan, tasks)["comparisons"][0]["decision"] == "prioritize_height_test"


def test_matched_placeholders_and_missing_pinned_source_do_not_qualify() -> None:
    plan = _trial()
    for row in plan["origins"] + plan["runs"]:
        row["dft_settings_hash"] = "unknown"
    assert evaluate_pairs(plan)["comparisons"][0]["decision"] == "insufficient_evidence"
    for row in (plan["origins"][0], plan["runs"][0], plan["runs"][2]):
        row["source_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="unmatched_pair"):
        evaluate_pairs(plan)


def test_linked_mothers_do_not_create_independent_support() -> None:
    plan = _trial()
    for row in plan["origins"] + plan["runs"]:
        if row["pair_id"] in {"0", "1"}:
            row["rotation_group"] = "same"
        if row["pair_id"] == "2":
            row["initial_hash"] = plan["origins"][1]["initial_hash"].upper()
    for comparison in evaluate_pairs(plan)["comparisons"]:
        assert comparison["metrics"]["dft_core_hours"]["parents"] == 1
        assert comparison["decision"] == "insufficient_evidence"
