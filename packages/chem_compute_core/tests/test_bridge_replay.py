import hashlib
import json

import pytest
from _mcp_router_helpers import load_mcp_module


def matrix(**kwargs):
    return load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix(kwargs)


def origin():
    return dict(
        pair_id="x",
        metal="Cu",
        facet="111",
        adsorbate="NO",
        parent_id="p",
        initial_hash="a" * 64,
        acceptance_rule="molecular",
        environment="cpu",
        dft_settings_hash="b" * 64,
    )


def job(arm, n, state, **values):
    record = dict(
        origin(),
        arm=arm,
        system_id="system" + arm,
        task_id=f"{arm}{n}",
        attempt=n,
        engine="vasp",
        job_id=arm + str(n),
        remote_workdir="/test",
        hardware="node1",
        **values,
    )
    record["scheduler_receipt"] = dict(
        JobId=record["job_id"], WorkDir="/test", JobState=state, AllocCPUS=4, ElapsedRaw=900
    )
    return record


def test_pair_receipts():
    plan = dict(
        origins=[origin()], holdout_metals=["Cu"], runs=[dict(origin(), arm="C", top_k_recall=1)]
    )
    tasks = [
        job("A", 1, "FAILED"),
        job("A", 2, "COMPLETED", accepted=True, result_id="r"),
        job("C", 1, "RUNNING"),
    ]
    out = matrix(tasks=tasks, paired=dict(plan, from_tasks=True), efficiency={})
    assert out["status"] == "ok", out
    comp = out["paired"]["comparisons"][1]
    assert comp["arm_summary"]["A"]["dft_core_hours"]["sum"] == 2
    assert comp["arm_summary"]["C"]["acceptance"]["bounds"] == [0, 1]
    assert comp["metrics"]["dft_core_hours"]["pairs"] == 0
    assert comp["arm_summary"]["A"]["acceptance"]["final_rate"] is None
    assert comp["arm_summary"]["C"]["dft_core_hours_bounds"] == [1, None]
    del tasks[1]["scheduler_receipt"]["ElapsedRaw"]
    incomplete = matrix(tasks=tasks, paired=dict(plan, from_tasks=True))["paired"]
    assert incomplete["comparisons"][1]["arm_summary"]["A"]["dft_core_hours_bounds"] == [1, None]
    assert out["paired"]["units"]["first_force"] == "eV/angstrom"
    tasks[-1]["hardware"] = "gpu"
    assert matrix(tasks=tasks, paired=dict(plan, from_tasks=True))["status"] == "BLOCK"


def test_record_wrapper():
    task = job("A", 1, "COMPLETED", accepted=True, result_id="r")
    record = {k: task.pop(k) for k in ("task_id", "job_id", "remote_workdir", "engine")}
    plan = dict(origins=[origin()], holdout_metals=["Cu"], from_tasks=True)
    task["task_record"] = record
    result = matrix(tasks=[task], paired=plan, efficiency={"closed": True})
    assert result["paired"]["runs"][0]["dft_core_hours"] == 1
    assert result["paired"]["closed"]
    task["job_id"] = "other"
    assert matrix(tasks=[task], paired=plan)["status"] == "BLOCK"


def test_ml_observations():
    plan = dict(
        origins=[origin()], holdout_metals=["Cu"], runs=[dict(origin(), arm="B", top_k_recall=0.9)]
    )
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    data = dict(paired=plan, paired_sha256=digest)
    assert matrix(paired=data)["paired"]["runs"][0]["top_k_recall"] == 0.9
    plan["runs"][0]["top_k_recall"] = 1.0
    assert matrix(paired=data)["status"] == "BLOCK"


@pytest.mark.parametrize(
    "state,expected", [("FAILED", [0, 0]), ("RUNNING", [0, 1]), ("COLLECTED", [0, 1])]
)
def test_unfinished(state, expected):
    out = matrix(
        paired=dict(
            origins=[origin()], holdout_metals=["Cu"], runs=[dict(origin(), arm="A", state=state)]
        )
    )
    assert out["paired"]["comparisons"][0]["arm_summary"]["A"]["acceptance"]["bounds"] == expected


def test_batch_incremental():
    from test_periodic_neb_handoff import network, receipt

    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    items = [
        dict(
            task_id=f"task{i}",
            task_family="microkinetics",
            gate_status="PASS",
            handoff=network(receipt()),
        )
        for i in range(4)
    ]

    def batch():
        return fn(
            {"task": {"task_family": "bridge_batch", "items": items, "detail_ids": ["task1"]}}
        )

    items[1]["handoff"]["initial"]["*"] = 2
    assert batch()["status"] == "partial"
    items[1]["handoff"]["initial"]["*"] = 1.0
    result = batch()
    assert result["status"] == "ok" and result["recomputed"] == 1
    assert result["details"]["task1"] == fn({"task": items[1]})
    assert batch()["recomputed"] == 0

    def delta(**options):
        return fn({"task": dict(task_family="bridge_batch", items=items, changes_only=True, **options)})

    initial = delta()
    assert initial["rows"] == result["rows"]
    previous = initial["snapshot_token"]
    unchanged = delta(since_token=previous, detail_ids=["task1"])
    assert unchanged["rows"] == []
    assert unchanged["details"] == result["details"]
    items.pop()
    items[1]["gate_status"] = "PENDING"
    changed = delta(since_token=previous)
    assert changed["status"] == "partial" and changed["failed"] == 1
    assert [row["task_id"] for row in changed["rows"]] == ["task1"]
    assert changed["removed_ids"] == ["task3"]
    assert changed["total"] == 3
    assert delta(since_token=changed["snapshot_token"])["failed"] == 1
    expired = delta(since_token="0" * 64)
    assert expired["baseline"] == "unavailable" and len(expired["rows"]) == 3


def test_source_observations():
    from test_campaign_handoffs import kinetics, plan

    summary = dict(completed=True, error_markers=[], source_sha256="f" * 64, energy_sigma0_ev=-1.2)
    assert not plan(summary, "periodic_review")["required_followups"][0][
        "scientific_qualification_passed"
    ]
    assessment = dict(
        stage="static",
        status="accepted",
        summary=summary,
        electronic=dict(last_cycle_converged=True, energy_sigma0_ev=-1.2),
        input_sha256={"POSCAR": "a" * 64},
    )
    assert (
        plan(assessment, "periodic_review")["required_followups"][0]["input_sha256"]
        == assessment["input_sha256"]
    )
    family = dict(status="accepted", task_family="static", scientific_assessment=assessment)
    assert plan(family, "periodic_review")["status"] == "ok"
    assert plan(dict(family, status="rejected"), "periodic_review")["status"] == "BLOCK"
    assert plan(dict(summary, truncated=True), "periodic_review")["status"] == "BLOCK"
    summary["source_unchanged"] = False
    assert plan(assessment, "periodic_review")["status"] == "BLOCK"
    free = kinetics.__wrapped__()["free_energy"]
    assert plan(free, "periodic_review")["status"] == "ok"
    free["rows"][0]["delta_frequency_ev"] = 0.2
    assert plan(free, "periodic_review")["status"] == "BLOCK"
