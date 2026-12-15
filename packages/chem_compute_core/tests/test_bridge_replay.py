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
    assert out["paired"]["units"]["first_force"] == "eV/angstrom"
    tasks[-1]["hardware"] = "gpu"
    assert matrix(tasks=tasks, paired=dict(plan, from_tasks=True))["status"] == "BLOCK"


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
