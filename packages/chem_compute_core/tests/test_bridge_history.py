import os

import pytest
from test_bridge_replay import matrix


def test_history():
    rel = "Cu_FCC111/01_NO3"
    manifest = dict(rel=rel, hashes={"POSCAR": "a" * 64})
    receipts = [dict(workdir=rel, job_id="12")]
    snapshot = [dict(job_id="12", workdir="/archive/" + rel, state="PENDING")]
    h = dict(inputs=[manifest], receipts=receipts, snapshot=snapshot)

    def run():
        return matrix(efficiency=dict(history=h))

    a = run()["efficiency"]["history"]
    assert a["historical_states"] == {"PENDING": 1} and a["current_status"] is None
    assert a["dft_core_hours"]["sum"] is None
    assert a["groups"][0]["adsorbate"] == "NO3"
    h["allocations"] = [
        dict(
            JobId="12", WorkDir="/archive/" + rel, JobState="COMPLETED", AllocCPUS=4, ElapsedRaw=900
        )
    ]
    assert run()["efficiency"]["history"]["dft_core_hours"]["sum"] == 1
    snapshot[0]["workdir"] = "/elsewhere"
    assert run()["status"] == "BLOCK"


@pytest.mark.skipif(not os.getenv("CHEM_RECEIPT_REPLAY"), reason="optional read-only archive")
def test_local_no3rr_campaign_replay_stdio():
    import csv
    import json
    from pathlib import Path

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    root = Path(os.environ["CHEM_RECEIPT_REPLAY"])
    name = "chem_compute_campaign_evidence_matrix"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=name, detail="full"),
            2,
        )
        assert schema["tools"][0]["inputSchema"]
        manifest = json.loads((root / "verify.json").read_text())
        with (root / "sbatch_receipts.tsv").open() as stream:
            receipts = list(csv.DictReader(stream, delimiter="\t"))
        with (root / "slurm_check.tsv").open() as stream:
            snapshot = list(csv.DictReader(stream, delimiter="\t"))
        args = dict(
            efficiency=dict(
                history=dict(
                    inputs=[dict(rel=key, hashes=hashes) for key, hashes in manifest.items()],
                    receipts=receipts,
                    snapshot=snapshot,
                )
            )
        )
        report = call_mcp_tool(process, name, args, 3)["efficiency"]["history"]
        assert (
            report["manifest_inputs"] == 1162
            and report["mapped_inputs"] == report["receipts"] == 1079
        )
        assert report["unmapped_inputs"] == 83
        assert report["dft_core_hours"] == dict(n=0, unknown=1079, sum=None, mean=None)
        assert (
            report["current_status"]
            is report["matched_arm_pairs"]
            is report["scientific_acceptance"]
            is None
        )
        assert report["historical_states"] == {"PENDING": 1079}
        assert sum(group["receipts"] for group in report["groups"]) == 1079
        assert all(group["dft_core_hours"]["sum"] is None for group in report["groups"])
        print(
            f"NO3RR archived replay: {len(report['groups'])} strata, {report['receipts']} attempts"
        )
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_final_geometry_cost():
    old, new = "a" * 64, "b" * 64
    report = dict(
        parent_task_id="p",
        source_contcar_sha256=new,
        geometry_checked=True,
        readback_verified=True,
        submission_performed=False,
        incar_changes={},
        parent_sha256={"POSCAR": old},
        child_sha256={"POSCAR": new},
    )
    lineage = dict(
        parent_task_id="p",
        recovery_mode="final_geometry",
        recovery_report=report,
        source_artifact=dict(name="CONTCAR", sha256=new),
        parent_input_identity={"POSCAR": {"sha256": old}},
        child_input_identity={"POSCAR": {"sha256": new}},
    )
    tasks = [
        dict(system_id="s", task_id="p", attempt=1, state="FAILED", dft_core_hours=4),
        dict(
            system_id="s",
            task_id="c",
            attempt=2,
            state="DONE",
            lineage=lineage,
            dft_core_hours=2,
            accepted=True,
            result_id="child",
        ),
    ]
    out = matrix(tasks=tasks, efficiency=dict(closed=True))["efficiency"]
    assert out["dft_core_hours_per_valid"] == 6
    recovery = out["recoveries"][0]
    assert recovery["retry_core_hours"] == 2 and recovery["checkpoint_reuse"] is None
    assert recovery["avoided_core_hours"] is None
    lineage["source_artifact"]["sha256"] = old
    assert matrix(tasks=tasks, efficiency={})["status"] == "BLOCK"
