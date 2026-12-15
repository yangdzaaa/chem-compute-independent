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
