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
