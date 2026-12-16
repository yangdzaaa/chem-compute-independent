from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


def test_cross_stage_retry_and_reuse():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    rows = [
        dict(
            system_id="md",
            attempt=1,
            state="DONE",
            accepted=True,
            prepared_s=1,
            accepted_s=5,
            fee=1,
        ),
        dict(system_id="dft", attempt=1, state="FAILED", prepared_s=5, fee=2),
        dict(system_id="dft", attempt=2, state="RUNNING", prepared_s=8, observed_s=12),
    ]
    options = dict(
        workflows=[dict(id="chain", stages=["md", "dft", "rates"], currency="CNY")],
        reuse=[
            dict(
                demand_id="rates",
                verified=True,
                replaced=True,
                eligible=True,
                result_id="old",
                prepared_s=7,
                accepted_s=9,
                fee=0,
                currency="CNY",
            )
        ],
    )
    for row in rows:
        row["currency"] = "CNY"

    def chain():
        return fn(dict(tasks=rows, efficiency=options))["efficiency"]["workflows"][0]

    assert chain()["elapsed_s"] is None
    assert chain()["total_fee"] is None
    assert chain()["fee_bounds"] == [3, None]
    assert chain()["elapsed_s_bounds"] == [11, None]
    rows[-1]["observed_s"] = 6
    assert fn(dict(tasks=rows, efficiency=options))["status"] == "BLOCK"
    rows[-1]["observed_s"] = 12
    rows[-1].update(state="DONE", accepted=True, accepted_s=15, fee=3)
    rows.append(dict(rows[-1]))
    out = chain()
    assert out["elapsed_s"] == 14 and out["total_fee"] == 6
    assert out["fee_bounds"] == [6, 6] and out["elapsed_s_bounds"] == [14, 14]
    assert out["retries"] == 1 and out["reused"] == ["rates"]
    options["reuse"][0]["verified"] = False
    assert chain()["incomplete"] == ["rates"]


def test_orchestration_skill_examples_source_stdio(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        lifecycle = "chem_compute_campaign_plan_followups"
        costs = "chem_compute_campaign_evidence_matrix"
        skill = "chem-real-compute-orchestration"
        arguments = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                server="chem-compute",
                tools=[lifecycle, costs],
                detail="full",
            ),
            2,
        )
        assert {row["name"] for row in arguments["tools"]} == {lifecycle, costs}
        assert all(row["inputSchema"] for row in arguments["tools"])
        result = call_mcp_tool(process, lifecycle, skill_example(skill, lifecycle), 3)
        assert result["status"] == "ok" and result["can_promote_to_success"] is False
        (observed,) = result["required_followups"]
        assert observed["energy_sigma0_ev"] == -1.0
        assert observed["scientific_qualification_passed"] is False
        cost_request = skill_example(skill, costs)
        result = call_mcp_tool(process, costs, cost_request, 4)
        (workflow,) = result["efficiency"]["workflows"]
        assert workflow["dft_core_hours_bounds"] == [1, 3]
        assert workflow["upper_bound_sources"] == {"dft_core_hours": "synthetic-allocation-ceiling"}
        assert workflow["elapsed_s_bounds"] == [4, None]
        assert workflow["total_fee"] is None
        cap = cost_request["efficiency"]["workflows"][0]["upper_bounds"]["dft_core_hours"]
        cap["value"] = 0.5
        assert call_mcp_tool(process, costs, cost_request, 5)["status"] == "BLOCK"
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_timeout_cost_survives_retry_and_stays_open_without_accounting():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    failed = dict(
        task_id="timed",
        system_id="dft",
        attempt=1,
        engine="vasp",
        job_id="1",
        remote_workdir="/fixture",
        prepared_s=1,
        currency="CNY",
        fee=2,
        scheduler_receipt=dict(
            JobId="1", WorkDir="/fixture", JobState="TIMEOUT", AllocCPUS=4, ElapsedRaw=900
        ),
    )
    running = dict(
        task_id="retry",
        system_id="dft",
        attempt=2,
        engine="vasp",
        job_id="2",
        remote_workdir="/fixture",
        prepared_s=901,
        observed_s=1801,
        currency="CNY",
        scheduler_receipt=dict(
            JobId="2", WorkDir="/fixture", JobState="RUNNING", AllocCPUS=4, ElapsedRaw=600
        ),
    )
    options = dict(workflows=[dict(id="chain", stages=["dft"], currency="CNY")])

    def evaluate():
        return fn(dict(tasks=[failed, running], efficiency=options))["efficiency"]["workflows"][0]

    current = evaluate()
    assert current["dft_core_hours_bounds"] == [1 + 2 / 3, None]
    assert current["elapsed_s_bounds"] == [1800, None]
    assert current["fee_bounds"] == [2, None]
    running.update(accepted=True, accepted_s=2001, fee=3)
    running["scheduler_receipt"].update(JobState="COMPLETED", ElapsedRaw=900)
    result = evaluate()
    assert result["dft_core_hours_bounds"] == [2, 2] and result["fee_bounds"] == [5, 5]
    options["workflows"][0]["window_complete"] = False
    open_window = evaluate()
    assert open_window["dft_core_hours_bounds"] == [2, None]
    assert open_window["fee_bounds"] == [5, None]
    assert open_window["elapsed_s_bounds"] == [2000, None]
    del failed["scheduler_receipt"]["ElapsedRaw"]
    assert evaluate()["dft_core_hours_bounds"] == [1, None]
    running["job_id"] = running["scheduler_receipt"]["JobId"] = "1"
    assert fn(dict(tasks=[failed, running], efficiency=options))["status"] == "BLOCK"
