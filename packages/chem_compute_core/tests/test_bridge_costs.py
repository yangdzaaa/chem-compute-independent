from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from pytest import approx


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
        result = call_mcp_tool(
            process, lifecycle, skill_example(skill, lifecycle, case="static-observation"), 3
        )
        assert result["status"] == "ok" and result["can_promote_to_success"] is False
        (observed,) = result["required_followups"]
        assert observed["energy_sigma0_ev"] == -1.0
        assert observed["scientific_qualification_passed"] is False
        cost_request = skill_example(skill, costs, case="allocation-bounds")
        result = call_mcp_tool(process, costs, cost_request, 4)
        (workflow,) = result["efficiency"]["workflows"]
        assert workflow["dft_core_hours_bounds"] == [1, 3]
        assert workflow["gpu_hours_bounds"] == [0.5, 2]
        assert workflow["upper_bound_sources"] == {
            "dft_core_hours": "synthetic-allocation-ceiling",
            "gpu_hours": "synthetic-gpu-ceiling",
        }
        assert workflow["elapsed_s_bounds"] == [4, None]
        assert workflow["total_fee"] is None
        cap = cost_request["efficiency"]["workflows"][0]["upper_bounds"]["dft_core_hours"]
        cap["value"] = 0.5
        assert call_mcp_tool(process, costs, cost_request, 5)["status"] == "BLOCK"
        overlap = skill_example(skill, costs, case="execution-overlap")
        workflow = call_mcp_tool(process, costs, overlap, 19)["efficiency"]["workflows"][0]
        execution = workflow["execution_wall_time"]
        assert execution["busy_union_s_bounds"] == [14, None]
        assert execution["observed"]["cumulative_s"] == 20
        assert set(workflow["execution_cost_by_hardware"]) == {"cpu-a", "cpu-b"}
        second = overlap["tasks"][1]
        second["execution_stopped_s"] = 14
        assert call_mcp_tool(process, costs, overlap, 20)["reason"] == "invalid_execution_interval"
        second.update(execution_stopped_s=25, state="DONE", accepted=True, accepted_s=27)
        overlap["efficiency"]["workflows"][0]["window_complete"] = True
        resolved = call_mcp_tool(process, costs, overlap, 21)["efficiency"]["workflows"][0]
        assert resolved["execution_wall_time"]["busy_union_s_bounds"] == [14, 14]
        assert resolved["elapsed_s"] == 17
        overlap["efficiency"]["workflows"][0]["stages"].append("missing")
        missing = call_mcp_tool(process, costs, overlap, 22)["efficiency"]["workflows"][0]
        assert missing["execution_wall_time"]["busy_union_s_bounds"] == [14, None]
        overlap["efficiency"]["workflows"][0]["stages"].pop()
        first_task, second_task = overlap["tasks"]
        first_task.update(target="machine-a", job_id="25", remote_workdir="/synthetic/job")
        second_task.update(job_id="25", remote_workdir="/synthetic/job")
        refused = call_mcp_tool(process, costs, overlap, 23)
        assert refused["reason"] == "scheduler_allocation_reused_across_attempts"
        second_task["target"] = "machine-b"
        assert call_mcp_tool(process, costs, overlap, 24)["status"] == "ok"
        baseline = skill_example(skill, lifecycle, case="retry-baseline")
        blocked = call_mcp_tool(process, lifecycle, baseline, 6)
        assert blocked["status"] == "BLOCK" and blocked["failed"] == 2
        inspect = skill_example(skill, lifecycle, case="inspect-attempt")
        inspect["task"]["since_token"] = blocked["snapshot_token"]
        diagnosis = call_mcp_tool(process, lifecycle, inspect, 17)
        assert diagnosis["row"]["status"] == "BLOCK"
        assert diagnosis["input"] == baseline["task"]["items"][1]
        assert diagnosis["caveats"] == ["dependency_failed_or_missing:['parent']"]
        task = baseline["task"]
        parent = task.pop("items")[0]
        recovery = dict(
            task=dict(
                task,
                changes=[dict(parent, gate_status="PASS")],
                retry_ids=["parent"],
                detail_ids=["dependent"],
            )
        )
        assert call_mcp_tool(process, lifecycle, recovery, 7)["status"] == "BLOCK"
        recovery["task"]["since_token"] = blocked["snapshot_token"]
        recovered = call_mcp_tool(process, lifecycle, recovery, 8)
        assert recovered["status"] == "ok" and recovered["solver_invocations"] == 2
        inspect["task"]["since_token"] = recovered["snapshot_token"]
        recovered_detail = call_mcp_tool(process, lifecycle, inspect, 18)
        assert recovered_detail["row"]["status"] == "ok"
        assert recovered_detail["parent_digests"]["parent"]
        assert recovered["details"]["dependent"]["required_followups"][0]["energy_sigma0_ev"] == -2
        view = skill_example(skill, lifecycle, case="retry-page")
        assert call_mcp_tool(process, lifecycle, view, 9)["status"] == "BLOCK"
        view["task"]["since_token"] = recovered["snapshot_token"]
        view["task"]["snapshot_page"]["compare_to_token"] = blocked["snapshot_token"]
        page = call_mcp_tool(process, lifecycle, view, 10)
        assert page["view"] == "recorded_snapshot" and page["solver_invocations"] == 0
        assert page["rows"][0]["task_id"] == page["next_after"] == "dependent"
        assert page["details"] == recovered["details"]
        assert page["matching_row_count"] == 2 and page["removed_ids"] == []
        view["task"]["snapshot_page"]["after"] = page["next_after"]
        final_page = call_mcp_tool(process, lifecycle, view, 11)
        assert final_page["rows"][0]["task_id"] == "parent" and final_page["next_after"] is None

        import hashlib
        import json

        audit = skill_example(skill, lifecycle, case="unavailable-records")
        token = recovered["snapshot_token"]
        audit["task"]["since_token"] = token
        assert call_mcp_tool(process, lifecycle, audit, 12)["rows"] == []
        directory = tmp_path / "bridge-snapshots"
        manifest = json.loads((directory / f"{token}.json").read_bytes())
        shard = hashlib.sha256(b"parent").hexdigest()[0]
        (directory / "records" / f"{manifest['shards'][shard]}.json").write_bytes(b"{}")
        unavailable = call_mcp_tool(process, lifecycle, audit, 13)
        assert [row["task_id"] for row in unavailable["rows"]] == ["parent"]
        replay = {k: v for k, v in audit["task"].items() if k != "snapshot_page"}
        failed = call_mcp_tool(process, lifecycle, dict(task=dict(replay, changes=[])), 14)
        assert failed["caveats"] == ["snapshot_shard_recovery_requires_missing_inputs"]
        repaired = call_mcp_tool(
            process,
            lifecycle,
            dict(
                task=dict(replay, changes=[dict(parent, gate_status="PASS")]),
            ),
            15,
        )
        assert repaired["status"] == "ok" and repaired["reused"] == 1
        assert repaired["snapshot_token"] == token
        assert call_mcp_tool(process, lifecycle, audit, 16)["rows"] == []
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


def test_cancelled_allocation_and_retry_before_reuse():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    rows = [
        dict(
            system_id="frame",
            attempt=1,
            state="CANCELLED",
            job_id="31",
            remote_workdir="/fixture/one",
            prepared_s=1,
            observed_s=1801,
            dft_core_hours=0,
            scheduler_receipt=dict(
                JobId="31",
                WorkDir="/fixture/one",
                JobState="CANCELLED",
                AllocTRES="cpu=2,mem=8G,gres/gpu=2,gres/gpu:a100=2",
                ElapsedRaw=1800,
            ),
        ),
        dict(
            system_id="frame",
            attempt=2,
            state="TIMEOUT",
            job_id="32",
            remote_workdir="/fixture/two",
            prepared_s=1802,
            observed_s=3002,
            dft_core_hours=0,
            scheduler_receipt=dict(
                JobId="32",
                WorkDir="/fixture/two",
                JobState="TIMEOUT",
                AllocTRES="cpu=2,gres/gpu=3",
                ElapsedRaw=1200,
            ),
        ),
    ]
    reuse = dict(
        demand_id="frame",
        verified=True,
        replaced=True,
        eligible=True,
        result_id="frame-digest",
        prepared_s=3003,
        accepted_s=3010,
        gpu_hours=0,
        dft_core_hours=0,
        fee=0,
        currency="CNY",
    )
    workflow = dict(id="delivery", stages=["frame"], currency="CNY")

    def evaluate():
        result = fn(dict(tasks=rows, efficiency=dict(reuse=[reuse], workflows=[workflow])))
        assert result["status"] == "ok", result
        return result["efficiency"]["workflows"][0]

    exact = evaluate()
    assert exact["gpu_hours_bounds"] == [2, 2]
    assert exact["elapsed_s_bounds"] == [3009, 3009]
    assert exact["reused"] == ["frame"] and exact["retries"] == 1
    assert exact["fee_bounds"] == [0, None]
    workflow.update(
        window_complete=False,
        upper_bounds={
            "gpu_hours": dict(value=4, source_ref="allocation-budget"),
        },
    )
    limited = evaluate()
    assert limited["gpu_hours_bounds"] == [2, 4]
    assert limited["upper_bound_sources"] == {"gpu_hours": "allocation-budget"}
    assert limited["elapsed_s_bounds"] == [3009, None]
    rows[1]["scheduler_receipt"]["AllocTRES"] = "cpu=2"
    dropped = evaluate()
    assert dropped["gpu_hours_bounds"] == [1, 4]
    assert dropped["observed_gpu_hours"]["unknown"] == 1
    rows[1]["scheduler_receipt"]["AllocTRES"] = "gres/gpu=3,gres/gpu=4"
    ambiguous = fn(dict(tasks=rows, efficiency=dict(reuse=[reuse], workflows=[workflow])))
    assert ambiguous["status"] == "BLOCK"
    assert ambiguous["reason"] == "ambiguous_scheduler_gpu_allocation"


def test_stdio_1079_delivery_cost_and_paired_screening(tmp_path, monkeypatch):
    from time import perf_counter

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    origins, tasks, workflows = [], [], []
    for i in range(1079):
        origin = dict(
            pair_id=str(i),
            parent_id=f"parent-{i}",
            initial_hash=f"frame-{i}",
            metal=("Cu", "Ag")[i % 2],
            facet="111",
            adsorbate=("N", "NO")[i % 2],
            dft_settings_hash="fixture-profile",
            acceptance_rule="same-rule",
            environment="fixture",
            hardware="same-host",
        )
        origins.append(origin)
        for arm in "ABC":
            if arm == "C" and i == 0:
                continue
            key = f"{i}.{arm}"
            success = dict(
                origin,
                system_id=key,
                arm=arm,
                attempt=1,
                state="DONE",
                accepted=True,
                result_id=key,
                dft_core_hours=2.0,
                gpu_hours=0.0,
                elapsed_s=60.0,
                prepared_s=1,
                accepted_s=61,
                fee=2,
                currency="CNY",
                execution_started_s=2,
                execution_stopped_s=60,
            )
            if arm == "B" and i % 2 == 0:
                first = dict(
                    origin,
                    system_id=key,
                    arm=arm,
                    attempt=1,
                    state="CANCELLED",
                    dft_core_hours=1,
                    gpu_hours=0.25,
                    prepared_s=1,
                    elapsed_s=30,
                    fee=1,
                    currency="CNY",
                    execution_started_s=2,
                    execution_stopped_s=38,
                )
                tasks.append(first)
                success.update(
                    attempt=2,
                    prepared_s=31,
                    accepted_s=91,
                    execution_started_s=32,
                    execution_stopped_s=90,
                )
            if i == 0 and arm == "B":
                success.update(state="RUNNING", accepted=None, accepted_s=None, observed_s=65)
                success.pop("fee")
                success.pop("execution_stopped_s")
            tasks.append(success)
        workflows.append(
            dict(
                id=str(i),
                stages=[f"{i}.A", f"{i}.B", f"{i}.C"],
                currency="CNY",
                window_complete=i != 0,
                report_execution=i in (0, 1, 2),
            )
        )
    args = dict(
        tasks=tasks,
        efficiency=dict(closed=False, workflows=workflows),
        paired=dict(origins=origins, from_tasks=True, holdout_metals=["Cu"]),
    )
    process = start_mcp_server("compute")
    name = "chem_compute_campaign_evidence_matrix"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                server="chem-compute",
                tool=name,
                detail="full",
            ),
            2,
        )["tools"][0]["inputSchema"]
        start = perf_counter()
        result = call_mcp_tool(process, name, args, 3)
        print("1079 cost and ABC", round(perf_counter() - start, 4), "s", flush=True)
        assert result["status"] == "ok", result.get("reason")
        report = result["efficiency"]
        assert report["systems"] == 1079 * 3 - 1 and report["attempts"] == len(tasks)
        assert report["costs"]["gpu_hours"]["sum"] == approx(540 / 4)
        outstanding, control, retried = report["workflows"][:3]
        assert outstanding["incomplete"] == ["0.B", "0.C"]
        assert outstanding["elapsed_s_bounds"] == [64, None]
        assert outstanding["fee_bounds"] == [3, None]
        assert outstanding["dft_core_hours_bounds"] == [5, None]
        assert control["elapsed_s_bounds"] == [60, 60]
        assert retried["gpu_hours_bounds"] == [0.25, 0.25] and retried["retries"] == 1
        assert retried["elapsed_s_bounds"] == [90, 90]
        assert retried["execution_wall_time"]["busy_union_s_bounds"] == [88, 88]
        assert retried["execution_wall_time"]["observed"]["cumulative_s"] == 210
        assert outstanding["execution_wall_time"]["busy_union_s_bounds"] == [63, None]
        assert result["paired"]["missing"] == [["0", "C"]]
        assert all(
            row["decision"] == "insufficient_evidence" for row in result["paired"]["comparisons"]
        )
        bad = next(row for row in tasks if row["system_id"] == "1.C")
        bad["hardware"] = "incomparable"
        rejected = call_mcp_tool(process, name, args, 4)
        assert rejected["status"] == "BLOCK" and rejected["reason"] == "unmatched_hardware"
    finally:
        process.terminate()
        process.communicate(timeout=10)
