from copy import deepcopy
from hashlib import sha256

from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import (
    ROOT,
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)
from pytest import approx


def test_paired_retry_shared_overhead_and_withdrawal_stdio(tmp_path):
    tool = "chem_compute_campaign_evidence_matrix"
    args = skill_example("chem-real-compute-orchestration", tool,
                         case="paired-retry-overhead", reference="cases.md")
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="compute", tool=tool, detail="full"), 2
        )
        assert schema["tools"][0]["inputSchema"]["properties"]["paired"]["properties"]["from_tasks"]
        result = call_mcp_tool(process, tool, args, 3)
        assert result["status"] == "ok", result
        efficiency = result["efficiency"]
        assert efficiency["C_valid"]["rate_bounds"] == [1, 1]
        assert efficiency["P_first"]["bounds"] == [0.5, 0.5]
        assert efficiency["cost_only_systems"] == 2
        assert efficiency["costs"]["dft_core_hours"]["sum"] == 10
        workflow = efficiency["workflows"][0]
        assert workflow["dft_core_hours_bounds"] == [6, 6]
        assert workflow["gpu_hours_bounds"] == [0.5, None]
        assert workflow["incomplete"] == []
        paired = result["paired"]
        weighted = args["paired"].pop("overhead_allocation")
        unweighted = call_mcp_tool(process, tool, args, 31)["paired"]
        assert "unallocated_workflow_overhead" in unweighted["comparisons"][0]["decision_reasons"]
        assert unweighted["overhead_sensitivity"]["none"]["shared"]["dft_core_hours"][
            "unallocated_bounds"
        ] == [2, 2]
        args["paired"]["overhead_allocation"] = weighted
        assert paired["version"] == "paired-dft.v2"
        branch = next(row for row in paired["runs"] if row["arm"] == "B")
        assert (branch["state"], branch["acceptance_attempt"], branch["result_id"]) == (
            "FAILED",
            2,
            "r-b",
        )
        comparison = paired["comparisons"][0]
        assert comparison["metrics"]["first_force"]["delta"] == 1
        assert comparison["metrics"]["scf_iterations"]["delta"] == -5
        assert comparison["metrics"]["ionic_steps"]["delta"] == 0
        assert comparison["metrics"]["accepted"]["delta"] == 0
        assert comparison["arm_summary"]["B"]["dft_core_hours_bounds"] == [4, 4]
        overhead = paired["overhead"]
        assert overhead["shared"]["cost_bounds"]["dft_core_hours"] == [2, 2]
        assert overhead["B"]["cost_bounds"]["mlip_cpu_hours"] == [1, 1]
        assert overhead["B"]["cost_bounds"]["gpu_hours"] == [0.5, 0.5]
        assert overhead["B"]["cost_bounds"]["model_load_s"] == [18, 18]
        allocated = paired
        sensitivity = allocated["overhead_sensitivity"]
        assert allocated["overhead_allocation_complete"] is True
        assert sensitivity["none"]["shared"]["dft_core_hours"]["allocated_bounds"] == [0, 0]
        assert sensitivity["equal"]["shared"]["dft_core_hours"]["shares"] == {
            "A": [2 / 3, 2 / 3],
            "B": [2 / 3, 2 / 3],
            "C": [2 / 3, 2 / 3],
        }
        assert sensitivity["usage"]["shared"]["dft_core_hours"]["shares"] == {
            "A": [0.5, 0.5],
            "B": [1.0, 1.0],
            "C": [0.5, 0.5],
        }
        assert all(
            sensitivity[mode]["shared"]["dft_core_hours"]["conserved"]
            for mode in ("none", "equal", "usage")
        )
        assert (
            "unallocated_workflow_overhead" not in allocated["comparisons"][0]["decision_reasons"]
        )
        args["paired"]["overhead_allocation"]["shared"]["usage"]["C"] = 0
        invalid = call_mcp_tool(process, tool, args, 3)
        assert invalid["status"] == "error"
        assert invalid["error"]["code"] == "schema_validation_failed"
        del args["paired"]["overhead_allocation"]["shared"]["usage"]["C"]
        incomplete_reply = call_mcp_tool(process, tool, args, 3)
        assert incomplete_reply.get("paired"), incomplete_reply.get("reason")
        incomplete = incomplete_reply["paired"]
        assert incomplete["overhead_allocation_complete"] is False
        usage = incomplete["overhead_sensitivity"]["usage"]["shared"]["dft_core_hours"]
        assert usage["shares"] == {"A": [0, None], "B": [0, None]}
        assert usage["unallocated_bounds"] == [2, None]
        assert usage["conserved"] is False
        assert "unallocated_workflow_overhead" in incomplete["comparisons"][0]["decision_reasons"]
        args["paired"]["overhead_allocation"]["shared"]["usage"]["C"] = 1
        assert allocated["missing"] == [["pair", "C"]]

        review = args["tasks"][2]
        review.update(acceptance_withdrawn=True, withdrawal_source_ref="withdrawn-review")
        withdrawn = call_mcp_tool(process, tool, args, 4)["paired"]["comparisons"][0]
        assert withdrawn["metrics"]["accepted"]["delta"] is None
        assert withdrawn["metrics"]["accepted"]["roster_bounds"] == [-1, 0]
        assert withdrawn["arm_summary"]["B"]["dft_core_hours_bounds"] == [4, 4]
        assert withdrawn["dft_cost_sensitivity"]["usage"]["B"] == dict(
            dft_core_hours_bounds=[5, 5],
            dft_core_hours_per_unique_valid=None,
            roster_dft_core_hours_per_valid_bounds=[5, 5],
        )
        review.pop("acceptance_withdrawn")
        review.pop("withdrawal_source_ref")
        args["paired"]["overhead_system_ids"]["B"].append("clean-slab")
        assert call_mcp_tool(process, tool, args, 5)["reason"] == "duplicate_paired_overhead_system"
        args["paired"]["overhead_system_ids"]["B"].pop()
        assert call_mcp_tool(process, tool, args, 6)["paired"] == allocated
        for task in (args["tasks"][0], args["tasks"][-2]):
            task["job_id"] = "reused-allocation"
        assert (
            call_mcp_tool(process, tool, args, 61)["reason"]
            == "scheduler_allocation_reused_across_attempts"
        )
        for task in (args["tasks"][0], args["tasks"][-2]):
            task.pop("job_id")
        assert call_mcp_tool(process, tool, args, 62)["paired"] == allocated
        args["tasks"][-1]["state"] = "RUNNING"
        open_result = call_mcp_tool(process, tool, args, 7)
        assert open_result["paired"]["overhead"]["B"]["cost_bounds"]["gpu_hours"] == [0.5, None]
        assert open_result["efficiency"]["C_valid"]["rate_bounds"] == [1, 1]
        assert open_result["efficiency"]["dft_core_hours_per_valid"] is None
        args["tasks"][-1]["state"] = "COMPLETED"
        args["paired"]["overhead_system_ids"]["B"] = ["unknown"]
        assert call_mcp_tool(process, tool, args, 8)["reason"] == "missing_paired_overhead_system"
        args["paired"]["overhead_system_ids"]["B"] = ["model-start"]
        replay = args["tasks"][3]
        replay.update(
            state="COMPLETED",
            result_id="r-b",
            accepted=True,
            acceptance_withdrawn=True,
            withdrawal_source_ref="retracted-duplicate",
        )
        revoked = call_mcp_tool(process, tool, args, 9)
        assert revoked["efficiency"]["C_valid"]["lower"] == 1
        assert revoked["paired"]["comparisons"][0]["metrics"]["accepted"]["roster_bounds"] == [
            -1,
            0,
        ]
        assert revoked["efficiency"]["costs"]["dft_core_hours"]["sum"] == 10
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_finite_roster_stratified_variance_matches_hand_calculation():
    from chem_compute_campaign.paired_screening import _sampled_delta

    pairs = [
        (dict(metal="Cu", dft_core_hours=10), dict(dft_core_hours=12)),
        (dict(metal="Cu", dft_core_hours=10), dict(dft_core_hours=16)),
        (dict(metal="Ag", dft_core_hours=10), dict(dft_core_hours=20)),
        (dict(metal="Ag", dft_core_hours=10), dict(dft_core_hours=22)),
    ]
    result = _sampled_delta(
        pairs,
        "dft_core_hours",
        {("Cu",): (3, 2), ("Ag",): (2, 2)},
        ("metal",),
    )
    assert result == dict(
        population=5,
        observed_pairs=4,
        delta=6.8,
        standard_error=12**0.5 / 5,
        stratification_dimensions=["metal"],
    )
    assert (
        _sampled_delta(pairs[:1], "dft_core_hours", {("Cu",): (3, 2)}, ("metal",))["delta"] is None
    )


def test_paired_delivery_and_cross_batch_allocation_stdio(tmp_path):
    tool = "chem_compute_campaign_evidence_matrix"
    skill = "chem-real-compute-orchestration"
    args = skill_example(skill, tool, case="paired-delivery-allocation", reference="decisions.md")
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="compute", tool=tool, detail="full"),
            2,
        )["tools"][0]["inputSchema"]
        assert "overhead_allocation" in schema["properties"]["paired"]["properties"]

        def call(i):
            return call_mcp_tool(process, tool, args, i)

        base = call(3)
        assert base["status"] == "ok", base
        paired = base["paired"]
        comparison = paired["comparisons"][0]
        b = comparison["arm_summary"]["B"]
        assert b["dft_core_hours_bounds"] == [2, 2]
        assert b["roster_dft_core_hours_per_valid_bounds"] == [2, 2]
        assert b["execution_wall_time"]["observed"] == dict(
            elapsed_s=45,
            busy_union_s=35,
            cumulative_s=35,
        )
        assert b["delivery_wall_time"]["cohort_makespan_s_bounds"] == [60, 60]
        differences = comparison["workflow_difference_bounds"]
        assert differences["busy_union_s_bounds"] == [-5, -5]
        assert differences["cohort_makespan_s_bounds"] == [-10, -10]
        assert differences["allocation_modes"]["usage"]["dft_core_hours_bounds"] == [-1.75, -1.75]
        reuse = paired["allocation_reuse"][0]
        assert reuse["charged_fraction"] == 0.25
        for metric, original in (("dft_core_hours", 4), ("gpu_hours", 2)):
            assert reuse["source_cost_bounds"][metric] == [original, original]
            assert reuse["charged_cost_bounds"][metric] == [original / 4] * 2
            assert reuse["unassigned_cost_bounds"][metric] == [3 * original / 4] * 2
        shares = paired["overhead_sensitivity"]["usage"]["shared"]["dft_core_hours"]["shares"]
        assert shares == {"A": [0.25, 0.25], "B": [0.5, 0.5], "C": [0.25, 0.25]}

        retry = args["tasks"][2]
        completed = deepcopy(retry)
        for key in ("accepted", "accepted_s", "execution_stopped_s"):
            retry.pop(key)
        retry.update(state="RUNNING", observed_s=48, dft_core_hours=0.5)
        inflight = call(4)["paired"]["comparisons"][0]
        b = inflight["arm_summary"]["B"]
        assert b["execution_wall_time"]["busy_union_s_bounds"] == [23, None]
        assert b["dft_core_hours_bounds"] == [1.5, None]
        assert b["roster_unique_valid_bounds"] == [0, 1]
        assert b["roster_dft_core_hours_per_valid_bounds"] == [1.5, None]
        assert b["delivery_wall_time"]["cohort_makespan_s_bounds"] == [None, None]
        assert inflight["workflow_difference_bounds"]["busy_union_s_bounds"] == [-17, None]
        assert inflight["workflow_difference_bounds"]["allocation_modes"]["usage"][
            "roster_dft_core_hours_per_valid_bounds"
        ] == [-2.25, None]
        observed = args["tasks"][1]
        observed["observed_core_hours"] = observed.pop("dft_core_hours")
        retry["observed_core_hours"] = retry.pop("dft_core_hours")
        assert call(40)["paired"]["comparisons"][0]["arm_summary"]["B"][
            "dft_core_hours_bounds"
        ] == [1.5, None]
        observed["dft_core_hours"] = observed.pop("observed_core_hours")
        args["tasks"][2] = completed

        alternative = args["tasks"][3]
        screened = {
            key: value
            for key, value in alternative.items()
            if key not in {"accepted_s", "result_id", "execution_started_s", "execution_stopped_s"}
        }
        screened.update(
            state="SCREENED_OUT",
            accepted=False,
            execution_skipped=True,
            dft_core_hours=0,
            mlip_cpu_hours=0.125,
            screening_source_ref="model-selection",
        )
        screened.pop("hardware")
        args["tasks"][3] = screened
        c = call(41)["paired"]["comparisons"][1]["arm_summary"]["C"]
        assert c["screened_out"] == 1
        assert c["roster_acceptance_bounds"] == [0, 0]
        assert c["roster_dft_core_hours_per_valid_bounds"] == [None, None]
        assert c["other_resource_bounds"]["mlip_cpu_hours"] == [0.125, 0.125]
        screened["job_id"] = "actually-submitted"
        assert call(42)["reason"] == "invalid_paired_screened_out_receipt"
        args["tasks"][3] = alternative
        assert call(43) == base

        other_batch = deepcopy(args["tasks"][-1])
        other_batch.update(system_id="clean-prior")
        other_batch["allocation_share"]["fraction"] = 0.8
        args["tasks"].append(other_batch)
        refs = args["paired"]["overhead_system_ids"]["shared"]
        refs.append("clean-prior")
        assert call(5)["reason"] == "scheduler_allocation_overallocated"
        other_batch["allocation_share"]["fraction"] = 0.75
        total = call(6)["paired"]
        assert total["allocation_reuse"][0]["unassigned_fraction"] == 0
        assert total["overhead"]["shared"]["cost_bounds"]["dft_core_hours"] == [4, 4]
        refs.pop()
        args["tasks"].pop()
        assert call(7) == base

        origin = args["paired"]["origins"][0]
        sibling = dict(origin, pair_id="q", parent_id="second-slab", initial_hash="second-geometry")
        args["paired"]["origins"].append(sibling)
        other = (
            completed
            | sibling
            | dict(
                system_id="b-q",
                attempt=1,
                result_id="b-q-result",
                prepared_s=18,
                execution_started_s=22,
                execution_stopped_s=50,
                accepted_s=75,
            )
        )
        args["tasks"].append(other)
        parallel = call(8)["paired"]["comparisons"][0]["arm_summary"]["B"]
        assert parallel["execution_wall_time"]["observed"] == dict(
            elapsed_s=45,
            busy_union_s=45,
            cumulative_s=63,
        )
        assert parallel["delivery_wall_time"]["cohort_makespan_s_bounds"] == [65, 65]
        assert parallel["roster_dft_core_hours_per_valid_bounds"] == [1.5, 1.5]
        other.update(acceptance_withdrawn=True, withdrawal_source_ref="review-revoked")
        withdrawn = call(9)["paired"]["comparisons"][0]["arm_summary"]["B"]
        assert withdrawn["delivery_wall_time"]["cohort_makespan_s_bounds"] == [60, None]
        assert withdrawn["roster_dft_core_hours_per_valid_bounds"] == [1.5, 3]
        args["tasks"].pop()
        args["paired"]["origins"].pop()
        assert call(10) == base
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_pair_draw_keeps_holdout_populations_separate_and_uses_frozen_labels():
    from test_bridge_replay import matrix

    rows = [
        dict(
            pair_id=str(i),
            parent_id=f"p{i}",
            initial_hash=f"hash-{i}",
            metal="Cu" if i < 4 else "Ag",
            facet="111",
            adsorbate="NO",
            model_version="design-model",
            dft_settings_hash="pbe",
            acceptance_rule="intact",
            environment="host",
            dft_resource_profile="8-cpu-no-gpu",
            clean_reference_sha256="f" * 64,
        )
        for i in range(5)
    ]
    plan = dict(
        origins=rows, holdout_metals=["Cu"], stratify_by=["model_version"], seed=6, per_stratum=1
    )
    design = matrix(paired=plan)["paired"]["design"]
    assert matrix(paired=dict(plan, origins=list(reversed(rows))))["paired"]["design"] == design
    assert {row["split"]: row["inclusion_probability"] for row in design} == {
        "test": 0.25,
        "development": 1.0,
    }
    plan["runs"] = [
        dict(
            row,
            arm=arm,
            model_version="actual-arm-model",
            dft_core_hours=cost,
            accepted=arm == "A" or row["metal"] == "Ag",
        )
        for row in design
        for arm, cost in (("A", 2), ("B", 1 if row["metal"] == "Cu" else 8))
    ]
    report = matrix(paired=plan)["paired"]
    contrasts = {
        row["split"]: row
        for row in report["comparisons"]
        if row["metal"] is None and row["arm"] == "B"
    }
    test = contrasts["test"]["metrics"]
    development = contrasts["development"]["metrics"]
    assert test["dft_core_hours"]["finite_roster"]["population"] == 4
    assert test["dft_core_hours"]["finite_roster"]["delta"] == -1
    assert test["accepted"]["roster_bounds"] == [-1, 0.5]
    assert development["dft_core_hours"]["finite_roster"]["population"] == 1
    assert development["dft_core_hours"]["finite_roster"]["delta"] == 6
    assert development["accepted"]["roster_bounds"] == [0, 0]
    assert "partial_sampled_roster" in contrasts["test"]["decision_reasons"]
    plan["runs"][0]["clean_reference_sha256"] = "e" * 64
    assert matrix(paired=plan)["reason"] == "unmatched_clean_reference"
    plan["runs"][0]["clean_reference_sha256"] = "f" * 64
    for row in rows:
        row.pop("dft_resource_profile")
    plan["runs"][0]["dft_resource_profile"] = "16-cpu-no-gpu"
    assert matrix(paired=plan)["reason"] == "unmatched_dft_resource_profile"


def test_trial_priority_withheld_for_mixed_dft_cost_basis():
    from test_bridge_replay import matrix

    origins = [
        dict(
            pair_id=str(i),
            parent_id=f"p{i}",
            initial_hash=f"f{i}",
            metal="Cu",
            facet="111",
            adsorbate="NO",
            dft_settings_hash="settings",
            acceptance_rule="intact",
            environment="same-build",
        )
        for i in range(2)
    ]
    runs = [
        dict(
            origin,
            arm=arm,
            hardware="same-cpu",
            accepted=True,
            identity_retained=True,
            top_k_recall=1,
            false_elimination_rate=0,
            dft_core_hours=hours,
            result_id=origin["pair_id"],
        )
        for origin in origins
        for arm, hours in (("A", 4), ("B", 2))
    ]
    plan = dict(
        origins=origins,
        holdout_metals=["Cu"],
        runs=runs,
        limits=dict(
            min_recall=1, max_false_elimination=0, max_acceptance_loss=0, max_identity_loss=0
        ),
    )
    assert matrix(paired=plan)["paired"]["comparisons"][0]["decision"] == "prioritize_height_test"
    for row in runs[2:]:
        row["hardware"] = "different-cpu"
    comparison = matrix(paired=plan)["paired"]["comparisons"][0]
    assert comparison["metrics"]["dft_core_hours"]["delta"] == -2
    assert comparison["decision"] == "insufficient_evidence"
    assert comparison["decision_reasons"] == ["mixed_dft_cost_basis"]


def test_shared_dft_charge_can_reverse_trial_priority():
    from test_bridge_replay import matrix

    origins = [
        dict(
            pair_id=str(i),
            parent_id=f"parent-{i}",
            initial_hash=f"geometry-{i}",
            metal="Cu",
            facet="111",
            adsorbate="NO",
            dft_settings_hash="pbe",
            acceptance_rule="intact",
            environment="same-build",
        )
        for i in range(2)
    ]
    attempts = [
        dict(
            origin,
            system_id=f"{arm}-{origin['pair_id']}",
            arm=arm,
            attempt=1,
            state="COMPLETED",
            hardware="cpu",
            accepted=True,
            identity_retained=True,
            top_k_recall=1,
            false_elimination_rate=0,
            dft_core_hours=hours,
            result_id=f"{arm}-{origin['pair_id']}",
        )
        for origin in origins
        for arm, hours in (("A", 4), ("B", 3))
    ]
    overhead = dict(
        system_id="shared-clean",
        attempt=1,
        cost_only=True,
        state="COMPLETED",
        dft_core_hours=6,
    )
    plan = dict(
        origins=origins,
        holdout_metals=["Cu"],
        from_tasks=True,
        closed=True,
        limits=dict(
            min_recall=1, max_false_elimination=0, max_acceptance_loss=0, max_identity_loss=0
        ),
    )
    assert matrix(tasks=attempts, paired=plan)["paired"]["comparisons"][0]["decision"] == (
        "prioritize_height_test"
    )
    plan.update(
        overhead_system_ids={"shared": ["shared-clean"]},
        overhead_allocation={"shared": {"usage": {"A": 1, "B": 4, "C": 1}}},
    )
    report = matrix(tasks=[*attempts, overhead], paired=plan)["paired"]
    comparison = report["comparisons"][0]
    assert comparison["metrics"]["dft_core_hours"]["parent_mean_t95"] == [-1, -1]
    costs = comparison["dft_cost_sensitivity"]
    assert [
        [costs[mode][arm]["dft_core_hours_per_unique_valid"] for arm in "AB"]
        for mode in ("none", "equal", "usage")
    ] == [[4, 3], [5, 4], [4.5, 5]]
    gains = comparison["workflow_difference_bounds"]["allocation_modes"]
    assert [
        gains[mode]["roster_dft_core_hours_per_valid_bounds"] for mode in ("none", "equal", "usage")
    ] == [
        [-1, -1],
        [-1, -1],
        [0.5, 0.5],
    ]
    assert comparison["decision"] == "retain_direct_control"
    assert comparison["decision_reasons"] == ["cost_per_valid_result_not_lower"]
    plan["overhead_allocation"]["shared"]["usage"] = dict.fromkeys("ABC", 1e308)
    trial = matrix(tasks=[*attempts, overhead], paired=plan)["paired"]
    assert trial["overhead_sensitivity"]["usage"]["shared"]["dft_core_hours"]["conserved"]
    assert trial["comparisons"][0]["decision"] == "prioritize_height_test"
    open_bill = dict(overhead, state="RUNNING")
    incomplete = matrix(tasks=[*attempts, open_bill], paired=plan)["paired"]["comparisons"][0]
    assert incomplete["decision_reasons"] == ["cost_per_valid_result_unresolved"]
    assert incomplete["dft_cost_sensitivity"]["usage"]["B"]["dft_core_hours_bounds"] == [8, None]
    # Different chemistry groups may share the bill without known subgroup usage.
    origins[1]["facet"] = "100"
    for row in attempts[2:]:
        row["facet"] = "100"
    scoped = matrix(tasks=[*attempts, overhead], paired=plan)["paired"]["comparisons"]
    local = next(row for row in scoped if row["facet"] == "100" and row["arm"] == "B")
    pooled = next(row for row in scoped if row["metal"] == "Cu" and row["facet"] is None)
    assert local["dft_cost_sensitivity"]["usage"]["B"]["dft_core_hours_bounds"] == [3, 5]
    assert local["decision"] == "insufficient_evidence"
    assert local["dft_cost_scope"] == "subset"
    assert pooled["dft_cost_scope"] == "campaign"
    assert pooled["dft_cost_sensitivity"]["usage"]["B"]["dft_core_hours_bounds"] == [8, 8]
    tiny_bill = dict(overhead, dft_core_hours=5e-324)
    ledger = matrix(tasks=[*attempts, tiny_bill], paired=plan)["paired"]["overhead_sensitivity"]
    assert ledger["usage"]["shared"]["dft_core_hours"]["allocated_bounds"] == [5e-324, 5e-324]


def test_holdout_metal_bounds_distinguish_candidate_and_parent_populations():
    from scipy.stats import t
    from test_bridge_replay import matrix

    origins = [
        dict(
            pair_id=str(i),
            parent_id=f"p{i}",
            initial_hash=f"geometry-{i}",
            metal="Cu" if i < 7 else "Ag",
            facet="111" if i < 6 else "100",
            adsorbate="NO",
            dft_settings_hash="pbe",
            acceptance_rule="intact",
            environment="cpu",
            **({"rotation_group": "cu-family"} if i < 6 else {}),
        )
        for i in range(8)
    ]
    runs = [
        dict(
            origin,
            arm=arm,
            hardware="cpu",
            accepted=(True if arm == "A" or i < 5 else None if i == 5 else False),
            dft_core_hours=hours,
            result_id=f"{arm}-{i}",
        )
        for i, origin in enumerate(origins)
        for arm, hours in (("A", 4), ("B", 3))
    ]
    report = matrix(paired=dict(origins=origins, runs=runs, holdout_metals=["Cu"]))["paired"]
    metal = next(
        row
        for row in report["comparisons"]
        if row["metal"] == "Cu" and row["facet"] is None and row["arm"] == "B"
    )
    assert metal["split"] == "test" and metal["population"] == 7
    metric = metal["metrics"]["accepted"]
    assert (metric["parents"], metric["roster_parents"], metric["pairs"]) == (2, 2, 6)
    assert metric["delta"] == -0.5
    assert metric["parent_mean_t95"] == approx(t.interval(0.95, 1, loc=-0.5, scale=0.5))
    assert metric["roster_bounds"] == approx([-2 / 7, -1 / 7])
    assert metric["parent_roster_bounds"] == approx([-7 / 12, -0.5])
    assert metal["arm_summary"]["B"]["roster_acceptance_bounds"] == approx([5 / 7, 6 / 7])
    assert metal["arm_summary"]["B"]["dft_core_hours_bounds"] == [21, 21]
    assert all(
        row["split"] == "development" for row in report["comparisons"] if row["metal"] == "Ag"
    )


def test_paired_ml_relabel_preserves_screen_uncertainty_stdio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packages/chem_compute_ml/tests"))
    from chem_compute_ml.aligned_validation import digest
    from test_aligned_frames import paired_case

    tool = "chem_compute_campaign_evidence_matrix"
    args = skill_example(
        "chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="paired"
    )
    frames = paired_case()
    args["arguments"].update(aligned_frames=frames["aligned_frames"])
    plan = args["arguments"]["pair_plan"]
    plan.update(arms={"B": "m1"})
    plan.pop("budget_comparisons")
    missing = [row for row in frames["aligned_frames"] if row["candidate_id"] == "2"]
    references = [row.pop("dft") for row in missing]
    for row in missing:
        row["reference_pending"] = True
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        for request_id, server, name in ((2, "compute", tool), (3, "mlip", args["tool"])):
            schema = call_mcp_tool(
                process,
                "chem_compute_list_tools",
                dict(server=server, tool=name, detail="full"),
                request_id,
            )
            assert schema["tools"][0]["inputSchema"]
        before = call_mcp_tool(process, "chem_compute_call_tool", args, 4)["result"]["aligned"]
        audit = before["screening"][0]
        assert audit["top_k_recall"] is None and audit["false_elimination_bounds"][
            "upper"
        ] == approx(2 / 3)
        plan["expected_design_sha256"] = {
            audit["comparison_group"]: {"B": audit["design_sha256"]},
        }

        def replay(export, request_id, *, tasks=None):
            return call_mcp_tool(
                process,
                tool,
                dict(
                    paired={k: export[k] for k in ("paired", "paired_sha256")}
                    | (
                        dict(
                            from_tasks=True,
                            closed=True,
                            limits=dict(
                                min_recall=0.5,
                                max_false_elimination=2 / 3,
                                max_acceptance_loss=0,
                                max_identity_loss=0,
                            ),
                        )
                        if tasks is not None
                        else {}
                    ),
                    **({"tasks": tasks} if tasks is not None else {}),
                ),
                request_id,
            )

        early = replay(before, 5)["paired"]
        assert len(early["screening"]) == 1
        observed = early["screening"][digest(audit)]
        assert observed["pool_top_k_recall"] is None
        assert observed["false_elimination_bounds"] == audit["false_elimination_bounds"]
        assert observed["finite_pool_bounds"]["false_elimination_rate"] == approx([0.5, 2 / 3])
        assert observed["finite_pool_bounds"]["top_k_recall"] == [0, 1]
        tasks = [
            dict(
                origin,
                arm=arm,
                system_id=f"{arm}-{origin['pair_id']}",
                attempt=1,
                state="COMPLETED",
                hardware="cpu",
                accepted=True,
                identity_retained=True,
                result_id=f"{arm}-{origin['pair_id']}",
                dft_core_hours=cost,
                **({"top_k_recall": 1, "false_elimination_rate": 0} if arm == "A" else {}),
            )
            for origin in before["paired"]["origins"]
            for arm, cost in (("A", 4), ("B", 3))
        ]
        joined = replay(before, 40, tasks=tasks)["paired"]["comparisons"][0]
        assert "screening_pool_limits_unresolved_or_exceeded" in joined["decision_reasons"]
        assert joined["arm_summary"]["B"]["dft_core_hours_bounds"] == [9, 9]
        for row, reference in zip(missing, references, strict=True):
            row["dft"] = reference
            row.pop("reference_pending")
        after = call_mcp_tool(process, "chem_compute_call_tool", args, 6)["result"]["aligned"]
        verified = after["screening"][0]
        assert verified["design_pinned"] and verified["status"] == "census"
        final = replay(after, 7)["paired"]
        observed = final["screening"][digest(verified)]
        assert observed["pool_false_elimination_rate"] == approx(2 / 3)
        assert observed["finite_pool_bounds"]["false_elimination_rate"] == approx([2 / 3, 2 / 3])
        rebound = replay(after, 41, tasks=tasks)["paired"]["comparisons"][0]
        assert "screening_pool_limits_unresolved_or_exceeded" not in rebound["decision_reasons"]
        assert rebound["arm_summary"]["B"]["dft_core_hours_bounds"] == [9, 9]
        assert rebound["metrics"]["top_k_recall"]["pairs"] == 1
        assert rebound["decision"] == "prioritize_height_test"
        # A signed pool cannot qualify a subgroup with missing coverage.
        incomplete = [row for row in tasks if row["system_id"] != "A-2"]
        scoped = replay(after, 42, tasks=incomplete)["paired"]["comparisons"][0]
        assert "screening_pool_scope_unresolved" in scoped["decision_reasons"]
        assert scoped["decision"] == "insufficient_evidence"
        assert all(row["decision"] == "insufficient_evidence" for row in final["comparisons"])
        assert final["causal_savings"] is None

        altered = deepcopy(after)
        altered["paired"]["runs"][0]["pool_false_elimination_rate"] = 0
        assert replay(altered, 8)["reason"] == "paired_export_hash_mismatch"
        altered["paired_sha256"] = digest(altered["paired"])
        assert replay(altered, 9)["reason"] == "paired_screen_evidence_hash_mismatch"
        assert replay(after, 10)["paired"] == final

        args["arguments"]["aligned_frames"] = candidates = [
            row for row in frames["aligned_frames"] if row["ml"]["weight_ref"] == "m1"
        ]
        for i in range(3, 6):
            candidate = deepcopy(candidates[0])
            candidate.update(
                candidate_id=str(i), pair_id=str(i), parent_id=str(i), initial_hash=str(i) * 64
            )
            candidate["ml"]["energy_ev"] = candidate["dft"]["energy_ev"] = i
            candidates.append(candidate)
        for row in candidates[1:]:
            row["dft"].pop("valid")
        plan.pop("expected_design_sha256")
        plan.update(sampling="stratified_srswor", draw=dict(seed=2, rejected_per_stratum=2))
        drawn = call_mcp_tool(process, "chem_compute_call_tool", args, 11)["result"]["aligned"]
        audit = drawn["screening"][0]
        assert [row["inclusion_probability"] for row in audit["draw"]] == [0.4, 0.4]
        plan["expected_design_sha256"] = {audit["comparison_group"]: {"B": audit["design_sha256"]}}
        for i, row in enumerate(audit["draw"]):
            candidates[int(row["candidate_id"])]["dft"]["valid"] = bool(i)
        sampled = call_mcp_tool(process, "chem_compute_call_tool", args, 12)["result"]["aligned"]
        report = sampled["screening"][0]
        assert report["design_pinned"] and report["false_elimination_rate"] == approx(5 / 7)
        projected = replay(sampled, 13)["paired"]["screening"][digest(report)]
        assert projected["screening_standard_error"] == approx(
            (25 * 0.6 * (2 / 7) ** 2 / 4) ** 0.5 / 3.5
        )
        assert projected["pool_top_k_recall"] is None
        assert projected["false_elimination_interval"] == report["false_elimination_interval"]
        assert projected["finite_pool_bounds"]["false_elimination_rate"] == approx([0.5, 0.8])

        args["arguments"]["aligned_frames"] = frames["aligned_frames"]
        plan.update(arms={"B": "m1", "C": "m2"})
        for key in ("expected_design_sha256", "sampling", "draw"):
            plan.pop(key)
        # Restore the shared references, giving C's preferred candidate an unknown label.
        for row in frames["aligned_frames"]:
            row["dft"]["valid"] = True
            if row["candidate_id"] == "2":
                row["dft"].pop("valid")
        partial = call_mcp_tool(process, "chem_compute_call_tool", args, 20)["result"]["aligned"]
        report = replay(partial, 21)["paired"]
        [contrast] = report["screening_contrasts"]
        assert contrast["arms"] == ["B", "C"] and contrast["pairs"] == 3
        assert contrast["difference_bounds"]["false_elimination_rate"] == approx([0, 0.5])
        for row in frames["aligned_frames"]:
            row["dft"]["valid"] = row["candidate_id"] != "2"
        excluded = call_mcp_tool(process, "chem_compute_call_tool", args, 25)["result"]["aligned"]
        [completed_contrast] = replay(excluded, 26)["paired"]["screening_contrasts"]
        assert completed_contrast["difference_bounds"]["false_elimination_rate"] == [0.5, 0.5]
        for row in frames["aligned_frames"]:
            row["dft"]["valid"] = True
        census = call_mcp_tool(process, "chem_compute_call_tool", args, 22)["result"]["aligned"]
        [contrast] = replay(census, 23)["paired"]["screening_contrasts"]
        assert contrast["difference_bounds"]["top_k_recall"] == [-1, -1]
        assert contrast["difference_bounds"]["false_elimination_rate"] == [0, 0]
        changed = deepcopy(census)
        changed["paired"]["runs"] = [
            run for run in census["paired"]["runs"] if (run["pair_id"], run["arm"]) != ("2", "C")
        ]
        changed["paired_sha256"] = digest(changed["paired"])
        assert "screening_contrasts" not in replay(changed, 24)["paired"]

        inject = deepcopy(after["paired"])
        inject["from_tasks"] = True
        row = dict(inject["runs"][0], accepted=True)
        row.pop("evidence_sha256")
        inject["runs"][0] = row
        assert (
            call_mcp_tool(process, tool, {"paired": inject}, 14)["reason"]
            == "unbound_paired_task_evidence"
        )
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_accounting_observations_stdio(tmp_path):
    tool = "chem_compute_campaign_evidence_matrix"
    request = skill_example("chem-real-compute-orchestration", tool, case="allocation-observations")
    task = request["tasks"][0]
    job = task["scheduler_receipt"]
    older, latest = job["accounting_observations"]
    latest["steps"] = [{"JobId": "12_3.batch", "AllocCPUS": 4, "ElapsedRaw": 1800}]
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="compute", tool=tool, detail="full"), 2
        )
        assert (
            "comparison_window"
            in schema["tools"][0]["inputSchema"]["properties"]["efficiency"]["properties"]
        )
        result = call_mcp_tool(process, tool, request, 3)["efficiency"]
        assert result["costs"]["dft_core_hours"]["sum"] == 2
        evidence = result["focused_attempts"]["static"]["accounting_sources"][0]
        assert evidence["accounting_source_ref"] == "accounting-20"
        job["accounting_observations"].append(
            dict(
                latest,
                source_ref="accounting-20-duplicate",
                steps=[{"JobId": "12_3.batch", "AllocCPUS": 999}],
            )
        )
        assert call_mcp_tool(process, tool, request, 19)["efficiency"] == result
        job["accounting_observations"].pop()
        job["accounting_observations"].append(dict(latest, ElapsedRaw=3600))
        assert (
            call_mcp_tool(process, tool, request, 4)["reason"]
            == "conflicting_scheduler_accounting_observation"
        )
        job["accounting_observations"].pop()
        job["as_of_s"] = 15
        assert (
            call_mcp_tool(process, tool, request, 5)["efficiency"]["costs"]["dft_core_hours"]["sum"]
            == 1
        )
        job["as_of_s"] = 30
        latest.update(allocation_segments=[], allocation_segments_complete=False)
        assert (
            call_mcp_tool(process, tool, request, 6)["efficiency"]["costs"]["dft_core_hours"]["sum"]
            is None
        )
        latest.pop("allocation_segments")
        latest.pop("allocation_segments_complete")
        assert call_mcp_tool(process, tool, request, 7)["efficiency"] == result
        # An in-progress teardown replaces the running snapshot, not its charge twice.
        latest.update(JobState="COMPLETING", AllocTRES="gres/gpu=2")
        active = call_mcp_tool(process, tool, request, 20)["efficiency"]
        assert active["pending_costs"]["dft_core_hours"]["sum"] == 2
        assert active["pending_costs"]["gpu_hours"]["sum"] == 1
        assert active["pending_outcomes"] == 1
        assert active["unique_valid"] == 0
        assert active["dft_core_hours_per_valid"] is None
        assert active["dft_core_hours_per_valid_bounds"] == [2, None]
        latest.pop("AllocCPUS")
        missing = call_mcp_tool(process, tool, request, 21)["efficiency"]
        assert missing["pending_costs"]["dft_core_hours"]["sum"] is None
        assert missing["pending_costs"]["gpu_hours"]["sum"] == 1
        task.update(accepted=True, result_id="static-result")
        assert call_mcp_tool(process, tool, request, 22)["reason"] == "receipt_outcome_conflict"
        latest.update(JobState="COMPLETED", AllocCPUS=4)
        done = call_mcp_tool(process, tool, request, 23)["efficiency"]
        assert done["dft_core_hours_per_valid"] == 2
        assert done["cost_per_valid_result_bounds"]["gpu_hours"] == [1, 1]
        # Without SLUID a requeue used to erase the timed-out allocation:
        # 2 core-hours per valid result instead of requiring separate attempts.
        for row in (job, older, latest):
            row.pop("SLUID")
        older.update(JobState="TIMEOUT", Restarts="0")
        latest.update(RestartCnt="1")
        conflict = call_mcp_tool(process, tool, request, 24)
        assert conflict["reason"] == "scheduler_accounting_observation_identity_mismatch"
        assert "efficiency" not in conflict
        # Explicit, distinct allocation receipts retain the first charge.
        first = dict(task, scheduler_receipt=dict(older, SLUID="first"),
                     queue_episodes=[dict(episode_id=1, queued_s=0, started_s=10)])
        first.pop("accepted")
        first.pop("result_id")
        retry = dict(task, attempt=2, scheduler_receipt=dict(latest, SLUID="retry"),
                     queue_episodes=[dict(episode_id=2, queued_s=20, started_s=35)])
        ledger = dict(request, tasks=[retry, first, first])
        billed = call_mcp_tool(process, tool, ledger, 27)["efficiency"]
        assert billed["dft_core_hours_per_valid"] == 3 and billed["unique_valid"] == 1
        assert billed["queue_s_bounds"] == [25, 25]
        first["scheduler_receipt"].pop("ElapsedRaw")
        partial = call_mcp_tool(process, tool, ledger, 28)["efficiency"]
        assert partial["dft_core_hours_per_valid"] is None
        assert partial["dft_core_hours_per_valid_bounds"] == [2, None]
        older.update(JobState="PENDING", Restarts="01", Start="2025-01-01T01:00:00")
        latest.update(StartTime="2025-01-01T02:00:00")
        assert call_mcp_tool(process, tool, request, 25)["efficiency"]["dft_core_hours_per_valid"] == 2
        older["JobState"] = "RUNNING"
        assert call_mcp_tool(process, tool, request, 26)["reason"] == conflict["reason"]
        older["Start"] = latest["StartTime"]
        older["WorkDir"] = "/other"
        assert (
            call_mcp_tool(process, tool, request, 8)["reason"]
            == "scheduler_accounting_observation_identity_mismatch"
        )
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_shared_allocation_and_traceable_costs():
    from test_bridge_replay import matrix

    receipt = dict(
        JobId="77_4",
        WorkDir="/run",
        target="lab",
        SLUID="one",
        JobState="COMPLETED",
        ElapsedRaw=3600,
        AllocCPUS=4,
        AllocTRES="gres/gpu=2",
        hardware="node-a",
    )
    rows = [
        dict(
            system_id=task_id,
            task_id=task_id,
            attempt=1,
            engine="vasp",
            job_id="77_4",
            remote_workdir="/run",
            scheduler_receipt=receipt,
            allocation_share={"fraction": share, "source_ref": "attribution"},
            intervention_events=[
                dict(event_id=1, task_id=task_id, source_ref="review", human_s=2),
                dict(event_id=2, task_id=task_id, source_ref="handoff"),
            ],
        )
        for task_id, share in (("a", 0.25), ("b", 0.75))
    ]
    rows[0]["collection_receipt"] = dict(
        task_id="a",
        status="ok",
        result=dict(remote_workdir="/run", transfer_summary={"transferred_bytes": 10}),
    )
    rows[1].update(
        mlip_output_hash="f" * 64,
        mlip_receipt=dict(
            task_id="b",
            result=dict(
                output_hash="f" * 64,
                integrity_passed=True,
                model_load_seconds=3,
                model_identity={"weights_sha256": "a" * 64},
            ),
        ),
    )
    result = matrix(tasks=rows, efficiency={"closed": True})["efficiency"]
    assert result["costs"]["dft_core_hours"]["sum"] == 4
    assert result["by"]["hardware"]["node-a"]["gpu_hours"]["sum"] == 2
    assert result["costs"]["model_load_s"]["sum"] == 3
    assert result["costs"]["transfer_bytes"]["sum"] == 10
    assert result["human_seconds_bounds"] == [4, None]
    rows[1]["allocation_share"]["fraction"] = 0.8
    assert matrix(tasks=rows, efficiency={})["reason"] == "scheduler_allocation_overallocated"
    rows[1]["allocation_share"]["fraction"] = 0.75
    rows[1]["intervention_events"][1]["task_id"] = "a"
    assert matrix(tasks=rows, efficiency={})["reason"] == "intervention_event_identity_mismatch"


def test_c_valid_and_p_first_are_explicit_right_censored_metrics():
    from test_bridge_replay import matrix

    rows = [
        dict(
            system_id="a",
            attempt=1,
            state="FAILED",
            submitted=True,
            scheduler_accepted=True,
            accepted=False,
            dft_core_hours=1,
        ),
        dict(
            system_id="a",
            attempt=2,
            state="COMPLETED",
            submitted=True,
            scheduler_accepted=True,
            accepted=True,
            result_id="ra",
            dft_core_hours=2,
        ),
        dict(
            system_id="b",
            attempt=1,
            state="RUNNING",
            submitted=True,
            scheduler_accepted=True,
            observed_s=10,
            dft_core_hours=1,
        ),
        dict(
            system_id="c",
            attempt=1,
            state="COMPLETED",
            submitted=True,
            scheduler_accepted=True,
            accepted=True,
            dft_core_hours=2,
        ),
    ]
    report = matrix(tasks=rows, efficiency={"closed": False})["efficiency"]
    assert report["C_valid"] == {
        "value": 1,
        "lower": 1,
        "upper": None,
        "denominator": 3,
        "rate_bounds": [1 / 3, None],
        "resolved": False,
    }
    assert report["P_first"]["yes"] == 1
    assert report["P_first"]["denominator"] == 3
    assert report["P_first"]["pending"] == 1
    assert report["P_first"]["bounds"] == [1 / 3, 2 / 3]
    rows[2].update(state="COMPLETED", accepted=False, result_id=None)
    closed = matrix(tasks=rows, efficiency={"closed": True})["efficiency"]
    assert closed["C_valid"] == {
        "value": 1,
        "lower": 1,
        "upper": 2,
        "denominator": 3,
        "rate_bounds": [1 / 3, 2 / 3],
        "resolved": False,
    }
    assert closed["P_first"]["final_rate"] == 1 / 3
    assert closed["P_first"]["resolved"] is True
    assert closed["report_boundary"]["scientific_claim_release"] is False


def test_same_window_three_arm_comparison():
    from test_bridge_replay import matrix

    origin = dict(
        metal="Cu",
        facet="111",
        adsorbate="NO",
        site="top",
        hardware="h",
        dft_settings_hash="setup",
        parent_id="p",
        initial_hash="x",
        pair_id="group",
        prepared_s=1,
        observed_s=12,
        attempt=1,
    )
    rows = [
        dict(origin, arm=arm, system_id=arm, accepted=True, state="COMPLETED", dft_core_hours=hours)
        for arm, hours in zip("ABC", (1, 2, 3), strict=True)
    ]
    options = dict(closed=True, comparison_window={"start_s": 0, "end_s": 12})
    result = matrix(tasks=rows, efficiency=options)["efficiency"]["comparison_window"]
    assert result["status_counts"] == {"decided": 1}
    assert result["pairs"][0]["arms"]["B"]["dft_core_hours"] == [2, 2]
    assert result["causal_savings"] is None
    rows[2]["observed_s"] = 13
    result = matrix(tasks=rows, efficiency=options)["efficiency"]["comparison_window"]
    assert result["status_counts"] == {"pending": 1}
    rows[2]["hardware"] = "different"
    result = matrix(tasks=rows, efficiency=options)["efficiency"]["comparison_window"]
    assert result["status_counts"] == {"incomparable": 1}
    rows[2]["parent_id"] = "held-out-rotation"
    assert (
        matrix(tasks=rows, efficiency=options)["reason"]
        == "comparison_origin_shared_across_parents"
    )


def test_stratified_pair_estimate_and_rotation_holdout_stdio(tmp_path):
    tool = "chem_compute_campaign_evidence_matrix"
    args = skill_example("chem-real-compute-orchestration", tool, case="paired-sampled-cost")
    plan = args["paired"]
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="compute", tool=tool, detail="full"), 2
        )
        paired_schema = schema["tools"][0]["inputSchema"]["properties"]["paired"]["properties"]
        assert paired_schema["per_stratum"]["minimum"] == 1
        assert paired_schema["stratify_by"]["uniqueItems"] is True
        assert "weights_sha256" in paired_schema["stratify_by"]["items"]["enum"]
        check = skill_example("chem-real-compute-orchestration", tool, case="independent-endpoint")
        reference = call_mcp_tool(process, tool, check, 201)
        assert reference["status"] == "ok"
        assert reference["validation"]["frames"][0]["dft_relaxation_drop_ev"] == approx(0.1)
        assert reference["validation"]["independent_endpoints"]["site_correct"]["n"] == 1
        check["validation"]["frames"][0]["dft"]["converged"] = False
        partial = call_mcp_tool(process, tool, check, 202)
        assert partial["status"] == "partial"
        endpoint = partial["validation"]["frames"][0]
        assert endpoint["status"] == "geometry_only" and endpoint["dft_relaxation_drop_ev"] is None
        assert partial["validation"]["independent_endpoints"]["site_correct"]["n"] == 0
        draw = call_mcp_tool(process, tool, args, 3)["paired"]["design"]
        assert sorted(row["inclusion_probability"] for row in draw) == [0.5, 1]
        plan["runs"] = [
            dict(
                row,
                arm=arm,
                accepted=True,
                result_id=row["pair_id"],
                hardware="cpu0",
                dft_core_hours=hours,
            )
            for row in draw
            for arm, hours in (
                ("A", 10),
                ("B", 12 if row["facet"] == "111" else 18),
            )
        ]
        result = call_mcp_tool(process, tool, args, 4)
        aggregate = next(
            row
            for row in result["paired"]["comparisons"]
            if row["metal"] is None and row["arm"] == "B"
        )
        stat = aggregate["metrics"]["dft_core_hours"]
        assert stat["delta"] == 5
        assert stat["finite_roster"] == dict(
            population=3,
            observed_pairs=2,
            delta=4,
            standard_error=None,
            stratification_dimensions=["metal", "facet", "adsorbate", "model_version"],
        )
        assert aggregate["decision"] == "insufficient_evidence"
        assert result["paired"]["causal_savings"] is None

        plan["origins"].append(
            dict(
                plan["origins"][0],
                pair_id="leak",
                parent_id="independent",
                initial_hash="sha4",
                metal="Ag",
            )
        )
        blocked = call_mcp_tool(process, tool, args, 5)
        assert blocked["status"] == "BLOCK" and blocked["reason"] == "parent_or_geometry_leakage"
        plan["origins"].pop()
        assert call_mcp_tool(process, tool, args, 6)["paired"] == result["paired"]
        selected = {row["pair_id"] for row in draw}
        shared = [row for row in plan["origins"] if row["pair_id"] in selected]
        for row in shared + plan["runs"]:
            row["rotation_group"] = "within-holdout"
        merged = call_mcp_tool(process, tool, args, 7)["paired"]
        aggregate = next(
            row for row in merged["comparisons"] if row["metal"] is None and row["arm"] == "B"
        )
        stat = aggregate["metrics"]["dft_core_hours"]
        assert stat["parents"] == 1 and stat["parent_mean_t95"] is None
        plan["runs"].pop()
        missing = call_mcp_tool(process, tool, args, 8)["paired"]
        aggregate = next(
            row for row in missing["comparisons"] if row["metal"] is None and row["arm"] == "B"
        )
        assert aggregate["metrics"]["dft_core_hours"]["finite_roster"]["delta"] is None

        plan["per_stratum"] = 2
        plan["runs"] = []
        plan["origins"].extend(
            dict(
                plan["origins"][0], pair_id=f"extra-{i}", parent_id=f"p{i}", initial_hash=f"sha{i}"
            )
            for i in (5, 6)
        )
        draw = call_mcp_tool(process, tool, args, 9)["paired"]["design"]
        assert sorted(row["inclusion_probability"] for row in draw) == [0.5, 0.5, 1]
        deltas = iter((2, 6))
        for row in draw:
            delta = next(deltas) if row["facet"] == "111" else 10
            for arm, hours in (("A", 10), ("B", 10 + delta)):
                plan["runs"].append(
                    dict(
                        row,
                        arm=arm,
                        accepted=True,
                        result_id=row["pair_id"],
                        hardware="cpu0",
                        dft_core_hours=hours,
                    )
                )
        estimated = call_mcp_tool(process, tool, args, 10)["paired"]
        aggregate = next(
            row for row in estimated["comparisons"] if row["metal"] is None and row["arm"] == "B"
        )
        roster = aggregate["metrics"]["dft_core_hours"]["finite_roster"]
        assert roster == dict(
            population=5,
            observed_pairs=3,
            delta=26 / 5,
            standard_error=32**0.5 / 5,
            stratification_dimensions=["metal", "facet", "adsorbate", "model_version"],
        )

        plan.update(
            per_stratum=2,
            stratify_by=["metal", "facet", "adsorbate", "model_version"],
            origins=[
                dict(plan["origins"][0], pair_id="m1a", parent_id="p1", initial_hash="m1a"),
                dict(plan["origins"][0], pair_id="m1b", parent_id="p2", initial_hash="m1b"),
                dict(plan["origins"][0], pair_id="m1c", parent_id="p5", initial_hash="m1c"),
                dict(
                    plan["origins"][0],
                    pair_id="m2",
                    parent_id="p3",
                    initial_hash="m2",
                    model_version="model-two",
                ),
                dict(
                    plan["origins"][2],
                    pair_id="other-facet",
                    parent_id="p4",
                    initial_hash="other-facet",
                ),
            ],
            runs=[],
        )
        for row in plan["origins"]:
            if row["pair_id"] != "m2":
                row["model_version"] = "model-one"
        stratified = call_mcp_tool(process, tool, args, 11)["paired"]
        assert sorted(row["inclusion_probability"] for row in stratified["design"]) == [
            2 / 3,
            2 / 3,
            1,
            1,
        ]
        deltas = iter((2, 6))
        for row in stratified["design"]:
            delta = (
                next(deltas)
                if row["model_version"] == "model-one" and row["facet"] == "111"
                else 10
            )
            for arm, hours in (("A", 10), ("B", 10 + delta)):
                plan["runs"].append(
                    dict(
                        row,
                        arm=arm,
                        accepted=True,
                        result_id=row["pair_id"],
                        hardware="cpu0",
                        dft_core_hours=hours,
                    )
                )
        stratified = call_mcp_tool(process, tool, args, 12)["paired"]
        aggregate = next(
            row for row in stratified["comparisons"] if row["metal"] is None and row["arm"] == "B"
        )
        roster = aggregate["metrics"]["dft_core_hours"]["finite_roster"]
        assert roster == dict(
            population=5,
            observed_pairs=4,
            delta=6.4,
            standard_error=12**0.5 / 5,
            stratification_dimensions=["metal", "facet", "adsorbate", "model_version"],
        )
        plan["origins"][0].pop("model_version")
        assert call_mcp_tool(process, tool, args, 13)["reason"] == "missing_pair_stratum"
        plan["stratify_by"].append("model_version")
        invalid_dimensions = call_mcp_tool(process, tool, args, 14)
        assert invalid_dimensions["status"] == "error"
        plan["stratify_by"][-1] = ["model_version"]
        malformed_dimensions = call_mcp_tool(process, tool, args, 15)
        assert malformed_dimensions["status"] == "error"
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_first_dispatch_skips_only_confirmed_non_submissions():
    from test_bridge_replay import matrix

    blocked = dict(system_id="a", attempt=1, state="BLOCKED", submitted=False)
    sent = dict(system_id="a", attempt=2, state="RUNNING", submitted=True, scheduler_accepted=True)
    tasks = [
        sent, blocked, dict(sent), dict(blocked, system_id="prepared-only"),
        dict(sent, system_id="lost", attempt=1, scheduler_accepted=None),
        dict(sent, system_id="lost"),
        dict(blocked, system_id="unknown", submitted=None),
        dict(sent, system_id="unknown"),
        dict(sent, system_id="gap", attempt=3), dict(blocked, system_id="gap"),
    ]
    report = matrix(tasks=tasks, efficiency={"closed": True})["efficiency"]
    received = report["first_scheduler_acceptance"]
    assert (received["n"], received["yes"], received["pending"]) == (4, 1, 3)
    assert received["final_rate"] is None
    assert report["first_submission_evidence_missing"] == 2
    assert report["first_scientific_acceptance"]["pending"] == 4
    assert report["unique_valid"] == 0


def test_first_attempt_missing_and_unique_results_are_distinct_from_system_coverage():
    from test_bridge_replay import matrix

    rows = [
        dict(
            system_id="gap",
            attempt=2,
            state="COMPLETED",
            submitted=True,
            accepted=True,
            result_id="one",
            dft_core_hours=4,
        ),
        dict(
            system_id="multiple",
            attempt=1,
            state="COMPLETED",
            submitted=True,
            accepted=True,
            result_id="two",
            dft_core_hours=2,
        ),
        dict(
            system_id="multiple",
            attempt=2,
            state="COMPLETED",
            submitted=True,
            accepted=True,
            result_id="three",
            dft_core_hours=1,
        ),
    ]
    report = matrix(tasks=rows, efficiency={"closed": True})["efficiency"]
    assert report["P_first"]["bounds"] == [0.5, 1]
    assert report["P_first"]["final_rate"] is None
    assert report["first_submission_evidence_missing"] == 1
    assert report["C_valid"]["value"] == 3
    assert report["C_valid"]["rate_bounds"] == [1, None]
    assert report["cost_per_valid_result_bounds"]["dft_core_hours"] == [None, None]
    rows[0]["attempt"] = 1
    complete = matrix(tasks=rows, efficiency={"closed": True})["efficiency"]
    assert complete["C_valid"]["rate_bounds"] == [1, 1]
    assert complete["cost_per_valid_result_bounds"]["dft_core_hours"] == [7 / 3, 7 / 3]
    assert complete["cost_per_valid_result_bounds"]["gpu_hours"][1] is None

    pending = rows[-1]
    pending.pop("accepted")
    pending.pop("result_id")
    pending["state"] = "SUBMISSION_UNCERTAIN"
    partial = matrix(tasks=rows, efficiency={"closed": True})["efficiency"]
    assert partial["cost_per_valid_result_bounds"]["dft_core_hours"] == [7 / 3, None]
    pending["state"] = "COMPLETED"
    awaiting_review = matrix(tasks=rows, efficiency={"closed": True})["efficiency"]
    assert awaiting_review["cost_per_valid_result_bounds"]["dft_core_hours"] == [7 / 3, 7 / 2]
    assert awaiting_review["dft_core_hours_per_valid"] is None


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
    sources = options["reuse"][0]
    del sources["result_id"]
    assert chain()["incomplete"] == ["rates"]
    sources["result_id"] = "old"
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
        request = skill_example(skill, costs, case="delivery-queue")
        delivery = call_mcp_tool(process, costs, request, 30)["efficiency"]
        assert delivery["delivery_s_per_valid"] == 24
        assert delivery["queue_s_bounds"] == [7, 7]
        assert delivery["workflows"][0]["dft_core_hours_bounds"] == [3, 3]
        episode = request["tasks"][0]["queue_episodes"][0]
        episode["started_s"] = 3
        invalid = call_mcp_tool(process, costs, request, 31)
        assert invalid["reason"] == "conflicting_queue_episode_end"
        del episode["started_s"]
        restored = call_mcp_tool(process, costs, request, 32)["efficiency"]
        assert restored == delivery
        resized = skill_example(skill, costs, case="allocation-resize")
        charged = call_mcp_tool(process, costs, resized, 33)["efficiency"]
        assert charged["dft_core_hours_per_valid"] == 3
        assert charged["costs"]["gpu_hours"]["sum"] == 0.5
        job = resized["tasks"][0]["scheduler_receipt"]
        first, second = job["allocation_segments"]
        second["start_s"] = 800
        block = call_mcp_tool(process, costs, resized, 34)
        assert block["reason"] == "overlapping_scheduler_allocation_segments"
        second["start_s"] = 900
        assert call_mcp_tool(process, costs, resized, 35)["efficiency"] == charged
        del second["AllocTRES"]
        job["allocation_segments_complete"] = False
        job["allocation_segments"] = [first]
        resized["efficiency"]["workflows"] = [dict(id="asset", stages=["static"], currency="CNY")]
        partial = call_mcp_tool(process, costs, resized, 36)["efficiency"]
        assert partial["dft_core_hours_per_valid_bounds"] == [1, None]
        assert partial["workflows"][0]["gpu_hours_bounds"] == [0, None]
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


def test_requeue_allocations_and_withdrawn_delivery():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    shared = dict(
        system_id="array",
        engine="vasp",
        job_id="44_7",
        remote_workdir="/test/task-7",
        target="site",
        hardware="cpu-a",
    )
    initial = dict(
        shared,
        attempt=1,
        scheduler_receipt=dict(
            JobId="44_7",
            WorkDir="/test/task-7",
            JobState="PREEMPTED",
            SLUID="attempt-one",
            AllocCPUS=2,
            ElapsedRaw=1800,
        ),
        queue_episodes=[dict(episode_id="q1", queued_s=0, started_s=10)],
    )
    second = dict(
        shared,
        attempt=2,
        accepted=True,
        result_id="reference",
        scheduler_receipt=dict(
            JobId="44_7",
            WorkDir="/test/task-7",
            JobState="COMPLETED",
            SLUID="attempt-two",
            AllocCPUS=8,
            ElapsedRaw=900,
        ),
        queue_episodes=[dict(episode_id="q2", queued_s=20, started_s=30)],
    )
    settings = dict(closed=True, workflows=[dict(id="chain", stages=["array"], currency="CNY")])

    def check():
        return fn(dict(tasks=[initial, second], efficiency=settings))

    out = check()["efficiency"]
    assert out["dft_core_hours_per_valid"] == 3
    assert out["queue_s_bounds"] == [20, 20]
    second["scheduler_receipt"]["SLUID"] = "attempt-one"
    assert check()["reason"] == "scheduler_allocation_reused_across_attempts"
    second["scheduler_receipt"]["SLUID"] = "attempt-two"
    second.update(acceptance_withdrawn=True, withdrawal_source_ref="identity review 12")
    out = check()["efficiency"]
    assert out["unique_valid"] == 0 and out["unique_valid_bounds"] == [0, 1]
    assert out["dft_core_hours_per_valid"] is None
    assert out["workflows"][0]["dft_core_hours_bounds"] == [3, 3]
    assert out["workflows"][0]["incomplete"] == ["array"]
    second["scheduler_receipt"]["JobId"] = second["job_id"] = "44_[7-9]"
    assert check()["reason"] == "scheduler_receipt_mismatch"


def test_diagnostics_bounds_and_repair_followup():
    from test_bridge_replay import matrix

    events = [
        dict(event_id=i, kind="desorbed", prediction=prediction, review=review, human_s=seconds)
        for i, (prediction, review, seconds) in enumerate(
            [
                (True, True, 4),
                (True, False, 2),
                (False, True, 1),
                (True, None, 3),
                (False, None, None),
            ]
        )
    ]
    repairs = [
        dict(fault_id="geometry", attempt=1, accepted=True, recurred=True, human_s=6),
        dict(
            fault_id="geometry",
            attempt=2,
            accepted=False,
            recurred=True,
            human_s=2,
            followup_complete=True,
        ),
    ]
    report = matrix(efficiency=dict(closed=True, events=events, repairs=repairs))["efficiency"]
    diagnosis = report["diagnostics"]["desorbed"]
    assert diagnosis["precision"] == 0.5
    assert diagnosis["precision_bounds"] == [1 / 3, 2 / 3]
    assert diagnosis["fnr_bounds"] == [1 / 3, 2 / 3]
    assert diagnosis["intervention_seconds_bounds"] == [10, None]
    assert report["repairs"]["scientific_success"]["final_rate"] == 0
    assert report["repairs"]["same_failure"]["final_rate"] == 1
    assert report["repairs"]["intervention_seconds_bounds"] == [8, 8]
    open_window = matrix(efficiency=dict(events=events, repairs=repairs))["efficiency"]
    assert open_window["diagnostics"]["desorbed"]["precision_bounds"] == [None, None]
    assert open_window["repairs"]["intervention_seconds_bounds"] == [8, None]
    report = matrix(efficiency=dict(closed=True, repairs=repairs[1:]))["efficiency"]["repairs"]
    assert report["scientific_success"]["bounds"] == [0, 1]


def test_receipt_types_and_repair_followup_replay_stdio(tmp_path):
    tool = "chem_compute_campaign_evidence_matrix"
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }) as process:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(process, "chem_compute_list_tools",
                               dict(server="compute", tool=tool, detail="full"), 2)
        fields = schema["tools"][0]["inputSchema"]["properties"]["efficiency"]["properties"]
        assert {"repairs", "events", "workflows", "reuse"} <= set(fields)
        ids = iter(range(3, 40))

        def report(**options):
            args = dict(tasks=[], efficiency=dict(closed=True, **options))
            return call_mcp_tool(process, tool, args, next(ids))

        event = dict(event_id="m", kind="timeout", prediction=True, review=True, human_s=3)
        repair = dict(fault_id="f", attempt=1, followup_complete=True, accepted=True, recurred=False,
                      observed_s=120, followup_until_s=200, core_hours=4)
        reuse = dict(demand_id="g", eligible=True, verified=True, replaced=True)
        flow = dict(id="test", currency="CNY", stages=["g"])
        for field, good, bad in (
            ("events", event, dict(event, review=1)),
            ("repairs", repair, dict(repair, attempt=True)),
            ("repairs", repair, dict(repair, accepted=1)),
            ("repairs", repair, dict(repair, observed_s=-1)),
            ("reuse", reuse, dict(reuse, result_id=" ")),
        ):
            for rows in ([good, bad], [bad, good]):
                result = report(**{field: rows})
                assert result["status"] == "BLOCK" and "efficiency" not in result
                assert result["can_promote_to_success"] is False
        early = report(repairs=[repair], reuse=[reuse], workflows=[flow])["efficiency"]
        assert early["repairs"]["scientific_success"]["final_rate"] is None
        assert early["reuse"]["yes"] == 1 and early["verified_reuse_with_result_id"] == 0
        assert early["workflows"][0]["incomplete"] == ["g"]
        last = dict(repair, attempt=2, observed_s=125, followup_until_s=125, core_hours=2)
        complete = report(events=[event, event], repairs=[last, repair, last],
                          reuse=[dict(reuse, result_id="checked")], workflows=[flow])["efficiency"]
        assert complete["diagnostics"]["timeout"]["intervention_seconds_bounds"] == [3, 3]
        assert complete["repairs"]["scientific_success"]["final_rate"] == 1
        assert complete["repairs"]["core_hours"]["sum"] == 6
        assert complete["repairs"]["core_hours_bounds"] == [6, 6]

        first = dict(repair, recurred=True, accepted=False)
        third = dict(last, attempt=3)
        gap = report(repairs=[third, first, third])["efficiency"]["repairs"]
        fault, = gap["faults"]
        assert gap["attempts"] == 2 and gap["missing_attempts"] == fault["missing_attempts"] == 1
        assert gap["core_hours"]["sum"] == 6 and fault["core_hours"] is None
        assert gap["core_hours_bounds"] == fault["core_hours_bounds"] == [6, None]
        assert gap["scientific_success"]["final_rate"] is None
        assert gap["same_failure"]["final_rate"] == 1

        filled = report(repairs=[third, first, last, third])["efficiency"]["repairs"]
        assert filled["missing_attempts"] == 0 and filled["faults"][0]["core_hours"] == 8
        assert filled["core_hours_bounds"] == [8, 8]
        assert filled["scientific_success"]["final_rate"] == 1
        assert filled["same_failure"]["final_rate"] == 1
        assert complete["workflows"][0]["reused"] == ["g"]

        # Distinct failures on one site, one node replacement, one live
        # retry, one open window and a finished job with no scientific verdict.
        moved = dict(last, scheduler_state="COMPLETED", node="replacement")
        running = dict(last, fault_id="queue", attempt=1, scheduler_state="running", core_hours=0.5)
        failed = dict(first, fault_id="disk", scheduler_state="FAILED", observed_s=200, core_hours=1)
        window = dict(repair, fault_id="window", core_hours=3)
        missing = dict(moved, fault_id="check", attempt=1, accepted=None, core_hours=1)
        ledger = [first, moved, running, failed, window, missing, first, moved]
        result = report(repairs=ledger)["efficiency"]
        repairs = result["repairs"]
        assert result["unique_valid"] == 0  # repair labels are not task result receipts
        assert repairs["attempts"] == 6 and repairs["scientific_success"]["n"] == 5
        assert repairs["pending"] == repairs["scientific_success"]["pending"] == 3
        assert repairs["pending_followup"] == 2 and repairs["scientific_success"]["known_rate"] == 0.5
        assert repairs["core_hours_bounds"] == [11.5, None]
        assert repairs["same_failure"]["yes"] == 2
        faults = {f["fault_id"]: f for f in repairs["faults"]}
        assert faults["f"]["core_hours"] == 6 and faults["f"]["accepted"] is True
        assert faults["disk"]["accepted"] is False
        assert faults["queue"]["pending_reason"] == "open_allocation"
        assert faults["queue"]["core_hours_bounds"] == [0.5, None]
        assert faults["window"]["pending_reason"] == "followup_incomplete"
        assert faults["check"]["pending_reason"] == "missing_scientific_decision"
        running.update(scheduler_state="COMPLETED", core_hours=1)
        assert report(repairs=ledger)["efficiency"]["repairs"]["core_hours_bounds"] == [12, 12]


def test_diagnostic_bounds_match_all_label_completions():
    from itertools import product

    from chem_compute_campaign.result_cost import evaluate_efficiency

    possible = tuple(product((True, False, None), repeat=2))
    for observed in product(possible, repeat=3):
        events = [
            dict(event_id=i, kind="flag", prediction=prediction, review=truth)
            for i, (prediction, truth) in enumerate(observed)
        ]
        measured = evaluate_efficiency([], dict(closed=True, events=events))["diagnostics"]["flag"]
        completions = [
            tuple(
                (a, b)
                for a, b in possible[:0] or product((True, False), repeat=2)
                if prediction in (None, a) and truth in (None, b)
            )
            for prediction, truth in observed
        ]
        precision, miss = [], []
        for completion in product(*completions):
            positives = sum(prediction for prediction, _ in completion)
            reviewed = sum(truth for _, truth in completion)
            if positives:
                precision.append(sum(a and b for a, b in completion) / positives)
            if reviewed:
                miss.append(sum(not a and b for a, b in completion) / reviewed)
        assert measured["precision_bounds"] == (
            [min(precision), max(precision)] if precision else [None, None]
        )
        assert measured["fnr_bounds"] == ([min(miss), max(miss)] if miss else [None, None])


def test_local_history_status_collection_parse_and_cost(tmp_path):
    import json
    from pathlib import Path
    from shutil import copyfile

    project = tmp_path / "project"
    project.mkdir()
    run = project / "run"
    run.mkdir()
    outcar = run / "OUTCAR"
    fixture = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt"
    )
    status_tool = "chem_compute_project_status"
    collect_tool = "chem_compute_project_collect"
    parse_tool = "chem_compute_project_analyze"
    matrix_tool = "chem_compute_campaign_evidence_matrix"
    hash_tool = "chem_compute_campaign_hash_manifest"
    event_tool = "chem_compute_project_tasks"
    process = start_mcp_server(
        "compute",
        env_overrides=dict(
            CHEM_COMPUTE_PROJECT_ROOT=str(project),
            CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "evidence"),
            CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
            CHEM_COMPUTE_AUTHORITY_DB=str(tmp_path / "authority.sqlite"),
        ),
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        discovered = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                server="compute",
                tools=[status_tool, collect_tool, parse_tool, matrix_tool, hash_tool, event_tool],
                detail="full",
            ),
            2,
        )
        assert {row["name"] for row in discovered["tools"]} == {
            status_tool,
            collect_tool,
            parse_tool,
            matrix_tool,
            hash_tool,
            event_tool,
        }
        status = skill_example(
            "chem-real-compute-orchestration", status_tool, case="local_vasp_progress"
        )
        status["project_root"] = str(project)
        absent = call_mcp_tool(process, status_tool, status, 3)
        assert absent["numerical_evidence"]["status"] == "missing"
        copyfile(fixture, outcar)
        native = call_mcp_tool(process, status_tool, status, 4)
        assert native["numerical_evidence"]["status"] != "missing"
        collected = call_mcp_tool(
            process,
            collect_tool,
            dict(
                project_root=str(project),
                task_id="local-fixture",
                backend="local",
                engine="vasp",
                workdir="run",
                local_dir="run",
                artifact_names=["OUTCAR"],
                execute=True,
                parse=True,
                task_family="relax",
                receipt_detail="full",
            ),
            5,
        )
        assert collected["blockers"] == ["collect_parse_requires_remote_vasp_or_gaussian"]
        local_identity = call_mcp_tool(
            process,
            hash_tool,
            dict(source_root=str(run), paths=[str(outcar)]),
            6,
        )["files"][0]
        parsed = call_mcp_tool(
            process,
            parse_tool,
            dict(
                project_root=str(project),
                task_id="local-fixture",
                backend="local",
                engine="vasp",
                vasp_output_dir=str(run),
                task_family="relax",
                execute=True,
                receipt_detail="full",
            ),
            7,
        )
        assert parsed["status"] == "ok" and parsed["output_parsed"] is True, parsed
        assert parsed["output_identity"]["OUTCAR"]["sha256"] == local_identity["sha256"]
        row = dict(
            system_id="local",
            task_id="local-fixture",
            state="COLLECTED",
            attempt=1,
            analysis_receipt=parsed,
        )
        report = call_mcp_tool(
            process,
            matrix_tool,
            dict(tasks=[row], efficiency={"closed": True}),
            8,
        )["efficiency"]
        assert report["pending_outcomes"] == 1 and report["unique_valid"] == 0
        assert report["costs"]["dft_core_hours"]["sum"] is None
        assert report["costs"]["parse_s"]["n"] == 1
        row["task_id"] = "different"
        blocked = call_mcp_tool(process, matrix_tool, dict(tasks=[row], efficiency={}), 9)
        assert blocked["reason"] == "analysis_receipt_mismatch"
        events = call_mcp_tool(
            process,
            event_tool,
            dict(
                project_root=str(project),
                task_id="local-fixture",
                view="history",
                limit=3,
            ),
            10,
        )
        assert events["status"] == "ok", events
        event = events["events"][-1]
        assert event["task_id"] == "local-fixture"
        archive = skill_example(
            "chem-real-compute-orchestration",
            matrix_tool,
            case="historical-pagination",
        )["efficiency"]["history"]
        archive.update(save_snapshot=True, group_limit=0, detail_ids=[])
        report = call_mcp_tool(
            process,
            matrix_tool,
            dict(
                efficiency=dict(
                    history=archive,
                    events=[
                        dict(
                            event_id=event["event_id"],
                            kind="output-identity",
                            prediction=True,
                            review=None,
                        )
                    ],
                )
            ),
            11,
        )["efficiency"]
        assert report["diagnostics"]["output-identity"]["unknown"] == 1
        summary = report["history"]
        assert summary["dft_core_hours"]["sum"] == 1
        anomaly = call_mcp_tool(
            process,
            matrix_tool,
            dict(
                efficiency=dict(
                    history=dict(
                        snapshot_ref=summary["snapshot_ref"],
                        group_limit=0,
                        detail_ids=["12"],
                    )
                )
            ),
            12,
        )["efficiency"]["history"]
        assert anomaly["details"]["12"]["snapshot"]["state"] == "PENDING"
        assert anomaly["details"]["12"]["allocation"]["JobState"] == "COMPLETED"
        print(
            "fixture trace JSON bytes",
            [len(json.dumps(x).encode()) for x in (native, events, report, anomaly)],
        )
    finally:
        process.terminate()
        process.communicate(timeout=10)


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


def test_efficiency_delivery_and_queue_reference_values():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    abort = dict(
        system_id="vasp",
        attempt=1,
        state="CANCELLED",
        submitted=True,
        scheduler_accepted=True,
        prepared_s=2,
        dft_core_hours=1,
        gpu_hours=0,
        mlip_cpu_hours=0,
        execution_skipped=True,
        human_interventions=1,
        intervention_reasons=["queue cancellation"],
        duplicate=False,
        queue_episodes=[dict(episode_id="a", queued_s=3, cancelled_s=8)],
    )
    primary = dict(
        system_id="vasp",
        attempt=2,
        state="COMPLETED",
        accepted=True,
        result_id="structure-A",
        prepared_s=9,
        accepted_s=30,
        dft_core_hours=2,
        gpu_hours=0,
        mlip_cpu_hours=0,
        execution_started_s=12,
        execution_stopped_s=26,
        human_interventions=0,
        submitted=True,
        queue_episodes=[dict(episode_id="b", queued_s=9, started_s=12)],
        duplicate=False,
    )
    duplicate = dict(
        primary,
        attempt=3,
        prepared_s=40,
        accepted_s=50,
        dft_core_hours=1,
        execution_started_s=42,
        execution_stopped_s=49,
        queue_episodes=[dict(episode_id="c", queued_s=40, started_s=42)],
        duplicate=True,
    )
    mlip = dict(
        system_id="mlip",
        attempt=1,
        state="DONE",
        accepted=True,
        result_id="screen-1",
        engine="mlip",
        allocated_cpus=2,
        allocated_gpus=1,
        elapsed_s=1800,
        hardware="gpu-a",
        prepared_s=4,
        accepted_s=27,
        dft_core_hours=0,
        human_interventions=1,
        execution_started_s=13,
        execution_stopped_s=25,
        submitted=True,
        duplicate=False,
        queue_episodes=[dict(episode_id="d", queued_s=8, started_s=13)],
    )
    args = dict(
        tasks=[abort, primary, duplicate, mlip, dict(primary), dict(mlip, preview=True)],
        efficiency=dict(
            closed=True,
            group_by=["hardware"],
            workflows=[
                dict(
                    id="bundle",
                    stages=["vasp", "mlip"],
                    currency="CNY",
                    report_execution=True,
                )
            ],
        ),
    )

    def run():
        return fn(args)

    report = run()["efficiency"]
    workflow = report["workflows"][0]
    assert report["attempts"] == 4 and report["unique_valid_bounds"] == [2, 2]
    assert report["first_scheduler_acceptance"]["bounds"] == [0.5, 1]
    assert report["first_scientific_acceptance"]["bounds"] == [0.5, 0.5]
    assert report["dft_core_hours_per_valid"] == 2
    assert report["delivery_s_per_valid"] == (28 + 23) / 2
    assert report["duplicate_submission"]["final_rate"] == 0.25
    assert report["observations"]["human_interventions"]["sum"] == 2
    assert report["observations"]["queue_cancelled_episodes"]["sum"] == 1
    assert report["queue_s_bounds"] == [15, 15]
    assert workflow["queue_s_bounds"] == [15, 15]
    assert report["cost_per_valid_result_bounds"]["queue_s"] == [7.5, 7.5]
    assert workflow["elapsed_s_bounds"] == [28, 28]
    assert workflow["dft_core_hours_bounds"] == [4, 4]
    assert workflow["mlip_cpu_hours_bounds"] == [1, 1]
    assert workflow["gpu_hours_bounds"] == [0.5, 0.5]
    assert report["by"]["hardware"]["gpu-a"]["mlip_cpu_hours"]["sum"] == 1
    assert workflow["execution_wall_time"]["observed"] == dict(
        elapsed_s=37,
        busy_union_s=21,
        cumulative_s=33,
    )
    args["tasks"].remove(args["tasks"][4])
    duplicate.update(state="RUNNING", accepted=None, accepted_s=None, observed_s=52)
    duplicate.pop("execution_stopped_s")
    duplicate["queue_episodes"].append(dict(episode_id="d", queued_s=44, observed_s=52))
    report = run()["efficiency"]
    assert report["queue_s_bounds"] == [23, None]
    assert report["unique_valid_bounds"] == [2, 3]
    assert report["dft_core_hours_per_valid_bounds"] == [4 / 3, None]
    assert report["workflows"][0]["dft_core_hours_bounds"] == [4, None]
    assert report["workflows"][0]["elapsed_s_bounds"] == [28, None]


def test_efficiency_distinguishes_closed_accounting_from_scientific_delivery():
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    task = dict(
        system_id="vasp",
        task_id="t1",
        attempt=1,
        state="RUNNING",
        engine="vasp",
        job_id="10",
        target="site-a",
        remote_workdir="/run/original",
        prepared_s=12,
        scheduler_receipt=dict(
            JobId="10",
            WorkDir="/run/original",
            JobState="FAILED",
            AllocCPUS=2,
            ElapsedRaw=1800,
            AllocTRES="gres/gpu=0",
        ),
    )
    scope = dict(
        closed=True,
        workflows=[dict(id="bundle", stages=["vasp"], currency="CNY")],
        focus_system_ids=["vasp", "candidate", "missing"],
    )

    def run(*rows):
        return fn(dict(tasks=list(rows), efficiency=scope))

    report = run(task)["efficiency"]
    assert report["pending_outcomes"] == report["unique_valid"] == 0
    assert report["first_scheduler_acceptance"]["final_rate"] == 1
    assert report["workflows"][0]["elapsed_s"] is None
    assert report["workflows"][0]["dft_core_hours_bounds"] == [1, 1]
    assert report["workflows"][0]["gpu_hours_bounds"] == [0, 0]
    prepared = dict(system_id="candidate", attempt=1, state="PREPARED", accepted=True, metal="Cu")
    pending = run(task, prepared)["efficiency"]
    assert pending["unique_valid_bounds"] == [0, 1]
    assert pending["by"]["metal"]["Cu"]["input_only"] == 1
    assert {key: value["cost_status"] for key, value in pending["focused_attempts"].items()} == {
        "vasp": "observed",
        "candidate": "missing_costs",
        "missing": "missing_receipts",
    }
    second = deepcopy(task)
    second.update(attempt=2, task_id="t2", remote_workdir="/run/copied")
    second["scheduler_receipt"]["WorkDir"] = second["remote_workdir"]
    assert run(task, second)["reason"] == "scheduler_allocation_reused_across_attempts"
    second["target"] = "site-b"
    assert run(task, second)["efficiency"]["costs"]["dft_core_hours"]["sum"] == 2
    step = deepcopy(task)
    step["job_id"] = step["scheduler_receipt"]["JobId"] = "10.batch"
    assert run(step)["reason"] == "scheduler_receipt_mismatch"
    second["attempt"] = 3
    report = run(task, second)["efficiency"]
    assert report["systems_with_attempt_gaps"] == 1
    assert report["unique_valid_bounds"] == [0, None]
    assert report["workflows"][0]["dft_core_hours_bounds"] == [2, None]
    task["queue_episodes"] = [
        dict(episode_id="a", queued_s=14, cancelled_s=18),
        dict(episode_id="b", queued_s=17, started_s=20),
    ]
    assert run(task)["reason"] == "overlapping_queue_episodes"
    task["queue_episodes"][1]["queued_s"] = 18
    assert run(task)["efficiency"]["queue_s_bounds"] == [6, 6]
    task["prepared_s"] = 10**400
    assert run(task)["reason"] == "invalid_attempt_time:prepared_s"


def test_parent_weighted_pairs_and_selective_verification_stdio(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    roots = [
        ("Cu", "p1", "N 0 0 1.8\nO 0 1.2 1.8"),
        ("Cu", "p1", "N 0 0 1.8\nO 1.2 0 1.8"),
        ("Cu", "p2", "N 0 0 2.2\nO 0 1.2 2.2"),
        ("Ag", "p3", "N 0 0 2.3\nO 0 1.2 2.3"),
    ]
    origins = [
        dict(
            pair_id=str(i),
            metal=metal,
            facet="111",
            parent_id=parent,
            adsorbate="NO",
            initial_hash=sha256(geometry.encode()).hexdigest(),
            hardware="same-cpu",
            dft_settings_hash="settings",
            acceptance_rule="intact",
            environment="same-build",
        )
        for i, (metal, parent, geometry) in enumerate(roots)
    ]
    tasks = []
    for arm, costs in (("A", [5, 7, 5, 1]), ("B", [3, 4, 3, 8]), ("C", [2, 3, 2, 9])):
        for i, (origin, cost) in enumerate(zip(origins, costs, strict=True)):
            failed = arm == "C" and i == 2
            tasks.append(
                dict(
                    origin,
                    arm=arm,
                    system_id=f"{arm}-{i}",
                    attempt=1,
                    state="FAILED" if failed else "COMPLETED",
                    accepted=not failed,
                    dft_core_hours=cost,
                    result_id=None if failed else f"{arm}-{origin['parent_id']}",
                    identity_retained=not failed,
                )
            )
    candidates = [
        dict(
            candidate_id=str(i),
            kept=i < 2,
            ml_ev=i,
            dft_ev=energy,
            valid=(i != 6),
            stratum="large" if i < 6 else "small",
        )
        for i, energy in enumerate([0.0, 0.075, 0.15, 2, 3, 4, 5, 6])
    ]
    screen = dict(
        composition="CuNO",
        model_version="m",
        dft_settings_hash="settings",
        validity_rule="intact",
        k=2,
        degeneracy_ev=0.08,
        candidates=candidates,
    )
    args = dict(
        tasks=tasks,
        efficiency=dict(closed=True),
        paired=dict(origins=origins, from_tasks=True, holdout_metals=["Cu"]),
        validation=dict(screens=[screen]),
    )
    process = start_mcp_server("compute")
    tool = "chem_compute_campaign_evidence_matrix"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        assert call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=tool, detail="full"),
            2,
        )["tools"][0]["inputSchema"]["properties"]["validation"]
        report = call_mcp_tool(process, tool, args, 3)
        assert report["status"] == "ok"
        paired = report["paired"]
        assert paired["causal_savings"] is None
        held = {
            r["arm"]: r
            for r in paired["comparisons"]
            if r["split"] == "test" and r["metal"] is None
        }
        delta = held["B"]["metrics"]["dft_core_hours"]
        assert (delta["parents"], delta["pairs"], delta["delta"]) == (2, 3, -2.25)
        half_width = 0.25 * 12.7062047364321
        assert delta["parent_mean_t95"] == approx([-2.25 - half_width, -2.25 + half_width])
        assert held["B"]["arm_summary"]["A"]["dft_core_hours_per_unique_valid"] == 8.5
        assert held["C"]["metrics"]["accepted"]["delta"] == -0.5
        census = report["validation"]["screens"][0]
        assert census["target_ids"] == ["0", "1", "2"]
        assert census["top_k_recall"] == approx(2 / 3)

        for r in candidates[2:]:
            r.pop("valid")
        screen.update(sampling="stratified_srswor", draw=dict(seed=42, rejected_per_stratum=2))
        drawn = call_mcp_tool(process, tool, args, 4)["validation"]["screens"][0]
        assert drawn["top_k_recall"] is drawn["false_elimination_rate"] is None
        sample = dict(large=[], small=[])
        for row in drawn["draw"]:
            candidate = candidates[int(row["candidate_id"])]
            sample[candidate["stratum"]].append(candidate)
        assert {k: len(v) for k, v in sample.items()} == {"large": 2, "small": 2}
        for stratum, checked in sample.items():
            for i, candidate in enumerate(checked):
                candidate.update(
                    valid=i == 0, inclusion_probability=0.5 if stratum == "large" else 1
                )
        estimated = call_mcp_tool(process, tool, args, 5)["validation"]["screens"][0]
        assert estimated["false_elimination_rate"] == approx(3 / 5)
        assert estimated["top_k_recall"] is None and estimated["standard_error"] > 0
        origins[1]["metal"] = "Ag"
        leak = call_mcp_tool(process, tool, args, 6)
        assert leak["status"] == "BLOCK" and leak["reason"] == "parent_or_geometry_leakage"
        origins[1]["metal"] = "Cu"
        tasks[0]["initial_hash"] = "0" * 64
        assert call_mcp_tool(process, tool, args, 7)["reason"] == "unmatched_pair"
        tasks[0]["initial_hash"] = origins[0]["initial_hash"]
        assert call_mcp_tool(process, tool, args, 8)["paired"] == paired
    finally:
        process.terminate()
        process.communicate(timeout=10)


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


def test_intact_target_cost_rule_and_open_allocation_stdio(tmp_path):
    """Only a timeout without usable evidence is waste in this synthetic study.

    A resolved dissociation informs the competing channel but does not deliver
    the requested intact adsorption energy. This rule precedes the cost review.
    """
    tool = "chem_compute_campaign_evidence_matrix"

    def attempt(job, state, seconds, **review):
        path = "/fixture/" + job
        return dict(
            system_id=job, attempt=1, engine="vasp", job_id=job, remote_workdir=path,
            resources=dict(whole_node=True, max_ntasks=16, walltime="999:00:00"),
            scheduler_receipt=dict(
                JobId=job, WorkDir=path, JobState=state, ElapsedRaw=seconds,
                AllocCPUS=32, AllocTRES="cpu=32,gres/gpu=2",
            ),
            **review,
        )

    lost = attempt("11", "TIMEOUT", 900, accepted=False, invalid_cost=True)
    counterexample = attempt(
        "12", "COMPLETED", 1800, intact_target=True, accepted=False, invalid_cost=False,
        result_id="split", endpoint_identity={"classification": "dissociation"},
        evidence=["bond rupture observed"],
    )
    active = attempt("13", "RUNNING", 225)
    done = attempt("13", "COMPLETED", 900, accepted=True, invalid_cost=False, result_id="intact")
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }) as server:
        initialize_mcp(server)

        def review(i, *extra):
            args = dict(tasks=[lost, counterexample, *extra], efficiency=dict(
                closed=True, focus_system_ids=["13"],
            ))
            response = call_mcp_tool(server, tool, args, i)
            assert response["status"] == "ok", response
            assert response["rows"][1]["evidence"] == counterexample["evidence"]
            return response["efficiency"]

        empty = review(2)
        assert empty["unique_valid"] == 0 and empty["dft_core_hours_per_valid"] is None
        assert empty["costs"]["dft_core_hours"]["sum"] == 24
        assert empty["invalid_core_fraction"] == approx(8 / 24)

        running = review(3, active)
        assert running["pending_costs"]["dft_core_hours"]["sum"] == 2
        assert running["pending_costs"]["gpu_hours"]["sum"] == 0.125
        assert running["invalid_core_fraction"] is None
        assert running["dft_core_hours_per_valid"] is None
        bounds = running["focused_attempts"]["13"]["cost_bounds"]
        assert bounds["dft_core_hours"] == [2, None] and bounds["gpu_hours"] == [0.125, None]

        final = review(4, done)
        assert final["unique_valid"] == 1 and final["dft_core_hours_per_valid"] == 32
        assert final["cost_per_valid_result_bounds"]["gpu_hours"] == [2, 2]
        assert final["invalid_core_fraction"] == 0.25
        # Do not infer a missing cost label from acceptance or scheduler state.
        del counterexample["invalid_cost"]
        assert review(5, done)["invalid_core_fraction"] is None
