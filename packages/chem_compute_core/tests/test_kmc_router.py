import math
from copy import deepcopy

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


def _task():
    args = skill_example(
        "chem-reaction-kinetics", "chem_compute_campaign_plan_followups", case="spatial_adsorption"
    )
    assert set(args) == {"task"} and args["task"]["task_family"] == "microkinetics"
    assert args["task"]["handoff"]["model"] == "lattice_kmc"
    return args["task"]


def test_spatial_kmc_stdio_resume():
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 30)
        assert servers["status"] == "ok"
        discovery = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {"server": "compute", "tool": "chem_compute_campaign_plan_followups", "detail": "full"},
            31,
        )
        assert discovery["tools"][0]["canonical_name"] == "chem_compute_campaign_plan_followups"
        assert "task" in discovery["tools"][0]["inputSchema"]["required"]

        def call(task, index):
            return call_mcp_tool(
                process, "chem_compute_campaign_plan_followups", {"task": task}, index
            )

        schema = call({"task_family": "microkinetics", "schema": "lattice_kmc"}, 1)
        assert "event_budget" in schema["schema"]["options"]["required"]
        assert {row["id"] for row in schema["schema"]["backend_capabilities"]["backends"]} == {
            "internal",
            "kmos",
            "kmcos",
            "zacros",
            "kmclib",
        }
        task = _task()
        partial = call(task, 2)
        assert partial["status"] == "partial"
        checkpoint = partial["required_followups"][0]["checkpoint"]
        task["handoff"]["options"].update(event_budget=1000, include_checkpoint=True)
        direct = call(task, 3)
        task["handoff"]["checkpoint"] = checkpoint
        resumed = call(task, 4)
        assert resumed["status"] == "ok"
        assert not resumed["can_promote_to_success"]
        result = resumed["required_followups"][0]
        assert result["status"] == "complete"
        assert result["scientific_qualification"] == "not_evaluated"
        exposure = result["windows"]["production"]["event_exposure"][0]
        assert exposure["window_event_probability"]["hit_replicas"] == 2
        assert exposure["window_event_probability"]["ci95"] == pytest.approx([0.025**0.5, 1])
        assert exposure["first_passage"]["median_wait_s"] > 0
        assert exposure["first_passage"]["checkpoints"][-1]["hit_replicas"] == 2
        assert checkpoint["contract_version"].endswith(".v4")
        expected = direct["required_followups"][0]
        assert result["windows"] == expected["windows"]
        assert result["checkpoint"] == expected["checkpoint"]
        for previous, continued in zip(checkpoint["replicas"], result["replicas"], strict=True):
            assert (
                continued["events_total"] == previous["event_count"] + continued["events_this_call"]
            )
        probe_task = _task()
        probe_task["handoff"]["options"].update(
            event_budget=10, backend_probe=True, detail="compact", row_limit=1
        )
        probed = call(probe_task, 6)["required_followups"][0]
        assert probed["input_receipt"]["requested_backend"] == "internal"
        assert probed["backend_capabilities"]["contract_version"].endswith(".v1")
        task["handoff"]["document"]["seeds"] = [4, 5]
        assert call(task, 7)["status"] == "BLOCK"
    finally:
        process.kill()
        process.wait()


def test_spatial_fixed_potential_skill_through_stdio():
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_fixed_potential")
    handoff = args["task"]["handoff"]
    grid = handoff["document"]["network"]["potential_response"]
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        response = call_mcp_tool(process, tool, args, 1)
        assert response["status"] == "ok"
        result = response["required_followups"][0]
        assert result["scientific_qualification"] == "not_evaluated"
        [rate] = result["rates"]
        potential = rate["provenance"]["potential_response"]
        receipt = result["input_receipt"]
        assert potential["interpolation_bracket_v"] == [0, 0.2]
        assert potential["constant_potential_verified"] is False
        assert receipt["potential_response_sha256"] == potential["input_sha256"]
        assert receipt["potential_energy_point_sources"] == [p["evidence"] for p in grid["points"]]
        upstream = rate["provenance"]["upstream_rate"]
        assert upstream["forward_barrier_ev"] == pytest.approx(0.74)
        assert upstream["reverse_barrier_ev"] == pytest.approx(0.77)
        assert rate["forward_s_inv"] == pytest.approx(0.35 * upstream["forward_s_inv"])
        assert rate["reverse_s_inv"] == pytest.approx(upstream["reverse_s_inv"])

        handoff["checkpoint"] = result["checkpoint"]
        grid["potential_v"] = 0.15
        stale = call_mcp_tool(process, tool, args, 2)
        assert stale["status"] == "BLOCK"
        assert "lattice_checkpoint_model_mismatch" in stale["caveats"]
        del handoff["checkpoint"]
        assert call_mcp_tool(process, tool, args, 3)["status"] == "ok"
        grid["potential_v"] = 0.3
        outside = call_mcp_tool(process, tool, args, 4)
        assert outside["status"] == "BLOCK"
        assert "potential_outside_sampled_grid_or_reference_missing" in outside["caveats"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_kmc_blocks_incomplete_dependency_and_invalid_requests():
    plan = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    task = _task()
    child = dict(task, task_id="next", depends_on=[task["task_id"]])
    batch = plan({"task": {"task_family": "bridge_batch", "items": [task, child]}})
    assert [row["status"] for row in batch["rows"]] == ["partial", "BLOCK"]
    assert "dependency_failed" in batch["rows"][1]["reason"]
    assert plan({"task": dict(task, gate_status="PENDING")})["status"] == "BLOCK"
    task["handoff"]["checkpont"] = {}
    assert plan({"task": task})["status"] == "BLOCK"


@pytest.mark.parametrize("backend", ["kmos", "kmcos"])
def test_native_spatial_skill_through_stdio(tmp_path, backend):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_native")
    handoff = args["task"]["handoff"]
    handoff["options"]["backend"] = backend
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path / "projects"),
        },
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 1)["status"] == "ok"
        definitions = call_mcp_tool(
            process, "chem_compute_list_tools",
            {"server": "compute", "tool": tool, "detail": "full"}, 2,
        )
        assert definitions["tools"][0]["inputSchema"]["required"] == ["task"]
        schemas = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 3,
        )["schema"]
        assert backend in schemas["options"]["properties"]["backend"]["enum"]
        assert "payload_sha256" in schemas["native_checkpoint"]["required"]
        row = next(
            row for row in schemas["backend_capabilities"]["backends"] if row["id"] == backend
        )
        bad_args = deepcopy(args)
        bad_args["task"]["handoff"]["document"]["track_exposure"] = ["hop"]
        blocked = call_mcp_tool(process, tool, bad_args, 4)
        assert blocked["status"] == "BLOCK"
        assert "lattice_native_unsupported_analysis_use_internal" in blocked["caveats"][0]
        if not row["local_launcher_and_interpreter_visible"]:
            unavailable = call_mcp_tool(process, tool, args, 5)
            assert unavailable["status"] == "BLOCK"
            assert f"lattice_native_runtime_unavailable:{backend}" in unavailable["caveats"][0]
            pytest.skip(f"{backend} launcher and interpreter are not installed")
        first = call_mcp_tool(process, tool, args, 5)
        assert first["status"] == "partial", first["caveats"]
        report = first["required_followups"][0]
        assert report["native_receipt"]["native_process_count"] == 20
        assert report["input_receipt"]["requested_backend"] == backend
        saved = report["checkpoint"]
        assert report["windows"]["production"]["sampling_status"] == "incomplete"
        handoff["options"].pop("stop_time_s")
        handoff["checkpoint"] = dict(saved, payload_sha256="bad")
        corrupt = call_mcp_tool(process, tool, args, 6)
        assert corrupt["status"] == "BLOCK"
        assert "lattice_native_checkpoint_integrity_mismatch" in corrupt["caveats"][0]
    finally:
        process.terminate()
        process.wait(timeout=10)

    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path / "projects"),
        },
    )
    try:
        initialize_mcp(process)
        handoff["checkpoint"] = saved
        resumed = call_mcp_tool(process, tool, args, 1)
        assert resumed["status"] == "ok", resumed["caveats"]
        result = resumed["required_followups"][0]
        assert result["source_mode"] == "native_execution"
        assert result["scientific_qualification"] == "not_evaluated"
        assert result["chemical_balance"]["status"] == "checked"
        assert result["normalization"]["tof_site_count"] == 4
        assert all(row["status"] == "checked" for row in result["local_detailed_balance"]["rules"])
        assert result["native_receipt"]["readback_verified"]
        assert result["normalization"]["time_unit"] == "s"
        assert all(
            row["events_total"] == row["events_this_call"] + prefix["events"]
            for row, prefix in zip(result["replicas"], saved["replicas"], strict=True)
        )
        handoff.pop("checkpoint")
        whole = call_mcp_tool(process, tool, args, 2)["required_followups"][0]
        assert result["checkpoint"] == whole["checkpoint"]
        assert result["windows"] == whole["windows"]
        assert result["native_receipt"]["readback_sha256"] == whole["native_receipt"]["readback_sha256"]
        handoff["options"]["backend"] = "internal"
        internal = call_mcp_tool(process, tool, args, 3)["required_followups"][0]
        partition = 4 + 2 / math.e

        def measurements(payload):
            production = payload["windows"]["production"]
            coverage = {r["site_type"]: r["mean"] for r in production["coverage"] if r["state"] == "C"}
            [double] = [
                r for r in production["pairs"] if r["left_state"] == r["right_state"] == "C"
            ]
            [hop] = [r for r in production["event_fluxes"] if r["rule_id"] == "hop"]
            assert double["edge_orientation"] == "along"
            assert hop["forward_events_per_s"]["blocks"]["batch_mean_standard_error"] > 0
            return coverage, double["probability"]["mean"], hop["net_events_per_s"]["mean"]

        for payload in (result, internal):
            coverage, pair, net_hop = measurements(payload)
            assert coverage == pytest.approx(
                {"top": (2 + 2 / math.e) / partition, "bridge": (1 + 2 / math.e) / partition},
                abs=0.045,
            )
            assert pair == pytest.approx(2 / math.e / partition, abs=0.045)
            assert net_hop == pytest.approx(0, abs=0.15)
        assert not list(tmp_path.glob("lattice-*"))
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_spatial_competition_skill_case_and_checkpoint_recovery():
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_competition")
    handoff = args["task"]["handoff"]
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 1
        )["schema"]
        assert {"diagnostics", "rate_study", "row_offset"} <= schema["options"]["properties"].keys()
        assert "pathway" in schema["document"]["$defs"]["Rule"]["properties"]
        first = call_mcp_tool(process, tool, args, 2)
        assert first["status"] == "partial"
        partial = first["required_followups"][0]
        assert partial["windows"]["production"]["competition"]["status"] == "incomplete"
        handoff["options"].pop("stop_time_s")
        handoff["checkpoint"] = dict(partial["checkpoint"], replicas=[])
        failed = call_mcp_tool(process, tool, args, 3)
        assert failed["status"] == "BLOCK"
        assert "checkpoint_integrity_mismatch" in failed["caveats"][0]
        handoff["checkpoint"] = partial["checkpoint"]
        resumed = call_mcp_tool(process, tool, args, 4)
        assert resumed["status"] == "ok"
        result = resumed["required_followups"][0]
        report = result["windows"]["production"]["competition"]
        assert report["outcomes"] == {"hit": 2}
        assert [[path["direction"] for path in row["paths"]] for row in report["channels"]] == [
            ["forward", "forward"],
            ["reverse"],
        ]
        assert sum(row["observed_events"] for row in report["channels"]) == 2
        assert (
            sum(row["cumulative_incidence"][-1]["probability"] for row in report["channels"]) == 1
        )
        assert result["scientific_qualification"] == "not_evaluated"
        handoff["options"].update(detail="compact", row_offset=1, row_limit=1)
        paged = call_mcp_tool(process, tool, args, 5)["required_followups"][0]
        assert paged["rates"][0]["pathway"] == "alternative"
        assert paged["windows"]["production"]["row_counts"]["event_fluxes"] == 3
    finally:
        process.kill()
        process.wait()


def test_competing_forward_and_reverse_incidence_for_two_site_counts():
    from copy import deepcopy
    from math import expm1

    import pytest

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_competition")
    handoff = args["task"]["handoff"]
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        definitions = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(
                detail="full",
                server="chem-compute",
                tool=tool,
            ),
            2,
        )
        assert definitions["tools"][0]["inputSchema"]
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 3
        )["schema"]
        assert "diagnostics" in schema["options"]["properties"]
        handoff["options"].pop("stop_time_s")
        handoff["options"].update(event_budget=100, detail="compact")
        initial = deepcopy(args)
        results = []
        for count in (1, 2):
            payload = deepcopy(initial)
            settings = payload["task"]["handoff"]["document"]
            settings.update(seeds=list(range(count * 128, count * 128 + 128)), end_time_s=1)
            settings["lattice"]["sites"] = [
                dict(id=f"s{i}", site_type="A", initial="*") for i in range(count)
            ]
            reply = call_mcp_tool(process, tool, payload, 3 + count)
            assert reply["status"] == "ok", reply
            production = reply["required_followups"][0]["windows"]["production"]
            report = production["competition"]
            for j, channel in enumerate(report["channels"]):
                share = (2 if j == 0 else 1) / 3
                assert channel["cumulative_incidence"][0]["probability"] == pytest.approx(
                    share * -expm1(-0.25 * 3 * count), abs=0.13
                )
            total = sum(
                channel["cumulative_incidence"][0]["probability"] for channel in report["channels"]
            )
            results.append(total)
            assert sum(report["outcomes"].values()) == 128
            assert report["channels"][1]["paths"][0]["direction"] == "reverse"
        assert results[1] > results[0]
        args = deepcopy(initial)
        specimen = args["task"]["handoff"]
        model = specimen["document"]
        model.update(seeds=list(range(128)), equilibration_s=0.2, end_time_s=1.2)
        model["site_types"]["A"].append("trap")
        model["rules"].append(
            dict(
                id="trap",
                roles=[dict(site_type="A", before="*", after="trap")],
                rate=dict(
                    mode="supplied",
                    forward_s_inv=1.0,
                    reverse_s_inv=0.0,
                    unit="s^-1",
                    source="analytic",
                    evidence_kind="synthetic",
                ),
            )
        )
        specimen["options"].update(stop_time_s=0.05, include_checkpoint=True)
        interrupted = call_mcp_tool(process, tool, args, 6)
        partial = interrupted["required_followups"][0]
        unseen = partial["windows"]["production"]["competition"]
        assert unseen["nonabsorbed_start"]["risk_set_at_start"] is None
        assert not any(
            "cumulative_incidence_given_nonabsorbed_start" in c for c in unseen["channels"]
        )
        specimen["options"].pop("stop_time_s")
        specimen["checkpoint"] = partial["checkpoint"]
        recovered = call_mcp_tool(process, tool, args, 7)["required_followups"][0]
        comparison = recovered["windows"]["production"]["competition"]
        conditional = comparison["nonabsorbed_start"]
        assert 0 < conditional["excluded_prior_absorptions"] < 128
        assert conditional["risk_set_at_start"] == (
            comparison["risk_set_at_start"] - conditional["excluded_prior_absorptions"]
        )
        for j, channel in enumerate(comparison["channels"]):
            cohort = channel["cumulative_incidence"][-1]
            active = channel["cumulative_incidence_given_nonabsorbed_start"][-1]
            assert cohort["hits"] == active["hits"]
            assert active["probability"] == active["hits"] / conditional["risk_set_at_start"]
            assert active["probability"] == pytest.approx((2 - j) * -expm1(-4) / 4, abs=0.14)
        del specimen["checkpoint"]
        direct = call_mcp_tool(process, tool, args, 8)["required_followups"][0]
        assert direct["windows"] == recovered["windows"]
        assert direct["checkpoint"] == recovered["checkpoint"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_rare_cause_zero_count_bound_after_cross_process_resume():
    from math import expm1

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_competition")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    document.update(end_time_s=2.0, seeds=list(range(1200, 1328)), track_exposure=["p2"])
    document["rules"][1]["rate"]["forward_s_inv"] = 1e-5
    handoff["options"]["diagnostics"]["competition"]["channels"] = {
        "common": {"rule_id": "p", "direction": "forward"},
        "rare": {"rule_id": "p2", "direction": "forward"},
        "reverse": {"rule_id": "q", "direction": "reverse"},
    }
    handoff["options"].update(stop_time_s=0.1, include_checkpoint=True)

    def invoke():
        with start_mcp_server("compute") as process:
            try:
                initialize_mcp(process)
                assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
                schema = call_mcp_tool(
                    process,
                    "chem_compute_list_tools",
                    dict(server="chem-compute", tool=tool, detail="full"),
                    2,
                )
                assert schema["tools"][0]["inputSchema"]
                return call_mcp_tool(process, tool, args, 3)
            finally:
                process.terminate()

    pausing = invoke()
    assert pausing["status"] == "partial"
    result = pausing["required_followups"][0]
    assert result["windows"]["production"]["competition"]["status"] == "incomplete"
    handoff["checkpoint"] = result["checkpoint"]
    handoff["options"].pop("stop_time_s")
    finished = invoke()["required_followups"][0]
    handoff.pop("checkpoint")
    assert invoke()["required_followups"][0]["checkpoint"] == finished["checkpoint"]

    production = finished["windows"]["production"]
    rare = next(row for row in production["competition"]["channels"] if row["id"] == "rare")
    interval = rare["cumulative_incidence"][-1]
    assert interval["hits"] == 0
    probability = 1e-5 / 2.50001 * -expm1(-2.50001 * 2)
    assert interval["ci95"][0] < probability < interval["ci95"][1]
    assert interval["ci95"][1] == pytest.approx(1 - 0.025 ** (1 / 128))
    exposure = production["event_exposure"][0]
    assert exposure["status"] == "exposed_without_event"
    assert exposure["mean_integrated_propensity_events_per_replica"] > 0


def test_two_site_types_local_spectator_matches_independent_ctmc():
    from copy import deepcopy

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_adsorption")
    handoff = args["task"]["handoff"]
    doc = handoff["document"]
    patterns = [
        ("top", (2.0, 0.5), (1.0, 2.0)),
        ("bridge", (0.2, 0.8), (2.0, 0.8)),
    ]
    detail = "replicas"
    doc.update(
        lattice=dict(
            mode="periodic",
            source="independent top and bridge sites",
            shape=[8],
            periodic=[True],
            basis=[dict(id=site, site_type=site, initial="*") for site, *_ in patterns],
            bonds=[dict(basis=["top", "bridge"], offset=[0], kind="nearest")],
        ),
        site_types={site: ["*", "p", "q"] for site, *_ in patterns},
        rules=[
            dict(
                id=f"{site}_{state}",
                roles=[dict(site_type=site, before="*", after=state)],
                rate=dict(
                    mode="supplied",
                    forward_s_inv=k,
                    reverse_s_inv=r,
                    unit="s^-1",
                    source="analytical",
                    evidence_kind="synthetic",
                ),
            )
            for site, forwards, reverses in patterns
            for state, k, r in zip(("p", "q"), forwards, reverses, strict=True)
        ],
        seeds=list(range(101, 117)),
        equilibration_s=15.0,
        end_time_s=90.0,
        production_blocks=5,
        track_exposure=[],
    )
    handoff["options"] = dict(
        event_budget=10000,
        detail=detail,
        diagnostics=dict(
            local_flux=[
                dict(
                    channel=dict(rule_id="top_p", direction="forward"),
                    neighbor=dict(site_type="bridge", state="q", edge_kind="nearest"),
                )
            ]
        ),
    )
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            dict(server="chem-compute", tool=tool, detail="full"),
            3,
        )
        assert listing["tools"][0]["inputSchema"]
        for size in (8, 32):
            case = deepcopy(args)
            changed = case["task"]["handoff"]
            changed["document"]["lattice"]["shape"] = [size]
            response = call_mcp_tool(process, tool, case, 4 + size)
            assert response["status"] == "ok", response
            window = response["required_followups"][0]["windows"]["production"]
            coverages = {
                (row["site_type"], row["state"]): row["mean"] for row in window["coverage"]
            }
            for site, f, r in patterns:
                p, q = f[0] / r[0], f[1] / r[1]
                total = 1 + p + q
                assert [coverages[site, s] for s in ("*", "p", "q")] == pytest.approx(
                    [1 / total, p / total, q / total], abs=0.025
                )
            (spectator,) = window["local_flux"]
            assert spectator["fraction_of_directional_events"] == pytest.approx(1 / 2.1, abs=0.03)
            assert spectator["production_block_correlation"]["paired_block_count"] == 16 * 5
            assert (
                sum(sum(row["matched_events"]) for row in spectator["replica_blocks"])
                == spectator["matched_events"]
            )
    finally:
        process.terminate()
        process.communicate(timeout=10)
