import hashlib
import json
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
        mkm_task = {
            **args["task"], "task_id": "mean-field-at-same-point",
            "handoff": {
                **handoff["document"]["network"]["document"],
                "potential_response": grid,
            },
        }
        mean = call_mcp_tool(process, tool, {"task": mkm_task}, 5)["required_followups"][0]
        [mean_rate] = mean["rates"]
        assert upstream["forward_s_inv"] == mean_rate["forward_s_inv"]
        assert upstream["reverse_s_inv"] == mean_rate["reverse_s_inv"]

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


def test_spatial_potential_protocol_mcp_resume_and_independent_ctmc(tmp_path):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_potential_protocol")
    handoff = args["task"]["handoff"]
    handoff["document"]["seeds"] = list(range(128))
    stages = handoff["document"]["network"]["potential_protocol"]["stages"]
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        discovered = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "compute", "tool": tool, "detail": "full",
        }, 2)
        assert discovered["tools"][0]["inputSchema"]["required"] == ["task"]
        response = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 3
        )
        assert "potential_protocol" in response["schema"]["document"]["$defs"]["NetworkBinding"]["properties"]
        first = call_mcp_tool(process, tool, args, 4)
        assert first["status"] == "partial", first["caveats"]
        partial = first["required_followups"][0]
        assert all(row["events_total"] == 0 for row in partial["replicas"])
        assert all(row["absorbed_at_s"] is None for row in partial["replicas"])
        handoff["options"].pop("stop_time_s")
        handoff["checkpoint"] = partial["checkpoint"]
        stages[1]["potential_v"] = 0.3
        outside = call_mcp_tool(process, tool, args, 5)
        assert outside["status"] == "BLOCK"
        assert "lattice_potential_stage_failed:1:potential_outside" in outside["caveats"][0]
        stages[1]["potential_v"] = 0.15
        stale = call_mcp_tool(process, tool, args, 6)
        assert stale["status"] == "BLOCK"
        assert "lattice_checkpoint_model_mismatch" in stale["caveats"]
        stages[1]["potential_v"] = 0.1
        handoff["options"]["stop_time_s"] = 1.21
        midway = call_mcp_tool(process, tool, args, 7)["required_followups"][0]
        handoff["checkpoint"] = midway["checkpoint"]
        handoff["options"].pop("stop_time_s")
        resumed = call_mcp_tool(process, tool, args, 8)
        assert resumed["status"] == "ok", resumed["caveats"]
        result = resumed["required_followups"][0]
        del handoff["checkpoint"]
        handoff["options"]["rate_update"] = "full"
        whole = call_mcp_tool(process, tool, args, 9)["required_followups"][0]
        assert result["checkpoint"] == whole["checkpoint"]
        assert result["windows"] == whole["windows"]
        assert result["scientific_qualification"] == "not_evaluated"
        assert result["potential_protocol"]["production_conditions"] == "driven"
        p = integral = first_hazard = 0.0
        kbt = 8.617333262145e-5 * 300
        prefactor = 1.380649e-23 * 300 / 6.62607015e-34
        for observed, duration, activity, barrier, reverse in zip(
            result["potential_protocol"]["stages"], (0.5, 1, 1), (0, 0.35, 0.12),
            (0.76, 0.74, 0.72), (0.76, 0.77, 0.78), strict=True,
        ):
            f = activity * prefactor * math.exp(-barrier / kbt)
            r = prefactor * math.exp(-reverse / kbt)
            [report] = observed["rates"]
            assert report["forward_s_inv"] == pytest.approx(f, rel=1e-10)
            assert report["reverse_s_inv"] == pytest.approx(r, rel=1e-10)
            first_hazard += f * duration
            equilibrium = f / (f + r)
            decay = math.exp(-(f + r) * duration)
            integral += equilibrium * duration + (p - equilibrium) * (1 - decay) / (f + r)
            p = equilibrium + (p - equilibrium) * decay
        production = result["windows"]["production"]
        [coverage] = [row for row in production["coverage"] if row["state"] == "C"]
        assert coverage["mean"] == pytest.approx(integral / 2.5, abs=0.07)
        adsorption, desorption = production["competition"]["channels"]
        assert adsorption["rate_status"] == "enabled"
        assert adsorption["cumulative_incidence"][-1]["probability"] == pytest.approx(
            -math.expm1(-first_hazard), abs=0.12,
        )
        assert desorption["cumulative_incidence"][-1]["probability"] == 0
        assert result["normalization"]["time_unit"] == "s"
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_spatial_potential_samples_and_sizes_preserve_reference_grid(tmp_path):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_potential_protocol")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    document.update(seeds=[1, 3, 7, 9], track_exposure=["adsorb"])
    document["lattice"] = {
        "mode": "periodic", "source": "synthetic 1D cell", "shape": [4], "periodic": [True],
        "basis": [{"id": "a", "site_type": "A", "initial": "*"}],
    }
    original = document["network"]["document"]
    sampled = deepcopy(original)
    sampled["steps"][0]["forward_barrier_ev"] += 0.06
    override = deepcopy(document["network"]["potential_response"])
    for point in override["points"]:
        point["transition_ev"]["ads"] += 0.06
        point["evidence"] = "constructed sampled saddle"
    handoff["options"].pop("stop_time_s")
    handoff["options"].update(
        size_study={
            "larger": [{"shape": [8], "seeds": [11, 12, 13, 14]}],
            "tolerance": {"coverage": 0.15, "pair_probability": 0.15, "tof_per_site_s": 1.0},
        },
        rate_study={
            "seed_design": "common", "site_type": "A", "state": "C", "exposure_rule": "adsorb",
            "advance_samples": ["reference"],
            "samples": {
                "reference": {"network": original, "source": "constructed reference"},
                "slow": {"network": sampled, "source": "constructed sampled saddle"},
            },
        },
    )
    study = handoff["options"]["rate_study"]
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(process)
        missing = call_mcp_tool(process, tool, args, 1)
        assert missing["status"] == "BLOCK"
        assert "lattice_rate_sample_requires_matching_potential_energy_grid:slow" in missing["caveats"]
        study["samples"]["slow"]["potential_response"] = override
        partial = call_mcp_tool(process, tool, args, 2)
        assert partial["status"] == "partial", partial["caveats"]
        handoff["checkpoint"] = partial["required_followups"][0]["checkpoint"]
        study["advance_samples"] = ["slow"]
        override["potential_scale"] = "incompatible scale"
        invalid = call_mcp_tool(process, tool, args, 3)
        assert invalid["status"] == "BLOCK"
        assert "lattice_rate_sample_potential_context_mismatch:slow" in invalid["caveats"]
        override["potential_scale"] = "synthetic scale"
        recovered = call_mcp_tool(process, tool, args, 4)
        assert recovered["status"] == "ok", recovered["caveats"]
        report = recovered["required_followups"][0]["rate_study"]
        assert [row["shape"] for row in report["sizes"]] == [[4], [8]]
        for size in report["sizes"]:
            reference, slow = size["samples"]
            assert reference["seeds"] == slow["seeds"]
            assert reference["events_this_call"] == 0
            assert slow["events_this_call"] > 0
            assert reference["potential_response_sha256"] != slow["potential_response_sha256"]
            assert size["variation"]["sample_comparisons"][0]["coverage_difference"] < 0
        del handoff["checkpoint"]
        del study["advance_samples"]
        whole = call_mcp_tool(process, tool, args, 5)["required_followups"][0]
        assert whole["checkpoint"] == recovered["required_followups"][0]["checkpoint"]
        assert [r["variation"] for r in whole["rate_study"]["sizes"]] == [
            r["variation"] for r in report["sizes"]
        ]
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.mark.parametrize("backend", ["internal", "kmos", "kmcos"])
def test_spatial_potential_pair_interaction_and_local_balance(tmp_path, backend):
    import numpy as np
    from scipy.linalg import expm

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_potential_protocol")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    kbt = 8.617333262145e-5 * 300
    reference = 0.35
    document["seeds"] = list(range(8))
    document["lattice"]["sites"].extend([
        {"id": "b", "site_type": "A", "initial": "*"},
        {"id": "s", "site_type": "spectator", "initial": "*"},
    ])
    document["lattice"]["edges"] = [
        {"sites": ["a", "b"], "directed": True}, {"sites": ["b", "s"], "directed": True},
    ]
    document["site_types"]["spectator"] = ["*"]
    document["network"]["site_type_pools"]["spectator"] = "A"
    document["rules"].append({
        "id": "hop", "orientation": "along", "edge_kind": "nearest", "motif": "open_chain",
        "roles": [
            {"site_type": "A", "before": "C", "after": "*"},
            {"site_type": "A", "before": "*", "after": "C"},
            {"site_type": "spectator", "before": "*", "after": "*"},
        ],
        "rate": {
            "mode": "supplied", "forward_s_inv": 1.3, "reverse_s_inv": 1.3, "unit": "s^-1",
            "source": "analytic", "evidence_kind": "synthetic",
        },
        "local_balance": {"source": "analytic", "delta_omega_ev": 0.0},
    })
    document["network"]["document"]["species"]["C(g)"]["activity"] = reference
    document["thermodynamics"] = {
        "temperature_k": 300, "reference_state": "1bar", "source": "synthetic",
        "pair_energies": [{
            "edge_kind": "nearest",
            "endpoints": [{"site_type": "A", "state": "C"}] * 2,
            "energy_ev": kbt,
        }],
    }
    document["rules"][0]["local_balance"] = {
        "source": "analytic", "delta_omega_ev": -kbt * math.log(reference),
    }
    handoff["options"].pop("stop_time_s")
    handoff["options"].update(detail="summary", backend=backend, event_budget=2000)
    handoff["options"]["diagnostics"]["competition"]["channels"]["diffusion"] = {
        "rule_id": "hop", "direction": "forward",
    }
    protocol_stages = document["network"]["potential_protocol"]["stages"]
    for stage, end in zip(protocol_stages, (20, 40, 60), strict=True):
        stage["end_time_s"] = end
    document["end_time_s"] = 60
    environment = {
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path / "projects"),
    }
    process = start_mcp_server("compute", env_overrides=environment)
    try:
        initialize_mcp(process)
        if backend != "internal":
            schema = call_mcp_tool(
                process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 9
            )["schema"]
            [capability] = [row for row in schema["backend_capabilities"]["backends"] if row["id"] == backend]
            if not capability["local_launcher_and_interpreter_visible"]:
                pytest.skip(f"{backend} launcher and interpreter are not installed")
        run = call_mcp_tool(process, tool, args, 1)
        assert run["status"] == "ok", run["caveats"]
        report = run["required_followups"][0]
        assert report["local_detailed_balance"]["scope"] == "initial_stage"
        stages = report["potential_protocol"]["stages"]
        distribution = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        generators = []
        prefactor = 1.380649e-23 * 300 / 6.62607015e-34
        for stage, activity, shift, barrier in zip(
            stages, (reference, 0.35, 0.12), (0, -0.03, -0.06), (0.76, 0.74, 0.72),
            strict=True,
        ):
            row, diffusion = stage["rates"]
            forward = activity * prefactor * math.exp(-barrier / kbt)
            reverse = prefactor * math.exp(-(barrier - shift) / kbt)
            assert row["forward_s_inv"] == pytest.approx(forward, rel=1e-10)
            assert row["reverse_s_inv"] == pytest.approx(reverse, rel=1e-10)
            assert diffusion["forward_s_inv"] == diffusion["reverse_s_inv"] == 1.3
            if shift:
                balance = row["potential_response"]["local_balance_at_stage"]
                assert balance["base_log_residual"] == pytest.approx(0, abs=1e-10)
                assert balance["delta_omega_ev"] == pytest.approx(shift - kbt * math.log(activity))
            generator = np.zeros((6, 6))
            for idx in range(4):
                for bit in (1, 2):
                    occupied = idx & bit
                    neighbor = int(bool(idx & (3 ^ bit)))
                    rate = (
                        reverse * math.exp(0.5 * neighbor) if occupied
                        else forward * math.exp(-0.5 * neighbor)
                    )
                    generator[idx, idx ^ bit] = rate
                    generator[idx, idx] -= rate
            generator[1, 2] = generator[2, 1] = 1.3
            generator[1, 1] -= generator[1, 2]
            generator[2, 2] -= generator[2, 1]
            equilibrium = np.array([1, forward / reverse, forward / reverse,
                                    math.exp(-1) * (forward / reverse) ** 2])
            equilibrium /= equilibrium.sum()
            edge_flux = equilibrium[:, None] * generator[:4, :4]
            assert np.allclose(edge_flux, edge_flux.T, rtol=1e-13, atol=1e-14)
            generators.append(generator.copy())
            generator[:4, 4] = [0, 0.5, 0.5, 1]
            generator[3, 5] = 1
            distribution = distribution @ expm((stage["end_s"] - stage["start_s"]) * generator)
        window = report["windows"]["production"]
        [covered] = [row for row in window["coverage"] if row["state"] == "C"]
        [double] = [row for row in window["pairs"] if row["left_state"] == row["right_state"] == "C"]
        assert covered["mean"] == pytest.approx(distribution[4] / 60, abs=0.055)
        assert double["probability"]["mean"] == pytest.approx(distribution[5] / 60, abs=0.055)
        assert report["chemical_balance"]["status"] == "checked"
        [hop] = [row for row in window["event_fluxes"] if row["rule_id"] == "hop"]
        assert hop["forward_events"]["mean"] > 0
        assert hop["reverse_events"]["mean"] > 0
        assert hop["net_events_per_s"]["mean"] == pytest.approx(0, abs=0.13)
        assert 0 < covered["standard_error"] < 0.05

        # Resolve competing first hops over short stages. Remove the two hop
        # transitions from the live chain and redirect their flux into sinks.
        short_ends = (0.3, 0.8, 1.8)
        for stage, end in zip(protocol_stages, short_ends, strict=True):
            stage["end_time_s"] = end
        document["end_time_s"] = short_ends[-1]
        handoff["options"]["diagnostics"]["competition"]["channels"] = {
            "along": {"rule_id": "hop", "direction": "forward"},
            "against": {"rule_id": "hop", "direction": "reverse"},
        }
        initial = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        for start, end, generator in zip((0.0, *short_ends[:-1]), short_ends, generators, strict=True):
            generator[1, 4], generator[1, 2] = generator[1, 2], 0.0
            generator[2, 5], generator[2, 1] = generator[2, 1], 0.0
            initial = initial @ expm((end - start) * generator)
        assert all(0.12 < probability < 0.45 for probability in initial[4:])
        hits = {"along": 0, "against": 0}
        for index in range(5):
            document["seeds"] = list(range(200 + index * 8, 208 + index * 8))
            if backend != "internal" and index == 0:
                handoff["options"]["native_event_page"] = {"seed": 200, "limit": 256}
            else:
                handoff["options"].pop("native_event_page", None)
            short = call_mcp_tool(process, tool, args, 20 + index)["required_followups"][0]
            if backend != "internal":
                assert short["native_receipt"]["build_reused"]
                assert short["native_receipt"]["model_xml_sha256"] == report["native_receipt"]["model_xml_sha256"]
            competition = short["windows"]["production"]["competition"]
            assert competition["outcomes"].get("absorbed_without_hit", 0) == 0
            assert competition["risk_set_at_start"] == 8
            for channel in competition["channels"]:
                hit = channel["cumulative_incidence"][-1]
                hits[channel["id"]] += hit["hits"]
            if "native_event_page" in short:
                page = short["native_event_page"]
                assert page["next_offset"] is None
                assert len(page["events"]) == short["replicas"][0]["events_total"]
                occupied = dict.fromkeys(["a", "b", "s"], False)
                gas_change = 0
                states = [list(occupied.values())]
                for event in page["events"]:
                    along = event["direction"] == "forward"
                    if event["rule_id"] == "adsorb":
                        [site] = event["role_sites"]
                        assert occupied[site] != along
                        occupied[site] = along
                        gas_change += -1 if along else 1
                    else:
                        left, right, spectator = event["role_sites"]
                        assert [left, right, spectator] == ["a", "b", "s"]
                        assert [occupied[left], occupied[right], occupied[spectator]] == [
                            along, not along, False,
                        ]
                        occupied[left], occupied[right] = not along, along
                    assert sum(occupied.values()) + gas_change == 0
                    states.append(list(occupied.values()))
                for switch in short["replicas"][0]["stage_switches"]:
                    labels = ["s0001" if value else "s0000" for value in states[switch["events_total"]]]
                    payload = json.dumps(labels, separators=(",", ":")).encode()
                    assert switch["occupancy_sha256"] == hashlib.sha256(payload).hexdigest()
        assert hits["along"] / 40 == pytest.approx(initial[4], abs=0.19)
        assert hits["against"] / 40 == pytest.approx(initial[5], abs=0.19)
        document["network"]["potential_protocol"]["stages"][1]["reservoir_activities"]["C(g)"] = 0
        broken = call_mcp_tool(process, tool, args, 2)
        assert broken["status"] == "BLOCK"
        assert "lattice_potential_stage_balance_requires_positive_rates" in broken["caveats"][0]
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
def test_native_potential_protocol_through_stdio(tmp_path, backend):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_potential_protocol")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    handoff["options"]["backend"] = backend
    environment = {
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path / "projects"),
    }
    process = start_mcp_server("compute", env_overrides=environment)
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        discovery = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "compute", "tool": tool, "detail": "full",
        }, 2)
        assert "task" in discovery["tools"][0]["inputSchema"]["required"]
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 3
        )["schema"]
        assert "native_event_page" in schema["options"]["properties"]
        [row] = [row for row in schema["backend_capabilities"]["backends"] if row["id"] == backend]
        if not row["local_launcher_and_interpreter_visible"]:
            pytest.skip(f"{backend} launcher and interpreter are not installed")
        response = call_mcp_tool(process, tool, args, 4)
        assert response["status"] == "partial", response["caveats"]
        first = response["required_followups"][0]
        assert first["chemical_balance"]["status"] == "checked"
        for replica in first["replicas"]:
            assert replica["stage_switches"][0]["time_s"] == replica["trajectory_time_s"] == 0.5
            assert replica["events_total"] == 0 and replica["absorbed_at_s"] is None
        assert first["windows"]["production"]["competition"]["status"] == "incomplete"
        handoff["checkpoint"] = first["checkpoint"]
        handoff["options"]["stop_time_s"] = 1.5
        middle = call_mcp_tool(process, tool, args, 16)
        assert middle["status"] == "partial", middle["caveats"]
        partial = middle["required_followups"][0]
        assert any(row["events_total"] > 0 for row in partial["replicas"])
        assert all(row["absorbed_at_s"] is None for row in partial["replicas"])
        for row in partial["replicas"]:
            assert [switch["time_s"] for switch in row["stage_switches"]] == [0.5, 1.5]
            assert [switch["events_total"] for switch in row["stage_switches"]] == [0, row["events_total"]]
        assert len({row["stage_switches"][1]["occupancy_sha256"] for row in partial["replicas"]}) == 2
        handoff["options"].pop("stop_time_s")
        handoff["checkpoint"] = dict(partial["checkpoint"], payload_sha256="bad")
        rejected = call_mcp_tool(process, tool, args, 5)
        assert "lattice_native_checkpoint_integrity_mismatch" in rejected["caveats"]
    finally:
        process.terminate()
        process.wait(timeout=10)
    process = start_mcp_server("compute", env_overrides=environment)
    try:
        initialize_mcp(process)
        handoff["checkpoint"] = partial["checkpoint"]
        resumed = call_mcp_tool(process, tool, args, 6)
        assert resumed["status"] == "ok", resumed["caveats"]
        result = resumed["required_followups"][0]
        assert result["source_mode"] == "native_execution"
        assert result["scientific_qualification"] == "not_evaluated"
        assert result["native_receipt"]["readback_verified"]
        assert result["potential_protocol"]["production_conditions"] == "driven"
        handoff.pop("checkpoint")
        seed = next(row["seed"] for row in result["replicas"] if row["events_total"] >= 2)
        handoff["options"]["native_event_page"] = {"seed": seed, "limit": 1}
        direct = call_mcp_tool(process, tool, args, 7)["required_followups"][0]
        assert direct["native_receipt"]["build_reused"]
        assert result["checkpoint"] == direct["checkpoint"]
        assert result["windows"] == direct["windows"]
        page = direct["native_event_page"]
        [event] = page["events"]
        assert page["next_offset"] == 1
        assert event["direction"] == "forward"
        assert event["rule_id"] == "adsorb" and event["role_sites"] == ["a"]
        assert event["stage_index"] == (1 if event["time_s"] < 1.5 else 2)
        handoff["options"]["native_event_page"]["offset"] = page["next_offset"]
        second = call_mcp_tool(process, tool, args, 8)["required_followups"][0]["native_event_page"]
        assert second["events"][0]["time_s"] > event["time_s"]
        handoff["options"]["native_event_page"]["seed"] = 999
        invalid = call_mcp_tool(process, tool, args, 9)
        assert "lattice_native_event_page_seed_not_found" in invalid["caveats"]
        handoff["options"]["native_event_page"] = {"seed": seed, "offset": page["matched_event_count"]}
        end_page = call_mcp_tool(process, tool, args, 10)["required_followups"][0]["native_event_page"]
        assert end_page["events"] == [] and end_page["next_offset"] is None
        handoff["checkpoint"] = partial["checkpoint"]
        handoff["options"]["stop_time_s"] = 1.4
        backwards = call_mcp_tool(process, tool, args, 11)
        assert "stop_time_precedes_lattice_checkpoint" in backwards["caveats"]
        del handoff["options"]["stop_time_s"], handoff["options"]["native_event_page"]
        handoff["options"]["event_budget"] = 1
        del handoff["checkpoint"]
        truncated = call_mcp_tool(process, tool, args, 12)
        assert truncated["status"] == "partial"
        prefix = truncated["required_followups"][0]["checkpoint"]
        handoff["checkpoint"] = prefix
        handoff["options"]["event_budget"] = 1000
        completed = call_mcp_tool(process, tool, args, 13)["required_followups"][0]
        assert completed["checkpoint"] == result["checkpoint"]
        assert completed["windows"] == result["windows"]
        del handoff["checkpoint"]
        stages = document["network"]["potential_protocol"]["stages"]
        stages[1]["end_time_s"] = stages[0]["end_time_s"]
        invalid_protocol = call_mcp_tool(process, tool, args, 14)
        assert "lattice_potential_protocol_end_times_must_cover_trajectory" in invalid_protocol["caveats"]
        stages[1]["end_time_s"] = 1.5
        stages[1]["potential_v"] = 0.3
        outside = call_mcp_tool(process, tool, args, 15)
        assert "lattice_potential_stage_failed:1:potential_outside" in outside["caveats"][0]
        expected = result["potential_protocol"]["stages"]
        assert expected[0]["rates"][0]["forward_s_inv"] == 0
        assert expected[1]["rates"][0]["forward_s_inv"] == pytest.approx(0.81014675193693)
        competition = result["windows"]["production"]["competition"]
        assert competition["outcomes"].get("absorbed_without_hit", 0) == 0
        assert competition["channels"][1]["cumulative_incidence"][-1]["probability"] == 0
        assert not list(tmp_path.glob("lattice-*"))
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_spatial_inventory_skill_mcp_resume_and_native_boundary(tmp_path):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_inventory")
    handoff = args["task"]["handoff"]
    process = start_mcp_server(
        "compute",
        env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)},
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}, 2
        )["schema"]
        assert "inventory" in schema["document"]["properties"]
        first = call_mcp_tool(process, tool, args, 3)
        assert first["status"] == "partial", first["caveats"]
        partial = first["required_followups"][0]
        first_event = partial["replicas"][0]["inventory_events"][0]
        assert first_event["after"]["C(g)"] == pytest.approx(0.5 * first_event["time_s"])
        handoff["checkpoint"] = partial["checkpoint"]
        handoff["options"]["event_budget"] = 1000
        resumed = call_mcp_tool(process, tool, args, 4)
        assert resumed["status"] == "ok", resumed["caveats"]
        result = resumed["required_followups"][0]
        assert any(
            event["after"]["C(g)"] > event["before"]["C(g)"]
            for event in result["replicas"][0]["inventory_events"]
        )
        del handoff["checkpoint"]
        direct = call_mcp_tool(process, tool, args, 5)["required_followups"][0]
        assert result["checkpoint"] == direct["checkpoint"]
        assert result["windows"] == direct["windows"]
        handoff["options"]["backend"] = "kmos"
        blocked = call_mcp_tool(process, tool, args, 6)
        assert blocked["status"] == "BLOCK"
        assert "lattice_native_inventory_feedback_requires_internal_backend" in blocked["caveats"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_coupled_inventory_skill_staged_recovery_and_bridge_through_stdio(tmp_path):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_inventory")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    document["inventory"]["feed"] = {
        "initial_amount": 0, "source": "synthetic staged feed", "refill_stages": [
            {"end_time_s": .5, "refill_rate_per_s": 0},
            {"end_time_s": 4, "refill_rate_per_s": 2},
        ],
    }
    document["rules"][0]["rate"]["reservoir_change"]["feed"] = -1
    handoff["options"].update(
        stop_time_s=.5, detail="compact", inventory_event_page={"seed": 1, "limit": 2},
    )
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}

    def discover(process):
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        full = call_mcp_tool(
            process, "chem_compute_list_tools",
            {"server": "chem-compute", "tool": tool, "detail": "full"}, 2,
        )
        assert full["tools"][0]["inputSchema"]["required"] == ["task"]
        schema_args = {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}
        schema = call_mcp_tool(process, tool, schema_args, 3)["schema"]
        assert "refill_stages" in schema["document"]["$defs"]["InventorySpec"]["properties"]
        assert "inventory_event_page" in schema["options"]["properties"]
        assert "inventory_cumulative_exchange" in schema["checkpoint"]["$defs"]["ReplicaCheckpoint"]["properties"]

    first = start_mcp_server("compute", env_overrides=env)
    try:
        discover(first)
        result = call_mcp_tool(first, tool, args, 4)["required_followups"][0]
        checkpoint = result["checkpoint"]
        assert checkpoint["contract_version"].endswith(".v5")
        assert result["inventory_event_page"]["events"] == []
        assert all(row["absorbed_at_s"] is None for row in result["replicas"])
    finally:
        first.terminate()
        first.wait(timeout=10)

    second = start_mcp_server("compute", env_overrides=env)
    try:
        discover(second)
        handoff["options"].pop("stop_time_s")
        handoff["options"].update(event_budget=1000, inventory_audit="C(g)")
        handoff["checkpoint"] = deepcopy(checkpoint)
        handoff["checkpoint"]["replicas"][0]["inventory"]["feed"] = .25
        blocked = call_mcp_tool(second, tool, args, 4)
        assert blocked["status"] == "BLOCK"
        assert "lattice_checkpoint_integrity_mismatch" in blocked["caveats"]
        handoff["checkpoint"] = checkpoint
        resumed = call_mcp_tool(second, tool, args, 5)["required_followups"][0]
        events = resumed["inventory_event_page"]["events"]
        assert events[0]["time_s"] >= 1
        assert events[0]["net_exchange"] == {"C(g)": -1, "feed": -1}
        for name, before in events[0]["before"].items():
            assert events[0]["after"][name] == pytest.approx(before - 1)
        assert events[0]["rate_per_assignment_s_inv"] == pytest.approx(
            8 * math.prod(events[0]["before"].values())
        )
        assert resumed["replicas"][0]["inventory_audit"]["status"] == "unknown"
        assert "inventory_events" not in resumed["replicas"][0]
        del handoff["checkpoint"]
        direct = call_mcp_tool(second, tool, args, 6)["required_followups"][0]
        assert resumed["checkpoint"] == direct["checkpoint"]
        assert resumed["windows"] == direct["windows"]
        row = resumed["replicas"][0]
        assert row["inventory_cumulative_exchange"]["C(g)"] == (
            row["inventory"]["C(g)"] - document["inventory"]["C(g)"]["initial_amount"]
            - row["inventory_balance"]["C(g)"]["integrated_feed_amount"]
        )
        handoff["checkpoint"] = resumed["checkpoint"]
        handoff["options"]["inventory_event_page"]["offset"] = resumed["inventory_event_page"]["next_offset"]
        later = call_mcp_tool(second, tool, args, 7)["required_followups"][0]
        assert later["inventory_event_page"]["events"][0]["index"] == 2
        assert all(row["events_this_call"] == 0 for row in later["replicas"])

        del handoff["checkpoint"]
        del document["inventory"]["feed"]
        del document["rules"][0]["rate"]["reservoir_change"]["feed"]
        document["inventory"]["C(g)"]["refill_rate_per_s"] = 0
        document["rules"][0]["rate"]["reverse_s_inv"] = 2
        document["rules"].pop()
        closed = call_mcp_tool(second, tool, args, 8)["required_followups"][0]
        audit = closed["replicas"][0]["inventory_audit"]
        assert audit["result"]["status"] == "verified"
        bridge = {"task": {
            "task_family": "bridge_batch", "batch_ref": "inventory-audit",
            "project_id": "controlled-interface", "source_ref": "closed inventory",
            "changes_only": True, "snapshot_page": {"inventory_audit": audit["trace"]},
        }}
        query = deepcopy(bridge)
        query["task"]["snapshot_page"]["inventory_audit"] = {"schema": True}
        assert "events" in call_mcp_tool(second, tool, query, 9)["schema"]["properties"]
        reread = call_mcp_tool(second, tool, bridge, 10)
        assert reread == audit["result"]
    finally:
        second.terminate()
        second.wait(timeout=10)


def test_inventory_activity_replaces_mkm_activity_across_potential_and_refill_switches(tmp_path):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_potential_protocol")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    binding = document["network"]
    species = binding["document"]["species"]
    species["C"]["formula"] = "CN"
    species["N(g)"] = species["C(g)"] | {"formula": "N", "activity": .03}
    binding["document"]["steps"][0]["reactants"]["N(g)"] = 1
    for stage in binding["potential_protocol"]["stages"]:
        stage.pop("reservoir_activities", None)
    document["inventory"] = {
        "C(g)": {"initial_amount": 0, "capacity": 2, "source": "synthetic staged carbon",
                 "refill_stages": [{"end_time_s": .5, "refill_rate_per_s": 0},
                                   {"end_time_s": 2.5, "refill_rate_per_s": 2}]},
        "N(g)": {"initial_amount": 2, "amount_per_activity": 2, "source": "synthetic nitrogen"},
    }
    handoff["options"]["inventory_event_page"] = {"seed": 1, "limit": 1}
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        details = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tool": tool, "detail": "full",
        }, 2)
        assert details["tools"][0]["inputSchema"]["required"] == ["task"]
        schema = call_mcp_tool(process, tool, {
            "task": {"task_family": "microkinetics", "schema": "lattice_kmc"},
        }, 3)["schema"]
        assert "amount_per_activity" in schema["document"]["$defs"]["InventorySpec"]["properties"]
        first = call_mcp_tool(process, tool, args, 4)["required_followups"][0]
        assert all(row["events_total"] == 0 for row in first["replicas"])
        handoff["checkpoint"] = first["checkpoint"]
        handoff["options"].pop("stop_time_s")
        stages = binding["potential_protocol"]["stages"]
        stages[1]["reservoir_activities"] = {"C(g)": .4}
        invalid = call_mcp_tool(process, tool, args, 5)
        assert "lattice_potential_stage_overrides_finite_inventory_activity:1" in invalid["caveats"]
        stages[1].pop("reservoir_activities")
        runs = call_mcp_tool(process, tool, args, 6)
        assert runs["status"] == "ok", runs["caveats"]
        resumed = runs["required_followups"][0]
        event, = resumed["inventory_event_page"]["events"]
        assert event["time_s"] >= 1
        stage_index = 1 if event["time_s"] < 1.5 else 2
        barrier = (.76, .74, .72)[stage_index]
        thermal_energy = 8.617333262145e-5 * 300
        prefactor = 1.380649e-23 * 300 / 6.62607015e-34
        unit_rate = prefactor * math.exp(-barrier / thermal_energy)
        assert event["rate_per_assignment_s_inv"] == pytest.approx(
            unit_rate * event["before"]["C(g)"] * event["before"]["N(g)"] / 2,
        )
        assert resumed["chemical_balance"]["status"] == "checked"
        original = resumed["rates"][0]["provenance"]["replaced_reference_activities"]
        assert original == {"C(g)": 0, "N(g)": .03}
        del handoff["checkpoint"]
        direct = call_mcp_tool(process, tool, args, 7)["required_followups"][0]
        assert resumed["checkpoint"] == direct["checkpoint"]
        assert resumed["windows"] == direct["windows"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_inventory_event_page_counts_only_reservoir_changes_through_stdio(tmp_path):
    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="spatial_inventory")
    handoff = args["task"]["handoff"]
    document = handoff["document"]
    document["lattice"] = {
        "mode": "periodic",
        "source": "synthetic diffusion and finite inventory ring",
        "shape": [16],
        "periodic": [True],
        "basis": [{"id": "a", "site_type": "A", "initial": "*"}],
        "bonds": [{"basis": ["a", "a"], "offset": [1]}],
    }
    document["rules"].append({
        "id": "hop",
        "roles": [
            {"site_type": "A", "before": "*", "after": "C"},
            {"site_type": "A", "before": "C", "after": "*"},
        ],
        "edge_kind": "nearest",
        "rate": {
            "mode": "supplied",
            "forward_s_inv": 5,
            "reverse_s_inv": 5,
            "unit": "s^-1",
            "source": "synthetic diffusion",
            "evidence_kind": "synthetic",
        },
    })
    document["inventory"]["C(g)"].update(initial_amount=8, capacity=16)
    handoff["options"].update(
        event_budget=80,
        detail="replicas",
        include_checkpoint=True,
        inventory_event_page={"seed": 1, "limit": 4},
    )
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)}
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        result = call_mcp_tool(process, tool, args, 2)["required_followups"][0]
        row = result["replicas"][0]
        assert row["events_total"] > row["inventory_event_count"]
        assert result["inventory_event_page"]["total_events"] == row["inventory_event_count"]
        assert result["inventory_event_page"]["cumulative_exchange"] == (
            row["inventory_cumulative_exchange"]
        )
        exchange = result["windows"]["production"]["inventory_exchange"]
        assert exchange["basis"] == "accepted_reservoir_changing_events"
        assert exchange["reservoirs"] == ["C(g)"]
        assert [event["index"] for event in row["inventory_events"]] == list(
            range(row["inventory_trace_count"])
        )
        assert result["inventory_event_page"]["events"] == row["inventory_events"][:4]
    finally:
        process.terminate()
        process.wait(timeout=10)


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
        assert report["native_receipt"]["build_reused"] is False
        assert report["input_receipt"]["requested_backend"] == backend
        saved = report["checkpoint"]
        assert report["windows"]["production"]["sampling_status"] == "incomplete"
        assert report["windows"]["production"]["competition"]["status"] == "incomplete"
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
        assert result["native_receipt"]["build_reused"] is False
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
        assert whole["native_receipt"]["build_reused"] is True
        assert whole["native_receipt"]["build_artifact_sha256"] == result["native_receipt"]["build_artifact_sha256"]
        competition = result["windows"]["production"]["competition"]
        assert competition["status"] == "complete"
        assert competition["outcomes"] == {"hit": 4}
        assert sum(row["cumulative_incidence"][-1]["probability"] for row in competition["channels"]) == 1
        original_options = handoff["options"].copy()
        handoff["options"].update(detail="compact", row_offset=1, row_limit=1)
        compact = call_mcp_tool(process, tool, args, 4)["required_followups"][0]
        assert compact["rate_row_count"] == 3
        assert compact["rates"] == result["rates"][1:2]
        assert compact["windows"]["production"]["pairs"] == result["windows"]["production"]["pairs"][1:2]
        assert compact["windows"]["production"]["competition"] == competition
        assert compact["native_receipt"]["build_reused"] is True
        handoff["options"] = original_options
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
