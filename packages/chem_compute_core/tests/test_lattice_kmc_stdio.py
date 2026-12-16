import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_kmc_router import _task


def test_concurrent_stdio_pages_preserve_valid_checkpoint_when_one_copy_is_corrupted():
    task = _task()
    tool = "chem_compute_campaign_plan_followups"
    task["handoff"]["document"]["lattice"]["shape"] = [128]
    task["handoff"]["options"].update(event_budget=12)

    def calls(requests):
        process = start_mcp_server("compute")
        try:
            initialize_mcp(process)
            return [
                call_mcp_tool(process, tool, {"task": item}, index)
                for index, item in enumerate(requests, 1)
            ]
        finally:
            process.kill()
            process.wait()

    [partial] = calls([task])
    assert partial["status"] == "partial"
    checkpoint = json.loads(json.dumps(partial["required_followups"][0]["checkpoint"]))
    task["handoff"]["checkpoint"] = checkpoint
    task["handoff"]["options"].update(
        event_budget=5000, detail="compact", row_limit=1, row_offset=1, include_checkpoint=True
    )
    corrupted = json.loads(json.dumps(task))
    corrupted["handoff"]["checkpoint"]["replicas"][0]["state"].pop()
    with ThreadPoolExecutor(max_workers=2) as executor:
        clean_future = executor.submit(calls, [task, task])
        damaged_future = executor.submit(calls, [corrupted, task])
        first, warm = clean_future.result()
        rejected, recovered = damaged_future.result()
    assert rejected["status"] == "BLOCK"
    assert "checkpoint_integrity_mismatch" in rejected["caveats"][0]
    for result in (first, warm, recovered):
        assert result["status"] == "ok"
    expected = first["required_followups"][0]
    assert expected["windows"]["production"]["coverage"][0]["state"] == "C"
    assert warm["required_followups"][0]["checkpoint"] == expected["checkpoint"]
    assert recovered["required_followups"][0]["windows"] == expected["windows"]


def test_lattice_kmc_blocks_restart_between_stdio_processes():
    task = _task()
    handoff = task["handoff"]
    document = handoff["document"]
    document["production_blocks"] = 4
    document["track_exposure"] = ["adsorb"]
    document["equilibration_s"] = 1.0
    document["lattice"]["shape"] = [64]
    document["end_time_s"] = 100.0
    document["lattice"]["bonds"] = [{"basis": ["a", "a"], "offset": [1], "directed": True}]
    handoff["options"].update(event_budget=1000, stop_time_s=2.13, detail="compact", row_limit=1)
    tool = "chem_compute_campaign_plan_followups"
    first = start_mcp_server("compute")
    try:
        initialize_mcp(first)
        schema_request = {"task": {"task_family": "microkinetics", "schema": "lattice_kmc"}}
        schemas = call_mcp_tool(first, tool, schema_request, 1)
        assert "production_blocks" in schemas["schema"]["document"]["properties"]
        assert "track_exposure" in schemas["schema"]["document"]["properties"]
        partial = call_mcp_tool(first, tool, {"task": task}, 2)
        assert partial["status"] == "partial"
        prev = partial["required_followups"][0]
        assert prev["windows"]["production"]["sampling_status"] == "incomplete"
        checkpoint = json.loads(json.dumps(prev["checkpoint"]))
    finally:
        first.kill()
        first.wait()

    second = start_mcp_server("compute")
    try:
        initialize_mcp(second)
        handoff["options"].pop("stop_time_s")
        handoff["options"].update(detail="replicas", include_checkpoint=True, event_budget=20_000)
        handoff["checkpoint"] = dict(
            checkpoint, contract_version="chem.compute.lattice-kmc-checkpoint.v3"
        )
        obsolete = call_mcp_tool(second, tool, {"task": task}, 10)
        assert obsolete["status"] == "BLOCK" and not obsolete["required_followups"]
        assert obsolete["caveats"] == [
            "lattice_checkpoint_version_mismatch_rerun_original_document_without_checkpoint"
        ]
        handoff["checkpoint"] = checkpoint
        continued = call_mcp_tool(second, tool, {"task": task}, 1)
        assert continued["status"] == "ok"
        resumed = continued["required_followups"][0]
        handoff.pop("checkpoint")
        whole = call_mcp_tool(second, tool, {"task": task}, 2)["required_followups"][0]
        assert resumed["checkpoint"] == whole["checkpoint"]
        assert resumed["replicas"][0]["events_total"] > 8_000
        assert resumed["windows"] == whole["windows"]
        assert resumed["windows"]["production"]["event_exposure"][0]["status"] == "observed"
        assert (
            resumed["replicas"][0]["production_blocks"] == whole["replicas"][0]["production_blocks"]
        )

        handoff["options"].update(detail="compact", include_checkpoint=False)
        compact = call_mcp_tool(second, tool, {"task": task}, 3)["required_followups"][0]
        assert "checkpoint" not in compact
        assert compact["windows"]["production"]["row_counts"]["pairs"] == 4
        assert (
            compact["windows"]["production"]["pairs"] == whole["windows"]["production"]["pairs"][:1]
        )
        handoff["document"]["rules"][0]["rate"]["forward_s_inv"] = 1.2
        handoff["checkpoint"] = checkpoint
        invalid = call_mcp_tool(second, tool, {"task": task}, 4)
        assert invalid["status"] == "BLOCK"
        assert any("checkpoint_model_mismatch" in reason for reason in invalid["caveats"])
    finally:
        second.kill()
        second.wait()


def test_mkm_network_to_lattice_via_mcp_mass_and_rate_provenance():
    task = _task()
    handoff = task["handoff"]
    doc = handoff["document"]
    doc["lattice"]["shape"] = [96]
    doc["lattice"]["bonds"] = [{"basis": ["a", "a"], "offset": [1], "directed": True}]
    doc["seeds"] = [1, 9, 70, 99]
    doc["equilibration_s"] = 4.0
    doc["end_time_s"] = 12.0
    doc["track_exposure"] = ["adsorb"]
    handoff["options"].update(event_budget=10000)
    handoff["options"]["diagnostics"] = {
        "coordination": [
            {
                "central_site_type": "A",
                "central_state": "C",
                "orientation": "outgoing",
                "neighbor": {"site_type": "A", "state": "C", "edge_kind": "nearest"},
            }
        ]
    }
    context = dict(temperature_k=300.0, unit="eV", method_profile="test", reference_state="1bar")

    def species(formula, sites, activity=None):
        return dict(
            **context,
            formula=formula,
            sites=sites,
            g_ev=0.0,
            charge=0,
            activity=activity,
            evidence="synthetic",
        )

    network = dict(
        model="open",
        pools={"A": 1.0},
        species={
            "*": species("", {"A": 1}),
            "C": species("C", {"A": 1}),
            "C(g)": species("C", {}, 0.7),
        },
        initial={"*": 1.0, "C": 0.0},
        steps=[
            dict(
                **context,
                ts="t1",
                reactants={"C(g)": 1, "*": 1},
                products={"C": 1},
                forward_barrier_ev=0.76,
                imaginary_modes=1,
                connectivity_evidence="synthetic",
            )
        ],
        time_s=12.0,
        residual_tolerance_s_inv=1e-6,
    )
    doc["network"] = dict(
        document=network,
        source="synthetic shared MKM",
        evidence_kind="synthetic",
        site_type_pools={"A": "A"},
    )
    doc["rules"][0]["rate"] = dict(
        mode="open_network", ts="t1", factor_per_assignment=1.0, mapping_source="independent site"
    )
    mean = dict(task, task_id="mean", handoff=network)
    spatial = dict(task, task_id="space", depends_on=["mean"])
    batch = dict(task_family="bridge_batch", items=[spatial, mean], detail_ids=["mean", "space"])
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        first = call_mcp_tool(process, "chem_compute_campaign_plan_followups", {"task": batch}, 1)
        assert first["status"] == "ok"
        results = {
            name: detail["required_followups"][0] for name, detail in first["details"].items()
        }
        kmc, mkm = results["space"], results["mean"]
        c_coverage = next(
            row for row in kmc["windows"]["production"]["coverage"] if row["state"] == "C"
        )
        assert abs(c_coverage["mean"] - mkm["coverage"]["C"]) < 0.03
        [coordination] = kmc["windows"]["production"]["coordination"]
        assert coordination["status"] == "sampled"
        assert coordination["mean_neighbors_per_occupied_central_site"] == pytest.approx(
            c_coverage["mean"], abs=0.065
        )
        assert kmc["rates"][0]["forward_s_inv"] == 0.7 * mkm["rates"][0]["forward_s_inv"]
        assert kmc["rates"][0]["reverse_s_inv"] == mkm["rates"][0]["reverse_s_inv"]
        assert kmc["rates"][0]["provenance"]["reservoir_activity_exponents"] == {
            "forward": {"C(g)": 1},
            "reverse": {},
        }
        assert kmc["chemical_balance"]["status"] == "checked"
        assert kmc["windows"]["production"]["event_exposure"][0]["observed_events"] > 0
        sampled_network = json.loads(json.dumps(network))
        sampled_network["species"]["C"]["g_ev"] = 0.04
        handoff["options"]["rate_study"] = {
            "seed_design": "common",
            "site_type": "A",
            "state": "C",
            "exposure_rule": "adsorb",
            "advance_samples": ["reference"],
            "samples": {
                "reference": {"network": network, "source": "condition reference"},
                "sample": {"network": sampled_network, "source": "sampled free energy"},
            },
        }
        handoff["options"]["size_study"] = {
            "larger": [{"shape": [128], "seeds": [10, 20, 30, 40]}],
            "tolerance": {"coverage": 0.1, "pair_probability": 0.1, "tof_per_site_s": 1},
        }
        request = {"task": task}
        tool = "chem_compute_campaign_plan_followups"
        partial = call_mcp_tool(process, tool, request, 3)
        assert partial["status"] == "partial"
        payload = partial["required_followups"][0]
        assert payload["rate_study"]["sizes"][1]["samples"][1]["status"] == "pending"
        handoff["options"]["rate_study"]["advance_samples"] = ["sample"]
        original = payload["checkpoint"]
        handoff["checkpoint"] = {**original, "cases": {}}
        assert call_mcp_tool(process, tool, request, 6)["status"] == "BLOCK"
        handoff["checkpoint"] = original
        sampled = call_mcp_tool(process, tool, request, 7)
        assert sampled["status"] == "ok"
        study = sampled["required_followups"][0]["rate_study"]
        assert [row["shape"] for row in study["sizes"]] == [[96], [128]]
        assert all(row["samples"][0]["events_this_call"] == 0 for row in study["sizes"])
        variation = study["variation"]
        assert variation["sample_means"]["reference"] == pytest.approx(c_coverage["mean"])
        assert variation["sample_means"]["sample"] < variation["sample_means"]["reference"]
        assert variation["estimated_parameter_variance"] > 0
        sampled_network["species"]["C(g)"]["activity"] = 0.49
        invalid = call_mcp_tool(process, "chem_compute_campaign_plan_followups", request, 4)
        assert invalid["status"] == "BLOCK"
        assert "rate_sample_condition_or_network_mismatch:sample" in invalid["caveats"][0]
        handoff.pop("checkpoint")
        handoff["options"].pop("rate_study")
        handoff["options"].pop("size_study")
        doc["rules"][0]["roles"][0]["after"] = "*"
        blocked = call_mcp_tool(process, "chem_compute_campaign_plan_followups", {"task": batch}, 2)
        assert blocked["details"]["space"]["status"] == "BLOCK"
        assert "stoichiometry_mismatch" in blocked["details"]["space"]["caveats"][0]
    finally:
        process.kill()
        process.wait()


def test_spatial_selectivity_is_reproducible_across_transport_and_event_budgets():
    task = _task()
    handoff = task["handoff"]
    document = handoff["document"]
    document["production_blocks"] = 4
    document["rules"][0]["rate"]["reverse_s_inv"] = 0.0
    for name, rate in (("p1", 2.0), ("p2", 3.0)):
        rule = json.loads(json.dumps(document["rules"][0]))
        rule["id"] = name
        rule["roles"][0].update(before="C", after="*")
        rule["rate"].update(forward_s_inv=rate, reservoir_change={name: 1})
        document["rules"].append(rule)
    handoff["options"]["selectivity"] = {
        "products": {"p1": 1.0, "p2": 1.0},
        "basis": "gross_production",
        "source": "synthetic product definition",
    }
    process = start_mcp_server("compute")
    tool = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        first = call_mcp_tool(process, tool, {"task": task}, 1)
        assert first["status"] == "partial"
        payload = first["required_followups"][0]
        assert payload["windows"]["production"]["selectivity"]["status"] == "incomplete"

        handoff["checkpoint"] = payload["checkpoint"]
        handoff["options"]["event_budget"] = 1000
        resumed = call_mcp_tool(process, tool, {"task": task}, 2)["required_followups"][0]
        handoff.pop("checkpoint")
        direct = call_mcp_tool(process, tool, {"task": task}, 3)["required_followups"][0]
        assert resumed["windows"] == direct["windows"]
        window = direct["windows"]["production"]
        assert window["duration_s"] == 5.0 and window["end_s"] == 5.0
        fractions = window["selectivity"]["products"]
        assert sum(row["fraction"] for row in fractions) == pytest.approx(1.0)
        handoff["options"]["selectivity"]["products"]["absent"] = 1.0
        bad = call_mcp_tool(process, tool, {"task": task}, 4)
        assert bad["status"] == "BLOCK"
        assert "lattice_selectivity_unknown_reservoirs:absent" in bad["caveats"][0]
    finally:
        process.kill()
        process.wait()
