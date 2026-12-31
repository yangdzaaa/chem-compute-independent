"""Reuse the reviewed thermally corrected surface hop without retyping either barrier."""

import math
from copy import deepcopy
from functools import lru_cache
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from scipy.constants import Boltzmann, Planck, electron_volt
from test_mcp_skill_discovery import guide
from test_periodic_neb_handoff import network, receipt

TOOL = "chem_compute_campaign_plan_followups"


@lru_cache(maxsize=1)
def feed():
    hit, = guide("--examples", "复用正逆势垒比较不同活度", "--limit", "1")
    assert hit["template_kind"] == "fragment" and hit["tool"] == TOOL
    return guide("--example", hit["id"])["template"]["task"]["handoff"]["condition_sweep"]


def task(key, model):
    return dict(task_id=key, task_family="microkinetics", gate_status="PASS",
                system_ref="fixture", handoff=model)


@pytest.fixture(scope="module")
def invoke(tmp_path_factory):
    root = tmp_path_factory.mktemp("neb-sweep")
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(root), CHEM_COMPUTE_EVIDENCE_ROOT=str(root / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        requests = count(3)

        def call(item):
            return call_mcp_tool(server, TOOL, {"task": item}, next(requests))

        yield call


@pytest.mark.parametrize("reverse", [False, True])
def test_two_activities_match_independent_single_points_in_both_directions(invoke, reverse):
    data = network(receipt())
    hop = data["steps"][-1]
    if reverse:
        hop["reactants"], hop["products"] = hop["products"], hop["reactants"]
        hop["neb"]["direction"] = "reverse"
    expected = (0.63, 0.83) if reverse else (0.83, 0.63)
    coverages = []
    for i, case in enumerate(feed()["reservoir_cases"]):
        single = deepcopy(data)
        single["species"]["H"]["pressure_bar"] = case["activities"]["H"]
        direct, = invoke(task("single", single))["required_followups"]
        grid = dict(data, condition_sweep=feed(), page=dict(detail="full", limit=1, offset=i))
        reply = invoke(task("grid", grid))
        assert reply["status"] == "ok", reply["caveats"]
        page, = reply["required_followups"]
        observed = page["conditions"][0]["prediction"]
        summary = page["neb_reference"]["channels"]["diffusion"]
        assert page["neb_reference"]["prefactor"] == "k_B*T/h" and summary["temperature_k"] == 300
        assert observed["coverage"] == pytest.approx(direct["coverage"])
        assert observed["reservoir_activities"]["H"] == case["activities"]["H"]
        coverages.append(observed["coverage"]["H_top"])
        step = observed["rates"][-1]
        for key, expected_value in direct["rates"][-1].items():
            if key.endswith("flux_per_site_s"):
                # Canonical grid order may change the last rounding bits in the ODE.
                assert step[key] == pytest.approx(expected_value, abs=1e-12)
            else:
                assert step[key] == expected_value
        assert step["neb_evidence"]["qualification_id"] == summary["qualification_id"] == "neb"
        assert summary["network_forward_source_direction"] == ("reverse" if reverse else "forward")
        assert summary["reaction_free_energy_ev"] == pytest.approx(expected[0] - expected[1])
        for side, barrier in zip(("forward", "reverse"), expected, strict=True):
            assert step[side + "_barrier_ev"] == pytest.approx(barrier)
            assert summary[side + "_barrier_ev"] == pytest.approx(barrier)
            kt = Boltzmann * 300
            assert step[side + "_s_inv"] == pytest.approx(kt / Planck * math.exp(-barrier * electron_volt / kt))
    assert coverages[1] > coverages[0]


def test_receipt_and_network_must_stay_bound_across_pages(invoke):
    doc = dict(network(receipt()), condition_sweep=feed(), page=dict(limit=1))
    first, = invoke(task("first", doc))["required_followups"]
    doc["page"]["cursor"] = first["next_cursor"]
    saddle = doc["steps"][-1]
    evidence = saddle["neb"]["report"]
    evidence["qualification_id"] = saddle["connectivity_evidence"] = "same-energy-another-receipt"
    assert "cursor_does_not_match" in str(invoke(task("changed", doc))["caveats"])
    del doc["page"]
    for extension, reason in (
        (dict(potential_response={}), "cannot_reapply_CHE_or_NEB"),
        (dict(condition_sweep=dict(temperatures=[{"temperature_k": 400}])), "temperature_specific_barriers"),
    ):
        assert reason in str(invoke(task("mismatch", doc | extension))["caveats"])
    doc["species"]["H_bridge"]["g_ev"] = 0.1
    assert "network_neb_free_energy_mismatch" in str(invoke(task("energy", doc))["caveats"])


def test_saved_neb_parent_drives_compact_sweep_and_selected_cantera_condition(invoke):
    pytest.importorskip("cantera")
    report = receipt()
    model = dict(network(report), condition_sweep=feed())
    gas = model["species"]["N2"]
    gas.update(pressure_bar=gas.pop("activity"), standard_pressure_bar=1.0)
    hop = model["steps"][-1]
    del hop["neb"]["report"], hop["neb"]["method_version"], hop["connectivity_evidence"]
    parent = dict(task("barrier", dict(neb_qualification=report, system_ref="fixture")),
                  task_family="periodic_review")
    sweep = dict(task("grid", model), depends_on=["barrier"], neb_from_task_ids={"diffusion": "barrier"})
    native = dict(task("mapped", dict(cantera_mapped=dict(
        site_density_mol_cm2=2e-9, site_density_ref="synthetic", source="synthetic NEB test",
    ))), depends_on=["grid"], cantera_from_task=dict(task_id="grid", condition_index=0))
    scope = dict(task_family="bridge_batch", batch_ref="hopping", project_id="fixture",
                 source_ref="synthetic", changes_only=True)
    stored = invoke(dict(scope, items=[parent]))
    linked = invoke(dict(scope, since_token=stored["snapshot_token"], changes=[native, sweep],
                         detail_ids=["grid", "mapped"]))
    page, = linked["details"]["grid"]["required_followups"]
    assert linked["reused"] == 1 and page["evaluated_conditions"] == 2
    assert all("rates" not in row["prediction"] for row in page["conditions"])
    options = dict(axis="temperature_k", metric="coverage", species="H_bridge", include_table=True)
    read = invoke(dict(scope, since_token=linked["snapshot_token"], snapshot_page=dict(
        inspect=dict(task_id="grid", kinetic_sweep=options))))
    assert read["solver_invocations"] == 0
    assert read["kinetic_sweep"]["neb_reference"] == page["neb_reference"]
    mapped = linked["details"]["mapped"]
    assert mapped["status"] == "ok", mapped["caveats"]
    check = mapped["required_followups"][0]["parent_comparison"]
    assert check["gas_partial_pressures_bar"]["H"] == 0.5
    assert max(map(abs, check["coverage_difference"].values())) < 1e-7
