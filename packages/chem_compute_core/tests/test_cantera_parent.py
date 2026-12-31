"""Compare the same pressure-resolved open prediction with the actual Cantera adapter."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, Planck, elementary_charge
from test_kinetic_conditions import redox

TOOL = "chem_compute_campaign_plan_followups"


def test_cantera_open_parent_reuses_standard_states_and_resolved_rates(tmp_path):
    ct = pytest.importorskip("cantera")
    task = skill_example("chem-reaction-kinetics", TOOL, case="cantera-pathway")["task"]
    mapped = task["handoff"]["cantera_mapped"]
    mapped.pop("sensitivity")
    mapped["selectivity_products"] = ["B", "C"]
    model = mapped.pop("network")
    model["species"]["C"] = dict(model["species"]["B"], standard_pressure_bar=1.25)
    model["steps"].append(dict(
        model["steps"][-1], ts="other", products={"C": 1, "*": 1},
        forward_barrier_ev=0.81, connectivity_evidence="synthetic second release",
    ))
    source = dict(task, task_id="internal", handoff=model)
    task.update(task_id="native", depends_on=["internal"], cantera_from_task={"task_id": "internal"})
    scope = dict(task_family="bridge_batch", batch_ref="engine", project_id="comparison",
                 source_ref="analytic", changes_only=True, detail_ids=["internal", "native"])
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        assert call_mcp_tool(server, TOOL, {"task": dict(task_family="microkinetics", schema="backend_probe")}, 3)
        numbers = count(5)

        def call(**kwargs):
            return call_mcp_tool(server, TOOL, {"task": scope | kwargs}, next(numbers))

        def run(parent, child=task):
            batch = call(items=[child, parent])
            return batch["details"]

        baseline = call(items=[task, source])
        records = baseline["details"]
        assert records["native"]["status"] == "ok", records["native"]["caveats"]
        native, = records["native"]["required_followups"]
        prediction, = records["internal"]["required_followups"]
        assert native["cantera_version"] == ct.__version__
        assert native["gas_pressure_pa"] == pytest.approx(75000.0)
        assert native["gas_standard_pressures_bar"] == {"A": 0.5, "B": 2.0, "C": 1.25}
        link = native["parent_comparison"]
        assert link["task_id"] == "internal" and len(link["parent_sha256"]) == 64
        assert link["gas_partial_pressures_bar"] == {"A": 0.75, "B": 0, "C": 0}
        assert link["reference_state"] == "gas" and link["method_profile"] == "test"
        assert link["normalization"] == "per_reference_site"
        assert link["history_max_abs_coverage_difference"] < 1e-8
        assert link["history_max_abs_net_flux_difference_per_site_s"] < 1e-8
        assert link["max_abs_selectivity_difference"] < 1e-8
        assert native["scientific_qualification"] == "not_assessed"
        k = Boltzmann * 300 / Planck
        kt = Boltzmann * 300 / elementary_charge
        a, b, c = [k * math.exp(-v / kt) for v in (0.76, 0.79, 0.81)]
        decay = 2.5*a + b + c
        for row, ref in zip(native["history"], prediction["history"], strict=True):
            assert row["time_s"] == ref["time_s"]
            theta = -1.5 * a * math.expm1(-decay * row["time_s"]) / decay
            assert row["coverage"]["X"] == pytest.approx(theta, abs=1e-8)
            for name, rate in {"B": b, "C": c}.items():
                assert row["reservoir_production_per_site_s"][name] == pytest.approx(rate * theta, abs=1e-8)
                if theta > 0:
                    assert row["selectivity"][name] == pytest.approx(rate / (b + c))

        changed = deepcopy(source)
        changed["handoff"]["species"]["A"]["pressure_bar"] = 0.25
        updated = call(since_token=baseline["snapshot_token"], changes=[changed])
        assert updated["recomputed"] == 2
        second, = updated["details"]["native"]["required_followups"]
        assert second["gas_pressure_pa"] == pytest.approx(25000)
        assert second["parent_comparison"]["parent_sha256"] != link["parent_sha256"]
        assert second["endpoint"]["coverage"]["X"] < native["endpoint"]["coverage"]["X"]

        ambiguous = deepcopy(task)
        ambiguous["handoff"]["cantera_mapped"]["network"] = model
        assert run(source, ambiguous)["native"]["caveats"] == ["provide_one_cantera_network_source"]
        assert run(source, dict(task, system_ref="other"))["native"]["status"] == "BLOCK"
        loss = deepcopy(source)
        gas = loss["handoff"]["species"]["A"]
        gas["activity"] = gas.pop("pressure_bar") / gas.pop("standard_pressure_bar")
        blocked = run(loss)
        assert blocked["internal"]["status"] == "ok"
        assert "explicit_ideal_gas_pressure" in str(blocked["native"]["caveats"])
        electrochemical = run(dict(source, handoff=redox()))
        assert electrochemical["internal"]["status"] == "ok"
        assert "electrochemical_conditions" in str(electrochemical["native"]["caveats"])
        assert run(source)["native"]["required_followups"] == [native]


def test_cantera_temperature_and_activity_page_match_recorded_endpoint(tmp_path):
    pytest.importorskip("cantera")
    task = skill_example("chem-reaction-kinetics", TOOL, case="cantera-pathway")["task"]
    mapped = task["handoff"]["cantera_mapped"]
    mapped.pop("sensitivity")
    model = mapped.pop("network")
    model.update(
        page=dict(offset=1, limit=3),
        condition_sweep=dict(
            temperatures=[
                dict(temperature_k=t, species_g_ev=dict.fromkeys(model["species"], 0.0),
                     forward_barriers_ev=dict(ads=barrier, release=0.79), evidence=f"analytic at {t} K")
                for t, barrier in ((300, 0.76), (340, 0.78))
            ],
            reservoir_cases=[
                dict(id="lean", activities={"A": 0.25}, evidence="dilute fixture"),
                dict(id="rich", activities={"A": 2.5}, evidence="concentrated fixture"),
            ],
        ),
    )
    source = dict(task, task_id="grid", handoff=model)
    task.update(task_id="warm", depends_on=["grid"], cantera_from_task={"task_id": "grid", "condition_index": 2})
    missing = dict(task, task_id="missing", cantera_from_task={"task_id": "grid", "condition_index": 0})
    rich = dict(task, task_id="rich", cantera_from_task={"task_id": "grid", "condition_index": 3})
    scope = dict(task_family="bridge_batch", detail_ids=["grid", "warm", "rich", "missing"])
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        args = dict(task=dict(scope, items=[missing, task, rich, source]))
        records = call_mcp_tool(server, TOOL, args, 3)["details"]
        assert records["grid"]["status"] == "ok"
        assert records["warm"]["status"] == "ok", records["warm"]["caveats"]
        assert records["missing"]["caveats"] == ["cantera_condition_not_on_recorded_page"]
        grid, = records["grid"]["required_followups"]
        for key, index, activity in [("warm", 2, 0.25), ("rich", 3, 2.5)]:
            native, = records[key]["required_followups"]
            assert native["temperature_k"] == 340
            assert native["gas_pressure_pa"] == pytest.approx(activity * 50000)
            link = native["parent_comparison"]
            assert link["comparison_scope"] == "recorded_endpoint"
            assert "history_max_abs_coverage_difference" not in link
            assert link["condition_index"] == index and link["grid_sha256"] == grid["grid_sha256"]
            assert link["temperature_evidence"] == "analytic at 340 K"
            assert link["reservoir"]["activities"] == {"A": activity}
            assert link["gas_partial_pressures_bar"]["A"] == pytest.approx(activity * 0.5)
            assert abs(link["coverage_difference"]["X"]) < 1e-8
            assert abs(link["net_flux_difference_per_site_s"]["B"]) < 1e-8
            # The active case uses a different adsorption barrier, not the baseline.
            theta = activity / (1 + activity + math.exp(-0.01 * elementary_charge / (Boltzmann * 340)))
            assert native["endpoint"]["coverage"]["X"] == pytest.approx(theta, abs=1e-8)


def test_cantera_reopens_original_and_derived_reversible_gas_pages(tmp_path, monkeypatch):
    from _mcp_router_helpers import load_mcp_module

    ct = pytest.importorskip("cantera")
    from chem_compute_campaign import cantera_kinetics

    phases = cantera_kinetics._mapped_phases
    constants = {}

    def audit_phases(engine, network, *args):
        resolved = phases(engine, network, *args)
        surface = resolved[1]
        constants[network.steps[0].forward_barrier_ev] = (
            surface.forward_rate_constants[0], surface.reverse_rate_constants[0],
        )
        return resolved

    monkeypatch.setattr(cantera_kinetics, "_mapped_phases", audit_phases)
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "data"))
    run = getattr(load_mcp_module("mcp_campaign_tools"), TOOL)
    task = skill_example("chem-reaction-kinetics", TOOL, case="cantera-pathway")["task"]
    mapped = task["handoff"]["cantera_mapped"]
    mapped.pop("sensitivity")
    model = mapped.pop("network")
    model["condition_sweep"] = dict(reservoir_cases=[
        dict(id="backpressure", activities={"A": .25, "B": .04}, evidence="synthetic")
    ])
    scope = dict(task_family="bridge_batch", source_ref="synthetic", changes_only=True,
                 project_id="comparison", batch_ref="reversible")
    source = dict(task, task_id="grid", handoff=model)
    saved = run(dict(task=dict(scope, items=[source], detail_ids=["grid"])))
    page, = saved["details"]["grid"]["required_followups"]
    link = dict(task_id="grid", grid_sha256=page["grid_sha256"])
    base = dict(task, depends_on=["grid"])
    review = dict(initials=[{"*": 0, "X": 1}], coverage_tolerance=1e-7, product="B", step_ev=1e-5)
    variants = [
        dict(base, task_id="review", handoff=dict(model="open", steady_review=review), barrier_from_task=link),
        dict(base, task_id="changed", handoff=dict(model="open"),
             barrier_from_task=dict(link, forward_barriers_ev={"ads": .78}, hypothesis_ref="synthetic")),
    ]
    solved = run(dict(task=dict(scope, since_token=saved["snapshot_token"], changes=variants)))
    assert solved["status"] == "ok"
    checks = [dict(task, task_id="ct-"+name, depends_on=[name],
                   cantera_from_task=dict(task_id=name, condition_index=0)) for name in ["grid", "review", "changed"]]
    checks[1]["handoff"] = dict(cantera_mapped=dict(
        mapped, sensitivity=dict(transition_state="ads", shift_ev=review["step_ev"]),
    ))
    result = run(dict(task=dict(scope, since_token=solved["snapshot_token"], changes=checks,
                                detail_ids=[row["task_id"] for row in checks])))
    assert result["reused"] == 3
    for name, barrier in [("grid", .76), ("review", .76), ("changed", .78)]:
        record = result["details"]["ct-"+name]
        assert record["status"] == "ok", record["caveats"]
        native, = record["required_followups"]
        assert native["cantera_version"] == ct.__version__
        assert native["gas_standard_pressures_bar"] == {"A": .5, "B": 2.}
        assert native["gas_pressure_pa"] == pytest.approx(20500)
        evidence = native["parent_comparison"]
        assert evidence["task_id"] == name
        assert evidence["gas_partial_pressures_bar"] == {"A": .125, "B": .08}
        assert abs(evidence["net_flux_difference_per_site_s"]["B"]) < 1e-8
        if name != "grid":
            key = "control_source" if name == "review" else "barrier_hypothesis"
            assert evidence[key]["baseline_task_id"] == "grid"
            assert evidence[key]["baseline_grid_sha256"] == page["grid_sha256"]
        # Both reversible steps contribute at nonzero product pressure.
        k1, k2 = [Boltzmann * 300 / Planck * math.exp(-v * elementary_charge / (Boltzmann * 300))
                  for v in (barrier, .79)]
        feed = .25*k1 + .04*k2
        decay = feed + k1 + k2
        theta = -feed * math.expm1(-decay*50) / decay
        assert native["endpoint"]["coverage"]["X"] == pytest.approx(theta, abs=1e-8)
        flux = k2*(theta-.04*(1-theta))
        assert native["endpoint"]["reservoir_production_per_site_s"]["B"] == pytest.approx(flux, abs=1e-8)
        if name == "review":
            probe = evidence["steady_control_comparison"]
            assert probe["transition_state"] == "ads"
            assert probe["shift_ev"] == review["step_ev"]
            product = probe["products"]["B"]
            assert product["parent_rate_control"] == pytest.approx(1.04*k2/decay, abs=1e-6)
            assert abs(product["rate_control_difference"]) < 1e-6
            assert "selectivity_control_difference" not in product
        else:
            assert "steady_control_comparison" not in evidence
    for sign in (-1, 1):
        shift = sign * review["step_ev"]
        factor = math.exp(-shift * elementary_charge / (Boltzmann * 300))
        for perturbed, original in zip(constants[.76 + shift], constants[.76], strict=True):
            assert perturbed / original == pytest.approx(factor, rel=2e-9)


def test_control_comparison_requires_stationary_pairs_and_matching_product_basis():
    from chem_compute_campaign.bridge_cantera import _steady_comparison

    network = dict(steps=[dict(ts="ads", temperature_k=310, forward_barrier_ev=.75)])
    review = dict(
        status="consistent_sampled_endpoints", product="B", step_ev=.0001, degree_of_rate_control={"ads": .4},
        degree_of_selectivity_control={"B": {"ads": -.3}}, selectivity={"B": .1, "C": .9},
        control_probe=dict(parameter="paired_transition_state_shift_at_fixed_state_energies", step_ev=.0001,
                           channels={"ads": {"forward_barrier_ev": .75}}),
    )
    steady = dict(status="sampled_window_stationary", products={
        "B": dict(status="evaluated", rate_control=.41, selectivity_control=-.35),
        "C": dict(status="positive_resolved_production_required"),
    })
    measure = dict(method="paired_transition_state_energy_central_difference", transition_state="ads",
                   shift_ev=.0001, steady_control=steady)
    native = dict(temperature_k=310, sensitivity=measure)
    response = _steady_comparison(review, native, network)["products"]["B"]
    assert response["rate_control_difference"] == pytest.approx(.01)
    assert response["selectivity_control_difference"] == pytest.approx(-.05)
    steady["products"].pop("C")
    assert "selectivity_control_difference" not in _steady_comparison(review, native, network)["products"]["B"]
    for other in [dict(native, temperature_k=320), dict(native, sensitivity=dict(measure, shift_ev=.001)),
                  dict(native, sensitivity=dict(measure, steady_control={"status": "steady_window_unresolved"}))]:
        assert _steady_comparison(review, other, network)["status"] == "unavailable"
