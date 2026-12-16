"""Analytic reversible competition and application-level inverse-kinetics checks."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest
from chem_compute_campaign.kinetics_inference import (
    evaluate_kinetics,
    fit_kinetics,
    kinetics_inference_schema,
)
from chem_compute_campaign.open_kinetics import Reaction, open_transient
from scipy.constants import Boltzmann, Planck, elementary_charge
from test_kinetic_conditions import redox

from chem_compute_campaign import kinetics_inference_forward as forward

TRUTH = {"exit_ts": -0.013, "surface_g": 0.017}
SOURCE = {"kind": "synthetic", "ref": "analytic reversible competition"}


def network(feed, temperature=300.0, *, b=0.04, c=0.13, occupied=0.19):
    context = dict(
        temperature_k=temperature,
        method_profile="synthetic-TST",
        reference_state="1 bar",
        unit="eV",
    )

    def species(sites, formula="CO", **settings):
        return dict(
            **context,
            formula=formula,
            sites=sites,
            charge=0,
            g_ev=0.0,
            evidence="fixture",
            **settings,
        )

    def step(ts, reactants, products, barrier):
        return dict(
            **context,
            ts=ts,
            reactants=reactants,
            products=products,
            forward_barrier_ev=barrier,
            imaginary_modes=1,
            connectivity_evidence="synthetic-" + ts,
        )

    return dict(
        model="open",
        pools={"M": 0.8},
        initial={"*": 0.8 - occupied, "X*": occupied},
        time_s=16.0,
        residual_tolerance_s_inv=1e-8,
        species={
            "A": species({}, pressure_bar=feed, standard_pressure_bar=1.0),
            "B": species({}, activity=b),
            "C": species({}, activity=c),
            "*": species({"M": 1}, ""),
            "X*": species({"M": 1}),
        },
        steps=[
            step("ads", {"A": 1, "*": 1}, {"X*": 1}, 0.77),
            step("B_exit", {"X*": 1}, {"B": 1, "*": 1}, 0.78),
            step("C_exit", {"X*": 1}, {"C": 1, "*": 1}, 0.80),
        ],
    )


def analytic(net, values=TRUTH):
    temp = net["steps"][0]["temperature_k"]
    kt = Boltzmann * temp / elementary_charge
    site_count, initial = net["pools"]["M"], net["initial"]["X*"]

    def rate(barrier):
        return Boltzmann * temp / Planck * math.exp(-barrier / kt)

    g, shift = values["surface_g"], values["exit_ts"]
    a_f, a_r = rate(0.77), rate(0.77 - g)
    b_f, b_r = rate(0.78 + shift - g), rate(0.78 + shift)
    c_f, c_r = rate(0.80 + shift - g), rate(0.80 + shift)
    species = net["species"]
    a = species["A"]["pressure_bar"] / species["A"]["standard_pressure_bar"]
    b, c = species["B"]["activity"], species["C"]["activity"]
    adsorption = a_f * a + b_r * b + c_r * c
    relaxation = adsorption + a_r + b_f + c_f
    fixed = site_count * adsorption / relaxation

    def instant(t):
        return fixed + (initial - fixed) * math.exp(-relaxation * t)

    def window(start, end):
        decay_integral = math.exp(-relaxation * start) * -math.expm1(-relaxation * (end - start))
        return fixed + (initial - fixed) * decay_integral / (relaxation * (end - start))

    def products(coverage):
        return dict(
            B=b_f * coverage - b_r * b * (site_count - coverage),
            C=c_f * coverage - c_r * c * (site_count - coverage),
        )

    return instant, window, products


def observed(
    row_id,
    obs,
    value,
    *,
    end=1.0,
    mode="instantaneous",
    start=None,
    sigma=0.005,
    noise="gaussian",
    drift=None,
):
    time = dict(mode=mode, end_s=end)
    if start is not None:
        time["start_s"] = start
    if drift is not None:
        time["coverage_drift_tolerance_per_site"] = drift
    return dict(
        id=row_id, observable=obs, time=time, value=value, noise=dict(model=noise, sigma=sigma)
    )


COVERAGE = dict(kind="coverage", species="X*", unit="fraction_of_pool_sites", pool="M")
FLUX_B = dict(kind="flux", product="B", unit="per_reference_site_s")
SELECTIVITY = dict(kind="selectivity", product="B", products=["B", "C"], unit="fraction")
TOF = dict(kind="tof", product="B", unit="s^-1", denominator=dict(kind="pool_capacity", pool="M"))


def make_condition(name, feed, temperature, partition="training", *, full=False):
    net = network(feed, temperature)
    coverage, window, products = analytic(net)
    rows = [
        observed("coverage", COVERAGE, coverage(1.0) / 0.8),
        observed("B-flux", FLUX_B, products(coverage(1.0))["B"], noise="log_gaussian", sigma=0.08),
    ]
    if full:
        flow = products(window(0.25, 1.0))
        rows.extend(
            [
                observed("B-mean", FLUX_B, flow["B"], mode="window_mean", start=0.25),
                observed(
                    "selectivity",
                    SELECTIVITY,
                    flow["B"] / sum(flow.values()),
                    mode="window_mean",
                    start=0.25,
                ),
                observed("TOF", TOF, products(coverage(1.0))["B"] / 0.8),
            ]
        )
    return dict(
        id=name, group=name, partition=partition, source=SOURCE, network=net, observations=rows
    )


@pytest.fixture
def problem():
    return deepcopy(
        dict(
            parameters=[
                dict(
                    id="exit_ts",
                    kind="transition_state_shift",
                    targets=["B_exit", "C_exit"],
                    lower_ev=-0.04,
                    upper_ev=0.04,
                    initial_ev=0.003,
                ),
                dict(
                    id="surface_g",
                    kind="species_energy_shift",
                    targets=["X*"],
                    lower_ev=-0.04,
                    upper_ev=0.04,
                    initial_ev=-0.007,
                ),
            ],
            conditions=[
                make_condition("low", 0.4, 300.0),
                make_condition("high", 1.4, 317.0),
                make_condition("withheld", 0.75, 310.0, "holdout", full=True),
            ],
            settings=dict(starts=2, seed=1643, cross_validate=True),
        )
    )


def test_fit_mcp_resume(problem):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)

        def call(task, index):
            return call_mcp_tool(process, "chem_compute_campaign_plan_followups", {"task": task}, index)

        schema = call({"task_family": "microkinetics", "schema": "fit_kinetics"}, 1)
        assert "parameters" in schema["schema"]["properties"]
        handoff = dict(model="fit_kinetics", document=problem, max_forward_solves=1)
        task = dict(task_family="microkinetics", task_id="fit", gate_status="PASS", handoff=handoff)
        paused = call(task, 2)
        assert paused["status"] == "partial"
        handoff.update(checkpoint=paused["required_followups"][0]["checkpoint"], max_forward_solves=2000)
        result = call(task, 3)
        assert result["status"] == "ok" and not result["can_promote_to_success"]
        assert result["required_followups"][0]["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)
        handoff["document"]["conditions"] = []
        assert call(task, 4)["status"] == "BLOCK"
    finally:
        process.kill()
        process.wait()


def test_closed_form_and_fit_across_reversible_conditions(problem):
    exact = evaluate_kinetics(problem, TRUTH, condition_ids=["withheld"])
    assert exact["status"] == "complete", exact
    assert exact["forward_solves"] == 2  # three endpoint quantities share an integration
    row = exact["evaluation"]["conditions"][0]
    for obs in row["observations"]:
        assert obs["predicted"] == pytest.approx(obs["observation"]["value"], rel=1e-8, abs=1e-10)
    for endpoint in row["endpoints"]:
        assert endpoint["pool_totals"]["M"] == pytest.approx(0.8)
        for rate in endpoint["rates"]:
            kt = Boltzmann * rate["temperature_k"] / elementary_charge
            assert rate["forward_s_inv"] / rate["reverse_s_inv"] == pytest.approx(
                math.exp(-rate["reaction_ev"] / kt)
            )
    assert row["observations"][1]["sigma_basis"] == "natural_log"

    fit = fit_kinetics(problem)
    assert fit["status"] == "converged", fit
    assert fit["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)
    assert fit["independent_validation"]["metrics"]["weighted_rmse"] < 1e-6
    assert fit["sensitivity"]["status"] == "full_local_rank"
    assert max(fit["sensitivity"]["difference_relative_column_change"].values()) < 1e-4
    assert fit["scientific_qualification"] == "not_assessed"
    for fold in fit["cross_validation"]:
        assert fold["status"] == "complete"
        assert fold["withheld_group"] not in fold["fitting_groups"]
        assert fold["validation"]["metrics"]["weighted_rmse"] < 1e-6
    assert json.loads(json.dumps(fit, allow_nan=False))["status"] == "converged"
    assert kinetics_inference_schema()["properties"]["version"]["const"].endswith(".v1")


def test_heldout_values_do_not_change_estimate_or_folds(problem):
    first = fit_kinetics(problem)
    for observation in problem["conditions"][-1]["observations"]:
        observation["value"] *= 0.7
    altered = fit_kinetics(problem)
    assert altered["parameter_values_ev"] == first["parameter_values_ev"]
    assert altered["cross_validation"] == first["cross_validation"]
    assert altered["independent_validation"]["metrics"]["weighted_rmse"] > 1


def test_unresolved_steady_predictions_are_excluded_from_scores(problem):
    problem["settings"].update(starts=1, cross_validate=False)
    for entry in problem["conditions"][:2]:
        coverage, _, _ = analytic(entry["network"])
        entry["observations"] = [
            observed(
                "premature",
                COVERAGE,
                coverage(0.02) / 0.8,
                end=0.02,
                start=0.0,
                mode="steady",
                drift=1e-7,
            )
        ]
    fit = fit_kinetics(problem)
    assert fit["status"] == "steady_unresolved", fit
    assert fit["training"]["metrics"] is None
    assert fit["independent_validation"] is None
    assert fit["starts"][0]["steady_failures"][0]["max_residual_s_inv"] > 1e-8
    assert fit["training"]["conditions"][0]["observations"][0]["steady_check"]["times_s"] == [
        0,
        0.01,
        0.02,
    ]


def test_valid_steady_observable_with_declared_tof_count(problem):
    entry = problem["conditions"][1]
    coverage, _, products = analytic(entry["network"])
    declared = dict(
        TOF,
        denominator=dict(
            kind="declared_site_count",
            label="specified active sites",
            sites_per_reference_site=0.15,
        ),
    )
    entry["observations"] = [
        observed(
            "steady-tof",
            declared,
            products(coverage(16.0))["B"] / 0.15,
            end=16.0,
            start=12.0,
            mode="steady",
            drift=1e-7,
        )
    ]
    result = evaluate_kinetics(problem, TRUTH, condition_ids=["high"])
    assert result["status"] == "complete", result
    prediction = result["evaluation"]["conditions"][0]["observations"][0]
    assert prediction["weighted_residual"] == pytest.approx(0, abs=1e-7)
    assert prediction["steady_check"]["uniqueness_assessed"] is False


def test_rank_deficiency_from_duplicate_shift(problem):
    problem["settings"].update(cross_validate=False, bootstrap_replicates=12)
    problem["parameters"].append(dict(problem["parameters"][0], id="duplicate_exit", initial_ev=0))
    result = fit_kinetics(problem)
    assert result["status"] == "converged", result
    fit = result["parameter_values_ev"]
    assert fit["exit_ts"] + fit["duplicate_exit"] == pytest.approx(TRUTH["exit_ts"], abs=1e-8)
    diagnostic = result["sensitivity"]
    assert diagnostic["rank"] == 2
    assert abs(diagnostic["box_width_scaled_null_directions"][0][0]) == pytest.approx(
        2**-0.5, abs=1e-6
    )
    assert diagnostic["status"] == "rank_deficient"
    assert result["nearby_objective_distinct_start_indices"]
    assert result["uncertainty"]["status"] == "unavailable_without_full_local_rank"


def test_seeded_noise_intervals_and_serialized_resume(problem):
    problem["settings"].update(starts=1, cross_validate=False, bootstrap_replicates=12)
    rng = np.random.default_rng(21)
    for entry in problem["conditions"][:2]:
        for row in entry["observations"]:
            noise = rng.normal(0, row["noise"]["sigma"])
            if row["noise"]["model"] == "gaussian":
                row["value"] += noise
            else:
                row["value"] *= math.exp(noise)

    saved = []
    complete = fit_kinetics(problem, on_checkpoint=saved.append)
    assert complete["status"] == "converged", complete
    assert complete["parameter_values_ev"] == pytest.approx(TRUTH, abs=0.01)
    interval = complete["uncertainty"]
    assert interval["status"] == "estimated"
    assert interval["usable"] == 12
    assert all(lo < hi for lo, hi in interval["interval_ev"].values())
    first_five_solves = sum(r["forward_solves"] for r in saved[4]["records"])
    paused = fit_kinetics(problem, max_forward_solves=first_five_solves + 1)
    assert paused["reason"] == "forward_solve_budget_exhausted"
    assert paused["completed_units"] == 5
    checkpoint = json.loads(json.dumps(paused["checkpoint"], sort_keys=True, allow_nan=False))
    resumed = fit_kinetics(problem, checkpoint=checkpoint)
    assert resumed["uncertainty"] == interval
    assert resumed["forward_solves"] == complete["forward_solves"] - first_five_solves
    assert resumed["total_committed_forward_solves"] == complete["total_committed_forward_solves"]
    checkpoint["records"][0]["result"]["chi_squared"] += 1
    bad = fit_kinetics(problem, checkpoint=checkpoint)
    assert bad["status"] == "invalid_input"
    assert "checkpoint" in bad["error"]["message"]


def test_grouped_bootstrap_keeps_condition_replicates_together(problem):
    problem["settings"].update(
        starts=1, cross_validate=False, bootstrap_replicates=4, bootstrap_method="condition_groups"
    )
    repeated = deepcopy(problem["conditions"][0])
    repeated["id"] = "low-repeat"
    problem["conditions"].append(repeated)
    result = fit_kinetics(problem)
    assert result["status"] == "converged"
    assert result["uncertainty"]["status"] == "insufficient_replicates"
    for replica in result["uncertainty"]["replicates"]:
        assert len(replica["sampled_groups"]) == 2
        assert set(replica["sampled_groups"]) <= {"low", "high"}
        assert replica["estimate"]["status"] == "converged"


def test_cancellation_and_fault_injection(problem, monkeypatch):
    problem["settings"].update(cross_validate=False)
    real = forward.open_transient
    calls = 0

    def interrupt_first(document):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyboardInterrupt
        return real(document)

    monkeypatch.setattr(forward, "open_transient", interrupt_first)
    stopped = fit_kinetics(problem)
    assert stopped["reason"] == "interrupted"
    assert stopped["completed_units"] == 0
    assert stopped["forward_solves"] == 1
    assert (
        fit_kinetics(problem, checkpoint=stopped["checkpoint"], cancelled=lambda: True)["reason"]
        == "cancelled"
    )

    def busted_condition(document):
        if document["species"]["A"]["pressure_bar"] == 0.75:
            raise ValueError("injected integration failure")
        return real(document)

    monkeypatch.setattr(forward, "open_transient", busted_condition)
    resumed = fit_kinetics(problem, checkpoint=stopped["checkpoint"])
    assert resumed["status"] == "converged"
    assert resumed["independent_validation"]["status"] == "partial"
    error = resumed["independent_validation"]["conditions"][0]["error"]
    assert error["stage"] == "forward_solver" and error["condition_id"] == "withheld"


def test_fit_recovers_after_failed_start(problem, monkeypatch):
    problem["settings"].update(cross_validate=False)
    real = forward.open_transient

    def fail_at_first_start(document):
        if document["species"]["X*"]["g_ev"] == -0.007:
            raise RuntimeError("injected failure at declared initial parameters")
        return real(document)

    monkeypatch.setattr(forward, "open_transient", fail_at_first_start)
    result = fit_kinetics(problem)
    assert result["status"] == "converged", result
    assert result["starts"][0]["status"] == "prediction_failed"
    assert result["starts"][1]["status"] == "converged"
    assert result["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)


def test_bound_start_and_optimizer_budget(problem):
    problem["settings"].update(starts=1, cross_validate=False, max_nfev_per_start=1)
    problem["parameters"][0]["initial_ev"] = problem["parameters"][0]["lower_ev"]
    short = fit_kinetics(problem)
    assert short["status"] == "optimizer_stopped", short
    assert short["starts"][0]["optimizer"]["code"] == 0
    assert short["independent_validation"] is None
    problem["settings"]["max_nfev_per_start"] = 80
    result = fit_kinetics(problem)
    assert result["status"] == "converged", result
    assert result["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)


@pytest.mark.parametrize(
    "fault, expected",
    [
        ("split", "group_crosses_training_and_holdout"),
        ("duplicate", "identical_physical_conditions"),
        ("barrier", "unphysical_parameter_bounds"),
        ("product", "requires_reservoir_products"),
        ("time", "observation_after_network_horizon"),
        ("denominator", "unknown_tof_denominator_pool"),
    ],
)
def test_input_diagnostics(problem, fault, expected):
    held = problem["conditions"][-1]
    if fault == "split":
        held["group"] = "low"
    elif fault == "duplicate":
        held["network"] = deepcopy(problem["conditions"][0]["network"])
        a = held["network"]["species"]["A"]
        a["activity"] = a.pop("pressure_bar") / a.pop("standard_pressure_bar")
    elif fault == "barrier":
        problem["parameters"][0]["lower_ev"] = -1.0
    elif fault == "product":
        held["observations"][1]["observable"] = dict(FLUX_B, product="X*")
    elif fault == "time":
        held["observations"][0]["time"]["end_s"] = 99.0
    elif fault == "denominator":
        held["observations"][-1]["observable"] = dict(
            TOF, denominator=dict(kind="pool_capacity", pool="other")
        )
    result = fit_kinetics(problem)
    assert result["status"] == "invalid_input"
    assert expected in result["error"]["message"]


def test_selectivity_requires_resolved_production(problem):
    condition = problem["conditions"][-1]
    condition["network"] = network(0.001, 300.0, b=3.0, c=3.0)
    condition["observations"] = [observed("consumed", SELECTIVITY, 0.5)]
    result = evaluate_kinetics(problem, TRUTH, condition_ids=["withheld"])
    assert result["status"] == "partial"
    assert (
        result["evaluation"]["conditions"][0]["error"]["message"]
        == "selectivity_has_net_consumed_product"
    )


def test_applied_potential_and_ph_bind_to_open_che_handoff():
    values = {"ts": 0.012}
    problem = dict(
        parameters=[
            dict(
                id="ts",
                kind="transition_state_shift",
                targets=["tsC"],
                lower_ev=-0.03,
                upper_ev=0.03,
                initial_ev=0,
            )
        ],
        conditions=[],
        settings={"starts": 1},
    )
    for index, voltage in enumerate((-0.02, 0.07)):
        net = redox(voltage, 300.0)
        net["steps"][0]["forward_barrier_ev"] = 0.77
        che = net["che"]
        che.update(
            ph=3.0,
            ph_reference=0.0,
            convention=dict(potential_scale="RHE", potential_reference_scale="RHE"),
        )
        adjusted = deepcopy(net)
        adjusted["steps"][0]["forward_barrier_ev"] += values["ts"]
        adjusted["time_s"] = 0.5
        upstream = open_transient(adjusted)
        problem["conditions"].append(
            dict(
                id=f"U{index}",
                group=f"U{index}",
                partition="holdout" if index else "training",
                network={k: v for k, v in net.items() if k != "che"},
                che=che,
                source=SOURCE,
                observations=[
                    observed(
                        "hydrogen",
                        dict(kind="coverage", species="H*", unit="amount_per_reference_site"),
                        upstream["coverage"]["H*"],
                        end=0.5,
                    )
                ],
            )
        )
    result = fit_kinetics(problem)
    assert result["status"] == "converged", result
    assert result["parameter_values_ev"] == pytest.approx(values, abs=1e-8)
    assert result["independent_validation"]["metrics"]["weighted_rmse"] < 1e-6
    che_evidence = result["input_conditions"][1]["che"]
    assert che_evidence["shifts"]["tsC"]["reaction_shift_ev"] == pytest.approx(0.07)
    assert che_evidence["constant_potential_verified"] is False
    validation_only = dict(problem, conditions=problem["conditions"][1:])
    assert evaluate_kinetics(validation_only, values)["status"] == "complete"
    assert fit_kinetics(validation_only)["status"] == "invalid_input"


@pytest.mark.skipif(
    "coverage_barrier" not in Reaction.model_fields, reason="bridges coverage barriers unavailable"
)
def test_stable_bridges_coverage_barrier_preserves_paired_inference(problem):
    problem["settings"].update(starts=1, cross_validate=False)
    coverage = dict(
        reference_amount_per_site={"X*": 0.19},
        slope_ev_per_amount={"X*": 0.02},
        evidence="synthetic lateral interactions",
    )
    for item in problem["conditions"]:
        net = item["network"]
        net["steps"][1]["coverage_barrier"] = coverage
        shifted = deepcopy(net)
        shifted["time_s"] = 1.0
        shifted["species"]["X*"]["g_ev"] += TRUTH["surface_g"]
        for step in shifted["steps"][1:]:
            step["forward_barrier_ev"] += TRUTH["exit_ts"] - TRUTH["surface_g"]
        expected = open_transient(shifted)
        item["observations"] = [
            observed("coverage", COVERAGE, expected["coverage"]["X*"] / 0.8),
            observed("flux", FLUX_B, expected["reservoir_production_per_site_s"]["B"]),
        ]
    fit = fit_kinetics(problem)
    assert fit["status"] == "converged", fit
    assert fit["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)
    rate = fit["independent_validation"]["conditions"][0]["endpoints"][0]["rates"][1]
    assert rate["instantaneous_forward_s_inv"] / rate[
        "instantaneous_reverse_s_inv"
    ] == pytest.approx(rate["forward_s_inv"] / rate["reverse_s_inv"])
