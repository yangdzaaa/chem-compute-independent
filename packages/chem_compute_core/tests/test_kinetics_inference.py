"""Analytic reversible competition and application-level inverse-kinetics checks."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from tracemalloc import get_traced_memory
from tracemalloc import start as trace_memory
from tracemalloc import stop as stop_tracing

import numpy as np
import pytest
from chem_compute_campaign.kinetic_conditions import Conditions, PotentialResponse
from chem_compute_campaign.kinetics_inference import (
    bind_inference_document,
    evaluate_kinetics,
    fit_kinetics,
    kinetics_inference_schema,
)
from chem_compute_campaign.open_kinetics import Reaction, open_transient
from scipy.constants import Boltzmann, Planck, elementary_charge
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import chi2, norm
from test_kinetic_conditions import redox

from chem_compute_campaign import kinetics_inference_forward as forward

TRUTH = {"exit_ts": -0.013, "surface_g": 0.017}
SOURCE = {"kind": "synthetic", "ref": "analytic reversible competition"}


def test_condition_and_potential_grid_reject_nonfinite_or_reversed_bounds():
    base = dict(
        model="linear_free_energy",
        temperature_k=300.0,
        reference_ref="ref",
        electron="e",
        proton="H",
        convention=dict(potential_scale="SHE", potential_reference_scale="SHE"),
        ph=7.0,
        ph_reference=0.0,
        potential_v=0.2,
        potential_reference_v=0.0,
        transfer_coefficients={"ts": 0.5},
    )
    with pytest.raises(ValueError, match="ordered_bounds"):
        Conditions.model_validate({**base, "potential_range_v": [0.4, 0.1]})
    with pytest.raises(ValueError, match=r"finite_number|finite_condition"):
        Conditions.model_validate({**base, "ph": float("nan")})
    points = [
        dict(potential_v=0.3, surface_ev={"A": 0.0}, transition_ev={"ts": 0.8}, evidence="grid-1"),
        dict(potential_v=0.1, surface_ev={"A": 0.0}, transition_ev={"ts": 0.8}, evidence="grid-2"),
    ]
    with pytest.raises(ValueError, match="strictly_increasing"):
        PotentialResponse.model_validate(
            dict(
                model="linear_grand_free_energy_interpolation",
                potential_v=0.2,
                reference_potential_v=0.1,
                potential_scale="SHE",
                temperature_k=300.0,
                method_profile="synthetic",
                reference_state="1 bar",
                points=points,
            )
        )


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


def analytic(net, values=TRUTH, *, independent_c=False):
    temp = net["steps"][0]["temperature_k"]
    kt = Boltzmann * temp / elementary_charge
    site_count, initial = net["pools"]["M"], net["initial"]["X*"]

    def rate(barrier):
        return Boltzmann * temp / Planck * math.exp(-barrier / kt)

    g, shift = values["surface_g"], values["exit_ts"]
    a_f, a_r = rate(0.77), rate(0.77 - g)
    b_f, b_r = rate(0.78 + shift - g), rate(0.78 + shift)
    c_shift = 0.0 if independent_c else shift
    c_f, c_r = rate(0.80 + c_shift - g), rate(0.80 + c_shift)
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
            return call_mcp_tool(
                process, "chem_compute_campaign_plan_followups", {"task": task}, index
            )

        schema = call({"task_family": "microkinetics", "schema": "fit_kinetics"}, 1)
        assert "observation_correlation" in schema["schema"]["$defs"]["FitCondition"]["properties"]
        problem["conditions"][0]["observation_correlation"] = [[1.0, 0.45], [0.45, 1.0]]
        handoff = dict(model="fit_kinetics", document=problem, max_forward_solves=1)
        task = dict(task_family="microkinetics", task_id="fit", gate_status="PASS", handoff=handoff)
        paused = call(task, 2)
        assert paused["status"] == "partial"
        checkpoint = paused["required_followups"][0]["checkpoint"]
        assert len(checkpoint["active"]["solves"]) == 1
        process.terminate()
        process.communicate(timeout=10)
        process = start_mcp_server("compute")
        initialize_mcp(process)
        handoff.update(checkpoint=json.loads(json.dumps(checkpoint)))
        paused = call(task, 3)
        assert paused["status"] == "partial"
        assert paused["required_followups"][0]["reused_forward_solves"] == 1
        checkpoint = paused["required_followups"][0]["checkpoint"]
        assert len(checkpoint["active"]["solves"]) == 2
        handoff.update(checkpoint=checkpoint, max_forward_solves=2000)
        result = call(task, 4)
        assert result["status"] == "ok" and not result["can_promote_to_success"]
        assert result["required_followups"][0]["parameter_values_ev"] == pytest.approx(
            TRUTH, abs=1e-8
        )
        assert (
            result["required_followups"][0]["forward_solves"] + 2
            == (result["required_followups"][0]["total_committed_forward_solves"])
        )
        problem["conditions"][0]["observation_correlation"] = [[1.0, 0.01], [0.01, 1.0]]
        assert call(task, 5)["status"] == "BLOCK"
        handoff["document"]["conditions"] = []
        assert call(task, 6)["status"] == "BLOCK"
    finally:
        process.kill()
        process.wait()


def test_kinetic_skill_correlated_fit_example_replays_without_reintegration():
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        found = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "server": "chem-compute",
                "tool": tool,
                "detail": "full",
            },
            2,
        )
        assert found["tools"][0]["inputSchema"]["required"] == ["task"]
        schema = call_mcp_tool(
            process,
            tool,
            {
                "task": {"task_family": "microkinetics", "schema": "fit_kinetics"},
            },
            3,
        )
        definitions = schema["schema"]["$defs"]
        assert "observation_correlation" in definitions["FitCondition"]["properties"]
        assert "cross_candidate_correlation" in definitions["DesignPortfolio"]["properties"]
        assert "reuse_unchanged_fit_units" in definitions["Output"]["properties"]
        assert "entropy_reference_temperature_k" in definitions["Parameter"]["properties"]
        assert "joint_profiles" in definitions["Settings"]["properties"]
        arguments = skill_example("chem-reaction-kinetics", tool, case="correlated_adsorption")
        first = call_mcp_tool(process, tool, arguments, 4)
        assert first["status"] == "partial", first
        partial = first["required_followups"][0]
        assert partial["forward_solves"] == 1
        handoff = arguments["task"]["handoff"]
        handoff.update(checkpoint=partial["checkpoint"], max_forward_solves=250)
        completed = call_mcp_tool(process, tool, arguments, 5)
        assert completed["status"] == "ok" and not completed["can_promote_to_success"]
        fit = completed["required_followups"][0]
        assert fit["parameter_values_ev"]["barrier"] == pytest.approx(0.0, abs=1e-8)
        assert fit["sensitivity"]["rank"] == 1
        assert fit["training"]["metrics"]["weighted_rmse"] < 1e-6
        assert fit["independent_validation"] is None
        assert fit["scientific_qualification"] == "not_assessed"
        design = fit["experiment_design"]
        assert set(design["ranking"]) == {"longer", "early-shift"} and not design["holdout_used"]
        assert design["portfolio"]["status"] == "exact"
        assert design["portfolio"]["best"]["candidate_ids"] == ["early-shift", "longer"]
        assert design["candidates"][0]["log_determinant_gain"] > 0
        assert design["candidates"][0]["coordinates"]["observation_time_s"] == [0.25, 1.5]
        thermal_energy = Boltzmann * 300 / elementary_charge
        rate = Boltzmann * 300 / Planck * math.exp(-0.77 / thermal_energy)
        covariance = np.array([[1.0, 0.5], [0.5, 1.0]])

        def information(times, covariance=covariance):
            times = np.asarray(times)
            derivative = -times * rate * np.exp(-2 * times * rate) / (thermal_energy * 0.005)
            return derivative @ np.linalg.solve(covariance, derivative)

        assert design["candidates"][0]["log_determinant_gain"] == pytest.approx(
            math.log1p(information([0.25, 1.5]) / information([0.25, 1.0])), rel=1e-5
        )
        cross = np.array([[0.2, 0], [0, 0]])
        joint = np.block([[covariance, cross], [cross.T, covariance]])
        assert design["portfolio"]["best"]["log_determinant_gain"] == pytest.approx(
            math.log1p(information([0.25, 1.5, 0.45, 1.0], joint) / information([0.25, 1.0])),
            rel=1e-5,
        )
        profile_points = fit["profiles"][0]["points"]
        assert len(profile_points) > 3
        records = fit["checkpoint"]["records"]
        profile_record = next(
            i for i, record in enumerate(records) if record["id"].startswith("profile/")
        )
        profile_budget = sum(record["forward_solves"] for record in records[:profile_record]) + 1
        handoff.pop("checkpoint")
        handoff["max_forward_solves"] = profile_budget
        during_profile = call_mcp_tool(process, tool, arguments, 6)["required_followups"][0]
        assert during_profile["status"] == "paused", during_profile
        assert during_profile["checkpoint"]["active"]["id"].startswith("profile/")
        process.terminate()
        process.communicate(timeout=10)
        process = start_mcp_server("compute")
        initialize_mcp(process)
        handoff.update(
            checkpoint=json.loads(json.dumps(during_profile["checkpoint"])), max_forward_solves=250
        )
        restored = call_mcp_tool(process, tool, arguments, 1)["required_followups"][0]
        assert restored["profiles"] == fit["profiles"]
        assert restored["experiment_design"] == design
        assert (
            restored["forward_solves"] + during_profile["forward_solves"]
            == fit["total_committed_forward_solves"]
        )
        design_start = next(i for i, record in enumerate(records) if record["id"] == "design/0")
        handoff.pop("checkpoint")
        handoff["max_forward_solves"] = (
            sum(record["forward_solves"] for record in records[:design_start]) + 1
        )
        during_design = call_mcp_tool(process, tool, arguments, 5)["required_followups"][0]
        assert during_design["status"] == "paused"
        assert during_design["checkpoint"]["active"]["id"] == "design/0"
        process.terminate()
        process.communicate(timeout=10)
        process = start_mcp_server("compute")
        initialize_mcp(process)
        handoff.update(
            checkpoint=json.loads(json.dumps(during_design["checkpoint"])), max_forward_solves=250
        )
        resumed_design = call_mcp_tool(process, tool, arguments, 1)["required_followups"][0]
        assert resumed_design["experiment_design"] == design
        assert (
            resumed_design["forward_solves"] + during_design["forward_solves"]
            == fit["forward_solves"] + 1
        )
        handoff.update(checkpoint=fit["checkpoint"], max_forward_solves=1)
        handoff["document"]["output"].update(detail="summary", include_checkpoint=False)
        warm = call_mcp_tool(process, tool, arguments, 2)["required_followups"][0]
        assert warm["forward_solves"] == 0 and warm["problem_sha256"] == fit["problem_sha256"]
        assert warm["training"]["metrics"] == fit["training"]["metrics"]
        assert warm["experiment_design"] == design
        assert len(json.dumps(warm)) < len(json.dumps(fit)) / 3
        handoff["checkpoint"]["records"][0]["result"]["chi_squared"] += 1.0
        invalid_checkpoint = call_mcp_tool(process, tool, arguments, 3)
        assert invalid_checkpoint["status"] == "BLOCK"
        assert "checkpoint_mismatch_or_corruption" in str(invalid_checkpoint["caveats"])
        handoff["document"]["conditions"][0]["observation_correlation"] = [[1.0, 1.0], [1.0, 1.0]]
        invalid = call_mcp_tool(process, tool, arguments, 4)
        assert invalid["status"] == "BLOCK"
        assert "observation_correlation_requires_positive_definite_matrix" in str(
            invalid["caveats"]
        )
    finally:
        process.terminate()
        process.communicate(timeout=10)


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
    assert fit["training"]["conditions"][0]["observations"][0]["steady_check"][
        "times_s"
    ] == pytest.approx(np.linspace(0, 0.02, 9))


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
    identified = diagnostic["identifiable_combinations"]
    assert len(identified) == 2
    for direction in identified:
        coefficients = direction["coefficients_per_ev"]
        assert coefficients["exit_ts"] == pytest.approx(coefficients["duplicate_exit"], abs=1e-6)
    assert result["nearby_objective_distinct_start_indices"]
    assert result["uncertainty"]["status"] == "unavailable_without_full_local_rank"


def test_design_exposes_null_direction_and_declared_candidate_budget(problem):
    problem["settings"].update(
        starts=1,
        cross_validate=False,
        experiment_design=dict(
            max_forward_solves_per_candidate=15,
            candidates=[
                dict(id="one-end", training_template="low", observation_times_s={"coverage": 1.0}),
                dict(
                    id="shared-coverage",
                    training_template="low",
                    observation_times_s={"coverage": 0.17},
                ),
                dict(
                    id="two-ends", training_template="low", observation_times_s={"B-flux": 0.17}
                ),
            ],
        ),
    )
    problem["parameters"].append(
        dict(problem["parameters"][0], id="duplicate_exit", initial_ev=0.0)
    )
    fit = fit_kinetics(problem)
    design = fit["experiment_design"]
    assert design["baseline_rank"] == 2
    assert design["status"] == "partial"
    assert set(design["ranking"]) == {"one-end", "shared-coverage"}
    assert design["candidates"][0]["rank_gain"] == 0
    assert design["candidates"][0]["log_determinant_gain"] is None
    assert design["candidates"][0]["forward_cases"] == design["candidates"][1]["forward_cases"]
    assert "candidate_forward_solve_limit_reached" in design["candidates"][2]["reason"]
    problem["settings"]["experiment_design"]["candidates"][0]["training_template"] = "withheld"
    rejected = fit_kinetics(problem)
    assert rejected["status"] == "invalid_input"
    assert rejected["error"]["message"] == "design_requires_training_templates"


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
    assert interval["confidence_status"] == "unknown"
    assert "sparse_bootstrap_tails" in interval["confidence_limitations"]
    assert all(lo < hi for lo, hi in interval["interval_ev"].values())
    first_five_solves = sum(r["forward_solves"] for r in saved[4]["records"])
    paused = fit_kinetics(problem, max_forward_solves=first_five_solves + 1)
    assert paused["reason"] == "forward_solve_budget_exhausted"
    assert paused["completed_units"] == 5
    checkpoint = json.loads(json.dumps(paused["checkpoint"], sort_keys=True, allow_nan=False))
    resumed = fit_kinetics(problem, checkpoint=checkpoint)
    assert resumed["uncertainty"] == interval
    assert resumed["forward_solves"] == complete["forward_solves"] - paused["forward_solves"]
    assert resumed["total_committed_forward_solves"] == complete["total_committed_forward_solves"]
    checkpoint["records"][0]["result"]["chi_squared"] += 1
    bad = fit_kinetics(problem, checkpoint=checkpoint)
    assert bad["status"] == "invalid_input"
    assert "checkpoint" in bad["error"]["message"]


def test_grouped_bootstrap_keeps_condition_replicates_together(problem):
    problem["settings"].update(
        starts=1,
        cross_validate=False,
        bootstrap_replicates=4,
        bootstrap_method="condition_groups",
        bootstrap_starts=2,
        profiles=[dict(parameter="exit_ts", values_ev=[-0.04, 0.04])],
    )
    repeated = deepcopy(problem["conditions"][0])
    repeated["id"] = "low-repeat"
    problem["conditions"].append(repeated)
    result = fit_kinetics(problem)
    assert result["status"] == "converged"
    assert result["uncertainty"]["status"] == "insufficient_replicates"
    assert result["uncertainty"]["failure_fraction"] == 0.0
    assert result["uncertainty"]["profile_comparison"][0]["matching_levels"]
    for replica in result["uncertainty"]["replicates"]:
        assert len(replica["sampled_groups"]) == 2
        assert set(replica["sampled_groups"]) <= {"low", "high"}
        assert replica["estimate"]["status"] == "converged"
        assert len(replica["attempted_start_statuses"]) == 2


def test_group_bootstrap_reports_loss_of_identifiability_on_repeated_draws(problem):
    problem["settings"].update(
        starts=1,
        cross_validate=False,
        bootstrap_replicates=8,
        bootstrap_method="condition_groups",
    )
    problem["conditions"][0]["observations"] = problem["conditions"][0]["observations"][:1]
    problem["conditions"][1]["observations"] = problem["conditions"][1]["observations"][1:2]
    for parameter in problem["parameters"]:
        parameter["initial_ev"] = TRUTH[parameter["id"]]
    fit = fit_kinetics(problem)
    assert fit["status"] == "converged"
    assert fit["sensitivity"]["rank"] == 2
    uncertainty = fit["uncertainty"]
    replicas = uncertainty["replicates"]
    repeated = sum(len(set(row["sampled_groups"])) == 1 for row in replicas)
    assert 0 < repeated < len(replicas)
    assert uncertainty["failure_counts"] == {"rank_deficient": repeated}
    assert uncertainty["failure_fraction"] == repeated / len(replicas)
    assert uncertainty["interval_ev"] is None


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
    holdout = fit["independent_validation"]["conditions"][0]
    forward_receipt = open_transient(dict(holdout["fitted_network"], time_s=1.0))
    assert forward_receipt["reservoir_production_per_site_s"]["B"] == pytest.approx(
        holdout["observations"][1]["predicted"], rel=1e-12
    )


def test_repeated_measurements_reuse_forward_solve_and_scale_uncertainty(problem):
    condition = problem["conditions"][0]
    repeated = deepcopy(condition)
    repeated["id"] = "repeat-low"
    repeated["source"] = dict(SOURCE, ref="independent replicate stack")
    for row in repeated["observations"]:
        row["noise"]["repeats"] = 9
        row["value"] *= 0.9
    for row in condition["observations"]:
        row["value"] *= 0.9
    problem["conditions"].insert(1, repeated)
    result = evaluate_kinetics(problem, TRUTH, condition_ids=["low", "repeat-low"])
    assert result["forward_solves"] == 1
    original, group_mean = result["evaluation"]["conditions"]
    for first, second in zip(original["observations"], group_mean["observations"], strict=True):
        assert second["effective_sigma"] == pytest.approx(first["effective_sigma"] / 3)
        assert second["weighted_residual"] == pytest.approx(first["weighted_residual"] * 3)
        assert second["effective_source"]["ref"] == "independent replicate stack"


def test_flux_drift_rejects_apparent_steady_window(problem):
    item = problem["conditions"][0]
    item["network"]["residual_tolerance_s_inv"] = 10.0
    row = observed("flux", FLUX_B, 0.1, end=0.5, start=0.0, mode="steady", drift=1.0)
    row["time"]["flux_drift_tolerance_per_site_s"] = 1e-7
    item["observations"] = [row]
    result = evaluate_kinetics(problem, TRUTH, condition_ids=["low"])
    prediction = result["evaluation"]["conditions"][0]["observations"][0]
    check = prediction["steady_check"]
    assert check["max_residual_s_inv"] < check["residual_tolerance_s_inv"]
    assert check["max_coverage_drift_per_site"] < check["coverage_drift_tolerance_per_site"]
    assert check["max_product_flux_drift_per_site_s"] > check["flux_drift_tolerance_per_site_s"]
    assert not prediction["valid_for_scoring"]
    assert result["evaluation"]["metrics"] is None


def test_profile_interval_and_boundary_are_distinguished(problem):
    problem["settings"].update(
        starts=1,
        cross_validate=False,
        profiles=[dict(parameter="exit_ts", values_ev=[-0.04, -0.02, -0.014, -0.012, 0.0, 0.04])],
    )
    interior = fit_kinetics(problem)
    assert interior["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)
    region = interior["profiles"][0]["regions_ev"][0]
    assert region["lower"]["kind"] == region["upper"]["kind"] == "threshold_interpolated"
    assert region["lower"]["value_ev"] < TRUTH["exit_ts"] < region["upper"]["value_ev"]
    assert interior["sensitivity"]["step_stable"]
    problem["parameters"][0].update(lower_ev=0.0, initial_ev=0.005)
    problem["settings"]["profiles"][0]["values_ev"] = [0.0, 0.005, 0.04]
    boundary = fit_kinetics(problem)
    assert boundary["status"] == "converged", boundary
    assert boundary["parameter_values_ev"]["exit_ts"] == pytest.approx(0, abs=1e-8)
    assert "exit_ts" in boundary["sensitivity"]["parameters_near_bounds"]
    assert boundary["sensitivity"]["chi_squared_gradient_per_ev"]["exit_ts"] > 0
    report = boundary["profiles"][0]
    assert report["regions_ev"][0]["lower"]["kind"] == "parameter_bound"
    assert report["confidence_interpretation"] == "diagnostic_threshold_only"


def test_profile_refines_both_sides_and_recovers_a_failed_start(problem, monkeypatch):
    from chem_compute_campaign import kinetics_inference

    problem["settings"].update(
        starts=1,
        cross_validate=False,
        profiles=[dict(parameter="exit_ts", values_ev=[-0.04, 0.04], refinement_steps=4)],
    )
    fit_start = kinetics_inference._fit_start
    failed_once = False

    def inject(*args, fixed=None, **kwargs):
        nonlocal failed_once
        if fixed is not None and not failed_once:
            failed_once = True
            return dict(status="prediction_failed", error={"reason": "injected numerical failure"})
        return fit_start(*args, fixed=fixed, **kwargs)

    monkeypatch.setattr(kinetics_inference, "_fit_start", inject)
    outcome = fit_kinetics(problem)
    assert outcome["status"] == "converged", outcome
    profile = outcome["profiles"][0]
    assert len(profile["points"]) == 11
    attempt = profile["points"][0]["attempts"]
    assert [x["status"] for x in attempt] == ["prediction_failed", "converged"]
    region = profile["regions_ev"][0]
    assert region["lower"]["value_ev"] < TRUTH["exit_ts"] < region["upper"]["value_ev"]
    assert region["lower"]["kind"] == region["upper"]["kind"] == "threshold_interpolated"


def test_source_mcp_degenerate_profile_summary_and_warm_details(problem):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    problem["parameters"].append(
        dict(problem["parameters"][0], id="duplicate_exit", initial_ev=0.0)
    )
    problem["settings"].update(
        starts=2,
        cross_validate=False,
        profiles=[
            dict(
                parameter="exit_ts",
                values_ev=[-0.025, 0.0, 0.02],
            )
        ],
    )
    problem["output"] = dict(detail="summary", include_checkpoint=True)
    handoff = dict(model="fit_kinetics", document=problem, max_forward_solves=1500)
    task = dict(
        task_family="microkinetics", task_id="profile-ridge", gate_status="PASS", handoff=handoff
    )
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)

        def invoke(index):
            return call_mcp_tool(
                process, "chem_compute_campaign_plan_followups", {"task": task}, index
            )

        cold = invoke(1)["required_followups"][0]
        assert cold["status"] == "converged", cold
        assert cold["sensitivity"]["status"] == "rank_deficient"
        assert cold["nearby_objective_distinct_start_indices"]
        assert cold["profiles"][0]["confidence_interpretation"] == "diagnostic_threshold_only"
        assert "points" not in cold["profiles"][0] and "conditions" not in cold["training"]
        handoff["checkpoint"] = json.loads(json.dumps(cold.pop("checkpoint")))
        handoff["max_forward_solves"] = 1
        problem["output"] = dict(detail="full")
        warm = invoke(2)["required_followups"][0]
        assert warm["forward_solves"] == 0
        assert warm["problem_sha256"] == cold["problem_sha256"]
        assert warm["parameter_values_ev"] == cold["parameter_values_ev"]
        assert len(json.dumps(cold)) < len(json.dumps(warm)) / 4
        assert len(warm["profiles"][0]["points"]) == 4
        assert all(abs(row["delta_chi_squared"]) < 1e-5 for row in warm["profiles"][0]["points"])
        assert invoke(3)["required_followups"][0] == warm
        problem["conditions"][0]["source"]["ref"] = "different input identity"
        assert invoke(4)["status"] == "BLOCK"
        problem["conditions"][0]["source"]["ref"] = SOURCE["ref"]
        handoff["checkpoint"].pop("active")
        assert invoke(5)["status"] == "BLOCK"
    finally:
        process.kill()
        process.wait()


def test_mixed_che_reference_scales_and_temperature():
    truth = 0.009
    document = dict(
        parameters=[
            dict(
                id="ts",
                kind="transition_state_shift",
                targets=["tsC"],
                lower_ev=-0.03,
                upper_ev=0.03,
                initial_ev=0.0,
            )
        ],
        settings=dict(starts=1, cross_validate=True),
        conditions=[],
    )
    states = [
        (288.0, 0.5, -0.025, "SHE", "RHE"),
        (310.0, 2.0, 0.010, "RHE", "SHE"),
        (330.0, 3.0, 0.045, "RHE", "RHE"),
    ]
    for index, (temperature, ph, voltage, scale, reference_scale) in enumerate(states):
        net = redox(voltage, temperature)
        che = net.pop("che")
        net["steps"][0]["forward_barrier_ev"] = 0.77
        kt = Boltzmann * temperature / elementary_charge
        nernst = kt * math.log(10)
        ph_ref, u_ref = 0.25, -0.01
        u_she = voltage - (nernst * ph if scale == "RHE" else 0)
        ref_she = u_ref - (nernst * ph_ref if reference_scale == "RHE" else 0)
        delta = u_she - ref_she + nernst * (ph - ph_ref)
        che.update(
            ph=ph,
            ph_reference=ph_ref,
            potential_reference_v=u_ref,
            convention=dict(potential_scale=scale, potential_reference_scale=reference_scale),
        )
        prefactor = Boltzmann * temperature / Planck
        kf = prefactor * math.exp(-(0.77 + truth + delta / 2) / kt)
        kr = prefactor * math.exp(-(0.77 + truth - delta / 2) / kt)
        times = (0.08, 0.2, 0.5, 0.9)
        amounts = solve_ivp(
            lambda _, state, kf=kf, kr=kr: kf * (1 - state) - kr * state,
            (0.0, times[-1]),
            [0.0],
            method="DOP853",
            t_eval=times,
            rtol=1e-12,
            atol=1e-14,
        )
        assert amounts.success
        assert amounts.y[0] == pytest.approx(
            [kf / (kf + kr) * -math.expm1(-(kf + kr) * t) for t in times], rel=1e-10
        )
        label = str(index)
        document["conditions"].append(
            dict(
                id=label,
                group=label,
                partition="holdout" if index == 2 else "training",
                network=net,
                che=che,
                source=SOURCE,
                observation_correlation=[
                    [0.6 ** abs(i - j) for j in range(len(times))] for i in range(len(times))
                ],
                observations=[
                    observed(
                        f"H-{time}",
                        dict(kind="coverage", species="H*", unit="amount_per_reference_site"),
                        amount,
                        end=time,
                    )
                    for time, amount in zip(times, amounts.y[0].tolist(), strict=True)
                ],
            )
        )
    result = fit_kinetics(document)
    assert result["status"] == "converged", result
    assert result["parameter_values_ev"]["ts"] == pytest.approx(truth, abs=1e-8)
    assert result["independent_validation"]["metrics"]["weighted_rmse"] < 1e-6
    held = result["independent_validation"]["conditions"][0]
    for endpoint in held["endpoints"]:
        step = endpoint["rates"][0]
        assert step["forward_s_inv"] / step["reverse_s_inv"] == pytest.approx(
            math.exp(-step["reaction_ev"] / (Boltzmann * 330 / elementary_charge))
        )
        assert endpoint["pool_totals"]["M"] == pytest.approx(1.0)
    specification, _ = bind_inference_document(document)
    prepared = forward.prepare(specification)["2"]
    invoked = []

    def solve(key, integrate):
        invoked.append(key)
        return integrate()

    predicted = forward.predict(prepared, specification.parameters, np.array([truth]), solve)
    assert len(invoked) == 1
    assert [row["predicted"] for row in predicted["observations"]] == pytest.approx(
        [row["value"] for row in document["conditions"][2]["observations"]], rel=1e-8
    )
    assert all(
        x["validation"]["metrics"]["weighted_rmse"] < 1e-6 for x in result["cross_validation"]
    )
    alias = deepcopy(document["conditions"][0])
    alias.update(id="alias", group="other", partition="holdout")
    alias["che"]["convention"]["potential_scale"] = "RHE"
    alias["che"]["potential_v"] += (
        Boltzmann * states[0][0] / elementary_charge * math.log(10) * states[0][1]
    )
    document["conditions"].append(alias)
    rejected = fit_kinetics(document)
    assert rejected["status"] == "invalid_input"
    assert "identical_physical_conditions" in rejected["error"]["message"]


def test_potential_grid_resolves_once_and_binds_forward_network(problem):
    item = problem["conditions"][-1]
    net = item["network"]
    transition = {s["ts"]: s["forward_barrier_ev"] for s in net["steps"]}
    item["potential_response"] = dict(
        model="linear_grand_free_energy_interpolation",
        potential_v=0.1,
        reference_potential_v=0.0,
        potential_scale="SHE",
        temperature_k=310.0,
        method_profile="synthetic-TST",
        reference_state="1 bar",
        points=[
            dict(
                potential_v=0.0,
                surface_ev={"*": 0.0, "X*": 0.0},
                transition_ev=transition,
                evidence="zero",
            ),
            dict(
                potential_v=0.2,
                surface_ev={"*": 0.0, "X*": 0.03},
                transition_ev=dict(transition, B_exit=0.79),
                evidence="0.2 V",
            ),
        ],
    )
    zeros = {name: 0.0 for name in TRUTH}
    result = evaluate_kinetics(problem, zeros, condition_ids=["withheld"])
    assert result["status"] == "complete", result
    grid = dict(net, potential_response=item["potential_response"], time_s=1.0)
    expected = open_transient(grid)
    fitted = result["evaluation"]["conditions"][0]
    replay = open_transient(dict(fitted["fitted_network"], time_s=1.0))
    assert fitted["fitted_network"]["species"]["X*"]["g_ev"] == pytest.approx(0.015)
    assert replay["coverage"] == pytest.approx(expected["coverage"], rel=1e-11)
    assert result["input_conditions"][0]["potential_response"]["points"][1]["evidence"] == "0.2 V"
    item["potential_response"]["potential_v"] = 1.0
    rejected = evaluate_kinetics(problem, zeros, condition_ids=["withheld"])
    assert rejected["status"] == "invalid_input"
    assert "potential_outside_sampled_grid" in rejected["error"]["message"]


def test_batch_repeated_conditions_resume_to_identical_fit(problem):
    problem["settings"].update(starts=1, cross_validate=False)
    low = problem["conditions"][0]
    repeats = [dict(deepcopy(low), id=f"replica-{i}") for i in range(10)]
    unreplicated = evaluate_kinetics(problem, TRUTH)
    problem["conditions"].extend(repeats)
    replicated = evaluate_kinetics(problem, TRUTH)
    assert replicated["forward_solves"] == unreplicated["forward_solves"]
    assert replicated["reused_forward_solves"] == len(repeats)
    assert replicated["evaluation"]["metrics"]["n_observations"] == (
        unreplicated["evaluation"]["metrics"]["n_observations"] + 2 * len(repeats)
    )

    cold = fit_kinetics(problem)
    assert cold["status"] == "converged", cold
    checkpoint = None
    solved = 0
    for _ in range(cold["forward_solves"] // 3 + 2):
        resumed = fit_kinetics(problem, max_forward_solves=3, checkpoint=checkpoint)
        solved += resumed["forward_solves"]
        if resumed["status"] != "paused":
            break
        assert resumed["forward_solves"] == 3
        checkpoint = json.loads(json.dumps(resumed["checkpoint"], sort_keys=True))
    assert resumed["status"] == "converged", resumed
    assert solved == cold["forward_solves"] == resumed["total_committed_forward_solves"]
    assert resumed["parameter_values_ev"] == cold["parameter_values_ev"]
    assert resumed["independent_validation"] == cold["independent_validation"]


def test_fit_receipt_preserves_ideal_solution_reservoir_standard_state(problem):
    before = evaluate_kinetics(problem, TRUTH)
    condition = problem["conditions"][-1]
    gas = condition["network"]["species"]["A"]
    activity = gas.pop("pressure_bar") / gas.pop("standard_pressure_bar")
    gas["ideal_solution"] = dict(
        concentration_mol_L=activity * 0.2,
        standard_concentration_mol_L=0.2,
        evidence="synthetic equivalence at the same activity",
    )
    converted = evaluate_kinetics(problem, TRUTH)
    assert converted["status"] == before["status"] == "complete"
    assert converted["problem_sha256"] != before["problem_sha256"]
    observations = converted["evaluation"]["conditions"][-1]["observations"]
    previous = before["evaluation"]["conditions"][-1]["observations"]
    assert [row["predicted"] for row in observations] == pytest.approx(
        [row["predicted"] for row in previous], abs=1e-10
    )
    assert converted["input_conditions"][-1]["reservoirs"]["A"] == {
        "ideal_solution": gas["ideal_solution"]
    }


def test_native_cantera_mapped_fit_and_held_out_validation(problem, tmp_path):
    pytest.importorskip("cantera")
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    args = skill_example("chem-reaction-kinetics", tool, case="cantera-mapped-open")
    mapped = args["task"]["handoff"]["cantera_mapped"]
    results = []
    problem["settings"].update(starts=1, cross_validate=True, holdout_intervals=True)
    for row in problem["conditions"]:
        net = row["network"]
        net["pools"]["M"] = 1.0
        net["initial"]["*"] = 1.0 - net["initial"]["X*"]
        net.update(time_s=1.0, sample_times_s=[0.0, 0.25])
        for product in ("B", "C"):
            data = net["species"][product]
            data.update(pressure_bar=data.pop("activity"), standard_pressure_bar=1.0)

    spec, _ = bind_inference_document(problem)
    prepared = forward.prepare(spec)
    offsets = np.array([TRUTH[p.id] for p in spec.parameters])
    process = start_mcp_server(
        "compute",
        env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                       "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path)},
    )
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        listing = call_mcp_tool(process, "chem_compute_list_tools",
            {"server": "chem-compute", "tool": tool, "detail": "full"}, 2)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        schema = {"task": dict(args["task"], handoff={"cantera_schema": "mapped"})}
        fields = call_mcp_tool(process, tool, schema, 3)["required_followups"][0]["properties"]
        assert "network" in fields and "site_density_ref" in fields
        mapped["selectivity_products"] = ["B", "C"]
        for i, row in enumerate(problem["conditions"], 4):
            mapped["network"] = forward.fitted_network(prepared[row["id"]], spec.parameters, offsets)
            response = call_mcp_tool(process, tool, args, i)
            assert response["status"] == "ok", response
            native = response["required_followups"][0]
            row["source"] = dict(
                kind="synthetic",
                ref=f"Cantera {native['cantera_version']} on the synthetic reversible network",
                sha256=forward.digest(native),
            )
            assert native["comparison"]["max_abs_coverage_difference"] < 5e-8
            assert native["comparison"]["max_abs_reservoir_flux_difference_per_site_s"] < 5e-8
            assert native["comparison"]["max_relative_reverse_rate_difference"] < 2e-9
            init = native["history"][0]["coverage"]
            assert init == pytest.approx(row["network"]["initial"])
            endpoint = native["endpoint"]
            assert sum(endpoint["selectivity"].values()) == pytest.approx(1.0)
            net = mapped["network"]
            kt = Boltzmann * native["temperature_k"] / elementary_charge
            prefactor = Boltzmann * native["temperature_k"] / Planck
            k_forward = [
                prefactor * math.exp(-step["forward_barrier_ev"] / kt) for step in net["steps"]
            ]
            g = net["species"]["X*"]["g_ev"]
            k_reverse = [
                k * math.exp(sign * g / kt)
                for k, sign in zip(k_forward, (1, -1, -1), strict=True)
            ]
            a, b, c = [net["species"][name]["pressure_bar"] for name in ("A", "B", "C")]
            on = a * k_forward[0] + b * k_reverse[1] + c * k_reverse[2]
            off = k_reverse[0] + k_forward[1] + k_forward[2]
            equilibrium = on / (on + off)
            for snapshot in native["history"]:
                expected = equilibrium + (init["X*"] - equilibrium) * math.exp(
                    -(on + off) * snapshot["time_s"]
                )
                assert snapshot["coverage"]["X*"] == pytest.approx(expected, abs=5e-9)
                flux = k_forward[1] * expected - b * k_reverse[1] * (1 - expected)
                assert snapshot["reservoir_production_per_site_s"]["B"] == pytest.approx(
                    flux, abs=5e-9
                )
                assert math.fsum(snapshot["coverage"].values()) == pytest.approx(1.0)
            sens = native["sensitivity"]["coverage_per_ev"]["X*"]
            duration = endpoint["time_s"]
            kd = -(a * k_forward[0] + k_reverse[0]) / kt
            eqd = (-a * k_forward[0] / kt - equilibrium * kd) / (on + off)
            decay = math.exp(-(on + off) * duration)
            analytic_derivative = eqd * (1 - decay) - (
                init["X*"] - equilibrium
            ) * duration * kd * decay
            assert sens == pytest.approx(analytic_derivative, rel=3e-5, abs=1e-6)
            row["observations"] = [
                observed("early", COVERAGE, native["history"][1]["coverage"]["X*"], end=0.25),
                observed("endpoint", COVERAGE, endpoint["coverage"]["X*"]),
                observed("product", FLUX_B, endpoint["reservoir_production_per_site_s"]["B"]),
            ]
            results.append(native)
        mapped["network"]["che"] = {"potential_v": 0.2}
        blocked = call_mcp_tool(process, tool, args, 7)
        assert blocked["status"] == "BLOCK"
        assert "cantera_mapping_does_not_support_electrochemical_conditions" in repr(blocked["caveats"])
        del mapped["network"]["che"]
        mapped["network"]["film_boundary"] = {"A": {
            "initial_activity": 0.1, "exchange_s_inv": 1.0,
            "amount_per_site_per_activity": 1.0, "evidence": "synthetic closed-film boundary"
        }}
        film = call_mcp_tool(process, tool, args, 11)
        assert film["status"] == "BLOCK"
        assert "cantera_mapping_does_not_support_dynamic_inventory" in repr(film["caveats"])
        internal = {"task": dict(args["task"], handoff=mapped["network"])}
        recovered = call_mcp_tool(process, tool, internal, 12)["required_followups"][0]
        assert recovered["film_boundary"]["A"]["initial_activity"] == 0.1
        assert recovered["film_boundary"]["A"]["inventory_balance_error_per_site"] == pytest.approx(
            0.0, abs=1e-10
        )
        del mapped["network"]["film_boundary"]
        assert call_mcp_tool(process, tool, args, 8)["required_followups"][0] == results[-1]
        changed = deepcopy(args)
        scaled = changed["task"]["handoff"]["cantera_mapped"]
        scaled["site_density_mol_cm2"] *= 7
        scaled["network"]["species"]["A"]["pressure_bar"] *= 0.6
        scaled["network"]["species"]["A"]["standard_pressure_bar"] *= 0.6
        scaled.pop("sensitivity")
        rescaled = call_mcp_tool(process, tool, changed, 10)["required_followups"][0]
        assert rescaled["network_sha256"] != results[-1]["network_sha256"]
        assert rescaled["gas_pressure_pa"] != results[-1]["gas_pressure_pa"]
        assert rescaled["endpoint"]["coverage"] == pytest.approx(
            results[-1]["endpoint"]["coverage"], abs=5e-9
        )
        assert rescaled["endpoint"]["reservoir_production_per_site_s"] == pytest.approx(
            results[-1]["endpoint"]["reservoir_production_per_site_s"], abs=5e-9
        )
        batch = skill_example("chem-reaction-kinetics", tool, case="cantera-compare-conditions")
        batch["task"].update(task_id="cantera-compare", gate_status="PASS")
        compare = {"detail": "summary", "conditions": []}
        batch["task"]["handoff"] = {"cantera_compare": compare}
        missing_pressure = deepcopy(mapped)
        missing_pressure["network"]["species"]["A"].pop("pressure_bar")
        missing_pressure["network"]["species"]["A"].pop("standard_pressure_bar")
        missing_pressure["network"]["species"]["A"]["activity"] = 0.75
        compare["conditions"] = [
            dict(id="original", input=mapped),
            dict(id="pressure-scaled", input=scaled),
            dict(id="missing-pressure", input=missing_pressure),
        ]
        comparison_schema = {"task": dict(batch["task"], handoff={"cantera_schema": "compare"})}
        assert "conditions" in call_mcp_tool(process, tool, comparison_schema, 13)[
            "required_followups"
        ][0]["properties"]
        summary = call_mcp_tool(process, tool, batch, 14)["required_followups"][0]
        assert (summary["evaluated"], summary["failed"]) == (2, 1)
        assert "explicit_ideal_gas_pressure" in summary["conditions"][-1]["reason"]
        row = summary["conditions"][0]
        assert "history" not in row and row["endpoint"] == results[-1]["endpoint"]
        assert row["comparison"]["history_max_abs_coverage_difference"] < 5e-8
        assert row["comparison"]["max_abs_log_equilibrium_ratio_difference"] < 1e-10
        assert row["sensitivity"]["selectivity_per_ev"]["B"] == pytest.approx(
            -row["sensitivity"]["selectivity_per_ev"]["C"], abs=1e-9
        )
        assert row["sensitivity"]["steady_control"]["status"] == "steady_window_unresolved"
        compare.update(detail="full", conditions=[dict(id="missing-pressure", input=mapped)])
        fixed = call_mcp_tool(process, tool, batch, 15)["required_followups"][0]
        assert (fixed["evaluated"], fixed["failed"]) == (1, 0)
        assert fixed["conditions"][0]["history"] == results[-1]["history"]
        stationary = deepcopy(args)
        candidate = stationary["task"]["handoff"]["cantera_mapped"]
        candidate["network"].update(time_s=50.0, sample_times_s=[25.0, 50.0])
        candidate["sensitivity"]["transition_state"] = "B_exit"
        stationary_reply = call_mcp_tool(process, tool, stationary, 16)["required_followups"][0]
        control = stationary_reply["sensitivity"]["steady_control"]
        assert control["status"] == "sampled_window_stationary"
        b_control = control["products"]["B"]
        assert b_control["status"] == "evaluated"
        high = candidate["network"]
        temperature = stationary_reply["temperature_k"]
        thermal_ev = Boltzmann * temperature / elementary_charge
        dt = candidate["sensitivity"]["shift_ev"]
        g = high["species"]["X*"]["g_ev"]
        a, b, c = [high["species"][name]["pressure_bar"] for name in "ABC"]

        def steady_rates(shift):
            forward_ads, forward_b, forward_c = (
                Boltzmann * temperature / Planck * math.exp(-(step["forward_barrier_ev"] + delta) / thermal_ev)
                for step, delta in zip(high["steps"], (0, shift, 0), strict=True)
            )
            ratio = math.exp(g / thermal_ev)
            adsorption = a * forward_ads + (b * forward_b + c * forward_c) / ratio
            desorption = forward_ads * ratio + forward_b + forward_c
            x = adsorption / (adsorption + desorption)
            b_flux = forward_b * (x - b * (1 - x) / ratio)
            c_flux = forward_c * (x - c * (1 - x) / ratio)
            return b_flux, b_flux / (b_flux + c_flux)

        low, high = steady_rates(-dt), steady_rates(dt)
        assert [b_control["rate_control"], b_control["selectivity_control"]] == pytest.approx(
            [
                -thermal_ev * math.log(upper / lower) / (2 * dt)
                for lower, upper in zip(low, high, strict=True)
            ],
            abs=2e-6,
        )
        fit = {"task": dict(args["task"], handoff=dict(
            model="fit_kinetics", document=problem, max_forward_solves=4000,
        ))}
        response = call_mcp_tool(process, tool, fit, 9)
        assert response["status"] == "ok", response
        result = response["required_followups"][0]
        assert result["parameter_values_ev"] == pytest.approx(TRUTH, abs=2e-8)
        assert result["independent_validation"]["status"] == "complete"
        assert result["independent_validation"]["metrics"]["weighted_rmse"] < 2e-5
        assert any(
            row["source"].get("sha256") == problem["conditions"][-1]["source"]["sha256"]
            for row in result["input_conditions"]
        )
        assert result["scientific_qualification"] == "not_assessed"
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_mixed_coverage_and_flux_share_trajectory_and_resume(problem):
    problem["settings"].update(starts=1, cross_validate=False)
    row = problem["conditions"][0]
    coverage, window, products = analytic(row["network"])
    row["observations"] = [
        *(
            observed(f"early-{i}", COVERAGE, coverage(t) / 0.8, end=t)
            for i, t in enumerate((0.08, 0.12, 0.2, 0.45, 0.8))
        ),
        observed("early-flux", FLUX_B, products(coverage(0.2))["B"], end=0.2),
        observed("late-flux", FLUX_B, products(window(0.45, 1))["B"],
                 mode="window_mean", start=0.45),
    ]
    spec, _ = bind_inference_document(problem)
    prepared = forward.prepare(spec)[row["id"]]
    read = np.array(list(TRUTH.values()))

    def execute(with_endpoints):
        calls = []

        def integrate(key, operation):
            calls.append(key)
            return operation()

        return forward.predict(
            prepared, spec.parameters, read, integrate, with_endpoints=with_endpoints
        ), len(calls)

    sequential, before = execute(True)
    shared, after = execute(False)
    assert (before, after) == (6, 3)
    for observation, reference, fixture in zip(
        shared["observations"], sequential["observations"], row["observations"], strict=True
    ):
        assert observation["predicted"] == pytest.approx(reference["predicted"], abs=2e-9)
        assert observation["predicted"] == pytest.approx(fixture["value"], abs=2e-9)
        assert observation["flux_resolution"] == reference["flux_resolution"]
    partial = fit_kinetics(problem, max_forward_solves=1)
    assert partial["status"] == "paused" and partial["forward_solves"] == 1
    recovered = fit_kinetics(problem, checkpoint=json.loads(json.dumps(partial["checkpoint"])))
    cold = fit_kinetics(problem)
    assert recovered["status"] == cold["status"] == "converged"
    assert recovered["forward_solves"] + partial["forward_solves"] == cold["forward_solves"]
    assert recovered["parameter_values_ev"] == cold["parameter_values_ev"]
    assert recovered["independent_validation"] == cold["independent_validation"]


def test_failed_integration_in_active_unit_preserves_progress_with_single_solve_budget():
    from chem_compute_campaign.kinetics_inference import _Budget, _FitUnits, _Paused

    calls = []
    rejection_key, success_key = "1" * 64, "2" * 64

    def evaluate(budget):
        def rejection():
            calls.append("reject")
            raise ValueError("negative_instantaneous_barrier")

        def success():
            calls.append("solve")
            return {"coverage": {"*": 1.0}}

        with pytest.raises(ValueError, match="negative_instantaneous_barrier"):
            budget.solve(rejection_key, rejection)
        return budget.solve(success_key, success)

    first = _Budget(1, None)
    units = _FitUnits("problem", "training", {}, first, None, None)
    with pytest.raises(_Paused, match="forward_solve_budget_exhausted"):
        units.run("condition-diagnostics", evaluate, first)
    checkpoint = json.loads(json.dumps(units.checkpoint()))
    assert checkpoint["active"]["failed_solves"] == {
        rejection_key: "negative_instantaneous_barrier"
    }
    second = _Budget(1, None)
    restored = _FitUnits("problem", "training", {}, second, checkpoint, None)
    result = restored.run("condition-diagnostics", evaluate, second)
    assert result == {"coverage": {"*": 1.0}}
    assert calls == ["reject", "solve"]
    assert second.reused == 1 and restored.records[0]["forward_solves"] == 2
    checkpoint["active"]["failed_solves"][rejection_key] = "tampered diagnostic"
    with pytest.raises(ValueError, match="checkpoint_mismatch_or_corruption"):
        _FitUnits("problem", "training", {}, _Budget(1, None), checkpoint, None)


def test_holdout_intervals_match_independent_least_squares(problem):
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    for i, condition in enumerate(problem["conditions"][:2]):
        condition["observations"][0]["value"] += (-1) ** i * 0.001

    def analytic_weighted_residual(values):
        named = dict(zip(TRUTH, values, strict=True))
        residuals = []
        for condition in problem["conditions"][:2]:
            coverage, _, products = analytic(condition["network"], named)
            amount = coverage(1.0)
            actual = [amount / 0.8, math.log(products(amount)["B"])]
            for row, value in zip(condition["observations"], actual, strict=True):
                observed_value = (
                    math.log(row["value"])
                    if row["noise"]["model"] == "log_gaussian"
                    else row["value"]
                )
                residuals.append((value - observed_value) / row["noise"]["sigma"])
        return residuals

    oracle = least_squares(analytic_weighted_residual, [0, 0], jac="3-point")
    expected_covariance = np.linalg.inv(oracle.jac.T @ oracle.jac)
    result = fit_kinetics(problem)
    assert result["status"] == "converged", result
    assert list(result["parameter_values_ev"].values()) == pytest.approx(oracle.x, abs=1e-8)
    local = result["local_parameter_uncertainty"]
    assert local["status"] == "available"
    assert local["residual_degrees_of_freedom"] == 2
    assert np.array(local["covariance_ev2"]) == pytest.approx(expected_covariance, rel=2e-5)
    sigma = np.sqrt(np.diag(expected_covariance))
    assert np.array(local["correlation"]) == pytest.approx(
        expected_covariance / np.outer(sigma, sigma), rel=2e-5
    )
    intervals = result["holdout_intervals"]
    assert intervals["status"] == "estimated", intervals
    row = intervals["conditions"]["withheld"]["observations"]["B-flux"]
    receipt = result["independent_validation"]["conditions"][0]["observations"][1]
    center = math.log(receipt["predicted"])
    gradient = np.asarray(row["gradient_in_error_space_per_ev"])
    sample_deviation = math.sqrt(gradient @ expected_covariance @ gradient + 0.08**2)
    expected = np.exp(center + np.array([-1, 1]) * norm.ppf(0.975) * sample_deviation)
    assert row["future_observation_interval"] == pytest.approx(expected, rel=2e-6)
    assert (
        expected[0]
        < row["mean_response_interval"][0]
        < row["mean_response_interval"][1]
        < expected[1]
    )
    problem["conditions"][-1]["observations"][1]["value"] *= 10
    shifted = fit_kinetics(problem)
    assert shifted["holdout_intervals"] == intervals
    assert result["holdout_interval_check"]["eligible"] == 5
    assert (
        shifted["holdout_interval_check"]["covered"]
        == result["holdout_interval_check"]["covered"] - 1
    )
    assert shifted["holdout_interval_check"]["status"] == "descriptive_only"


def test_correlated_gls_matches_independent_closed_form_scipy_fit(problem):
    problem["settings"].update(
        starts=1, cross_validate=False, holdout_intervals=True, difference_step_ev=1e-6
    )
    for index, condition in enumerate(problem["conditions"][:2]):
        correlation = (0.8, -0.55)[index]
        condition["observation_correlation"] = [[1.0, correlation], [correlation, 1.0]]
        condition["observations"][0]["value"] += (0.008, -0.011)[index]
        condition["observations"][1]["value"] *= (1.15, 1.05)[index]
    holdout = problem["conditions"][-1]
    count = len(holdout["observations"])
    holdout["observation_correlation"] = np.full((count, count), 0.15).tolist()
    for i in range(count):
        holdout["observation_correlation"][i][i] = 1.0
    holdout["observations"][1]["value"] *= 0.9

    def residual(values):
        offsets = dict(zip(TRUTH, values, strict=True))
        errors = []
        for condition in problem["conditions"][:2]:
            coverage, _, products = analytic(condition["network"], offsets)
            amount = coverage(1.0)
            first, second = condition["observations"]
            standardized = [
                (amount / 0.8 - first["value"]) / first["noise"]["sigma"],
                math.log(products(amount)["B"] / second["value"]) / second["noise"]["sigma"],
            ]
            factor = np.linalg.cholesky(condition["observation_correlation"])
            errors.extend(np.linalg.solve(factor, standardized))
        return errors

    def oracle_jacobian(values):
        step = 1e-7
        return np.column_stack(
            [
                (np.asarray(residual(values + delta)) - np.asarray(residual(values - delta)))
                / (2 * step)
                for delta in np.eye(len(TRUTH)) * step
            ]
        )

    expected = least_squares(
        residual, np.zeros(len(TRUTH)), jac=oracle_jacobian, ftol=1e-12, xtol=1e-12, gtol=1e-12
    )
    fit = fit_kinetics(problem)
    assert fit["status"] == "converged", fit
    assert list(fit["parameter_values_ev"].values()) == pytest.approx(expected.x.tolist(), abs=2e-8)
    assert fit["training"]["metrics"]["chi_squared"] == pytest.approx(
        np.linalg.norm(expected.fun) ** 2, rel=2e-7
    )
    covariance = np.linalg.inv(expected.jac.T @ expected.jac)
    assert np.asarray(fit["local_parameter_uncertainty"]["covariance_ev2"]) == pytest.approx(
        covariance, rel=3e-5
    )
    validation = fit["independent_validation"]["conditions"][0]
    standardized = np.asarray([row["weighted_residual"] for row in validation["observations"]])
    assert validation["metrics"]["chi_squared"] == pytest.approx(
        standardized @ np.linalg.solve(holdout["observation_correlation"], standardized)
    )
    assert fit["holdout_intervals"]["status"] == "estimated"
    intervals = fit["holdout_intervals"]["conditions"]["withheld"]["observations"]
    gradients = np.asarray(
        [
            np.asarray(intervals[row["id"]]["gradient_in_error_space_per_ev"])
            / row["effective_sigma"]
            for row in validation["observations"]
        ]
    )
    joint_covariance = (
        np.asarray(holdout["observation_correlation"]) + gradients @ covariance @ gradients.T
    )
    joint = fit["holdout_interval_check"]["joint_condition_checks"]["withheld"]
    assert joint["mahalanobis_squared"] == pytest.approx(
        standardized @ np.linalg.solve(joint_covariance, standardized), rel=3e-5
    )
    assert joint["nominal_threshold"] == pytest.approx(chi2.ppf(0.95, len(standardized)))
    assert joint["within_nominal_region"]

    independent = deepcopy(problem)
    for condition in independent["conditions"]:
        del condition["observation_correlation"]
    alternate = fit_kinetics(independent)
    assert (
        max(
            abs(alternate["parameter_values_ev"][p] - value)
            for p, value in fit["parameter_values_ev"].items()
        )
        > 1e-4
    )


@pytest.mark.parametrize(
    "bad",
    [
        [[1, 1], [1, 1]],
        [[1, 0.25], [0.5, 1]],
        [[0.99, 0.25], [0.25, 1]],
        [[1, 0], [0, 1], [0, 0]],
    ],
)
def test_invalid_observation_correlation_fails_before_integrating(problem, monkeypatch, bad):
    problem["conditions"][0]["observation_correlation"] = bad
    monkeypatch.setattr(forward, "open_transient", lambda _: pytest.fail("unexpected integration"))
    result = fit_kinetics(problem)
    assert result["status"] == "invalid_input"
    assert "observation_correlation" in result["error"]["message"]


def test_correlated_holdout_can_fail_joint_check_inside_marginal_intervals(problem):
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    for condition in problem["conditions"][:2]:
        for row in condition["observations"]:
            row["noise"]["sigma"] *= 0.05
    holdout = problem["conditions"][-1]
    holdout["observation_correlation"] = [[1.0, 0.98], [0.98, 1.0]]
    holdout["observations"] = holdout["observations"][:2]
    coverage, flux = holdout["observations"]
    coverage["value"] += coverage["noise"]["sigma"]
    flux["value"] *= math.exp(-flux["noise"]["sigma"])
    fit = fit_kinetics(problem)
    assert fit["status"] == "converged", fit
    assert fit["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)
    validation = fit["holdout_interval_check"]
    assert validation["covered"] == validation["eligible"] == 2
    assert validation["observed_coverage"] == 1.0
    block = validation["joint_condition_checks"]["withheld"]
    assert block["status"] == "estimated"
    assert block["mahalanobis_squared"] > block["nominal_threshold"]
    assert block["within_nominal_region"] is False


def test_repeated_parameter_draws_separate_simulation_noise():
    from chem_compute_campaign.kinetics_inference_replay import _lattice_uncertainty

    def run(fraction, error, seed):
        return dict(
            independent_sample_streams=True,
            events_by_replica={str(seed): 100},
            selectivity=dict(
                products=[dict(reservoir="P", fraction=fraction, standard_error=error)]
            ),
        )

    groups = [[run(0.2, 0.1, 7), run(0.4, 0.2, 8)], [run(0.7, 0.1, 9)]]
    report = _lattice_uncertainty(groups)
    assert report["distinct_completed_parameter_samples"] == 2
    assert report["conditional_simulation_estimates"] == 3
    assert report["stream_status"] == "disjoint_seeds"
    variance = report["products"]["P"]
    assert variance["variance_across_parameter_sample_estimates"] == pytest.approx(0.08)
    assert variance["mean_conditional_replica_estimator_variance"] == pytest.approx(0.01125)
    assert variance["estimated_parameter_variance_after_mc_correction"] == pytest.approx(0.06875)

    groups[1][0]["events_by_replica"] = {"7": 100}
    report = _lattice_uncertainty(groups)
    assert report["stream_status"] == "shared_or_missing_seeds"
    assert report["conditional_simulation_estimates"] == 2
    assert report["products"]["P"]["estimated_parameter_variance_after_mc_correction"] is None


@pytest.mark.parametrize("method", ["condition_groups", "parametric"])
def test_sample_replay_selectivity_and_extrapolation_through_source_mcp(problem, method):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    truth = dict(TRUTH, exit_ts=0.02)
    problem["parameters"][0]["targets"] = ["B_exit"]
    for item in problem["conditions"]:
        net = item["network"]
        for product in ("B", "C"):
            net["species"][product]["activity"] = 0.03
        if item["partition"] == "holdout":
            net["species"]["A"]["pressure_bar"] = 1.8
        coverage, _, products = analytic(net, truth, independent_c=True)
        amount, flux = coverage(1), products(coverage(1))
        item["observations"] = [
            observed("coverage", COVERAGE, amount / 0.8, sigma=0.015),
            observed("B-flux", FLUX_B, flux["B"], sigma=0.02),
            observed("selectivity", SELECTIVITY, flux["B"] / sum(flux.values()), sigma=0.02),
        ]
        item["observation_correlation"] = [[1.0, 0.3, 0.0], [0.3, 1.0, 0.4], [0.0, 0.4, 1.0]]
        if method == "condition_groups" and item["partition"] == "training":
            item["observations"][-1]["value"] += -0.012 if item["id"] == "low" else 0.012
    rules = []
    for ts in ("ads", "B_exit", "C_exit"):
        before, after = ("*", "X*") if ts == "ads" else ("X*", "*")
        rules.append(
            dict(
                id=ts,
                roles=[dict(site_type="A", before=before, after=after)],
                rate=dict(
                    mode="open_network",
                    ts=ts,
                    factor_per_assignment=1.0,
                    mapping_source="independent single-site events",
                ),
            )
        )
    problem["settings"].update(
        starts=1,
        cross_validate=False,
        holdout_intervals=True,
        bootstrap_replicates=8,
        bootstrap_method=method,
        sample_replay=dict(
            condition_ids=["withheld"],
            max_samples=6,
            max_holdout_weighted_rmse=2.0,
            lattice=dict(
                condition_id="withheld",
                site_type_pools={"A": "M"},
                event_budget=20000,
                selectivity=dict(
                    products={"B": 1.0, "C": 1.0}, basis="net_production", source="synthetic"
                ),
                document=dict(
                    lattice=dict(
                        mode="periodic",
                        source="synthetic independent sites",
                        shape=[24],
                        periodic=[True],
                        basis=[dict(id="a", site_type="A", initial="*")],
                        bonds=[],
                    ),
                    site_types={"A": ["*", "X*"]},
                    rules=rules,
                    seeds=[1, 3, 5],
                    equilibration_s=3.0,
                    end_time_s=20.0,
                ),
            ),
        ),
    )
    replay_config = problem["settings"]["sample_replay"]
    if method == "condition_groups":
        replay_config["condition_ids"].append("high")
        replay_config["lattice"] = [
            dict(replay_config["lattice"], condition_id=key, independent_sample_streams=True)
            for key in replay_config["condition_ids"]
        ]
        problem["output"] = dict(include_checkpoint=True)
    handoff = dict(model="fit_kinetics", document=problem, max_forward_solves=2500)
    tool = "chem_compute_campaign_plan_followups"
    task = dict(
        task_id="replay-bootstrap", task_family="microkinetics", gate_status="PASS", handoff=handoff
    )
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        schemas = call_mcp_tool(
            process, tool, {"task": {"task_family": "microkinetics", "schema": "fit_kinetics"}}, 1
        )
        assert "sample_replay" in schemas["schema"]["$defs"]["Settings"]["properties"]
        result = call_mcp_tool(process, tool, {"task": task}, 2)
        assert result["status"] == "ok", result
        fit = result["required_followups"][0]
        report = fit["sample_replay"]
        assert report["status"] == "sampled", report
        replay = report["conditions"]["withheld"]
        assert replay["extrapolation"]["outside"]["activity/A"]["value"] == 1.8
        assert replay["lattice_extrapolation"]["outside"]["observation_end_s"]["value"] == 20.0
        assert replay["forward_product_rankings"]["selectivity"]["reversal_observed"]
        assert replay["lattice_product_ranking"] is not None
        completed = next(row for row in replay["samples"] if row["lattice"]["status"] == "complete")
        lattice = completed["lattice"]
        assert lattice["rate_context"]["upstream_network_sha256"] == completed["forward"]["network_sha256"]
        assert lattice["rate_context"]["reservoir_boundary"] == "fixed_activity"
        assert all(rate["forward_s_inv"] >= 0 for rate in lattice["effective_rates"])
        components = replay["lattice_uncertainty"]
        assert components["distinct_completed_parameter_samples"] <= replay["sample_count"]
        assert components["products"]["B"]["mean_conditional_replica_estimator_variance"] > 0
        if method == "condition_groups":
            assert set(report["conditions"]) == {"withheld", "high"}
            assert components["independent_sample_streams"]
            for condition in report["conditions"].values():
                complete = [
                    row["lattice"]
                    for row in condition["samples"]
                    if row.get("lattice", {}).get("status") == "complete"
                    and row["lattice"]["selectivity"].get("status") == "defined"
                ]
                seed_lists = [set(row["events_by_replica"]) for row in complete]
                assert sum(map(len, seed_lists)) == len(set().union(*seed_lists))
                assert condition["lattice_uncertainty"]["conditional_simulation_estimates"] == len(
                    complete
                )
            assert (
                components["products"]["B"]["estimated_parameter_variance_after_mc_correction"] >= 0
            )
            assert report["conditions"]["high"]["lattice_uncertainty"] is not None
            revised_handoff = deepcopy(handoff)
            revised_handoff["checkpoint"] = fit["checkpoint"]
            revised_document = revised_handoff["document"]
            revised_document["output"].update(
                include_checkpoint=False, reuse_unchanged_fit_units=True
            )
            revised_document["conditions"][2]["observations"][0]["value"] += 1e-4
            revised_fit = call_mcp_tool(
                process, tool, {"task": dict(task, handoff=revised_handoff)}, 3
            )["required_followups"][0]
            assert revised_fit["independent_validation"] != fit["independent_validation"]
            assert revised_fit["sample_replay"] == report
            assert revised_fit["reused_revision_units"] > 10
            assert revised_fit["forward_solves"] == 1
            strict = deepcopy(revised_handoff)
            strict_config = strict["document"]["settings"]["sample_replay"]
            strict_config["require_training_marginal_support"] = True
            guarded_fit = call_mcp_tool(process, tool, {"task": dict(task, handoff=strict)}, 6)[
                "required_followups"
            ][0]
            assert guarded_fit["forward_solves"] == 1
            guarded = guarded_fit["sample_replay"]
            assert guarded["conditions"]["withheld"]["sample_count"] == 0
            assert all(
                row["lattice"]["status"] == "withheld_outside_or_unassessed_training_support"
                for row in guarded["conditions"]["high"]["samples"]
            )
            assert guarded["conditions"]["high"]["sample_count"] > 0
            compact = deepcopy(strict)
            compact["document"]["output"]["detail"] = "summary"
            summary = call_mcp_tool(process, tool, {"task": dict(task, handoff=compact)}, 8)[
                "required_followups"
            ][0]["sample_replay"]
            assert "samples" not in summary["conditions"]["withheld"]
            assert summary["conditions"]["withheld"]["status"] == (
                "withheld_outside_or_unassessed_training_support"
            )
            strict_config["lattice"][1]["document"].update(equilibration_s=0, end_time_s=1)
            recovered = call_mcp_tool(process, tool, {"task": dict(task, handoff=strict)}, 7)[
                "required_followups"
            ][0]["sample_replay"]
            high_samples = recovered["conditions"]["high"]["samples"]
            assert high_samples and all(
                row["lattice"]["status"] == "complete" for row in high_samples
            )
            assert all(row["lattice"]["production_window_s"] == [0.0, 1.0] for row in high_samples)
            assert recovered["conditions"]["withheld"]["sample_count"] == 0
        assert replay["observables"]["selectivity"]["n_samples"] == replay["sample_count"]
        propagated = []
        for sample in replay["samples"]:
            sample_forward = sample["forward"]
            rates = open_transient(dict(sample_forward["network"], time_s=1.0))
            assert sum(rates["coverage"].values()) == pytest.approx(0.8)
            for row in rates["rates"]:
                kt = Boltzmann * row["temperature_k"] / elementary_charge
                assert row["forward_s_inv"] / row["reverse_s_inv"] == pytest.approx(
                    math.exp(-row["reaction_ev"] / kt)
                )
            prediction = sample_forward["observations"][-1]
            assert prediction["unit"] == "fraction"
            assert prediction["time"]["end_s"] == 1.0
            open_flux = rates["reservoir_production_per_site_s"]
            assert prediction["predicted"] == pytest.approx(
                open_flux["B"] / (open_flux["B"] + open_flux["C"])
            )
            propagated.append(prediction["predicted"])
            assert sample["lattice"]["status"] == "complete"
            assert sample["lattice"]["selectivity"]["status"] == "defined"
            assert sample["lattice"]["scientific_qualification"] == "not_evaluated"
            assert len(sample["lattice"]["replica_selectivity"]) == 3
            assert sample["lattice"]["normalization"]["rate_unit"] == "s^-1 per matching assignment"
            assert all(
                check["status"] == "consistent_activity_fold"
                for check in sample["lattice"]["rate_ratio_checks"]
            )
        assert replay["observables"]["selectivity"]["empirical_quantiles"] == pytest.approx(
            np.quantile(propagated, [0.025, 0.975])
        )
        assert (
            fit["holdout_intervals"]["conditions"]["withheld"]["observations"]["selectivity"][
                "status"
            ]
            == "estimated"
        )
        if method == "parametric":
            from chem_compute_campaign.kinetics_inference_inputs import ReplayLattice
            from chem_compute_campaign.kinetics_inference_replay import lattice_sample

            first = replay["samples"][0]
            partial_handoff = deepcopy(handoff)
            partial_lattice = partial_handoff["document"]["settings"]["sample_replay"]["lattice"]
            partial_lattice["event_budget"] = 1
            partial_fit = call_mcp_tool(
                process, tool, {"task": dict(task, handoff=partial_handoff)}, 3
            )
            partial_report = partial_fit["required_followups"][0]["sample_replay"]
            partial_sample = partial_report["conditions"]["withheld"]["samples"][0]
            assert partial_sample["bootstrap_index"] == first["bootstrap_index"]
            partial = partial_sample["lattice"]
            assert partial["status"] == "partial"
            resume_handoff = partial["resume_handoff"]
            resume_handoff["options"]["event_budget"] = 20000
            process.terminate()
            process.communicate(timeout=10)
            process = start_mcp_server("compute")
            initialize_mcp(process)
            damaged = deepcopy(resume_handoff)
            damaged["checkpoint"]["payload_sha256"] = "0" * 64
            blocked = call_mcp_tool(process, tool, {"task": dict(task, handoff=damaged)}, 4)
            assert blocked["status"] == "BLOCK"
            assert "checkpoint" in repr(blocked["caveats"]).lower()
            assert set(partial["events_by_replica"].values()) == {1}
            resumed = call_mcp_tool(process, tool, {"task": dict(task, handoff=resume_handoff)}, 5)
            assert resumed["status"] == "ok", resumed
            production = resumed["required_followups"][0]["windows"]["production"]
            assert production["selectivity"] == first["lattice"]["selectivity"]
            assert {
                str(row["seed"]): row["events_total"]
                for row in resumed["required_followups"][0]["replicas"]
            } == first["lattice"]["events_by_replica"]
            mapping = ReplayLattice.model_validate(partial_lattice)
            rejected = lattice_sample(
                mapping.model_copy(update={"site_type_pools": {"A": "different-pool"}}),
                first["forward"],
                first["bootstrap_index"],
            )
            assert rejected["status"] == "lattice_mapping_or_rate_rejected"
            assert "pool" in rejected["reason"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_che_joint_fit_of_flux_coverage_selectivity_with_traceable_scales(problem):
    truth = dict(TRUTH)
    dimensions = [
        (289.0, 1.1, -0.10, "SHE"),
        (315.0, 4.0, 0.02, "RHE"),
        (328.0, 2.0, -0.035, "RHE"),
    ]
    for item, (temperature, ph, voltage, scale) in zip(
        problem["conditions"], dimensions, strict=True
    ):
        net = network(1.0, temperature, b=0.005, c=0.01)
        species = net["species"]
        electron = dict(species.pop("A"), formula="", charge=-1, activity=1.0)
        del electron["pressure_bar"], electron["standard_pressure_bar"]
        for name in ("X*", "B", "C"):
            species[name]["formula"] = "H"
        species["e"] = electron
        species["H+"] = dict(electron, formula="H", charge=1)
        net["steps"][0]["reactants"] = {"*": 1, "e": 1, "H+": 1}
        kt = Boltzmann * temperature / elementary_charge
        nernst = kt * math.log(10)
        delta = voltage + nernst * ph if scale == "SHE" else voltage
        item["network"] = net
        item["che"] = dict(
            temperature_k=temperature,
            potential_v=voltage,
            potential_reference_v=0.0,
            ph=ph,
            ph_reference=0.0,
            convention=dict(potential_scale=scale, potential_reference_scale="SHE"),
            electron="e",
            proton="H+",
            transfer_coefficients={"ads": 0.5},
            model="linear_free_energy",
            reference_ref="synthetic CHE",
        )
        g, shift = truth["surface_g"], truth["exit_ts"]
        b, c = (species[key]["activity"] for key in ("B", "C"))
        activation = np.array([0.77 + delta / 2, 0.78 + shift - g, 0.80 + shift - g])
        reverse = activation - np.array([delta + g, -g, -g])
        k, r = (
            Boltzmann * temperature / Planck * np.exp(-energies / kt)
            for energies in (activation, reverse)
        )
        onto, off = k[0] + r[1] * b + r[2] * c, r[0] + k[1] + k[2]
        ends = [0.3, 1.0]
        initial = net["initial"]["X*"]
        reference = solve_ivp(
            lambda _, x, a=onto, d=off: a * (0.8 - x) - d * x,
            (0, 1),
            [initial],
            method="DOP853",
            t_eval=ends,
            rtol=1e-12,
            atol=1e-14,
        )
        assert reference.success
        first, late = map(float, reference.y[0])
        fb, fc = (
            float(k[1] * late - r[1] * b * (0.8 - late)),
            float(k[2] * late - r[2] * c * (0.8 - late)),
        )
        item["observations"] = [
            dict(
                observed("coverage", COVERAGE, first / 0.8 * 100, end=0.3, sigma=0.5),
                conversion=dict(unit="%", units_per_model_unit=100, source="percent convention"),
            ),
            dict(
                observed("flux", FLUX_B, fb * 1e3, sigma=5.0),
                conversion=dict(
                    unit="10^-3 per_reference_site_s",
                    units_per_model_unit=1e3,
                    source="synthetic reporting scale",
                ),
            ),
            observed("selectivity", SELECTIVITY, fb / (fb + fc), sigma=0.01),
        ]
        item["observation_correlation"] = [[1, 0.2, 0.1], [0.2, 1, 0.3], [0.1, 0.3, 1]]
    problem["settings"].update(
        starts=2,
        cross_validate=True,
        holdout_intervals=True,
        experiment_design=dict(
            temperature_k=dict(lower=285, upper=340),
            ph=dict(lower=1, upper=4),
            potential_v=dict(lower=-0.1, upper=0.08),
            observation_time_s=dict(lower=0.1, upper=2),
            candidates=[
                dict(
                    id="valid",
                    training_template="low",
                    temperature_k=333,
                    potential_v=-0.03,
                    ph=1.5,
                    observation_times_s={"coverage": 0.15},
                ),
                dict(id="too-hot", training_template="low", temperature_k=350),
            ],
        ),
    )
    fit = fit_kinetics(problem)
    assert fit["status"] == "converged", fit
    assert fit["parameter_values_ev"] == pytest.approx(truth, abs=1e-8)
    design = fit["experiment_design"]
    assert design["status"] == "partial" and design["ranking"] == ["valid"]
    assert design["candidates"][0]["coordinates"] == dict(
        temperature_k=333.0, potential_v=-0.03, ph=1.5, observation_time_s=[0.15, 1.0, 1.0]
    )
    assert design["candidates"][0]["log_determinant_gain"] > 0
    assert design["candidates"][1]["reason"] == "candidate_outside_declared_range:temperature_k"
    assert all(fold["influence"]["status"] == "evaluated" for fold in fit["cross_validation"])
    held = fit["independent_validation"]["conditions"][0]
    assert held["metrics"]["weighted_rmse"] < 1e-6
    assert [row["sigma_basis"] for row in held["observations"]] == [
        "%",
        "10^-3 per_reference_site_s",
        "fraction",
    ]
    assert (
        fit["holdout_intervals"]["conditions"]["withheld"]["observations"]["coverage"]["unit"]
        == "%"
    )
    for endpoint in held["endpoints"]:
        assert endpoint["pool_totals"]["M"] == pytest.approx(0.8)
        for row in endpoint["rates"]:
            assert row["forward_s_inv"] / row["reverse_s_inv"] == pytest.approx(
                math.exp(-row["reaction_ev"] / (Boltzmann * 328 / elementary_charge))
            )


def test_forward_cache_is_invalidated_only_for_the_changed_condition(problem):
    from chem_compute_campaign.kinetics_inference import _Budget

    ids = ["low", "high", "withheld"]
    budget = _Budget(30, None)
    offsets = np.array(list(TRUTH.values()))

    def predict_conditions():
        spec, digest = bind_inference_document(problem)
        prepared = forward.prepare(spec)
        return {
            name: forward.predict(prepared[name], spec.parameters, offsets, budget.solve)
            for name in ids
        }, digest

    original, original_digest = predict_conditions()
    assert budget.used == 4
    problem["conditions"][1]["network"]["species"]["A"]["pressure_bar"] = 1.6
    revised, revised_digest = predict_conditions()
    assert budget.used == 5 and budget.reused == 3
    assert original_digest != revised_digest
    assert revised["low"] == original["low"] and revised["withheld"] == original["withheld"]
    assert revised["high"] != original["high"]


def test_film_fit_uses_only_changed_physics_and_restarts_from_checkpoint(problem):
    offset = 0.012
    temp = 300.0
    kt = Boltzmann * temp / elementary_charge
    kf = Boltzmann * temp / Planck * math.exp(-(0.77 + offset) / kt)
    problem["parameters"] = [
        dict(
            id="ads",
            kind="transition_state_shift",
            targets=["ads"],
            lower_ev=-0.04,
            upper_ev=0.04,
            initial_ev=0.0,
        )
    ]
    problem["settings"] = dict(starts=1, cross_validate=True, holdout_intervals=True)
    for i, row in enumerate(problem["conditions"]):
        film = dict(
            initial_activity=0.2,
            exchange_s_inv=0.7,
            amount_per_site_per_activity=0.9 + 0.3 * i,
            evidence="synthetic layer",
        )
        net = network(1.0, temp)
        net["steps"] = net["steps"][:1]
        net["film_boundary"] = {"A": film}
        capacity = film["amount_per_site_per_activity"]

        def rhs(_time, state, capacity=capacity):
            x, liquid = state
            flux = kf * (liquid / capacity * (0.8 - x) - x)
            return flux, 0.7 * (capacity - liquid) - flux

        times = [0.2, 0.8]
        exact = solve_ivp(
            rhs,
            (0, 0.8),
            [0.19, 0.2 * capacity],
            method="Radau",
            t_eval=times,
            atol=1e-14,
            rtol=1e-12,
        )
        row["network"] = net
        row["observations"] = [
            observed(f"coverage/{j}", COVERAGE, value / 0.8, end=time)
            for j, (time, value) in enumerate(zip(times, exact.y[0], strict=True))
        ]
        row["observation_correlation"] = [[1.0, 0.6], [0.6, 1.0]]

    problem["output"] = dict(include_checkpoint=True, forward_cache_entries=64)
    paused = fit_kinetics(problem, max_forward_solves=2)
    assert paused["status"] == "paused"
    checkpoint = json.loads(json.dumps(paused["checkpoint"]))
    fit = fit_kinetics(problem, checkpoint=checkpoint)
    cold = fit_kinetics(problem)
    assert fit["status"] == cold["status"] == "converged"
    assert fit["parameter_values_ev"]["ads"] == pytest.approx(offset, abs=1e-8)
    assert fit["checkpoint"] == cold["checkpoint"]
    assert fit["reused_forward_solves"] >= 2
    assert fit["holdout_intervals"]["status"] == "estimated"

    problem["output"]["reuse_unchanged_fit_units"] = True
    problem["conditions"][-1]["network"]["film_boundary"]["A"]["exchange_s_inv"] = 0.75
    revised = fit_kinetics(problem, checkpoint=fit["checkpoint"])
    assert revised["parameter_values_ev"] == fit["parameter_values_ev"]
    assert revised["independent_validation"] != fit["independent_validation"]


def test_steady_film_observation_requires_separate_activity_drift_tolerance(problem):
    row = problem["conditions"][0]
    row["network"]["film_boundary"] = {
        "A": dict(
            initial_activity=0.0,
            exchange_s_inv=0.001,
            amount_per_site_per_activity=100.0,
            evidence="slow synthetic layer",
        )
    }
    row["observations"][0]["time"] = dict(
        mode="steady",
        start_s=0.2,
        end_s=1.0,
        coverage_drift_tolerance_per_site=1e-5,
    )
    rejected = fit_kinetics(problem)
    assert rejected["status"] == "invalid_input"
    assert "film_activity_drift_tolerance_required" in repr(rejected["error"])
    row["observations"][0]["time"]["film_activity_drift_tolerance"] = 1e-5
    spec, _ = bind_inference_document(problem)
    prepared = forward.prepare(spec)[row["id"]]
    predicted = forward.predict(
        prepared,
        spec.parameters,
        np.asarray(list(TRUTH.values())),
        lambda _key, compute: compute(),
    )
    check = predicted["observations"][0]["steady_check"]
    assert check["status"] == "unresolved"
    assert check["max_film_activity_drift"] > check["film_activity_drift_tolerance"]


def test_dynamic_replay_extrapolation_tracks_initials_and_interaction_coefficients(problem):
    from chem_compute_campaign.kinetics_inference_replay import condition_coordinates, extrapolation

    for row in problem["conditions"]:
        row["network"]["lateral_interactions"] = dict(
            model="quadratic_mean_field",
            interactions_ev_per_amount={"X*": {"X*": 0.02}},
            evidence="synthetic same pair free energy",
        )
        row["network"]["steps"][0]["coverage_barrier"] = dict(
            reference_amount_per_site={"X*": 0.1},
            slope_ev_per_amount={"X*": 0.03},
            evidence="synthetic shared saddle correction",
        )
    held = problem["conditions"][-1]["network"]
    held["initial"].update({"*": 0.5, "X*": 0.3})
    held["lateral_interactions"]["interactions_ev_per_amount"]["X*"]["X*"] = 0.04
    held["steps"][0]["coverage_barrier"]["slope_ev_per_amount"]["X*"] = 0.06
    spec, _ = bind_inference_document(problem)
    prepared = forward.prepare(spec)
    training = [prepared["low"], prepared["high"]]
    report = extrapolation(prepared["withheld"], training)
    assert report["status"] == "outside_marginal_training_range"
    assert report["outside"]["lateral/X*/X*"] == dict(value=0.04, training_range=[0.02, 0.02])
    assert report["outside"]["initial/X*"]["value"] == 0.3
    assert report["outside"]["coverage_barrier/ads/slope_ev_per_amount/X*"]["value"] == 0.06
    assert condition_coordinates(prepared["withheld"])["activity/A"] == 0.75
    assert report["joint_support_assessed"] is False


def test_memo_only_refit_reuses_error_independent_solves_and_recomputes_changed_rates(problem):
    problem["settings"].update(starts=1, cross_validate=False)
    problem["output"] = dict(detail="full", include_checkpoint=True, forward_cache_entries=64)
    for parameter in problem["parameters"]:
        parameter["initial_ev"] = TRUTH[parameter["id"]]
    first = fit_kinetics(problem)
    assert first["status"] == "converged", first
    assert first["checkpoint"]["forward_cache"]
    checkpoint = json.loads(json.dumps(first["checkpoint"]))
    problem["conditions"][0]["observations"][0]["noise"]["sigma"] *= 1.4
    assert fit_kinetics(problem, checkpoint=checkpoint)["status"] == "invalid_input"
    revised = fit_kinetics(problem)
    problem["output"]["reuse_forward_cache_only"] = True
    with ThreadPoolExecutor(max_workers=2) as executor:
        warm, twin = executor.map(lambda _: fit_kinetics(problem, checkpoint=checkpoint), range(2))
    assert warm == twin
    assert (
        warm["status"] == "converged"
        and warm["parameter_values_ev"] == revised["parameter_values_ev"]
    )
    assert warm["training"]["metrics"] == revised["training"]["metrics"]
    assert warm["forward_solves"] < revised["forward_solves"]
    revised_checkpoint = warm["checkpoint"]
    exact = fit_kinetics(problem, checkpoint=revised_checkpoint)
    assert exact["forward_solves"] == 0
    problem["conditions"][-1]["network"]["steps"][1]["forward_barrier_ev"] += 0.02
    changed = fit_kinetics(problem, checkpoint=revised_checkpoint)
    assert changed["status"] == "converged", changed
    assert changed["forward_solves"] == 2
    assert changed["independent_validation"]["metrics"] != warm["independent_validation"]["metrics"]
    assert changed["training"]["metrics"] == warm["training"]["metrics"]


def test_large_repeated_condition_receipt_cold_warm_and_single_edit(problem):
    problem["settings"].update(starts=1, cross_validate=False)
    problem["output"] = dict(include_checkpoint=True, forward_cache_entries=64)
    for param in problem["parameters"]:
        param["initial_ev"] = TRUTH[param["id"]]
    minimal = fit_kinetics(problem)
    for index in range(200):
        template = problem["conditions"][index % 2]
        problem["conditions"].append(dict(deepcopy(template), id=f"repeat-{index}"))
    cold = fit_kinetics(problem)
    assert cold["training"]["metrics"]["n_observations"] == 404
    assert cold["forward_solves"] == minimal["forward_solves"]
    assert cold["reused_forward_solves"] > minimal["reused_forward_solves"]
    source = json.loads(json.dumps(cold["checkpoint"]))
    problem["output"].update(detail="summary", include_checkpoint=False)
    warm = fit_kinetics(problem, checkpoint=source, max_forward_solves=1)
    assert warm["forward_solves"] == 0
    assert warm["training"]["metrics"] == cold["training"]["metrics"]
    assert len(json.dumps(warm).encode()) < len(json.dumps(cold).encode()) / 20
    problem["output"]["reuse_forward_cache_only"] = True
    problem["conditions"][2]["network"]["steps"][1]["forward_barrier_ev"] += 0.01
    changed = fit_kinetics(problem, checkpoint=source)
    assert changed["forward_solves"] == 2
    assert changed["training"] == warm["training"]
    assert changed["independent_validation"]["metrics"] != warm["independent_validation"]["metrics"]


def test_revision_preserves_training_and_unaffected_holdout_units(problem):
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    problem["conditions"].append(make_condition("other-holdout", 1.1, 303.0, "holdout"))
    problem["output"] = dict(include_checkpoint=True, forward_cache_entries=64)
    initial = fit_kinetics(problem)
    problem["conditions"][2]["observations"][0]["value"] *= 1.1
    problem["output"]["reuse_unchanged_fit_units"] = True
    checkpoint = json.loads(json.dumps(initial["checkpoint"]))
    revised = fit_kinetics(problem, checkpoint=checkpoint)
    cold = fit_kinetics(problem)
    assert revised["status"] == "converged", revised
    assert revised["forward_solves"] == 0
    assert revised["reused_revision_units"] >= 5
    for field in ("parameter_values_ev", "training", "independent_validation", "holdout_intervals"):
        assert revised[field] == cold[field]
    promoted = problem["conditions"][2]
    promoted["partition"] = "training"
    rejected = fit_kinetics(problem, checkpoint=checkpoint)
    assert rejected["status"] == "invalid_input"
    assert "previous_holdout" in rejected["error"]["message"]
    promoted["partition"] = "holdout"
    problem["conditions"].remove(promoted)
    without_holdout = fit_kinetics(problem, checkpoint=revised["checkpoint"])
    assert without_holdout["status"] == "converged"
    promoted["partition"] = "training"
    problem["conditions"].append(promoted)
    rejected = fit_kinetics(problem, checkpoint=without_holdout["checkpoint"])
    assert rejected["status"] == "invalid_input"
    assert "previous_holdout" in rejected["error"]["message"]
    promoted["partition"] = "holdout"
    problem["conditions"][0]["observations"][0]["value"] += 0.02
    refit = fit_kinetics(problem, checkpoint=checkpoint)
    assert refit["status"] == "converged"
    assert refit["reused_revision_units"] == 0
    assert refit["reused_forward_solves"] > 0
    assert refit["parameter_values_ev"] != initial["parameter_values_ev"]


def test_source_mcp_revised_holdout_preserves_pending_units_on_restart(problem):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    problem["conditions"].append(make_condition("other-holdout", 1.1, 303.0, "holdout"))
    problem["output"] = dict(include_checkpoint=True, forward_cache_entries=64)
    handoff = dict(model="fit_kinetics", document=problem, max_forward_solves=250)
    arguments = dict(
        task=dict(
            task_family="microkinetics", task_id="revision", gate_status="PASS", handoff=handoff
        )
    )
    tool = "chem_compute_campaign_plan_followups"
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        initial = call_mcp_tool(process, tool, arguments, 1)["required_followups"][0]
        assert initial["status"] == "converged", initial
        problem["conditions"][2]["network"]["steps"][1]["forward_barrier_ev"] += 0.01
        problem["output"]["reuse_unchanged_fit_units"] = True
        handoff.update(checkpoint=initial["checkpoint"], max_forward_solves=1)
        response = call_mcp_tool(process, tool, arguments, 2)
        assert response["status"] == "partial", response
        paused = response["required_followups"][0]
        checkpoint = paused["checkpoint"]
        assert checkpoint["active"]["id"] == "holdout/withheld"
        assert "holdout/other-holdout" in {row["id"] for row in checkpoint["pending_reuse"]}
        process.terminate()
        process.communicate(timeout=10)
        process = start_mcp_server("compute")
        initialize_mcp(process)
        handoff.update(checkpoint=deepcopy(checkpoint), max_forward_solves=250)
        handoff["checkpoint"]["pending_reuse"].pop()
        assert call_mcp_tool(process, tool, arguments, 3)["status"] == "BLOCK"
        handoff["checkpoint"] = checkpoint
        resumed = call_mcp_tool(process, tool, arguments, 4)["required_followups"][0]
        assert resumed["status"] == "converged", resumed
        assert resumed["reused_revision_units"] >= 2
        assert resumed["checkpoint"]["pending_reuse"] == []
        handoff["checkpoint"] = initial["checkpoint"]
        one_call = call_mcp_tool(process, tool, arguments, 5)["required_followups"][0]
        assert resumed["forward_solves"] + paused["forward_solves"] == one_call["forward_solves"]
        assert resumed["checkpoint"] == one_call["checkpoint"]
    finally:
        process.kill()
        process.wait()


def test_correlated_portfolio_matches_independent_exhaustive_choice():
    from itertools import combinations

    from chem_compute_campaign.kinetics_inference_design import design_portfolio
    from chem_compute_campaign.kinetics_inference_inputs import DesignPortfolio

    baseline = np.diag([1.0, 0.08])
    gradients = np.array([[9.0, 0.0], [8.0, 0.0], [0.0, 4.0]])
    covariance = np.array([[1.0, 0.95, 0.0], [0.95, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rows = [
        dict(
            id=str(i),
            status="evaluated",
            sensitivity=[row.tolist()],
            standardized_sensitivity=[row.tolist()],
            correlation=[[1]],
            cost=1.0,
        )
        for i, row in enumerate(gradients)
    ]
    config = DesignPortfolio(
        cost_budget=2, max_conditions=2, cross_candidate_correlation=covariance.tolist()
    )
    result = design_portfolio(config, rows, baseline, 1e-9)
    scores = {}
    for subset in combinations(range(3), 2):
        matrix = gradients[list(subset)]
        scores[subset] = np.linalg.slogdet(
            baseline.T @ baseline
            + matrix.T @ np.linalg.solve(covariance[np.ix_(subset, subset)], matrix)
        )[1]
    winner = max(scores, key=scores.get)
    assert result["best"]["candidate_ids"] == list(map(str, winner)) == ["0", "2"]
    assert result["best"]["log_determinant_gain"] == pytest.approx(
        scores[winner] - np.linalg.slogdet(baseline.T @ baseline)[1]
    )
    assert (
        design_portfolio(config.model_copy(update={"max_combinations": 1}), rows, baseline, 1e-9)[
            "status"
        ]
        == "search_truncated"
    )
    for row, cost in zip(rows, (0.1, 0.2, 0.2), strict=True):
        row["cost"] = cost
    decimal_budget = config.model_copy(update={"cost_budget": 0.3})
    assert design_portfolio(decimal_budget, rows, baseline, 1e-9)["best"]["candidate_ids"] == [
        "0",
        "2",
    ]
    with pytest.raises(ValueError, match="positive_definite"):
        singular = config.model_copy(
            update={"cross_candidate_correlation": np.ones((3, 3)).tolist()}
        )
        design_portfolio(singular, rows, baseline, 1e-9)
    rows[2]["status"] = "candidate_unresolved"
    assert (
        design_portfolio(config, rows, baseline, 1e-9)["status"]
        == "unresolved_correlated_candidate"
    )
    independent = config.model_copy(update={"cross_candidate_correlation": None})
    partial = design_portfolio(independent, rows, baseline, 1e-9)
    assert partial["status"] == "partial" and partial["unavailable_candidates"] == ["2"]


def test_temperature_model_identifies_entropic_term_and_single_temperature_degeneracy():
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_campaign_plan_followups"
    arguments = skill_example("chem-reaction-kinetics", tool, case="correlated_adsorption")
    handoff = arguments["task"]["handoff"]
    problem = handoff["document"]
    template = problem["conditions"][0]
    problem["conditions"] = []
    problem["parameters"].append(
        dict(
            problem["parameters"][0],
            id="entropic",
            entropy_reference_temperature_k=300.0,
        )
    )
    expected = [0.012, -0.018]
    problem["settings"] = dict(
        starts=1,
        compare_constant_barrier=True,
        holdout_intervals=True,
        bootstrap_replicates=4,
        bootstrap_method="condition_groups",
        joint_profiles=[
            dict(parameters=["barrier", "entropic"], points_ev=[expected, [0.03, 0.02]])
        ],
    )
    for temperature in (275, 300, 325, 350):
        item = deepcopy(template)
        item.update(
            id=str(temperature),
            group=str(temperature),
            partition="holdout" if temperature == 350 else "training",
        )
        for record in [*item["network"]["species"].values(), *item["network"]["steps"]]:
            record["temperature_k"] = temperature
        energy = 0.77 + expected[0] + expected[1] * temperature / 300
        rate = (
            Boltzmann
            * temperature
            / Planck
            * math.exp(-energy * elementary_charge / (Boltzmann * temperature))
        )
        for row, scaled_time in zip(item["observations"], (0.2, 0.7), strict=True):
            row["time"]["end_s"] = scaled_time / rate
            row["value"] = -math.expm1(-2 * scaled_time) / 2
            row["noise"]["sigma"] = 0.001
        item["network"]["time_s"] = item["observations"][-1]["time"]["end_s"]
        problem["conditions"].append(item)
    handoff["max_forward_solves"] = 1000
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        fit = call_mcp_tool(process, tool, arguments, 1)["required_followups"][0]
        assert fit["status"] == "converged", fit
        records = fit["checkpoint"]["records"]
        grid_index = next(
            i for i, row in enumerate(records) if row["id"].startswith("joint_profile/")
        )
        handoff["max_forward_solves"] = (
            sum(row["forward_solves"] for row in records[:grid_index]) + 1
        )
        response = call_mcp_tool(process, tool, arguments, 2)
        assert response["status"] == "partial", response
        paused = response["required_followups"][0]
        assert paused["checkpoint"]["active"]["id"].startswith("joint_profile/")
        process.terminate()
        process.communicate(timeout=10)
        process = start_mcp_server("compute")
        initialize_mcp(process)
        handoff.update(checkpoint=paused["checkpoint"], max_forward_solves=1000)
        resumed = call_mcp_tool(process, tool, arguments, 3)["required_followups"][0]
        assert resumed["status"] == "converged", resumed
        assert resumed["checkpoint"] == fit["checkpoint"]
        assert paused["forward_solves"] + resumed["forward_solves"] == fit["forward_solves"]
    finally:
        process.kill()
        process.wait()
    assert list(fit["parameter_values_ev"].values()) == pytest.approx(expected, abs=2e-8)
    thermal = fit["temperature_models"]
    assert thermal["status"] == "identified_locally"
    assert thermal["entropy_terms"]["entropic"]["entropy_j_mol_k"] == pytest.approx(
        5.78912, rel=1e-4
    )
    assert thermal["constant_holdout_metrics"]["weighted_rmse"] > 1.0
    assert fit["holdout_intervals"]["status"] == "estimated"
    points = fit["joint_profiles"][0]["points"]
    assert [row["within_threshold"] for row in points] == [True, False]
    comparison = fit["uncertainty"]["joint_profile_comparison"][0]
    assert comparison["matching_levels"] and comparison["sampled_points_inside_threshold"] == 1
    assert comparison["bootstrap_intervals_ev"] == {"barrier": None, "entropic": None}
    assert len(fit["uncertainty"]["replicates"]) == 4
    problem["conditions"] = problem["conditions"][1::2]
    problem["settings"]["bootstrap_replicates"] = 0
    unresolved = fit_kinetics(problem)
    assert unresolved["sensitivity"]["rank"] == 1
    assert unresolved["temperature_models"]["status"] == "entropy_evidence_unresolved"
    assert unresolved["holdout_intervals"]["status"] == "rank_deficient_or_unavailable"


def test_correlated_bias_and_negative_domain_evidence_are_reported(problem):
    problem["settings"].update(starts=1, cross_validate=True)
    for index, (feed, temperature) in enumerate([(0.55, 295.0), (1.1, 323.0)]):
        problem["conditions"].append(make_condition(f"extra{index}", feed, temperature, "holdout"))
    for condition in problem["conditions"][2:]:
        count = len(condition["observations"])
        near_singular = np.full((count, count), 1.0 - 1e-10)
        np.fill_diagonal(near_singular, 1.0)
        condition["observation_correlation"] = near_singular.tolist()
        condition["observations"][1]["value"] *= 1.8
    fit = fit_kinetics(problem)
    assert fit["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-8)
    assert len(fit["cross_validation"]) == 2
    assert all(row["influence"]["status"] == "evaluated" for row in fit["cross_validation"])
    bias = [
        row
        for row in fit["systematic_bias"]["observations"]
        if row["status"] == "consistent_signed_bias"
    ]
    assert len(bias) == 1 and bias[0]["source"] == "independent_holdout"
    for row in fit["independent_validation"]["conditions"]:
        assert row["error_correlation"]["status"] == "near_singular"
        assert row["error_correlation"]["whitened_order"][:2] == ["coverage", "B-flux"]
        flux = row["observations"][1]
        assert flux["residual_in_reported_unit"] == pytest.approx(
            flux["predicted"] - flux["observation"]["value"]
        )
        assert flux["residual_in_error_space"] == pytest.approx(-math.log(1.8))
        assert abs(flux["whitened_residual"]) > 1000


def test_holdout_resume_reuses_completed_condition_interval_blocks(problem):
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    problem["conditions"].append(make_condition("new-holdout", 1.2, 323.0, "holdout"))
    checkpoints = []
    direct = fit_kinetics(problem, on_checkpoint=checkpoints.append)
    assert direct["status"] == "converged" and direct["holdout_intervals"]["status"] == "estimated"
    completed = next(
        checkpoint
        for checkpoint in checkpoints
        if checkpoint["records"][-1]["id"] == "holdout_intervals/0"
    )
    solved = sum(record["forward_solves"] for record in completed["records"])
    paused = fit_kinetics(problem, max_forward_solves=solved + 1)
    assert paused["status"] == "paused"
    assert paused["checkpoint"]["records"] == completed["records"]
    assert paused["checkpoint"]["active"]["id"] == "holdout_intervals/1"
    assert len(paused["checkpoint"]["active"]["solves"]) == 1
    resumed = fit_kinetics(problem, checkpoint=json.loads(json.dumps(paused["checkpoint"])))
    assert resumed["forward_solves"] + paused["forward_solves"] == direct["forward_solves"]
    assert resumed["holdout_intervals"] == direct["holdout_intervals"]
    assert resumed["holdout_interval_check"] == direct["holdout_interval_check"]


def test_profile_lower_objective_withholds_local_prediction_intervals(problem, monkeypatch):
    from chem_compute_campaign import kinetics_inference

    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    # Inject a profile result that is materially better than the selected fit.
    monkeypatch.setattr(
        kinetics_inference,
        "_profiles",
        lambda *args: [{"parameter": "exit_ts", "status": "lower_objective_found"}],
    )
    result = fit_kinetics(problem)
    assert result["status"] == "profile_found_lower_objective"
    assert result["sensitivity"]["rank"] == 2
    assert result["local_parameter_uncertainty"]["status"] == "profile_found_lower_objective"
    assert result["holdout_intervals"]["status"] == "profile_found_lower_objective"
    assert result["holdout_interval_check"] is None


def test_correlated_scoring_marginalizes_rejected_steady_rows(problem):
    first = problem["conditions"][0]
    first["observation_correlation"] = [[1.0, 0.9], [0.9, 1.0]]
    first["observations"][0]["time"] = dict(
        mode="steady",
        start_s=0.0,
        end_s=1.0,
        coverage_drift_tolerance_per_site=1e-12,
    )
    first["observations"][1]["value"] *= 1.05
    result = evaluate_kinetics(problem, TRUTH, condition_ids=["low"])
    assert result["status"] == "partial"
    condition = result["evaluation"]["conditions"][0]
    first, second = condition["observations"]
    assert not first["valid_for_scoring"]
    assert "whitened_residual" not in first
    assert second["whitened_residual"] == pytest.approx(second["weighted_residual"])
    assert condition["metrics"]["chi_squared"] == pytest.approx(second["weighted_residual"] ** 2)


def test_exactly_determined_fit_suppresses_local_intervals(problem):
    problem["conditions"].pop(1)
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    result = fit_kinetics(problem)
    assert result["status"] == "converged", result
    assert result["sensitivity"]["rank"] == 2
    reason = "insufficient_residual_degrees_of_freedom"
    assert result["local_parameter_uncertainty"]["status"] == reason
    assert result["holdout_intervals"]["status"] == reason


def test_concurrent_resume_preserves_checkpoint_and_rejects_changed_physics(problem):
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    partial = fit_kinetics(problem, max_forward_solves=7)
    checkpoint = partial["checkpoint"]
    original = deepcopy(checkpoint)
    with ThreadPoolExecutor(max_workers=2) as executor:
        runs = list(executor.map(lambda _: fit_kinetics(problem, checkpoint=checkpoint), range(2)))
    assert runs[0] == runs[1] and runs[0]["status"] == "converged"
    assert checkpoint == original
    _, initial_hash = bind_inference_document(problem)
    problem["output"] = {"detail": "summary"}
    assert bind_inference_document(problem)[1] == initial_hash
    assert fit_kinetics(problem, checkpoint=checkpoint)["status"] == "converged"
    feed = problem["conditions"][0]["network"]["species"]["A"]
    baseline_pressure = feed["pressure_bar"]
    feed["pressure_bar"] = baseline_pressure + 0.01
    assert bind_inference_document(problem)[1] != initial_hash
    assert fit_kinetics(problem, checkpoint=checkpoint)["status"] == "invalid_input"
    feed["pressure_bar"] = baseline_pressure
    assert bind_inference_document(problem)[1] == initial_hash
    checkpoint["active"]["solves"].pop(next(iter(checkpoint["active"]["solves"])))
    corrupted = fit_kinetics(problem, checkpoint=checkpoint)
    assert corrupted["status"] == "invalid_input"
    assert "checkpoint_mismatch_or_corruption" in corrupted["error"]["message"]


def test_checkpoint_digest_streams_canonical_json_with_less_peak_memory():
    payload = {
        "records": [{"temperature_k": [float(i) / 10 for i in range(300)]} for _ in range(100)]
    }

    def measure(stream):
        trace_memory()
        try:
            checksum = forward.digest(payload, stream=stream)
            return checksum, get_traced_memory()[1]
        finally:
            stop_tracing()

    plain, plain_peak = measure(False)
    streamed, streamed_peak = measure(True)
    assert streamed == plain
    assert streamed_peak < plain_peak / 4


def test_source_mcp_fit_forward_replay_and_independent_site_kmc_limit():
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    offset = 0.012
    temperature = 300.0
    kt = Boltzmann * temperature / elementary_charge
    rate = Boltzmann * temperature / Planck * math.exp(-(0.77 + offset) / kt)
    conditions = []
    for feed, partition in ((0.5, "training"), (1.3, "training"), (0.8, "holdout")):
        base = network(feed, temperature, occupied=0.0)
        base["pools"] = {"M": 1.0}
        base["initial"]["*"] = 1.0
        base["steps"] = base["steps"][:1]
        for product in ("B", "C"):
            del base["species"][product]
        local = dict(COVERAGE, pool="M")
        transient = feed / (feed + 1) * -math.expm1(-rate * (feed + 1))
        conditions.append(
            dict(
                id=str(feed),
                group=str(feed),
                partition=partition,
                source=SOURCE,
                network=base,
                observations=[
                    observed("amount", local, transient),
                    observed(
                        "earlier",
                        local,
                        feed / (feed + 1) * -math.expm1(-0.25 * rate * (feed + 1)),
                        end=0.25,
                    ),
                ],
            )
        )
    problem = dict(
        conditions=conditions,
        parameters=[
            dict(
                id="ads",
                kind="transition_state_shift",
                targets=["ads"],
                lower_ev=-0.04,
                upper_ev=0.04,
                initial_ev=0.0,
            )
        ],
        settings=dict(starts=1, holdout_intervals=True),
    )

    def task(identifier, handoff, **extra):
        return dict(
            task_id=identifier,
            task_family="microkinetics",
            gate_status="PASS",
            handoff=handoff,
            **extra,
        )

    parent = task("fit", dict(model="fit_kinetics", document=problem, max_forward_solves=350))
    child = task(
        "forward",
        dict(model="open", time_s=1.0),
        depends_on=["fit"],
        fit_from_task=dict(
            task_id="fit",
            condition_id="0.8",
            max_validation_weighted_rmse=1e-4,
        ),
    )
    process = start_mcp_server("compute")
    tool = "chem_compute_campaign_plan_followups"
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["status"] == "ok"
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "server": "chem-compute",
                "tool": tool,
                "detail": "full",
            },
            2,
        )
        assert schema["tools"][0]["inputSchema"]
        batch = call_mcp_tool(
            process,
            tool,
            {
                "task": dict(
                    task_family="bridge_batch",
                    items=[parent, child],
                    detail_ids=["fit", "forward"],
                )
            },
            3,
        )
        assert batch["status"] == "ok", batch
        fit = batch["details"]["fit"]["required_followups"][0]
        replay = batch["details"]["forward"]["required_followups"][0]
        assert fit["parameter_values_ev"]["ads"] == pytest.approx(offset, abs=1e-8)
        assert fit["holdout_intervals"]["status"] == "estimated"
        assert replay["fit_evidence"]["problem_sha256"] == bind_inference_document(problem)[1]
        heldout = fit["independent_validation"]["conditions"][0]
        assert replay["coverage"]["X*"] == pytest.approx(heldout["observations"][0]["predicted"])

        kmc = dict(
            lattice=dict(
                mode="periodic",
                source="synthetic independent sites",
                shape=[24],
                periodic=[True],
                basis=[dict(id="a", site_type="A", initial="*")],
                bonds=[],
            ),
            site_types={"A": ["*", "X*"]},
            rules=[
                dict(
                    id="adsorb",
                    roles=[dict(site_type="A", before="*", after="X*")],
                    rate=dict(
                        mode="open_network",
                        ts="ads",
                        factor_per_assignment=1.0,
                        mapping_source="one independent site per pool unit",
                    ),
                )
            ],
            seeds=list(range(12)),
            equilibration_s=5.0,
            end_time_s=15.0,
            network=dict(
                document=heldout["fitted_network"],
                source="synthetic fitted network",
                evidence_kind="synthetic",
                site_type_pools={"A": "M"},
            ),
        )
        result = call_mcp_tool(
            process,
            tool,
            {
                "task": task(
                    "kmc",
                    dict(
                        model="lattice_kmc",
                        document=kmc,
                        options=dict(event_budget=25000, detail="summary"),
                    ),
                )
            },
            4,
        )
        assert result["status"] == "ok", result
        sampled = result["required_followups"][0]
        kf, kr = (sampled["rates"][0][k] for k in ("forward_s_inv", "reverse_s_inv"))
        assert kf / kr == pytest.approx(0.8)
        expected = (
            kf
            / (kf + kr)
            * (1 - (math.exp(-5 * (kf + kr)) - math.exp(-15 * (kf + kr))) / (10 * (kf + kr)))
        )
        coverage = next(
            row for row in sampled["windows"]["production"]["coverage"] if row["state"] == "X*"
        )
        assert coverage["mean"] == pytest.approx(expected, abs=0.035)
        assert sampled["scientific_qualification"] == "not_evaluated"

        probe = skill_example("chem-reaction-kinetics", tool, case="kinetics-backend-probe")
        capabilities = call_mcp_tool(process, tool, probe, 20)["backends"]["cantera"]
        if capabilities["native_operations"]["cantera_mapped"]["status"] == "available":
            native_args = skill_example("chem-reaction-kinetics", tool, case="cantera-mapped-open")
            native = native_args["task"]["handoff"]["cantera_mapped"]
            native.pop("sensitivity")
            native["network"] = dict(
                heldout["fitted_network"], time_s=15.0, sample_times_s=[0.0, 1.0, 5.0]
            )
            native_reply = call_mcp_tool(process, tool, native_args, 21)
            assert native_reply["status"] == "ok", native_reply
            native_history = native_reply["required_followups"][0]["history"]
            for row in native_history:
                exact = kf / (kf + kr) * -math.expm1(-row["time_s"] * (kf + kr))
                assert row["coverage"]["X*"] == pytest.approx(exact, abs=1e-9)
            assert native_history[1]["coverage"]["X*"] == pytest.approx(
                replay["coverage"]["X*"], abs=1e-9
            )

        mapped = kmc["network"]["document"]
        mapped["lateral_interactions"] = {
            "model": "quadratic_mean_field",
            "interactions_ev_per_amount": {"X*": {"X*": 0.02}},
            "evidence": "synthetic mean-field energy",
        }
        kmc_task = task(
            "kmc-dynamic",
            dict(model="lattice_kmc", document=kmc, options=dict(event_budget=1, detail="summary")),
        )
        blocked = call_mcp_tool(process, tool, {"task": kmc_task}, 5)
        assert blocked["status"] == "BLOCK"
        assert "dynamic_interactions_or_film" in repr(blocked["caveats"])
        del mapped["lateral_interactions"]
        mapped["film_boundary"] = {
            "A": dict(
                initial_activity=0.1,
                exchange_s_inv=0.4,
                amount_per_site_per_activity=0.6,
                evidence="synthetic layer",
            ),
        }
        blocked_film = call_mcp_tool(process, tool, {"task": kmc_task}, 6)
        assert blocked_film["status"] == "BLOCK"
        assert "dynamic_interactions_or_film" in repr(blocked_film["caveats"])
        del mapped["film_boundary"]
        assert call_mcp_tool(process, tool, {"task": kmc_task}, 7)["status"] == "partial"

        problem["conditions"][0]["network"]["steps"][0]["unit"] = "Ha"
        invalid = call_mcp_tool(process, tool, {"task": parent}, 8)
        assert invalid["status"] == "BLOCK"
        assert "invalid_document" in invalid["caveats"][0]
    finally:
        process.terminate()
        process.communicate(timeout=10)
