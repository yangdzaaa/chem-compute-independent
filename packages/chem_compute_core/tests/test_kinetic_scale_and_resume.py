"""Scale, physical cache validity and piecewise-constant rate checks over MCP."""

import math
from copy import deepcopy

import pytest
from chem_compute_campaign.kinetics_inference_forward import digest
from test_kinetic_replay_boundaries import example
from test_kinetic_replay_boundaries import invoke as invoke
from test_kinetic_replay_boundaries import run as run


@pytest.mark.parametrize("pool", [1, 1e-8, 1e-14, 1e-20])
def test_pool_normalized_transients_agree_with_cantera_and_closed_form(run, pool):
    pytest.importorskip("cantera")
    config = example("cantera-pathway")["cantera_mapped"]
    config.pop("sensitivity")
    network = config["network"]
    network["pools"]["M"] = network["initial"]["*"] = pool
    internal = run(network)
    tol = internal["solver_tolerances"]
    assert tol["policy"] == "site_capacity_v1"
    assert tol["surface_atol"]["X"] == pytest.approx(1e-13 * pool, abs=0, rel=1e-14)
    external = run({"cantera_mapped": config})
    thermal = 1.380649e-23 * 300

    def rate(barrier):
        return thermal / 6.62607015e-34 * math.exp(-1.602176634e-19 * barrier / thermal)

    assert internal["reservoir_activities"] == {"A": 1.5, "B": 0}
    source = (0.75 / 0.5) * rate(0.76)
    decay = source + rate(0.76) + rate(0.79)
    for local, native in zip(internal["history"], external["history"], strict=True):
        assert local["time_s"] == native["time_s"]
        exact = -source / decay * math.expm1(-decay * local["time_s"])
        for state in (local, native):
            coverage = state["coverage"]
            assert coverage["X"] / pool == pytest.approx(exact, abs=2e-9)
            assert math.fsum(coverage.values()) / pool == pytest.approx(1, abs=1e-10)
        produced = local["yield_per_site"]
        assert (produced["A"] + produced["B"]) / pool == pytest.approx(-exact, abs=2e-9)
    assert external["comparison"]["history_max_abs_coverage_difference"] / pool < 2e-9


def test_small_pool_is_not_steady_during_normalized_transient(run):
    pytest.importorskip("cantera")
    config = example("cantera-pathway")["cantera_mapped"]
    config.pop("sensitivity")
    net = config["network"]
    net["initial"]["*"] = net["pools"]["M"] = 1e-14
    net.update(time_s=0.5, sample_times_s=[0, 0.1, 0.5])
    prediction = run(net)
    mapped = run({"cantera_mapped": config})
    assert prediction["steady_window"] == "unresolved"
    assert mapped["steady"]["status"] == "unresolved"
    for result in (prediction, mapped):
        last = result["history"][-1]
        assert last["residual_s_inv"] == pytest.approx(0.356649124, abs=2e-9)
        assert last["surface_residual_per_site_s"] == pytest.approx(3.56649124e-15, abs=2e-23)
    net.update(time_s=50, sample_times_s=[25, 50])
    assert run(net)["steady_window"] == "within_tolerance"
    assert run({"cantera_mapped": config})["steady"]["status"] == "within_endpoint_tolerance"


def test_film_inventory_resolves_filling_before_adsorption_and_fails_closed_on_underflow(run):
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    net.update(time_s=0.5, sample_times_s=[0, 0.5])
    net["initial"]["*"] = net["pools"]["M"] = 1e-313
    run(net, "kinetic_amount_below_integration_resolution")
    pool = 1e-14
    net["initial"]["*"] = net["pools"]["M"] = pool
    net["film_boundary"] = {"A": dict(
        initial_activity=0, exchange_s_inv=0.5,
        amount_per_site_per_activity=pool, evidence="synthetic pulse",
    )}
    result = run(net)
    first = result["history"][0]
    assert first["surface_residual_per_site_s"] == 0
    assert first["film_residual_per_site_s"] / pool == pytest.approx(0.75)
    assert first["residual_s_inv"] == pytest.approx(0.5 * (0.75 / 0.5))
    assert result["steady_window"] == "unresolved"
    film = result["film_boundary"]["A"]
    inventory = film["integrated_bulk_influx_per_site"] + result["yield_per_site"]["A"]
    assert inventory / pool == pytest.approx(film["activity"], abs=1e-10)
    assert abs(film["inventory_balance_error_per_site"] / pool) < 1e-10


def test_reference_amount_cannot_exceed_rare_pool(run):
    network = example("cantera-pathway")["cantera_mapped"]["network"]
    network["pools"]["M"] = network["initial"]["*"] = 1e-14
    step = network["steps"][0]
    step["coverage_barrier"] = example("film-pathway", "chem-electrocatalysis")["steps"][0]["coverage_barrier"]
    step["coverage_barrier"]["reference_amount_per_site"]["X"] = 1e-13
    run(network, "coverage_barrier_reference_exceeds_site_capacity")
    step["coverage_barrier"]["reference_amount_per_site"]["X"] = 1e-14
    assert run(network)["pool_totals"]["M"] == pytest.approx(1e-14, rel=1e-8, abs=0)


def test_staged_fit_rejects_nonphysical_cache_and_preserves_good_checkpoint(run):
    handoff = example("correlated_adsorption")
    handoff["max_forward_solves"] = 1
    partial = run(handoff, status="partial")
    original = partial["checkpoint"]
    assert partial["forward_solves"] == 1
    for kind in (
        "negative", "time", "gas", "resolution", "steady", "cache", "duplicate", "balance", "grid",
        "malformed_sample", "none", "overflow",
    ):
        checkpoint = deepcopy(original)
        active = checkpoint["active"]
        key, value = next(iter(active["solves"].items()))
        reason = "invalid_checkpoint_active_unit"
        if kind == "none":
            value["history"][0]["residual_s_inv"] = None
        elif kind == "overflow":
            value["history"][0]["residual_resolution_s_inv"] = 10**400
        elif kind == "negative":
            value["coverage"]["*"] = -1
        elif kind == "malformed_sample":
            value["history"][0] = None
        elif kind == "time":
            value["history"][1]["time_s"] = value["history"][0]["time_s"]
        elif kind == "gas":
            value["history"][0]["production_per_site_s"] = {"other": 1}
        elif kind == "resolution":
            value["flux_resolution_per_site_s"]["CO"] = -0.01
        elif kind == "steady":
            value["history"][0]["residual_within_tolerance"] = True
        elif kind == "balance":
            value["coverage"]["*"] = 9
            reason = "checkpoint_site_balance_mismatch"
        elif kind == "grid":
            value["history"][0]["time_s"] = 0.2
            reason = "checkpoint_condition_mismatch"
        else:
            checkpoint["forward_cache"] = [[key, {}]] if kind == "cache" else [[key, value]] * 2
            reason = "invalid_checkpoint_forward_cache"
        checkpoint.pop("sha256")
        checkpoint["sha256"] = digest(checkpoint, stream=True)
        run(handoff | {"checkpoint": checkpoint}, reason)
    resumed = run(handoff | {"checkpoint": original}, status="partial")
    straight = run(handoff | {"max_forward_solves": 2}, status="partial")
    assert resumed["checkpoint"]["active"] == straight["checkpoint"]["active"]
    assert resumed["reused_forward_solves"] >= 1


def test_same_grid_different_solve_or_species_result_cannot_be_replayed(run):
    handoff = example("correlated_adsorption")
    handoff["max_forward_solves"] = 2
    original = run(handoff, status="partial")["checkpoint"]
    for defect in ("swap", "coverage", "yield"):
        checkpoint = deepcopy(original)
        solves = checkpoint["active"]["solves"]
        first, second = solves
        assert solves[first]["coverage"] != solves[second]["coverage"]
        if defect == "swap":
            solves[first], solves[second] = solves[second], solves[first]
        elif defect == "coverage":
            coverage = solves[first]["coverage"]
            coverage["*"], coverage["X*"] = coverage["X*"], coverage["*"]
        else:
            solves[first]["yield_per_site"]["CO"] = -77
        checkpoint.pop("sha256")
        checkpoint["sha256"] = digest(checkpoint, stream=True)
        run(handoff | {"checkpoint": checkpoint}, "checkpoint_solve_binding_mismatch")
    resumed = run(handoff | {"checkpoint": original}, status="partial")
    straight = run(handoff | {"max_forward_solves": 4}, status="partial")
    assert resumed["checkpoint"]["active"] == straight["checkpoint"]["active"]


def test_fit_requires_physical_observation_units_windows_and_parameter_bounds(run):
    reference = example("correlated_adsorption")
    steady = dict(mode="steady", start_s=0, coverage_drift_tolerance_per_site=1e-4)
    for field, update, reason in (
        ("parameter", {"initial_ev": 0.041}, "parameter_initial_must_be_within_ordered_bounds"),
        ("parameter", {"targets": ["ads", "ads"]}, "parameter_targets_must_be_distinct"),
        ("parameter", {"kind": "species_energy_shift", "targets": ["X*"],
                       "entropy_reference_temperature_k": 300}, "entropy_term_requires_transition_state_shift"),
        ("observable", {"unit": "fraction_of_pool_sites"}, "site_fraction_requires_one_pool"),
        ("time", {"start_s": 0}, "instantaneous_observation_requires_only_end_time"),
        ("time", {"mode": "steady", "start_s": 0.25}, "observation_requires_positive_window_duration"),
        ("time", {"mode": "steady", "start_s": 0}, "coverage_drift_tolerance_required_only_for_steady"),
        ("time", {"mode": "window_mean", "start_s": 0}, "window_mean_available_for_flux_tof"),
        ("time", {"flux_drift_tolerance_per_site_s": 1e-4}, "flux_drift_tolerance_requires_steady"),
        ("time", {"film_activity_drift_tolerance": 1e-4}, "film_activity_drift_tolerance_requires_steady"),
        ("time", dict(steady, flux_drift_tolerance_per_site_s=1e-4),
         "flux_drift_tolerance_requires_a_product_observable"),
        ("noise", {"sigma": 5e-324, "repeats": 100}, "repeat_adjusted_sigma_below_float_resolution"),
    ):
        handoff = deepcopy(reference)
        doc = handoff["document"]
        obs = doc["conditions"][0]["observations"][0]
        target = doc["parameters"][0] if field == "parameter" else obs[field]
        target.update(update)
        run(handoff, reason)
    bad = deepcopy(reference)
    obs = bad["document"]["conditions"][0]["observations"][0]
    obs.update(value=0, noise={"model": "log_gaussian", "sigma": 0.005})
    run(bad, "log_gaussian_observation_requires_positive_value")
    assert run(reference, status="partial")["forward_solves"] == 1


def test_terminal_zero_propensity_begins_at_last_feed_cut_or_resumes(run):
    handoff = example("spatial_fixed_potential")
    model = handoff["document"]
    model.update(seeds=[1, 3], equilibration_s=0)
    stages = [
        dict(end_time_s=1e-9, potential_v=0.1),
        dict(end_time_s=12, potential_v=0.1, reservoir_activities={"C(g)": 0}),
    ]
    model["network"]["potential_protocol"] = dict(evidence="feed pulse", stages=stages)
    result = run(handoff)
    assert all(r["absorbed_at_s"] == 1e-9 and r["events_total"] == 0 for r in result["replicas"])
    stages[1]["end_time_s"] = 3
    stages.append(dict(end_time_s=12, potential_v=0.1))
    direct = run(handoff)
    assert all(r["events_total"] > 0 for r in direct["replicas"])
    paused = run(handoff | {"options": handoff["options"] | {"stop_time_s": 2}}, status="partial")
    assert all(r["absorbed_at_s"] is None for r in paused["replicas"])
    resumed = run(handoff | {"checkpoint": paused["checkpoint"]})
    assert resumed["checkpoint"] == direct["checkpoint"]
