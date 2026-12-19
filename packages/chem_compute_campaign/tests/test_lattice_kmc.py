import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pytest
from chem_compute_campaign.lattice_kmc import _prepare, lattice_kmc_schema, run_lattice_kmc
from chem_compute_campaign.lattice_kmc_backends import input_receipt, probe_backends
from chem_compute_campaign.lattice_kmc_model import Model, compile_model, digest
from chem_compute_campaign.lattice_kmc_products import _fractions, paired_ratio_evidence
from chem_compute_campaign.lattice_kmc_sampling import (
    ReviewTolerance,
    _combine_block_errors,
    compare_windows,
)
from chem_compute_campaign.open_kinetics import open_transient
from scipy.constants import Boltzmann, elementary_charge
from scipy.linalg import expm


def role(before, after, kind="A"):
    return {"site_type": kind, "before": before, "after": after}


def supplied(name, roles, forward, reverse, exchange=None):
    return {
        "id": name,
        "roles": roles,
        **({"edge_kind": "nearest"} if len(roles) == 2 else {}),
        "rate": {
            "mode": "supplied",
            "forward_s_inv": forward,
            "reverse_s_inv": reverse,
            "unit": "s^-1",
            "source": "synthetic analytic test",
            "evidence_kind": "synthetic",
            "reservoir_change": exchange or {},
        },
    }


def model(n=1, *, neighbours=False, seeds=(1,), end=2.0, equilibrate=0.0):
    lattice = {
        "mode": "periodic",
        "source": "synthetic 1D chain",
        "shape": [n],
        "periodic": [True],
        "basis": [{"id": "a", "site_type": "A", "initial": "*"}],
        "bonds": [{"basis": ["a", "a"], "offset": [1]}] if neighbours else [],
    }
    return {
        "lattice": lattice,
        "site_types": {"A": ["*", "C"]},
        "rules": [supplied("adsorb", [role("*", "C")], 2.0, 1.0, {"C(g)": -1})],
        "seeds": list(seeds),
        "equilibration_s": equilibrate,
        "end_time_s": end,
    }


def run(document, *, budget=500_000, detail="summary", checkpoint=None, **options):
    return run_lattice_kmc(
        document,
        options={"event_budget": budget, "detail": detail, **options},
        checkpoint=checkpoint,
    )


def test_backend_probe_and_input_receipt_are_local_and_serializable():
    capabilities = probe_backends(environ={"PATH": ""})
    assert capabilities["contract_version"].endswith(".v1")
    assert {row["id"] for row in capabilities["backends"]} == {
        "internal",
        "kmos",
        "kmcos",
        "zacros",
        "kmclib",
    }
    assert capabilities["native_execution_supported"] == ["kmos", "kmcos"]
    by_backend = {row["id"]: row for row in capabilities["backends"]}
    assert "finite_inventory_feedback" in by_backend["internal"]["capabilities"]
    assert by_backend["kmos"]["adapter"] == "finite_cell"
    assert by_backend["zacros"]["adapter"] == "probe_only"
    document = model()
    options = {"event_budget": 4, "detail": "summary", "backend_probe": True}
    receipt = input_receipt(document, options, backend_capabilities=capabilities)
    assert receipt["model_input_sha256"] == digest(document)
    assert receipt["options_sha256"] == digest(options)
    assert receipt["rate_sources"][0]["source"] == "synthetic analytic test"
    assert receipt["receipt_sha256"] == digest(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    )
    json.dumps(receipt, allow_nan=False)


def test_block_error_receipt_reports_effective_blocks_for_lagged_series():
    independent = _combine_block_errors([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]])
    assert independent["block_count"] == 8
    assert 0 < independent["effective_block_count"] <= 8
    assert 0 < independent["effective_block_fraction"] <= 1

    lagged = _combine_block_errors([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    assert lagged["block_count"] == 8
    assert lagged["max_abs_lag1"] == pytest.approx(0.25)
    assert lagged["effective_block_count"] == pytest.approx(6.4)
    assert 0 < lagged["effective_block_fraction"] < 1


def test_backend_probe_is_exposed_in_schema_and_run_receipt():
    schema = lattice_kmc_schema()
    assert schema["options"]["properties"]["backend_probe"]["default"] is False
    assert schema["backend_capabilities"]["backends"]
    result = run(model(3, end=0.2), budget=10, backend_probe=True)
    assert result["input_receipt"]["requested_backend"] == "internal"
    assert result["backend_capabilities"]["contract_version"].endswith(".v1")
    assert result["input_receipt"]["backend_capabilities_sha256"] == digest(
        result["backend_capabilities"]
    )


def find_coverage(window, state, kind="A"):
    return next(r for r in window["coverage"] if (r["site_type"], r["state"]) == (kind, state))


def find_pair(window, a, b, left="A", right="A"):
    return next(
        r
        for r in window["pairs"]
        if (r["left_type"], r["right_type"], r["left_state"], r["right_state"])
        == (left, right, a, b)
    )


def test_independent_sites_against_transient_solution_and_reservoir_balance():
    request = model(24, neighbours=True, seeds=range(40), end=2.0, equilibrate=0.3)
    result = run(request, detail="replicas")
    assert result["status"] == "complete"
    assert result["scientific_qualification"] == "not_evaluated"
    json.dumps(result, allow_nan=False)
    for label, start, stop in (("equilibration", 0.0, 0.3), ("production", 0.3, 2.0)):
        output = result["windows"][label]
        expected = 2 / 3 * (1 - (math.exp(-3 * start) - math.exp(-3 * stop)) / (3 * (stop - start)))
        estimate = find_coverage(output, "C")
        assert estimate["mean"] == pytest.approx(expected, abs=0.024)
        assert estimate["standard_error"] > 0
        assert estimate["ci95"][0] < estimate["mean"] < estimate["ci95"][1]
    for replica in result["replicas"]:
        adsorb = sum(
            w["event_fluxes"][0]["forward_events"]["mean"] for w in replica["windows"].values()
        )
        desorb = sum(
            w["event_fluxes"][0]["reverse_events"]["mean"] for w in replica["windows"].values()
        )
        assert adsorb - desorb == list(replica["site_state"].values()).count("C")
        assert replica["starting_total_propensity_s_inv"] == 48.0
    assert result["normalization"]["tof_site_count"] == 24


def _open_input():
    context = dict(
        temperature_k=300.0, unit="eV", reference_state="synthetic", method_profile="test"
    )

    def species(formula, sites, activity=None):
        return {
            **context,
            "formula": formula,
            "sites": sites,
            "charge": 0,
            "activity": activity,
            "evidence": "analytic fixture",
            "g_ev": 0.0,
        }

    return {
        "model": "open",
        "pools": {"site_pool": 1.0},
        "species": {
            "*": species("", {"site_pool": 1}),
            "C": species("C", {"site_pool": 1}),
            "C(g)": species("C", {}, 0.7),
        },
        "steps": [
            {
                **context,
                "reactants": {"*": 1, "C(g)": 1},
                "products": {"C": 1},
                "ts": "ts-ads",
                "imaginary_modes": 1,
                "forward_barrier_ev": 0.76,
                "connectivity_evidence": "synthetic endpoints",
            }
        ],
        "initial": {"*": 1.0, "C": 0.0},
        "time_s": 20.0,
        "residual_tolerance_s_inv": 1e-8,
    }


def test_open_rates_and_mean_field_limit():
    document = _open_input()
    mkm = open_transient(document)
    request = model(18, seeds=range(24), equilibrate=6.0, end=10.0)
    request["network"] = {
        "document": document,
        "source": "test reference network",
        "evidence_kind": "synthetic",
        "site_type_pools": {"A": "site_pool"},
    }
    request["rules"][0]["rate"] = {
        "mode": "open_network",
        "ts": "ts-ads",
        "factor_per_assignment": 1.0,
        "mapping_source": "one independent site per network pool unit",
    }
    result = run(request)
    effective, upstream = result["rates"][0], mkm["rates"][0]
    assert (
        effective["provenance"]["upstream_rate"]["reverse_barrier_ev"]
        == upstream["reverse_barrier_ev"]
    )
    assert effective["forward_s_inv"] == pytest.approx(0.7 * upstream["forward_s_inv"])
    assert effective["reverse_s_inv"] == upstream["reverse_s_inv"]
    assert effective["reservoir_change_forward"] == {"C(g)": -1}
    assert find_coverage(result["windows"]["production"], "C")["mean"] == pytest.approx(
        mkm["coverage"]["C"], abs=0.025
    )
    request["rules"][0]["roles"][0]["before"] = "C"
    with pytest.raises(ValueError, match="stoichiometry_mismatch"):
        run(request)


def cn_pair(*, seeds=None, end=28.0):
    request = model(seeds=range(48) if seeds is None else seeds, end=end, equilibrate=5.0)
    request["lattice"] = {
        "mode": "explicit",
        "source": "two inequivalent synthetic sites",
        "sites": [
            {"id": "left", "site_type": "A", "initial": "*"},
            {"id": "right", "site_type": "B", "initial": "*"},
        ],
        "edges": [{"sites": ["left", "right"]}],
    }
    request["site_types"]["B"] = ["*", "N"]
    request["rules"] = [
        supplied("ads-C", [role("*", "C")], 0.8, 0.4, {"C(g)": -1}),
        supplied("ads-N", [role("*", "N", "B")], 0.6, 0.3, {"N(g)": -1}),
        supplied("CN", [role("C", "*"), role("N", "*", "B")], 9.0, 0.2, {"CN(g)": 1}),
    ]
    request["tof_site_types"] = ["A"]
    return request


def test_cn_pair_exact_four_state_markov_chain_and_mean_field_deviation():
    # Independent row generator for states **, *N, C*, CN.
    generator = np.array(
        [
            [-1.6, 0.6, 0.8, 0.2],
            [0.3, -1.1, 0.0, 0.8],
            [0.4, 0.0, -1.0, 0.6],
            [9.0, 0.4, 0.3, -9.7],
        ]
    )
    # Augmented exact exponential gives the integral over [5, 28).
    blocks = np.block([[generator, np.eye(4)], [np.zeros((4, 4)), np.zeros((4, 4))]])
    p = (expm(blocks * 28.0)[0, 4:] - expm(blocks * 5.0)[0, 4:]) / 23.0
    window = run(cn_pair())["windows"]["production"]
    pair = find_pair(window, "C", "N", "A", "B")
    coverage_c, coverage_n = p[2] + p[3], p[1] + p[3]
    assert pair["probability"]["mean"] == pytest.approx(p[3], abs=0.009)
    assert pair["connected_correlation"]["mean"] == pytest.approx(
        p[3] - coverage_c * coverage_n, abs=0.016
    )
    assert pair["connected_correlation"]["ci95"][1] < -0.02
    observed = next(
        r["tof_per_site_s"]["mean"] for r in window["reservoir_fluxes"] if r["reservoir"] == "CN(g)"
    )
    assert observed == pytest.approx(9 * p[3] - 0.2 * p[0], abs=0.08)
    assert (
        abs(observed - (9 * coverage_c * coverage_n - 0.2 * (1 - coverage_c) * (1 - coverage_n)))
        > 0.4
    )
    assert sum(
        find_pair(window, a, b, "A", "B")["probability"]["mean"]
        for a, b in product(["*", "C"], ["*", "N"])
    ) == pytest.approx(1.0)


def test_reversible_cn_detailed_balance_and_selected_tof_denominator():
    request = cn_pair(seeds=range(64), end=80.0)
    request["equilibration_s"] = 10.0
    request["rules"][2]["rate"].update(forward_s_inv=0.45, reverse_s_inv=1.80)
    result = run(request)
    window = result["windows"]["production"]
    assert result["normalization"]["tof_site_count"] == 1
    assert find_coverage(window, "C")["mean"] == pytest.approx(2 / 3, abs=0.02)
    assert find_coverage(window, "N", "B")["mean"] == pytest.approx(2 / 3, abs=0.02)
    pair = find_pair(window, "C", "N", "A", "B")
    assert pair["probability"]["mean"] == pytest.approx(4 / 9, abs=0.02)
    assert pair["connected_correlation"]["mean"] == pytest.approx(0, abs=0.012)
    forward, reverse = (
        window["event_fluxes"][2][f"{d}_events_per_s"]["mean"] for d in ("forward", "reverse")
    )
    assert forward == pytest.approx(0.2, abs=0.025)
    assert reverse == pytest.approx(0.2, abs=0.025)


@pytest.mark.parametrize("size", [4, 9, 20])
def test_ring_diffusion_site_conservation_and_finite_size_correlation(size):
    request = model(size, neighbours=True, seeds=range(12), end=10.0, equilibrate=2.0)
    request["lattice"]["initial_overrides"] = {"0:a": "C"}
    request["rules"] = [supplied("diffuse", [role("C", "*"), role("*", "C")], 3.0, 3.0)]
    result = run(request, detail="replicas")
    assert result["lattice"]["edge_count"] == size
    assert result["lattice"]["event_instances"] == size
    for replica in result["replicas"]:
        assert list(replica["site_state"].values()).count("C") == 1
        assert replica["starting_total_propensity_s_inv"] == 6.0
        assert replica["final_total_propensity_s_inv"] == 6.0
    window = result["windows"]["production"]
    assert find_coverage(window, "C")["mean"] == pytest.approx(1 / size)
    assert find_pair(window, "C", "C")["connected_correlation"]["mean"] == pytest.approx(
        -1 / size**2
    )
    assert window["event_fluxes"][0]["forward_events_per_s"]["mean"] + window["event_fluxes"][0][
        "reverse_events_per_s"
    ]["mean"] == pytest.approx(6.0, abs=0.9)


def test_tree_matches_full_and_reduces_propensity_work():
    request = model(240, neighbours=True, end=0.6, seeds=(2, 18))
    request["rules"].append(supplied("diffusion", [role("C", "*"), role("*", "C")], 2.0, 2.0))
    local = run(request, detail="replicas", include_checkpoint=True)
    full = run(request, rate_update="full", detail="replicas", include_checkpoint=True)
    assert full["checkpoint"] == local["checkpoint"]
    assert full["windows"] == local["windows"]
    for optimized, every in zip(local["replicas"], full["replicas"], strict=True):
        assert (
            every["propensity_evaluations_this_call"]
            > 40 * optimized["propensity_evaluations_this_call"]
        )


def test_exact_restart_across_pending_wait_equilibration_and_event_budgets():
    request = cn_pair(seeds=[12, 130], end=7.0)
    whole = run(request, include_checkpoint=True, detail="replicas")
    split = run(request, stop_time_s=0.01, detail="replicas")
    assert split["status"] == "partial"
    assert all(row["pending_hazard"] is not None for row in split["checkpoint"]["replicas"])
    split = run(request, checkpoint=json.loads(json.dumps(split["checkpoint"])), stop_time_s=5.0)
    for _ in range(100):
        split = run(
            request,
            budget=2,
            detail="replicas",
            include_checkpoint=True,
            checkpoint=json.loads(json.dumps(split["checkpoint"])),
        )
        if split["status"] == "complete":
            break
    assert split["checkpoint"] == whole["checkpoint"]
    assert split["windows"] == whole["windows"]
    assert split["replicas"][0]["site_state"] == whole["replicas"][0]["site_state"]


def test_absorbing_state_and_zero_event_window():
    request = model(3, seeds=[1, 2], equilibrate=0.5, end=10)
    request["rules"][0]["rate"]["forward_s_inv"] = 0.0
    result = run(request, budget=1)
    assert result["status"] == "complete"
    for replica in result["replicas"]:
        assert replica["absorbed_at_s"] == 0.0
        assert replica["trajectory_time_s"] == 10.0
        assert replica["events_total"] == 0
    assert find_coverage(result["windows"]["production"], "*") == {
        "site_type": "A",
        "state": "*",
        "mean": 1.0,
        "standard_error": 0.0,
        "ci95": None,
    }


def test_finite_inventory_depletion_refill_event_readback_and_resume():
    document = model(1, seeds=(1, 3, 7, 9), end=4.0)
    document["inventory"] = {
        "C(g)": {
            "initial_amount": 1.0,
            "capacity": 2.0,
            "refill_rate_per_s": 0.5,
            "source": "synthetic feed controller",
        }
    }
    document["rules"] = [
        {**supplied("adsorb", [role("*", "C")], 8.0, 0.0, {"C(g)": -1}), "pathway": "feed"},
        {**supplied("desorb", [role("C", "*")], 2.0, 0.0, {"C(g)": 1}), "pathway": "product"},
    ]
    first = run(document, budget=1, detail="replicas", include_checkpoint=True)
    assert first["status"] == "partial"
    assert all(row["inventory_event_count"] == 1 for row in first["replicas"])
    for row in first["replicas"]:
        event = row["inventory_events"][0]
        assert event["before"]["C(g)"] == pytest.approx(1 + 0.5 * event["time_s"])
        assert event["after"]["C(g)"] == pytest.approx(0.5 * event["time_s"])
        assert row["inventory"]["C(g)"] >= 0
    resumed = run(
        document,
        checkpoint=json.loads(json.dumps(first["checkpoint"])),
        detail="replicas",
        include_checkpoint=True,
        budget=1000,
    )
    direct = run(document, detail="replicas", include_checkpoint=True, budget=1000)
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]
    for resumed_row, direct_row in zip(resumed["replicas"], direct["replicas"], strict=True):
        assert resumed_row["inventory"] == pytest.approx(direct_row["inventory"])
        assert resumed_row["inventory_events"] == direct_row["inventory_events"]
        assert resumed_row["events_total"] == direct_row["events_total"]
    assert any(
        event["after"]["C(g)"] > event["before"]["C(g)"]
        for event in resumed["replicas"][0]["inventory_events"]
    )
    exhausted = copy.deepcopy(document)
    exhausted["inventory"]["C(g)"]["refill_rate_per_s"] = 0
    exhausted["rules"] = [exhausted["rules"][0]]
    exhausted["seeds"] = [11, 13]
    no_feed = run(exhausted, budget=1000, detail="replicas")
    assert all(row["events_total"] == 1 for row in no_feed["replicas"])
    assert all(row["absorbed_at_s"] is not None for row in no_feed["replicas"])


def test_coupled_refill_integrates_hazard_from_the_first_available_time():
    document = model(end=4.0, seeds=(1,))
    document["rules"] = [supplied(
        "coupled", [role("*", "C")], 2.0, 0,
        {"C(g)": -1, "N(g)": -1, "bath": -1},
    )]
    document["inventory"] = {
        "C(g)": {"initial_amount": 0., "refill_rate_per_s": 2., "source": "linear"},
        "N(g)": {"initial_amount": 1., "refill_rate_per_s": 1., "source": "linear"},
    }
    document["track_exposure"] = ["coupled"]
    # The event opens at t=1/2. Its rate thereafter is 4t(1+t).
    hazard = -math.log1p(-np.random.default_rng(1).random())
    direct = run(document, detail="replicas", include_checkpoint=True)
    event, = direct["replicas"][0]["inventory_events"]
    time = event["time_s"]
    assert 2 * time**2 + 4 / 3 * time**3 - 2 / 3 == pytest.approx(hazard)
    assert event["before"] == pytest.approx({"C(g)": 2 * time, "N(g)": 1 + time})
    assert event["after"] == pytest.approx({"C(g)": 2 * time - 1, "N(g)": time})
    before_opening = run(document, stop_time_s=0.3, include_checkpoint=True)
    assert before_opening["replicas"][0]["absorbed_at_s"] is None
    resumed = run(document, checkpoint=before_opening["checkpoint"], include_checkpoint=True)
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]


def test_coupled_closed_cell_matches_independent_four_state_generator():
    document = model(end=110, equilibrate=10, seeds=tuple(range(32)))
    document["lattice"] = {
        "mode": "explicit", "source": "heterogeneous closed cell",
        "sites": [
            {"id": "a", "site_type": "A", "initial": "*"},
            {"id": "b", "site_type": "B", "initial": "*"},
        ],
        "edges": [{"sites": ["a", "b"], "directed": True}],
    }
    document["site_types"]["B"] = ["*", "N"]
    document["inventory"] = {
        "C(g)": {"initial_amount": 2., "source": "closed cell"},
        "N(g)": {"initial_amount": 1., "source": "closed cell"},
    }
    document["rules"] += [
        supplied("nitrogen", [role("*", "N", "B")], 3., 1., {"N(g)": -1}),
        {
            **supplied(
                "pair", [role("*", "C"), role("*", "N", "B")], 6., 1.,
                {"C(g)": -1, "N(g)": -1},
            ),
            "orientation": "along",
        },
    ]
    document["chemistry"] = {
        "source": "analytic composition",
        "surface": {
            "*": {"formula": "", "charge": 0},
            "C": {"formula": "C", "charge": 0},
            "N": {"formula": "N", "charge": 0},
        },
        "reservoirs": {"C(g)": {"formula": "C", "charge": 0}, "N(g)": {"formula": "N", "charge": 0}},
    }
    document["production_blocks"] = 4
    result = run(
        document,
        selectivity={
            "products": {"C(g)": 1., "N(g)": 1.},
            "basis": "gross_production", "source": "exact four-state flux ratio",
        },
        sampling_tolerance={"coverage": .1, "pair_probability": .1, "tof_per_site_s": .2},
    )
    # States are empty, C only, N only, both. Rows list the rates out of each state.
    matrix = np.array([[0., 4., 3., 12.], [1., 0., 0., 3.],
                       [1., 0., 0., 4.], [1., 1., 1., 0.]])
    stationary = np.array([1., 4., 3., 12.]) / 20
    currents = stationary[:, None] * matrix
    assert currents == pytest.approx(currents.T)
    production = result["windows"]["production"]
    assert find_coverage(production, "C")["mean"] == pytest.approx(0.8, abs=.015)
    assert find_coverage(production, "N", "B")["mean"] == pytest.approx(0.75, abs=.015)
    pair_flux = next(row for row in production["event_fluxes"] if row["rule_id"] == "pair")
    for direction in ("forward", "reverse"):
        measured = pair_flux[f"{direction}_events_per_s"]
        assert measured["mean"] == pytest.approx(currents[0, 3], abs=.04)
        assert measured["standard_error"] > 0
    product, _ = production["selectivity"]["products"]
    assert product["fraction"] == pytest.approx(1.4 / (1.4 + 1.35), abs=.015)
    assert product["paired_flux_uncertainty"]["status"] == "bounded"
    assert production["block_sampling"]["first_last_comparison"]["status"] == "within_tolerance"
    assert result["chemical_balance"]["status"] == "checked"
    assert all(
        item["balance_residual"] == 0
        for row in result["replicas"] for item in row["inventory_balance"].values()
    )
    short = copy.deepcopy(document)
    short.update(end_time_s=.16, equilibration_s=0., seeds=list(range(128)))
    competition = {"competition": {"channels": {
        "pair": {"rule_id": "pair", "direction": "forward"},
        "singles": [
            {"rule_id": "adsorb", "direction": "forward"},
            {"rule_id": "nitrogen", "direction": "forward"},
        ],
    }}}
    response = run(short, diagnostics=competition)
    stats = response["windows"]["production"]["competition"]
    first_probability = -math.expm1(-19 * .16)
    pair, singles = stats["channels"]
    assert pair["cumulative_incidence"][-1]["probability"] == pytest.approx(
        12 / 19 * first_probability, abs=.12,
    )
    assert singles["cumulative_incidence"][-1]["probability"] == pytest.approx(
        7 / 19 * first_probability, abs=.12,
    )
    assert stats["outcomes"].get("right_censored", 0) > 0


def test_inventory_trace_is_bounded_and_bridge_reads_only_complete_closed_exchange():
    document = model(3, end=400., seeds=(1,))
    document["inventory"] = {
        "C(g)": {"initial_amount": 4., "amount_per_activity": 2., "source": "closed cell"},
    }
    options = {"inventory_audit": "C(g)", "inventory_event_page": {"seed": 1, "limit": 3}}
    partial = run(document, budget=5, **options)
    audit = partial["replicas"][0]["inventory_audit"]
    assert audit["result"]["status"] == "verified"
    assert audit["trace"]["event_count"] == 5
    assert partial["inventory_event_page"]["next_offset"] == 3
    result = run(document, checkpoint=partial["checkpoint"], detail="compact", **options)
    row = result["replicas"][0]
    assert row["inventory_event_count"] > 256
    assert "inventory_events" not in row
    assert row["inventory_trace_count"] == 256
    assert row["inventory_audit"]["result"]["reason"] == "recorded_events_do_not_cover_the_window"
    assert result["inventory_event_page"]["trace_truncated"]


def test_inventory_capacity_can_close_a_release_channel_without_an_event():
    document = model(end=3., seeds=(1,))
    document["lattice"]["basis"][0]["initial"] = "C"
    document["rules"][0]["rate"].update(forward_s_inv=0., reverse_s_inv=.1)
    document["inventory"] = {
        "C(g)": {"initial_amount": 0., "capacity": 2., "refill_rate_per_s": 1., "source": "fill"},
    }
    document["track_exposure"] = ["adsorb"]
    during = run(document, stop_time_s=.5, detail="replicas")
    assert during["replicas"][0]["absorbed_at_s"] is None
    direct = run(document, detail="replicas", include_checkpoint=True)
    row = direct["replicas"][0]
    assert row["absorbed_at_s"] == 1.
    assert row["inventory"] == {"C(g)": 2.}
    assert row["events_total"] == 0
    assert row["inventory_balance"]["C(g)"]["integrated_feed_amount"] == 2.
    resumed = run(document, checkpoint=during["checkpoint"], include_checkpoint=True)
    assert resumed["checkpoint"] == direct["checkpoint"]


def test_inventory_diffusion_updates_only_local_embeddings_and_size_reports_loading():
    document = model(48, neighbours=True, seeds=(4, 8), end=1.)
    document["rules"].append(supplied(
        "hop", [role("*", "C"), role("C", "*")], 0.7, 0.7,
    ))
    document["inventory"] = {
        "C(g)": {"initial_amount": 24., "capacity": 48., "source": "closed cell"},
    }
    local = run(document, rate_update="local", include_checkpoint=True)
    rebuilt = run(document, rate_update="full", include_checkpoint=True)
    assert local["checkpoint"] == rebuilt["checkpoint"]
    assert local["windows"] == rebuilt["windows"]
    assert all(
        before["propensity_evaluations_this_call"] * 6 < after["propensity_evaluations_this_call"]
        for before, after in zip(local["replicas"], rebuilt["replicas"], strict=True)
    )
    size_study = {
        "larger": [{"shape": [96], "seeds": [9, 10]}],
        "tolerance": {"coverage": .1, "pair_probability": .1, "tof_per_site_s": .2},
    }
    stopped = run(document, budget=2, size_study=size_study)
    inventory = stopped["finite_size"]
    assert inventory["inventory_comparison_basis"] == "same_cell_total_inventory_and_refill_across_sizes"
    assert [c["initial_inventory_amount_per_site"]["C(g)"] for c in inventory["cases"]] == [.5, .25]
    resumed = run(document, checkpoint=stopped["checkpoint"], size_study=size_study)
    assert resumed["finite_size"] == run(document, size_study=size_study)["finite_size"]


def test_inventory_event_index_and_checkpoint_ignore_non_inventory_diffusion_events():
    document = model(16, neighbours=True, seeds=(4,), end=5.)
    document["rules"].append(
        supplied("hop", [role("*", "C"), role("C", "*")], 5., 5.)
    )
    document["inventory"] = {
        "C(g)": {"initial_amount": 8., "capacity": 16., "source": "closed feed"},
    }
    partial = run(
        document, budget=80, detail="replicas", include_checkpoint=True,
        inventory_event_page={"seed": 4, "limit": 4},
    )
    row = partial["replicas"][0]
    assert row["events_total"] > row["inventory_event_count"]
    assert [event["index"] for event in row["inventory_events"]] == list(
        range(row["inventory_trace_count"])
    )
    assert partial["inventory_event_page"]["total_events"] == row["inventory_event_count"]
    resumed = run(
        document, checkpoint=partial["checkpoint"], detail="replicas", include_checkpoint=True,
    )
    direct = run(document, detail="replicas", include_checkpoint=True)
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]
    cumulative = row["inventory_cumulative_exchange"]
    assert cumulative == {"C(g)": row["inventory"]["C(g)"] - 8.0}
    running = 0
    for event in row["inventory_events"]:
        running += event["net_exchange"]["C(g)"]
        assert event["cumulative_exchange"]["C(g)"] == running


def test_inventory_checkpoint_rejects_cumulative_exchange_drift():
    document = model(2, seeds=(4,), end=2.)
    document["inventory"] = {
        "C(g)": {"initial_amount": 1., "source": "synthetic closed cell"},
    }
    checkpoint = run(document, budget=2, include_checkpoint=True)["checkpoint"]
    corrupt = copy.deepcopy(checkpoint)
    corrupt["replicas"][0]["inventory_cumulative_exchange"]["C(g)"] += 1
    corrupt["payload_sha256"] = digest({
        key: value for key, value in corrupt.items() if key != "payload_sha256"
    })
    with pytest.raises(ValueError, match="invalid_lattice_checkpoint_inventory_cumulative_exchange"):
        run(document, checkpoint=corrupt)


def test_open_two_reservoir_competition_keeps_non_equivalent_sites_and_balances():
    def exchange_rule(name, site_type, before, after, rate, reservoir, change):
        return {
            "id": name,
            "pathway": f"open-boundary:{name}",
            "roles": [{"site_type": site_type, "before": before, "after": after}],
            "rate": {
                "mode": "supplied",
                "forward_s_inv": rate,
                "reverse_s_inv": 0.0,
                "unit": "s^-1",
                "source": "synthetic boundary controller",
                "evidence_kind": "synthetic",
                "reservoir_change": {reservoir: change},
            },
        }

    document = {
        "lattice": {
            "mode": "explicit",
            "source": "two non-equivalent sites with open reservoirs",
            "sites": [
                {"id": "a", "site_type": "top", "initial": "*"},
                {"id": "b", "site_type": "bridge", "initial": "*"},
                {"id": "cf", "site_type": "C-feed", "initial": "0"},
                {"id": "nf", "site_type": "N-feed", "initial": "0"},
            ],
            "edges": [{"sites": ["a", "b"], "directed": True}],
        },
        "site_types": {
            "top": ["*", "C"], "bridge": ["*", "N"],
            "C-feed": ["0", "1"], "N-feed": ["0", "1"],
        },
        "rules": [
            supplied("ads-C", [role("*", "C", "top")], 1.8, .4, {"C(g)": -1}),
            supplied("ads-N", [role("*", "N", "bridge")], 1.2, .3, {"N(g)": -1}),
            {
                **supplied("pair-CN", [
                    role("*", "C", "top"), role("*", "N", "bridge"),
                ], 2.5, .7, {"C(g)": -1, "N(g)": -1}),
                "orientation": "along",
            },
            {
                **supplied("diffusion", [
                    role("C", "*", "top"), role("N", "*", "bridge"),
                ], 1.1, 1.1),
                "orientation": "along",
            },
            exchange_rule("C-feed-0", "C-feed", "0", "1", 1.5, "C(g)", 1),
            exchange_rule("C-feed-1", "C-feed", "1", "0", 1.5, "C(g)", 1),
            exchange_rule("N-feed-0", "N-feed", "0", "1", 1.0, "N(g)", 1),
            exchange_rule("N-feed-1", "N-feed", "1", "0", 1.0, "N(g)", 1),
            exchange_rule("C-efflux-0", "C-feed", "0", "1", .2, "C(g)", -1),
            exchange_rule("C-efflux-1", "C-feed", "1", "0", .2, "C(g)", -1),
            exchange_rule("N-efflux-0", "N-feed", "0", "1", .1, "N(g)", -1),
            exchange_rule("N-efflux-1", "N-feed", "1", "0", .1, "N(g)", -1),
        ],
        "inventory": {
            "C(g)": {
                "initial_amount": 0, "capacity": 5, "refill_rate_per_s": 0,
                "source": "synthetic C open boundary",
            },
            "N(g)": {
                "initial_amount": 0, "capacity": 5, "refill_rate_per_s": 0,
                "source": "synthetic N open boundary",
            },
        },
        "seeds": [2, 5, 11, 17],
        "equilibration_s": 1,
        "end_time_s": 8,
        "production_blocks": 4,
    }
    result = run(document, detail="replicas", include_checkpoint=True, budget=10000)
    assert result["status"] == "complete"
    assert result["lattice"]["site_counts"] == {
        "C-feed": 1, "N-feed": 1, "bridge": 1, "top": 1,
    }
    for row in result["replicas"]:
        assert all(value >= 0 for value in row["inventory"].values())
        assert all(
            value <= 5 for value in row["inventory"].values()
        )
        assert row["inventory_cumulative_exchange"] == {
            name: row["inventory"][name] for name in ("C(g)", "N(g)")
        }
    assert any(row["events_total"] > row["inventory_event_count"] for row in result["replicas"])
    assert all(row["absorbed_at_s"] is None for row in result["replicas"])


def test_inventory_window_exchange_report_matches_replica_event_counts():
    document = model(4, seeds=(2, 5, 11), end=3., equilibrate=1.)
    document["inventory"] = {
        "C(g)": {
            "initial_amount": 2., "capacity": 4., "refill_rate_per_s": .5,
            "source": "synthetic staged feed",
        }
    }
    result = run(document, detail="replicas", include_checkpoint=True, budget=1000)
    window = result["windows"]["production"]["inventory_exchange"]
    observed = [
        sum(event["net_exchange"]["C(g)"] for event in row["inventory_events"]
            if event["time_s"] >= 1.)
        for row in result["replicas"]
    ]
    assert window["basis"] == "accepted_reservoir_changing_events"
    assert window["deterministic_feed_reported_separately"] is True
    assert window["per_replica_net_exchange"] == [
        {"C(g)": value} for value in observed
    ]
    assert window["mean_net_exchange"]["C(g)"] == pytest.approx(
        sum(observed) / len(observed)
    )


def test_native_inventory_feedback_has_explicit_boundary():
    document = model(1, seeds=(1, 3), end=1.0)
    document["inventory"] = {
        "C(g)": {"initial_amount": 1.0, "source": "synthetic"}
    }
    with pytest.raises(ValueError, match="lattice_native_inventory_feedback_requires_internal_backend"):
        run(document, backend="kmos", budget=10)


def test_duplicate_or_ambiguous_events_and_periodic_alias():
    request = model(4, neighbours=True)
    request["rules"] = [supplied("reverse", [role("C", "*"), role("*", "C")], 2.0, 1.0)]
    with pytest.raises(ValueError, match="asymmetric_rates_on_unoriented"):
        run(request)
    request["rules"][0]["rate"]["reverse_s_inv"] = 2.0
    request["lattice"]["shape"] = [2]
    with pytest.raises(ValueError, match="periodic_image_alias"):
        run(request)
    request["lattice"]["shape"] = [4]
    request["rules"] *= 2
    request["rules"][1] = {**request["rules"][1], "id": "duplicate"}
    with pytest.raises(ValueError, match="duplicate_lattice_transition"):
        run(request)


def test_symmetric_pair_is_counted_once_but_distinct_product_orientations_count_twice():
    request = model(5, neighbours=True)
    request["site_types"]["A"].append("N")
    request["rules"] = [supplied("one-pair", [role("*", "C"), role("*", "C")], 1.0, 1.0)]
    compiled = compile_model(Model.model_validate(request))
    assert len(compiled.instances) == 5
    request["rules"] = [supplied("two-orientations", [role("*", "C"), role("*", "N")], 1.0, 1.0)]
    compiled = compile_model(Model.model_validate(request))
    assert len(compiled.instances) == 10


def test_checkpoint_rejects_corruption_wrong_model_and_impossible_rng_state():
    request = model(4, end=10)
    split = run(request, budget=1)["checkpoint"]
    corrupt = copy.deepcopy(split)
    corrupt["replicas"][0]["state"][0] = "C"
    with pytest.raises(ValueError, match="integrity_mismatch"):
        run(request, checkpoint=corrupt)
    request["rules"][0]["rate"]["forward_s_inv"] = 3.0
    with pytest.raises(ValueError, match="model_mismatch"):
        run(request, checkpoint=split)
    request["rules"][0]["rate"]["forward_s_inv"] = 2.0
    split.pop("payload_sha256")
    split["replicas"][0]["rng_increment"] = "0" * 32
    split["payload_sha256"] = digest(split)
    with pytest.raises(ValueError, match="invalid_lattice_checkpoint_rng"):
        run(request, checkpoint=split)


def test_invalid_rates_and_event_budget_keep_diagnostics():
    request = model(3, seeds=[3, 32], end=20)
    assert "$defs" in lattice_kmc_schema()["document"]
    output = run(request, budget=1)
    assert output["status"] == "partial"
    assert output["windows"]["production"]["replica_count"] == 0
    assert {r["stop_reason"] for r in output["replicas"]} == {"event_budget"}
    request["seeds"] = [3, 3]
    with pytest.raises(ValueError, match="seeds_must_be_unique"):
        run(request)
    request["seeds"] = [3]
    request["rules"][0]["rate"]["forward_s_inv"] = 1e308
    with pytest.raises(ValueError, match="propensity_overflow"):
        run(request)


def interacting_ring(size=3, *, end=65.0, seeds=None):
    request = model(
        size, neighbours=True, seeds=range(40) if seeds is None else seeds, end=end, equilibrate=5.0
    )
    request["site_types"]["A"].append("N")
    request["rules"] = [
        supplied("ads-C", [role("*", "C")], 1.0, 1.0, {"C(g)": -1}),
        supplied("ads-N", [role("*", "N")], 1.0, 1.0, {"N(g)": -1}),
        supplied("diffuse-C", [role("C", "*"), role("*", "C")], 2.0, 2.0),
        supplied("diffuse-N", [role("N", "*"), role("*", "N")], 3.0, 3.0),
        supplied("CN", [role("C", "*"), role("N", "*")], 1.0, 1.0, {"CN(g)": 1}),
    ]
    for rule in request["rules"]:
        rule["local_balance"] = {"delta_omega_ev": 0.0, "source": "equal bare grand energies"}
    request["thermodynamics"] = {
        "temperature_k": 300.0,
        "reference_state": "synthetic grand canonical",
        "source": "synthetic pair Hamiltonian",
        "pair_energies": [
            {
                "edge_kind": "nearest",
                "energy_ev": -0.022,
                "endpoints": [{"site_type": "A", "state": "C"}, {"site_type": "A", "state": "N"}],
            }
        ],
    }
    return request


def test_interacting_cn_ring_matches_enumerated_grand_canonical_equilibrium():
    result = run(interacting_ring())
    window = result["windows"]["production"]
    kbt = Boltzmann * 300.0 / elementary_charge
    weighted = []
    for state in product(("*", "C", "N"), repeat=3):
        unlike = sum({state[i], state[(i + 1) % 3]} == {"C", "N"} for i in range(3))
        weighted.append((math.exp(0.022 * unlike / kbt), state.count("C") / 3, unlike / 6))
    normalization = sum(weight for weight, _, _ in weighted)
    expected_c = sum(weight * coverage for weight, coverage, _ in weighted) / normalization
    expected_cn = sum(weight * pairs for weight, _, pairs in weighted) / normalization
    assert find_coverage(window, "C")["mean"] == pytest.approx(expected_c, abs=0.015)
    assert find_pair(window, "C", "N")["probability"]["mean"] == pytest.approx(
        expected_cn, abs=0.012
    )
    cn = window["event_fluxes"][-1]
    assert cn["net_events_per_s"]["mean"] == pytest.approx(0.0, abs=0.060)
    assert cn["forward_events"]["mean"] > 25 and cn["reverse_events"]["mean"] > 25
    report = result["local_detailed_balance"]
    assert report["status"] == "checked"
    assert report["rules"][-1]["pair_delta_bounds_ev"] == pytest.approx([0.022, 0.044])
    assert result["rates"][-1]["instance_count"] == 6


def test_contextual_local_tree_matches_full_and_bounds_unvisited_states():
    request = interacting_ring(48, end=5.5, seeds=[9, 94])
    local = run(request, include_checkpoint=True)
    full = run(request, include_checkpoint=True, rate_update="full")
    assert local["checkpoint"] == full["checkpoint"]
    assert local["windows"] == full["windows"]
    assert (
        full["replicas"][0]["propensity_evaluations_this_call"]
        > 10 * local["replicas"][0]["propensity_evaluations_this_call"]
    )
    request["rules"][0]["local_balance"]["delta_omega_ev"] = 0.03
    with pytest.raises(ValueError, match="local_detailed_balance_mismatch:ads-C"):
        run(request)
    request["rules"][0]["local_balance"]["delta_omega_ev"] = 0.0
    request["thermodynamics"]["pair_energies"][0]["energy_ev"] = -800.0
    with pytest.raises(ValueError, match="local_interaction_out_of_range"):
        run(request, stop_time_s=1e-9)


def test_directed_diffusion_resolves_wraparound_and_preserves_orientation_for_pairs():
    request = model(5, neighbours=True, end=0.001)
    request["site_types"]["A"].append("N")
    request["lattice"]["bonds"][0]["directed"] = True
    request["lattice"]["initial_overrides"] = {"4:a": "C", "0:a": "N"}
    rule = supplied("hop", [role("C", "*"), role("*", "C")], 2.0, 5.0)
    rule["orientation"] = "along"
    request["rules"] = [rule]
    result = run(request)
    assert result["rates"][0]["instance_count"] == 5
    assert result["replicas"][0]["starting_total_propensity_s_inv"] == 5.0
    window = result["windows"]["production"]
    assert find_pair(window, "C", "N")["probability"]["mean"] == 0.2
    assert find_pair(window, "N", "C")["probability"]["mean"] == 0.0
    request["lattice"]["bonds"].append({"basis": ["a", "a"], "offset": [-1], "directed": True})
    with pytest.raises(ValueError, match="periodic_image_alias"):
        run(request)


def test_blocks_truncation_compact_warm_read_and_cache_isolation():
    request = model(7, neighbours=True, seeds=(1, 3, 5), end=4, equilibrate=1)
    request["production_blocks"] = 6
    tolerance = {"coverage": 1.0, "pair_probability": 1.0, "tof_per_site_s": 2.0}
    _prepare.cache_clear()
    partial = run(
        request, stop_time_s=2.25, detail="compact", row_limit=1, sampling_tolerance=tolerance
    )
    assert partial["windows"]["production"]["sampling_status"] == "incomplete"
    assert partial["windows"]["production"]["block_sampling"]["status"] == "incomplete"
    assert _prepare.cache_info().misses == 1
    direct = run(request, detail="replicas", include_checkpoint=True, sampling_tolerance=tolerance)
    resumed = run(
        request,
        detail="replicas",
        checkpoint=partial["checkpoint"],
        include_checkpoint=True,
        sampling_tolerance=tolerance,
    )
    assert _prepare.cache_info().hits == 2
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]
    production = resumed["windows"]["production"]
    assert production["block_sampling"]["first_last_comparison"]["status"] == "within_tolerance"
    assert find_coverage(production, "C")["blocks"]["batch_mean_standard_error"] > 0
    for replica in resumed["replicas"]:
        blocks = replica["production_blocks"]
        assert sum(block["duration_s"] for block in blocks) == pytest.approx(3.0)
        total_flux = sum(block["event_fluxes"][0]["forward_events"]["mean"] for block in blocks)
        assert (
            total_flux
            == replica["windows"]["production"]["event_fluxes"][0]["forward_events"]["mean"]
        )
    compact = run(request, detail="compact", row_limit=1)
    assert compact["windows"]["production"]["row_counts"]["pairs"] == 4
    assert len(compact["windows"]["production"]["pairs"]) == 1
    compact["lattice"]["site_counts"]["A"] = 99
    compact["rates"][0]["provenance"]["source"] = "client mutation"
    reread = run(request, detail="compact", row_limit=1)
    assert reread["lattice"]["site_counts"]["A"] == 7
    assert reread["rates"][0]["provenance"]["source"] != "client mutation"
    request["rules"][0]["rate"]["forward_s_inv"] = 3.0
    assert run(request)["rates"][0]["forward_s_inv"] == 3.0


def test_size_study_checkpoints_and_absorbed_vs_unobserved_events():
    request = model(4, neighbours=True, seeds=(1, 2), end=12, equilibrate=2)
    study = {
        "larger": [{"shape": [8], "seeds": [9, 10]}, {"shape": [12], "seeds": [11, 12]}],
        "tolerance": {"coverage": 0.3, "pair_probability": 0.3, "tof_per_site_s": 0.5},
    }
    partial = run(request, detail="compact", size_study=study, budget=1)
    assert partial["status"] == "partial"
    assert partial["replicas"][0]["events_this_call"] == 1
    assert partial["finite_size"]["adjacent_comparisons"][0]["status"] == "incomplete"
    resumed = run(
        request, size_study=study, checkpoint=partial["checkpoint"], include_checkpoint=True
    )
    direct = run(request, size_study=study, include_checkpoint=True)
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["finite_size"] == direct["finite_size"]
    assert [case["site_count"] for case in direct["finite_size"]["cases"]] == [4, 8, 12]
    request["rules"][0]["rate"]["forward_s_inv"] = 0.0
    stopped = run(request, size_study=study)["windows"]["production"]
    assert stopped["sampling_status"] == "sampled"
    assert stopped["absorbed_at_window_start_count"] == 2
    assert stopped["event_fluxes"][0]["event_sampling"] == "zero_events"
    study["larger"][0]["seeds"] = [2, 9]
    with pytest.raises(ValueError, match="seeds_must_be_independent"):
        run(request, size_study=study)


def test_three_site_motifs_against_enumerated_finite_time_master_equation():
    document = model(seeds=range(48), end=50.0)
    document["lattice"] = {
        "mode": "explicit",
        "source": "triangle with pendant",
        "sites": [{"id": name, "site_type": "A", "initial": "*"} for name in "abcd"],
        "edges": [{"sites": list(pair)} for pair in ("ab", "ac", "bc", "cd")],
    }
    document["rules"] = [
        dict(
            supplied("triangle", [role("*", "C")] * 3, 2.0, 2.0, {"C3": -1}),
            edge_kind="nearest",
            motif="triangle",
        ),
        dict(
            supplied("chain", [role("*", "C")] * 3, 1.0, 1.0, {"C3": -1}),
            edge_kind="nearest",
            motif="open_chain",
        ),
    ]
    document["chemistry"] = {
        "source": "synthetic carbon inventory",
        "surface": {"C": {"formula": "C", "charge": 0}, "*": {"formula": "", "charge": 0}},
        "reservoirs": {"C3": {"formula": "C3", "charge": 0}},
    }
    result = run(document)
    assert result["chemical_balance"]["status"] == "checked"
    assert [row["instance_count"] for row in result["rates"]] == [1, 2]
    assert result["replicas"][0]["starting_total_propensity_s_inv"] == 4
    generator = np.array([[-4, 2, 1, 1], [2, -2, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]])
    augmented = np.block([[generator, np.eye(4)], [np.zeros((4, 4)), np.zeros((4, 4))]])
    residence = expm(50 * augmented)[0, 4:] / 50
    production = result["windows"]["production"]
    assert find_coverage(production, "C")["mean"] == pytest.approx(
        0.75 * sum(residence[1:]), abs=0.015
    )
    for event in production["event_fluxes"]:
        assert event["forward_events_per_s"]["mean"] == pytest.approx(2 * residence[0], abs=0.060)
    document["chemistry"]["reservoirs"]["C3"]["formula"] = "C2"
    with pytest.raises(ValueError, match="atom_or_charge_balance_failure:triangle:C"):
        run(document)


def test_triangle_role_permutation_and_periodic_winding():
    document = model(3, neighbours=True)
    document["rules"] = [
        dict(
            supplied("triangle", [role("*", "C")] * 3, 1.0, 1.0),
            edge_kind="nearest",
            motif="triangle",
        )
    ]
    with pytest.raises(ValueError, match="no_matching_lattice_sites"):
        run(document)
    document["lattice"]["shape"] = [4]
    document["lattice"]["basis"].extend(
        {"id": name, "site_type": "A", "initial": "*"} for name in ("b", "c")
    )
    document["lattice"]["bonds"] = [
        {"basis": list(pair), "offset": [0]} for pair in ("ab", "bc", "ca")
    ]
    assert run(document)["rates"][0]["instance_count"] == 4
    document["site_types"]["A"].append("N")
    document["rules"][0]["roles"][2] = role("*", "N")
    assert run(document)["rates"][0]["instance_count"] == 12
    document["lattice"]["bonds"][-1]["offset"] = [1]
    with pytest.raises(ValueError, match="no_matching_lattice_sites"):
        run(document)


def test_directed_open_chain_preserves_three_distinct_site_roles_and_reservoir_charge():
    document = model(end=0.001)
    document["site_types"] = {"A": ["*", "C"], "B": ["*", "N"], "X": ["L"]}
    document["lattice"] = {
        "mode": "explicit",
        "source": "three different sites",
        "sites": [
            {"id": name, "site_type": kind, "initial": state}
            for name, kind, state in (("a", "A", "C"), ("b", "B", "N"), ("x", "X", "L"))
        ],
        "edges": [{"sites": list(link), "directed": True} for link in ("ab", "bx")],
    }
    document["rules"] = [
        dict(
            supplied(
                "CN",
                [role("C", "*"), role("N", "*", "B"), role("L", "L", "X")],
                7.0,
                2.0,
                {"CN(g)": 1},
            ),
            edge_kind="nearest",
            motif="open_chain",
            orientation="along",
        )
    ]
    document["chemistry"] = {
        "source": "synthetic three-site reaction",
        "surface": {
            state: {"formula": formula, "charge": charge}
            for state, formula, charge in (
                ("*", "", 0),
                ("C", "C", 0),
                ("N", "N", -1),
                ("L", "", 0),
            )
        },
        "reservoirs": {"CN(g)": {"formula": "CN", "charge": -1}},
    }
    result = run(document)
    assert result["rates"][0]["instance_count"] == 1
    assert result["replicas"][0]["starting_total_propensity_s_inv"] == 7
    document["rules"][0]["orientation"] = "against"
    with pytest.raises(ValueError, match="no_matching_lattice_sites"):
        run(document)
    document["rules"][0]["orientation"] = "along"
    document["chemistry"]["reservoirs"]["CN(g)"]["charge"] = 0
    with pytest.raises(ValueError, match="atom_or_charge_balance_failure:CN:charge"):
        run(document)


def test_three_site_spectator_updates_equilibrium_and_rare_exposure_restart():
    document = interacting_ring(8, end=5.25, seeds=[1, 9])
    document["equilibration_s"] = 0.25
    document["production_blocks"] = 5
    document["rules"][-1]["roles"] = [role("C", "*"), role("N", "*"), role("C", "C")]
    document["rules"][-1]["motif"] = "open_chain"
    document["thermodynamics"]["equilibrium_state_grand_energies_ev"] = {
        "A": {"*": 0, "C": 0, "N": 0}
    }
    document["track_exposure"] = ["CN", "ads-C"]
    direct = run(document, include_checkpoint=True, detail="replicas")
    partial = run(document, stop_time_s=1.125)
    resumed = run(
        document,
        checkpoint=json.loads(json.dumps(partial["checkpoint"])),
        rate_update="full",
        include_checkpoint=True,
        detail="replicas",
    )
    assert direct["checkpoint"] == resumed["checkpoint"]
    assert direct["windows"] == resumed["windows"]
    assert direct["local_detailed_balance"]["equilibrium_state_function"] == "checked"
    for replica in resumed["replicas"]:
        totals = replica["windows"]["production"]["event_exposure"]
        for index, row in enumerate(totals):
            name = "mean_integrated_propensity_events_per_replica"
            assert row[name] == pytest.approx(
                sum(block["event_exposure"][index][name] for block in replica["production_blocks"])
            )
    document["thermodynamics"]["equilibrium_state_grand_energies_ev"]["A"]["C"] = 0.05
    with pytest.raises(ValueError, match="equilibrium_state_potential_mismatch"):
        run(document)


def test_zero_events_with_exposure_vs_ineligible_and_checkpoint_faults():
    document = model(3, seeds=[1, 3], end=10.0)
    document["site_types"]["A"].append("N")
    document["rules"] = [
        supplied("rare", [role("*", "C")], 1e-6, 0.0),
        supplied("unreachable", [role("N", "C")], 4.0, 0.0),
    ]
    document["track_exposure"] = ["rare", "unreachable"]
    completed = run(document)
    rare, unreachable = completed["windows"]["production"]["event_exposure"]
    assert rare["status"] == "exposed_without_event"
    assert rare["mean_integrated_propensity_events_per_replica"] == pytest.approx(3e-5)
    assert unreachable["status"] == "no_exposure"
    assert rare["window_event_probability"]["ci95"] == pytest.approx([0.0, 1 - 0.025**0.5])
    assert unreachable["window_event_probability"]["ci95"] is None
    assert all(r["absorbed_at_s"] is None for r in completed["replicas"])
    truncated = run(document, stop_time_s=0.125)["checkpoint"]
    invalid_hazard = copy.deepcopy(truncated)
    invalid_hazard["replicas"][0]["pending_hazard"] = None
    invalid_hazard.pop("payload_sha256")
    invalid_hazard["payload_sha256"] = digest(invalid_hazard)
    with pytest.raises(ValueError, match="checkpoint_missing_pending_hazard"):
        run(document, checkpoint=invalid_hazard)
    document["rules"][0]["rate"]["forward_s_inv"] = 2.0
    partial = run(document, budget=2)["checkpoint"]
    for field, value, diagnosis in [
        ("rng_increment", "1".zfill(32), "checkpoint_rng"),
        ("last_event_time_s", 0.0, "checkpoint_time"),
        ("residence", [[0.0] * 3] * 2, "residence_time_mismatch"),
    ]:
        invalid = copy.deepcopy(partial)
        invalid["replicas"][0][field] = value
        invalid.pop("payload_sha256")
        invalid["payload_sha256"] = digest(invalid)
        with pytest.raises(ValueError, match=diagnosis):
            run(document, checkpoint=invalid)


def test_product_selectivity_reservoir_signs_weights_and_block_error():
    document = model(24, seeds=range(12), end=12.0, equilibrate=2.0)
    document["production_blocks"] = 5
    document["rules"] = [
        supplied("feed", [role("*", "C")], 4.0, 0.0, {"feed": -1}),
        supplied("product-x", [role("C", "*")], 2.0, 0.0, {"x": 1}),
        supplied("product-y", [role("*", "C")], 0.0, 1.0, {"y": -2}),
    ]
    selection = {
        "basis": "gross_production",
        "products": {"x": 2.0, "y": 1.0},
        "source": "synthetic weighted molecules",
    }
    output = run(document, selectivity=selection, detail="replicas")
    production = output["windows"]["production"]
    flux = {row["reservoir"]: row for row in production["reservoir_fluxes"]}
    assert flux["x"]["produced_molecules_per_s"]["mean"] > 0.0
    assert flux["y"]["produced_molecules_per_s"]["mean"] > 0.0
    assert flux["feed"]["consumed_molecules_per_s"]["mean"] > 0.0
    assert flux["feed"]["produced_molecules_per_s"]["mean"] == 0.0
    assert flux["y"]["consumed_molecules_per_s"]["mean"] == 0.0
    assert flux["y"]["molecules_per_s"]["mean"] == flux["y"]["produced_molecules_per_s"]["mean"]
    products = production["selectivity"]["products"]
    x = flux["x"]["produced_molecules_per_s"]["mean"]
    y = flux["y"]["produced_molecules_per_s"]["mean"]
    assert products[0]["fraction"] == pytest.approx(2 * x / (2 * x + y))
    assert products[0]["fraction"] == pytest.approx(2 / 3, abs=0.04)
    assert sum(row["fraction"] for row in products) == pytest.approx(1)
    assert products[0]["standard_error"] > 0
    assert products[0]["blocks"]["batch_mean_standard_error"] > 0
    assert production["selectivity"]["defined_block_count"] == 5
    assert output["replicas"][0]["production_blocks"][0]["selectivity"]["status"] == "defined"
    assert "blocks" in flux["x"]["consumed_molecules_per_s"]
    assert (
        run(
            document,
            selectivity=dict(selection, basis="net_production", products={"feed": 1.0, "x": 1.0}),
        )["windows"]["production"]["selectivity"]["status"]
        == "net_consumption"
    )
    with pytest.raises(ValueError, match="selectivity_unknown_reservoirs:other"):
        run(document, selectivity=dict(selection, products={"feed": 1.0, "other": 1.0}))


def test_selectivity_before_first_event_stays_undefined_despite_available_exposure():
    document = model(end=1.0)
    document["production_blocks"] = 4
    document["rules"] = [
        supplied("x", [role("*", "C")], 1e-8, 0.0, {"x": 1}),
        supplied("y", [role("*", "C")], 1e-8, 0.0, {"y": 1}),
    ]
    document["track_exposure"] = ["x", "y"]
    selectivity = {"products": {"x": 1.0, "y": 1.0}, "source": "rare", "basis": "net_production"}
    summary = run(document, selectivity=selectivity)
    production = summary["windows"]["production"]
    assert production["selectivity"]["status"] == "zero_product_flux"
    assert production["selectivity"]["defined_block_count"] == 0
    assert all(
        row["fraction"] is None and row["blocks"] is None
        for row in production["selectivity"]["products"]
    )
    assert {row["status"] for row in production["event_exposure"]} == {"exposed_without_event"}
    assert summary["replicas"][0]["absorbed_at_s"] is None


def test_multisize_unequal_replica_count_checkpoint_partition_and_budgets():
    document = model(5, neighbours=True, seeds=[2, 7], end=3.0, equilibrate=0.5)
    document["production_blocks"] = 5
    document["track_exposure"] = ["adsorb"]
    study = {
        "larger": [{"shape": [8], "seeds": [11]}, {"shape": [12], "seeds": [17, 19, 29]}],
        "tolerance": {"coverage": 0.2, "pair_probability": 0.2, "tof_per_site_s": 0.5},
    }
    direct = run(document, size_study=study, include_checkpoint=True)
    before = run(document, size_study=study, stop_time_s=1.25, budget=1)
    next_part = run(document, size_study=study, budget=9, checkpoint=before["checkpoint"])
    resumed = run(
        document,
        size_study=study,
        checkpoint=json.loads(json.dumps(next_part["checkpoint"])),
        include_checkpoint=True,
        rate_update="full",
    )
    assert direct["checkpoint"] == resumed["checkpoint"]
    assert direct["finite_size"] == resumed["finite_size"]
    assert [case["production_samples"] for case in resumed["finite_size"]["cases"]] == [2, 1, 3]
    assert all(
        row["observables"]["coverage"]["uncertainty_evidence"]["status"] == "insufficient_replicas"
        for row in resumed["finite_size"]["adjacent_comparisons"]
    )

    checkpoint = direct["checkpoint"]
    swapped = copy.deepcopy(checkpoint)
    swapped["cases"].reverse()
    swapped["payload_sha256"] = digest(
        {key: value for key, value in swapped.items() if key != "payload_sha256"}
    )
    with pytest.raises(ValueError, match="size_checkpoint_case_identity_mismatch"):
        run(document, size_study=study, checkpoint=swapped)

    for field, message in (
        ("state", "state_inventory"),
        ("exposure", "exposure_block_partition"),
        ("residence", "residence_block_partition"),
    ):
        corrupt = copy.deepcopy(checkpoint)
        child = corrupt["cases"][1]
        replica = child["replicas"][0]
        if field == "state":
            replica["state"][0] = "C" if replica["state"][0] == "*" else "*"
        elif field == "exposure":
            replica["exposure"][2][0] += 0.02
        else:
            row = replica["residence"][2]
            index = int(row[1] > row[0])
            row[index] -= 0.001
            row[1 - index] += 0.001
        child["payload_sha256"] = digest(
            {key: value for key, value in child.items() if key != "payload_sha256"}
        )
        corrupt["payload_sha256"] = digest(
            {key: value for key, value in corrupt.items() if key != "payload_sha256"}
        )
        with pytest.raises(ValueError, match=message):
            run(document, size_study=study, checkpoint=corrupt)


def test_size_evidence_inconclusive_when_point_estimates_match_and_variance_is_large():
    def window(coverage, error):
        return {
            "replica_count": 6,
            "coverage": [
                {"site_type": "top", "state": "C", "mean": coverage, "standard_error": error},
            ],
            "pairs": [],
            "reservoir_fluxes": [],
        }

    tolerance = ReviewTolerance(coverage=0.02, pair_probability=0.02, tof_per_site_s=0.02)
    for left, right, error, expected in [
        (0.40, 0.40, 0.08, "inconclusive"),
        (0.40, 0.40, 0.001, "within_tolerance"),
        (0.40, 0.44, 0.002, "difference_exceeds_tolerance"),
        (0.40, 0.40, 0.0, "unresolved_variance"),
    ]:
        result = compare_windows(
            window(left, error), window(right, error), tolerance, independent=True
        )
        evidence = result["observables"]["coverage"]["uncertainty_evidence"]
        assert evidence["status"] == expected
        if "difference_interval95" in evidence:
            lower, upper = evidence["difference_interval95"]
            assert lower < right - left < upper


def test_selectivity_retains_contributions_from_inversely_scaled_weights():
    fractions, status = _fractions([1e200, 1e-130, 1e190], [1e-140, 1e200, 1e-120])
    assert status == "defined"
    assert fractions == pytest.approx([5e-11, 0.5, 0.5], rel=1e-10)


def test_rare_reaction_hit_interval_covers_killed_master_equation_probability():
    document = model(seeds=range(128), end=2.5, equilibrate=0.5)
    document["rules"] = [
        supplied("exchange", [role("*", "C")], 2.0, 1.0, {"feed": -1}),
        supplied("product", [role("C", "*")], 0.12, 0.0, {"product": 1}),
    ]
    document["track_exposure"] = ["product"]
    # The full generator prepares the ensemble, then removing the product
    # transition gives survival with no hit during the observation window.
    full = np.array([[-2.0, 2.0], [1.12, -1.12]])
    killed = full.copy()
    killed[1, 0] = 1.0
    p_no_hit = (expm(0.5 * full) @ expm(2.0 * killed))[0].sum()
    production = run(document)["windows"]["production"]
    probability = production["event_exposure"][0]["window_event_probability"]
    assert 0 < probability["hit_replicas"] < 128
    assert probability["ci95"][0] < 1 - p_no_hit < probability["ci95"][1]
    passage = production["event_exposure"][0]["first_passage"]
    for sample in passage["checkpoints"]:
        expected = 1 - (expm(0.5 * full) @ expm(sample["elapsed_s"] * killed))[0].sum()
        assert sample["probability"] == pytest.approx(expected, abs=0.06)


def test_waiting_times_track_absorption_and_survive_a_censored_restart():
    document = model(seeds=[1, 3, 7], end=3.0)
    document.update(production_blocks=6, track_exposure=["adsorb", "trap"])
    document["site_types"]["A"].append("T")
    document["rules"] = [
        supplied("adsorb", [role("*", "C")], 1.0, 0.0),
        supplied("trap", [role("*", "T")], 2.0, 0.0),
    ]
    partial = run(document, stop_time_s=0.05, detail="replicas")
    row = partial["replicas"][0]["windows"]["production"]["event_exposure"][0]
    assert row["first_passage"]["observation"] == {"status": "incomplete", "observed_s": 0.05}
    assert row["window_event_probability"]["estimate"] is None
    resumed = run(
        document, checkpoint=partial["checkpoint"], include_checkpoint=True, detail="replicas"
    )
    direct = run(document, include_checkpoint=True, detail="replicas")
    assert resumed["checkpoint"] == direct["checkpoint"]
    assert resumed["windows"] == direct["windows"]
    for replica in resumed["replicas"]:
        observations = [
            rule["first_passage"]["observation"]
            for rule in replica["windows"]["production"]["event_exposure"]
        ]
        assert {row["status"] for row in observations} == {"hit", "absorbed_without_hit"}
        assert (
            next(row["wait_s"] for row in observations if row["status"] == "hit")
            == replica["absorbed_at_s"]
        )
    invalid = copy.deepcopy(direct["checkpoint"])
    invalid["replicas"][0]["first_hits"][1][0] = 99.0
    invalid["payload_sha256"] = digest({k: v for k, v in invalid.items() if k != "payload_sha256"})
    with pytest.raises(ValueError, match="checkpoint_first_hit"):
        run(document, checkpoint=invalid)


def test_concurrent_checkpoint_failure_does_not_change_valid_replay():
    document = model(32, seeds=[1, 11], end=10.0)
    document.update(track_exposure=["adsorb"], production_blocks=4)
    good = run(document, budget=5)["checkpoint"]
    bad = copy.deepcopy(good)
    bad["replicas"][0]["first_hits"][1][0] = None
    bad["payload_sha256"] = digest({k: v for k, v in bad.items() if k != "payload_sha256"})
    with ThreadPoolExecutor(max_workers=2) as pool:
        valid = pool.submit(run, document, checkpoint=good, include_checkpoint=True)
        invalid = pool.submit(run, document, checkpoint=bad)
        with pytest.raises(ValueError, match="checkpoint_first_hit"):
            invalid.result()
        finished = valid.result()
    direct = run(document, include_checkpoint=True)
    assert finished["checkpoint"] == direct["checkpoint"]
    assert finished["windows"] == direct["windows"]


def test_paired_selectivity_accounts_for_shared_flux_and_withholds_unresolved_denominator():
    rows = [[value, 2 * value] for value in (1.0, 4.0, 8.0, 16.0, 32.0, 64.0, 90.0, 120.0)]
    evidence = paired_ratio_evidence(rows, [1, 1], [1 / 3, 2 / 3])
    assert evidence[0]["status"] == "bounded"
    assert evidence[0]["standard_error_ignoring_product_covariance"] > 0.1
    assert evidence[0]["paired_standard_error"] < 1e-14
    assert evidence[0]["ci95"] == pytest.approx([1 / 3, 1 / 3], abs=1e-13)
    assert evidence[0]["covariance_effect_on_standard_error"] == pytest.approx(
        -evidence[0]["standard_error_ignoring_product_covariance"]
    )
    unresolved = paired_ratio_evidence(
        [[0.0, 0.0], [3e-260, 9e-260], [0.0, 0.0]], [1, 1], [0.25, 0.75]
    )
    assert unresolved[0]["status"] == "denominator_unresolved"
    assert unresolved[0]["ci95"] is None
    assert paired_ratio_evidence([[1, 2]], [1, 1], [1 / 3, 2 / 3]) is None


def test_paired_selectivity_keeps_invariant_total_with_anticorrelated_products():
    rows = [[0.001 * i, 0.001 * (10 - i)] for i in range(1, 10)]
    small = 1e-240
    scaled = [[value * small for value in row] for row in rows]
    evidence = paired_ratio_evidence(scaled, [1, 1], [0.5, 0.5])
    for row in evidence:
        assert row["status"] == "bounded"
        assert row["ci95"][0] + row["ci95"][1] == pytest.approx(1.0, abs=1e-12)
        assert row["covariance_effect_on_standard_error"] > 0
        assert row["paired_standard_error"] == pytest.approx(math.sqrt(7.5 / 9) / 10)


def test_selectivity_across_periodic_sizes_retains_paired_replica_evidence():
    document = model(12, seeds=range(8), end=27, equilibrate=3)
    document["production_blocks"] = 4
    document["rules"] = [
        supplied("adsorb", [role("*", "C")], 4, 0, {"feed": -1}),
        supplied("p", [role("C", "*")], 2, 0, {"P": 1}),
        supplied("q", [role("C", "*")], 1, 0, {"Q": 1}),
    ]
    selectivity = {
        "products": {"P": 1, "Q": 1},
        "basis": "gross_production",
        "source": "branching competition",
    }
    study = {
        "larger": [{"shape": [24], "seeds": list(range(8, 16))}, {"shape": [30], "seeds": [17]}],
        "tolerance": {
            "coverage": 0.2,
            "pair_probability": 0.2,
            "tof_per_site_s": 0.5,
            "selectivity": 0.15,
        },
    }
    result = run(document, size_study=study, selectivity=selectivity, include_checkpoint=True)
    phase = result["windows"]["production"]["selectivity"]["products"][0]
    assert phase["fraction"] == pytest.approx(2 / 3, abs=0.035)
    assert phase["paired_flux_uncertainty"]["ci95"] is not None
    assert phase["paired_block_flux_uncertainty"]["ci95"] is not None
    sufficient, missing = result["finite_size"]["adjacent_comparisons"]
    assert (
        sufficient["observables"]["selectivity"]["uncertainty_evidence"]["status"]
        == "within_tolerance"
    )
    assert (
        missing["observables"]["selectivity"]["uncertainty_evidence"]["status"]
        == "insufficient_replicas"
    )


def test_competing_absorbing_products_match_small_master_equation():
    document = model(8, seeds=range(32), end=1.6)
    document["site_types"]["A"].extend(["P", "Q"])
    document["rules"] = [
        supplied("load", [role("*", "C")], 1.3, 0.3),
        supplied("p", [role("C", "P")], 0.7, 0, {"p": 1}),
        supplied("q", [role("C", "Q")], 0.35, 0, {"q": 1}),
    ]
    document["track_exposure"] = ["p", "q"]
    selection = {
        "products": {"p": 1, "q": 1},
        "basis": "net_production",
        "source": "branching test",
    }
    generator = np.array([[-1.3, 1.3, 0, 0], [0.3, -1.35, 0.7, 0.35], [0, 0, 0, 0], [0, 0, 0, 0]])
    quadrature = np.block([[generator, np.eye(4)], [np.zeros((4, 4)), np.zeros((4, 4))]])
    exact = expm(quadrature * 1.6)[0, 4:] / 1.6
    result = run(document, selectivity=selection)
    output = result["windows"]["production"]
    for state, target in zip(("*", "C", "P", "Q"), exact, strict=True):
        assert find_coverage(output, state)["mean"] == pytest.approx(target, abs=0.045)
    assert output["selectivity"]["products"][0]["fraction"] == pytest.approx(2 / 3, abs=0.09)
    assert expm(generator * 100)[0, 2:] == pytest.approx([2 / 3, 1 / 3])
    single_no_hit = 1 - expm(generator * 1.6)[0, 2]
    actual = output["event_exposure"][0]["window_event_probability"]["estimate"]
    assert actual == pytest.approx(1 - single_no_hit**8, abs=0.12)


def test_directional_competing_incidence_matches_two_causes_and_absorption():
    document = model(seeds=range(128), end=3, equilibrate=0.25)
    document["production_blocks"] = 4
    document["site_types"]["A"].extend(["P", "Q"])
    document["rules"] = [
        supplied("p", [role("*", "P")], 2, 0, {"p": 1}),
        supplied("q", [role("Q", "*")], 0, 1, {"q": -1}),
        supplied("trap", [role("*", "C")], 1, 0),
    ]
    diagnostics = {
        "competition": {
            "channels": {
                "P": {"rule_id": "p", "direction": "forward"},
                "Q": {"rule_id": "q", "direction": "reverse"},
            }
        }
    }
    paused = run(document, budget=1, stop_time_s=0.3, diagnostics=diagnostics, detail="replicas")
    partial_production = paused["windows"]["production"]["competition"]
    assert partial_production["status"] == "incomplete"
    assert all("cumulative_incidence" not in row for row in partial_production["channels"])
    before_window = run(document, stop_time_s=0.01, diagnostics=diagnostics)
    unknown = before_window["windows"]["production"]["competition"]
    assert unknown["risk_set_at_start"] is None
    assert unknown["risk_set_unknown_replica_count"] > 0
    window_origin = copy.deepcopy(diagnostics)
    window_origin["competition"]["origin"] = "window"
    reset = run(document, stop_time_s=0.01, diagnostics=window_origin)
    assert reset["windows"]["production"]["competition"]["risk_set_at_start"] == 128
    resumed = run(
        document,
        checkpoint=json.loads(json.dumps(paused["checkpoint"])),
        diagnostics=diagnostics,
        detail="replicas",
        include_checkpoint=True,
    )
    direct = run(document, diagnostics=diagnostics, detail="replicas", include_checkpoint=True)
    assert resumed["checkpoint"] == direct["checkpoint"]
    result = direct["windows"]["production"]["competition"]
    assert result["outcomes"]["prior_hit"] > 0
    assert result["outcomes"]["absorbed_without_hit"] > 0
    assert result["channels"][1]["direction"] == "reverse"
    # Prior absorbing traps remain in the never-hit risk set.
    risk = (1 + 3 * math.exp(-1)) / 4
    p = 0.5 * (math.exp(-1) - math.exp(-12)) / risk
    assert result["channels"][0]["cumulative_incidence"][-1]["probability"] == pytest.approx(
        p, abs=0.13
    )
    assert sum(result["outcomes"].values()) == 128


def test_multisize_competition_rejects_partial_child_and_preserves_original_checkpoint():
    document = model(8, neighbours=True, seeds=[1, 4], end=30)
    diagnostics = {
        "competition": {
            "channels": {
                "arrive": {"rule_id": "adsorb", "direction": "forward"},
                "depart": {"rule_id": "adsorb", "direction": "reverse"},
            }
        }
    }
    study = {
        "larger": [{"shape": [12], "seeds": [2, 5]}],
        "tolerance": {"coverage": 0.1, "pair_probability": 0.1, "tof_per_site_s": 0.5},
    }
    partial = run(document, diagnostics=diagnostics, budget=1, size_study=study)
    complete = run(document, diagnostics=diagnostics, size_study=study, include_checkpoint=True)
    old = partial["checkpoint"]
    broken = copy.deepcopy(old)
    broken["cases"][1]["replicas"][0].pop("diagnostics")
    broken["payload_sha256"] = digest({k: v for k, v in broken.items() if k != "payload_sha256"})
    with pytest.raises(
        ValueError,
        match=r"size_case_failed:index=1:shape=\[12\]:lattice_checkpoint_integrity_mismatch",
    ):
        run(document, size_study=study, checkpoint=broken, diagnostics=diagnostics)
    recovered = run(
        document, size_study=study, checkpoint=old, diagnostics=diagnostics, include_checkpoint=True
    )
    assert recovered["checkpoint"] == complete["checkpoint"]
    assert recovered["finite_size"] == complete["finite_size"]


def test_parallel_first_paths_differ_from_reversible_production_selectivity():
    document = model(seeds=range(96), end=30, equilibrate=4)
    document["production_blocks"] = 4
    document["rules"] = [
        supplied("a", [role("*", "C")], 2, 1, {"P": -1}),
        supplied("b", [role("*", "C")], 1, 5, {"Q": -1}),
        supplied("c", [role("*", "C")], 1, 2, {"P": -1}),
    ]
    for rule in document["rules"]:
        rule["pathway"] = rule["id"]
    duplicate = copy.deepcopy(document)
    duplicate["rules"][-1]["pathway"] = "a"
    with pytest.raises(ValueError, match="duplicate_lattice_transition:a:c"):
        run(duplicate)
    duplicate["rules"][0].pop("pathway")
    with pytest.raises(ValueError, match="duplicate_lattice_transition:a:c"):
        run(duplicate)
    document["chemistry"] = {
        "source": "carbon conservation",
        "surface": {"*": {"formula": "", "charge": 0}, "C": {"formula": "C", "charge": 0}},
        "reservoirs": {"P": {"formula": "C", "charge": 0}, "Q": {"formula": "C", "charge": 0}},
    }
    selection = {"products": {"P": 1, "Q": 1}, "basis": "gross_production", "source": "carbon"}
    diagnostics = {
        "competition": {
            "channels": {
                "P": [
                    {"rule_id": "a", "direction": "forward"},
                    {"rule_id": "c", "direction": "forward"},
                ],
                "Q": {"rule_id": "b", "direction": "forward"},
            }
        }
    }
    result = run(document, diagnostics=diagnostics, selectivity=selection, detail="replicas")
    assert result["chemical_balance"]["status"] == "checked"
    first_p, _ = result["windows"]["equilibration"]["competition"]["channels"]
    assert first_p["cumulative_incidence"][0]["probability"] == pytest.approx(
        0.75 * (1 - math.exp(-4)), abs=0.13
    )
    production = result["windows"]["production"]
    assert production["competition"]["outcomes"] == {"prior_hit": 96}
    assert production["competition"]["channels"][0]["events_after_first_in_window"] > 100
    assert production["selectivity"]["products"][0]["fraction"] == pytest.approx(3 / 8, abs=0.035)
    assert find_coverage(production, "C")["mean"] == pytest.approx(1 / 3, abs=0.025)
    for replica in result["replicas"]:
        net = sum(
            row["forward_events"]["mean"] - row["reverse_events"]["mean"]
            for window in replica["windows"].values()
            for row in window["event_fluxes"]
        )
        assert net == int(replica["site_state"]["0:a"] == "C")
    diagnostics["competition"]["origin"] = "window"
    restarted = run(document, diagnostics=diagnostics)["windows"]["production"]["competition"]
    assert restarted["risk_set_at_start"] == 96
    assert restarted["outcomes"] == {"hit": 96}


def test_directed_coordination_conditions_on_occupied_sites_and_pages():
    document = model(2, seeds=[2, 4])
    document["lattice"].update(
        basis=[
            {"id": "t", "site_type": "top", "initial": "C"},
            {"id": "b", "site_type": "bridge", "initial": "*"},
        ],
        bonds=[{"basis": ["t", "b"], "offset": [1], "directed": True}],
        initial_overrides={"0:b": "N"},
    )
    document["site_types"] = {"top": ["*", "C"], "bridge": ["*", "N"]}
    document["rules"] = [supplied("blocked", [role("*", "C", "top")], 0, 0)]

    def probe(orientation, central, cs, neighbor, ns):
        return {
            "orientation": orientation,
            "central_site_type": central,
            "central_state": cs,
            "neighbor": {"site_type": neighbor, "state": ns, "edge_kind": "nearest"},
        }

    diagnostics = {
        "coordination": [
            probe("outgoing", "top", "C", "bridge", "N"),
            probe("incoming", "bridge", "N", "top", "C"),
            probe("outgoing", "top", "*", "bridge", "N"),
            probe("outgoing", "bridge", "N", "top", "C"),
        ]
    }
    _prepare.cache_clear()
    first = run(document, stop_time_s=0.5, diagnostics=diagnostics)
    summary = run(
        document, diagnostics=diagnostics, checkpoint=first["checkpoint"], include_checkpoint=True
    )
    window = summary["windows"]["production"]
    assert summary["lattice"]["directed_edge_count"] == 2
    assert [row["mean_neighbors_per_occupied_central_site"] for row in window["coordination"]] == [
        0.5,
        1,
        None,
        0,
    ]
    assert [row["status"] for row in window["coordination"]] == [
        "sampled",
        "sampled",
        "no_central_exposure",
        "no_matching_edges",
    ]
    assert window["coordination"][0]["connected_correlation"]["mean"] == 0
    page = run(
        document,
        diagnostics=diagnostics,
        detail="compact",
        row_limit=2,
        row_offset=2,
        checkpoint=summary["checkpoint"],
    )
    paged = page["windows"]["production"]
    assert paged["row_counts"]["coordination"] == 4
    for table in ("coverage", "pairs", "coordination"):
        assert paged[table] == window[table][2:4]
    edited = copy.deepcopy(document)
    edited["lattice"]["initial_overrides"]["0:b"] = "*"
    assert (
        run(edited, diagnostics=diagnostics)["windows"]["production"]["coordination"][0][
            "mean_neighbors_per_occupied_central_site"
        ]
        == 0
    )
    assert _prepare.cache_info().misses == 1
    assert run(document, diagnostics=diagnostics)["windows"] == summary["windows"]
    with pytest.raises(ValueError, match="lattice_checkpoint_model_mismatch"):
        run(edited, diagnostics=diagnostics, checkpoint=first["checkpoint"])
    edited["lattice"]["initial_overrides"] = {"9:b": "*"}
    with pytest.raises(ValueError, match="unknown_initial_override_site"):
        run(edited, diagnostics=diagnostics)
    document["lattice"]["bonds"].append({"basis": ["t", "b"], "offset": [-1], "directed": True})
    with pytest.raises(ValueError, match="duplicate_edge_or_periodic_image_alias"):
        run(document, diagnostics=diagnostics)


def test_local_flux_matches_pre_event_spectator_and_reports_selectivity_share():
    document = model(9, neighbours=True, seeds=[1, 5], end=5)
    document["production_blocks"] = 4
    document["lattice"]["initial_overrides"] = {"0:a": "C", "1:a": "N", "2:a": "N"}
    document["site_types"]["A"].append("N")
    document["rules"] = [
        supplied("take", [role("C", "*")], 100.0, 0.0, {"p": 1}),
        supplied("empty", [role("C", "N")], 0.0, 0.0, {"q": 1}),
    ]
    diagnostics = {
        "local_flux": [
            {
                "channel": {"rule_id": "take", "direction": "forward"},
                "neighbor": {"site_type": "A", "state": "N", "edge_kind": "nearest"},
            }
        ]
    }
    selectivity = {"products": {"p": 1, "q": 1}, "basis": "gross_production", "source": "test"}
    output = run(document, diagnostics=diagnostics, selectivity=selectivity, detail="replicas")
    window = output["windows"]["production"]
    [row] = window["local_flux"]
    assert row["matched_events"] == row["directional_events"] == 2
    assert row["matched_reservoir_exchange_molecules_per_s"] == {"p": 0.2}
    assert row["selectivity_product_flux_contributions"][0]["fraction_of_product_flux"] == 1
    assert row["selectivity_product_flux_contributions"][1]["fraction_of_product_flux"] is None
    assert row["production_block_correlation"]["paired_block_count"] == 8
    assert row["active_site_contributions"][0]["allocated_events_per_site_s"] == pytest.approx(
        0.2 / 9
    )
    assert [sum(replica["matched_events"]) for replica in row["replica_blocks"]] == [1, 1]
    assert [len(replica["neighbor_state_coverage"]) for replica in row["replica_blocks"]] == [4, 4]

    document["rules"][0]["rate"]["forward_s_inv"] = 0.2
    sparse = run(document, diagnostics=diagnostics, selectivity=selectivity)["windows"][
        "production"
    ]
    assert sparse["selectivity"]["products"][0]["mean_flux_molecules_per_s"] == 0.1
    assert (
        sparse["selectivity"]["products"][0]["paired_flux_uncertainty"]["status"]
        == "denominator_unresolved"
    )
    [row] = sparse["local_flux"]
    assert row["matched_events"] == 1
    assert row["selectivity_product_flux_contributions"][0]["fraction_of_product_flux"] is None


def test_rate_study_samples_distinct_barriers_with_common_and_independent_streams():
    network = _open_input()
    document = model(16, seeds=[1, 2, 3, 4], end=10, equilibrate=1)
    document["network"] = dict(
        document=network,
        source="base",
        evidence_kind="synthetic",
        site_type_pools={"A": "site_pool"},
    )
    document["rules"][0]["rate"] = dict(
        mode="open_network", ts="ts-ads", factor_per_assignment=1, mapping_source="one per site"
    )
    moved = copy.deepcopy(network)
    moved["species"]["C"]["g_ev"] = 0.02
    controls = {
        "seed_design": "common",
        "site_type": "A",
        "state": "C",
        "samples": {
            "same_a": {"network": network, "source": "raw sample A"},
            "same_b": {"network": network, "source": "raw sample B"},
            "different": {"network": moved, "source": "raw sample C"},
        },
    }
    partial = run(document, rate_study=controls, budget=2)
    assert partial["status"] == "partial"
    assert partial["rate_study"]["variation"] is None
    result = run(document, rate_study=controls, checkpoint=partial["checkpoint"])
    variation = result["rate_study"]["variation"]
    assert variation["estimated_parameter_variance"] > 0
    identical = next(
        row for row in variation["sample_comparisons"] if row["samples"] == ["same_a", "same_b"]
    )
    assert identical["trajectory_standard_error_of_difference"] == 0
    assert identical["trajectory_correlation"] == pytest.approx(1)
    controls["seed_design"] = "independent"
    for index, row in enumerate(controls["samples"].values()):
        row["seeds"] = list(range(index * 4 + 10, index * 4 + 14))
    independent = run(document, rate_study=controls)["rate_study"]["variation"]
    assert all(row["trajectory_correlation"] is None for row in independent["sample_comparisons"])
    controls["samples"]["same_b"]["seeds"] = controls["samples"]["same_a"]["seeds"]
    with pytest.raises(ValueError, match="disjoint_seed_sets"):
        run(document, rate_study=controls)


def test_rate_study_crossed_sizes_incremental_and_corrupt_child_recovery():
    network = _open_input()
    document = model(4, neighbours=True, seeds=[1, 2, 3], end=6)
    document["network"] = dict(
        document=network,
        source="base",
        evidence_kind="synthetic",
        site_type_pools={"A": "site_pool"},
    )
    document["rules"][0]["rate"] = {
        "mode": "open_network",
        "ts": "ts-ads",
        "factor_per_assignment": 1,
        "mapping_source": "unit",
    }
    document["rules"].append(supplied("off", [role("C", "*"), role("*", "C")], 0, 0))
    document["track_exposure"] = ["off", "adsorb"]
    modified = copy.deepcopy(network)
    modified["species"]["C"]["g_ev"] = 0.025
    study = {
        "seed_design": "common",
        "site_type": "A",
        "state": "C",
        "exposure_rule": "adsorb",
        "samples": {
            "a": {"network": network, "source": "a"},
            "b": {"network": modified, "source": "b"},
        },
        "advance_samples": ["a"],
    }
    sizes = {
        "larger": [{"shape": [6], "seeds": [4, 5, 6]}],
        "tolerance": {"coverage": 0.1, "pair_probability": 0.1, "tof_per_site_s": 1},
    }
    first = run(document, rate_study=study, size_study=sizes)
    assert first["status"] == "partial"
    assert first["rate_study"]["sizes"][1]["samples"][1]["status"] == "pending"
    corrupted = copy.deepcopy(first["checkpoint"])
    corrupted["cases"]["a"]["children"][1]["replicas"][0]["rng_state"] = "bad"
    corrupted["payload_sha256"] = digest(
        {k: v for k, v in corrupted.items() if k != "payload_sha256"}
    )
    study["advance_samples"] = ["b"]
    with pytest.raises(ValueError, match="sample=a:size=1"):
        run(document, rate_study=study, size_study=sizes, checkpoint=corrupted)
    resumed = run(
        document,
        rate_study=study,
        size_study=sizes,
        checkpoint=first["checkpoint"],
        include_checkpoint=True,
    )
    study.pop("advance_samples")
    direct = run(document, rate_study=study, size_study=sizes, include_checkpoint=True)
    assert resumed["checkpoint"] == direct["checkpoint"]
    for replay, full in zip(
        resumed["rate_study"]["sizes"], direct["rate_study"]["sizes"], strict=True
    ):
        assert replay["variation"] == full["variation"]
        assert replay["samples"][0]["events_this_call"] == 0
        assert all(sample["exposure_status"] == "exposed" for sample in replay["samples"])
    study["exposure_rule"] = "off"
    zero = run(document, rate_study=study, size_study=sizes)["rate_study"]["sizes"]
    assert all(
        row["uncertainty_status"] == "zero_exposure" and row["variation"] is None for row in zero
    )
    study.update(seed_design="independent", exposure_rule="adsorb")
    study["samples"]["a"].update(seeds=[21, 22], larger_seeds=[[23, 24]])
    study["samples"]["b"].update(seeds=[31, 32], larger_seeds=[[33, 34]])
    independent = run(document, rate_study=study, size_study=sizes)
    assert all(
        row["variation"]["sample_comparisons"][0]["trajectory_correlation"] is None
        for row in independent["rate_study"]["sizes"]
    )


@pytest.mark.parametrize("pair_ev", [0.0, -0.018])
def test_periodic_heterogeneous_chain_matches_two_state_master_equation(pair_ev):
    request = model(seeds=range(24), end=2.0, equilibrate=0.2)
    request["lattice"].update(
        shape=[16],
        basis=[
            {"id": name, "site_type": name, "initial": "*"} for name in ("top", "bridge", "aux")
        ],
        bonds=[
            {"basis": ["top", "bridge"], "offset": [0], "directed": True},
            {"basis": ["bridge", "aux"], "offset": [1], "directed": True},
        ],
    )
    request["site_types"] = {"top": ["*", "C"], "bridge": ["*", "N"], "aux": ["*"]}
    rule = supplied(
        "pair",
        [role("*", "C", "top"), role("*", "N", "bridge"), role("*", "*", "aux")],
        2.0,
        1.0,
        {"CN": -1},
    )
    thermal_ev = Boltzmann * 300.0 / elementary_charge
    rule.update(
        edge_kind="nearest",
        motif="open_chain",
        orientation="along",
        local_balance={"delta_omega_ev": -thermal_ev * math.log(2), "source": "analytic"},
    )
    request["rules"] = [rule]
    request["thermodynamics"] = {
        "temperature_k": 300.0,
        "reference_state": "analytic",
        "source": "two-level system",
        "pair_energies": [
            {
                "edge_kind": "nearest",
                "energy_ev": pair_ev,
                "endpoints": [
                    {"site_type": "top", "state": "C"},
                    {"site_type": "bridge", "state": "N"},
                ],
            }
        ],
    }
    result = run(request)
    forward = 2.0 * math.exp(-0.5 * pair_ev / thermal_ev)
    reverse = math.exp(0.5 * pair_ev / thermal_ev)
    total = forward + reverse
    expected = (
        forward / total * (1 - (math.exp(-0.2 * total) - math.exp(-2.0 * total)) / (1.8 * total))
    )
    window = result["windows"]["production"]
    assert result["rates"][0]["instance_count"] == 16
    assert result["local_detailed_balance"]["max_abs_log_residual"] < 1e-12
    assert find_coverage(window, "C", "top")["mean"] == pytest.approx(expected, abs=0.025)
    assert find_pair(window, "C", "N", "top", "bridge")["probability"]["mean"] == pytest.approx(
        find_coverage(window, "C", "top")["mean"], abs=1e-12
    )
