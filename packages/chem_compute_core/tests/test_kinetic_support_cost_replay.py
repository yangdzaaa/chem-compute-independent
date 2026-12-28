"""Test replay support, rate direction and accounting for synthetic path inputs."""

import math
from copy import deepcopy

import pytest
from _mcp_test_helpers import skill_example
from chem_compute_campaign.kinetics_inference import bind_inference_document
from chem_compute_campaign.kinetics_inference_forward import prepare
from chem_compute_campaign.kinetics_inference_replay import extrapolation
from scipy.constants import Boltzmann, Planck, elementary_charge
from test_kinetic_replay_boundaries import COST, TOOL, example
from test_kinetic_replay_boundaries import invoke as invoke
from test_kinetic_replay_boundaries import run as run
from test_periodic_neb_handoff import network, receipt


def supported_fit():
    request = example("correlated_adsorption")
    request["max_forward_solves"] = 750
    doc = request["document"]
    doc["parameters"][0].update(initial_ev=0, lower_ev=-0.02, upper_ev=0.02)
    template = doc["conditions"].pop()
    rate = Boltzmann * 300 / Planck * math.exp(-0.77 * elementary_charge / (Boltzmann * 300))
    for key, activity, times in (
        ("lo", 0.5, [0.25, 1.0]), ("hi", 1.5, [0.25, 1.0]),
        ("within", 1.0, [0.3, 0.8]), ("early", 1.1, [0.01, 1.0]),
    ):
        row = deepcopy(template)
        row.update(id=key, group=key, partition="training" if key in {"lo", "hi"} else "holdout")
        row["network"]["species"]["CO"]["activity"] = activity
        for obs, end in zip(row["observations"], times, strict=True):
            obs["time"]["end_s"] = end
            obs["value"] = -activity / (1 + activity) * math.expm1(-rate * (1 + activity) * end)
        doc["conditions"].append(row)
    doc["settings"] = dict(
        starts=1, max_nfev_per_start=12, bootstrap_replicates=3, bootstrap_method="condition_groups",
        holdout_intervals=True,
        sample_replay=dict(
            condition_ids=["within", "early"], max_samples=2, max_holdout_weighted_rmse=1.0,
            require_training_marginal_support=True,
        ),
    )
    return request


def test_replay_compares_each_observation_with_all_training_times(run):
    request = supported_fit()
    result = run(request)
    assert result["status"] == "converged"
    assert result["parameter_values_ev"]["barrier"] == pytest.approx(0, abs=1e-8)
    assert result["independent_validation"]["metrics"]["weighted_rmse"] < 1e-5
    cases = result["sample_replay"]["conditions"]
    assert cases["within"]["sample_count"] == 2
    assert cases["within"]["extrapolation"]["status"] == "within_marginal_training_ranges"
    assert all(x["forward"]["status"] == "evaluated" for x in cases["within"]["samples"])
    assert cases["early"]["sample_count"] == 0
    assert cases["early"]["extrapolation"]["outside"]["observation_end_s"] == {
        "value": 0.01, "training_range": [0.25, 1.0],
    }
    # A revision can show extrapolations, but must keep the out-of-domain evidence.
    revised = deepcopy(request)
    revised["checkpoint"] = result["checkpoint"]
    revised["document"]["output"]["reuse_unchanged_fit_units"] = True
    revised["document"]["settings"]["sample_replay"]["require_training_marginal_support"] = False
    updated = run(revised)
    assert updated["reused_revision_units"] > 0
    early = updated["sample_replay"]["conditions"]["early"]
    assert early["extrapolation"] == cases["early"]["extrapolation"]
    assert early["sample_count"] == 2


def test_tiny_site_pool_and_short_times_remain_distinct_axes():
    doc = supported_fit()["document"]
    for row in doc["conditions"]:
        net = row["network"]
        capacity = 8e-14 if row["id"] == "within" else 1e-14
        net["pools"]["M"] = net["initial"]["*"] = capacity
        for obs in row["observations"]:
            obs["time"]["end_s"] *= 1e-14
    prepared = prepare(bind_inference_document(doc)[0])
    train = [prepared["lo"], prepared["hi"]]
    outside = extrapolation(prepared["within"], train)["outside"]
    assert set(outside) == {"initial/*", "pools/M"}
    assert outside["pools/M"] == {"training_range": [1e-14, 1e-14], "value": 8e-14}
    early = prepared["early"]
    assert extrapolation(early, train)["outside"]["observation_end_s"]["value"] == 1e-16
    # A spatial window has its own horizon, independent of the fitting samples.
    assert not extrapolation(early, train, observation_end_s=5e-15)["outside"]
    late = extrapolation(early, train, observation_end_s=2e-14)
    assert late["outside"]["observation_end_s"]["value"] == 2e-14


def test_replay_distinguishes_unit_finite_activity_from_actual_inventory(run):
    request = supported_fit()
    doc = request["document"]
    k = Boltzmann * 300 / Planck * math.exp(-0.77 * elementary_charge / (Boltzmann * 300))
    for condition in doc["conditions"]:
        net = condition["network"]
        a = net["species"]["CO"]["activity"]
        for product in ("B", "C"):
            net["species"][product] = dict(net["species"]["CO"], activity=0.0)
            net["steps"].append(dict(
                net["steps"][0], ts=product, reactants={"X*": 1}, products={"*": 1, product: 1},
            ))
        for obs in condition["observations"]:
            # Desorption plus two irreversible exits into empty product reservoirs.
            obs["value"] = -a / (3 + a) * math.expm1(-k * (3 + a) * obs["time"]["end_s"])
    replay = doc["settings"]["sample_replay"]
    replay.update(condition_ids=["within"], require_training_marginal_support=False, lattice=dict(
        condition_id="within", site_type_pools={"A": "M"}, event_budget=1,
        selectivity=dict(products={"B": 1, "C": 1}, basis="net_production", source="synthetic"),
        document=dict(
            lattice=dict(mode="periodic", source="synthetic", shape=[64], periodic=[True],
                         basis=[dict(id="a", site_type="A", initial="*")], bonds=[]),
            site_types={"A": ["*", "X*"]}, seeds=[1, 3], equilibration_s=0, end_time_s=1,
            inventory={"CO": dict(initial_amount=1, amount_per_activity=2, source="finite feed")},
            rules=[dict(
                id=ts, roles=[dict(site_type="A", before=before, after=after)],
                rate=dict(mode="open_network", ts=ts, factor_per_assignment=1, mapping_source="unit"),
            ) for ts, before, after in (("ads", "*", "X*"), ("B", "X*", "*"), ("C", "X*", "*"))],
        ),
    ))
    result = run(request)
    row = result["sample_replay"]["conditions"]["within"]
    sample = row["samples"][0]["lattice"]
    assert sample["status"] == "partial"
    assert sample["rate_context"]["reservoir_boundary"] == "finite_inventory"
    assert sample["inventory_model"]["reservoirs"]["CO"]["amount_per_activity"] == 2
    assert sample["effective_rates"][0]["replaced_reference_activities"] == {"CO": 1}
    assert sample["rate_ratio_checks"][0]["rate_basis"].startswith("unit_finite_activity")
    for snapshot in sample["inventory_by_replica"].values():
        assert snapshot["inventory"] == {"CO": 0}
        assert snapshot["inventory_cumulative_exchange"] == {"CO": -1}
    replay["require_training_marginal_support"] = True
    request["checkpoint"] = result["checkpoint"]
    doc["output"]["reuse_unchanged_fit_units"] = True
    strict = run(request)["sample_replay"]["conditions"]["within"]
    assert strict["lattice_extrapolation"]["unassessed"] == ["inventory/CO"]
    assert strict["extrapolation"]["status"] == "within_marginal_training_ranges"
    assert strict["sample_count"] == 2
    for s in strict["samples"]:
        assert s["forward"]["status"] == "evaluated"
        assert s["lattice"]["status"] == "withheld_outside_or_unassessed_training_support"


def test_stiff_skill_runs_without_replacing_species_or_rates(run):
    result = run(example("stiff-steady-review"))
    assert result["pool_totals"] == pytest.approx({"M": 1, "fast": 1}, abs=1e-10)
    review = result["steady_review"]
    assert review["same_conservation_class"] and not review["uniqueness_proven"]
    roots = (0.04, 0.22, 0.60)
    for row, root in zip(review["starts"], roots, strict=True):
        assert row["coverage"]["X*"] == pytest.approx(root, abs=1e-7)
        derivative = -math.prod(root - other for other in roots if other != root)
        assert row["stability"]["dominant_real_eigenvalue_s_inv"] == pytest.approx(derivative, abs=1e-7)


def test_incomplete_accounting_keeps_finite_lower_bound():
    from chem_compute_campaign.historical_cost import _summary
    from chem_compute_campaign.paired_screening import _arm_summary

    base = {"scientific_evidence": "unknown", "historical_state": "unknown", "rel": "sample"}
    rows = [
        dict(base, allocation_state="COMPLETED", dft_core_hours=3.0),
        dict(base, allocation_state="RUNNING", dft_core_hours_lower=1.25),
    ]
    assert _summary(rows)["dft_core_hours_bounds"] == [4.25, None]
    rows[0]["dft_core_hours"] = rows[1]["dft_core_hours_lower"] = 1.5e308
    with pytest.raises(ValueError, match="cost_sum_overflow"):
        _summary(rows)
    rows[1]["observed_core_hours"] = rows[1].pop("dft_core_hours_lower")
    with pytest.raises(ValueError, match="cost_sum_overflow"):
        _arm_summary(rows, False, 2, {})


def accounting():
    return skill_example("chem-real-compute-orchestration", COST, case="allocation-observations")


def test_filter_keeps_measured_lower_bound_and_recovers_complete_allocation(invoke):
    args = accounting()
    task = args["tasks"][0]
    args["efficiency"]["focus_system_ids"] = ["static", "planned", "unseen"]
    args["tasks"].append(dict(attempt=1, system_id="planned", state="PREPARED"))
    job = task["scheduler_receipt"]
    obs = job["accounting_observations"][-1]
    obs.update(allocation_segments=[dict(
        segment_id="one", start_s=0, end_s=900, AllocCPUS=4, AllocTRES="gres/gpu=2",
    )], allocation_segments_complete=False)
    result = invoke(COST, args)["efficiency"]
    focused = result["focused_attempts"]
    assert focused["planned"]["cost_status"] == "missing_costs"
    assert focused["unseen"]["cost_status"] == "missing_receipts"
    partial = focused["static"]
    assert partial["cost_status"] == "partial"
    assert partial["costs"]["dft_core_hours"]["sum"] is None
    assert partial["cost_bounds"]["dft_core_hours"] == [1, None]
    assert partial["cost_bounds"]["gpu_hours"] == [0.5, None]
    obs["allocation_segments_complete"] = True
    assert invoke(COST, args)["reason"] == "incomplete_scheduler_allocation_segments"
    obs["allocation_segments"].append(dict(
        segment_id="two", start_s=900, end_s=1800, AllocCPUS=8, AllocTRES="gres/gpu=1",
    ))
    restored = invoke(COST, args)["efficiency"]["focused_attempts"]["static"]
    assert restored["cost_status"] == "observed"
    assert restored["cost_bounds"]["dft_core_hours"] == [3, 3]
    assert restored["cost_bounds"]["gpu_hours"] == [0.75, 0.75]
    job["as_of_s"] = 15
    running = invoke(COST, args)["efficiency"]["focused_attempts"]["static"]
    assert running["cost_bounds"]["dft_core_hours"] == [1, None]
    assert running["accounting_sources"][0]["accounting_source_ref"] == "accounting-10"


def test_cost_rejects_silent_exclusion_and_mixed_scheduler_aliases(invoke):
    for field, value, error in (
        ("preview", "false", "preview_must_be_boolean"),
        ("SLUID", "other", "scheduler_receipt_mismatch"),
        ("SLUID", "", "invalid_scheduler_allocation_epoch"),
        ("focus", " ", "focus_system_ids_requires_unique_nonempty_ids"),
        ("earlier_alias", "other", "scheduler_accounting_observation_identity_mismatch"),
    ):
        args = accounting()
        task = args["tasks"][0]
        if field == "focus":
            args["efficiency"]["focus_system_ids"] = [value]
        elif field == "earlier_alias":
            task["scheduler_receipt"]["accounting_observations"][0]["job_id"] = value
        else:
            task[field] = value
        assert invoke(COST, args).get("reason") == error
    good = accounting()
    good["tasks"][0]["SLUID"] = "allocation-1"
    assert invoke(COST, good)["efficiency"]["costs"]["dft_core_hours"]["sum"] == 2
    good["tasks"][0]["preview"] = True
    assert invoke(COST, good)["efficiency"]["report_boundary"]["summary_rows"] == 0


def path_receipt():
    report = receipt()
    report.update(image_ids=["00", "01", "02"], absolute_energies_ev=[-10, -9.2, -9.8],
                  relative_energies_ev=[0, 0.8, 0.2])
    for i, state in enumerate(report["harmonic_barriers"]["states"].values()):
        state["outcar_sha256"] = str(i) * 64
    return report


def periodic_parent(invoke, report):
    return invoke(TOOL, {"task": dict(
        task_family="periodic_review", task_id="review", gate_status="PASS",
        handoff=dict(neb_qualification=report, system_ref="H-site"),
    )})


def test_periodic_parent_and_rate_consumer_reject_contradictory_neb(invoke, run):
    for section, error in (
        (None, "neb_not_reviewable"), ("gate", "neb_not_reviewable"),
        ("harmonic_barriers", "harmonic_correction_unavailable:['failed_path']"),
        ("endpoint_comparison", "endpoint_review_failed"),
    ):
        report = path_receipt()
        (report[section] if section else report)["blockers"] = ["failed_path"]
        parent = periodic_parent(invoke, report)
        assert parent["status"] == "BLOCK", section
        assert not parent["required_followups"]
        run(network(report), error)
    report = path_receipt()
    report["relative_energies_ev"][1] = 0.6
    assert periodic_parent(invoke, report)["status"] == "BLOCK"
    run(network(report), "neb_discrete_energy_path_mismatch")
    report = path_receipt()
    report["endpoint_comparison"]["constant_potential_barrier"] = True
    assert periodic_parent(invoke, report)["status"] == "BLOCK"
    run(network(report), "neb_context_or_direction_mismatch")


@pytest.mark.parametrize("change", [
    {"reaction_coordinates_angstrom": [0, 1, .5]},
    {"reaction_coordinates_angstrom": [0, .5]},
    {"reaction_coordinates_angstrom": [False, .5, 1]},
    {"energy_convention": "kJ/mol"},
])
def test_neb_declared_path_metadata_is_checked_before_rate_calculation(invoke, run, change):
    report = path_receipt()
    report.update(change)
    assert periodic_parent(invoke, report)["status"] == "BLOCK"
    run(network(report), "neb_")


def test_neb_full_receipt_cannot_inherit_another_paths_digest(invoke, run):
    import hashlib
    import json

    report = path_receipt()
    report.update(contract_version="chem_compute_vasp.neb_barrier_qualification.v1",
                  reaction_coordinates_angstrom=[0, .5, 1], energy_convention="toten",
                  source_snapshot_id="band-A")
    # The MCP appends thermal evidence after the electronic report is issued.
    payload = {k: v for k, v in report.items() if k not in {"qualification_id", "harmonic_barriers", "endpoint_comparison"}}
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report.update(content_sha256=checksum, qualification_id="vasp-neb-barrier-qualification." + checksum)
    for update in ({"source_snapshot_id": "band-B"}, {"energy_convention": "sigma_to_zero"},
                   {"reaction_coordinates_angstrom": [0, .4, 1]}, {"content_sha256": None}):
        changed = {**report, **update}
        assert periodic_parent(invoke, changed)["status"] == "BLOCK"
        run(network(changed), "neb_qualification_identity_mismatch")
    assert periodic_parent(invoke, report)["status"] == "ok"
    rate = run(network(report))["rates"][-1]
    assert rate["neb_evidence"]["energy_convention"] == "toten"
    assert rate["neb_evidence"]["electronic_path_checked"]
    assert rate["forward_barrier_ev"] == pytest.approx(.83)


def test_neb_reverses_network_energies_not_source_identity(invoke, run):
    report = path_receipt()
    parent = periodic_parent(invoke, report)
    assert parent["status"] == "ok"
    assert not parent["required_followups"][0]["scientific_qualification_passed"]
    data = network(report)
    step = data["steps"][-1]
    forward = run(data)["rates"][-1]
    step["reactants"], step["products"] = step["products"], step["reactants"]
    step["neb"]["direction"] = "reverse"
    reverse = run(data)["rates"][-1]
    assert reverse["forward_barrier_ev"] == pytest.approx(0.63)
    assert reverse["reverse_barrier_ev"] == pytest.approx(0.83)
    assert reverse["neb_evidence"]["network_reaction_ev"] == pytest.approx(-0.2)
    for side, opposite in (("forward", "reverse"), ("reverse", "forward")):
        assert reverse[side + "_s_inv"] == pytest.approx(forward[opposite + "_s_inv"], rel=1e-12)
    assert reverse["neb_evidence"]["frequency_sha256"] == forward["neb_evidence"]["frequency_sha256"]
    step["neb"]["reference_state"] = "different"
    run(data, "neb_context_or_direction_mismatch")
    step["neb"]["reference_state"] = step["reference_state"]
    data["species"]["H_bridge"]["g_ev"] = -0.2
    run(data, "network_neb_free_energy_mismatch")
