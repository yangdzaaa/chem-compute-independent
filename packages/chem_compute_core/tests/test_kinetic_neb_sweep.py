"""Reuse the reviewed thermally corrected surface hop without retyping either barrier."""

import csv
import io
import json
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
    hit, = guide("--examples", "表面覆盖度随活度变化", "--limit", "1")
    assert hit["template_kind"] == "recorded"
    selection = guide("--example", hit["id"])["template"]["task"]
    selection["since_token"] = linked["snapshot_token"]
    read = invoke(selection)
    options = invoke(dict(selection, snapshot_page=dict(inspect=dict(task_id="grid"))))
    controls = options["kinetic_sweep_options"]["axes"]["activity"]["controls"]
    assert controls == [dict(activity_species="H", distinct_values=2, minimum=0.5, maximum=2.0)]
    data, = read["kinetic_sweep"]["plot"]["document"]["datasets"]
    assert [point["x"] for point in data["points"]] == [0.5, 2]
    assert [point["y"] for point in data["points"]] == [
        row["prediction"]["coverage"]["H_bridge"] for row in page["conditions"]
    ]
    assert read["solver_invocations"] == 0
    assert read["kinetic_sweep"]["neb_reference"] == page["neb_reference"]
    mapped = linked["details"]["mapped"]
    assert mapped["status"] == "ok", mapped["caveats"]
    check = mapped["required_followups"][0]["parent_comparison"]
    assert check["gas_partial_pressures_bar"]["H"] == 0.5
    assert max(map(abs, check["coverage_difference"].values())) < 1e-7


def test_explicit_activity_axis_never_merges_other_controls_or_imputes_omissions():
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_csv
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep

    rows = [
        dict(index=i, status="evaluated", temperature_k=300, ph=None, potential_v=None, potential_scale=None,
             reservoir=dict(id=str(i), activities=controls),
             prediction=dict(coverage={"X": i / 10}, steady_window="within_tolerance"))
        for i, controls in enumerate([{"A": 0, "B": 2}, {"A": 1, "B": 2}, {"A": 1, "B": 3}, {"B": 2}])
    ]
    page = dict(type="open_condition_sweep", condition_context=dict(time_s=1), conditions=rows,
                grid_sha256="e" * 64, total_conditions=4, normalization="per_reference_site",
                offset=0, attempted_conditions=4)
    record = dict(parents={}, result=dict(status="ok", required_followups=[page]))
    choice = RecordedSweep(axis="activity", activity_species="A", species="X", metric="coverage",
                           include_plot=True, include_table=True)
    report = recorded_sweep(choice, "grid", {"grid"}, {"grid": record})
    assert report["status"] == "partial"
    assert [group["count"] for group in report["series"]] == [2, 1]
    assert report["plot"]["omitted_indices"] == [3]
    assert report["omitted_reasons"] == {"reservoir_activity_not_recorded": 1}
    assert report["plot"]["document"]["x_axis"]["label"] == "Activity of A"
    csv_rows = list(csv.DictReader(io.StringIO(sweep_csv(report, "token"))))
    assert csv_rows[0]["activity"] == "0" and csv_rows[3]["activity"] == ""
    assert csv_rows[0]["activity_species"] == "A" and csv_rows[0]["activity_unit"] == "dimensionless"
    assert csv_rows[3]["value"] == ""


def thermal_network():
    report = receipt()
    h = report["harmonic_barriers"]
    h["temperature_rows"] = []
    for role, state in h["states"].items():
        u, s = (0.07, 0.0001) if role == "transition" else (0.01, 0)
        state["temperature_rows"] = [
            dict(temperature_k=t, zero_point_energy_ev=0.01, vibrational_internal_energy_ev=u,
                 vibrational_entropy_ev_per_k=s, frequency_correction_ev=u-t*s)
            for t in (300, 350, 400)
        ]
    for t in (300, 350, 400):
        h["temperature_rows"].append(dict(temperature_k=t, reaction_harmonic_free_energy_ev=0.2, **{
            name: dict(delta_vibrational_internal_energy_ev=0.06, delta_entropy_ev_per_k=0.0001,
                       harmonic_free_energy_barrier_ev=b + 0.06 - t*0.0001)
            for name, b in (("forward", 0.8), ("reverse", 0.6))
        }))
    h["temperature_rows"][1]["status"] = "failed"
    model = network(report)
    model["condition_sweep"] = dict(temperatures=[
        dict(temperature_k=t, evidence="synthetic fixed minima",
             species_g_ev={n: sp["g_ev"] for n, sp in model["species"].items()},
             forward_barriers_ev={s["ts"]: s["forward_barrier_ev"] for s in model["steps"][:-1]})
        for t in (400, 300, 350, 375)
    ])
    return model


@pytest.mark.parametrize("reverse", [False, True])
def test_temperature_grid_uses_only_matching_reviewed_barriers(invoke, reverse):
    model = thermal_network()
    hop = model["steps"][-1]
    if reverse:
        hop["reactants"], hop["products"] = hop["products"], hop["reactants"]
        hop["neb"]["direction"] = "reverse"
    reply = invoke(task("thermal", model))
    assert reply["status"] == "ok", reply["caveats"]
    page, = reply["required_followups"]
    assert page["evaluated_conditions"] == 2
    _, _, bad, absent = page["conditions"]
    assert "neb_temperature_source_invalid" in bad["reason"]
    assert "temperature_specific_barriers" in absent["reason"]
    for offset, barrier in enumerate((0.82, 0.83)):
        full = dict(model, page=dict(detail="full", limit=1, offset=offset))
        one, = invoke(task("full", full))["required_followups"]
        row, = one["conditions"]
        step = row["prediction"]["rates"][-1]
        ev = step["neb_evidence"]
        assert ev["temperature_k"] == row["temperature_k"]
        assert ev["forward"]["harmonic_free_energy_barrier_ev"] == pytest.approx(barrier)
        for side in ("forward", "reverse"):
            expected = barrier - (0.2 if reverse == (side == "forward") else 0)
            assert step[side+"_barrier_ev"] == pytest.approx(expected)
            kt = Boltzmann * ev["temperature_k"]
            assert step[side+"_s_inv"] == pytest.approx(kt / Planck * math.exp(-expected * electron_volt / kt))
    first = model["condition_sweep"]["temperatures"][0]
    first["species_g_ev"]["H_bridge"] += 0.1
    changed, = invoke(task("closure", model))["required_followups"]
    assert "network_neb_free_energy_mismatch" in changed["conditions"][0]["reason"]
    assert changed["conditions"][1]["status"] == "evaluated"
    first["forward_barriers_ev"]["diffusion"] = 0.7
    assert "duplicate" in str(invoke(task("override", model))["caveats"])


def test_reuse_auxiliary_temperature_for_cantera_summary_without_retyping_barriers(invoke):
    pytest.importorskip("cantera")
    model = thermal_network()
    model["condition_sweep"]["temperatures"] = model["condition_sweep"]["temperatures"][:2]
    gas = model["species"]["N2"]
    gas.update(pressure_bar=gas.pop("activity"), standard_pressure_bar=1.0)
    hop = model["steps"][-1]
    report = hop["neb"].pop("report")
    del hop["neb"]["method_version"], hop["connectivity_evidence"]
    parent = dict(task("barrier", dict(neb_qualification=report, system_ref="fixture")),
                  task_family="periodic_review")
    sweep = dict(task("grid", model), depends_on=["barrier"], neb_from_task_ids={"diffusion": "barrier"})
    native = dict(task("mapped", dict(cantera_mapped=dict(
        site_density_mol_cm2=2e-9, site_density_ref="synthetic", source="synthetic thermal NEB",
    ))), depends_on=["grid"], cantera_from_task=dict(task_id="grid", condition_index=0))
    scope = dict(task_family="bridge_batch", batch_ref="thermal", project_id="fixture",
                 source_ref="synthetic", changes_only=True)
    stored = invoke(dict(scope, items=[parent, sweep], detail_ids=["grid"]))
    page, = stored["details"]["grid"]["required_followups"]
    high = page["conditions"][0]
    assert high["temperature_k"] == 400 and "rates" not in high["prediction"]
    assert high["neb_barriers_ev"]["diffusion"]["forward"] == pytest.approx(0.82)
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_csv

    inspect = dict(task_id="grid", kinetic_sweep=dict(
        axis="temperature_k", species="H_bridge", metric="coverage", include_table=True, include_plot=True,
    ))
    read = invoke(dict(scope, since_token=stored["snapshot_token"], snapshot_page=dict(inspect=inspect)))
    assert read["solver_invocations"] == 0
    report = read["kinetic_sweep"]
    exported = list(csv.DictReader(io.StringIO(sweep_csv(report, stored["snapshot_token"]))))
    assert [float(row["temperature_k"]) for row in exported] == [400, 300]
    assert exported[0]["temperature_evidence"] == "synthetic fixed minima"
    assert json.loads(exported[0]["neb_sources"])["diffusion"]["qualification_id"] == "neb"
    assert json.loads(exported[0]["neb_barriers_ev"]) == high["neb_barriers_ev"]
    assert sorted(p["x"] for p in report["plot"]["document"]["datasets"][0]["points"]) == [300, 400]
    linked = invoke(dict(scope, since_token=stored["snapshot_token"], changes=[native], detail_ids=["mapped"]))
    assert linked["reused"] == 2 and linked["solver_invocations"] == 1
    mapped = linked["details"]["mapped"]
    assert mapped["status"] == "ok", mapped["caveats"]
    check = mapped["required_followups"][0]["parent_comparison"]
    assert check["grid_sha256"] == page["grid_sha256"] and check["condition_index"] == 0
    assert max(map(abs, check["coverage_difference"].values())) < 1e-7


def test_temperature_series_checks_directional_units_and_local_temperature(invoke):
    from scipy.constants import Avogadro

    model = thermal_network()
    harmonic = model["steps"][-1]["neb"]["report"]["harmonic_barriers"]
    point = harmonic["temperature_rows"][2]["forward"]
    point.update(energy_unit="kJ/mol", temperature_k=400)
    molar = 0.82 * electron_volt * Avogadro / 1000
    for change, reason in (
        ({}, "energy_unit_mismatch"),
        ({"harmonic_free_energy_barrier_kj_mol": molar + 1}, "barrier_conversion_mismatch"),
        ({"harmonic_free_energy_barrier_kj_mol": molar, "temperature_k": 450}, "temperature_k_mismatch"),
    ):
        point.update(change)
        page, = invoke(task("mixed", model))["required_followups"]
        bad, valid = page["conditions"][:2]
        assert bad["temperature_k"] == 400 and reason in bad["reason"]
        assert "prediction" not in bad and "neb_barriers_ev" not in bad
        assert valid["temperature_k"] == 300 and valid["status"] == "evaluated"
    point["temperature_k"] = 400
    model["page"] = dict(detail="full", offset=0, limit=1)
    page, = invoke(task("converted", model))["required_followups"]
    step = page["conditions"][0]["prediction"]["rates"][-1]
    thermal = Boltzmann * 400
    assert step["forward_s_inv"] == pytest.approx(
        thermal / Planck * math.exp(-molar * 1000 / (Avogadro * thermal))
    )
    harmonic["reverse"]["temperature_k"] = 400
    denied = invoke(task("reference-mismatch", model))
    assert denied["status"] == "BLOCK" and "neb_reference_source_invalid" in str(denied["caveats"])


def test_reopen_reverse_neb_from_local_control_probe_by_binding_not_qualification_name(invoke):
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_csv

    model = thermal_network()
    hop = model["steps"][-1]
    hop["reactants"], hop["products"] = hop["products"], hop["reactants"]
    hop["ts"] = "hop-R"
    hop["neb"]["direction"] = "reverse"
    report = hop["neb"].pop("report")
    del hop["neb"]["method_version"], hop["connectivity_evidence"]
    # A reservoir sink provides a nonzero production rate at the 400 K endpoint.
    model["species"]["exit"] = dict(model["species"]["N2"], formula="H", activity=0)
    model["steps"].append(dict(model["steps"][0], ts="release", reactants={"H_bridge": 1},
                               products={"exit": 1, "*": 1}, connectivity_evidence="test"))
    for row in model["condition_sweep"]["temperatures"]:
        row["species_g_ev"]["exit"] = 0
        row["forward_barriers_ev"]["release"] = 0.55
    parent = dict(task("source-74", dict(neb_qualification=report, system_ref="fixture")),
                  task_family="periodic_review")
    duplicate = dict(parent, task_id="source-02")
    grid = dict(task("grid", model), depends_on=["source-02", "source-74"],
                neb_from_task_ids={"hop-R": "source-74"})
    scope = dict(task_family="bridge_batch", project_id="fixture", batch_ref="trace",
                 source_ref="synthetic", changes_only=True)
    stored = invoke(dict(scope, items=[duplicate, parent, grid], detail_ids=["grid"]))
    page, = stored["details"]["grid"]["required_followups"]
    initial = model["initial"] | {"*": 0, "H_top": 1}
    review = dict(product="exit", step_ev=1e-5, initials=[initial], coverage_tolerance=1e-6)
    probe = dict(task("probe", dict(model="open", steady_review=review)), depends_on=["grid"],
                 barrier_from_task=dict(task_id="grid", grid_sha256=page["grid_sha256"]))
    saved = invoke(dict(scope, since_token=stored["snapshot_token"], changes=[probe]))
    query = dict(axis="temperature_k", metric="degree_of_rate_control", species="exit",
                 transition_state="hop-R", include_table=True, include_plot=True)
    read = invoke(dict(scope, since_token=saved["snapshot_token"],
                       snapshot_page=dict(inspect=dict(task_id="probe", kinetic_sweep=query))))
    assert read["solver_invocations"] == read["snapshot_io"]["written_bytes"] == 0
    sweep = read["kinetic_sweep"]
    source = sweep["plot"]["document"]["datasets"][0]["source"]
    trace = source["analysis_input_identity"]["neb_trace"]
    assert trace == sweep["neb_trace"] and trace["network_task_id"] == "grid"
    link = trace["channels"]["hop-R"]
    assert link["network_forward_source_direction"] == "reverse"
    assert link["source_endpoint_species"] == {"initial": "H_top", "final": "H_bridge"}
    assert link["snapshot_page"]["inspect"]["task_id"] == "source-74"
    original = invoke(dict(scope, since_token=trace["since_token"], snapshot_page=link["snapshot_page"]))
    assert original["solver_invocations"] == 0
    thermal = original["input"]["handoff"]["neb_qualification"]["harmonic_barriers"]
    csv_row = next(csv.DictReader(io.StringIO(sweep_csv(sweep, saved["snapshot_token"]))))
    assert json.loads(csv_row["neb_sources"])["hop-R"] == link
    values = json.loads(csv_row["neb_barriers_ev"])["hop-R"]
    assert int(csv_row["index"]) == 0 and values["thermal_grid_index"] == 2
    matched = thermal["temperature_rows"][values["thermal_grid_index"]]
    assert matched["temperature_k"] == float(csv_row["temperature_k"]) == 400
    assert values["forward"] == pytest.approx(matched["reverse"]["harmonic_free_energy_barrier_ev"], abs=1e-12)
    assert values["reverse"] == pytest.approx(0.82)


def test_incomplete_or_electronic_thermal_row_does_not_poison_valid_temperatures(invoke):
    model = thermal_network()
    report = model["steps"][-1]["neb"]["report"]
    report["energy_kind"] = "electronic"  # applies to the static path only
    harmonic = report["harmonic_barriers"]
    aux = harmonic["temperature_rows"][2]
    transition = harmonic["states"]["transition"]["temperature_rows"][2]

    def check(reason):
        result = invoke(task("thermal-gap", model))
        assert result["status"] == "ok", result.get("caveats")
        hot, reference = result["required_followups"][0]["conditions"][:2]
        assert hot["status"] == "failed" and reason in hot["reason"]
        assert "prediction" not in hot and "neb_barriers_ev" not in hot
        assert reference["neb_barriers_ev"]["diffusion"]["forward"] == pytest.approx(0.83)

    aux["forward"]["energy_kind"] = "electronic"
    check("forward:harmonic_free_energy_requires_gibbs_basis")
    aux["forward"]["energy_kind"] = "gibbs"
    correction = transition.pop("frequency_correction_ev")
    check("transition:missing_or_invalid:frequency_correction_ev")
    transition["frequency_correction_ev"] = correction
    del aux["reverse"]["harmonic_free_energy_barrier_ev"]
    check("reverse:missing_or_invalid:harmonic_free_energy_barrier_ev")
    harmonic["forward"]["energy_kind"] = "unknown"
    failure = invoke(task("primary", model))
    assert failure["status"] == "BLOCK" and "requires_gibbs_basis" in str(failure["caveats"])
