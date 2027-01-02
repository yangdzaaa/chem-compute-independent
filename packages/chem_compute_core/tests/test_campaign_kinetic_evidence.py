"""Source stdio checks against native multiphase balances and analytic pathways."""

import json
import math
import runpy
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from _mcp_test_helpers import ROOT, call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Avogadro, Boltzmann, Planck, elementary_charge, physical_constants
from scipy.integrate import solve_ivp
from scipy.linalg import expm

TOOL = "chem_compute_campaign_plan_followups"
KT = Boltzmann * 300 / elementary_charge


def example(case):
    return skill_example("chem-reaction-kinetics", TOOL, case=case)["task"]["handoff"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("campaign-kinetic-evidence"))
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path_factory.mktemp("kinetic-data")),
    })
    try:
        initialize_mcp(process)
        assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        tools = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "compute", "tool": TOOL, "detail": "full",
        }, 3)["tools"]
        assert tools[0]["inputSchema"]["required"] == ["task"]
        protocol = call_mcp_tool(process, TOOL, {
            "task": {"task_family": "microkinetics", "schema": "potential_protocol"}
        }, 4)["schema"]
        assert protocol["$defs"]["PotentialProtocol"]["properties"]["track_extents"]["default"] is False
        compare = skill_example("chem-reaction-kinetics", TOOL, case="cantera-compare-conditions")
        schema = call_mcp_tool(process, TOOL, compare, 5)["required_followups"][0]
        assert "CanteraMappedInput" in schema["$defs"]
        counter = 5

        def invoke(handoff, failure=None, *, energy=None):
            nonlocal counter
            if energy is not None:
                free = "chem_compute_project_free_energy"
                counter += 1
                fields = call_mcp_tool(process, "chem_compute_list_tools", {
                    "server": "compute", "tool": free, "detail": "full",
                }, counter)["tools"][0]["inputSchema"]["required"]
                assert set(fields) <= energy.keys()
                counter += 1
                receipt = call_mcp_tool(process, free, energy, counter)
                assert receipt["status"] == "ok"
                handoff = dict(handoff, free_energy=receipt)
            counter += 1
            task = dict(task_family="microkinetics", gate_status="PASS", task_id="check",
                        handoff=handoff)
            reply = call_mcp_tool(process, TOOL, {"task": task}, counter)
            assert reply["can_promote_to_success"] is False
            if failure:
                assert reply["status"] == "BLOCK" and failure in repr(reply["caveats"]), reply
                assert not reply["required_followups"]
                return None
            assert reply["status"] == "ok", reply["caveats"]
            return reply["required_followups"][0]

        for mode, field in (("surface", "mechanism"), ("mapped", "network"), ("compare", "conditions")):
            assert field in invoke({"cantera_schema": mode})["properties"]
        def call(name, **params):
            nonlocal counter
            counter += 1
            return call_mcp_tool(process, name, params, counter)

        invoke.call = call
        invoke.project_root = Path(root)
        yield invoke
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_diamond_material_balance_and_precision_floor(run):
    ct = pytest.importorskip("cantera")
    payload = example("cantera-diamond-flux")
    cfg = payload["cantera_surface"]
    out = run(payload)
    assert out["endpoint_kind"] == "transient"
    assert out["rates"] == out["history"][-1]["rates"]
    assert out["provenance"]["scientific_qualification"] == "not_assessed"
    assert out["cantera_version"] == ct.__version__
    assert out["standard_state"]["site_density_native_kmol_m2"] == pytest.approx(3e-8)
    # Reconstruct production from integer reaction stoichiometry and progress,
    # independently of the interface production vectors used by the handoff.
    phase = ct.Interface(str(Path(ct.__file__).parent / "data" / "diamond.yaml"), "diamond_100")
    nu = phase.product_stoich_coeffs - phase.reactant_stoich_coeffs
    for row in out["history"]:
        rate = row["rates"]
        flux = nu @ np.array(rate["net_rates_of_progress"])
        observed = rate["species_net_production"] | rate["gas_species_net_production"]
        observed |= rate["bulk_species_net_production"]["diamond"]
        assert observed == pytest.approx(dict(zip(phase.kinetics_species_names, flux, strict=True)),
                                         abs=1e-16)
        assert abs(rate["site_balance_derivative_s_inv"]) < 1e-7
        assert set(rate["element_balance_error"]) == {"C", "H"}
        assert max(map(abs, rate["element_balance_error"].values())) < 1e-16
    assert observed["C(d)"] > 1e-8
    flux = run(dict(cantera_reaction_flux=dict(prediction=out, species="CH4", element="C",
                                               temperature_k=1200, time_s=cfg["time_s"])))
    balance = flux["element_balance"]
    assert balance["phases"]["diamond"]["kind"] == "bulk"
    assert balance["phases"]["diamond"]["element_net"] == pytest.approx(observed["C(d)"])
    assert abs(balance["residual"]) < 1e-16
    cfg["expected_site_density_mol_cm2"] *= 10
    run(payload, "site_density_mismatch")
    platinum = example("cantera-surface-native")
    config = platinum["cantera_surface"]
    baseline = run(platinum)
    assert baseline["rates"]["bulk_species_net_production"] == {}
    assert baseline["steady"]["status"] == "within_tolerance"
    config["steady_tolerance_s_inv"] = baseline["steady"]["residual_resolution_s_inv"] / 2
    tight = run(platinum)
    assert tight["steady"]["status"] == "unresolved"
    assert tight["coverage"] == baseline["coverage"]
    assert tight["steady"]["residual_resolution_s_inv"] > config["steady_tolerance_s_inv"]


def analytic(t, shift=0, activity=1.5):
    k1, k2 = [Boltzmann * 300 / Planck * math.exp(-b / KT) for b in (0.76 + shift, 0.79)]
    decay = (1 + activity) * k1 + k2
    x = -activity * k1 * math.expm1(-decay * t) / decay
    return x, {"A": k1 * (x - activity * (1 - x)), "B": k2 * x}


def test_surface_pathway_analytic_rates_and_signed_control(run):
    pytest.importorskip("cantera")
    args = example("cantera-pathway")
    cfg = args["cantera_mapped"]
    out = run(args)
    assert out["scientific_qualification"] == "not_assessed"
    assert out["gas_standard_pressures_bar"] == {"A": 0.5, "B": 2.0}
    assert out["reaction_order"] == ["ads", "release"]
    assert out["comparison"]["history_max_abs_coverage_difference"] < 1e-8
    for row in out["history"]:
        x, flux = analytic(row["time_s"])
        assert row["coverage"] == pytest.approx({"X": x, "*": 1 - x}, abs=1e-8)
        assert row["reservoir_production_per_site_s"] == pytest.approx(flux, abs=1e-8)
        assert row["selectivity"] == ({"B": 1} if x else None)
        assert abs(row["site_balance_error"]) < 1e-10
    h = cfg["sensitivity"]["shift_ev"]
    high, low = analytic(50, h), analytic(50, -h)
    response = out["sensitivity"]
    assert response["coverage_per_ev"]["X"] == pytest.approx((high[0] - low[0]) / (2 * h), abs=1e-7)
    expected = KT * math.log(low[1]["B"] / high[1]["B"]) / (2 * h)
    product = response["steady_control"]["products"]["B"]
    assert product["rate_control"] == pytest.approx(expected, abs=1e-7)
    assert product["selectivity_control"] == pytest.approx(0)
    for small in (1e-30, 0.6 * math.ulp(0.76)):
        cfg["sensitivity"]["shift_ev"] = small
        limited = run(args)
        assert limited["endpoint"] == out["endpoint"]
        assert limited["sensitivity"]["status"] == "unresolved"
        assert limited["sensitivity"]["reason"] == "barrier_step_below_numerical_resolution"
        assert "steady_control" not in limited["sensitivity"]
    cfg["sensitivity"]["shift_ev"] = h
    assert run(args) == out


def test_internal_control_and_mode_count_are_resolved_before_use(run):
    network = example("cantera-pathway")["cantera_mapped"]["network"]
    step = network["steps"][0]
    for value in (True, 1.0):
        step["imaginary_modes"] = value
        run(network, "imaginary_modes_requires_integer_count")
    step["imaginary_modes"] = 1
    review = network["steady_review"] = dict(
        initials=[{"*": 0, "X": 1}], coverage_tolerance=1e-6, product="B", step_ev=1e-30,
    )
    unresolved = run(network)["steady_review"]
    assert unresolved["status"] == "consistent_sampled_endpoints"
    assert unresolved["control_unavailable"] == "barrier_step_below_numerical_resolution"
    assert "degree_of_rate_control" not in unresolved
    review["step_ev"] = 1e-4
    control = run(network)["steady_review"]["degree_of_rate_control"]
    assert sum(control.values()) == pytest.approx(1.0, abs=1e-6)
    assert control["ads"] == pytest.approx(
        KT * math.log(analytic(50, -1e-4)[1]["B"] / analytic(50, 1e-4)[1]["B"]) / 2e-4,
        abs=1e-7,
    )


def test_invalid_batch_member_does_not_discard_other_conditions(run):
    pytest.importorskip("cantera")
    args = example("cantera-pathway")
    good = args["cantera_mapped"]
    del good["sensitivity"]
    single = run(args)
    rows = []
    for name in ("valid", "barrier", "electrode", "pressure", "film", "modes", "repeated"):
        rows.append(dict(id=name, input=deepcopy(good)))
    rows[1]["input"]["network"]["steps"][0]["forward_barrier_ev"] = -0.01
    rows[2]["input"]["network"]["che"] = {"ph": 1}
    rows[3]["input"]["network"]["species"]["A"]["pressure_bar"] = 0
    rows[4]["input"]["network"]["film_boundary"] = {"A": {}}
    rows[5]["input"]["network"]["steps"][1]["imaginary_modes"] = True
    compare = {"conditions": rows}
    batch = {"cantera_compare": compare}
    result = run(batch)
    assert (result["evaluated"], result["failed"]) == (2, 5)
    done, barrier, che, pressure, film, modes, last = result["conditions"]
    assert done["endpoint"] == last["endpoint"] == single["endpoint"]
    assert "history" not in done
    assert barrier["field"] == "network.steps.0.forward_barrier_ev"
    assert "does_not_support_electrochemical" in che["reason"]
    assert "positive_total_ideal_gas" in pressure["reason"]
    assert "dynamic_inventory" in film["reason"]
    assert modes["field"] == "network.steps.1.imaginary_modes"
    rows[1]["input"] = good
    compare.update(detail="full", conditions=rows[1:2])
    assert run(batch)["conditions"][0]["history"] == single["history"]
    compare["conditions"] *= 2
    run(batch, "condition_ids_must_be_distinct")


def electrochemistry(case):
    return skill_example("chem-electrocatalysis", TOOL, case=case)["task"]["handoff"]


def film_reference(_t, y, voltage, bulk):
    """Reduced system integrated independently of the full BDF network."""
    x, film = y[:2]
    mu = -0.3 * voltage + 0.04 * x
    prefactor = Boltzmann * 300 / Planck
    ads = prefactor * math.exp(-(0.76 - 0.15 * voltage + 0.06 * (x - 0.25)) / KT)
    uptake = ads * ((1 - x) * film / 1.5 - x * math.exp(mu / KT))
    release = prefactor * x * math.exp(-(0.79 - 0.1 * voltage - mu) / KT)
    exchange = 0.5 * (1.5 * bulk - film)
    return uptake - release, exchange - uptake, uptake, release, exchange


def test_film_pathway_against_reduced_radau_and_recovery(run):
    data = electrochemistry("film-pathway")
    result = run(data)
    assert result["reaction_pathway"]["reference_steps"] == data["steps"]
    assert result["reaction_pathway"]["lateral_interactions"] == data["lateral_interactions"]
    protocol = data["potential_protocol"]
    protocol["detail"] = "full"
    full = run(data)
    assert full["extent_per_site"] == result["extent_per_site"]
    start = np.array([0.0, 0.15, 0.0, 0.0, 0.0])
    for row, short, voltage, bulk in zip(
        full["segments"], result["segments"], (0.05, 0.2, 0.0), (1.5, 1.5, 0.0), strict=True,
    ):
        prediction = row["prediction"]
        assert prediction["extent_per_site"] == short["prediction"]["extent_per_site"]
        assert "history" not in short["prediction"]
        assert row["potential_response"]["constant_potential_verified"] is False
        ref = solve_ivp(film_reference, (0, 3), start, args=(voltage, bulk), method="Radau",
                        rtol=1e-11, atol=1e-13)
        assert ref.success
        final = ref.y[:, -1]
        x, film = final[:2]
        assert prediction["coverage"]["X"] == pytest.approx(x, abs=1e-9)
        assert prediction["history"][0]["film_activities"]["A"] == pytest.approx(start[1] / 1.5, abs=1e-9)
        assert prediction["film_boundary"]["A"]["inventory_per_site"] == pytest.approx(film, abs=1e-9)
        assert prediction["extent_per_site"] == pytest.approx({
            "ads": final[2] - start[2], "release": final[3] - start[3],
        }, abs=1e-9)
        ads, release = prediction["rates"]
        assert ads["instantaneous_forward_barrier_ev"] == pytest.approx(
            0.76 - 0.15 * voltage + 0.06 * (x - 0.25), abs=1e-9)
        for rate, delta in ((ads, -0.3 * voltage + 0.04 * x), (release, 0.3 * voltage - 0.04 * x)):
            assert rate["instantaneous_reaction_ev"] == pytest.approx(delta, abs=1e-9)
            assert KT * math.log(rate["instantaneous_reverse_s_inv"] / rate["instantaneous_forward_s_inv"]) == pytest.approx(delta, abs=1e-9)
        start = final
    assert prediction["extent_per_site"]["ads"] < 0
    assert result["extent_per_site"] == pytest.approx({"ads": final[2], "release": final[3]}, abs=1e-9)
    assert result["yield_per_site"] == pytest.approx({"A": -final[2], "B": final[3]}, abs=1e-9)
    inventory = result["film_inventory"]["A"]
    assert inventory["integrated_bulk_influx_per_site"] == pytest.approx(final[4], abs=1e-9)
    assert abs(inventory["closure_error_per_site"]) < 1e-12
    protocol["stages"][1]["potential_v"] = math.nextafter(0.2, math.inf)
    run(data, "potential_protocol_condition_failed:1:potential_outside_sampled_grid")
    protocol["stages"][1]["potential_v"] = 0.2
    slope = data["steps"][0]["coverage_barrier"]["slope_ev_per_amount"]
    slope["X"] = 4.0
    run(data, "potential_protocol_integration_failed:0:coverage_dependent_barrier_out_of_range")
    slope["X"] = 0.06
    assert run(data) == full
    del protocol["track_extents"]
    legacy = run(data)
    assert "reaction_pathway" not in legacy and "extent_per_site" not in legacy
    assert legacy["yield_per_site"] == pytest.approx(full["yield_per_site"], abs=1e-9)


def test_che_extents_charge_inventory_and_reversed_transition_states(run):
    data = electrochemistry("split_che")
    baseline = run(data)
    del data["time_s"]
    data["potential_protocol"] = dict(
        evidence="synthetic pH step", track_extents=True,
        stages=[{"duration_s": 0.02}, {"duration_s": 0.02, "ph": 0}],
    )
    out = run(data)
    assert baseline["che"]["shifts"] == out["segments"][0]["che"]["shifts"]
    state = np.array([1.0, 0, 0])
    for segment, ph in zip(out["segments"], [1, 0], strict=True):
        proton = KT * math.log(10) * (ph - 2)
        electron = 0.05 - (0.1 - 2 * KT * math.log(10))
        shifts = segment["che"]["shifts"]
        assert shifts["p"]["reaction_shift_ev"] == pytest.approx(proton)
        assert shifts["e-transfer"]["reaction_shift_ev"] == pytest.approx(electron)
        p, e = (Boltzmann * 300 / Planck * np.exp(-(0.64 + delta * np.array([alpha, alpha - 1])) / KT)
                for delta, alpha in [(proton, 0.3), (electron, 0.6)])
        generator = np.array([[-p[0], p[1], 0], [p[0], -p[1] - e[0], e[1]], [0, e[0], -e[1]]])
        final = expm(0.02 * generator) @ state
        prediction = segment["prediction"]
        assert prediction["coverage"] == pytest.approx(
            dict(zip(["*", "Hp*", "H*"], final, strict=True)), abs=1e-9)
        assert prediction["extent_per_site"] == pytest.approx({
            "p": state[0] - final[0], "e-transfer": final[2] - state[2],
        }, abs=1e-9)
        state = final
    assert out["yield_per_site"] == pytest.approx({"H+": state[0] - 1, "e": -state[2]}, abs=1e-9)
    assert abs(out["integrated_balance_error"]["charge_e_per_site"]) < 1e-12
    for step in data["steps"]:
        step["reactants"], step["products"] = step["products"], step["reactants"]
    data["che"]["transfer_coefficients"] = {"p": 0.7, "e-transfer": 0.4}
    reverse = run(data)
    assert reverse["yield_per_site"] == pytest.approx(out["yield_per_site"], abs=1e-10)
    assert reverse["extent_per_site"] == pytest.approx(
        {name: -value for name, value in out["extent_per_site"].items()}, abs=1e-10)


@pytest.mark.parametrize(("corrupt", "failure"), [
    ("extent", "integrated_reaction_extent_balance_failure"),
    ("film", "integrated_film_inventory_balance_failure"),
])
def test_protocol_detects_disconnected_inventory_or_step(corrupt, failure):
    from chem_compute_campaign.kinetic_conditions import potential_protocol
    from chem_compute_campaign.open_kinetics import open_transient

    def solve(document, **options):
        out = open_transient(document, **options)
        if corrupt == "extent":
            out["extent"][1] += 0.1
        else:
            out["film_boundary"]["A"]["activity"] += 0.1
        return out

    with pytest.raises(ValueError, match=failure):
        potential_protocol(electrochemistry("film-pathway"), solve)


def test_catmap_replay_rechecks_flux_at_each_stationary_population(run):
    for mode, name in [("export", "steps"), ("readback", "comparison")]:
        assert name in run({"catmap_schema": mode})["properties"]
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    net["species"]["A"].update(pressure_bar=1.5, standard_pressure_bar=1)
    net["species"]["B"]["standard_pressure_bar"] = 1
    net["species"]["inert"] = dict(net["species"]["X"], formula="N2")
    net["initial"]["inert"] = 0
    args = example("catmap-data-export")
    export = args["catmap_export"]
    export.update(
        species_names=list(net["species"]), coverage_species=["X", "inert"], temperature_k=300,
        pressure_bar=1.5, gas_partial_pressures_bar={"A": 1.5, "B": 0}, descriptor_values=[[-0.2]],
        selectivity_products=["*"], steps=[
            dict(id=s["ts"], reactants=s["reactants"], products=s["products"],
                 forward_barrier_ev=s["forward_barrier_ev"], reverse_barrier_ev=s["forward_barrier_ev"],
                 evidence="analytic")
            for s in net["steps"]
        ],
    )
    run(args, "selectivity_products_must_be_declared_gas_species")
    export["selectivity_products"] = ["B"]
    out = run(args)
    x, signed = analytic(math.inf)
    point = dict(coverage={"X": x, "inert": 0}, descriptor=[-0.2], net_gas_flux_per_site_s=signed)
    receipt = dict(payload=out["payload"], payload_sha256=out["payload_sha256"],
                   comparison=dict(network=net, flux_tolerance_per_site_s=1e-7))
    read = {"catmap_readback": receipt}

    def compare():
        source = json.dumps(point, sort_keys=True).encode()
        receipt["result"] = dict(source_version="analytic", source_sha256=sha256(source).hexdigest(),
                                 points=[point])
        result = run(read)
        assert result["readback"]["evaluated_points"] == 1
        assert result["readback"]["evidence_kind"] == "caller_supplied_replay"
        return result["comparison"]

    assert run(read)["comparison"]["status"] == "reference_descriptor_result_missing"
    original = compare()
    assert original["flow_status"] == "within_tolerance"
    assert original["inferred_coverage"]["*"] == pytest.approx(1 - x)
    point["coverage"] = {"X": x / 2, "inert": 0.5}
    conflict = compare()
    assert conflict["external_residual_s_inv"] < 1e-10
    assert conflict["net_gas_flux_external_minus_internal_per_site_s"]["B"] == pytest.approx(0, abs=1e-10)
    assert conflict["net_gas_flux_external_minus_at_supplied_coverage_per_site_s"] == pytest.approx(
        {key: value / 2 for key, value in signed.items()}, abs=1e-10)
    assert conflict["flow_status"] == "unresolved_or_disagrees"
    net["initial"].update({"*": 0.5, "inert": 0.5})
    point["net_gas_flux_per_site_s"] = {key: value / 2 for key, value in signed.items()}
    assert compare()["flow_status"] == "within_tolerance"
    del point["net_gas_flux_per_site_s"]
    assert compare()["flow_status"] == "not_supplied"
    point["coverage"]["inert"] = 0.9
    assert compare()["status"] == "external_site_inventory_unresolved"
    point["coverage"]["inert"] = 0.5
    net["steps"][0]["forward_barrier_ev"] += 0.02
    assert compare()["reason"] == "stoichiometry_or_reference_barriers"
    net["steps"][0]["forward_barrier_ev"] = 0.76
    net["sample_times_s"] = []
    assert compare()["status"] == "internal_steady_window_unresolved"
    net["film_boundary"] = electrochemistry("film-pathway")["film_boundary"]
    assert compare()["status"] == "unsupported_network"
    receipt["payload"]["conditions"]["temperature_k"] = 350
    run(read, "payload_digest_mismatch")


def test_film_flux_basis_different_pool_sizes_and_resumed_sampling(tmp_path, monkeypatch):
    from test_bridge_workflows import (
        _bridge_process,
        _two_film_pools,
        kinetics_case,
        observation,
        task,
    )
    from test_md_profile_handoff import coupled

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    args = kinetics_case("finite-film-scheduled-refill")
    scope = {k: v for k, v in args.items() if k not in {"snapshot_page", "since_token"}}
    net = _two_film_pools(coupled(None))
    del net["md_analysis"], net["local_activity"]
    for name in ("CO", "NH3"):
        net["species"][name]["activity"] = 0.1
    net["pools"]["bridge"] = net["initial"]["vacant-bridge"] = 0.5
    view = args["snapshot_page"]["inspect"]["finite_film"]
    with _bridge_process() as process:
        batch = scope | {"items": [task("mean", net), observation("other")], "detail_ids": ["mean"]}
        published = call_mcp_tool(process, TOOL, {"task": batch}, 4)
        assert published["status"] == "ok"
        args["since_token"] = published["snapshot_token"]
        assert "site_counts_disagree" in repr(call_mcp_tool(process, TOOL, {"task": args}, 5)["caveats"])
        view["site_count"] = 3
        view["components"][0]["site_count"] = 2
        # Both reservoirs use one particle per reference site at 1 mol/L.
        # Using three physical sites to infer the reference volume is wrong.
        view.update(volume_nm3=2e24 / Avogadro, volume_source_ref="synthetic unit activity")
        for i, (change, reason) in enumerate((
            ({"volume_nm3": 3e24 / Avogadro}, "volume_disagrees_with_ideal_1M_capacity"),
            ({"volume_source_ref": None}, "volume_and_source_together"),
            ({"exchange_model": "closed"}, "refill_requires_open_exchange"),
            ({"refill_protocols": {"unknown": view["refill_protocols"]["CO"]}},
             "refill_requires_mapped_reservoir"),
            ({"product_barrier_covariance": dict(
                steps=view["product_steps"], covariance_ev2=[[0.01, 0], [0, 0.01]], source_ref="synthetic",
            )}, "conditional_barrier_covariance_requires_shared_precursor"),
        ), 10):
            invalid = deepcopy(args)
            invalid["snapshot_page"]["inspect"]["finite_film"].update(change)
            denied = call_mcp_tool(process, TOOL, {"task": invalid}, i)
            assert denied["status"] == "BLOCK" and reason in repr(denied["caveats"])
        partial = call_mcp_tool(process, TOOL, {"task": args}, 6)["finite_film"]
        assert partial["status"] == "partial" and partial["product_selectivity"] is None
    del view["stop_time_s"]
    view["checkpoint"] = partial["checkpoint"]
    with _bridge_process() as restarted:
        out = call_mcp_tool(restarted, TOOL, {"task": args}, 7)["finite_film"]
        del view["checkpoint"]
        assert call_mcp_tool(restarted, TOOL, {"task": args}, 8)["finite_film"] == out
    selected = out["product_selectivity"]
    assert selected["normalization"] == "per_catalytic_site"
    assert selected["catalytic_sites_per_reference_site"] == 1.5
    assert out["reference_sites_per_cell"] == 2
    assert out["volume"]["value_nm3"] == pytest.approx(2e24 / Avogadro)
    assert out["amount_per_activity"] == {"CO": 2, "NH3": 2}
    assert all(r["inventory_audit"]["status"] == "verified" for r in out["replicas"])
    names = selected["product_order"]
    counts = np.array([[r["product_counts"][n] for n in names] for r in out["replicas"]])
    assert counts.sum() > 0
    for label, count in (("site", 3), ("reference_site", 2)):
        flux = counts / (count * net["time_s"])
        assert selected[f"flux_per_{label}_s"] == pytest.approx(dict(zip(names, flux.mean(0), strict=True)))
        assert np.asarray(selected[f"sampling_covariance_per_{label}_s2"]) == pytest.approx(
            np.cov(flux.T, ddof=1) / len(flux))


def test_neb_consumer_keeps_source_identity_and_rejects_invalid_mode_receipts(run):
    from test_periodic_neb_handoff import network, receipt

    report = receipt()
    net = network(report)
    net["steps"][-1]["ts"] = " diffusion "
    baseline = run(net)["rates"][-1]
    assert baseline["ts"] == "diffusion"
    assert baseline["neb_evidence"]["qualification_id"] == report["qualification_id"]
    assert baseline["neb_evidence"]["full_frequency_modes_checked"] is False
    states = report["harmonic_barriers"]["states"]
    for label, state in states.items():
        state["modes"] = [{"index": 1, "imaginary": label == "transition"}]
    complete = run(net)["rates"][-1]
    assert complete["neb_evidence"]["full_frequency_modes_checked"] is True
    assert complete["neb_evidence"]["excluded_imaginary_mode_index"] == 1
    saddle = states["transition"]
    for key, bad in (
        ("outcar_sha256", "truncated"),
        ("outcar_sha256", True),
        ("excluded_imaginary_mode_indices", [False]),
        ("excluded_imaginary_mode_indices", [0]),
        ("excluded_imaginary_mode_indices", "1"),
        ("modes", [{"index": 1, "imaginary": False}]),
        ("modes", [{"index": 2, "imaginary": True}]),
        ("modes", [{"index": True, "imaginary": True}]),
        ("modes", []),
    ):
        saved, saddle[key] = saddle[key], bad
        run(net, "invalid_neb_frequency_evidence")
        saddle[key] = saved
    assert run(net)["rates"][-1] == complete
    duplicate = deepcopy(net["steps"][-1])
    duplicate["ts"] = "other"
    duplicate["neb"]["report"]["qualification_id"] = " neb "
    net["steps"].append(duplicate)
    run(net, "periodic_qualification_already_bound_to_channel")


def test_interface_rejects_unrepresentable_pressures_and_underresolved_production(run):
    pytest.importorskip("cantera")
    native = example("cantera-surface-native")
    for pressure in (1e-318, 1e308):
        native["cantera_surface"].update(pressure_pa=pressure, steady_state=False,
                                         sample_times_s=[0], time_s=1e-13)
        run(native, "cantera_gas_pressure_out_of_range")
    for field, bad, message in (
        ("surface_phase", "diamond_100", "phase_not_allowed"),
        ("gas_mole_fractions", {"CH4": 0.75}, "gas_mole_fractions_must_sum_to_one"),
        ("surface_coverages", {"PT(S)": 0.5}, "surface_coverages_must_sum_to_one"),
        ("sample_times_s", [0.0001, 0], "sample_times_must_be_ordered"),
    ):
        case = example("cantera-surface-native")
        case["cantera_surface"][field] = bad
        run(case, message)
    mapped = example("cantera-pathway")
    net = mapped["cantera_mapped"]["network"]
    net["species"]["A"]["pressure_bar"] = 5e-11
    net.update(time_s=0.5, sample_times_s=[0, 0.1, 0.5])
    low = run(mapped)
    endpoint = low["endpoint"]
    assert 0 < endpoint["reservoir_production_per_site_s"]["B"] < net["residual_tolerance_s_inv"]
    assert endpoint["gas_flux_resolution_per_site_s"]["B"] == net["residual_tolerance_s_inv"]
    assert endpoint["selectivity"] is low["sensitivity"]["selectivity_per_ev"] is None
    assert low["sensitivity"]["steady_control"]["products"]["B"] == {
        "status": "positive_resolved_production_required"
    }
    net["steps"][0]["coverage_barrier"] = electrochemistry("film-pathway")["steps"][0]["coverage_barrier"]
    run(mapped, "cantera_mapping_does_not_support_coverage_barriers")
    del net["steps"][0]["coverage_barrier"]
    net["species"]["A"]["pressure_bar"] = 0.75
    assert run(mapped)["endpoint"]["selectivity"] == {"B": 1}


def test_md_conditioned_control_keeps_other_steps_and_baseline(run):
    from test_md_profile_handoff import coupled, profile

    data = coupled(profile.__wrapped__())
    data["sensitivity_ev"] = {"tsC": 1e-30, "tsN": 0.0001}
    first = run(data)
    unresolved = first["sensitivity"]["tsC"]
    assert unresolved["status"] == "unresolved" and "selectivity_per_ev" not in unresolved
    assert unresolved["reason"] == "barrier_step_below_numerical_resolution"
    data["sensitivity_ev"]["tsC"] = 0.0001
    corrected = run(data)
    assert first["sensitivity"]["tsN"] == corrected["sensitivity"]["tsN"]
    assert first["selectivity"] == corrected["selectivity"]
    assert first["yield_per_site"] == corrected["yield_per_site"]
    for step in corrected["sensitivity"].values():
        assert abs(sum(step["selectivity_per_ev"].values())) < 1e-9
    assert corrected["sensitivity"]["tsC"]["selectivity_per_ev"]["COout"] < 0


def test_protocol_rejects_mixed_conventions_and_invalid_energy_brackets(run):
    data = electrochemistry("film-pathway")
    response = data["potential_response"]
    points = response["points"]
    data["che"] = electrochemistry("split_che")["che"]
    run(data, "requires_one_electrochemical_convention")
    del data["che"]
    response["points"] = points[::-1]
    run(data, "requires_strictly_increasing_potentials")
    response["points"] = points
    for key, value, error in (
        ("reference_potential_v", 0.15, "reference_missing_from_grid"),
        ("require_verified_constant_potential", True, "no_verified_constant_potential_evidence"),
        ("temperature_k", 310, "incompatible_potential_energy_context"),
    ):
        run(dict(data, potential_response=response | {key: value}), error)
    grid = points[1]["transition_ev"]
    del grid["ads"]
    run(data, "incomplete_potential_energy_grid")
    grid["ads"] = -0.01
    run(data, "negative_directional_barrier_in_potential_interval:ads")
    grid["ads"] = 0.73
    step = data["steps"][1]
    step["ts"] = "ads"
    run(data, "requires_unique_saddles_and_implicit_electrons")
    step["ts"] = "release"
    assert run(data)["segments"][0]["potential_response"]["interpolation_bracket_v"] == [0, 0.2]


def test_slow_spectator_blocks_drifting_control_until_late_window(run):
    pytest.importorskip("cantera")
    args = example("cantera-pathway")
    mapped = args["cantera_mapped"]
    net = mapped["network"]
    net.update(initial={"*": 0.2, "X": 0, "I": 0.8}, residual_tolerance_s_inv=1e-4,
               time_s=20000, sample_times_s=[10000, 20000])
    net["species"]["I"] = dict(net["species"]["X"], formula="N2")
    net["species"]["N2"] = dict(net["species"]["B"], formula="N2")
    prefactor = Boltzmann * 300 / Planck
    slow = 5e-5
    net["steps"].append(dict(
        net["steps"][1], ts="slow", reactants={"I": 1}, products={"N2": 1, "*": 1},
        forward_barrier_ev=KT * math.log(prefactor / slow), connectivity_evidence="analytic desorption",
    ))

    def product_flux(time, shift):
        k1 = prefactor * math.exp(-(0.76 + shift) / KT)
        k2 = prefactor * math.exp(-0.79 / KT)
        decay = 2.5 * k1 + k2
        transient = 0.8 * (math.exp(-slow * time) - math.exp(-decay * time)) / (decay - slow)
        return 1.5 * k1 * k2 * (-math.expm1(-decay * time) / decay - transient)

    early = run(args)
    for row in early["history"]:
        assert row["residual_s_inv"] < net["residual_tolerance_s_inv"]
        assert row["reservoir_production_per_site_s"]["B"] == pytest.approx(
            product_flux(row["time_s"], 0), abs=1e-9)
    control = early["sensitivity"]["steady_control"]
    assert control["reason"] == "product_flux_drift_exceeds_tolerance"
    assert "products" not in control
    assert control["max_product_flux_drift_per_site_s"] == pytest.approx(
        max(product_flux(20000, h) - product_flux(10000, h) for h in (-1e-4, 0, 1e-4)), abs=1e-9)
    net.update(time_s=5e5, sample_times_s=[2.5e5, 5e5])
    recovered = run(args)["sensitivity"]["steady_control"]
    assert recovered["products"]["B"]["status"] == "evaluated"
    drift = recovered["max_product_flux_drift_per_site_s"]
    assert 1e-8 < drift < net["residual_tolerance_s_inv"]
    mapped["sensitivity"]["flux_drift_tolerance_per_site_s"] = 1e-8
    assert run(args)["sensitivity"]["steady_control"]["reason"] == "product_flux_drift_exceeds_tolerance"
    net["sample_times_s"] = []
    assert run(args)["sensitivity"]["steady_control"]["reason"] == "requires_two_sample_times"


def test_closed_kinetics_stiff_pair_and_separated_timescales(run):
    energy = skill_example("chem-reaction-kinetics", "chem_compute_project_free_energy",
                           case="fast-isomerization-free-energies")
    net = example("fast-isomerization")
    prefactor = Boltzmann * 300 / Planck
    for duration in (1e-25, 1e-10, 1.0):
        net["time_s"] = duration
        pair = run(net, energy=energy)
        kf, kr = [prefactor * math.exp(-energy_ev / KT) for energy_ev in (0.20, 0.18)]
        expected = -math.expm1(-(kf + kr) * duration) * kf / (kf + kr)
        assert pair["coverage"]["B"] == pytest.approx(expected, rel=1e-12, abs=0)
        assert pair["propagation"]["method"] == "analytic_reversible_pair.v1"

    # Two independent binary variables form a four-state network. Nearly
    # equilibrated fast pairs must not destroy the remaining slow transient.
    rows = energy["states"]
    rows[1]["delta_static_ev"] = 0
    rows[2]["delta_static_ev"] = 0.02
    for name in ("C", "D"):
        rows.append(dict(rows[0], state_id=name, evidence=[name + "-freq"]))
        net["initial"][name] = 0
    for a, b, barrier in [("C", "D", 0.02), ("A", "C", 0.8), ("B", "D", 0.8)]:
        ts = "ts" + a + b
        rows.append(dict(rows[2], state_id=ts, delta_static_ev=barrier, evidence=[ts + "-freq"]))
        net["steps"].append(dict(reactant=a, product=b, ts=ts, verified_endpoints=[a, b],
                                 connectivity_evidence=ts + ".irc"))
    energy["reference_stoichiometry"] = {row["state_id"]: {"H2": -1} for row in rows}
    for duration in (1e-13, 1.0, 20.0):
        net["time_s"] = duration
        result = run(net, energy=energy)
        fast, slow = [-0.5 * math.expm1(-2 * duration * prefactor * math.exp(-b / KT))
                      for b in (0.02, 0.8)]
        assert result["coverage"] == pytest.approx({
            "A": (1 - fast) * (1 - slow), "B": fast * (1 - slow),
            "C": (1 - fast) * slow, "D": fast * slow,
        }, abs=1e-13)
        assert result["propagation"]["max_column_defect_before_normalization"] < 1e-13
    assert result["propagation"]["squarings"] > 32


def test_molecular_isotope_thermal_and_barrier_bridge(run):
    """Synthetic internal isomerization with an explicitly unchanged environment on a model site."""
    pytest.importorskip("cantera")
    from test_campaign_molecular_kinetics import model

    eh = physical_constants["Hartree energy"][0] / elementary_charge
    kj = elementary_charge * Avogadro / 1000
    observed = []
    for label, formula, mass, correction in (("H", "CH2O", 1.0078, .04), ("D", "CHDO", 2.0141, .056)):
        data = model()
        report = data["molecular"]
        report["analysis_id"] = "synthetic-" + label
        masses = [12., 15.995, 1.0078, mass]
        for row, electronic, thermal in zip(report["conformers"], [0, -.01, .74], [.02, .02, correction], strict=True):
            g = -10 + (electronic + thermal) / eh
            row.update(isotope_masses_amu=masses, sha256=sha256((label + row["species"]).encode()).hexdigest(),
                       electronic_hartree=-10 + electronic / eh, thermal_correction_hartree=thermal / eh,
                       g_hartree=g, printed_g_hartree=g)
            report["ensembles"][row["species"]]["g_hartree"] = g
        a, b, ts = report["conformers"]
        path = ts["irc"]
        path["atomnos"] = [6, 8, 1, 1]
        for role, member in zip(["reactant", "product", "forward", "reverse"], [a, b, ts, ts], strict=True):
            path["records"].setdefault(role, {}).update(
                sha256=member["sha256"], isotope_masses_amu=masses, atom_map=[0, 1, 2, 3])
        report["reactions"][0].update(forward_barrier_kj_mol=(.72 + correction) * kj,
                                       reverse_barrier_kj_mol=(.73 + correction) * kj, delta_g_kj_mol=-.01 * kj)
        rate = run(data)["rates"][0]
        assert rate["forward_s_inv"] / rate["reverse_s_inv"] == pytest.approx(math.exp(.01 / KT))

        opts = example("cantera-pathway")["cantera_mapped"]
        net = opts.pop("network")
        opts.pop("sensitivity")
        opts["source"] = report["analysis_id"]
        species = net["species"]
        species["Y"] = dict(species["X"])
        net["initial"]["Y"] = 0
        for state in [*species.values(), *net["steps"]]:
            state.update(reference_state="gas-1atm", method_profile="HF-fixture")
        for name in ("A", "B", "X", "Y"):
            species[name].update(formula=formula, g_ev=rate["reaction_ev"] if name in {"Y", "B"} else 0)
        for name in ("A", "B"):
            species[name].update(pressure_bar=1.01325 if name == "A" else 0, standard_pressure_bar=1.01325)
        del species["A"]["g_ev"]
        binding = net["molecular_thermal"] = dict(
            species="A", sha256=a["sha256"], method_profile="HF-fixture", formula=formula,
            alignment_ref="synthetic A Gibbs zero", aligned_electronic_ev=-.02,
            isotope_masses_amu=masses, required_environment="gas", report=report,
        )
        net["steps"][1].update(reactants={"Y": 1}, forward_barrier_ev=.76)
        net["steps"].insert(1, dict(net["steps"][0], ts="TS", reactants={"X": 1}, products={"Y": 1},
                                    forward_barrier_ev=rate["forward_barrier_ev"],
                                    connectivity_evidence=report["analysis_id"]))
        if label == "D":
            binding["formula"] = species["A"]["formula"] = "CD2O"
            run(net, "molecular_thermal_deuterium_count_mismatch")
            binding["formula"] = species["A"]["formula"] = formula
            binding["applied_corrections"] = ["thermal"]
            run(net, "molecular_reference_or_species_mismatch")
            del binding["applied_corrections"]
        from chem_compute_campaign.open_kinetics import resolved_open_network

        parent = run(net)
        assert parent["molecular_thermal"]["standard_gibbs_ev"] == pytest.approx(0)
        opts["network"] = resolved_open_network(parent, preserve_pressures=True)
        native = run({"cantera_mapped": opts})
        assert native["steady"]["status"] == "within_endpoint_tolerance"
        e = native["endpoint"]
        assert e["forward_flux_per_site_s"][1] / e["coverage"]["X"] == pytest.approx(rate["forward_s_inv"])
        assert e["reverse_flux_per_site_s"][1] / e["coverage"]["Y"] == pytest.approx(rate["reverse_s_inv"])
        observed.append((rate["forward_s_inv"], e["reservoir_production_per_site_s"]["B"]))
    local, total = (h / d for h, d in zip(*observed, strict=True))
    assert local == pytest.approx(math.exp(.016 / KT))
    assert 1 < total < local


def test_molecular_pair_and_film_birth_death_use_their_own_directions(run):
    from chem_compute_campaign.bridge_finite_film import _reversible_endpoint
    from test_campaign_molecular_kinetics import model

    data = model()
    molecular = data["molecular"]
    conversion = physical_constants["Hartree energy"][0] * Avogadro / 1000
    molecular["conformers"][2].update(
        g_hartree=-9.999, electronic_hartree=-9.999, printed_g_hartree=-9.999,
    )
    molecular["ensembles"]["TS"]["g_hartree"] = -9.999
    molecular["reactions"][0].update(
        forward_barrier_kj_mol=0.001 * conversion, reverse_barrier_kj_mol=0.011 * conversion,
    )
    out = run(data)
    equilibrium = math.exp(-0.01 * physical_constants["Hartree energy"][0] / (Boltzmann * 300))
    assert out["fractions"]["A"] == pytest.approx(equilibrium / (1 + equilibrium), rel=1e-10)
    assert out["propagation"]["method"] == "analytic_reversible_pair.v1"
    # A single particle with two sites adsorbs at twice the per-site hazard.
    rate = dict(forward_s_inv=3e12, reverse_s_inv=1e12)
    reference = _reversible_endpoint(2, (rate, {}, 2, 1, 0, {}, 1), 1.0)
    assert reference["expected_occupied_sites"] == pytest.approx(0.75)
    assert reference["expected_reservoir_count"] == pytest.approx(0.25)


def test_same_irc_and_stationary_identity_cannot_accelerate_a_channel_twice(run):
    from test_campaign_molecular_kinetics import model

    data = model()
    report = data["molecular"]
    saddle = report["conformers"][-1]
    saddle["stationary_identity"] = "a" * 64
    records = saddle["irc"]["records"]
    for index, name in enumerate(("forward", "reverse"), 4):
        records[name] = dict(sha256=str(index) * 64, segment=dict(segment_index=0))
    original = run(data)
    second = deepcopy(saddle)
    second.update(species="TS-B", sha256="b" * 64)
    report["conformers"].append(second)
    report["ensembles"]["TS-B"] = deepcopy(report["ensembles"]["TS"])
    report["reactions"].append(dict(report["reactions"][0], ts="TS-B"))
    run(data, "duplicate_stationary_irc_channel:TS:TS-B")
    other = second["irc"]["records"]
    other["forward"], other["reverse"] = other["reverse"], other["forward"]
    run(data, "duplicate_stationary_irc_channel:TS:TS-B")
    second["stationary_identity"] = "c" * 64
    other["forward"]["sha256"] = "d" * 64
    other["reverse"]["sha256"] = "e" * 64
    distinct = run(data)
    assert len(distinct["rates"]) == 2 and distinct["rates"][0] == original["rates"][0]


def test_molecular_consumer_checks_signed_modes_and_segment_identity(run):
    from test_campaign_molecular_kinetics import model

    data = model()
    report = data["molecular"]
    state, _, saddle = report["conformers"]
    saddle.update(frequencies_cm1=[125, -100, 240], expected_mode_count=3,
                  imaginary_modes=[{"mode_index": 1, "frequency_cm1": -100}])
    baseline = run(data)
    for row, field, bad, error in (
        (saddle, "imaginary_cm1", [False], "unverified_saddle"),
        (saddle, "imaginary_cm1", [100], "unverified_saddle"),
        (saddle, "imaginary_cm1", "0", "unverified_saddle"),
        (saddle, "frequencies_cm1", [125, 100, 240], "imaginary_mode_mismatch"),
        (saddle, "expected_mode_count", 2, "invalid_molecular_spectrum"),
        (saddle["imaginary_modes"][0], "mode_index", 0, "imaginary_mode_mismatch"),
        (saddle["irc"]["records"]["reactant"]["segment"], "segment_index", False,
         "irc_endpoint_mismatch"),
        (state, "imaginary_cm1", [-10], "unverified_molecular_minimum"),
        (data, "initial", {"A": True, "B": False}, "invalid_molecular_fractions"),
        (data, "time_s", True, "complete_molecular_analysis_required"),
        (report["reactions"][0], "reactants", {"A": True}, "complete_unimolecular_step_required"),
    ):
        original, row[field] = row[field], bad
        run(data, error)
        row[field] = original
    assert run(data) == baseline


@pytest.fixture
def saved_history(run):
    def save(name, temperature, points):
        history = [dict(time_s=t, rates=dict(gas_species_net_production={"CH4": value},
                                             gas_flux_resolution={"CH4": 0.0})) for t, value in points]
        record = dict(type="cantera_surface_transient", kind="prediction", engine="Cantera",
                      cantera_version="synthetic", mechanism="demo", gas_phase="gas", surface_phase="surface",
                      temperature_k=temperature, endpoint_kind="transient", initial_coverages={"*": 1.0},
                      units=dict(temperature="K", pressure="Pa", gas_net_interface_production="kmol_m^-2_s^-1",
                                 gas_flux_resolution="kmol_m^-2_s^-1"),
                      provenance=dict(mechanism_file_sha256={"demo": "a"*64}),
                      standard_state=dict(gas_pressure_pa=101325, gas_composition={"CH4": 1.0}),
                      history=history, rates=history[-1]["rates"])
        (run.project_root / name).write_text(json.dumps(record))
        return record

    return save


def test_cantera_history_steady_plan_uses_terminal_pair_and_full_restart_budget(run, saved_history):
    def record(temp):
        doc = saved_history(f"{temp}.json", temp, [(0, -1), (1, -2), (2, -2)])
        doc.update(mechanism="ptcombust.yaml", surface_phase="Pt_surf", initial_coverages={"PT(S)": 1.},
                   steady=dict(requested=False, status="within_tolerance", residual_s_inv=0.,
                               residual_resolution_s_inv=0., tolerance_s_inv=1e-6))
        doc["provenance"].update(configuration_policy="allowlisted_bundled_mechanism",
                                  mechanism_file_sha256={"ptcombust.yaml": "a" * 64, "gri30.yaml": "b" * 64})
        doc["standard_state"]["site_density_mol_cm2"] = 2.7e-9
        doc["units"].update(coverage_derivative="s^-1", coverages="fraction_of_surface_sites")
        for row in doc["history"]:
            row["rates"].update(max_abs_coverage_derivative_s_inv=0., residual_resolution_s_inv=0.)
        return doc

    first, other = record(500), record(950)
    entry = first["history"][1]["rates"]
    entry["max_abs_coverage_derivative_s_inv"] = .1
    window = dict(prediction=first, compare_prediction=other, start_s=0, end_s=1,
                  species=["CH4"], formula="trapezoid")

    def plan(limit=1, seconds=5):
        cfg = dict(next_time_s=5., max_total_time_s=seconds, max_solves=limit, max_rate_drift_kmol_m2_s=.01)
        reply = run(dict(cantera_history_window=dict(window, steady_plan=cfg)))
        assert not reply["solver_invocations"] and not reply["steady_plan"]["submitted"]
        return reply["steady_plan"]

    low, high = plan()["rows"]
    assert low["status"] == "proposed" and high["status"] == "within_tolerance"
    trial = low["handoff"]["cantera_surface"]
    assert trial["temperature_k"] == 500 and trial["surface_coverages"] == first["initial_coverages"]
    assert trial["sample_times_s"] == [2., 3.5] and trial["time_s"] == 5
    assert not trial["selectivity_products"]  # the monitored feed is not a declared product
    assert not plan(limit=0)["proposed_solves"] and not plan(seconds=3)["proposed_solves"]
    other["history"][1]["rates"]["gas_species_net_production"]["CH4"] = -3.
    assert plan()["rows"][1]["status"] == "deferred"
    assert plan(limit=2, seconds=10)["proposed_solves"] == 2
    entry["max_abs_coverage_derivative_s_inv"] = 0.
    other["history"][1]["rates"]["gas_species_net_production"]["CH4"] = -2.
    assert plan()["proposed_solves"] == 0
    first["steady"]["status"] = "unresolved"
    assert plan()["rows"][0]["status"] == "unavailable"


def test_research_window_binds_reviewed_pair_and_reuses_archives(run, saved_history):
    question = "CO 的比例升高,可我想提高的是单位面积产量,这两个温度究竟怎么选?"
    archives = []
    for name, temperature, rates in (("lo.json", 800, [6, 1]), ("hi.json", 900, [1, 3])):
        record = saved_history(name, temperature, [(0, -1), (2, -1)])
        record["standard_state"]["gas_composition"].update(CO=0, CO2=0)
        for row, co in zip(record["history"], rates, strict=True):
            row["rates"]["gas_species_net_production"].update(CO=co, CO2=3)
            row["rates"]["gas_flux_resolution"].update(CO=0, CO2=0)
        path = run.project_root / name
        path.write_text(json.dumps(record))
        archives.append(dict(archive=dict(path=name, sha256=sha256(path.read_bytes()).hexdigest(),
                                          project_root_sha256=sha256(str(run.project_root).encode()).hexdigest())))
    window = dict(prediction=archives[0], compare_prediction=archives[1], start_s=0, end_s=2,
                  formula="trapezoid", species=["CO", "CO2"], product_pair=["CO", "CO2"])
    task = dict(task_id="reuse-histories", task_family="microkinetics", gate_status="PASS",
                handoff=dict(cantera_history_window=window))

    def plan(goal=question, execute=False):
        return run.call("chem_compute_research_orchestrate", project_root=str(run.project_root),
                        research_question=goal, available_resources={"kinetic_task": task}, execute=execute)

    for goal in (question.replace("CO", "H₂"), question.replace("CO", "CO2⁻"), "比较两个温度的电池寿命"):
        assert not plan(goal)["plan"]["steps"]
    task.pop("gate_status")
    assert not plan()["plan"]["steps"]
    task["gate_status"] = "PASS"
    window.pop("compare_prediction")
    assert not plan()["plan"]["steps"]
    window["compare_prediction"] = archives[1]
    assert plan()["planning_status"] == "ready"
    result = plan(execute=True)
    assert result["status"] == "completed" and not result["side_effects_executed"]
    first = result["completed_steps"][0]["result"]["required_followups"][0]
    second = first["sampling_check"]["second"]
    assert first["solver_invocations"] == 0
    assert first["net_amount_per_area"]["CO"] > second["net_amount_per_area"]["CO"]
    assert first["end_net_rate_per_area"]["CO"] < second["end_net_rate_per_area"]["CO"]
    task["task_id"] = "stale-histories"
    archives[1]["archive"]["sha256"] = "0" * 64
    stale = plan(execute=True)
    assert stale["status"] != "completed" and "cantera_archive_sha256_mismatch" in repr(stale)


def test_cantera_branch_hypothesis_discovery(run):
    for query in ("稳定中间体还是降低某步势垒更能解释分支比例?",
                  "反应分流由吸附态稳定性还是过渡态能量变化造成?"):
        hit = run.call("chem_compute_list_tools", query=query)["tools"][0]
        assert hit["name"] == TOOL and "handoff.cantera_compare.conditions" in hit["description"]
    for query in ("如何比较中间体的几何结构?", "查看项目任务进度", "统计树上分支比例"):
        assert TOOL not in {t["name"] for t in run.call("chem_compute_list_tools", query=query)["tools"]}
    assert "conditions" in run({"cantera_schema": "compare"})["required"]


def _branch_network():
    task = skill_example(
        "chem-reaction-kinetics", TOOL, case="branch-rate-control", reference="product-control.md",
    )["task"]["items"][0]
    network = task.pop("handoff")
    for key in ("condition_sweep", "steady_review"):
        network.pop(key)
    for species in network["species"].values():
        if "activity" in species:
            species.update(pressure_bar=species.pop("activity"), standard_pressure_bar=1)
    return task, network


def test_kinetic_isotope_exchange_inventory():
    from chem_compute_campaign.open_kinetics import OpenNetwork, _compile, _kinetic_composition

    assert _kinetic_composition("DyD2") == {"Dy": 1, "D": 2}
    assert _kinetic_composition("HD") == {"H": 1, "D": 1}
    assert _kinetic_composition("D2O") == {"D": 2, "O": 1}
    with pytest.raises(ValueError, match="Unknown chemical symbol: Dq"):
        _kinetic_composition("Dq2O")
    net = example("cantera-pathway")["cantera_mapped"]["network"]
    species = net["species"]
    species["A"]["formula"] = species["X"]["formula"] = "HD"
    species["B"]["formula"] = "D2O"
    species["water"] = dict(species["A"], formula="HDO")
    species["hydrogen"] = dict(species["B"], formula="H2")
    # HD* + HDO <-> * + D2O + H2
    net["steps"][1]["reactants"]["water"] = 1
    net["steps"][1]["products"]["hydrogen"] = 1
    _compile(OpenNetwork.model_validate(net))
    species["hydrogen"]["formula"] = "HD"
    with pytest.raises(ValueError, match="atom_or_charge_balance_failure:release"):
        _compile(OpenNetwork.model_validate(net))


def test_cantera_isotope_branch_local_and_total_ratios(run):
    pytest.importorskip("cantera")
    _, network = _branch_network()
    rows = []
    for name, ts in (("H", None), ("D_same", None), ("D_entry", "in"), ("D_exit", "outB")):
        net = deepcopy(network)
        for species in net["species"].values():
            if species["formula"]:
                species["formula"] = "C3H6O" if name == "H" else "C3H5DO"
        for step in net["steps"]:
            if step["ts"] == ts:
                step["forward_barrier_ev"] += KT * math.log(2)
        rows.append(dict(id=name, input=dict(network=net, site_density_mol_cm2=2e-9,
                         site_density_ref="fixture", source=name, selectivity_products=["B", "C"])))
    result = run({"cantera_compare": {"conditions": rows}})
    assert result["evaluated"] == 4
    for row in result["conditions"]:
        assert row["steady"]["status"] == "within_endpoint_tolerance"
        assert row["comparison"]["max_abs_log_equilibrium_ratio_difference"] < 1e-10
    h, unchanged, entry, branch = [row["endpoint"] for row in result["conditions"]]

    def total(point):
        rates = point["reservoir_production_per_site_s"]
        return rates["B"] + rates["C"]

    assert total(h) == pytest.approx(total(unchanged))
    for index, (case, reactant, ratio, fraction) in enumerate((
        (entry, "*", 1.5, 0.5), (branch, "X*", 7 / 6, 1 / 3),
    )):
        # Unit feed activity; each step has one surface reactant. Compare k, not flux.
        kh = h["forward_flux_per_site_s"][index] / h["coverage"][reactant]
        kd = case["forward_flux_per_site_s"][index] / case["coverage"][reactant]
        assert kh / kd == pytest.approx(2)
        assert total(h) / total(case) == pytest.approx(ratio)
        assert case["selectivity"]["B"] == pytest.approx(fraction)


def test_cantera_branch_comparison_is_a_preview_not_a_solve(run):
    task, network = _branch_network()
    rows = []
    for name, shift in (("state", -0.03), ("saddle", 0)):
        net = deepcopy(network)
        net["species"]["X*"]["g_ev"] += shift
        for step in net["steps"]:
            step["forward_barrier_ev"] -= shift * step["reactants"].get("X*", 0)
            if name == "saddle" and step["ts"] == "outB":
                step["forward_barrier_ev"] -= 0.03
        rows.append(dict(id=name, input=dict(network=net, site_density_mol_cm2=2e-9,
                         site_density_ref="fixture", source=name, selectivity_products=["B", "C"])))
    task["handoff"] = {"cantera_compare": {"conditions": rows}}
    question = "稳定中间体还是降低某步势垒更能解释分支比例?"

    def preview(goal, supplied, execute=False):
        reply = run.call("chem_compute_research_orchestrate", research_question=goal,
                         project_root=str(run.project_root), available_resources={"kinetic_task": supplied},
                         execute=execute)
        assert reply["side_effects_executed"] is False
        return reply

    for goal, flag in ((question, False), (question + "只查不执行。", True)):
        reply = preview(goal, task, flag)
        assert not reply["information_requests"] and not reply["plan"]["steps"]
        assert reply["analysis_handoff"]["comparison_request"] == {"tool": TOOL, "arguments": {"task": task}}
    assert "analysis_handoff" not in preview("比较中间体几何结构", task)
    assert "analysis_handoff" not in preview(question + "本轮禁止 Cantera", task)
    assert "analysis_handoff" not in preview(question, dict(task, gate_status="BLOCK"))
    rows[1]["input"]["selectivity_products"] = ["B", "A"]
    assert "analysis_handoff" not in preview(question, task)
    rows[1]["input"].pop("network")
    assert "analysis_handoff" not in preview(question, task)


def test_cantera_window_discovery_distinguishes_amount_from_share(run):
    for query in ("CO 的比例升高,可我想提高的是单位面积产量,这两个温度究竟怎么选?",
                  "Cantera 同一时间窗的累计净量与瞬时份额如何比较?"):
        tools = run.call("chem_compute_list_tools", query=query, detail="full")["tools"]
        assert tools[0]["name"] == TOOL
        assert "cantera_history_window" in tools[0]["description"]


def test_cantera_window_product_pair_resolves_each_basis_separately(run, saved_history):
    record = saved_history("pair.json", 800, [(0, -1), (2, -1)])
    record["standard_state"]["gas_composition"].update(CO=0, CO2=0)
    for row, co in zip(record["history"], [1, 3], strict=True):
        row["rates"]["gas_species_net_production"].update(CO=co, CO2=3)
        row["rates"]["gas_flux_resolution"].update(CO=1e-10, CO2=1e-10)
    request = dict(prediction=record, start_s=0, end_s=2, formula="trapezoid",
                   species=["CH4", "CO", "CO2"], product_pair=["CO", "CO2"])
    payload = dict(cantera_history_window=request)
    pair = run(payload)["pair_distribution"]
    end, amount = pair["instantaneous"], pair["cumulative"]
    assert end["time_s"] == 2 and end["denominator"] == 6 and end["denominator_unit"] == "kmol_m^-2_s^-1"
    assert end["molar_fractions"] == {"CO": .5, "CO2": .5}
    assert amount["denominator_species"] == ["CO", "CO2"] and amount["denominator"] == 10
    assert amount["denominator_unit"] == "kmol_m^-2" and amount["molar_fractions"] == {"CO": .4, "CO2": .6}
    request["plot_pair"] = True
    plot = run(payload)["pair_plot"]
    assert plot["status"] == "ok" and plot["document"]["y_axis"]["unit"] == "fraction"
    series = plot["document"]["datasets"]
    assert [d["points"][0]["y"] for d in series] == [.5, .4, .5, .6]
    for dataset in series:
        src = dataset["source"]["point_sources"]["0"]
        assert src["denominator_species"] == ["CO", "CO2"]
        assert src["numerator"] / src["denominator"] == dataset["points"][0]["y"]
    record["rates"]["gas_species_net_production"]["CO"] = 1e-11
    result = run(payload)
    assert result["pair_plot"]["status"] == "partial"
    assert result["pair_plot"]["document"]["datasets"][0]["points"][0]["y"] is None
    pair = result["pair_distribution"]
    assert pair["instantaneous"]["molar_fractions"] is None
    assert pair["instantaneous"]["unavailable"] == {"CO": "unresolved"}
    assert pair["cumulative"]["molar_fractions"] is not None

    # Reopen a saved plot, not a prediction: missing shares stay blank while the net amount is retained.
    import csv

    def export(path, doc):
        def call(operation, **args):
            return run.call("chem_compute_call_tool", server="visualization", tool="visualization_scientific_plot",
                            arguments=dict(operation=operation, project_root=str(run.project_root),
                                           path=path + ".plot.json", **args))["result"]

        assert call("save", document=doc)["status"] == "saved"
        return call("export", format="csv", output_stem=path)

    document = result["pair_plot"]["document"]
    assert export("window", document)["status"] == "exported"
    with (run.project_root / "window.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for row in rows:
        assert json.loads(row["denominator_species"]) == ["CO", "CO2"]
        assert json.loads(row["sample_times_s"]) == [0, 2]
        assert float(row["temperature_k"]) == 800
        if row["basis"] == "instantaneous":
            assert row["plotted_value"] == "" and json.loads(row["unavailable"]) == {"CO": "unresolved"}
            assert row["numerator_unit"] == "kmol_m^-2_s^-1"
        else:
            assert row["numerator_unit"] == "kmol_m^-2"
            assert float(row["numerator"]) / float(row["denominator"]) == float(row["plotted_value"])
    for field, value in (("denominator", 2), ("numerator", 4), ("time_s", 3)):
        bad = deepcopy(document)
        bad["datasets"][0]["source"]["point_sources"]["0"][field] = value
        assert export(field, bad)["status"] == "blocked"
        assert not (run.project_root / (field + ".csv")).exists()

    request["product_pair"] = ["CH4", "CO2"]
    pair = run(payload)["pair_distribution"]
    for basis in ("instantaneous", "cumulative"):
        assert pair[basis]["molar_fractions"] is None and pair[basis]["unavailable"] == {"CH4": "net_consumption"}
    request["product_pair"] = ["CO", "CO"]
    run(payload, "choose_two_distinct_cantera_window_species")


def test_cantera_window_common_sampling_from_archives(run, saved_history):
    payload = example("cantera-window-sampling")
    window = payload["cantera_history_window"]
    window.update(species=["CH4"], end_s=2)

    saved_history("cold.json", 800, [(0, -2), (2, -2)])
    hot = saved_history("hot.json", 900, [(0, -3), (1, 0), (2, -3)])
    first = run(payload)
    check = first["sampling_check"]
    assert first["solver_invocations"] == 0 and first["net_amount_per_area"]["CH4"] == -4
    assert check["second"]["net_amount_per_area"]["CH4"] == -3
    assert check["second_common"]["net_amount_per_area"]["CH4"] == -6
    assert check["net_amount_order_reversed"]["CH4"] is True
    window["compare_prediction"] = window["prediction"]
    same = run(payload)["sampling_check"]
    assert not same["subsampled"] and same["net_amount_order_reversed"]["CH4"] is None
    window["compare_prediction"] = hot
    hot["standard_state"]["gas_pressure_pa"] *= 2
    run(payload, "cantera_window_mismatch_standard_state")
    window["compare_prediction"] = {"archive": check["second"]["prediction_archive"]}
    (run.project_root / "hot.json").write_text(json.dumps(hot))
    run(payload, "cantera_archive_sha256_mismatch")


def test_cantera_window_integrates_signed_history_not_steady_endpoint(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, steady_state=True, time_s=1e-7, sample_times_s=[0, 1e-9, 1e-8],
               gas_mole_fractions=dict(CH4=.1, O2=.2, AR=.69, CO=.01))
    result = run(dict(cantera_surface=cfg))
    payload = example("cantera-history-window")
    window = payload["cantera_history_window"]
    window.update(prediction=result, start_s=1e-9, end_s=1e-7)
    assert "formula" in run(dict(cantera_schema="history_window"))["required"]
    table = run(payload)
    assert table["solver_invocations"] == 0 and table["subsequent_steady_solve_excluded"]
    assert table["amount_unit"] == "kmol_m^-2" and table["sample_times_s"] == [1e-9, 1e-8, 1e-7]
    assert table["net_status"] == {"CO": "net_consumption", "CO2": "net_production"}
    for name in ("CO", "CO2"):
        a, b, c = [row["rates"]["gas_species_net_production"][name] for row in result["history"][1:]]
        assert c != result["rates"]["gas_species_net_production"][name]
        expected = (a+b)*4.5e-9 + (b+c)*4.5e-8
        assert table["net_amount_per_area"][name] == pytest.approx(expected, abs=0, rel=1e-12)
    window["start_s"] = 2e-9
    run(payload, "choose_two_increasing_recorded_cantera_sample_times")
    window["start_s"] = 0
    result["history"].pop(0)
    run(payload, "choose_two_increasing_recorded_cantera_sample_times")
    result["history"][1]["time_s"] = 1e-9
    run(payload, "cantera_history_times_must_increase")


def test_cantera_product_shares_do_not_mix_transient_times(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[1000],
               selectivity_products=["CO", "CO2"], steady_state=False, sample_times_s=[])
    late = run(dict(cantera_surface=dict(cfg, time_s=1e-4)))
    early = run(dict(cantera_surface=dict(cfg, time_s=1e-8)))
    request = dict(cantera_rate_plot=dict(prediction=late, metric="selectivity", species=["CO"]))
    rows = late["temperature_comparison"]["conditions"]
    plot = run(request)
    assert plot["denominator_species"] == ["CO", "CO2"] and plot["solver_invocations"] == 0
    dataset, = plot["document"]["datasets"]
    assert [p["y"] for p in dataset["points"]] == [row["selectivity"]["CO"] for row in rows]
    context = dataset["source"]["analysis_input_identity"]["isotherms"]
    assert context["initial_coverages"] == late["initial_coverages"]
    assert context["horizon_evidence"] == "reference_history_and_each_evaluated_row"
    original = rows[1]
    rows[1] = early["temperature_comparison"]["conditions"][1]
    run(request, "inconsistent_cantera_transient_horizon")
    rows[1] = original
    for row in rows:
        assert row.pop("transient_horizon_s") == 1e-4
    old, = run(request)["document"]["datasets"]
    assert old["points"] == dataset["points"]
    assert old["source"]["analysis_input_identity"]["isotherms"]["horizon_evidence"] == "reference_history_only"
    late["temperature_comparison"]["transient_horizon_s"] = 1.0
    run(request, "inconsistent_cantera_transient_horizon")


def test_cantera_feed_consumption_keeps_product_denominator_and_legacy_gaps(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[900], sample_times_s=[],
               selectivity_products=["CO", "CO2"], steady_state=False)

    def predict(co):
        gas = dict(CH4=0.1, O2=0.2, AR=0.7 - co, CO=co)
        return run(dict(cantera_surface=dict(cfg, gas_mole_fractions=gas)))

    def replay(prediction):
        return dict(cantera_rate_plot=dict(prediction=prediction, species=["CH4", "CO", "CO2", "AR"]))

    trace, rich = predict(1e-9), predict(0.01)
    for prediction, co, sign in ((trace, 1e-9, 1), (rich, 0.01, -1)):
        plot = run(replay(prediction))
        assert plot["solver_invocations"] == 0
        methane, carbon_monoxide, dioxide, argon = plot["document"]["datasets"]
        for i in (0, 1):
            assert methane["points"][i]["y"] < 0 < dioxide["points"][i]["y"]
            assert carbon_monoxide["points"][i]["y"] * sign > 0
            src = carbon_monoxide["source"]["point_sources"][str(i)]
            assert src["feed_mole_fraction"] == pytest.approx(co)
            assert argon["points"][i]["y"] is None
            assert argon["source"]["point_sources"][str(i)]["raw_rate"] == 0
        shares = run(dict(cantera_rate_plot=dict(prediction=prediction, metric="selectivity")))
        assert shares["denominator_species"] == ["CO", "CO2"]
        assert shares["status"] == ("ok" if sign > 0 else "unavailable")
        if sign < 0:
            dioxide = shares["document"]["datasets"][1]
            point = dioxide["source"]["point_sources"]["0"]
            assert point["consumed_products"] == ["CO"] and point["raw_rate"] > 0
            assert point["reason"] == "listed_product_net_consumption" and not point["plotted"]
    mixed = deepcopy(trace)
    mixed["temperature_comparison"]["conditions"][1] = rich["temperature_comparison"]["conditions"][1]
    run(replay(mixed), "inconsistent_cantera_fixed_feed")
    for row in trace["temperature_comparison"]["conditions"]:
        del row["feed"]
    old = run(replay(trace))["document"]["datasets"][0]
    assert old["points"][0]["y"] == trace["rates"]["gas_species_net_production"]["CH4"]
    assert old["points"][1]["y"] is None
    assert old["source"]["point_sources"]["1"]["reason"] == "feed_rate_not_recorded"


def test_cantera_carbon_share_preserves_gaps_and_explains_hidden_consumers(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[1000], sample_times_s=[], time_s=1e-4,
               selectivity_products=["CO", "CO2", "C2H4", "H2O", "O2", "AR"], steady_state=False)
    for co in (1e-9, 0.01):
        cfg["gas_mole_fractions"] = dict(CH4=0.1, O2=0.2, AR=0.7-co, CO=co)
        prediction = run(dict(cantera_surface=cfg))
        plot = run(dict(cantera_rate_plot=dict(prediction=prediction, metric="carbon_share", species=["CO2", "C2H4"])))
        assert plot["denominator_species"] == ["C2H4", "CO", "CO2"]
        dioxide, ethene = plot["document"]["datasets"]
        for i, row in enumerate(prediction["temperature_comparison"]["conditions"]):
            rates = row["gas_species_net_production"]
            assert rates["O2"] < 0 < rates["H2O"]
            gap = ethene["source"]["point_sources"][str(i)]
            assert gap["raw_rate"] == 0 and gap["carbon_share"] is None
            audit = dioxide["source"]["point_sources"][str(i)]
            assert audit["listed_carbon_rate_sum"] > 0
            if co == 0.01:
                assert audit["carbon_share"] is None and audit["consumed_carbon_products"] == ["CO"]
                assert audit["reason"] == "listed_carbon_product_net_consumption"
            else:
                assert gap["reason"] == "unresolved_product_flux"
                assert audit["carbon_share"] == pytest.approx(rates["CO2"] / (rates["CO2"] + rates["CO"]))


def test_bundled_surface_temperature_rates_match_independent_mcp_runs(run):
    pytest.importorskip("cantera")
    fields = run({"cantera_schema": "surface"})["properties"]
    assert fields["additional_temperatures_k"]["maxItems"] == 63
    payload = example("cantera-surface-native")
    cfg = payload["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[900, 4000, 1000])
    baseline = run(payload)
    assert run({"cantera_schema": "rate_plot"})["required"] == ["prediction"]
    request = example("cantera-rate-plot")
    request["cantera_rate_plot"].update(prediction=baseline, species=["CO2"])
    figure = run(request)
    assert figure["solver_invocations"] == 0 and figure["status"] == "partial"
    dataset, = figure["document"]["datasets"]
    assert dataset["points"][2]["y"] is None
    assert "phase_thermo_range" in dataset["source"]["point_sources"]["2"]["reason"]
    comparison = baseline.pop("temperature_comparison")
    assert comparison["failed"] == 1 and comparison["rate_units"] == "kmol_m^-2_s^-1"
    assert comparison["sampling"] == "independent_isotherms_same_initial_coverages_and_fixed_feed"
    assert "ptcombust.yaml" in baseline["provenance"]["mechanism_file_sha256"]
    reference, warm, invalid, hot = comparison["conditions"]
    assert invalid["status"] == "failed" and "phase_thermo_range" in invalid["reason"]
    assert reference["temperature_k"] == comparison["reference_temperature_k"] == 800
    single = dict(cfg)
    del single["additional_temperatures_k"]
    assert baseline == run({"cantera_surface": single})
    for row, temperature in ((warm, 900), (hot, 1000)):
        point = run({"cantera_surface": dict(single, temperature_k=temperature)})
        assert row["temperature_k"] == temperature
        assert row["steady"] == point["steady"]
        assert row["coverage"] == pytest.approx(point["coverage"])
        for name in ("CO2", "H2O"):
            rate = point["rates"]["gas_species_net_production"][name]
            assert row["gas_species_net_production"][name] == pytest.approx(rate, abs=1e-16)
            ratio = rate / baseline["rates"]["gas_species_net_production"][name]
            assert row["rate_ratio_to_reference"][name] == pytest.approx(ratio)
            assert ratio > 1

    cfg.update(additional_temperatures_k=[900], steady_tolerance_s_inv=1e-18)
    tight = run(payload)
    assert run(dict(cantera_rate_plot=dict(prediction=tight)))["status"] == "unavailable"
    for row in tight["temperature_comparison"]["conditions"]:
        assert row["steady"]["status"] == "unresolved"
        assert row["rate_ratio_to_reference"]["CO2"] is None
    cfg.update(steady_state=False, steady_tolerance_s_inv=1e-7, selectivity_products=["CH4", "CO2"])
    transient = run(payload)["temperature_comparison"]
    assert transient["endpoint_kind"] == "transient"
    for row in transient["conditions"]:
        assert row["gas_species_net_production"]["CH4"] < 0
        assert row["rate_ratio_to_reference"]["CH4"] is None
        assert row["rate_ratio_to_reference"]["CO2"] > 0
    cfg.update(steady_state=True, selectivity_products=["CO2", "CH4", "AR", "H2"],
               additional_temperatures_k=[1000])
    recorded = run(payload)
    cold, hot = recorded["temperature_comparison"]["conditions"]
    replay = dict(cantera_rate_plot=dict(prediction=recorded, species=["CH4", "H2"]))
    result = run(replay)
    assert result["omitted_points"] == 1
    methane, hydrogen = result["document"]["datasets"]
    assert methane["points"][0]["y"] == cold["gas_species_net_production"]["CH4"] < 0
    assert hydrogen["points"][0]["y"] is None
    assert hydrogen["source"]["point_sources"]["0"]["raw_rate"] == cold["gas_species_net_production"]["H2"]
    assert hydrogen["points"][1]["y"] == hot["gas_species_net_production"]["H2"]
    context = hydrogen["source"]["analysis_input_identity"]["isotherms"]
    assert context["mechanism_file_sha256"] == recorded["provenance"]["mechanism_file_sha256"]
    assert context["endpoint_kind"] == "steady_solve"
    changed = deepcopy(replay)
    changed["cantera_rate_plot"]["prediction"]["units"]["gas_net_interface_production"] = "mol/s"
    run(changed, "inconsistent_cantera_temperature_comparison")
    assert cold["gas_flux_status"] == dict(
        CO2="net_production", CH4="net_consumption", AR="unresolved", H2="unresolved",
    )
    assert 0 < cold["gas_species_net_production"]["H2"] < cold["gas_flux_resolution"]["H2"]
    assert hot["gas_flux_status"]["H2"] == "net_production"
    for row in (cold, hot):
        assert row["selectivity"] is None
        assert all(row["rate_ratio_to_reference"][name] is None for name in ("H2", "AR", "CH4"))
    cfg.update(additional_temperatures_k=[800])
    run(payload, "comparison_temperatures_must_be_distinct")
    cfg.update(additional_temperatures_k=[900], selectivity_products=[])
    run(payload, "comparison_requires_selectivity_products")


def test_cantera_reaction_flux_replays_nonreference_endpoint(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[900], sample_times_s=[], time_s=1e-4,
               gas_mole_fractions=dict(CH4=0.1, O2=0.2, AR=0.69, CO=0.01),
               steady_state=False, selectivity_products=["CO", "CO2"])
    saved = run(dict(cantera_surface=cfg))
    single = run(dict(cantera_surface=dict(cfg, temperature_k=900, additional_temperatures_k=[])))
    assert "time_s" in run({"cantera_schema": "reaction_flux"})["required"]
    data = example("cantera-reaction-flux")
    request = data["cantera_reaction_flux"]
    request["prediction"] = saved
    flux = run(data)
    assert flux["status"] == "evaluated" and flux["time_integrations"] == 0
    assert flux["units"] == "kmol_m^-2_s^-1" and flux["source"]["condition_index"] == 1
    assert flux["production"] > 0 and flux["net"] < 0 and flux["omitted_count"] == 0
    assert flux["net"] == pytest.approx(flux["production"] - flux["consumption"])
    assert flux["net"] == pytest.approx(single["rates"]["gas_species_net_production"]["CO"])
    for part in flux["contributions"]:
        i = part["reaction_index"]
        assert single["reaction_equations"][i] == part["equation"]
        assert abs(part["net"]) == pytest.approx(single["rates"]["forward_rates_of_progress"][i])
    request["limit"] = 1
    assert "element_balance" not in flux
    request["element"] = "C"
    truncated = run(data)
    assert truncated["omitted_count"] == 1 and truncated["net"] == flux["net"]
    ledger = truncated["element_balance"]
    gas = ledger["phases"][single["gas_phase"]]
    surface = ledger["phases"][single["surface_phase"]]
    for name in ("CH4", "CO", "CO2"):
        assert gas["species"][name]["element_net"] == pytest.approx(single["rates"]["gas_species_net_production"][name])
    assert surface["element_net"] > 0
    assert abs(ledger["residual"]) < 1e-15
    request["element"] = "O"
    oxygen = run(data)["element_balance"]["phases"][single["gas_phase"]]["species"]
    assert oxygen["CO2"]["element_net"] == pytest.approx(2 * gas["species"]["CO2"]["species_net"])
    assert "CH4" not in oxygen
    request["element"] = "Xe"
    missing = run(data)
    assert missing["net"] == flux["net"] and missing["element_balance"]["status"] == "unavailable"
    assert "C" in missing["element_balance"]["available_elements"]
    del request["element"]
    request["species"] = "CO2"
    assert run(data)["net"] == pytest.approx(single["rates"]["gas_species_net_production"]["CO2"])
    request["time_s"] = 0.01
    run(data, "cantera_exact_transient_endpoint_required")
    request["time_s"] = cfg["time_s"]
    request["species"] = "CO"
    for change in ("version", "order", "coverage", "missing"):
        raw = request["prediction"] = deepcopy(saved)
        row = raw["temperature_comparison"]["conditions"][1]
        if change == "version":
            raw["cantera_version"] = "different"
        elif change == "order":
            raw["reaction_equations"].reverse()
        elif change == "coverage":
            row["coverage"] = raw["initial_coverages"]
        else:
            del row["coverage"]
        result = run(data)
        assert result["status"] == "unavailable" and "contributions" not in result
        assert result["recorded"]["raw_rate"] == flux["recorded"]["raw_rate"]


def test_cantera_filtered_share_figure_identifies_hidden_denominator(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[900], sample_times_s=[], time_s=1e-4, steady_state=False)
    values = []
    for other in ("H2O", "OH"):
        cfg["selectivity_products"] = ["CO", "CO2", "H2", other]
        prediction = run(dict(cantera_surface=cfg))
        plot = run(dict(cantera_rate_plot=dict(prediction=prediction, metric="selectivity", species=["CO2"])))
        assert " + ".join(sorted(cfg["selectivity_products"])) in plot["document"]["title"]
        series, = plot["document"]["datasets"]
        values.append(series["points"][0]["y"])
    assert 0 < values[0] < values[1] < 1


def test_cantera_flux_uses_exact_saved_progress_not_later_steady_solution(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, steady_state=True, time_s=1e-4, sample_times_s=[0, 1e-5],
               gas_mole_fractions=dict(CH4=.1, O2=.2, AR=.69, CO=.01), selectivity_products=["CO", "CO2"])
    prediction = run(dict(cantera_surface=cfg))
    request = dict(prediction=prediction, temperature_k=800, species="CO")
    sources = []
    for i, sample in enumerate(prediction["history"]):
        flux = run(dict(cantera_reaction_flux=dict(request, time_s=sample["time_s"])))
        rates = sample["rates"]
        assert flux["time_integrations"] == 0 and flux["units"] == "kmol_m^-2_s^-1"
        assert flux["production"] == rates["forward_rates_of_progress"][15]
        assert flux["consumption"] == rates["forward_rates_of_progress"][14]
        assert flux["net"] == rates["gas_species_net_production"]["CO"]
        assert flux["net"] != prediction["rates"]["gas_species_net_production"]["CO"]
        src = flux["source"]
        assert src["history_index"] == i and src["subsequent_steady_solve_excluded"]
        assert src["denominator_species"] == ["CO", "CO2"]
        sources.append(src)
    # At a recorded transient time, not the subsequent steady solve, separate intermediate losses.
    query = dict(request, time_s=1e-5, surface_intermediate="CO(S)")
    balance = run(dict(cantera_reaction_flux=query))["surface_balance"]
    sample = prediction["history"][1]
    assert balance["coverage_fraction"] == pytest.approx(sample["coverages"]["CO(S)"])
    assert balance["net"] == pytest.approx(sample["rates"]["species_net_production"]["CO(S)"])
    assert not balance["stationarity"]["within_tolerance"]
    losses = {row["reaction_index"]: row["consumption_share"] for row in balance["contributions"]}
    assert sum(losses.values()) == pytest.approx(1)
    assert losses[15] > 0 and losses[17] > 0
    limited = run(dict(cantera_reaction_flux=dict(query, limit=1)))["surface_balance"]
    item, = limited["contributions"]
    assert item["consumption_share"] == losses[item["reaction_index"]] and limited["omitted_count"] > 0
    other = run(dict(cantera_reaction_flux=dict(query, surface_intermediate="CO")))
    assert other["status"] == "evaluated" and other["surface_balance"]["reason"] == "unknown_surface_intermediate"
    assert len({s["prediction_sha256"] for s in sources}) == 1
    assert len({s["coverage_sha256"] for s in sources}) == 3
    run(dict(cantera_reaction_flux=dict(request, time_s=2e-5)), "cantera_recorded_history_temperature_and_time_required")
    # The two opposing terms can change while leaving the net untouched.
    rates = prediction["history"][1]["rates"]
    for i in (14, 15):
        rates["forward_rates_of_progress"][i] += 0.002
    rejected = run(dict(cantera_reaction_flux=dict(request, time_s=1e-5)))
    assert rejected["reason"] == "cantera_saved_progress_mismatch" and "contributions" not in rejected


def test_flow_review_denominators_and_tracked_carbon(run):
    data = example("flow-review")
    result = run(data)
    assert result["reactant_conversion"]["fraction"] == .4
    assert result["reactant_conversion"]["denominator"] == 100
    assert result["listed_molar_share"]["values"] == {"CH4": 12/22, "C2H4": 10/22}
    assert result["listed_carbon_share"]["values"] == {"CH4": 12/32, "C2H4": 20/32}
    assert result["listed_carbon_per_consumed_reference"]["values"] == {"CH4": .3, "C2H4": .5}
    assert result["tracked_carbon_in_minus_out"] == 8 and result["carbon_unit"] == "mmol_C/min"
    assert result["species"]["CH4"]["net"] == 12 and result["solver_invocations"] == 0

    # Synthetic second boundary: net ethanol consumption 4, other measured
    # carbon (methanol) counted in the ledger but not in the chosen split.
    other = dict(data, unit="mol/h", reactant="feed", products=["A", "B", "H2"], species={
        "feed": dict(formula="C2H5OH", inlet=6, outlet=2),
        "A": dict(formula="CO", inlet=2, outlet=5),
        "B": dict(formula="C2H4", inlet=0, outlet=2),
        "H2": dict(formula="H2", inlet=0, outlet=1),
        "other": dict(formula="CH3OH", inlet=0, outlet=1),
    })
    second = run(other)
    assert second["reactant_conversion"]["fraction"] == 4/6
    assert second["listed_molar_share"]["denominator"] == 6
    assert second["listed_carbon_share"]["values"] == {"A": 3/7, "B": 4/7}
    assert second["listed_carbon_per_consumed_reference"]["values"] == {"A": 3/8, "B": 4/8}
    assert second["tracked_carbon_in_minus_out"] == 0 and "not_carbon_closure" in second["scope"]

    data["species"]["CH4"]["outlet"] = 9
    negative = run(data)
    assert negative["listed_carbon_share"]["status"] == "negative_net_product"
    assert negative["listed_carbon_per_consumed_reference"]["values"] is None
    assert negative["species"]["CH4"]["net"] == -1
    data["species"]["CH4"]["outlet"] = 10
    data["species"]["C2H4"]["outlet"] = 0
    zero = run(data)
    assert zero["listed_molar_share"]["values"] is None
    assert zero["listed_carbon_share"]["status"] == "unresolved_denominator"
    assert zero["listed_carbon_per_consumed_reference"]["values"] == {"CH4": 0, "C2H4": 0}
    data["species"]["CO2"]["outlet"] = 100
    unchanged = run(data)
    assert unchanged["listed_carbon_per_consumed_reference"]["status"] == "no_net_reference_consumption"
    assert unchanged["reactant_conversion"]["fraction"] == 0
    data["species"]["CO2"]["inlet"] = 80
    formed = run(data)["reactant_conversion"]
    assert formed["fraction"] == -.25 and formed["status"] == "net_reactant_formation"
    data["species"]["CO2"]["inlet"] = 0
    absent = run(data)["reactant_conversion"]
    assert absent["fraction"] is None and absent["status"] == "zero_reactant_inlet"
    run(dict(data, unit="g/s"), "unit")
    run(dict(data, products=["CH4", "CH4"]), "distinct_flow_reactant")
    run(dict(data, products=["unmeasured"]), "missing_species_flow")


def test_flow_review_same_window_charge_is_not_listed_electron_share(run):
    data = example("flow-review")
    assert "faradaic" not in run(data)
    constant = physical_constants["Faraday constant"][0]
    cfg = dict(collection_window_s=[10, 70], charge_window_s=[10, 70], absolute_charge_c=.36 * constant,
               charge_source="synthetic integrated current", amount_source="synthetic window average",
               amount_basis="window_mean_flow", electron_source="CO2 reduction stoichiometry",
               electron_equivalents={"CH4": 8, "C2H4": 12})
    data["faradaic"] = cfg
    report = run(data)["faradaic"]
    assert report["net_amounts_mol"] == pytest.approx({"CH4": .012, "C2H4": .010})
    assert report["signed_fraction_sum"] == pytest.approx(.6)
    assert report["charge_minus_signed_products_c"] == pytest.approx(.144 * constant)
    assert report["warnings"] == ["unassigned_charge"]
    data["products"] = ["C2H4"]
    del cfg["electron_equivalents"]["CH4"]
    partial = run(data)
    assert partial["listed_molar_share"]["values"]["C2H4"] == 1
    assert partial["faradaic"]["efficiency_fractions"]["C2H4"] == pytest.approx(1 / 3)
    cfg["charge_window_s"] = [0, 60]
    mixed = run(data)
    assert mixed["faradaic"]["status"] == "unavailable" and mixed["reactant_conversion"]["fraction"] == .4
    cfg.update(charge_window_s=[10, 70], absolute_charge_c=0)
    assert run(data)["faradaic"]["reason"] == "zero_charge"
    cfg.update(absolute_charge_c=.1 * constant, net_amounts_mol={"C2H4": .01})
    assert run(data)["faradaic"]["status"] == "unavailable"
    cfg["amount_basis"] = "net_amounts_mol"
    excess = run(data)["faradaic"]
    assert excess["efficiency_fractions"]["C2H4"] == pytest.approx(1.2)
    assert excess["warnings"] == ["charge_excess"]
    del cfg["net_amounts_mol"]
    cfg["amount_basis"] = "constant_flow"
    data["species"]["C2H4"].update(inlet=12, outlet=10)
    data["unit"] = "µmol/h"
    negative = run(data)["faradaic"]
    assert negative["net_amounts_mol"]["C2H4"] == pytest.approx(-2e-6 / 60)
    assert negative["signed_fractions"]["C2H4"] < 0 and negative["efficiency_fractions"]["C2H4"] is None
    assert "net_consumption_not_product_efficiency" in negative["warnings"]
    assert "C2H4" not in negative["window_mean_current"]["partial_magnitude_a"]


def test_flow_review_charge_and_amounts_from_same_potential_record(run):
    data = example("flow-review")
    del data["species"]
    path = run.project_root / "charge.csv"
    data.update(boundary="bed", flow_table=dict(path=path.name, condition_id="a"),
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol",
                              amount_source="synthetic assay", electron_source="overall CO2 reduction",
                              electron_equivalents={"CH4": 8, "C2H4": 12}))
    rows = ["condition_id,temperature_k,boundary,species,formula,inlet,outlet,unit,potential_v,potential_scale,"
            "collection_start_s,collection_end_s,charge_start_s,charge_end_s,absolute_charge_c,charge_source,net_amount_mol"]
    for key, voltage, charge in (("b", -.4, 30), ("a", -.2, 20)):
        for name, amount in (("CO2", ""), ("CH4", "1e-5"), ("C2H4", "5e-6")):
            rows.append(f"{key},300,bed,{name},{name},2,2,mmol/min,{voltage},SHE,5,65,5,65,{charge},q-{key},{amount}")
    path.write_text("\n".join(rows))
    first = run(data)
    fe = first["faradaic"]
    assert first["flow_table"]["records"] == [4, 5, 6] and first["flow_table"]["potential_v"] == -.2
    assert fe["source"]["charge_source"] == "q-a" and fe["source"]["charge_window_s"] == [5, 65]
    methane = fe["efficiency_fractions"]["CH4"]
    assert methane == pytest.approx(8e-5 * physical_constants["Faraday constant"][0] / 20)
    data["flow_table"]["sha256"] = first["flow_table"]["sha256"]
    data["products"] = ["CH4"]
    del data["faradaic"]["electron_equivalents"]["C2H4"]
    assert run(data)["faradaic"]["efficiency_fractions"]["CH4"] == methane
    data["flow_table"]["condition_id"] = "b"
    assert run(data)["faradaic"]["efficiency_fractions"]["CH4"] == pytest.approx(methane * 2 / 3)
    del data["flow_table"]["sha256"]
    path.write_text("\n".join(rows).replace("q-b", "q-a", 1))
    run(data, "mixed_potential_window_or_charge")
    path.write_text("\n".join(rows).replace("5,65,5,65", "5,65,6,66"))
    assert run(data)["faradaic"]["status"] == "unavailable"


def test_flow_review_share_one_trace_with_gas_and_liquid_products(run):
    gas, liquid, trace = (run.project_root / f"shared_{kind}.csv" for kind in ("gas", "liquid", "trace"))
    trace.write_text("condition_id,boundary,time_s,current,current_unit,charge_source\n"
                     "a,cell,0,-10,mA,q1\na,cell,200,-20,mA,q1\na,cell,600,-10,mA,q1\n"
                     "b,cell,0,-25,mA,q2\nb,cell,600,-25,mA,q2\n")
    window = "potential_v,potential_scale,collection_start_s,collection_end_s"
    gas.write_text(f"condition_id,temperature_k,boundary,species,formula,inlet,outlet,unit,{window}\n"
                   "a,300,cell,CO2,CO2,100,97,umol/min,-0.4,RHE,0,600\n"
                   "a,300,cell,CO,CO,0.5,1.5,umol/min,-0.4,RHE,0,600\n"
                   "b,300,cell,CO2,CO2,100,97,umol/min,-0.5,RHE,0,600\n"
                   "b,300,cell,CO,CO,0.5,1.5,umol/min,-0.5,RHE,0,600\n")
    liquid.write_text(f"condition_id,boundary,species,net_amount,unit,{window}\n"
                      "a,cell,HCOO-,20,umol,-0.4,RHE,0,600\n"
                      "b,cell,HCOO-,10,umol,-0.5,RHE,0,600\n")
    current = dict(path=trace.name, polarity="negative", alignment_source="same cell and clock")
    table = dict(condition_id="a", current_trace=current)
    common = dict(model="flow_review", source="synthetic", boundary="cell")
    cfg = dict(charge_from="flow_table", electron_source="CO2 reduction")
    batch = run(dict(common, mode="batch_net_amounts", products=["HCOO-"], unit="umol",
                     flow_table=dict(table, path=liquid.name), faradaic=dict(
                         cfg, amount_basis="net_amounts_mol", amount_source="inventory", electron_equivalents={"HCOO-": 2})))
    current["sha256"] = batch["flow_table"]["current_trace"]["sha256"]
    data = dict(common, reactant="CO2", products=["CO"], unit="umol/min", flow_table=dict(table, path=gas.name),
                faradaic=dict(cfg, amount_basis="window_mean_flow", amount_source="absolute mean, no gas buildup",
                              electron_equivalents={"CO": 2}))
    flow = run(data)
    assert flow["flow_table"]["current_trace"] == batch["flow_table"]["current_trace"]
    assert flow["faradaic"]["net_amounts_mol"]["CO"] == pytest.approx(10e-6)
    charge = flow["faradaic"]["source"]["absolute_charge_c"]
    assert charge == 9
    fractions = [r["faradaic"]["signed_fraction_sum"] for r in (batch, flow)]
    assert sum(fractions) == pytest.approx(2 * 30e-6 * physical_constants["Faraday constant"][0] / charge)
    script = ROOT / ".codex/skills/chem-reaction-kinetics/scripts/check_batch_windows.py"
    combine = runpy.run_path(str(script))["combine_phases"]
    left, right = run.project_root / "liquid.json", run.project_root / "gas.json"
    left.write_text(json.dumps(batch))
    right.write_text(json.dumps(flow))
    merged = combine(left, right)
    assert merged["absolute_charge_c"] == 9
    assert merged["total_listed_efficiency_fraction"] == pytest.approx(sum(fractions))
    assert merged["charge_minus_measured_formation_c"] == pytest.approx(9 * (1 - sum(fractions)))
    compare = runpy.run_path(str(script))["compare_currents"]
    with pytest.raises(ValueError, match="distinct"):
        compare(left, right, left, right)
    liquid_b, gas_b = run.project_root / "liquid_b.json", run.project_root / "gas_b.json"
    liquid_b.write_text(json.dumps(run(dict(
        common, mode="batch_net_amounts", products=["HCOO-"], unit="umol",
        flow_table=dict(table, path=liquid.name, condition_id="b"), faradaic=dict(
            cfg, amount_basis="net_amounts_mol", amount_source="inventory", electron_equivalents={"HCOO-": 2})))))
    gas_b.write_text(json.dumps(run(dict(data, flow_table=dict(table, path=gas.name, condition_id="b")))))
    delta = compare(left, right, liquid_b, gas_b)["second_minus_first"]
    assert delta["efficiency_fraction"]["CO"] < 0 and delta["net_rate_mol_s"]["CO"] == 0
    assert delta["mean_a"]["products"]["CO"] == 0 and delta["total_listed_efficiency_fraction"] < 0
    assert delta["mean_a"]["total"] == pytest.approx(.010)
    assert delta["mean_a"]["signed_gap"] + sum(delta["mean_a"]["products"].values()) == pytest.approx(.010)
    assert "density_unavailable" in delta and "net_rate_mol_s_per_cm2" not in delta
    # Keep the CO amount and collection duration unchanged; normalize each run separately.
    for file, size in ((left, 2), (right, 2), (liquid_b, 8), (gas_b, 8)):
        record = json.loads(file.read_text())
        mean = record["faradaic"]["window_mean_current"]
        mean["electrode_area"] = dict(basis="geometric", source="synthetic mask", cm2=size)
        file.write_text(json.dumps(record))
    normalized = compare(left, right, liquid_b, gas_b)["second_minus_first"]
    assert normalized["area_basis"] == "geometric"
    assert normalized["net_rate_mol_s_per_cm2"]["CO"] == pytest.approx(-6.25e-9)
    for file in (liquid_b, gas_b):
        file.write_text(file.read_text().replace('"geometric"', '"ECSA"'))
    mixed = compare(left, right, liquid_b, gas_b)["second_minus_first"]
    assert mixed["net_rate_mol_s"]["CO"] == 0 and "net_rate_mol_s_per_cm2" not in mixed
    left.write_text(json.dumps(batch).replace("HCOO-", "CO"))
    with pytest.raises(ValueError, match="overlapping products"):
        combine(left, right)
    # A recovered gas may already be included in a trap assay under a different label.
    left.write_text(json.dumps(batch).replace("HCOO-", "CO(aq)"))
    gas.write_text(gas.read_text().replace(",CO,CO,", ",carbon monoxide,CO,"))
    alias = run(dict(data, products=["carbon monoxide"],
                     faradaic=dict(data["faradaic"], electron_equivalents={"carbon monoxide": 2})))
    right.write_text(json.dumps(alias))
    with pytest.raises(ValueError, match="overlapping products") as exc:
        combine(left, right)
    review = exc.value.details
    assert review["total_listed_efficiency_fraction"] is None
    assert review["charge_minus_measured_formation_c"] is None
    assert review["phase_products"]["liquid"]["CO(aq)"]["net_mol"] == pytest.approx(20e-6)
    assert review["phase_products"]["gas"]["carbon monoxide"]["net_mol"] == pytest.approx(10e-6)
    proof = dict(pair_sha256=review["pair_sha256"], species="CO", liquid_product="CO(aq)",
                 gas_product="carbon monoxide", identity_source="synthetic CO calibration",
                 liquid_collector="catholyte", gas_collector="outlet",
                 disjoint_source="synthetic independent inventory and outflow; no recovery into liquid")
    pooled = combine(left, right, proof)
    assert pooled["products"]["CO"]["net_mol"] == pytest.approx(30e-6)
    assert pooled["total_listed_efficiency_fraction"] == pytest.approx(sum(fractions))
    assert pooled["phase_products"] == review["phase_products"]
    assert pooled["declared_disjoint"] == proof
    with pytest.raises(ValueError, match="different receipts"):
        combine(left, right, dict(proof, pair_sha256="0" * 64))
    with pytest.raises(ValueError, match="collection points"):
        combine(left, right, dict(proof, gas_collector="catholyte"))
    gas.write_text(gas.read_text().replace(",carbon monoxide,CO,", ",CO,CO,"))
    left.write_text(json.dumps(batch))
    flow["flow_table"]["current_trace"]["sha256"] = "0" * 64
    right.write_text(json.dumps(flow))
    with pytest.raises(ValueError, match="trace_sha256"):
        combine(left, right)
    run(dict(data, faradaic=None), "current_trace_requires_charge_from_flow_table")
    run(dict(data, unit="peak_area"), "unit")
    gas.write_text(gas.read_text().replace("0,600", "1,600"))
    run(data, "recorded_current_window_endpoints_required")


def test_batch_net_amounts_without_flows_or_assumed_reactant(run):
    sheet = run.project_root / "batch.csv"
    sheet.write_text(
        "condition_id,boundary,species,net_amount,unit,potential_v,potential_scale,collection_start_s,"
        "collection_end_s,charge_start_s,charge_end_s,absolute_charge_c,charge_source\n"
        "c,cathode,CO,15,umol,-0.5,RHE,30,330,30,330,20,q3\n"
        "c,cathode,H2,-1,umol,-0.5,RHE,30,330,30,330,20,q3\n"
        "b,cathode,CO,20,umol,-0.4,RHE,0,600,0,600,10,q2\n"
        "b,cathode,H2,,umol,-0.4,RHE,0,600,0,600,10,q2\n"
        "a,cathode,CO,20,umol,-0.4,RHE,0,600,0,600,10,q1\n"
        "a,cathode,H2,5,umol,-0.4,RHE,0,600,0,600,10,q1\n"
    )
    data = dict(model="flow_review", mode="batch_net_amounts", source="synthetic batch", boundary="cathode",
                unit="umol", products=["CO", "H2"], flow_table=dict(path=sheet.name, condition_id="a"),
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol",
                              amount_source="CO net 23 minus initial 3 umol", electron_source="CO2 and H+ reduction",
                              electron_equivalents={"CO": 2, "H2": 2}))
    full = run(data)
    assert full["type"] == "batch_net_amounts" and "reactant_conversion" not in full
    expected = 2 * physical_constants["Faraday constant"][0] * 20e-6 / 10
    assert full["faradaic"]["efficiency_fractions"]["CO"] == pytest.approx(expected)
    data["flow_table"].update(condition_id="b", sha256=full["flow_table"]["sha256"])
    missing = run(data)["faradaic"]
    assert missing["missing_products"] == ["H2"]
    assert missing["efficiency_fractions"] == pytest.approx({"CO": expected})
    assert missing["source"]["charge_source"] == "q2"
    assert missing["window_mean_net_rates_mol_s"] == pytest.approx({"CO": 20e-6 / 600})
    data["flow_table"].update(condition_id="c")
    faster = run(data)["faradaic"]
    assert faster["window_mean_net_rates_mol_s"] == pytest.approx({"CO": 15e-6 / 300, "H2": -1e-6 / 300})
    assert faster["efficiency_fractions"]["CO"] < expected
    assert faster["efficiency_fractions"]["H2"] is None
    run(dict(data, unit="mmol"), "flow_unit_or_boundary_mismatch")
    run(dict(data, unit="umol/min"), "batch_requires_net_amount")
    run(dict(data, reactant="CO2"), "batch_requires_net_amount")


def test_batch_replicates_use_only_matching_distinct_electrolyses(run):
    sheet = run.project_root / "repeat.csv"
    header = ("condition_id,boundary,species,net_amount,unit,potential_v,potential_scale,collection_start_s,"
              "collection_end_s,charge_start_s,charge_end_s,absolute_charge_c,charge_source")
    rows = [header]
    for key, voltage, charge, ref, co, hydrogen in [
        ("a", -.4, 10, "qa", 20, 5), ("b", -.4, 30, "qb", 15, ""),
        ("clone", -.4, 10, "qa", 20, 5), ("other", -.3, 10, "qc", 15, 2),
    ]:
        for name, amount in [("CO", co), ("H2", hydrogen)]:
            rows.append(f"{key},cell,{name},{amount},umol,{voltage},RHE,0,60,0,60,{charge},{ref}")
    sheet.write_text("\n".join(rows))
    data = dict(model="flow_review", mode="batch_net_amounts", source="synthetic", boundary="cell",
                unit="umol", products=["CO", "H2"], flow_table=dict(path=sheet.name, condition_id="a"),
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol", amount_source="net assay",
                              electron_equivalents={"CO": 2, "H2": 2}, electron_source="CO2 and H+ reduction"))
    listing = dict(data, flow_table=dict(path=sheet.name, operation="list_conditions"))
    del listing["faradaic"]
    inventory = run(listing)
    assert inventory["solver_invocations"] == 0 and "faradaic" not in inventory and "batch_replicates" not in inventory
    assert inventory["duplicate_charge_sources"] == {"qa": ["a", "clone"]}
    assert [row["condition_id"] for row in inventory["conditions"]] == ["a", "b", "clone", "other"]
    second = inventory["conditions"][1]
    assert second["missing_products"] == ["H2"] and second["records"] == [3, 4]
    assert second["potential_scale"] == "RHE" and second["potential_v"] == -.4
    assert second["charge_window_s"] == second["collection_window_s"] == [0, 60]
    data["flow_table"]["sha256"] = inventory["sha256"]
    baseline = run(data)
    assert "batch_replicates" not in baseline
    assert baseline["flow_table"]["sha256"] == inventory["sha256"]
    data["batch_replicates"] = dict(additional_condition_ids=["b"], evidence="independent matched cells")
    products = run(data)["batch_replicates"]["products"]
    f = 2e-6 * physical_constants["Faraday constant"][0]
    assert products["CO"]["arithmetic_mean"] == pytest.approx(f * (20 / 10 + 15 / 30) / 2)
    assert products["CO"]["pooled_efficiency"] == pytest.approx(f * 35 / 40)
    assert products["H2"]["status"] == "insufficient_repeats"
    assert products["H2"]["excluded"] == {"b": "missing_amount"}
    assert products["CO"]["sample_sd"] == pytest.approx(f * 1.5 / math.sqrt(2))
    assert "partial_magnitude_a_per_cm2" not in products["CO"]
    area = data["faradaic"]["electrode_area"] = dict(cm2=2, basis="geometric", source="matched masks")
    repeated = run(data)["batch_replicates"]
    assert repeated["shared_electrode_area"] == area
    assert repeated["runs"]["b"]["partial_magnitude_a_per_cm2"] == pytest.approx({"CO": f * 15 / 120})
    density = repeated["products"]["CO"]["partial_magnitude_a_per_cm2"]
    assert density["arithmetic_mean"] == pytest.approx(f * 17.5 / 120)
    assert density["sample_sd"] == pytest.approx(f * 5 / (120 * math.sqrt(2)))
    assert density["observed_range"] == pytest.approx([f * 15 / 120, f * 20 / 120])
    assert "sample_sd" not in repeated["products"]["H2"]
    assert "partial_magnitude_a_per_cm2" not in repeated["products"]["H2"]
    for key, issue in [("a", "duplicate_batch_condition_id"), ("clone", "duplicate_batch_charge_source"),
                       ("other", "matching_potential_scale_and_window")]:
        data["batch_replicates"]["additional_condition_ids"] = [key]
        run(data, issue)


def test_flow_review_project_table_conditions_and_internal_standard(run):
    data = example("flow-review")
    del data["species"]
    sheet = run.project_root / "flows.csv"
    data.update(boundary="bed", flow_table=dict(path=sheet.name, condition_id="cold"))
    rows = ["condition_id,temperature_k,boundary,species,formula,inlet,outlet,unit,internal_standard"]
    for label, temp, methane, tracer in (("cold", 600, 22, 5), ("hot", 700, 9, 4)):
        rows += [f"{label},{temp},bed,{name},{name},{a},{b},mmol/min,Ar" for name, a, b in (
            ("CO2", 100, 60), ("CH4", 10, methane), ("C2H4", 0, 10), ("Ar", 5, tracer))]
    sheet.write_text("\n".join(rows))
    cold = run(data)
    assert cold["flow_table"]["standard_check"] == "equal_reported_flows"
    assert cold["listed_carbon_per_inlet_reference"]["values"] == {"CH4": .12, "C2H4": .2}
    assert cold["tracked_carbon_in_minus_out"] == 8
    data["flow_table"].update(condition_id="hot", sha256=cold["flow_table"]["sha256"])
    hot = run(data)
    assert hot["flow_table"]["temperature_k"] == 700
    assert hot["flow_table"]["standard_check"] == "standard_flow_mismatch_check_basis"
    assert hot["listed_carbon_per_inlet_reference"]["values"] == {"CH4": -.01, "C2H4": .2}
    assert hot["listed_carbon_per_inlet_reference"]["carbon_cofeeds"] == ["CH4"]
    assert hot["listed_carbon_share"]["values"] is None
    assert hot["tracked_carbon_in_minus_out"] == 21
    sheet.write_text("\n".join(rows).replace("hot,700", "hot,701", 1))
    run(data, "flow_table_sha256_mismatch")
    del data["flow_table"]["sha256"]
    run(data, "mixed_temperature_or_standard")
    run(dict(data, unit="mol/s"), "flow_unit_or_boundary_mismatch")


def test_flow_review_conserved_standard_recovery(run):
    data = example("flow-review")
    recon = dict(internal_standard="Ar", inlet_basis="wet", outlet_basis="wet",
                 composition_basis="full_stream_mole_fraction", conservation="inert_no_addition_loss_or_accumulation",
                 evidence="synthetic fixed Ar flux, no other source or sink")
    data["species"]["Ar"] = dict(formula="Ar", inlet=10, outlet=10)
    absolute = run(data)
    for row in data["species"].values():
        row["outlet_mole_fraction"] = row.pop("outlet") / 200
    run(data, "explicit_outlet_reconstruction_required")
    recovered = run(dict(data, outlet_reconstruction=recon))
    assert recovered["outlet_reconstruction"]["outlet_total"] == 200
    for key in ("species", "reactant_conversion", "listed_carbon_per_inlet_reference", "tracked_carbon_in_minus_out"):
        assert recovered[key] == absolute[key]
    for key, value in (("outlet_basis", "dry"), ("composition_basis", "mass_fraction"),
                       ("conservation", "added_after_reactor"), ("evidence", "")):
        run(dict(data, outlet_reconstruction=dict(recon, **{key: value})),
            "matching_dry_or_wet" if key == "outlet_basis" else key)
    data["outlet_reconstruction"] = recon
    data["species"]["Ar"]["outlet_mole_fraction"] = 0
    run(data, "positive_standard")
    data["species"]["Ar"]["outlet_mole_fraction"] = .9
    run(data, "fraction_sum_above_one")
    sheet = run.project_root / "standard.csv"
    sheet.write_text("condition_id,temperature_k,boundary,species,formula,inlet,outlet_mole_fraction,unit,internal_standard\n"
                     "A,600,bed,CO2,CO2,100,.3,mmol/min,Ar\nA,600,bed,CH4,CH4,10,.11,mmol/min,Ar\n"
                     "A,600,bed,C2H4,C2H4,0,.05,mmol/min,Ar\nA,600,bed,Ar,Ar,10,.05,mmol/min,Ar\n")
    del data["species"]
    data.update(boundary="bed", flow_table=dict(path=sheet.name, condition_id="A"))
    result = run(data)
    assert result["flow_table"]["standard_check"] == "conservation_supplied_not_measured"
    assert result["species"] == absolute["species"]
    run(dict(data, outlet_reconstruction=dict(recon, internal_standard="He")), "flow_table_standard_mismatch")


def test_saved_cantera_prefactor_sensitivity(run):
    pytest.importorskip("cantera")
    assert "minus" in run({"cantera_schema": "rate_sensitivity"})["required"]

    def saved(name, factor, energy=0):
        doc = dict(phases=[
            dict(name="gas", thermo="ideal-gas", elements=["H"], species=["A", "B"]),
            {"name": "site", "thermo": "ideal-surface", "kinetics": "surface", "elements": ["Pt"],
             "species": ["X"], "site-density": 2.7e-8, "adjacent-phases": ["gas"]}],
            species=[dict(name=k, composition={"Pt" if k == "X" else "H": 1},
                          thermo={"model": "constant-cp", "cp0": 30000.}) for k in ("A", "B", "X")],
            reactions=[{"equation": "A + X => B + X", "rate-constant": dict(A=factor, b=0, Ea=energy)}])
        path = run.project_root / (name + ".yaml")
        path.write_text(json.dumps(doc))
        project = dict(path=path.name, sha256=sha256(path.read_bytes()).hexdigest())
        cfg = dict(mechanism=project, gas_phase="gas", surface_phase="site", temperature_k=800,
                   pressure_pa=101325, gas_mole_fractions={"A": 1}, surface_coverages={"X": 1},
                   time_s=1e-4, steady_state=False, selectivity_products=["B"])
        return dict(project_mechanism=project, prediction=run(dict(cantera_surface=cfg)))

    q = dict(species="A", time_s=1e-4, target="net_consumption", baseline=saved("base", 1e6),
             minus=saved("low", 5e5), plus=saved("high", 2e6))
    result = run(dict(cantera_rate_sensitivity=q))
    assert result["solver_invocations"] == 0 and result["sensitivity"] == pytest.approx(1)
    assert result["log_step"] == pytest.approx(math.log(2))
    assert run(dict(cantera_rate_sensitivity=dict(q, target="net_production")))["sensitivity"] is None
    run(dict(cantera_rate_sensitivity=dict(q, plus=saved("other", 2e6, 100))), "prefactor_only")
    run(dict(cantera_rate_sensitivity=dict(q, plus=q["minus"])), "symmetric")

    # No 800 K rerun. Defer the other temperature until the budget covers its missing roles.
    plan = dict(temperatures_k=[900, 800], max_solves=2, available=[])

    def preview():
        result = run(dict(cantera_rate_sensitivity=dict(q, plan=plan)))
        assert result["solver_invocations"] == 0
        return result["temperature_plan"]

    missing, known = preview()["rows"]
    assert missing["status"] == "deferred" and not missing["handoffs"]
    assert known["status"] == "recorded" and not known["missing"]
    plan["max_solves"] = 3
    tasks = preview()["rows"][0]["handoffs"]
    assert set(tasks) == {"baseline", "minus", "plus"}
    for role, task in tasks.items():
        proposal = task["cantera_surface"]
        assert proposal["temperature_k"] == 900 and proposal["time_s"] == q["time_s"]
        assert not proposal["additional_temperatures_k"] and not proposal["steady_state"]
        assert proposal["mechanism"] == q[role]["project_mechanism"]
    # A declared additional baseline saves one solve, not all three.
    plan["available"].append(dict(q["baseline"], prediction=dict(q["baseline"]["prediction"], temperature_k=900)))
    assert preview()["rows"][0]["missing"] == ["minus", "plus"]
    plan["available"][0]["prediction"]["initial_coverages"] = {"X": .5}
    run(dict(cantera_rate_sensitivity=dict(q, plan=plan)), "matching_group_and_conditions")

    # Use project archives instead of copying the three predictions into every review.
    archived = deepcopy(q)
    for key in ("baseline", "minus", "plus"):
        path = run.project_root / f"{key}.json"
        path.write_text(json.dumps(q[key]["prediction"]))
        archived[key]["prediction"] = dict(archive=dict(path=path.name))
    review = run(dict(cantera_rate_sensitivity=archived))
    assert review["sensitivity"] == result["sensitivity"]
    linked = run(dict(cantera_rate_sensitivity=dict(archived, surface_intermediate="X")))
    assert linked["sensitivity"] == review["sensitivity"]
    for evidence in linked["sources"].values():
        flux = evidence["flux"]
        assert flux["source"]["prediction_sha256"] == evidence["prediction_sha256"]
        assert flux["net"] == pytest.approx(-evidence["target_rate"])
        # A + X => B + X does not turn over the unchanged site.
        balance = flux["surface_balance"]
        assert balance["stationarity"]["within_tolerance"]
        assert balance["consumption"] == balance["production"] == 0 and not balance["contributions"]
    for key, evidence in review["sources"].items():
        assert evidence["prediction_sha256"] == result["sources"][key]["prediction_sha256"]
        archived[key]["prediction"]["archive"] = evidence["prediction_archive"]
    run(dict(cantera_rate_sensitivity=dict(archived, time_s=1e-5)), "recorded_time")
    changed = dict(q["minus"]["prediction"], initial_coverages={"X": .9})
    (run.project_root / "minus.json").write_text(json.dumps(changed))
    run(dict(cantera_rate_sensitivity=archived), "archive_sha256_mismatch")
    archived["minus"]["prediction"] = dict(archive=dict(path="minus.json"))
    run(dict(cantera_rate_sensitivity=archived), "condition_mismatch")
    q["plus"]["prediction"]["temperature_k"] += 1
    run(dict(cantera_rate_sensitivity=q), "condition_mismatch")


def test_project_cantera_archive_reuses_one_pinned_prediction(run):
    pytest.importorskip("cantera")
    cfg = example("cantera-surface-native")["cantera_surface"]
    cfg.update(temperature_k=800, additional_temperatures_k=[900], sample_times_s=[], time_s=1e-4,
               steady_state=False, selectivity_products=["CO", "CO2"])
    prediction = run(dict(cantera_surface=cfg))
    path = run.project_root / "scan.json"
    task = dict(task_id="scan", task_family="microkinetics", handoff=dict(cantera_surface=cfg))
    response = dict(status="ok", gate_status="PASS", task_id="scan", required_followups=[prediction])
    path.write_text(json.dumps(dict(request=dict(task=task), response=response)))

    def plot(source, error=None):
        return run(dict(cantera_rate_plot=dict(prediction=dict(archive=source), species=["CO"])), error)

    figure = plot(dict(path=path.name))
    pin = figure["prediction_archive"]
    assert pin["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert not figure["archive_evidence"]["original_project_declared"]
    assert figure["document"] == run(dict(cantera_rate_plot=dict(prediction=prediction, species=["CO"])))["document"]
    flux = dict(cantera_reaction_flux=dict(prediction=dict(archive=pin), species="CO", temperature_k=900, time_s=1e-4))
    value = run(flux)
    assert value["time_integrations"] == 0 and value["archive_evidence"]["file_pinned"]
    assert value["source"]["prediction_sha256"] == figure["archive_evidence"]["prediction_sha256"]
    assert value["net"] == pytest.approx(figure["document"]["datasets"][0]["points"][1]["y"])
    plot(dict(pin, project_root_sha256="0"*64), "cantera_archive_project_mismatch")
    plot(dict(path="../scan.json"), "project_relative_path_required")
    path.write_text(json.dumps(prediction))
    run(flux, "cantera_archive_sha256_mismatch")
    assert plot(dict(path=path.name))["document"] == figure["document"]
    path.write_text(json.dumps(dict(response, project_root_sha256="0"*64)))
    plot(dict(path=path.name), "cantera_archive_project_mismatch")
    path.write_text(json.dumps(dict(response, required_followups=[prediction, prediction])))
    plot(dict(path=path.name), "expected_one_successful_cantera_prediction")
    path.write_text('{"response": {}, "response": {}}')
    plot(dict(path=path.name), "duplicate_cantera_archive_key")
    for key, malformed in (("request", []), ("task", 42), ("provenance", "missing")):
        path.write_text(json.dumps({**prediction, key: malformed}))
        plot(dict(path=path.name), "invalid_cantera_archive_metadata")


def test_batch_net_amounts_discovery_and_two_table_schema(run):
    for query in ("用电流曲线和产物表核算法拉第效率", "不同电位的产物净生成量和电流时间曲线怎么对照?"):
        hits = run.call("chem_compute_list_tools", query=query)["tools"]
        card = next(hit for hit in hits if hit["name"] == TOOL)
        assert "法拉第效率" in card["description"] and "schema=flow_review" in card["description"]
    other = run.call("chem_compute_list_tools", query="怎么根据电流曲线测电池容量?")
    assert TOOL not in {hit["name"] for hit in other["tools"]}
    comparison = run.call("chem_compute_list_tools", query="电极面积变大后 CO 和 H2 分电流怎么比较?")
    assert comparison["tools"][0]["name"] == TOOL
    detail = run.call("chem_compute_list_tools", server="compute", tool=TOOL, detail="full")["tools"][0]
    assert "scripts/check_batch_windows.py --currents" in detail["description"]
    schema = run.call(TOOL, **skill_example("chem-reaction-kinetics", TOOL, case="batch-current-schema"))["schema"]["$defs"]
    assert "ElectrodeArea" in schema
    assert "net_amount,unit" in schema["TableCharge"]["description"]
    assert "time_s,current,current_unit" in schema["CurrentTrace"]["description"]


def test_batch_net_amounts_integrate_only_matching_single_direction_current(run):
    batch = run.project_root / "amounts.csv"
    trace = run.project_root / "current.csv"
    batch.write_text(
        "condition_id,boundary,species,net_amount,unit,potential_v,potential_scale,collection_start_s,collection_end_s\n"
        + "".join(f"{key},cell,CO,0.1,umol,-0.5,RHE,30,40\n" for key in "abcd")
    )
    trace.write_text(
        "condition_id,boundary,time_s,current,current_unit,charge_source\n"
        + "".join(f"{key},cell,{t},{value},{unit},source-{key}\n"
                  for key, unit, currents in [
                      ("a", "mA", [2, -2, -6, -4]), ("b", "A", [0, -.002, -.006, -.004]),
                      ("c", "mA", [0, -2, 6, -4]), ("d", "mA", [0, -2, -6]),
                  ] for t, value in zip([10, 30, 32, 40], currents, strict=False))
    )
    opts = dict(path=trace.name, polarity="negative", alignment_source="same cell clock and electrode")
    table = dict(path=batch.name, current_trace=opts)
    data = dict(model="flow_review", mode="batch_net_amounts", boundary="cell", unit="umol",
                products=["CO"], source="synthetic chronoamperometry")
    inventory = run(dict(data, flow_table=dict(table, operation="list_conditions")))
    a, b, c, d = inventory["conditions"]
    assert a["absolute_charge_c"] == b["absolute_charge_c"] == pytest.approx(.048)
    assert "single_polarity" in c["issue"] and "endpoints" in d["issue"]
    opts["sha256"] = a["current_trace"]["sha256"]
    data.update(flow_table=dict(table, condition_id="a", sha256=inventory["sha256"]),
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol", amount_source="net CO",
                              electron_equivalents={"CO": 2}, electron_source="CO2 reduction"))
    result = run(data)
    proof = result["flow_table"]["current_trace"]
    assert proof["signed_charge_c"] == pytest.approx(-.048)
    assert proof["sample_count"] == 3 and proof["max_sample_gap_s"] == 8
    expected = 2 * physical_constants["Faraday constant"][0] * 1e-7 / .048
    assert result["faradaic"]["efficiency_fractions"]["CO"] == pytest.approx(expected)
    current = result["faradaic"]["window_mean_current"]
    assert current["total_magnitude_a"] == pytest.approx(.0048)  # Not the last sample (4 mA).
    assert current["partial_magnitude_a"]["CO"] == pytest.approx(.0048 * expected)
    assert current["signed_charge_gap_per_s_a"] == pytest.approx(.0048 * (1 - expected))
    assert "density_unavailable" in current and "partial_magnitude_a_per_cm2" not in current
    area = dict(cm2=2., basis="geometric", source="synthetic mask")
    data["faradaic"]["electrode_area"] = area
    normalized = run(data)["faradaic"]["window_mean_current"]
    assert normalized["partial_magnitude_a_per_cm2"]["CO"] == pytest.approx(.0024 * expected)
    assert normalized["electrode_area"] == area
    trace.write_text(trace.read_text().replace("mA", "mA/cm2"))
    run(data, "current_trace_sha256_mismatch")
    opts.pop("sha256")
    run(data, "current_trace_boundary_unit_or_source_invalid")


def test_batch_net_amounts_from_sampled_liquid_inventory(run):
    sheet = run.project_root / "liquid.csv"
    header = ("condition_id,boundary,species,event,time_s,volume_mL,concentration_mM,potential_v,"
              "potential_scale,collection_start_s,collection_end_s,charge_start_s,charge_end_s,"
              "absolute_charge_c,charge_source\n")
    start, sample, refill, end = "initial,0,10,1", "sample,200,2,2", "refill,200,1,1", "final,600,9,3"
    cases = {
        "blank": [start, "final,600,10,3"], "sample": [start, sample, "final,600,8,3.25"],
        "full": [start, sample, refill, end], "missing": [start, sample, refill, "final,600,,3"],
        "duplicate": [start, sample, sample, refill, end], "reversed": [start, refill, sample, end],
        "terminal": [start, sample, refill, "sample,600,1,3", end], "volume": [start, sample, end],
        "post": [start, sample, refill, "sample,600,1,3", "final,600,8,3"],
        "mixed": [start, sample, refill, "sample,600,1,2", "final,600,8,3"],
        "unknown": [start, sample, "refill,200,1,", "sample,600,1,3", "final,600,8,3"],
    }
    sheet.write_text(header + "".join(
        f"{key},cell,HCOO-,{event},-0.4,RHE,0,600,0,600,10,q-{key}\n"
        for key, events in cases.items() for event in events
    ))
    original = sheet.read_bytes()
    table = dict(path=sheet.name, liquid_inventory="initial_sample_refill_final")
    data = dict(model="flow_review", mode="batch_net_amounts", source="synthetic", boundary="cell",
                unit="umol", products=["HCOO-"])
    listing = run(dict(data, flow_table=dict(table, operation="list_conditions")))
    for row in listing["conditions"]:
        if row["condition_id"] in {"blank", "sample", "full"}:
            assert float(row["net_amount_rows"][0]["net_amount"]) == 20
        else:
            assert row["issue"] and "net_amount_rows" not in row
    data.update(flow_table=dict(table, condition_id="full", sha256=listing["sha256"]),
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol",
                              amount_source="calibrated mM", electron_source="CO2 reduction",
                              electron_equivalents={"HCOO-": 2}))
    result = run(data)
    assert len(result["flow_table"]["records"]) == 4
    assert result["faradaic"]["efficiency_fractions"]["HCOO-"] == pytest.approx(.38594133)
    assert original == sheet.read_bytes()
    run(dict(data, unit="mol"), "liquid_inventory_requires_batch_umol")
    data["flow_table"]["condition_id"] = "terminal"
    run(data, "invalid_or_duplicate_liquid_event")
    data["flow_table"]["liquid_inventory"] = "final_after_sample"
    run(data, "unexplained_liquid_volume_change")
    for condition, reason in [("full", "terminal_sample_required"), ("mixed", "concentration_mismatch"),
                              ("unknown", "missing_or_invalid_liquid_measurement")]:
        data["flow_table"]["condition_id"] = condition
        run(data, reason)
    data["flow_table"]["condition_id"] = "post"
    post = run(data)
    assert post["flow_table"]["liquid_inventory"] == "final_after_sample"
    assert post["faradaic"]["efficiency_fractions"] == result["faradaic"]["efficiency_fractions"]


def test_batch_net_amounts_read_only_clarification_uses_schema(run):
    schema = run.call(TOOL, task=dict(task_family="microkinetics", schema="flow_review"))["schema"]
    template = schema["$defs"]["CumulativeNet"]["description"]
    for goal, reason in (
        ("我只有一张电流曲线和几次已经扣掉取样损失的累计产量,哪段效率高?", "cumulative_fe_tables_required"),
        ("已校正累计净量和电流记录,怎样分段核对 FE?", "cumulative_fe_tables_required"),
        ("电流曲线和几次样品体积、产物浓度,哪段效率高?", "batch_amount_basis_required"),
        ("电流记录和未校正的累计产量,哪段效率最高?", "batch_amount_basis_required"),
    ):
        response = run.call("chem_compute_research_orchestrate", project_root=str(run.project_root),
                            research_question=goal, available_resources={"project_root": str(run.project_root)},
                            execute=False)
        assert not response["plan"]["steps"] and response["plan"]["needs_information"] == [reason]
        question = response["clarification_requests"][0]["question"]
        assert (template in question) == (reason == "cumulative_fe_tables_required")
    assert "time_s,cumulative_net_amount,unit" in template
    assert "time_s,current,current_unit,charge_source" in template


def test_partial_current_fe_clarification_stays_with_measured_records(run):
    def plan(query):
        result = run.call("chem_compute_research_orchestrate", research_question=query,
                          project_root=str(run.project_root), execute=False,
                          available_resources={"project_root": str(run.project_root)})
        assert "plan" in result, result
        return result["plan"]

    reason = "partial_current_fe_records_required"
    for goal in ("想同时兼顾 CO 分电流密度和效率,哪个电位更好?", "H₂ 分电流密度与 FE 怎么取舍?",
                 "比较不同电位的甲酸分电流密度和法拉第效率"):
        result = plan(goal)
        assert result["needs_information"] == [reason] and not result["steps"]
        prompt = result["clarification_requests"][0]["question"]
        for term in ("净生成量", "总电流", "共同采集时间窗", "几何面积", "ECSA", "flow_review", "bridge_batch"):
            assert term in prompt
    for prefix in ("建模预测", "用动力学模拟", "拟合机理后"):
        assert reason not in plan(prefix + goal)["needs_information"]


def test_batch_net_amounts_differences_only_corrected_cumulative_records(run):
    sheet, trace = run.project_root / "cumulative.csv", run.project_root / "decay.csv"
    body = ("condition_id,boundary,species,time_s,cumulative_net_amount,unit,potential_v,potential_scale,"
            "collection_start_s,collection_end_s\n" + "".join(
                f"one,cell,CO,{t},{v},mmol,-0.5,RHE,0,600\n"
                for t, v in [(0, 0), (120, .020), (300, .044), (600, .055)]))
    sheet.write_text(body)
    trace.write_text("condition_id,boundary,time_s,current,current_unit,charge_source\n" + "".join(
        f"one,cell,{t},{i},mA,q\n" for t, i in [(0, -100), (120, -60), (300, -30), (600, -5)]))
    table = dict(path=sheet.name, condition_id="one", split_sample_s="all",
                 current_trace=dict(path=trace.name, polarity="negative", alignment_source="one clock"),
                 cumulative_net=dict(basis="sampling_corrected_net_generation",
                                     correction_source="synthetic initial subtracted and withdrawals included once"))
    data = dict(model="flow_review", mode="batch_net_amounts", source="synthetic", boundary="cell", unit="mmol",
                products=["CO", "H2"], flow_table=table,
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol", amount_source="assay",
                              electron_source="reduction", electron_equivalents={"CO": 2, "H2": 2}))
    full = run(data)
    split = full["flow_table"]["sample_intervals"]
    assert split["sum_of_intervals_mol"] == pytest.approx({"CO": 55e-6})
    assert split["amount_residual_mol"]["CO"] == pytest.approx(0)
    assert split["signed_charge_residual_c"] == pytest.approx(0)
    rows = split["windows"]
    assert [r["net_amounts_mol"]["CO"] for r in rows] == pytest.approx([20e-6, 24e-6, 11e-6])
    assert [r["signed_charge_c"] for r in rows] == pytest.approx([-9.6, -8.1, -5.25])
    assert all(r["missing_products"] == ["H2"] for r in rows)
    import csv
    import io

    export = runpy.run_path(str(ROOT / ".codex/skills/chem-reaction-kinetics/scripts/check_batch_windows.py"))["intervals_csv"]
    reply = run.project_root / "interval-reply.json"
    reply.write_text(json.dumps(full))
    table_rows = list(csv.DictReader(io.StringIO(export(reply))))
    measured = [r for r in table_rows if r["species"] == "CO"]
    assert [float(r["mean_net_rate_umol_h"]) for r in measured] == pytest.approx([600, 480, 132])
    assert [float(r["cumulative_net_mol"]) for r in measured] == pytest.approx([20e-6, 44e-6, 55e-6])
    assert [float(r["fe_percent"]) for r in measured] == pytest.approx([r["efficiency_fractions"]["CO"] * 100 for r in rows])
    missing = [r for r in table_rows if r["species"] == "H2"]
    assert len(missing) == 3 and all(r["fe_unavailable"] == "unmeasured" and not r["fe_percent"]
                                     and not r["mean_net_rate_umol_h"] for r in missing)
    rows[1]["net_amounts_mol"] = rows[1]["cumulative_net_amounts_mol"]
    reply.write_text(json.dumps(full))
    with pytest.raises(ValueError, match="interval rate mismatch"):
        export(reply)
    sheet.write_text(body.replace(",0.02,", ",,"))
    split = run(data)["flow_table"]["sample_intervals"]
    assert not split["sum_of_intervals_mol"] and not split["amount_residual_mol"]
    first, second, third = split["windows"]
    assert not first["efficiency_fractions"] and not second["efficiency_fractions"]
    assert third["net_amounts_mol"]["CO"] == pytest.approx(11e-6)
    sheet.write_text(body.replace(",0.055,", ",0.035,"))
    assert run(data)["flow_table"]["sample_intervals"]["windows"][2]["efficiency_fractions"]["CO"] is None
    for old, new, issue in (("cumulative_net_amount", "concentration_mM", "expected_flow_table_headers"),
                            (",120,", ",121,", "recorded_current_window_endpoints_required"),
                            (",0,0,", ",0,2,", "cumulative_net_requires_zero"),
                            (",0.02,mmol", ",0.02,umol", "mixed_cumulative_amount_metadata")):
        sheet.write_text(body.replace(old, new))
        run(data, issue)
    sheet.write_text(body)
    del table["cumulative_net"]["correction_source"]
    run(data, "correction_source")


def test_compare_archived_currents_on_common_sample_window(run):
    sheet, trace = run.project_root / "cells.csv", run.project_root / "electrolysis.csv"
    sheet.write_text("condition_id,boundary,species,event,time_s,volume_mL,concentration_mM,potential_v,"
                     "potential_scale,collection_start_s,collection_end_s\n" + "".join(
                         f"{cell},cell,HCOO-,{event},{potential},RHE,0,{stop}\n"
                         for cell, potential, stop, c in [("a", -.4, 1200, 2), ("b", -.5, 900, 3)]
                         for event in ["initial,0,10,0", f"sample,600,1,{c}", f"final,{stop},9,4"]))
    trace.write_text("condition_id,boundary,time_s,current,current_unit,charge_source\n" + "".join(
        f"{cell},cell,{t},{i},mA,q-{cell}\n" for cell, stop, i in [("a", 1200, -15), ("b", 900, -20)]
        for t in [0, 600, stop]))

    def save(cell, basis):
        table = dict(path=sheet.name, condition_id=cell, liquid_inventory="initial_sample_refill_final",
                     split_sample_s=600, current_trace=dict(path=trace.name, polarity="negative", alignment_source="t0"))
        area = dict(cm2=1 if cell == "a" else 2, basis=basis, source="synthetic") if basis else None
        result = run(dict(model="flow_review", mode="batch_net_amounts", source="synthetic", boundary="cell",
                          unit="umol", products=["HCOO-"], flow_table=table, faradaic=dict(
                              charge_from="flow_table", amount_basis="net_amounts_mol", amount_source="assay",
                              electrode_area=area, electron_source="CO2 reduction", electron_equivalents={"HCOO-": 2})))
        path = run.project_root / f"{cell}-{basis}.json"
        path.write_text(json.dumps(result))
        return path

    script = ROOT / ".codex/skills/chem-reaction-kinetics/scripts/check_batch_windows.py"
    compare = runpy.run_path(str(script))["compare_currents"]
    a, b = save("a", "geometric"), save("b", "geometric")
    with pytest.raises(ValueError, match="unmatched window"):
        compare(a, b)
    with pytest.raises(ValueError, match="exact saved window"):
        compare(a, b, window_s=[0, 300])
    diff = compare(a, b, window_s=[0, 600])["second_minus_first"]
    assert diff["efficiency_fraction"]["HCOO-"] > 0
    assert diff["mean_a"]["products"]["HCOO-"] > 0 > diff["mean_a_per_cm2"]["products"]["HCOO-"]
    for basis in (None, "ECSA"):
        other = compare(a, save("b", basis), window_s=[0, 600])["second_minus_first"]
        assert other["mean_a"] == diff["mean_a"] and "mean_a_per_cm2" not in other


def test_batch_net_amounts_one_trace_split_at_measured_sample(run):
    sheet, trace = run.project_root / "stock.csv", run.project_root / "trace.csv"
    sheet.write_text("condition_id,boundary,species,event,time_s,volume_mL,concentration_mM,potential_v,"
                     "potential_scale,collection_start_s,collection_end_s\n" + "".join(
                         f"a,cell,HCOO-,{event},-0.4,RHE,0,1200\n" for event in (
                             "initial,0,10,0.4", "sample,200,2,1.5", "refill,200,2,0.5",
                             "sample,600,1,2.2", "final,1200,9,7.5")))
    trace.write_text("condition_id,boundary,time_s,current,current_unit,charge_source\n" + "".join(
        f"a,cell,{t},{i},mA,q\n" for t, i in [(0, -10), (200, -20), (600, -10), (800, -30), (1200, -20)]))
    table = dict(path=sheet.name, condition_id="a", liquid_inventory="initial_sample_refill_final",
                 split_sample_s=200, current_trace=dict(path=trace.name, polarity="negative", alignment_source="one clock"))
    data = dict(model="flow_review", mode="batch_net_amounts", source="synthetic", boundary="cell", unit="umol",
                products=["HCOO-", "CH3OH"], flow_table=table,
                faradaic=dict(charge_from="flow_table", amount_basis="net_amounts_mol", amount_source="assay",
                              electron_source="CO2 reduction", electron_equivalents={"HCOO-": 2, "CH3OH": 6}))
    result = run(data)
    split = result["flow_table"]["sample_intervals"]
    assert split["early"]["signed_charge_c"] == -3 and split["late"]["signed_charge_c"] == -20
    assert split["early"]["net_amounts_mol"]["HCOO-"] == pytest.approx(11e-6)
    assert split["late"]["net_amounts_mol"]["HCOO-"] == pytest.approx(56.7e-6)
    assert result["faradaic"]["net_amounts_mol"]["HCOO-"] == pytest.approx(67.7e-6)
    for label, seconds, coulombs in (("early", 200, 3), ("late", 1000, 20)):
        row = split[label]
        mean = row["window_mean_current"]
        assert mean["duration_s"] == seconds
        assert mean["total_magnitude_a"] == pytest.approx(coulombs / seconds)
        assert mean["partial_magnitude_a"] == pytest.approx({
            "HCOO-": row["efficiency_fractions"]["HCOO-"] * coulombs / seconds,
        })
    delta = split["late_minus_early"]
    assert delta["window_mean_net_rates_mol_s"]["HCOO-"] == pytest.approx(1.7e-9)
    assert delta["efficiency_fractions"]["HCOO-"] == pytest.approx(-.160487269)
    assert delta["efficiency_fractions"]["CH3OH"] is None and split["missing_products"] == ["CH3OH"]
    table["split_sample_s"] = 800
    run(data, "split_requires_recorded_interior_liquid_sample")
    table["split_sample_s"] = 600
    trace.write_text(trace.read_text().replace("600,-10", "601,-10"))
    run(data, "recorded_current_window_endpoints_required")

    table["split_sample_s"] = "all"
    run(data, "recorded_current_window_endpoints_required")
    trace.write_text(trace.read_text().replace("601,-10", "600,-10"))
    # Three interior samples, two refills and a terminal sample reported with residual stock.
    table["liquid_inventory"] = "final_after_sample"
    sheet.write_text(sheet.read_text().replace("final,1200,9,7.5", ",-0.4,RHE,0,1200\na,cell,HCOO-,".join(
        ["sample,800,2,4", "refill,800,1,1", "sample,1200,1,5.5", "final,1200,7,5.5"])))
    result = run(data)
    series = result["flow_table"]["sample_intervals"]
    rows = series["windows"]
    assert [r["window_s"] for r in rows] == [[0, 200], [200, 600], [600, 800], [800, 1200]]
    assert [r["signed_charge_c"] for r in rows] == [-3, -6, -4, -10]
    assert [r["cumulative_signed_charge_c"] for r in rows] == [-3, -9, -13, -23]
    assert [r["cumulative_net_amounts_mol"]["HCOO-"] for r in rows] == pytest.approx([11e-6, 20e-6, 36.2e-6, 51.2e-6])
    assert rows[-1]["cumulative_net_amounts_mol"] == pytest.approx(result["faradaic"]["net_amounts_mol"])
    assert series["missing_products"] == ["CH3OH"] and all("CH3OH" not in r["net_amounts_mol"] for r in rows)
    stocks = [r["inventory_umol"]["HCOO-"] for r in rows]
    assert [v["sampled"] for v in stocks] == pytest.approx([0, 3, 2.2, 13.5])
    assert [v["refilled"] for v in stocks] == [0, 1, 0, 1]
    assert [v["net"] for v in stocks] == pytest.approx([11, 9, 16.2, 15])
    assert [v["initial"] for v in stocks[1:]] == [v["final"] for v in stocks[:-1]]

    # A blank interior assay removes both adjacent inventories, not the later independent increment.
    original = sheet.read_text()
    sheet.write_text(original.replace("sample,600,1,2.2", "sample,600,1,"))
    assert "sample_plots" not in result
    table["sample_plot_species"] = "HCOO-"
    partial = run(data)
    for key, unit, scale, metric in (("net_rate", "nmol/s", 1e9, "window_mean_net_rates_mol_s"),
                                     ("fe", "%", 100, "efficiency_fractions")):
        plot = partial["sample_plots"][key]
        doc = plot["document"]
        assert plot["status"] == "partial" and doc["x_axis"]["bounds"] == [0, 1200]
        assert doc["x_axis"]["unit"] == "s" and doc["y_axis"]["unit"] == unit
        series_doc, = doc["datasets"]
        points, source = series_doc["points"], series_doc["source"]
        assert [p["x"] for p in points] == [0, 200, 200, 200, 600, 600, 600, 800, 800, 800, 1200]
        assert all(p["y"] is None for p in points[2:-2])
        assert points[-1]["y"] == pytest.approx(rows[-1][metric]["HCOO-"] * scale)
        assert source["source_ref"]["liquid_sha256"] == sha256(sheet.read_bytes()).hexdigest()
        assert source["source_ref"]["current_sha256"] == sha256(trace.read_bytes()).hexdigest()
        assert source["point_sources"]["window-2"]["missing"]
        assert len(source["point_sources"]) == 4
    replay = runpy.run_path(str(ROOT / ".codex/skills/chem-reaction-kinetics/scripts/check_batch_windows.py"))["replay_plot"]
    archive, reply = run.project_root / "fe.plot.json", run.project_root / "reply.json"
    saved = partial["sample_plots"]["fe"]["document"]
    archive.write_text(json.dumps(saved))

    def verify():
        reply.write_text(json.dumps(run.call(TOOL, **replay(archive))))
        return replay(archive, reply)

    assert verify()["status"] == "matched"
    altered = deepcopy(saved)
    altered["datasets"][0]["points"][0]["y"] = 0
    archive.write_text(json.dumps(altered))
    changed = verify()
    assert changed["status"] == "figure_differs" and not changed["points_match"] and changed["evidence_matches"]
    archive.write_text(json.dumps(saved))
    current = trace.read_text()
    trace.write_text(current.replace("200,-20", "200,-25"))
    assert verify()["status"] == "current_changed"
    trace.write_text(current)
    assert partial["flow_table"]["missing_concentration_records"] == [4]
    assert partial["faradaic"]["reason"] == "no_measured_net_amounts"
    windows = partial["flow_table"]["sample_intervals"]["windows"]
    assert [w["signed_charge_c"] for w in windows] == [-3, -6, -4, -10]
    for i in (1, 2):
        assert "HCOO-" in windows[i]["missing_products"]
        assert not windows[i]["efficiency_fractions"] and not windows[i]["window_mean_net_rates_mol_s"]
    for i in (0, 3):
        assert windows[i]["efficiency_fractions"] == rows[i]["efficiency_fractions"]
    assert not windows[3]["cumulative_net_amounts_mol"]
    sheet.write_text(original.replace("refill,800,1,1", "refill,800,1,"))
    assert verify()["status"] == "liquid_changed" and json.loads(archive.read_text()) == saved
    windows = run(data)["flow_table"]["sample_intervals"]["windows"]
    assert windows[:3] == rows[:3] and windows[3]["inventory_umol"]["HCOO-"]["refilled"] is None
    sheet.write_text(original.replace("sample,600,1,2.2", "sample,600,1,invalid"))
    run(data, "missing_or_invalid_liquid_measurement")


def test_bundled_gas_feed_direction_and_net_contributors(run):
    ct = pytest.importorskip("cantera")
    schema = run({"cantera_schema": "gas"})
    assert "pressure_pa" in schema["required"]
    cfg = dict(mechanism="gri30.yaml", temperatures_k=[1500, 2000], target_species="CH3",
               gas_mole_fractions={"CH4": .1, "O2": .2, "N2": .7})
    run({"cantera_gas": cfg}, "pressure_pa")
    cfg["pressure_pa"] = 101325.
    run({"cantera_gas": dict(cfg, mechanism="../gri30.yaml")}, "literal_error")
    run({"cantera_gas": dict(cfg, target_species="CH3*")}, "cantera_unknown_gas_species")
    result = run({"cantera_gas": cfg})
    assert result["units"] == "kmol_m^-3_s^-1"
    path = Path(ct.__file__).parent / "data" / cfg["mechanism"]
    assert result["mechanism_sha256"] == sha256(path.read_bytes()).hexdigest()
    gas = ct.Solution(str(path))
    k = gas.species_index("CH3")
    for row, t, leading in zip(result["conditions"], cfg["temperatures_k"], ("HO2", "(+M)"), strict=True):
        gas.TPX = t, cfg["pressure_pa"], cfg["gas_mole_fractions"]
        nu = (gas.product_stoich_coeffs - gas.reactant_stoich_coeffs)[k]
        rates = nu * gas.net_rates_of_progress
        assert row["net"] == pytest.approx(sum(rates), rel=1e-10)
        assert row["temperature_k"] == t and row["omitted_count"] > 0
        top = row["contributions"][0]
        assert leading in top["equation"] and top["reaction_index"] == int(np.argmax(abs(rates)))
        assert top["reverse_rop"] > top["forward_rop"]
        assert top["net"] == pytest.approx(top["target_net_stoich"] * (top["forward_rop"] - top["reverse_rop"]))
    sink = run({"cantera_gas": dict(cfg, target_species="CH4")})
    assert all(row["net"] < 0 for row in sink["conditions"])


def test_gas_retains_hidden_sink_and_reversed_source_across_temperatures(run):
    ct = pytest.importorskip("cantera")
    gas = ct.Solution(str(Path(ct.__file__).parent / "data" / "gri30.yaml"))
    for target, fraction in (("H", 1e-11), ("HO2", 1e-4)):
        feed = dict(H2=.05, CO=.05, CO2=.05, H2O=.1, CH4=.05, O2=.2, H2O2=.005, CH2O=.001)
        feed[target] = fraction
        feed["N2"] = 1 - sum(feed.values())
        cfg = dict(mechanism="gri30.yaml", temperatures_k=[1000, 2000], target_species=target,
                   pressure_pa=101325., gas_mole_fractions=feed)
        low, high = run({"cantera_gas": cfg})["conditions"]
        k = gas.species_index(target)
        nu = (gas.product_stoich_coeffs - gas.reactant_stoich_coeffs)[k]
        for row in (low, high):
            gas.TPX = row["temperature_k"], cfg["pressure_pa"], feed
            net = nu * gas.net_rates_of_progress
            f, r = nu * gas.forward_rates_of_progress, -nu * gas.reverse_rates_of_progress
            assert row["leaders"] == dict(net_sink=np.argmin(net), net_source=np.argmax(net),
                                          production=np.argmax(np.maximum(f, r)),
                                          consumption=np.argmax(np.maximum(-f, -r)))
            visible = {p["reaction_index"]: p["net"] for p in row["contributions"]}
            assert set(low["leaders"].values()) | set(high["leaders"].values()) <= visible.keys()
            assert len(visible) + row["omitted_count"] == np.count_nonzero(nu)
            assert visible == pytest.approx({i: net[i] for i in visible})
        if target == "H":
            assert all(p["net"] > 0 for p in high["contributions"][:10])
            assert high["leaders"]["net_sink"] == 52
        else:
            assert low["leaders"]["net_sink"] == high["leaders"]["net_source"] == 115


def test_reopen_gas_steps_align_duplicate_equations_and_missing_ranks(run):
    import csv
    import io

    from chem_compute_campaign.cantera_rate_plot import rate_csv
    from chem_compute_core.scientific_plot import ScientificPlot

    def part(i, f, r):
        return dict(reaction_index=i, equation="2 HO2 <=> H2O2 + O2", target_net_stoich=-2,
                    forward_rop=f, reverse_rop=r, production=2*r, consumption=2*f, net=2*(r-f))

    def point(t, f, r, steps):
        return dict(temperature_k=t, production=2*r, consumption=2*f, net=2*(r-f), native_net=2*(r-f),
                    within_thermo_range=True, roundoff_allowance=1e-12, omitted_count=2-len(steps), contributions=steps)

    record = dict(type="cantera_gas_instantaneous", units="kmol_m^-3_s^-1", phase="gri30",
                  basis="independent_feed_TPX_not_steady_yield_or_rate_control",
                  mechanism="gri30.yaml", mechanism_sha256="1"*64, cantera_version="fixture",
                  target_species="HO2", pressure_pa=101325, gas_mole_fractions={"HO2": .5, "O2": .5},
                  temperatures_k=[2000, 1000], conditions=[
                      point(2000, 1, 3, [part(115, 1, 3)]),
                      point(1000, 4, 1, [part(114, 2, 0), part(115, 2, 1)])])
    path = run.project_root / "feed.json"
    path.write_text(json.dumps(record))
    source = dict(archive=dict(path=path.name))
    result = run(dict(cantera_rate_plot=dict(prediction=source)))
    assert result["solver_invocations"] == 0 and result["status"] == "partial"
    assert [step["reaction_index"] for step in result["reversals"]] == [115]
    change, = result["net_changes"]
    assert (change["delta_total"], change["delta_paired"], change["unattributed_net_change"]) == (10, 6, 4)
    assert change["closure"] == "incomplete" and change["unpaired_indices"] == [114]
    assert [p["reaction_index"] for p in change["paired_steps"]] == [115]
    # Zero remainder alone cannot prove that the archive is complete.
    extra = deepcopy(record)
    steps = extra["conditions"][0]["contributions"]
    steps.append(part(114, 0, 0))
    extra["conditions"][1]["omitted_count"] = 1
    assert run(dict(cantera_rate_plot=dict(prediction=extra)))["net_changes"][0]["closure"] == "incomplete"
    for sample in extra["conditions"]:
        sample["omitted_count"] = 0
    complete, = run(dict(cantera_rate_plot=dict(prediction=extra)))["net_changes"]
    assert complete["closure"] == "closed" and complete["unattributed_net_change"] == 0
    assert [p["delta_net"] for p in complete["paired_steps"]] == [6, 4]
    plot = ScientificPlot.model_validate(result["document"])
    rows = list(csv.DictReader(io.StringIO(rate_csv(plot))))
    assert [(r["reaction_index"], r["net"]) for r in rows[2:]] == [
        ("114", "-4.0"), ("114", ""), ("115", "-2.0"), ("115", "4.0")]
    assert rows[3]["direction"] == "not_retained"
    pin = plot.datasets[0].source.analysis_input_identity["gas_feed"]["prediction_archive"]
    assert all(json.loads(row["prediction_archive"]) == pin == result["prediction_archive"] for row in rows)
    assert [(r["condition_index"], r["contribution_index"]) for r in rows[2:]] == [
        ("1", "0"), ("0", ""), ("1", "1"), ("0", "0")]
    path.write_text(json.dumps(record, indent=2))
    run(dict(cantera_rate_plot=dict(prediction=dict(archive=pin))), "cantera_archive_sha256_mismatch")
    assert list(csv.DictReader(io.StringIO(rate_csv(plot)))) == rows
    plot.datasets[-1].points[-1].y = 0
    with pytest.raises(ValueError, match="inconsistent_cantera_gas_point"):
        rate_csv(plot)
    run(dict(cantera_reaction_flux=dict(prediction=source)), "expected_cantera_surface_prediction")
    record["conditions"][0]["contributions"][0]["equation"] = "unrelated"
    run(dict(cantera_rate_plot=dict(prediction=record)), "inconsistent_cantera_gas_reaction_index")
    record["units"] = "kmol_m^-2_s^-1"
    run(dict(cantera_rate_plot=dict(prediction=record)), "inconsistent_cantera_gas_feed_record")


def test_gas_plot_union_keeps_total_and_legend_visible():
    pytest.importorskip("matplotlib")
    from chem_compute_campaign.cantera_rate_plot import rate_plot
    from chem_compute_core.scientific_plot import ScientificPlot
    from chem_compute_core.scientific_plot_render import build_figure

    # Two disjoint retained top tens, not a simulation.
    def condition(t, start):
        steps = [dict(reaction_index=i, equation=f"S{i} => H + P{i}", target_net_stoich=1,
                      forward_rop=1, reverse_rop=0, production=1, consumption=0, net=1)
                 for i in range(start, start + 10)]
        return dict(temperature_k=t, production=11, consumption=0, net=11, native_net=11,
                    within_thermo_range=True, roundoff_allowance=1e-12, omitted_count=10, contributions=steps)

    record = dict(type="cantera_gas_instantaneous", units="kmol_m^-3_s^-1", phase="gri30",
                  basis="independent_feed_TPX_not_steady_yield_or_rate_control",
                  mechanism="gri30.yaml", mechanism_sha256="1"*64, cantera_version="fixture",
                  target_species="H", pressure_pa=101325, gas_mole_fractions={"H2": .5, "O2": .5},
                  temperatures_k=[1000, 2000], conditions=[condition(1000, 1), condition(2000, 11)])
    document = ScientificPlot.model_validate(rate_plot(dict(prediction=record))["document"])
    fig = build_figure(document)
    fig.canvas.draw()
    ax = fig.axes[0]
    assert len(ax.lines) == len(ax.get_legend().get_texts()) == 21
    legend = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    assert ax.bbox.contains(*legend.min) and ax.bbox.contains(*legend.max)
    assert len({(line.get_color(), line.get_marker()) for line in ax.lines}) == 21
    assert list(ax.lines[0].get_ydata()) == [11, 11]
    assert all(line.get_linestyle() == "None" and np.isnan(line.get_ydata()).sum() == 1 for line in ax.lines[1:])


def test_closed_flux_skill_brackets_only_observed_signs(tmp_path):
    review = runpy.run_path(str(ROOT / ".codex/skills/chem-reaction-kinetics/scripts/closed_flux.py"))["review"]
    # A <-> B <-> C: B starts as product of one step and reactant of the other.
    rates = [dict(reactant=a, product=b, ts=a+b, forward_s_inv=1., reverse_s_inv=1.)
             for a, b in ("AB", "BC")]

    def point(t, a, b, c):
        return dict(time_s=t, coverage=dict(A=a, B=b, C=c), net_flux_per_site_s=dict(AB=a-b, BC=b-c))

    # Synthetic algebraic samples only (no trajectory inference).
    history = [point(0, 1., 0., 0.), point(1, .25, .5, .25)]
    result = dict(type="closed_single_site_transient", temperature_k=300, initial=history[0]["coverage"],
                  time_s=1., rates=rates, history=history)
    path = tmp_path / "run.json"

    def check(species="B"):
        path.write_text(json.dumps(dict(response=dict(status="ok", required_followups=[result]))))
        return review(path, species)

    report = check()
    change, = report["sign_change_brackets"]
    assert change["direction"] == "to_consumption" and change["right"]["y"] == -.5
    series, = report["document"]["datasets"]
    assert series["source"]["source_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert series["y_unit"] == "s⁻¹" and series["x_unit"] == "s"
    assert check("A")["sign_change_brackets"][0]["direction"] == "to_production"
    history.insert(1, point(.25, 1/3, 1/3, 1/3))
    report = check()
    assert report["sampled_zero_s"] == [.25]
    bracket, = report["sign_change_brackets"]
    assert (bracket["left"]["x"], bracket["right"]["x"]) == (0, 1)
    assert [p["y"] for p in report["document"]["datasets"][0]["points"]] == [1., 0., -.5]
    history[-1] = point(1, 1/3, math.nextafter(1/3, 1.), 1/3)
    report = check()
    assert report["roundoff_unresolved_s"] == [1] and not report["sign_change_brackets"]
    history.pop()
    assert check()["sign_change_brackets"] == []  # hitting zero need not imply crossing
    history.pop(0)
    assert check()["sampled_zero_s"] == [.25] and not check()["sign_change_brackets"]
    del history[0]["net_flux_per_site_s"]["BC"]
    with pytest.raises(ValueError, match="incomplete channel"):
        check()


def test_closed_flux_window_uses_saved_population_not_sparse_quadrature(tmp_path):
    review = runpy.run_path(str(ROOT / ".codex/skills/chem-reaction-kinetics/scripts/closed_flux.py"))["review"]
    # Rounded snapshots of a synthetic A <-> B and A <-> C closed network.
    rates = [dict(reactant="A", product=b, ts="ts"+b, forward_s_inv=k, reverse_s_inv=r)
             for b, k, r in [("B", 4., 4.), ("C", 1., .1)]]

    def point(t, a, b, c):
        return dict(time_s=t, coverage=dict(A=a, B=b, C=c),
                    net_flux_per_site_s=dict(tsB=4*a-4*b, tsC=a-.1*c))

    record = dict(type="closed_single_site_transient", initial=dict(A=1, B=0, C=0),
                  time_s=.4, rates=rates, temperature_k=300,
                  history=[point(.3, .426113, .393396, .180491), point(.4, .384821, .396325, .218854)])
    path = tmp_path / "closed.json"
    path.write_text(json.dumps(record))
    a, b, c = [review(path, name, (.3, .4))["inventory_window"] for name in "ABC"]
    assert abs(sum(w["net_change_per_site"] for w in [a, b, c])) < 1e-12
    assert a["start"]["terms"][0]["contribution"] < 0 < a["end"]["terms"][0]["contribution"]
    assert a["end"]["net_per_site_s"] < 0 and a["net_change_per_site"] < 0
    assert b["end"]["net_per_site_s"] < 0 and b["net_change_unit"] == "per_site"
    assert b["net_change_per_site"] == pytest.approx(.002929)
    with pytest.raises(ValueError, match="need recorded history"):
        review(path, "B", (.3, .35))
    with pytest.raises(ValueError, match="increasing"):
        review(path, "B", (.4, .3))
    path.write_text(json.dumps(dict(record, type="open_mass_action")))
    with pytest.raises(ValueError, match="closed_single_site"):
        review(path, "B", (.3, .4))
