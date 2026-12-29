"""Reference-state transfer from CHE to three independent kinetic calculations."""

import math
from copy import deepcopy

import pytest
from _mcp_test_helpers import skill_example
from chem_compute_campaign.catmap_kinetics import _payload_digest
from chem_compute_campaign.kinetic_handoff import eyring_pair
from chem_compute_campaign.kinetics_inference_forward import digest
from scipy.constants import Boltzmann, Planck, elementary_charge
from test_che_path_thermodynamics import invoke as invoke
from test_kinetic_replay_boundaries import FREE, example
from test_kinetic_replay_boundaries import run as run


def _network(invoke, temperature, log_pressure):
    source = skill_example("chem-electrocatalysis", FREE, case="h2-pair-thermodynamics")
    source["temperature_k"] = temperature
    for state in source["states"]:
        state["temperature_k"] = temperature
    result = invoke(FREE, source)
    assert result["status"] == "ok"
    series = result["che_profile"]["series"]
    assert len(series) == 2
    for condition in series:
        path = condition["pathways"][0]
        assert path["status"] == "resolved" and path["limiting_potential_v"] is None
        assert path["net_delta_g_ev"] == pytest.approx(-0.03)
    step = series[0]["pathways"][0]["steps"][0]
    species = {}
    for row in result["rows"]:
        context = {k: row[k] for k in ("unit", "temperature_k", "reference_state", "method_profile")}
        species[row["state_id"]] = dict(
            context, formula=row["net_formula"].removeprefix("Pt"), sites=row["sites"], g_ev=row["delta_g_ev"],
            charge=row["charge"], evidence=row["evidence"][0],
        )
    species["H2_g"].update(pressure_bar=10**log_pressure, standard_pressure_bar=1)
    terms = step["stoichiometry"]
    saddle = dict(
        context, ts=step["step_id"], imaginary_modes=1, forward_barrier_ev=0.76,
        reactants={k: int(-v) for k, v in terms.items() if v < 0},
        products={k: int(v) for k, v in terms.items() if v > 0},
        connectivity_evidence="independent synthetic H-H saddle",
    )
    return dict(model="open", pools={"M": 1}, initial={"s": 1, "H_s": 0}, species=species,
                steps=[saddle], time_s=50, sample_times_s=[0, 45, 50], residual_tolerance_s_inv=1e-8)


def _export(run, net, point):
    args = example("catmap-frozen-h2")
    export = args["catmap_export"]
    temperature, log_pressure = point
    export.update(temperature_k=temperature, descriptor_values=[point], barrier_reference_descriptor=point,
                  pressure_bar=10**log_pressure, gas_partial_pressures_bar={"H2_g": 10**log_pressure})
    cfg = export["steps"][0]
    source = net["steps"][0]
    assert cfg["id"] == source["ts"] and cfg["forward_barrier_ev"] == source["forward_barrier_ev"]
    assert all(cfg[side] == source[side] for side in ("reactants", "products"))
    out = run(args)
    return dict(payload=out["payload"], payload_sha256=out["payload_sha256"],
                comparison=dict(network=net, flux_tolerance_per_site_s=1e-7))


def _native(tmp_path, monkeypatch, temperature, net):
    """Run one fresh, test-authored model per temperature. Do not load user code."""
    catmap = pytest.importorskip("catmap")
    if catmap.__version__ != "0.3.1":
        pytest.skip("Source constants apply only to CatMAP 0.3.1")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.mkm").write_text(
        "rxn_expressions = ['2*_s + H2_g <-> H-H_s + *_s -> 2H_s']\n"
        "surface_names = ['fixture']\n"
        "descriptor_names = ['temperature', 'logPressure']\n"
        f"descriptor_ranges = [[{temperature}, {temperature}], [-0.2, 0.2]]\n"
        f"resolution = 2\ntemperature = {temperature}\n"
        "species_definitions = {'H2_g': {'pressure': 1.0, 'concentration': 1.0}, "
        "'s': {'site_names': ['111'], 'total': 1}}\n"
        "input_file = 'energies.txt'\ngas_thermo_mode = 'frozen_gas'\n"
        "adsorbate_thermo_mode = 'frozen_adsorbate'\nscaler = 'ThermodynamicScaler'\ntolerance = 1e-13\n"
    )
    (tmp_path / "energies.txt").write_text(
        "surface_name\tsite_name\tspecies_name\tformation_energy\tfrequencies\treference\n"
        f"None\tgas\tH2\t{net['species']['H2_g']['g_ev']}\t[]\tfixture\n"
        f"fixture\t111\tH\t{net['species']['H_s']['g_ev']}\t[]\tfixture\n"
        f"fixture\t111\tH-H\t{net['steps'][0]['forward_barrier_ev']}\t[]\tfixture\n"
    )
    model = catmap.ReactionModel(setup_file="model.mkm")
    model.output_variables = ["coverage", "turnover_frequency", "rate_constant"]
    model.run(recalculate=True)
    return model


def _equilibrium(t, log_p, kb):
    ratio = 10 ** (log_p / 2) * math.exp(0.015 / (kb * t))
    return ratio / (1 + ratio)


def _synthetic_point(t=300, log_p=-0.2):
    kb = 8.617332478e-5
    prefactor = kb * t / 4.135667516e-15
    pair = dict(forward=prefactor * math.exp(-0.76 / (kb * t)), reverse=prefactor * math.exp(-0.79 / (kb * t)))
    return dict(descriptor=[t, log_p], coverage={"H_s": _equilibrium(t, log_p, kb)},
                native_rates_s_inv={"dissociation": pair}, net_gas_flux_per_site_s={"H2_g": 0})


def _result(point):
    return dict(source_version="0.3.1", source_sha256=digest([point]), points=[point])


def test_rate_pair_checks_each_direction():
    thermal = Boltzmann * 300
    for key in (0, 1):
        barriers = [0.76, 0.79]
        barriers[key] = math.nan
        with pytest.raises(ValueError, match="rate_out_of_range"):
            eyring_pair(thermal, *barriers)
    for invalid in (0, math.nan, math.inf):
        with pytest.raises(ValueError, match="planck_constant_out_of_range"):
            eyring_pair(thermal, 0.76, 0.79, planck_j_s=invalid)


def test_unchecked_grid_points_are_raw_observations_only(invoke, run):
    args = example("catmap-frozen-h2")
    export = args["catmap_export"]
    export["descriptor_values"].append([300, 0.2])
    export["selectivity_products"] = ["H2_g"]
    out = run(args)
    for key in ("conditions", "descriptors"):
        invalid = dict(out["payload"], **{key: [0]})
        run({"catmap_readback": dict(payload=invalid, payload_sha256=_payload_digest(invalid))},
            "catmap_readback_requires_canonical_export")
    other = _synthetic_point(log_p=0.2)
    other["net_gas_flux_per_site_s"]["H2_g"] = 1.0
    receipt = dict(payload=out["payload"], payload_sha256=out["payload_sha256"], result=_result(other))
    for include_reference in (False, True):
        if include_reference:
            receipt["result"]["points"].append(_synthetic_point())
            receipt["result"]["source_sha256"] = digest(receipt["result"]["points"])
            receipt["comparison"] = dict(network=_network(invoke, 300, -0.2), flux_tolerance_per_site_s=1e-7)
        out = run({"catmap_readback": receipt})
        expected = "compared" if include_reference else "reference_descriptor_result_missing"
        assert out["comparison"]["status"] == expected
        assert out["result"]["points"][0] == other
        flux = out["readback"]["non_equilibrium"]
        assert flux["status"] == "net_flux_unresolved"
        assert flux["non_reference_replay_only"] == [[300, 0.2]]
        assert flux["selectivity"][0]["status"] == "comparison_unresolved"
        assert flux["selectivity"][0]["values"] is None


@pytest.mark.parametrize("temperature", [300, 330])
def test_native_catmap_nonzero_binding(invoke, run, tmp_path, monkeypatch, temperature):
    assert "rate_reference" in run({"catmap_schema": "export"})["properties"]
    spec = run({"catmap_schema": "readback"})["$defs"]["CatMapCoveragePoint"]
    assert "native_rates_s_inv" in spec["properties"]
    nets = [_network(invoke, temperature, p) for p in (-0.2, 0.2)]
    receipts = [_export(run, net, [temperature, p]) for net, p in zip(nets, (-0.2, 0.2), strict=True)]
    model = _native(tmp_path, monkeypatch, temperature, nets[0])
    assert model.adsorbate_names == ("H_s",) and model.gas_names == ("H2_g",)
    raw = {}
    for key in ("coverage", "turnover_frequency", "rate_constant"):
        raw[key] = {tuple(map(float, pt)): list(map(float, v)) for pt, v in getattr(model, key + "_map")}
        assert set(raw[key]) == {(temperature, -0.2), (temperature, 0.2)}
    for log_p, receipt in zip((-0.2, 0.2), receipts, strict=True):
        descriptor = (temperature, log_p)
        forward, reverse = raw["rate_constant"][descriptor]
        theta, vacancy = raw["coverage"][descriptor]
        assert theta + vacancy == pytest.approx(1, abs=1e-12)
        tof, = raw["turnover_frequency"][descriptor]
        assert theta == pytest.approx(_equilibrium(temperature, log_p, float(model._kB)), abs=1e-9)
        receipt["result"] = _result(dict(
            descriptor=list(descriptor), coverage={"H_s": theta},
            native_rates_s_inv={"dissociation": dict(forward=forward, reverse=reverse)},
            net_gas_flux_per_site_s={"H2_g": tof},
        ))
        out = run({"catmap_readback": receipt})
        check = out["comparison"]
        assert check["status"] == "compared" and check["flow_status"] == "within_tolerance"
        assert check["si_external_residual_s_inv"] > 1e-8
        assert check["external_residual_s_inv"] <= 1e-8
        assert check["coverage_external_minus_internal"]["H_s"] == pytest.approx(0, abs=1e-9)
        assert check["inferred_coverage"]["s"] == pytest.approx(vacancy, abs=1e-12)
        assert out["readback"]["non_equilibrium"]["status"] == "net_flux_unresolved"


def test_rate_provenance_must_match_before_comparison(invoke, run):
    net = _network(invoke, 300, -0.2)
    receipt = _export(run, net, [300, -0.2])
    point = _synthetic_point()
    receipt["result"] = _result(point)
    read = {"catmap_readback": receipt}
    valid = run(read)
    assert valid["comparison"]["status"] == "compared"
    for failure, reason in (
        ("temperature", "native_rate_mismatch"), ("reverse", "native_rate_mismatch"),
        ("missing", "native_rate_evidence_incomplete"), ("version", "condition_mismatch"),
        ("barrier", "condition_mismatch"), ("method_profile", "condition_mismatch"),
        ("reference_state", "condition_mismatch"), ("network", "native_rate_network_required"),
        ("coverage", "external_steady_state_unresolved"),
    ):
        broken = deepcopy(receipt)
        sample = broken["result"]["points"][0]
        if failure == "temperature":
            sample["native_rates_s_inv"] = _synthetic_point(330)["native_rates_s_inv"]
        elif failure == "reverse":
            sample["native_rates_s_inv"]["dissociation"]["reverse"] *= 1.01
        elif failure == "missing":
            del sample["native_rates_s_inv"]
        elif failure == "network":
            del broken["comparison"]
        elif failure == "coverage":
            sample["coverage"]["H_s"] = 0.2
        elif failure == "version":
            broken["result"]["source_version"] = "0.3.0"
        else:
            other = broken["comparison"]["network"]
            if failure == "barrier":
                other["steps"][0]["forward_barrier_ev"] += 0.01
            else:
                for row in [*other["species"].values(), *other["steps"]]:
                    row[failure] = "other"
        sample["net_gas_flux_per_site_s"]["H2_g"] = 0.1
        broken["result"]["source_sha256"] = digest([sample])
        out = run({"catmap_readback": broken})
        assert out["result"]["points"][0] == sample
        assert out["comparison"]["status"] == reason
        assert out["readback"]["non_equilibrium"]["status"] == "net_flux_unresolved"
    tampered = deepcopy(receipt)
    del tampered["payload"]["rate_reference"]
    run({"catmap_readback": tampered}, "payload_digest_mismatch")
    duplicate = deepcopy(point)
    duplicate["native_rates_s_inv"] = {"dissociation ": dict(forward=900, reverse=800), **point["native_rates_s_inv"]}
    run({"catmap_readback": dict(receipt, result=_result(duplicate))}, "duplicate_normalized_kinetic_key")
    assert run(read) == valid


def test_legacy_si_and_reference_descriptor(invoke, run):
    args = example("catmap-frozen-h2")
    export = args["catmap_export"]
    export["descriptor_values"].append([330, -0.2])
    run(args, "one_temperature_per_export")
    del export["rate_reference"]
    net = _network(invoke, 300, -0.2)
    point = _synthetic_point()
    del point["native_rates_s_inv"]
    for descriptor in ([300, -0.2], [330, -0.2], [300, 0.2]):
        export.update(descriptor_values=[descriptor], barrier_reference_descriptor=descriptor)
        point["descriptor"] = descriptor
        out = run(args)
        assert "rate_reference" not in out["payload"]
        receipt = dict(payload=out["payload"], payload_sha256=out["payload_sha256"],
                       result=_result(point), comparison=dict(network=net, flux_tolerance_per_site_s=1e-7))
        result = run({"catmap_readback": receipt})
        expected = "external_steady_state_unresolved" if descriptor == [300, -0.2] else "condition_mismatch"
        assert result["comparison"]["status"] == expected


def test_electrochemical_descriptor_cannot_certify_a_neutral_network(invoke, run):
    tool = "chem_compute_campaign_plan_followups"
    probe = invoke(tool, skill_example("chem-reaction-kinetics", tool, case="kinetics-backend-probe"))
    catmap = probe["backends"]["catmap"]
    assert catmap["native_model_executed"] is False
    assert "use_fresh_model_per_temperature" in catmap["recovery"]["native_rate_mismatch"]
    net = _network(invoke, 300, -0.2)
    args = example("catmap-frozen-h2")
    for name, value in (("voltage", 0.4), ("pH", 8), ("potential_v", 0.01)):
        args["catmap_export"].update(descriptor_names=[name], descriptor_values=[[value]],
                                     barrier_reference_descriptor=[value])
        out = run(args)
        point = dict(_synthetic_point(), descriptor=[value])
        receipt = dict(payload=out["payload"], payload_sha256=out["payload_sha256"], result=_result(point),
                       comparison=dict(network=net, flux_tolerance_per_site_s=1e-7))
        result = run({"catmap_readback": receipt})
        assert result["result"]["points"] == [point]
        assert result["comparison"]["reason"] == "electrochemical_descriptor_requires_conditioned_network"


@pytest.mark.parametrize(("temperature", "duration"), [(300, 1200), (330, 60)])
def test_dissociation_rates_and_three_site_restart(invoke, run, temperature, duration):
    assert "network" in invoke("chem_compute_campaign_plan_followups", {
        "task": {"task_family": "microkinetics", "schema": "lattice_kmc"},
    })["schema"]["document"]["properties"]
    net = _network(invoke, temperature, -0.2)
    kt = Boltzmann * temperature
    a = kt / Planck * math.exp(-0.76 * elementary_charge / kt) * 10**-0.2
    b = kt / Planck * math.exp(-0.79 * elementary_charge / kt)
    expected = _equilibrium(temperature, -0.2, Boltzmann / elementary_charge)
    mean = run(net)
    assert mean["coverage"]["H_s"] == pytest.approx(expected, abs=1e-9)
    args = example("spatial_adsorption")
    doc = args["document"]
    doc["lattice"].update(shape=[3], basis=[dict(id="a", site_type="A", initial="s")],
                          bonds=[dict(basis=["a", "a"], offset=[1])])
    doc["site_types"] = {"A": ["s", "H_s"]}
    doc["network"] = dict(source="test", evidence_kind="synthetic", site_type_pools={"A": "M"}, document=net)
    omega = -0.03 - kt / elementary_charge * math.log(10**-0.2)
    doc["rules"][0].update(
        roles=[dict(site_type="A", before="s", after="H_s")] * 2, edge_kind="nearest",
        rate=dict(mode="open_network", ts="dissociation", factor_per_assignment=1.0,
                  mapping_source="one equivalent pair per edge"),
        local_balance=dict(delta_omega_ev=omega, source="H2 gas activity"),
    )
    doc.update(seeds=[1, 3, 7, 11], end_time_s=duration, equilibration_s=duration / 10,
               thermodynamics=dict(temperature_k=temperature, reference_state="1 bar", source="test"))
    args["options"].update(event_budget=3, include_checkpoint=True)
    first = run(args, status="partial")
    assert first["rates"][0]["instance_count"] == 3
    assert first["rates"][0]["forward_s_inv"] == pytest.approx(a, rel=1e-10)
    assert first["rates"][0]["reverse_s_inv"] == pytest.approx(b, rel=1e-10)
    args["options"]["event_budget"] = 10000
    resumed = run(dict(args, checkpoint=first["checkpoint"]))
    clean = run(args)
    assert resumed["checkpoint"] == clean["checkpoint"] and resumed["windows"] == clean["windows"]
    coverage = next(row for row in clean["windows"]["production"]["coverage"] if row["state"] == "H_s")
    # The ring has two populations, vacancy and a pair, with rates 3a and b.
    assert coverage["mean"] == pytest.approx(2 * a / (3 * a + b), abs=0.02)
    wrong = deepcopy(args)
    wrong["document"]["thermodynamics"]["temperature_k"] += 1
    run(wrong, "local_interaction_open_network_context_mismatch")


@pytest.mark.parametrize("temperature", [300, 330])
def test_dissociation_cantera(invoke, run, temperature):
    pytest.importorskip("cantera")
    assert "network" in run({"cantera_schema": "mapped"})["properties"]
    net = _network(invoke, temperature, -0.2)
    native = run({"cantera_mapped": dict(network=net, site_density_mol_cm2=2e-9,
                                         site_density_ref="synthetic", source="frozen H2")})
    assert native["steady"]["status"] == "within_endpoint_tolerance"
    expected = _equilibrium(temperature, -0.2, Boltzmann / elementary_charge)
    assert native["endpoint"]["coverage"]["H_s"] == pytest.approx(expected, abs=1e-9)


def test_pcet_energy_is_shifted_once_across_the_lattice_protocol(invoke, run):
    # Replace dissociation with H+ + e- + * -> H*. The reservoir is now
    # electrochemical. Reuse only the two unshifted surface energies.
    source = skill_example("chem-electrocatalysis", FREE, case="h2-pair-thermodynamics")
    che = source["che_profile"]
    del source["states"][0], source["reference_stoichiometry"]["H2_g"], che["counts"]["H2_g"]
    che["counts"]["H_s"] = dict(electrons=1, protons=1)
    kt = Boltzmann * source["temperature_k"] / elementary_charge
    che.update(
        conditions=[dict(scale="RHE", ph=7, potential_v=0.04), dict(scale="RHE", ph=12, potential_v=-0.04),
                    dict(scale="SHE", ph=7, potential_v=0.04 - 7 * kt * math.log(10))],
        pathways=[dict(path_id="adsorb", steps=[dict(step_id="ads", stoichiometry={"s": -1, "H_s": 1})])],
    )
    profile = invoke(FREE, source)
    energies = [s["pathways"][0]["net_delta_g_ev"] for s in profile["che_profile"]["series"]]
    assert energies == pytest.approx([0.025, -0.055, 0.025], abs=1e-12)
    args = example("spatial_che_protocol")
    doc = args["document"]
    binding = doc["network"]
    net = binding["document"]
    for row in [*net["species"].values(), *net["steps"]]:
        row.update(method_profile=source["method_profile"], reference_state="1 bar")
    base = {row["state_id"]: row["delta_g_ev"] for row in profile["rows"]}
    net["species"]["*"]["g_ev"] = base["s"]
    net["species"]["H*"]["g_ev"] = base["H_s"]
    doc["thermodynamics"]["reference_state"] = "1 bar"
    doc["rules"][0]["local_balance"]["delta_omega_ev"] = energies[0]
    pairs = []
    for energy, condition in zip(energies, che["conditions"], strict=True):
        cfg = deepcopy(binding["che"])
        cfg.update(ph=condition["ph"], potential_v=condition["potential_v"])
        cfg["convention"]["potential_scale"] = condition["scale"]
        result = run(dict(net, che=cfg))
        rate = result["rates"][0]
        assert rate["reaction_ev"] == pytest.approx(energy, abs=1e-12)
        barrier = 0.76 + 0.5 * (energy - base["H_s"])
        pair = [kt * elementary_charge / Planck * math.exp(-g / kt) for g in (barrier, barrier - energy)]
        assert [rate["forward_s_inv"], rate["reverse_s_inv"]] == pytest.approx(pair, rel=1e-10)
        occupancy = (1 - math.exp(-sum(pair) * net["time_s"])) * pair[0] / sum(pair)
        assert result["coverage"]["H*"] == pytest.approx(occupancy, abs=1e-8)
        pairs.append(pair)
    assert pairs[0] == pytest.approx(pairs[2], rel=1e-10)
    first = run(args, status="partial")
    args["options"]["event_budget"] = 10000
    changed = deepcopy(args)
    changed["document"]["network"]["che"]["reference_ref"] = "another reference"
    run(dict(changed, checkpoint=first["checkpoint"]), "lattice_checkpoint_model_mismatch")
    resumed = run(dict(args, checkpoint=first["checkpoint"]))
    full = run(args)
    assert resumed["checkpoint"] == full["checkpoint"] and resumed["windows"] == full["windows"]
    for stage, pair in zip(full["potential_protocol"]["stages"], pairs[:2], strict=True):
        local = stage["rates"][0]
        assert [local["forward_s_inv"], local["reverse_s_inv"]] == pytest.approx(pair, rel=1e-10)
