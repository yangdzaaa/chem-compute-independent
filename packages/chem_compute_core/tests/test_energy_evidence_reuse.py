"""Replaying energy observations across the thermochemistry and rate boundaries."""

import math
from copy import deepcopy

import pytest
from _mcp_test_helpers import skill_example
from chem_compute_campaign.free_energy_profile import che_profile, site_comparison
from chem_compute_core.energy_evidence import energy_evidence_issue
from scipy.constants import Avogadro, Boltzmann, Planck, elementary_charge, physical_constants
from test_bridge_cycles import case
from test_campaign_molecular_kinetics import model
from test_campaign_periodic_handoff import linked, request
from test_che_candidate_replay import check_prediction, components, item
from test_che_candidate_replay import network as surface
from test_che_path_thermodynamics import FREE, TOOL, peroxide
from test_che_path_thermodynamics import invoke as invoke
from test_kinetic_replay_boundaries import example
from test_kinetic_replay_boundaries import run as run
from test_md_replica_handoff import multi as multi
from test_periodic_neb_handoff import network, receipt


def _research(name):
    return skill_example("chem-real-compute-orchestration", "chem_compute_research_orchestrate",
                         case=name, reference="methods.md")["available_resources"]["free_energy"]


def test_missing_history_and_explicit_failure_are_distinct(invoke):
    data = _research("che-profile")
    verified = invoke(FREE, data)
    assert verified["status"] == "ok"
    first, second = verified["che_profile"]["series"]
    assert first["energies_ev"] == pytest.approx([0, 0.2, 0])
    assert second["energies_ev"] == pytest.approx([0, -0.1, -0.6])
    for status in ("cancelled", "nonconverged", "not_converged", "pending", "running", "unknown",
                   "  CANCELED ", "timeOut", "not converged", "partial", "failed", None, False, "", ["ok"]):
        changed = deepcopy(data)
        changed["states"][1].update(status=status, converged=True)
        blocked = invoke(FREE, changed)
        assert blocked["status"] == "blocked"
        assert blocked["blockers"] == ["periodic_source_not_verified:H*"]
        assert "rows" not in blocked and "che_profile" not in blocked
        replay = deepcopy(verified)
        replay["rows"][1].update(status=status)
        with pytest.raises(ValueError, match="periodic_source_not_verified"):
            che_profile(replay, data["che_profile"])
    assert invoke(FREE, data) == verified
    for change in ({"identity": "changed"}, {"element_balance": "failed"}, {"status": "cancelled"}):
        replay = deepcopy(verified)
        replay["state_checks"]["H*"].update(change)
        with pytest.raises(ValueError, match=r":H\*"):
            che_profile(replay, data["che_profile"])
    replay = deepcopy(verified)
    replay["rows"][1]["delta_g_ev"] = 0.7
    with pytest.raises(ValueError, match="free_energy_evidence_mismatch"):
        che_profile(replay, data["che_profile"])
    for key, value in (("unit", "hartree"), ("temperature_k", 800), ("method_profile", "other")):
        replay = deepcopy(verified)
        replay["rows"][1][key] = value
        with pytest.raises(ValueError, match="free_energy_comparability_or_unit_mismatch"):
            che_profile(replay, data["che_profile"])


def test_assessment_conflicts_even_when_outer_status_succeeds(invoke):
    data = _research("che-profile")
    for flags, issue in (
        ({"scientific_assessment": {"status": "unknown"}}, "periodic_source_not_verified"),
        ({"source_status": "failed"}, "periodic_source_not_verified"),
        ({"parsed": {"scientific_gate_status": "BLOCK"}}, "periodic_source_not_verified"),
        ({"parsed": {"gate_status": "pending"}}, "periodic_source_not_verified"),
        ({"gate": {"status": "blocked"}}, "periodic_source_not_verified"),
        ({"electronic": {"last_cycle_converged": False}}, "electronic_not_converged"),
        ({"electronic": {"last_cycle_converged": True, "all_cycles_converged": False}}, "electronic_not_converged"),
        ({"numerical_convergence": {"electronic": True, "scf_converged": False}}, "electronic_not_converged"),
        ({"numerical_convergence": {"electronic": True, "blockers": ["SCF"]}}, "source_blocked"),
        ({"summary": {"source_unchanged": False}}, "incomplete_static_output"),
        ({"electronic": {"source": {"truncated": True}}}, "incomplete_static_output"),
        ({"source": {"status": "cancelled"}}, "periodic_source_not_verified"),
        ({"result_readable": False}, "incomplete_static_output"),
        ({"stage": "relax", "scientific_assessment": {"numerical_convergence": {
            "electronic": True, "ionic": None}}}, "source_not_converged"),
    ):
        bad = deepcopy(data)
        bad["states"][1].update(status="accepted", **flags)
        result = invoke(FREE, bad)
        assert result["status"] == "blocked" and issue in str(result["blockers"]), flags
    # An independent follow-up/job snapshot, a prior failure and the absence of
    # a publication claim don't contradict the signed static observation.
    good = data["states"][1]
    good.update(status="accepted", stage="static", numerical_convergence={"electronic": True, "ionic": None},
                scientific_qualification_passed=False, summary={"completed": True, "error_markers": []},
                source="earlier observation", history=[{"status": "failed"}],
                scheduler_state="RUNNING", followup={"status": "cancelled"})
    assert energy_evidence_issue(good) is None
    assert invoke(FREE, data)["rows"][1]["delta_g_ev"] == pytest.approx(0.2)


def test_only_affected_paths_and_candidate_results_are_withheld(invoke):
    data = peroxide()
    ref = invoke(FREE, data)
    bad = deepcopy(data)
    conflict = {"status": "computed", "scientific_assessment": {"summary": {"completed": False}}}
    bad["states"][1].update(conflict)
    partial = invoke(FREE, bad)
    assert partial["status"] == "partial"
    assert partial["unavailable_states"] == {"OOH*": "incomplete_static_output"}
    altered = deepcopy(ref)
    altered["rows"][1].update(conflict)
    saved = deepcopy(altered)
    for result in (partial["che_profile"], che_profile(altered, data["che_profile"])):
        assert "OOH*" not in result["state_order"]
        target, _, independent = result["series"][0]["pathways"]
        assert target["status"] == "unresolved" and target["limiting_potential_v"] is None
        assert "net_delta_g_ev" not in target
        assert independent["limiting_potential_v"] == pytest.approx(0.7)
    assert altered == saved
    assert invoke(FREE, data) == ref
    config = _research("site-comparison")
    baseline = invoke(FREE, config)
    assert baseline["site_comparison"]["rows"][1]["aggregation_ev"] == pytest.approx(-0.3)
    baseline["rows"][1]["status"] = "running"
    with pytest.raises(ValueError, match="periodic_source_not_verified"):
        site_comparison(baseline, config["site_comparison"])


def test_static_component_replay_and_isolated_batch(invoke):
    args = components()
    baseline = invoke(FREE, args)
    assert baseline["rows"][0]["delta_g_ev"] == pytest.approx(-0.01)
    failed = deepcopy(baseline)
    for row in (args["states"][0], failed["rows"][0]):
        point = row["static_sources"]["references"]["H2"]
        point["scientific_assessment"] = {"status": "accepted", "electronic": {"scf_converged": False}}
    assert invoke(FREE, args)["status"] == "blocked"
    items = []
    for name, source in (("missing", failed), ("good", baseline)):
        items.extend([item(name, source), item(name + "-rates", surface(source), "microkinetics", [name])])
    items.append(item("direct", surface(failed), "microkinetics"))
    out = invoke(TOOL, {"task": {"task_family": "bridge_batch", "items": items,
                               "detail_ids": [i["task_id"] for i in items]}})
    assert out["status"] == "partial"
    details = out["details"]
    for task in ("direct", "missing"):
        assert details[task]["status"] == "BLOCK"
        assert "electronic_not_converged" in str(details[task]["caveats"])
        assert not details[task]["required_followups"]
    assert "dependency_failed" in str(details["missing-rates"]["caveats"])
    check_prediction(details["good-rates"]["required_followups"][0], baseline)


def test_changed_endpoint_keeps_raw_observation_but_not_named_energy(invoke, run):
    args = components()
    receipt = invoke(FREE, args)
    point = args["states"][0]["static_sources"]["adsorbed"]
    point["original_species_metric_eligible"] = False
    raw = invoke(TOOL, {"task": item("observation", point)})
    assert raw["status"] == "ok"
    assert raw["required_followups"][0]["energy_ev"] == point["energy_ev"]
    assert invoke(FREE, args)["status"] == "blocked"
    for path in ((), ("static_sources", "adsorbed")):
        bad = deepcopy(receipt)
        row = bad["rows"][0]
        for key in path:
            row = row[key]
        row["scientific_assessment"] = {"status": "accepted", "retain_original_label": False}
        run(surface(bad), "target_species_changed_or_unverified")
    check_prediction(run(surface(receipt)), receipt)


def test_static_replay_compares_only_the_selected_energy_definition(invoke):
    original = skill_example("chem-reaction-kinetics", TOOL, case="kinetic-parent-energy")
    original["task"]["handoff"]["total_energy_ev"] = -0.02
    for change in ({"artifact_sha256": " "}, {"applied_corrections": ["ZPE"]},
                   {"energy_sigma0_ev": False}, {"electronic": {"energy_sigma0_ev": -0.02}},
                   {"summary": {"energy_sigma0_ev": -0.02}}):
        bad = deepcopy(original)
        bad["task"]["handoff"].update(change)
        reply = invoke(TOOL, bad)
        assert reply["status"] == "BLOCK" and not reply["required_followups"]
    raw = invoke(TOOL, original)["required_followups"][0]
    assert raw["energy_sigma0_ev"] == 0 and raw["scientific_qualification_passed"] is False

    args = components()
    point = args["states"][0]["static_sources"]["adsorbed"]
    point["scientific_assessment"] = {"status": "accepted", "electronic": {"energy_sigma0_ev": 1}}
    assert invoke(FREE, args)["status"] == "ok"
    point["source"] = {"energy_kind": "total_energy", "energy_unit": "Ha", "energy_ev": -4}
    assert invoke(FREE, args)["status"] == "blocked"
    del point["source"]
    sources = args["states"][0]["static_sources"]
    for row in (point, sources["support"], sources["references"]["H2"]):
        row["energy_kind"] = "e_0_energy"
    assert invoke(FREE, args)["status"] == "blocked"
    point["scientific_assessment"]["electronic"]["energy_sigma0_ev"] = point["energy_ev"]
    assert invoke(FREE, args)["rows"][0]["delta_g_ev"] == pytest.approx(-0.01)


def test_md_static_reference_and_endpoint_conflicts(multi, invoke, run):
    task = item("md", request(multi), "md_interface")
    plan = invoke(TOOL, {"task": task})["required_followups"][0]["vasp"]
    binding = linked(multi, plan)
    clean = run(binding)
    invalid = deepcopy(binding)
    invalid["periodic_state"]["reference_static_ev"] = True
    run(invalid, "periodic_reference_requires_uncorrected_electronic_energy")
    invalid = deepcopy(binding)
    invalid["periodic_state"]["state"]["trajectory"] = dict(
        identity="graph_preserved", retain_original_label=True, initial=dict(bonds=[]),
        final=dict(status="cancelled", bonds=[]),
    )
    run(invalid, "target_connectivity_unverified:C*")
    assert run(binding) == clean


def test_closed_isomerization_rechecks_ts_and_reuses_repaired_receipt(invoke, run):
    request = example("fast-isomerization")
    result = invoke(FREE, skill_example("chem-reaction-kinetics", FREE, case="fast-isomerization-free-energies"))
    request["free_energy"] = result
    clean = run(request)
    for flags, expected in (({"status": "running"}, "periodic_source_not_verified"),
                            ({"parsed": {"status": "failed"}}, "periodic_source_not_verified"),
                            ({"scientific_assessment": {"electronic": {"last_cycle_converged": False}}},
                             "electronic_not_converged")):
        changed = deepcopy(request)
        changed["free_energy"]["rows"][-1].update(flags)
        run(changed, expected)
    edited = deepcopy(request)
    edited["free_energy"]["state_checks"]["TS"]["status"] = "cancelled"
    run(edited, "unqualified_stationary_point:TS")
    assert run(request) == clean


def test_neb_status_is_checked_in_review_and_both_directions(invoke, run):
    good = receipt()
    for field, error in (
        ("gate", {"verified": False}),
        ("harmonic_barriers.forward", {"status": "cancelled"}),
        ("harmonic_barriers.reverse", {"scf_converged": False}),
        ("harmonic_barriers.states.transition", {"parsed": {"status": "failed"}}),
        ("endpoint_comparison", {"summary": {"completed": False}}),
        ("endpoint_comparison", {"tst": dict(status="review", scope="unimolecular_harmonic",
          transmission_coefficient=1, forward_s_inv=1, reverse_s_inv=1, forward_log_s_inv=0, reverse_log_s_inv=0)}),
    ):
        report = deepcopy(good)
        parent = report
        for key in field.split("."):
            parent = parent[key]
        parent.update(error)
        observation = item("check", dict(system_ref="test", neb_qualification=report))
        requests = [observation]
        for reverse in (False, True):
            doc = network(report)
            if reverse:
                step = doc["steps"][-1]
                step["neb"]["direction"] = "reverse"
                step["reactants"], step["products"] = step["products"], step["reactants"]
            requests.append(item("rates", doc, "microkinetics"))
        for req in requests:
            reply = invoke(TOOL, {"task": req})
            assert reply["status"] == "BLOCK" and not reply["required_followups"], field
    rates = run(network(good))["rates"][-1]
    assert rates["forward_barrier_ev"] == pytest.approx(0.83)
    assert rates["reverse_barrier_ev"] == pytest.approx(0.63)


def test_neb_downhill_segments_require_consistent_review_and_rate_status(invoke, run):
    report = receipt()
    h = report["harmonic_barriers"]
    h["direction"] = dict(
        status="review", downhill_relaxations_verified=True,
        downhill={side: dict(status="review", segments=[dict(outcar_sha256=c * 64)])
                  for side, c in (("forward", "a"), ("reverse", "b"))},
    )
    tst = dict(status="review", scope="unimolecular_harmonic", transmission_coefficient=1,
               mode_direction_verified=True, direction=h["direction"])
    kt = Boltzmann * h["temperature_k"]
    for side in ("forward", "reverse"):
        log = math.log(kt / Planck) - h[side]["harmonic_free_energy_barrier_ev"] * elementary_charge / kt
        tst[side + "_log_s_inv"] = log
        tst[side + "_s_inv"] = math.exp(log)
    report["endpoint_comparison"]["tst"] = tst
    task = item("check", dict(system_ref="test", neb_qualification=report))
    segment = h["direction"]["downhill"]["reverse"]["segments"][0]
    segment["status"] = "failed"
    assert invoke(TOOL, {"task": task})["status"] == "BLOCK"
    run(network(report), "periodic_source_not_verified")
    segment["status"] = "completed"
    assert invoke(TOOL, {"task": task})["status"] == "ok"
    assert run(network(report))["rates"][-1]["neb_evidence"]["downhill_relaxations_verified"]


def test_unusable_auxiliary_temperature_does_not_poison_reference(run):
    report = receipt()
    h = report["harmonic_barriers"]
    for state in h["states"].values():
        g = state["frequency_correction_ev"]
        state["temperature_rows"] = [
            dict(temperature_k=t, vibrational_entropy_ev_per_k=0, vibrational_internal_energy_ev=g,
                 frequency_correction_ev=g, zero_point_energy_ev=0.01) for t in (300, 350)
        ]

    def terms(value):
        return dict(delta_vibrational_internal_energy_ev=0.03, delta_entropy_ev_per_k=0,
                    harmonic_free_energy_barrier_ev=value)

    h["temperature_rows"] = [dict(temperature_k=t, forward=terms(0.83), reverse=terms(0.63),
                                  reaction_harmonic_free_energy_ev=0.2) for t in (300, 350)]

    def grid():
        return run(network(report))["rates"][-1]["neb_evidence"]["thermal_grid"]["network_tst"]["rows"]

    reference = grid()
    for t, row in zip((300, 350), reference, strict=True):
        kt = t * Boltzmann
        for direction, barrier in (("forward", 0.83), ("reverse", 0.63)):
            expected = kt / Planck * math.exp(-barrier * elementary_charge / kt)
            assert row[direction + "_s_inv"] == pytest.approx(expected, rel=1e-10)
    for records in (h["states"]["transition"]["temperature_rows"], h["temperature_rows"]):
        records[1]["status"] = "failed"
        valid, missing = grid()
        assert valid == reference[0] and missing["status"] == "unresolved"
        assert missing["forward_s_inv"] is missing["reverse_s_inv"] is None
        del records[1]["status"]
        records[0]["status"] = "pending"
        run(network(report), "neb_temperature_source_invalid")
        del records[0]["status"]
    assert grid() == reference


def test_molecular_cases_check_only_consumed_evidence(run):
    base = model()
    before = run(base)
    for field, idx in (("conformers", 0), ("ensembles", "A"), ("reactions", 0)):
        bad = deepcopy(base)
        bad["molecular"][field][idx]["scf_converged"] = False
        run(bad, "electronic_not_converged")
    for path in ((), ("records", "product"), ("records", "reactant", "segment")):
        bad = deepcopy(base)
        source = bad["molecular"]["conformers"][-1]["irc"]
        for key in path:
            source = source[key]
        source["blockers"] = ["failed SCF"]
        run(bad, "molecular_analysis_blocked")
    replay = deepcopy(base)
    endpoint = replay["molecular"]["conformers"][-1]["irc"]["records"]["reactant"]
    endpoint["electronic"] = -10.0
    assert run(replay) == before
    endpoint["electronic"] = -10.01
    run(replay, "irc_endpoint_mismatch")
    endpoint.update(electronic=-10.0, energy_evidence={"scf_converged": False})
    run(replay, "electronic_not_converged")
    batch = case()
    raw = batch["molecular"]
    raw.update(status="partial")
    raw["runs"].append(dict(id="other", status="failed"))
    raw["runs"][0]["closures"][0]["status"] = "closed"
    assert run(batch)["rates"] == before["rates"]
    raw["status"] = "cancelled"
    run(batch, "molecular_analysis_blocked")
    assert run(base) == before


def test_thermal_closure_does_not_rescue_a_cancelled_entropy_or_gibbs_source(run):
    data = case()
    data["enthalpy_evidence"] = {}
    data["gibbs_entropy_evidence"] = {}
    factor = physical_constants["Hartree energy"][0] * Avogadro / 1000
    for row in data["molecular"]["runs"][0]["conformers"]:
        sha = row["sha256"]
        meta = dict(temperature_k=300, reference_state="1atm", source_sha256=sha, evidence_ref="controlled")
        g = row["g_hartree"] * factor
        data["enthalpy_evidence"][sha] = {
            "0": dict(meta, kind="standard_enthalpy", value=g + 3, unit="kJ/mol")
        }
        data["gibbs_entropy_evidence"][sha] = {"0": dict(
            gibbs=dict(meta, kind="standard_gibbs", value=g, unit="kJ/mol"),
            entropy=dict(meta, kind="standard_entropy", value=10, unit="J/mol/K"),
        )}
    reference = run(data)
    assert reference["standard_entropies_j_mol_k"]["A"] == pytest.approx(10)
    for field in ("gibbs", "entropy"):
        broken = deepcopy(data)
        broken["gibbs_entropy_evidence"]["2" * 64]["0"][field]["status"] = "cancelled"
        run(broken, f"gibbs_entropy_source_invalid:{field}")
    assert run(data) == reference


def test_thermal_table_checks_parsed_source_before_subtraction(invoke):
    name = "reaction_profile_energy_table"
    args = skill_example("chem-reaction-kinetics", name, case="matched-thermal-table")
    assert invoke("chem_compute_list_tools", {"server": args["server"], "tool": name, "detail": "full"})[
        "tools"][0]["inputSchema"]["properties"]["nodes"]
    for change in (dict(status="cancelled"), dict(parsed={"status": "unknown"}),
                   dict(numerical_convergence={"electronic": False}), dict(status="error")):
        bad = deepcopy(args)
        bad["arguments"]["nodes"][1].update(change)
        result = invoke("chem_compute_call_tool", bad)["result"]
        assert result["status"] == "BLOCK" and not result["table"]
    result = invoke("chem_compute_call_tool", args)["result"]
    assert result["table"][1]["relative_kj_mol"] == pytest.approx(26.2549962)


def test_selected_gaussian_layer_is_required_for_both_inventory_and_energy(invoke):
    route = "reaction_profile_energy_table"
    server = skill_example("chem-reaction-kinetics", route, case="matched-thermal-table")["server"]

    def call(tool, node, **extra):
        return invoke("chem_compute_call_tool", dict(
            server=server, tool=tool, arguments=dict(nodes=[node], **extra),
        ))["result"]

    for key, layer in (
        ("family_evidence", dict(oniom_layers_complete=True, oniom_extrapolated_energy_hartree=-2.1)),
        ("family_evidence", dict(counterpoise_corrected_energy_hartree=-2.1, bsse_energy_hartree=0.01)),
        ("printed_electronic", dict(correlated_total_hartree={"MP2": -2.1})),
    ):
        node = dict(label="A", scientific_gate_status="PASS", level="MP2",
                    parsed={"last_scf_energy_hartree": -1, key: layer})
        layer["status"] = "cancelled"
        missing = call("reaction_profile_missing_nodes", node, required_labels=["A"])
        assert missing["status"] == "BLOCK" and missing["missing"] == ["A"]
        for name in (route, "reaction_profile_from_gaussian_gates"):
            result = call(name, node)
            assert result["status"] == "BLOCK" and result["table"] == []
        layer["status"] = "ok"
        assert call("reaction_profile_missing_nodes", node, required_labels=["A"])["status"] == "PASS"
        assert call(route, node)["table"][0]["energy_hartree"] == -2.1
    # A separate printed correlation analysis does not supply explicit thermal G.
    layer["status"] = "cancelled"
    node.update(energy_kind="G", energy_hartree=-0.9, temperature_k=300)
    assert call(route, node)["table"][0]["energy_hartree"] == -0.9


def test_same_energy_distinct_oh_endpoints_remain_observations(tmp_path):
    from itertools import count

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from packages.chem_compute_vasp.tests.test_endpoint_identity import _prepare, _profile, _rows

    cases = dict(intact=_rows(), desorbed=_rows(z=7), dissociation=_rows(hydrogen=(0, 0, 6)),
                 hydrogen_transfer=_rows(hydrogen=(4, 0, 1)), not_evaluated=_rows())
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "cache"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = count(3)
        items = []
        for name, rows in cases.items():
            folder = tmp_path / name
            folder.mkdir()
            _prepare(folder, rows)
            spec = _profile()
            if name == "not_evaluated":
                del spec["surface_contact"]
            assessment = call_mcp_tool(server, "chem_compute_call_tool", dict(
                server="vasp", tool="vasp_acceptance_by_family",
                arguments=dict(workdir=str(folder), task_family="adsorption", scientific_spec=spec),
            ), next(ids))["result"]["scientific_assessment"]
            items.append(item(name, assessment))
        broken = deepcopy(items[1]["handoff"])
        broken["numerical_convergence"]["electronic"] = False
        items.append(item("failed", broken))
        result = call_mcp_tool(server, TOOL, dict(task=dict(
            task_family="bridge_batch", items=items, detail_ids=[row["task_id"] for row in items],
        )), next(ids))
    assert result["status"] == "partial" and result["details"]["failed"]["status"] == "BLOCK"
    for name in cases:
        obs, = result["details"][name]["required_followups"]
        assert obs["endpoint_identity"]["classification"] == name
        assert obs["source_original_species_metric_eligible"] is (name == "intact")
        assert obs["energy_sigma0_ev"] == -10.5 and obs["active_max_force_ev_per_ang"] == 0.04
        assert not obs["original_species_metric_eligible"] and not obs["complete_free_energy_available"]
        assert "delta_g_ev" not in obs and "artifact_sha256" not in obs
