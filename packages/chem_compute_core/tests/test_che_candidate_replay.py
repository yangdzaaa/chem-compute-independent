"""Source MCP mixed-candidate replay, with signed adsorption references and two products."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, Planck, elementary_charge


@pytest.fixture(scope="module")
def interface(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("candidate"))
    p = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": root,
    })
    try:
        initialize_mcp(p)
        numbers = count(1)

        def call(name, args):
            return call_mcp_tool(p, name, args, next(numbers))

        tool = "chem_compute_campaign_plan_followups"
        free = "chem_compute_project_free_energy"
        assert call("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        for name in (tool, free):
            schema = call("chem_compute_list_tools", {
                "server": "compute", "tool": name, "detail": "full",
            })["tools"][0]["inputSchema"]
            assert schema["required"]
        spec = call(tool, {"task": {"task_family": "microkinetics", "schema": "condition_sweep"}})
        assert "che" in spec["schema"]["properties"]
        assert "periodic_state" in spec["schema"]["description"]

        def batch(items):
            return call(tool, {"task": {
                "task_family": "bridge_batch", "items": items,
                "detail_ids": [entry["task_id"] for entry in items],
            }})

        yield batch, lambda data: call(free, data)
    finally:
        p.terminate()
        p.wait(timeout=10)


def components(reference=None):
    args = skill_example(
        "chem-electrocatalysis", "chem_compute_project_free_energy", case="adsorption-backfill",
    )
    if reference is None:
        return args
    state = args["states"][0]
    sources = state["static_sources"]
    method = reference["method_profile"]
    args["method_profile"] = state["method_profile"] = method
    for key in ("adsorbed", "support"):
        sources[key].update(method_profile=method, energy_reference=reference["energy_reference"])
    sources["references"]["H2"] = reference
    state["delta_static_ev"] = math.fsum((
        sources["adsorbed"]["energy_ev"], -sources["support"]["energy_ev"], -0.5 * reference["energy_ev"],
    ))
    state["evidence"][2] = reference["artifact_sha256"]
    if "frame_id" in reference:
        state["evidence"].append(reference["frame_id"])
    return args


def network(receipt):
    doc = skill_example(
        "chem-reaction-kinetics", "chem_compute_campaign_plan_followups", case="adsorption-che-grid",
    )["task"]["handoff"]
    for row in [*doc["species"].values(), *doc["steps"]]:
        row["method_profile"] = receipt["method_profile"]
    doc["periodic_state"]["free_energy"] = receipt
    return doc


def item(name, data, family="periodic_review", parents=()):
    return dict(task_id=name, gate_status="PASS", task_family=family, handoff=data,
                depends_on=list(parents))


def analytical(g, voltage, ph):
    """Steady root of kads*(1-x) - (kdes+khey)*x - 2*khyd*x**2."""
    kt = Boltzmann * 300 / elementary_charge
    shift = voltage + kt * math.log(10) * ph

    def rate(barrier):
        return Boltzmann * 300 / Planck * math.exp(-barrier / kt)

    ads = rate(0.65 + shift / 2)
    des = rate(0.65 - g - shift / 2)
    hey, hyd = rate(0.71 + shift / 2), rate(0.68)
    linear = ads + des + hey
    theta = 2 * ads / (linear + math.sqrt(linear**2 + 8 * ads * hyd))
    return theta, hey * theta, hyd * theta**2


def check_prediction(out, receipt):
    assert out["periodic_state"]["free_energy"] == receipt
    assert out["evaluated_conditions"] == 4 and not out["failed_conditions"]
    g = receipt["rows"][0]["delta_g_ev"]
    for row in out["conditions"]:
        x, h2, ethane = analytical(g, row["potential_v"], row["ph"])
        pred = row["prediction"]
        assert pred["steady_window"] == "within_tolerance"
        assert pred["coverage"]["H*"] == pytest.approx(x, abs=1e-9)
        assert math.fsum(pred["coverage"].values()) == pytest.approx(1, abs=1e-10)
        flux = pred["reservoir_production_per_site_s"]
        assert flux["H2"] == pytest.approx(h2, rel=1e-7)
        assert flux["C2H6"] == pytest.approx(ethane, rel=1e-7)
        assert flux["C2H4"] == pytest.approx(-ethane, rel=1e-7)
        assert flux["e"] == pytest.approx(-2 * (h2 + ethane), rel=1e-7)
        assert flux["H+"] == pytest.approx(flux["e"], rel=1e-7)
        review = pred["steady_review"]
        assert review["status"] == "consistent_sampled_endpoints"
        assert review["selectivity"]["H2"] == pytest.approx(h2 / (h2 + ethane), abs=1e-9)
        assert sum(review["selectivity"].values()) == pytest.approx(1)
        assert not review["uniqueness_proven"]


def test_candidates_fail_independently_from_electronic_through_steady_selectivity(interface):
    batch, free = interface
    original = free(components())
    assert original["status"] == "ok"
    cases = {
        "good": {}, "split": {"dissociated": True},
        "nested": {"numerical_convergence": {"electronic": False}},
        "moved": {"original_species_metric_eligible": False},
        "scf": {"electronic_converged": False}, "missing": {"missing_output": True},
    }
    items = []
    for name, change in cases.items():
        rec = deepcopy(original)
        rec["rows"][0].update(change)
        items.extend([item(name, rec), item(name + "-grid", network(rec), "microkinetics", [name])])
    result = batch(items)
    assert result["status"] == "partial"
    details = result["details"]
    for name, reason in (("split", "target_species_changed"), ("scf", "electronic_not_converged"),
                         ("nested", "electronic_not_converged"), ("moved", "target_species_changed_or_unverified"),
                         ("missing", "missing_static_output")):
        assert details[name]["status"] == "BLOCK" and reason in str(details[name]["caveats"])
        assert "dependency_failed" in str(details[name + "-grid"]["caveats"])
    assert details["good-grid"]["status"] == "ok", details["good-grid"]["caveats"]
    good = details["good-grid"]["required_followups"][0]
    check_prediction(good, original)
    independent = batch(items[:2])
    assert independent["details"]["good-grid"]["required_followups"][0] == good


def test_preserve_electronic_and_thermal_observations_when_only_a_barrier_is_missing(interface):
    batch, free = interface
    args = components()
    receipt = free(args)
    reference = args["states"][0]["static_sources"]["references"]["H2"]
    items = [
        item("normal", reference),
        item("split", {"dissociated": True}),
        item("failed", dict(reference, electronic_converged=False)),
        item("withheld", {"missing_output": True}),
        item("mixed", dict(reference, scf_status="failed")),
        item("thermal", receipt, parents=["normal"]),
    ]
    no_barrier = network(receipt)
    del no_barrier["steps"][-1]["forward_barrier_ev"]
    items.append(item("grid", no_barrier, "microkinetics", ["thermal"]))
    items.append(item("bad-ref", receipt, parents=["failed"]))
    result = batch(items)
    details = result["details"]
    assert details["normal"]["status"] == "ok"
    electronic = details["normal"]["required_followups"][0]
    assert electronic["energy_ev"] == -31.72 and electronic["energy_kind"] == "total_energy"
    assert electronic["electronic_converged"] is True
    assert free(components(electronic))["status"] == "ok"
    assert "energy_sigma0_ev" not in electronic
    assert not electronic["scientific_qualification_passed"]
    assert details["thermal"]["status"] == "ok"
    for name in ("split", "failed", "withheld", "mixed", "grid", "bad-ref"):
        assert details[name]["status"] == "BLOCK", name
    assert "forward_barrier_ev" in str(details["grid"]["caveats"])
    del args["states"][0]["delta_frequency_ev"]
    assert free(args)["status"] == "blocked"
    items[-2]["handoff"] = network(receipt)
    restored = batch(items)
    assert restored["details"]["normal"] == details["normal"]
    assert restored["details"]["grid"]["status"] == "ok"


def test_replayed_references_and_species_must_still_identify_one_system(interface):
    batch, free = interface
    args = components()
    raw = free(args)
    items = []
    for key, change in (
        ("scf", {"electronic_converged": False}), ("kind", {"energy_kind": "e_0_energy"}),
        ("scale", {"energy_reference": "other"}), ("method", {"method_profile": "other"}),
        ("units", {"energy_unit": "Ha"}), ("duplicate", {"applied_corrections": ["ZPE"]}),
        ("identity", {"artifact_sha256": "f" * 64}), ("value", {"energy_ev": -30}),
        ("frame", {"frame_id": "foreign"}), ("boolean", {"energy_ev": False}),
    ):
        edited = deepcopy(raw)
        edited["rows"][0]["static_sources"]["references"]["H2"].update(change)
        items.append(item(key, edited))
    for key in ("support", "atom", "stoichiometry", "graph", "missing", "reused", "hash"):
        edited = deepcopy(raw)
        state = edited["rows"][0]
        sources = state["static_sources"]
        if key == "support":
            sources["support"]["system_ref"] = "other"
        elif key == "atom":
            state["net_formula"] = "O"
        elif key == "stoichiometry":
            state["reference_stoichiometry"]["H2"] = 0
        elif key == "graph":
            state["trajectory"]["final"]["bonds"] = [[1, 2]]
        elif key == "missing":
            sources["references"].clear()
        elif key == "reused":
            sources["support"]["artifact_sha256"] = sources["adsorbed"]["artifact_sha256"]
        else:
            sources["support"]["artifact_sha256"] = "invalid"
        items.append(item(key, edited))
    for key in ("collision", "different", "override", "wrong_name", "modes"):
        net = network(deepcopy(raw))
        binding = net["periodic_state"]
        if key == "collision":
            net["species"]["H*"]["g_ev"] = 0
        elif key == "different":
            binding["system_ref"] = "other"
        elif key == "override":
            binding["reference_static_ev"] = -1
        elif key == "wrong_name":
            binding["species"] = "*"
        else:
            binding["free_energy"]["rows"][0]["imaginary_modes"] = False
        items.append(item(key, net, "microkinetics"))
    items.append(item("original", raw))
    result = batch(items)
    assert result["details"]["original"]["status"] == "ok"
    assert result["failed"] == len(items) - 1
    for case in items[:-1]:
        row = result["details"][case["task_id"]]
        assert row["status"] == "BLOCK" and not row["required_followups"]
        assert row["caveats"]


def test_conflicting_nested_scf_or_geometry_never_qualifies_a_static_observation(interface):
    batch, _ = interface
    summary = dict(completed=True, truncated=False, error_markers=[], source_sha256="a" * 64,
                   energy_sigma0_ev=-2)
    assessment = dict(stage="static", status="accepted", scientific_qualification_passed=True,
                      summary=summary, electronic=dict(last_cycle_converged=True, energy_sigma0_ev=-2))
    reviewed = dict(status="accepted", task_family="static", scientific_assessment=assessment)
    items = [item("complete", reviewed)]
    for name, field, change in (
        ("outer", None, {"dissociated": True}),
        ("scf", "summary", {"last_cycle_converged": False}),
        ("missing", "summary", {"output_present": False}),
        ("conflict", "electronic", {"scf_status": "failed"}),
        ("blocked", "electronic", {"blockers": ["SCF"]}),
    ):
        data = deepcopy(reviewed)
        target = data["scientific_assessment"]
        (target[field] if field else target).update(change)
        items.append(item(name, data))
    result = batch(items)
    assert result["details"]["complete"]["status"] == "ok"
    for case in items[1:]:
        assert result["details"][case["task_id"]]["status"] == "BLOCK"


def test_partial_receipt_or_second_energy_grid_cannot_replace_bound_evidence(interface):
    batch, free = interface
    receipt = free(components())
    missing_source = deepcopy(receipt)
    missing_source["rows"][0]["static_sources"]["support"] = None
    flagged = deepcopy(receipt)
    flagged["rows"][0]["blockers"] = ["imaginary modes unresolved"]
    items = [item("damaged", missing_source), item("flagged", flagged)]
    for name in ("binding", "receipt", "temperature", "response"):
        handoff = network(receipt)
        if name == "binding":
            handoff["periodic_state"] = []
        if name == "receipt":
            handoff["periodic_state"]["free_energy"] = None
        if name == "temperature":
            handoff["condition_sweep"]["temperatures"] = [{"temperature_k": 325}]
        if name == "response":
            handoff["potential_response"] = {}
        items.append(item(name, handoff, "microkinetics"))
    result = batch(items)
    for name, reason in {
        "damaged": "periodic_record_required", "flagged": "source_blocked",
        "binding": "periodic_state_binding_required", "receipt": "periodic_free_energy_receipt_required",
        "temperature": "periodic_free_energy_override", "response": "periodic_free_energy_override",
    }.items():
        row = result["details"][name]
        assert row["status"] == "BLOCK" and reason in str(row["caveats"]), row


def two_positions():
    args = components()
    first = args["states"][0]
    second = deepcopy(first)
    second.update(state_id="H_bridge*", delta_static_ev=-0.01)
    second["static_sources"]["adsorbed"].update(
        artifact_sha256="b" * 64, state_id="H_bridge*", energy_ev=-115.87,
    )
    second["evidence"][0] = "b" * 64
    args["states"].append(second)
    args["reference_stoichiometry"]["H_bridge*"] = {"H2": -0.5}
    args["che_profile"] = dict(
        basis="cumulative_from_common_reference", reference_ref="CHE",
        reference=dict(scale="RHE", potential_v=0, ph=7),
        conditions=[dict(scale="RHE", potential_v=0.3, ph=7)],
        counts={key: dict(electrons=1, protons=1) for key in args["reference_stoichiometry"]},
    )
    return args


def two_position_network(receipt):
    net = skill_example(
        "chem-reaction-kinetics", "chem_compute_campaign_plan_followups", case="signed-surface-pair",
    )["task"]["handoff"]
    net["periodic_state"]["free_energy"] = receipt
    return net


def test_multiple_signed_adsorbates_use_baseline_once_and_check_shared_references(interface):
    batch, free = interface
    receipt = free(two_positions())
    assert receipt["che_profile"]["series"][0]["energies_ev"] == pytest.approx([0.29, 0.33])
    net = two_position_network(receipt)
    reply = batch([item("both", net, "microkinetics")])["details"]["both"]
    assert reply["status"] == "ok", reply["caveats"]
    prediction, = reply["required_followups"]
    assert prediction["periodic_state"]["free_energy"] == receipt
    assert prediction["species"]["H*"]["g_ev"] == pytest.approx(-0.01)
    assert prediction["species"]["H_bridge*"]["g_ev"] == pytest.approx(0.03)
    rates = {step["ts"]: step for step in prediction["rates"]}
    assert rates["tsC"]["reaction_ev"] == pytest.approx(0.01)
    assert rates["hop"]["reaction_ev"] == pytest.approx(0.04)
    assert rates["hop"]["reverse_barrier_ev"] == pytest.approx(0.58)
    assert sum(prediction["coverage"].values()) == pytest.approx(1)
    issues = {
        "ph": "periodic_che_reference_mismatch",
        "voltage": "periodic_che_reference_mismatch",
        "temperature": "periodic_che_reference_mismatch",
        "duplicate": "periodic_free_energy_receipt_required",
        "overwrite": "periodic_free_energy_override",
        "foreign": "periodic_species_or_reference_mismatch",
        "reused": "site_static_frame_reused",
        "support": "site_static_source_mismatch",
    }
    jobs = []
    for case in issues:
        data = deepcopy(net)
        binding = data["periodic_state"]
        second = binding["free_energy"]["rows"][1]
        if case == "ph":
            data["che"]["ph_reference"] = 0
        elif case == "voltage":
            data["che"]["potential_reference_v"] = 0
        elif case == "temperature":
            data["che"]["temperature_k"] = 310
        elif case == "duplicate":
            binding["species"].append("H*")
        elif case == "overwrite":
            data["species"]["H_bridge*"] = {"g_ev": 0.33}
        elif case == "foreign":
            data["species"]["H_bridge*"] = dict(prediction["species"]["H_bridge*"], formula="O")
            del data["species"]["H_bridge*"]["g_ev"]
        elif case == "reused":
            sha = receipt["rows"][0]["evidence"][0]
            second["evidence"][0] = second["static_sources"]["adsorbed"]["artifact_sha256"] = sha
        elif case == "support":
            for role in ("adsorbed", "support"):
                second["static_sources"][role]["energy_ev"] += 1
        jobs.append(item(case, data, "microkinetics"))
    jobs.append(item("restored", net, "microkinetics"))
    checked = batch(jobs)["details"]
    for case, reason in issues.items():
        assert checked[case]["status"] == "BLOCK" and reason in str(checked[case]["caveats"]), checked[case]
    assert checked["restored"]["required_followups"] == [prediction]


def test_che_minima_alone_report_all_missing_transition_evidence(interface):
    batch, free = interface
    net = two_position_network(free(two_positions()))
    fields = ("ts", "forward_barrier_ev", "unit", "reference_state", "imaginary_modes", "connectivity_evidence")
    for step in net["steps"]:
        for key in fields:
            del step[key]
    reply = batch([item("minima", net, "microkinetics")])["details"]["minima"]
    assert reply["status"] == "BLOCK" and not reply["required_followups"]
    message = str(reply["caveats"])
    assert all(f"steps.{i}.{key}" in message for i in (0, 1) for key in fields)
    assert "eV relative to reactants" in message and "not reaction free energy" in message


def test_one_verified_table_feeds_two_networks_and_replays_changed_receipt(interface):
    batch, free = interface
    inputs = two_positions()
    receipt = free(inputs)
    source = item("surface", receipt)
    data = two_position_network(receipt)
    del data["periodic_state"]["free_energy"]
    low = item("low", data, "microkinetics", ["surface"])
    low["reference_from_task_id"] = "surface"
    high = dict(deepcopy(low), task_id="high")
    high["handoff"]["che"]["potential_v"] = 0.12

    def predict(parent, low_energy):
        details = batch([high, parent, low])["details"]
        assert details["surface"]["status"] == "ok"
        for key, energy in (("low", low_energy), ("high", low_energy + 0.1)):
            assert details[key]["status"] == "ok", details[key]["caveats"]
            result, = details[key]["required_followups"]
            assert result["periodic_state"]["free_energy"] == parent["handoff"]
            assert result["rates"][0]["reaction_ev"] == pytest.approx(energy)
        return details

    baseline = predict(source, 0.01)
    inputs["states"][0]["delta_frequency_ev"] += 0.01
    updated = item("surface", free(inputs))
    predict(updated, 0.02)
    mixed = deepcopy(low)
    mixed["handoff"]["periodic_state"]["free_energy"] = receipt
    ambiguous = batch([high, mixed, updated])["details"]
    assert ambiguous["high"]["status"] == "ok"
    assert ambiguous["low"]["caveats"] == ["provide_one_periodic_energy_source"]
    wrong = dict(low, system_ref="foreign")
    rejected = batch([source, wrong, high])["details"]
    assert rejected["high"]["status"] == "ok"
    assert rejected["low"]["caveats"] == ["periodic_reference_dependency_system_or_method_mismatch"]
    failed = deepcopy(source)
    failed["handoff"]["rows"][0]["accepted"] = False
    blocked = batch([low, high, failed])["details"]
    assert blocked["surface"]["status"] == "BLOCK"
    for key in ("low", "high"):
        assert "dependency_failed" in str(blocked[key]["caveats"])
        assert not blocked[key]["required_followups"]
    assert predict(source, 0.01) == baseline


def test_desorbed_selected_frame_stays_an_observation_not_an_adsorption_label(interface, tmp_path):
    from test_modeling_offline_handoffs import _example, _router

    batch, free = interface
    initial, final = tmp_path / "POSCAR", tmp_path / "CONTCAR"
    initial.write_text(
        "H on Cu\n1\n12 0 0\n0 12 0\n0 0 24\nCu H\n2 1\nCartesian\n"
        "3 3 4\n6 3 4\n3 3 5.5\n"
    )
    final.write_text(initial.read_text().replace("3 3 5.5", "3 3 9.5"))
    policy = _example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)["adsorption"]
    with _router(tmp_path) as run:
        frame = run("structure_adsorption_preflight", dict(
            structure_path=str(final), adsorbate_indices=[2], slab_indices=[0, 1],
            reference=dict(path=str(initial), target_indices=[0, 1, 2]), adsorption=policy,
        ))
    assert "contact_loss_check_desorption" in frame["endpoint_identity"]["events"], frame["endpoint_identity"]
    assert frame["endpoint_identity"]["retain_original_label"] is False

    args = components()
    point = args["states"][0]["static_sources"]["adsorbed"]
    point["attempts"] = [frame]
    point["source"] = {"selected_frame": dict(
        original_species_metric_eligible=True,
        endpoint_identity=dict(classification="intact", retain_original_label=True,
                               original_species_status="declared_checks_passed",
                               changes=[], evidence_gaps=[], geometry_blockers=[]),
    )}
    clean = free(args)
    assert clean["status"] == "ok"
    point["source"] = {"selected_frame": frame}
    changed = free(args)
    raw = batch([item("raw", point)])["details"]["raw"]["required_followups"][0]
    assert changed["status"] == "blocked" and not changed.get("rows")
    assert raw["energy_ev"] == point["energy_ev"]
    assert raw["original_species_metric_eligible"] is False
    args["states"][0]["static_sources"]["adsorbed"] = raw
    assert free(args)["status"] == "blocked"
    replay = deepcopy(clean)
    replay["rows"][0]["static_sources"]["adsorbed"]["source"] = point["source"]
    details = batch([item("lost", network(replay), "microkinetics"),
                     item("good", network(clean), "microkinetics")])["details"]
    assert details["lost"]["status"] == "BLOCK"
    check_prediction(details["good"]["required_followups"][0], clean)
