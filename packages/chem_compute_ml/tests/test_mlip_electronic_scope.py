"""Independently constructed force panels and local catalog fixtures."""

import pytest
from chem_compute_ml.dft_validation import validate_predictions
from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement as compare
from chem_compute_ml.mlip_model_selection import mlip_select_model_weight as select
from packages.chem_compute_ml.tests.test_aligned_frames import batch
from packages.chem_compute_ml.tests.test_local_models import local_models as local_models
from packages.chem_compute_ml.tests.test_mlip_reference import inputs


def test_element_coverage_and_state_control_are_separate(local_models):
    base = dict(execution_site="local", weight_ref="mace/mh-1")
    assert select(base)["status"] == "ok"
    for state in (dict(charge=1), dict(multiplicity=2), dict(elements=["Si"])):
        assert select(dict(base, **state))["status"] == "blocked"
    query = dict(base, system_kind="material", elements=["Si", "O"], purpose="surface")
    result = select(query)
    cap = result["state_capabilities"]
    assert cap["element_coverage"] == "supported"
    assert cap["magnetic_state_control"] == cap["open_shell_multiplicity"] == "unsupported"
    assert cap["nonzero_charge"] == "unsupported"
    assert cap["accuracy"] == "unverified" and cap["decision_weight"] is None
    assert cap["weights_sha256"] == result["recipe"]["weights_sha256"]
    for state in (
        dict(charge=1), dict(multiplicity=3), dict(magnetic_state="ferromagnetic"),
        dict(special_electronic_state="excited"), dict(elements=["He"]), dict(elements=["X"]),
    ):
        assert select(dict(query, **state))["status"] == "blocked"
    assert select(dict(query, charge=0))["status"] == "ok"


def test_molecular_open_shell_requires_explicit_adapter(local_models, monkeypatch):
    from chem_compute_ml import local_catalog

    query = dict(execution_site="local", system_kind="molecule", elements=["O", "H"],
                 charge=0, multiplicity=2)
    result = select(query)
    assert result["weight_ref"] == "aimnet2-nse-0"
    assert result["state_capabilities"]["open_shell_multiplicity"] == "unverified"
    catalog = local_catalog.read_catalog()
    catalog["models"][result["weight_ref"]]["metadata"]["family_name"] = "aimnet2-nse"
    monkeypatch.setattr(local_catalog, "read_catalog", lambda: catalog)
    assert select(query)["state_capabilities"]["open_shell_multiplicity"] == "supported"
    assert select(dict(query, weight_ref="aimnet2-0"))["status"] == "blocked"


def test_local_preview_reports_scope_per_weight_without_inference(local_models):
    from ase import Atoms
    from ase.io import write
    from chem_compute_ml.mlip_runtime import mlip_relax_short, mlip_score_structure

    structure = local_models / "unit.traj"
    write(structure, Atoms("Si", cell=[4, 4, 4], pbc=True))
    args = dict(execution_site="local", structure=str(structure), dry_run=True)
    refs = ["mace/mh-1", "chgnet-r2scan"]
    panel = mlip_score_structure(dict(args, weight_refs=refs))
    assert [r["state_capabilities"]["weight_ref"] for r in panel["models"]] == refs
    for tool in (mlip_score_structure, mlip_relax_short):
        options = {"output": str(local_models / "result.traj")} if tool is mlip_relax_short else {}
        receipt = tool(dict(args, weight_ref=refs[0], **options))
        assert receipt["status"] == "preview" and not receipt["process_started"]
        assert receipt["state_capabilities"] == panel["models"][0]["state_capabilities"]


@pytest.mark.parametrize("key, left, right", [
    ("charge", 1, 0), ("magnetic_state", "fm", "afm"), ("multiplicity", 3, 1),
    ("external_field", [1, 0, 0], [0, 0, 0]), ("special_electronic_state", "a", "b"),
])
def test_declared_conditions_survive_legacy_and_aligned_paths(key, left, right):
    args = inputs()
    check = compare(args)["comparisons"][0]["dft_check"]
    assert check["status"] == "compared" and not check["decision_state_verified"]
    for row in args["result_rows"]:
        row[key] = left
    for row in args["dft_rows"]:
        row[key] = right
    check = compare(args)["comparisons"][0]["dft_check"]
    assert check == dict(status="not_evaluated", reason="mismatched_" + key)
    frames = batch()
    pair = frames["aligned_frames"][0]
    pair["ml"][key], pair["dft"][key] = left, right
    reports = compare(frames)["aligned"]["frames"]
    assert reports[0]["reason"] == "mismatched_" + key and reports[1]["status"] == "aligned"


@pytest.mark.parametrize("unsupported", [
    dict(supported_elements=["Si"]),
    dict(applicability=dict(element_coverage="unsupported")),
    dict(state_capabilities=dict(element_coverage="unsupported")),
])
def test_out_of_domain_predictions_never_enter_mapped_ranking(unsupported):
    args = batch()
    bad = args["aligned_frames"][0]
    bad["ml"].update(unsupported)
    result = compare(args)
    assert not result["comparisons"]
    assert result["aligned"]["frames"][0]["reason"] == "unsupported_elements"
    assert result["aligned"]["frames"][1]["status"] == "aligned"
    assert validate_predictions(dict(frames=[bad]))["frames"][0]["reason"] == "unsupported_elements"


def test_unknown_spin_cannot_mask_a_charge_conflict():
    args = batch()
    row = args["aligned_frames"][0]
    row["ml"]["applicability"] = dict(explicit_spin_control="unsupported")
    assert compare(args)["aligned"]["frames"][0]["status"] == "geometry_only"
    row["ml"]["charge"] = 1
    assert compare(args)["aligned"]["frames"][0]["reason"] == "mismatched_charge"
    row["ml"]["charge"] = 0.0
    row["ml"].pop("applicability")
    row["ml"]["magnetic_state"] = row["dft"]["magnetic_state"] = {"moments": [False]}
    assert compare(args)["aligned"]["frames"][0]["status"] == "geometry_only"


@pytest.mark.parametrize("field,value", [
    ("positions_angstrom", [[1, 0, 0]]), ("pbc", [True, False, True]),
    ("cell_angstrom", [[1, 0, 0], [0, 1, 0], [0, 0, 2]]),
])
def test_explicit_geometry_overrides_copied_digest(field, value):
    args = inputs()
    for row in args["result_rows"] + args["dft_rows"]:
        row["geometry"] = dict(species=["Si"], positions_angstrom=[[0, 0, 0]],
                               pbc=[True] * 3, cell_angstrom=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    args["result_rows"][0]["geometry"][field] = value
    result = compare(args)
    assert result["status"] == "partial"
    assert result["comparisons"][0]["dft_check"]["status"] == "not_evaluated"
    assert result["issues"][0]["detail"] == "ordered_geometry_mismatch:" + field


def test_normal_direction_uses_same_orientation_and_strict_floor():
    args = dict(inputs(), force_floor_eV_A=0.01, height_tolerance_A=0.2)
    for row in args["result_rows"]:
        row.update(height_A=1.8, site="a", bonds=[], endpoint=True, dissociated=False,
                   forces_ev_per_angstrom=[[0, 0, 0.01]],
                   adsorption=dict(normal=[0, 0, 1], policy=dict(adsorbate_indices=[0])))
    near = compare(args)["physical_agreement"][0]
    assert near["direction"][0]["comparable"] == 0
    assert near["direction"][0]["mean_cosine"] is None
    assert near["agreement"]["net_normal_sign"] is None
    assert near["advice"] == "retain_alternatives_for_dft"
    a, b = args["result_rows"][:2]
    a["forces_ev_per_angstrom"][0][2] = 1
    b["forces_ev_per_angstrom"][0][2] = -1
    b["adsorption"]["normal"][2] = 3
    opposite = compare(args)["physical_agreement"][0]
    assert opposite["agreement"]["net_normal_sign"] is False
    assert opposite["direction"][0]["opposing_atoms"] == 1
    b["forces_ev_per_angstrom"][0][2] = 1
    b["adsorption"]["normal"][2] = -1
    mismatch = compare(args)["physical_agreement"][0]
    assert "net_normal_eV_A" not in mismatch
    assert mismatch["advice"] == "retain_alternatives_for_dft"


def test_mapped_reference_cannot_reverse_a_reported_normal():
    args = batch()
    row = args["aligned_frames"][0]
    row["ml"]["adsorption"] = dict(normal=[0, 0, -1])
    assert compare(args)["aligned"]["frames"][0]["reason"] == "inconsistent_oriented_normal"
    row["ml"]["adsorption"]["normal"] = [0, 0, 2]
    assert compare(args)["aligned"]["frames"][0]["status"] == "aligned"
    row["normal"] = [0, 0, 3]
    assert not compare(args)["aligned"]["summary"]["incompatible_force_panels"]
    row["ml"]["adsorption"]["policy"] = dict(normal=[0, 0, -1])
    assert compare(args)["aligned"]["frames"][0]["reason"] == "inconsistent_oriented_normal"
    row["normal"] = [0, 0, -1]
    row["ml"].pop("adsorption")
    summary = compare(args)["aligned"]["summary"]
    assert summary["incompatible_force_panels"]
    assert dict(comparison_group=row["comparison_group"], candidate_id=row["candidate_id"]) in (
        summary["retain_candidates"]
    )


def panel():
    rows = batch()["aligned_frames"][::2]
    for row in rows:
        row.update(model_version="v", force_spread=0)
        row["dft"]["independent_label"] = True
    plan = dict(edges=[0.1], holdout_metals=["Cu"], group="all", max_component_rmse=0.1,
                min_parents=2, rule_id="declared")
    return dict(frames=rows, calibration=plan)


def test_parent_evidence_uses_transitive_links_and_preserves_zero():
    data = panel()
    rows = data["frames"]
    rows[0]["metal"] = "Ag"
    audit = validate_predictions(data)["calibration"]
    assert audit["other_metals_in_batch"] == ["Ag"] and not audit["training_exclusion_verified"]
    qualified = audit["records"][0]
    assert qualified["parents"] == 2 and qualified["advice"]
    assert qualified["decision_weight"] is None
    rows[1]["sample_id"] = rows[2]["sample_id"] = "shared"
    limited = validate_predictions(data)["calibration"]["records"][0]
    assert limited["parents"] == 1 and limited["advice"] is None
    assert limited["advice_withheld_reason"] == "insufficient_independent_parents"
    rows[0]["ml"]["identity_refs"] = dict(rotation_group="linked")
    rows[1]["rotation_group"] = "linked"
    rows[0]["dft"]["converged"] = False
    with pytest.raises(ValueError, match="leakage"):
        validate_predictions(data)


def test_declared_training_overlap_or_missing_state_withholds_advice():
    data = panel()
    pair = data["frames"][0]
    pair["dft"]["split"] = "train"
    with pytest.raises(ValueError, match="leakage"):
        validate_predictions(data)
    pair["dft"]["split"] = "test"
    pair["dft"]["multiplicity"] = 1
    result = validate_predictions(data)["calibration"]["records"][0]
    assert result["advice"] is None
    assert result["advice_withheld_reason"] == "unverified_state_or_reference"


def test_single_state_and_weight_identity_required_for_advice():
    data = panel()
    first = data["frames"][0]
    first["ml"]["magnetic_state"] = first["dft"]["magnetic_state"] = "fm"
    record = validate_predictions(data)["calibration"]["records"][0]
    assert record["advice"] is None and not record["decision_state_verified"]
    assert record["advice_withheld_reason"] == "mixed_electronic_conditions"
    first["ml"]["head"] = "alternate"
    with pytest.raises(ValueError, match="calibration_method_conflict"):
        validate_predictions(data)
    first["ml"].pop("head")
    first["ml"]["magnetic_state"] = first["dft"]["magnetic_state"] = "unsupported"
    assert validate_predictions(data)["frames"][0]["status"] == "geometry_only"
    first["ml"]["magnetic_state"] = first["dft"]["magnetic_state"] = "nonmagnetic"
    first["ml"]["state_capabilities"] = dict(magnetic_state_control="unsupported")
    assert validate_predictions(data)["frames"][0]["status"] == "geometry_only"
    first["ml"]["state_capabilities"]["weight_ref"] = "different"
    assert validate_predictions(data)["frames"][0]["reason"] == "model_capability_identity_conflict:weight_ref"


def test_missing_holdout_never_promotes_a_weight():
    data = panel()
    data["calibration"]["holdout_metals"] = ["Au"]
    report = validate_predictions(data)["calibration"]
    assert report["status"] == "insufficient_evidence" and report["records"] == []


def test_weight_head_drift_excludes_only_that_group():
    args = batch()
    args["aligned_frames"][2]["ml"]["head"] = "different"
    audit = compare(args)["aligned"]
    assert audit["frames"][2]["reason"] == "weight_fingerprint_drift"
    assert audit["excluded_groups"] == ["CuNO"]


def test_facet_ranking_and_survival_use_ties_and_explicit_independent_labels():
    args = batch()
    rows = args["aligned_frames"]
    for row in rows:
        row["dft"].update(independent_label=True, survival_rule="keep_site",
                          survived=row["candidate_id"] != "2")

    def screens():
        by_model = compare(args)["comparisons"][0]["dft_check"]["models"]
        return [by_model[m]["facet_strata"][0]["retrospective_screen"] for m in ("m1", "m2")]

    a, b = screens()
    assert a["spearman_rho"] == a["dft_top_k_recall"] == a["survival_fraction"] == 1
    assert b["spearman_rho"] == -1 and b["dft_top_k_recall"] == b["survival_fraction"] == 0
    for row in rows:
        row["ml"]["energy_ev"] = 0
    a, _ = screens()
    assert a["selected_including_ties"] == 3 and a["spearman_rho"] is None
    assert a["survival_fraction"] == pytest.approx(2 / 3)
    for row in rows[:2]:
        row["dft"]["survived"] = None
    a, _ = screens()
    assert a["unknown"] == 1 and a["survival_fraction"] is None
    for row in rows[:2]:
        row["dft"].update(survived=True, survival_rule="keep_bond")
    a, _ = screens()
    assert a["survival_withheld_reason"] == "incompatible_survival_rules"
    assert a["survival_fraction"] is None


@pytest.mark.parametrize("field,value,caps,app", [
    ("charge", 1, {"element_coverage": "supported"}, {}),
    ("charge", -1, {"nonzero_charge": "supported"}, {"nonzero_charge": "unverified"}),
    ("multiplicity", 3, {"element_coverage": "supported"}, {}),
    ("multiplicity", 2, {"open_shell_multiplicity": "supported"}, {"open_shell_multiplicity": "unsupported"}),
    ("external_field", [0, 0, .1], {"external_field": "unsupported"}, {"external_field": "supported"}),
    ("external_field", [0, .2, 0], {"element_coverage": "supported"}, {}),
    ("magnetic_state", "non-collinear", {"element_coverage": "supported"}, {}),
    ("magnetic_state", "AFM", {"magnetic_state_control": "supported"}, {"explicit_spin_control": "unverified"}),
    ("magnetic_state", {"moments": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, {"magnetic_state_control": "supported"}, {}),
])
def test_same_state_label_cannot_override_missing_or_conflicting_support(field, value, caps, app):
    args = batch()
    pair = args["aligned_frames"][0]
    pair["ml"].update(state_capabilities=caps, applicability=app)
    pair["ml"][field] = pair["dft"][field] = value
    result = compare(args)
    first, second = result["aligned"]["frames"][:2]
    assert first["status"] == "geometry_only" and first["reason"] == "unverified_" + field
    assert first["electronic_checks"][field] != "matched"
    assert first["groups"]["all"]["component_rmse"] > 0
    assert not result["comparisons"] and second["status"] == "aligned"
    direct = inputs()
    for row in direct["result_rows"]:
        row.update(state_capabilities=caps, applicability=app)
    for row in direct["result_rows"] + direct["dft_rows"]:
        row[field] = value
    assert compare(direct)["comparisons"][0]["dft_check"] == {
        "status": "not_evaluated", "reason": "unverified_" + field,
    }


@pytest.mark.parametrize("field,value,capability", [
    ("special_electronic_state", "excited", "special_electronic_state"),
    ("external_field", [.05, 0, 0], "external_field"),
    ("charge", -1, "nonzero_charge"),
    ("magnetic_state", "AFM", "magnetic_state_control"),
])
def test_condition_support_survives_mapped_ranking(field, value, capability):
    args = batch()
    for pair in args["aligned_frames"]:
        pair["ml"][field] = pair["dft"][field] = value
        pair["ml"]["state_capabilities"] = {capability: "supported"}
    result = compare(args)
    assert all(row["electronic_checks"][field] == "matched" for row in result["aligned"]["frames"])
    assert result["comparisons"][0]["dft_check"]["decision_state_verified"]


def test_explicit_zero_field_and_legacy_labels_do_not_require_new_receipts():
    args = batch()
    for pair in args["aligned_frames"]:
        pair["ml"]["magnetic_state"] = pair["dft"]["magnetic_state"] = "AFM"
    assert compare(args)["comparisons"][0]["dft_check"]["decision_state_verified"]
    for pair in args["aligned_frames"]:
        pair["ml"]["magnetic_state"] = pair["dft"]["magnetic_state"] = "nonmagnetic"
        pair["ml"]["external_field"] = pair["dft"]["external_field"] = [0, 0, 0]
        pair["ml"]["state_capabilities"] = {"external_field": "unsupported"}
    assert compare(args)["comparisons"][0]["dft_check"]["decision_state_verified"]


def test_local_field_capability_follows_registered_adapter(local_models, monkeypatch):
    from chem_compute_ml import local_catalog

    catalog = local_catalog.read_catalog()
    catalog["models"]["test-polar"] = dict(
        catalog["models"]["mace/matpes-pbe"], weight_ref="test-polar", variant="polar",
    )
    monkeypatch.setattr(local_catalog, "read_catalog", lambda: catalog)
    query = dict(execution_site="local", system_kind="molecule", charge=0, multiplicity=1,
                 elements=["O", "H"], external_field=[0, 0, .1])
    assert select(dict(query, weight_ref="test-polar"))["state_capabilities"]["external_field"] == "supported"
    assert select(dict(query, weight_ref="aimnet2-0"))["status"] == "blocked"
    assert select(dict(query, external_field=[0, 0, 0]))["state_capabilities"]["external_field"] == "unsupported"


@pytest.mark.parametrize("app,caps,state,reason", [
    ({"charged_periodic_cell": "unsupported"}, {"nonzero_charge": "supported"},
     {"charge": 1}, "unverified_charge"),
    ({"boundary": "material"}, {"boundary": "molecule", "external_field": "supported"},
     {"external_field": [.1, 0, 0]}, "unverified_boundary"),
    ({"boundary": "molecule"}, {"boundary": "molecule", "open_shell_multiplicity": "supported"},
     {"multiplicity": 3}, "unverified_boundary"),
    ({}, {"open_shell_multiplicity": "supported"}, {"multiplicity": 3}, "unverified_multiplicity"),
])
def test_scope_cannot_override_the_frame_boundary(app, caps, state, reason):
    args = batch()
    for row in args["aligned_frames"]:
        row["ml"].update(applicability=app, state_capabilities=caps, **state)
        row["dft"].update(state)
    result = compare(args)
    assert not result["comparisons"]
    for frame in result["aligned"]["frames"]:
        assert frame["status"] == "geometry_only" and frame["reason"] == reason
        assert frame["groups"]["all"]["component_rmse"] > 0
        assert frame["electronic_checks"][next(iter(state))] != "matched"


def test_molecular_box_uses_explicit_pbc_and_keeps_periodic_charge_limit_separate():
    args = batch()
    for row in args["aligned_frames"]:
        row["ml"].update(
            applicability={"boundary": "molecule", "charged_periodic_cell": "unsupported"},
            state_capabilities={"boundary": "molecule", "nonzero_charge": "supported"},
        )
        row["ml"]["geometry"]["positions_angstrom"][0] = [2, 0, 2]
        for frame in (row["ml"], row["dft"]):
            frame["charge"] = 1
            frame["geometry"].update(pbc=[False] * 3, cell_angstrom=[[50, 0, 0], [0, 50, 0], [0, 0, 50]])
    assert compare(args)["comparisons"][0]["dft_check"]["decision_state_verified"]
    for row in args["aligned_frames"]:
        for frame in (row["ml"], row["dft"]):
            frame["geometry"]["pbc"][1] = True
    assert compare(args)["aligned"]["frames"][0]["reason"] == "unverified_boundary"


@pytest.mark.parametrize("element", ["Fe", "Co", "Ni"])
def test_spin_blind_checkpoint_is_not_a_magnetic_order_control(local_models, element):
    import json

    catalog = local_models / "handoff.json"
    data = json.loads(catalog.read_text())
    weight = "mace/matpes-pbe"
    entry = next(row for row in data["models"] if row["id"] == weight)
    entry["artifact_metadata"]["implemented_species"].extend([26, 27, 28])
    catalog.write_text(json.dumps(data))
    query = dict(execution_site="local", system_kind="material", weight_ref=weight,
                 elements=[element], reference_level="pbe")
    ordinary = select(query)
    assert ordinary["weight_ref"] == weight and "dft_preview" not in ordinary
    for state in ("ferromagnetic", "antiferromagnetic"):
        blocked = select(dict(query, magnetic_state=state))
        assert blocked["status"] == "blocked" and "recipe" not in blocked
        assert blocked["blockers"] == ["local_worker_cannot_enforce_magnetic_state"]
        assert blocked["state_capabilities"] == ordinary["state_capabilities"]
        handoff = blocked["dft_preview"]
        assert handoff["tool"] == "vasp_recommend_task_settings" and handoff["required"] == ["workdir"]
        assert handoff["arguments"] == dict(task_family="static", magnetic_order=dict(mode="wyckoff"))
        assert handoff["elements"] == [element] and handoff["magnetic_state"] == state
        assert handoff["requested_reference_level"] == "pbe"
    unavailable = select(dict(query, magnetic_state="ferromagnetic", elements=["He"]))
    assert "local_model_elements_not_supported" in unavailable["blockers"]
    assert "dft_preview" not in unavailable
