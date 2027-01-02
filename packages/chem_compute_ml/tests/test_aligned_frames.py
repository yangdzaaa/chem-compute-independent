from copy import deepcopy
from pathlib import Path

import pytest
from chem_compute_ml.aligned_validation import digest
from chem_compute_ml.mlp_fitting_data import MlpGeometry, geometry_key
from chem_compute_ml.mlp_fitting_data import digest as label_digest


def batch():
    frames = []
    for i in range(3):
        geo = dict(
            species=["Cu", "N", "O"],
            cell_angstrom=[[3, 0, 0], [1, 3, 0], [0, 0, 10]],
            pbc=[True, True, False],
            positions_angstrom=[[0, 0, 0], [1, 0, 2], [2, 0, 2]],
        )
        dft = dict(
            geometry=geo,
            active_mask=[[0] * 3, [1] * 3, [1] * 3],
            force_basis="raw",
            forces_ev_per_angstrom=[[0] * 3, [0, 0, 1], [0] * 3],
            charge=0,
            magnetic_state="nonmagnetic",
            settings_hash="pbe",
            energy_ev=i,
            converged=True,
            valid=True,
        )
        for model in ("m1", "m2"):
            ml = dict(
                dft,
                geometry=dict(
                    geo,
                    species=["O", "Cu", "N"],
                    positions_angstrom=[[3, 3, 2], [0, 0, 0], [1, 0, 2]],
                ),
                active_mask=[[1] * 3, [0] * 3, [1] * 3],
                forces_ev_per_angstrom=[[0] * 3, [0] * 3, [0, 0, -1]],
                weight_ref=model,
                energy_ev=i if model == "m1" else 100 - i,
            )
            frames.append(
                dict(
                    candidate_id=str(i),
                    comparison_group="CuNO",
                    ml=ml,
                    dft=dict(deepcopy(dft), observation_id=f"frame-{i}"),
                    atom_map=[1, 2, 0],
                    groups=dict(first=[1], second=[2], coadsorbates=[1, 2]),
                    normal=[0, 0, 1],
                    geometry_tolerance_angstrom=1e-6,
                    near_zero_ev_per_angstrom=1e-5,
                    parent_id="p" + str(i),
                    metal="Cu",
                    facet="111",
                    adsorbate="N+O",
                )
            )
    return dict(result_rows=[], aligned_frames=frames, top_k=1)


@pytest.fixture
def call(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests")
    )
    from _mcp_router_helpers import load_chem_mcp_server

    def run(args):
        out = load_chem_mcp_server().chem_compute_call_tool(
            dict(
                server="mlip",
                tool="mlip_compare_model_agreement",
                arguments=args,
                execution_mode="assist",
            )
        )
        assert out.get("result"), out
        return out["result"]

    return run


@pytest.mark.parametrize("value", [True, "1.0"])
def test_force_components_require_numbers_before_numpy_conversion(call, value):
    args = batch()
    args["aligned_frames"][0]["dft"]["forces_ev_per_angstrom"][0][0] = value
    report = call(args)
    assert report["aligned"]["frames"][0]["reason"] == "nonnumeric_force_component"
    assert report["status"] != "ok"


def test_same_partial_mask_requires_same_basis_across_models(call):
    args = batch()
    for row in args["aligned_frames"]:
        row["dft"]["active_mask"][1] = row["ml"]["active_mask"][2] = [0, 1, 0]
        row["mask_basis"] = "direct"
    assert call(args)["status"] == "ok"
    args["aligned_frames"][1]["mask_basis"] = "cartesian"
    report = call(args)
    assert report["aligned"]["frames"][1]["reason"] == "inconsistent_reference_across_weights"
    assert not report["comparisons"]


def test_candidate_support(call):
    args = batch()
    for row in args["aligned_frames"]:
        row["kept"] = row["candidate_id"] != "2"
        row["ml"]["weights_sha256"] = digest(row["ml"]["weight_ref"])
        if not row["kept"]:
            row["dft"].pop("valid")
    q = call(args)["aligned"]["summary"]["qualification"]
    assert q["candidates"] == q["comparable"] == 3
    assert q["elements"]["Cu"]["parents"] == 3
    assert q["labels"] == {"valid": 2, "unknown": 1}
    assert q["kept_only_labels"] and q["prospective"] == 0
    args["aligned_frames"][0]["ml"]["weights_sha256"] = "a" * 64
    out = call(args)["aligned"]
    assert out["excluded_groups"] == ["CuNO"]
    assert out["summary"]["qualification"]["comparable"] == 0


@pytest.mark.parametrize("missing_prediction", [True, False])
def test_partial_weight_identity_or_null_prediction_excludes_only_affected_group(call, missing_prediction):
    args = batch()
    extra = deepcopy(args["aligned_frames"])
    for row in extra:
        row["comparison_group"] = "control"
    if missing_prediction:
        args["aligned_frames"][0]["ml"] = None
    else:
        args["aligned_frames"][0]["ml"]["weights_sha256"] = digest("m1")
    args["aligned_frames"].extend(extra)
    out = call(args)
    assert out["status"] == "partial"
    assert out["aligned"]["excluded_groups"] == ["CuNO"]
    assert [g["comparison_group"] for g in out["comparisons"]] == ["control"]


def test_uncontrolled_worker_cannot_be_promoted_by_copying_dft_state(call):
    args = batch()
    args["aligned_frames"][0]["ml"]["applicability"] = {
        "limitations": ["magnetic_state_uncontrolled"],
    }
    result = call(args)["aligned"]
    assert result["frames"][0]["status"] == "geometry_only"
    assert result["summary"]["qualification"]["comparable"] == 0


def test_missing_trajectory_or_invalid_applicability_isolated_from_other_groups(call):
    args = batch()
    incomplete = dict(comparison_group="missing", candidate_id="missing", trajectory_reference=None)
    corrupt = deepcopy(args["aligned_frames"][0])
    corrupt["comparison_group"] = "invalid"
    corrupt["ml"]["applicability"] = "unknown"
    args["aligned_frames"].extend([incomplete, corrupt])
    out = call(args)
    assert out["status"] == "partial"
    assert out["aligned"]["excluded_groups"] == ["invalid", "missing"]
    assert [g["comparison_group"] for g in out["comparisons"]] == ["CuNO"]
    assert out["aligned"]["summary"]["qualification"]["comparable"] == 3


def test_exported_label_without_dynamics_is_diagnostic_only(call):
    from ase.units import Bohr, Hartree

    row = deepcopy(batch()["aligned_frames"][0])
    dft = row.pop("dft")
    dft["geometry"]["pbc"] = row["ml"]["geometry"]["pbc"] = [True] * 3
    source = dict(
        evidence_kind="replay", source_ref="ase", source_sha256="b" * 64, source_frame_index=2,
        source_version="v1", method_ref="pbe", energy_reference="same_composition",
        energy_kind="free_energy", electronic_converged=True,
    )
    label = dict(
        frame_id=row["candidate_id"], parent_id=row["parent_id"], trajectory_id="t0",
        split="train", geometry=dft["geometry"], force_basis="raw", energy=1.0, energy_unit="Ha",
        forces=[[0, 0, Bohr / Hartree], [0, 0, 0], [0, 0, 0]], force_unit="Ha/bohr",
        label_to_geometry=[1, 2, 0], force_species=["N", "O", "Cu"], source=source,
    )
    item = dict(
        frame=label, label_sha256=label_digest(label), source_frame_index=2,
        source_sha256=source["source_sha256"], split="train", parent_id=label["parent_id"],
        frame_id=label["frame_id"],
    )
    state = {key: dft[key] for key in ("charge", "magnetic_state", "active_mask")}
    row["dataset_reference"] = dict(item=item, state=state)

    def check():
        return call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]

    result = check()
    assert result["reason"] == "reference_observation_only"
    assert result["dataset_ref"]["energy_ev_per_cell"] == pytest.approx(Hartree)
    assert result["groups"]["all"]["active"]["max_vector_error"] == pytest.approx(2)
    assert result["groups"]["all"]["direction_comparable_n"] == 1
    assert result["groups"]["all"]["mean_cosine"] == pytest.approx(-1)
    label["cartesian_move_mask"] = [[bool(v) for v in axis] for axis in state.pop("active_mask")]
    item["label_sha256"] = label_digest(label)
    assert check()["dataset_ref"]["mask_source"] == "dataset_cartesian_move_mask"
    state["active_mask"] = [[True] * 3] * 3
    assert check()["reason"] == "dataset_move_mask_mismatch"
    state.pop("active_mask")
    row["ml"]["energy_unit"] = "eV/atom"
    assert check()["model_energy_issue"] == "energy_unit_conflict"
    item["ase_review"] = dict(status="matches_energy_instead_of_free_energy")
    assert check()["reason"] == "dataset_source_review_required"
    label["energy"] = 2.0
    assert check()["reason"] == "dataset_label_identity_mismatch"


def test_trajectory_candidate_label_receipt(call):
    from ase.units import Hartree
    from chem_compute_ml.trajectory_reference import adapt_trajectory_reference

    row = deepcopy(batch()["aligned_frames"][0])
    ml, dft = row["ml"], row.pop("dft")
    ml["geometry"]["pbc"] = dft["geometry"]["pbc"] = [True] * 3
    ml["weights_sha256"] = "a" * 64
    candidate = dict(
        candidate_id=row["candidate_id"], parent_id=row["parent_id"], trajectory_id="t0",
        model_sha256=ml["weights_sha256"], label_status="unlabeled", geometry=ml["geometry"],
        fixed_indices=[1],
        geometry_sha256=geometry_key(MlpGeometry.model_validate(ml["geometry"]).to_ase()),
    )
    label = dict(
        frame_id=row["candidate_id"], parent_id=row["parent_id"], trajectory_id="t0",
        split="test", geometry=dft["geometry"], force_basis="raw", energy=0, energy_unit="eV",
        forces=dft["forces_ev_per_angstrom"], force_unit="eV/angstrom",
        source=dict(
            evidence_kind="replay", source_ref="aimd-local", source_sha256="b" * 64,
            source_frame_index=2, source_version="vasp.ionic-health.v1",
            method_ref="pbe", energy_reference="same_composition", energy_kind="free_energy",
            electronic_converged=True,
        ),
    )
    state = {key: dft[key] for key in ("charge", "magnetic_state", "active_mask")}
    score = None

    def invoke():
        bundle = dict(candidate=candidate, label=label, state=state)
        if score is not None:
            bundle["score"] = score
        row["trajectory_reference"] = dict(bundle, expected_sha256=digest(bundle))
        return call(dict(result_rows=[], aligned_frames=[row], compact=True))["aligned"]

    result = invoke()
    assert result["frames"][0]["trajectory_ref"]["source_frame_index"] == 2
    assert result["frames"][0]["reason"] == "reference_observation_only"
    assert result["summary"]["qualification"]["comparable"] == 0
    label["source"]["evidence_kind"] = "native"
    assert invoke()["summary"]["qualification"]["comparable"] == 1
    label.update(energy_unit="Ha", energy=1.0)
    verified = invoke()["frames"][0]["trajectory_ref"]
    assert verified["source_energy_unit"] == "Ha" and verified["energy_unit"] == "eV"
    assert (verified["energy_kind"], verified["energy_reference"]) == ("free_energy", "same_composition")
    _, canonical = adapt_trajectory_reference(row, digest)
    assert canonical["energy_ev"] == pytest.approx(Hartree)
    assert canonical["energy_kind"] == "free_energy"
    label.update(energy_unit="eV", energy=0)
    label["source"]["electronic_state"] = dict(charge=2, multiplicity=1)
    assert invoke()["frames"][0]["reason"] == "trajectory_label_electronic_state_mismatch"
    label["source"]["electronic_state"] = dict(charge=0, multiplicity=3)
    assert invoke()["frames"][0]["reason"] == "trajectory_label_electronic_state_mismatch"
    label["source"]["electronic_state"] = dict(charge=0, multiplicity=1, magnetic_state="nonmagnetic")
    assert invoke()["summary"]["qualification"]["comparable"] == 1
    label["trajectory_id"] = "wrong"
    assert invoke()["frames"][0]["reason"] == "trajectory_candidate_or_label_identity_mismatch"
    label["trajectory_id"] = "t0"
    row.pop("ml")
    score = dict(
        model_sha256=candidate["model_sha256"],
        record=dict(status="ok", geometry_sha256=candidate["geometry_sha256"],
                    energy_ev=ml["energy_ev"], forces_ev_per_angstrom=ml["forces_ev_per_angstrom"]),
    )
    assert invoke()["frames"][0]["reason"] == "trajectory_score_identity_unverified"
    record = score["record"]
    record["model_sha256"] = candidate["model_sha256"]
    reverse = deepcopy(ml["geometry"])
    for field in ("species", "positions_angstrom"):
        reverse[field].reverse()
    wrong = MlpGeometry.model_validate(reverse)
    assert geometry_key(wrong.to_ase()) == record["geometry_sha256"]
    record["ordered_geometry_sha256"] = label_digest(wrong.model_dump(mode="json"))
    assert invoke()["frames"][0]["reason"] == "trajectory_prediction_atom_order_mismatch"
    record["ordered_geometry_sha256"] = label_digest(MlpGeometry.model_validate(ml["geometry"]).model_dump(mode="json"))
    record["model_sha256"] = "b" * 64
    assert invoke()["frames"][0]["reason"] == "trajectory_prediction_score_mismatch"
    record["model_sha256"] = candidate["model_sha256"]
    direct = invoke()
    assert direct["frames"][0]["reason"] == "unverified_magnetic_state"
    assert direct["frames"][0]["weight_ref"] == candidate["model_sha256"]
    for part in (record, score):
        part["energy_unit"] = "Ha"
        assert invoke()["frames"][0]["reason"] == "energy_unit_conflict"
        part.pop("energy_unit")
    for item in (score, record, state):
        item["force_basis"] = "active"
        rejected = invoke()["frames"][0]
        assert rejected["status"] == "not_evaluated"
        assert "raw" in rejected["reason"]
        item.pop("force_basis")
    assert invoke() == direct
    score["record"]["geometry_sha256"] = "0" * 64
    assert invoke()["frames"][0]["reason"] == "trajectory_prediction_score_mismatch"


def test_time_order_and_panel(call):
    args = batch()
    for row in args["aligned_frames"]:
        row["kept"] = False
        row["ml"].update(
            weights_sha256=digest(row["ml"]["weight_ref"]), predicted_at="2026-01-01T01:00:00+01:00"
        )
        row["dft"]["reference_available_at"] = "2026-01-01T00:00:01Z"

    def audit():
        return call(args)["aligned"]["summary"]["qualification"]

    assert audit()["prospective"] == 3
    args["aligned_frames"][0]["ml"]["predicted_at"] = "2026-01-01T00:00:02Z"
    args["aligned_frames"].pop()
    q = audit()
    assert q["prospective"] == 1
    assert q["reasons"]["incomplete_weight_panel"] == 1
    args["aligned_frames"][1]["ml"]["weights_sha256"] = digest("m1")
    assert audit()["reasons"]["duplicate_weight_alias"] == 1


def plan():
    initial = batch()["aligned_frames"][0]["dft"]
    original = {k: initial[k] for k in ("geometry", "active_mask")}
    origin = dict(
        pair_id="one",
        parent_id="p",
        metal="Cu",
        facet="111",
        adsorbate="NO",
        dft_settings_hash="same",
        acceptance_rule="stable",
        environment="cpu",
        initial=original,
        adsorption=dict(adsorbate_indices=[1, 2]),
        height_scan=dict(offsets_A=[-0.1, 0, 0.1], budget=3),
        relaxed=[
            dict(
                **original,
                initial_hash=digest(original),
                trajectory=dict(identity="changed"),
                dissociated=True,
            )
        ],
    )
    return dict(result_rows=[], abc_plan=dict(origins=[origin], holdout_metals=["Cu"]))


def test_all_arms(call):
    req = plan()
    other = deepcopy(req["abc_plan"]["origins"][0])
    other.update(pair_id="two", relaxed=[dict(status="failed", reason="model")])
    req["abc_plan"]["origins"].append(other)
    out = call(req)["abc"]
    assert len(out["paired"]["origins"]) == 2 and not out["paired"]["runs"]
    assert digest(out["paired"]) == out["paired_sha256"]
    rows = out["structures"]
    assert [r["arm"] for r in rows[:5]] == list("ABBBC")
    assert len({r["initial_hash"] for r in rows}) == 1
    assert rows[4]["identity"] == "dissociated"
    assert out["endpoint_counts"] == {"dissociated": 1}
    assert out["status_counts"]["C"] == {"proposal": 1, "failed": 1}
    assert rows[-1]["status"] == "failed"
    assert rows[1]["geometry"]["positions_angstrom"][1][2] == 1.9
    original = req["abc_plan"]["origins"][0]["relaxed"][0]
    original["weight_ref"] = "dissociating"
    req["abc_plan"]["origins"][0]["relaxed"].append(dict(
        original, weight_ref="intact", dissociated=False,
        trajectory=dict(identity="graph_preserved", retain_original_label=True),
    ))
    proposed = [row for row in call(req)["abc"]["structures"]
                if row["arm"] == "C" and row["status"] == "proposal"]
    assert all(row["endpoint_evidence"]["trajectory_branch_disagreement"] for row in proposed)
    assert all(row["endpoint_evidence"]["retain_as_alternative"] for row in proposed)
    original["trajectory"].update(endpoint_graph_matches_initial=True, endpoint_has_more_fragments=False)
    recovered = call(req)["abc"]
    assert recovered["endpoint_counts"] == {"recombined": 1, "graph_preserved": 1}
    (shared,) = recovered["shared_endpoints"]
    assert shared["branch_indices"] == [0, 1]
    assert shared["identities"] == ["recombined", "graph_preserved"]
    endpoint = next(row for row in recovered["structures"] if row.get("identity") == "recombined")
    assert endpoint["endpoint_evidence"]["endpoint_graph_matches_initial"]
    assert endpoint["endpoint_evidence"]["retain_as_alternative"]


def test_scored_scan_handoff_preserves_extrema_and_rejects_geometry_drift(call):
    request = plan()
    origin = request["abc_plan"]["origins"][0]
    proposed = call(request)["abc"]["structures"][1:4]
    records = [
        dict(
            candidate_id=f"frame-{i}", geometry=row["geometry"], active_mask=row["active_mask"],
            geometry_sha256=digest(row["geometry"]), energy_ev=abs(i - 1),
            weight_ref="w", weights_sha256="a" * 64,
        )
        for i, row in enumerate(proposed)
    ]
    scan = dict(
        status="evaluated", origin_sha256=digest(origin["initial"]),
        recipe_sha256=digest([origin["adsorption"], origin["height_scan"]]),
        weight_ref="w", weights_sha256="a" * 64, perturbations=[],
        local_minima=[dict(index=1, candidate_for_review=True, well_depth_eV=None)],
        retain_alternatives=["frame-0"],
        points=[
            dict(candidate_id=r["candidate_id"], energy_eV=r["energy_ev"], offset_A=z)
            for r, z in zip(records, origin["height_scan"]["offsets_A"], strict=True)
        ],
    )
    raw = [[0.0, 0.0, 0.0]] * 3
    records[1].update(forces_ev_per_angstrom=raw, force_basis="raw")
    origin["relaxed"][0].update(
        weight_ref="w", weights_sha256="a" * 64,
        initial_observation=dict(initial_hash=digest(origin["initial"]), energy_ev=0,
                                 forces_ev_per_angstrom=raw),
    )
    origin["scored_scans"] = [dict(status="ok", height_scan=scan, records=records)]
    structures = call(request)["abc"]["structures"]
    assert [r["screening"]["retain_for_review"] for r in structures[1:4]] == [True, True, False]
    assert structures[2]["screening"]["minimum"]["candidate_for_review"]
    assert structures[-1]["endpoint_evidence"]["retain_as_alternative"]
    assert structures[-1]["endpoint_evidence"]["initial_comparison"]["status"] == "matched"
    for field, value in (("force_basis", "active"), ("force_unit", "Ha/bohr"), ("energy_unit", "Ha")):
        observation = origin["relaxed"][0]["initial_observation"]
        observation[field] = value
        review = call(request)["abc"]["structures"][-1]["endpoint_evidence"]
        assert review["initial_comparison"]["status"] == "conflict"
        assert review["retain_as_alternative"]
        observation.pop(field)
    for part in (origin["scored_scans"][0], scan, scan["points"][0], records[0]):
        part["energy_units"] = "Ha"
        assert call(request)["abc"]["structures"][1]["reason"] == "energy_unit_conflict"
        part.pop("energy_units")
    for record in records:
        record.update(energy_kind="free_energy", energy_reference="cell")
    observation = origin["relaxed"][0]["initial_observation"]
    observation.update(energy_kind="total_energy", energy_reference="cell")
    disagreement = call(request)["abc"]["structures"][-1]["endpoint_evidence"]
    assert disagreement["initial_comparison"] == {
        "status": "conflict", "reason": "mixed_ml_energy_conventions",
    }
    assert disagreement["retain_as_alternative"]
    observation["energy_kind"] = "free_energy"
    restored = call(request)["abc"]["structures"]
    assert restored[2]["screening"]["energy_reference"] == "cell"
    assert restored[-1]["endpoint_evidence"]["initial_comparison"]["status"] == "matched"
    observation["energy_ev"] = 0.1
    drift = call(request)["abc"]["structures"][-1]["endpoint_evidence"]["initial_comparison"]
    assert drift["status"] == "conflict" and drift["delta_energy_ev"] == pytest.approx(0.1)
    records[0]["geometry"]["positions_angstrom"][1][2] += 0.2
    records[0]["geometry_sha256"] = digest(records[0]["geometry"])
    assert call(request)["abc"]["structures"][1]["reason"] == "scored_scan_frame_binding_mismatch"


def test_cross_weight_minima_remain_distinct_abc_alternatives(call):
    from chem_compute_ml.mlip_comparison import joint_score_agreement

    request = plan()
    origin = request["abc_plan"]["origins"][0]
    offsets = [-0.2, -0.1, 0, 0.1, 0.2]
    origin["height_scan"] = dict(offsets_A=offsets, budget=len(offsets))
    proposed = [row for row in call(request)["abc"]["structures"] if row["arm"] == "B"]
    receipts = []
    for weight, sha, minimum in (("m1", "a" * 64, 1), ("m2", "b" * 64, 3)):
        records = [
            dict(
                candidate_id=f"{weight}-{i}", geometry=row["geometry"],
                geometry_sha256=digest(row["geometry"]), constraints_sha256=digest(row["active_mask"]),
                active_mask=row["active_mask"], energy_ev=(z - offsets[minimum]) ** 2,
                weight_ref=weight, weights_sha256=sha, status="ok",
            )
            for i, (row, z) in enumerate(zip(proposed, offsets, strict=True))
        ]
        scan = dict(
            status="evaluated", origin_sha256=digest(origin["initial"]),
            recipe_sha256=digest([origin["adsorption"], origin["height_scan"]]),
            weight_ref=weight, weights_sha256=sha, perturbations=[],
            local_minima=[dict(index=minimum, candidate_for_review=True, well_depth_eV=None)],
            retain_alternatives=[], plateau=dict(status="unknown"),
            points=[
                dict(candidate_id=r["candidate_id"], energy_eV=r["energy_ev"], offset_A=z)
                for r, z in zip(records, offsets, strict=True)
            ],
        )
        receipts.append(dict(status="ok", weight_ref=weight, input_sha256="same", height_scan=scan,
                             records=records, model_identity=dict(weights_sha256=sha)))
    assert joint_score_agreement(receipts, {"dry_run": False})["scan_review"]["minimum_agreement"] is False
    origin["scored_scans"] = receipts
    review = [
        row for row in call(request)["abc"]["structures"]
        if row["arm"] == "B" and row["screening"]["retain_for_review"]
    ]
    assert {(r["weight_ref"], r["screening"]["point"]["offset_A"]) for r in review} == {
        (weight, z) for weight in ("m1", "m2") for z in (-0.1, 0.1)
    }
    assert all("cross_model_minimum_disagreement" in r["screening"]["point"]["retention_reasons"]
               for r in review)
    receipts[1]["status"] = "partial"
    partial = joint_score_agreement(receipts, {"dry_run": False})["scan_review"]
    assert partial["minimum_agreement"] is None
    assert partial["weights"]["m2"]["minimum_status"] == "score_partial"


def test_endpoint_keeps_intact_graph_after_contact_loss(call):
    request = plan()
    row = request["abc_plan"]["origins"][0]["relaxed"][0]
    row["dissociated"] = False
    row["trajectory"].update(
        identity="graph_preserved", retain_original_label=True,
        initial={"denticity": 2}, final={"denticity": 0},
        events=[{"changes": ["contact_loss_check_desorption"]}],
        review={"changes": ["contact_loss_check_desorption"]},
    )
    endpoint = call(request)["abc"]["structures"][-1]
    evidence = endpoint["endpoint_evidence"]
    assert evidence["original_label_retained"]
    assert evidence["contact_loss_observed"] and evidence["retain_as_alternative"]
    assert (evidence["denticity_initial"], evidence["denticity_final"]) == (2, 0)
    row["trajectory"].update(final={"denticity": 2}, events=[], review={"changes": []},
                             orientation_change_deg=25)
    request["abc_plan"]["origins"][0]["endpoint_pose_limits"] = {"orientation_change_deg": 20}
    rotated = call(request)["abc"]["structures"][-1]["endpoint_evidence"]
    assert rotated["original_label_retained"] and rotated["retain_as_alternative"]
    assert rotated["pose_changes"]["orientation_change_deg"]["exceeds_limit"] is True
    del row["trajectory"]["orientation_change_deg"]
    unknown = call(request)["abc"]["structures"][-1]["endpoint_evidence"]
    assert unknown["retain_as_alternative"]
    assert unknown["pose_changes"]["orientation_change_deg"]["exceeds_limit"] is None


def test_endpoint_force_progress_without_contact_or_convergence_claims(call):
    from ase import Atoms
    from chem_compute_ml.adsorption import trajectory

    start = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.5]], cell=[5, 5, 12], pbc=[True, True, False])
    final = start.copy()
    final.positions[1, 2] = 3.
    policy = dict(adsorbate_indices=[1], ranges={"Cu-H": [.6, 1.25]})
    snapshots = [dict(positions=a.positions.tolist(), active_max=value) for a, value in ((start, 2.), (final, .5))]
    health = trajectory(start, final, policy, snapshots)
    assert health["force_drop_fraction"] == .75
    for incomplete in (snapshots[:1], snapshots[1:]):
        assert trajectory(start, final, policy, incomplete)["force_drop_fraction"] is None
    req = plan()
    origin = req["abc_plan"]["origins"][0]

    def frame(a):
        return dict(geometry=dict(species=["Cu", "H"], cell_angstrom=a.cell.tolist(),
                                  positions_angstrom=a.positions.tolist(), pbc=a.pbc.tolist()),
                    active_mask=[[False]*3, [True]*3])

    origin.update(adsorbate="H", initial=frame(start), adsorption=policy, relaxed=[
        dict(**frame(final), initial_hash=digest(frame(start)), trajectory=health,
             optimizer_steps=1, optimizer_converged=False),
    ])
    evidence = call(req)["abc"]["structures"][-1]["endpoint_evidence"]
    assert evidence["optimizer"]["force_decreased"] and not evidence["optimizer"]["converged"]
    assert evidence["contact_loss_observed"] and evidence["original_label_retained"]
    assert evidence["retain_as_alternative"]
    assert evidence["endpoint_pair_sha256"] == health["endpoint_pair_sha256"]

    # Two frames, identical origin and constraints. Reusing the wrong contact
    # history must not turn the unbound geometry into a proposal.
    row = origin["relaxed"][0]
    row.update(frame(start))
    for full in (True, False):
        if not full:
            row["adsorption_summary"] = dict(trajectory=row.pop("trajectory"))
        mismatch = call(req)["abc"]["structures"][-1]
        assert mismatch["status"] == "unmatched"
        assert mismatch["reason"] == "relaxed_endpoint_geometry_mismatch"
        assert mismatch["geometry"] == row["geometry"] and "endpoint_evidence" not in mismatch
    row.update(frame(final), geometry_sha256=digest(frame(start)["geometry"]))
    assert call(req)["abc"]["structures"][-1]["status"] == "unmatched"


def test_attempt_history(call):
    req = plan()
    start = call(req)["abc"]["paired"]["origins"][0]["initial_hash"]
    failed = dict(
        pair_id="one", initial_hash=start, arm="B", system_id="b", attempt=1, state="FAILED"
    )
    retry = dict(failed, attempt=2, state="COMPLETED")
    req["abc_plan"]["attempts"] = [retry, failed]
    out = call(req)["abc"]
    assert [r["attempt"] for r in out["tasks"]] == [1, 2]
    assert digest(out["tasks"]) == out["tasks_sha256"]
    assert out["pending"][1]["reason"] == "missing_label"
    assert out["from_tasks"] and not out["closed"]
    failed["state"] = "RUNNING"
    assert call(req)["status"] == "blocked"


def test_running_and_drift(call):
    args = plan()
    origin = call(args)["abc"]["paired"]["origins"][0]
    event = dict(
        origin, system_id="A1", arm="A", attempt=1, state="RUNNING", source_sha256="a" * 64
    )
    args["abc_plan"]["origins"][0]["source_sha256"] = "a" * 64
    args["abc_plan"]["attempts"] = [event]
    assert call(args)["abc"]["pending"][0]["reason"] == "in_progress"
    event["source_sha256"] = "b" * 64
    assert call(args)["status"] == "blocked"


def test_unequal_strata(call):
    rows = [
        dict(
            candidate_id=str(i),
            kept=i == 0,
            valid=True if i == 0 else None,
            stratum="a" if i < 5 else "b",
        )
        for i in range(13)
    ]
    screen = dict(
        composition="AgNH",
        model_version="m1",
        dft_settings_hash="v1",
        validity_rule="intact",
        k=1,
        degeneracy_ev=0.0,
        sampling="stratified_srswor",
        draw=dict(seed=7, rejected_per_stratum=2),
        candidates=rows,
    )
    req = dict(result_rows=[], screens=[screen])
    draw = call(req)["screens"][0]["draw"]
    for i, item in enumerate(draw):
        rows[int(item["candidate_id"])]["valid"] = bool(i % 2)
    report = call(req)["screens"][0]
    assert report["pool_counts"] == {
        "kept": 1, "rejected": 12, "kept_validated": 1, "rejected_validated": 4,
    }
    assert report["sampling_evidence"] == "replayed_seeded_draw"
    assert {r["inclusion_probability"] for r in draw} == {0.5, 0.25}
    assert report["false_elimination_rate"] == pytest.approx(6 / 7)
    # One success per two draws leaves 1..3 and 1..7 possible successes.
    assert report["false_elimination_interval"]["lower"] == pytest.approx(2 / 3)
    assert report["false_elimination_interval"]["upper"] == pytest.approx(10 / 11)
    assert report["top_k_recall"] is None
    screen["expected_design_sha256"] = report["design_sha256"]
    assert call(req)["screens"][0]["design_pinned"]
    rows[2]["stratum"] = "b"
    assert call(req)["status"] == "blocked"


def test_screen_freezes_non_alias_structures_before_reference_returns(call):
    rows = [
        dict(candidate_id=str(i), kept=i == 0, valid=None, structure_sha256=digest(i))
        for i in range(5)
    ]
    screen = dict(
        composition="CuN", model_version="m1", dft_settings_hash="pbe",
        validity_rule="intact", k=1, degeneracy_ev=0, sampling="stratified_srswor",
        draw=dict(seed=7, rejected_per_stratum=2), candidates=rows,
    )
    request = dict(result_rows=[], screens=[screen])
    first = call(request)["screens"][0]
    screen["expected_design_sha256"] = first["design_sha256"]
    rows[0].update(valid=True, dft_ev=-1.0)
    rows.reverse()
    assert call(request)["screens"][0]["draw"] == first["draw"]
    rows[-1]["structure_sha256"] = digest("different pose")
    assert call(request)["blockers"] == ["screening_design_drift"]


def test_screen_pending_static_calls_use_frozen_ids_and_settings(call, tmp_path):
    rows = [
        dict(candidate_id=str(i), kept=i == 0, valid=None, structure_sha256=digest(i))
        for i in range(5)
    ]
    axes = dict(periodic_boundary_flags=[True, True, False], kpoints=[3, 3, 1])
    settings = dict(**axes, task_family="static", write=False, defer_potcar=True, prefer_vaspkit=False)
    screen = dict(
        composition="CuN", model_version="m1", dft_settings_hash=digest(settings),
        validity_rule="intact", k=1, degeneracy_ev=0, sampling="stratified_srswor",
        draw=dict(seed=7, rejected_per_stratum=2), candidates=rows,
    )
    request = dict(result_rows=[], screens=[screen])
    frozen = call(request)["screens"][0]
    paths = {str(i): f"{i}.vasp" for i in range(5)}
    screen["static_preview"] = dict(project_root=str(tmp_path), poscar_paths=paths, **axes)
    assert call(request)["blockers"] == ["static_preview_requires_pinned_unpaged_draw"]
    screen["expected_design_sha256"] = frozen["design_sha256"]
    rows[0].update(valid=True, dft_ev=-1.0)
    rows.reverse()
    calls = call(request)["screens"][0]["static_preview_calls"]
    assert set(calls) == set(frozen["missing_planned_validation_ids"]) - {"0"}
    for key, preview in calls.items():
        args = preview["arguments"]
        assert preview["tool"] == "vasp_input_bundle_compile"
        assert args["poscar_path"] == str(tmp_path / paths[key])
        assert args["expected_structure_sha256"] == digest(int(key))
        assert all(args[k] == v for k, v in settings.items())
    assert not list(tmp_path.iterdir())
    axes["kpoints"][0] += 1
    assert call(request)["blockers"] == ["screen_static_preview_settings_mismatch"]


def test_validation_task_lookup_project_and_poscar_scope(tmp_path, monkeypatch):
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from chem_compute_ops.project_task_store import save_task_event
    from servers.ml_selection_handoff import _validation_task_lookup

    project = tmp_path / "project"
    rows = {k: dict(structure_sha256=digest(k)) for k in ("a", "b", "c")}

    def record(root, name, status, key):
        root.mkdir(exist_ok=True)
        identity = {"POSCAR": dict(sha256=digest(key), bytes=100)} if key else {}
        save_task_event(
            dict(project_root=str(root), task_id=name, engine="vasp", task_family="static", backend="local"),
            action="status", result=dict(status=status, input_identity=identity,
                                         submission_uncertain=status == "unknown",
                                         scheduler_terminal_confirmed=status == "completed"),
        )

    record(project, "alias", "running", "a")
    record(project, "archive", "completed", "b")
    record(tmp_path / "other", "alias", "running", "c")
    scoped = _validation_task_lookup(project, rows)
    assert scoped["unavailable"] == {"a": "running", "b": "completed"}
    assert scoped["matches"]["a"][0]["task_id"] == "alias"
    record(project, "lost", "unknown", "c")
    record(project, "retry", "running", "b")
    record(project, "no-pin", "running", None)
    review = _validation_task_lookup(project, rows)
    assert review["unavailable"] == {"a": "running", "b": "excluded", "c": "excluded"}
    assert review["unbound"][0]["task_id"] == "no-pin"


def test_screen_static_returns_require_verified_geometry_and_settings(call, tmp_path, monkeypatch):
    import hashlib
    import json

    pytest.importorskip("pymatgen.io.vasp.inputs")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_chem_mcp_server
    from test_electronic_adsorption import xml

    def pin(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    rows, refs, paths = [], {}, {}
    for i in range(4):
        key = str(i)
        pos = tmp_path / f"{key}.vasp"
        coords = f".5 .5 {0.3 + i * 0.05}"
        pos.write_text(f"FeH\n4\n1 0 0\n0 1 0\n0 0 1\nFe H\n1 1\nDirect\n0 0 0\n{coords}\n")
        paths[key] = pos.name
        rows.append(dict(candidate_id=key, kept=i == 0, valid=None, structure_sha256=pin(pos)))
        output = tmp_path / f"{key}.xml"
        text = xml(["Fe", "H"], -i, 1).replace(".5 .5 .5", coords)
        output.write_text(text)
        refs[key] = dict(path=output.name, source_sha256=pin(output), task_id=key)

    axes = dict(periodic_boundary_flags=[True]*3, kpoints=[1]*3)
    recipe = dict(**axes, task_family="static", write=False, defer_potcar=True, prefer_vaspkit=False)
    screen = dict(
        composition="FeH", model_version="fixture", dft_settings_hash=digest(recipe),
        validity_rule="converged static", k=1, degeneracy_ev=0, sampling="stratified_srswor",
        draw=dict(seed=7, rejected_per_stratum=2), candidates=rows,
    )
    args = dict(result_rows=[], screens=[screen])
    audit = call(args)["screens"][0]
    screen.update(expected_design_sha256=audit["design_sha256"],
                  static_preview=dict(project_root=str(tmp_path), poscar_paths=paths, **axes))
    path = tmp_path / "screen.json"
    path.write_text(json.dumps(args))
    selected = audit["missing_planned_validation_ids"]
    req = dict(operation="screen_static_results_v1",
               screen_request=dict(receipt_path=str(path), expected_file_sha256=pin(path)),
               static_results=dict(evidence_kind="synthetic", samples={k: refs[k] for k in selected}))

    def review():
        result = load_chem_mcp_server().chem_compute_call_tool(dict(
            server="ml-train", tool="ml_train_evaluate_predictions", execution_mode="assist",
            arguments=dict(project_root=str(tmp_path), request=req),
        ))["result"]
        assert not result["training_executed"]
        return result["receipt"]

    budget = dict(remaining_slots=1, unavailable={})
    req["validation_follow_up"] = budget
    initial = review()
    assert not initial["audit"]["validated"]
    assert initial["validation_follow_up"]["purpose"] == "no_usable_labels"
    assert not initial["validation_follow_up"]["selected"]
    req.update(expected_settings_hash=initial["static_observations"]["observations"]["0"]["settings_hash"],
               confirmed_valid_ids=selected)
    a, b = selected[1:]
    checked = review()
    assert checked["observed_top_k_outside_kept"] == [b]
    previews = checked["observed_miss_relaxation_previews"]
    assert list(previews) == [b]
    miss = previews[b]
    assert not miss["relaxation_performed"] and not miss["submission_requested"]
    assert miss["model_version"] == "fixture" and miss["design_sha256"] == audit["design_sha256"]
    assert miss["static_source"]["xml_sha256"] == refs[b]["source_sha256"]
    assert miss["static_source"]["settings_hash"] == req["expected_settings_hash"]
    args = miss["preview_call"]["arguments"]
    assert args["task_family"] == "relax" and not args["write"] and "task_id" not in args
    assert args["poscar_path"] == str(tmp_path / paths[b])
    assert args["incar_overrides"]["ENCUT"] == 450
    compiled = load_chem_mcp_server().chem_compute_call_tool(dict(
        **miss["preview_call"], execution_mode="assist",
    ))["result"]
    assert compiled["structure_identity"]["source_sha256"] == pin(tmp_path / paths[b])
    assert compiled["deferred_inputs"] == ["POTCAR"]
    assert not Path(args["workdir"]).exists()
    follow = checked["validation_follow_up"]
    tail, = set(paths) - set(selected)
    assert follow["purpose"] == "targeted_miss_review"
    assert follow["remaining_after_plan"] == 0 and follow["selected"][0]["triggered_by"] == [b]
    assert list(follow["static_preview_calls"]) == [tail]
    assert checked["audit"]["unvalidated_ids"] == [tail]
    budget["unavailable"] = {tail: "running"}
    assert not review()["validation_follow_up"]["selected"]
    budget["unavailable"] = {}
    altered = tmp_path / refs[b]["path"]
    altered.write_text(altered.read_text().replace('name="ENMAX">450', 'name="ENMAX">520'))
    refs[b]["source_sha256"] = pin(altered)
    refs[a].update(refs["0"], task_id=a)
    partial = review()
    assert partial["blocked"] == {a: "energy_step_geometry_mismatch", b: "static_label_settings_mismatch"}
    assert partial["audit"]["validated"] == 1
    assert not partial["observed_miss_relaxation_previews"]
    assert not partial["validation_follow_up"]["selected"]
    assert partial["audit"]["design_sha256"] == audit["design_sha256"]
    assert partial["audit"]["top_k_recall"] is None
    assert pin(path) == req["screen_request"]["expected_file_sha256"]

    # Discover an aliased result via the registry, then pin the original
    # collection event across a retry of the same task number.
    from chem_compute_ops.project_task_store import save_task_event

    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    monkeypatch.delenv("CHEM_COMPUTE_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path.parent / (tmp_path.name + "-events")))
    task = dict(project_root=str(tmp_path), task_id="alias", engine="vasp", task_family="static",
                backend="remote", remote_workdir="/synthetic/fixture", workdir=str(tmp_path))
    src = tmp_path / paths["0"]
    save_task_event(task, action="status", result=dict(
        status="completed", scheduler_terminal_confirmed=True, job_id="221",
        input_identity={"POSCAR": dict(sha256=pin(src), bytes=src.stat().st_size)},
    ))
    budget["unavailable"] = "project_tasks"
    req.update(static_results=dict(evidence_kind="synthetic", result_refs={}), confirmed_valid_ids=[])
    assert not review()["audit"]["validated"]

    def collect(folder):
        folder.mkdir()
        path = folder / "vasprun.xml"
        path.write_bytes((tmp_path / refs["0"]["path"]).read_bytes())
        if folder.name == "retry":
            path.write_text(path.read_text().replace('name="ENMAX">450', 'name="ENMAX">520'))
        fact = dict(sha256=pin(path), bytes=path.stat().st_size)
        return save_task_event(task, action="collect", result=dict(
            task_id="alias", status="collected", scheduler_terminal_confirmed=True,
            output_identity={"vasprun.xml": fact}, output_origin="collected",
            vasp_collection=dict(remote_workdir=task["remote_workdir"], local_dir=str(folder),
                                 transfer_summary=dict(scope="received_payload_this_call"),
                                 collection_status="completed", expected=["vasprun.xml"],
                                 artifacts=[dict(name="vasprun.xml", local_path=str(path), **fact)]),
        ))

    old = collect(tmp_path / "old")
    match = review()["validation_follow_up"]["project_tasks"]["matches"]["0"][0]
    assert match["result_ref"] == old
    assert collect(tmp_path / "retry") != old
    req.update(confirmed_valid_ids=["0"])
    req["static_results"]["result_refs"] = {"0": old}
    resolved = review()
    assert resolved["audit"]["validated"] == 1
    assert resolved["static_observations"]["observations"]["0"]["task_id"] == "alias"
    (tmp_path / "old/vasprun.xml").write_text("changed")
    assert review()["blocked"]["0"] == "project_static_size_mismatch"
    req.update(confirmed_valid_ids=[a])
    req["static_results"]["result_refs"] = {a: old}
    assert review()["blocked"][a] == "project_static_poscar_mismatch"


def test_recorded_stratified_draw_preserves_withdrawal_and_pins_membership(call):
    rows = [
        dict(candidate_id=str(i), kept=i == 0, sampled=i < 3,
             inclusion_probability=1 if i == 0 else 0.5, valid=(i < 2) if i < 3 else None)
        for i in range(5)
    ]
    screen = dict(composition="CuN", model_version="m1", dft_settings_hash="pbe",
                  validity_rule="intact", k=1, degeneracy_ev=0,
                  sampling="stratified_srswor", candidates=rows)

    def run():
        return call(dict(result_rows=[], screens=[screen]))

    first = run()["screens"][0]
    assert first["sampling_evidence"] == "recorded_stratified_draw"
    assert first["false_elimination_rate"] == pytest.approx(2 / 3)
    screen["expected_design_sha256"] = first["design_sha256"]
    rows[1]["valid"] = None
    rows[3]["valid"] = True
    withdrawn = run()["screens"][0]
    assert withdrawn["missing_planned_validation_ids"] == ["1"]
    assert withdrawn["false_elimination_rate"] is None
    rows[1]["sampled"], rows[3]["sampled"] = False, True
    assert run()["blockers"] == ["screening_design_drift"]
    rows[1]["sampled"], rows[3]["sampled"] = True, False
    rows[1]["valid"] = True
    assert run()["screens"][0]["false_elimination_rate"] == pytest.approx(2 / 3)


def test_probability_change_requires_a_new_unseeded_design(call):
    rows = [dict(candidate_id=str(i), kept=i == 0, valid=True if i < 3 else None,
                 inclusion_probability=1 if i == 0 else 0.5) for i in range(5)]
    screen = dict(composition="CuN", model_version="m1", dft_settings_hash="pbe",
                  validity_rule="intact", k=1, degeneracy_ev=0,
                  sampling="stratified_srswor", candidates=rows)
    args = dict(result_rows=[], screens=[screen])
    report = call(args)["screens"][0]
    screen["expected_design_sha256"] = report["design_sha256"]
    rows[3]["inclusion_probability"] = 0
    assert call(args)["blockers"] == ["screening_design_drift"]
    screen.pop("expected_design_sha256")
    updated = call(args)["screens"][0]
    assert updated["false_elimination_rate"] is None
    assert updated["zero_probability_ids"] == ["3"]


def test_finite_screening_interval_against_enumerated_sampling_design():
    from collections import Counter
    from itertools import combinations, product

    from chem_compute_ml.dft_validation import _finite_interval

    kept = [1, 1, 0]
    rejected = [[1] * 3 + [0] * 5, [1] * 6 + [0] * 4]
    true_rate = 9 / 11
    # Enumerate the two independent strata with different inclusion probabilities.
    misses = 0
    draws = 0
    small = Counter(map(sum, combinations(rejected[0], 2)))
    large = Counter(map(sum, combinations(rejected[1], 5)))
    for (low, count_low), (high, count_high) in product(small.items(), large.items()):
        low_draw = [1] * low + [0] * (2 - low)
        high_draw = [1] * high + [0] * (5 - high)
        report = _finite_interval([(0, 3, kept), (1, 8, low_draw), (1, 10, high_draw)])
        draws += count_low * count_high
        if not report["lower"] <= true_rate <= report["upper"]:
            misses += count_low * count_high
    assert draws == 7056
    assert misses / draws <= 0.05

    assert _finite_interval([(0, 3, kept), (1, 9, [1] * 9)])["lower"] == pytest.approx(true_rate)
    assert _finite_interval([(0, 3, kept), (1, 10, [])])["upper"] == pytest.approx(10 / 12)


def test_wrong_start(call):
    req = plan()
    req["abc_plan"]["origins"][0]["relaxed"][0]["initial_hash"] = "different"
    assert call(req)["abc"]["structures"][-1]["status"] == "unmatched"


def test_frozen_displacements_and_failed_relaxation(call):
    req = plan()
    item = req["abc_plan"]["origins"][0]
    item["initial"]["active_mask"][1] = [0] * 3
    item["relaxed"][0]["initial_hash"] = digest(item["initial"])
    item["relaxed"][0]["geometry"] = deepcopy(item["initial"]["geometry"])
    item["relaxed"][0]["geometry"]["positions_angstrom"][1][2] += 0.3
    item["relaxed"].append(dict(status="blocked", reason="unsupported"))
    rows = call(req)["abc"]["structures"]
    assert [r["status"] for r in rows] == [
        "original",
        "incompatible",
        "proposal",
        "incompatible",
        "incompatible",
        "failed",
    ]
    assert rows[-2]["reason"] == "constraint_conflict"
    assert rows[-1]["reason"] == "unsupported"


def test_alignment(call):
    result = call(batch())
    g = result["aligned"]["frames"][0]["groups"]["coadsorbates"]
    assert g["component_mae"] == pytest.approx(1 / 3)
    assert g["vector_rmse"] == pytest.approx(2**0.5)
    assert g["near_zero_count"] == 1 and g["mean_cosine"] == -1
    assert not g["net_normal_sign_correct"]
    assert result["comparisons"][0]["dft_check"]["models"]["m2"]["top_k_recall"] == 0


@pytest.mark.parametrize("field,bad", [
    ("geometry_tolerance_angstrom", True), ("geometry_tolerance_angstrom", "0.5"),
    ("near_zero_ev_per_angstrom", True), ("normal", [False, False, True]),
    ("endpoint", "false"),
])
def test_frame_comparison_never_coerces_non_numeric_thresholds_or_vectors(call, field, bad):
    valid, invalid = batch()["aligned_frames"][:2]
    invalid[field] = bad
    invalid["comparison_group"] = "invalid"
    if field == "geometry_tolerance_angstrom":
        invalid["ml"]["geometry"]["positions_angstrom"][0][2] += 0.45
    if field == "endpoint":
        invalid["stable_substrate"] = [0]
    aligned = call(dict(result_rows=[], aligned_frames=[invalid, valid]))["aligned"]
    rejected, kept = aligned["frames"]
    assert rejected["status"] == "not_evaluated" and "groups" not in rejected
    assert kept["status"] == "aligned" and kept["groups"]["all"]["mean_cosine"] == -1


def test_surface_normal_scale_cannot_erase_force_direction(call):
    row = batch()["aligned_frames"][0]
    for scale in (1e-250, 1e250):
        row["normal"] = [0, 0, scale]
        result = call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]
        assert result["groups"]["all"]["normal_sign_n"] == 1
        assert result["groups"]["all"]["normal_sign_accuracy"] == 0


def test_cancellation_and_projection(call):
    row = batch()["aligned_frames"][0]
    row["ml"]["forces_ev_per_angstrom"] = [[0, 0, -2], [0, 0, 1], [0, 0, 1]]
    row["dft"]["forces_ev_per_angstrom"] = [[0, 0, -1], [0, 0, 2], [0, 0, -1]]
    row["ml"]["magnetic_state"] = "uncontrolled"
    row["adsorbate_indices"] = []
    result = call(dict(result_rows=[], aligned_frames=[row]))["aligned"]
    f = result["frames"][0]
    assert f["groups"]["all"]["net_normal_sign_correct"] is None
    active = f["groups"]["all"]["active"]
    assert active["net_normal_sign_correct"] is False
    assert active["normal_sign_accuracy"] == 1 and active["net_normal_error"] == -2
    assert active["ml_cancellation"] == pytest.approx(2 / 3)
    assert f["height_review"] == "no_adsorbate"
    assert result["summary"]["decision_weight"] is None
    assert not result["summary"]["eligible_for_calibration"]


def test_two_weights_disagree_on_unverified_reference(call):
    args = batch()
    args["aligned_frames"] = args["aligned_frames"][:2]
    for row in args["aligned_frames"]:
        row.update(adsorbate_indices=[1, 2], near_zero_ev_per_angstrom=0.01)
        row["ml"].pop("charge")
        row["dft"]["forces_ev_per_angstrom"][1][2] = 0.002
    args["aligned_frames"][1]["ml"]["forces_ev_per_angstrom"][2][2] = 0.12
    item = call(dict(args, compact=True))["aligned"]["summary"]["height_comparisons"][0]
    assert item["opposite_signs"] and item["reference_near_zero"]
    assert item["action"] == "retain_alternatives" and not item["reference_eligible"]
    args["aligned_frames"][1]["normal"] = [0, 0, -1]
    assert not call(args)["aligned"]["summary"]["height_comparisons"]


def test_skew_cell_active_force_projects_onto_allowed_displacement(call):
    args = batch()
    row = args["aligned_frames"][0]
    args["aligned_frames"] = [row]
    row.update(mask_basis="direct", normal=[0, 1, 0])
    row["ml"]["active_mask"] = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]
    row["dft"]["active_mask"] = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    row["ml"]["forces_ev_per_angstrom"] = [[0, 0, 0], [0, 0, 0], [3, -1, 0]]
    row["dft"]["forces_ev_per_angstrom"] = [[0, 0, 0], [1, 3, 0], [0, 0, 0]]
    frame = call(args)["aligned"]["frames"][0]
    # The only free direction is the second lattice vector, (1, 3, 0).
    assert frame["groups"]["first"]["active"]["ml_net_normal"] == pytest.approx(0)
    assert frame["groups"]["first"]["active"]["dft_net_normal"] == pytest.approx(3)
    assert frame["groups"]["first"]["active"]["net_normal_sign_correct"] is None


def test_projected_decision_and_conflicting_basis(call):
    req = batch()
    for row in req["aligned_frames"]:
        row.update(adsorbate_indices=[1, 2], mask_basis="direct")
        row["ml"]["active_mask"][2] = [1, 1, 0]
        row["dft"]["active_mask"][1] = [1, 1, 0]
        if row["ml"]["weight_ref"] == "m2":
            row["ml"]["forces_ev_per_angstrom"][2][2] = 0.5
    out = call(req)["aligned"]["summary"]
    assert len(out["retain_candidates"]) == 3
    raw, active = out["height_comparisons"][:2]
    assert raw["normal_span"] == 1.5 and active["normal_span"] == 0
    assert active["near_zero_weights"] == ["m1", "m2"]
    req["aligned_frames"][0]["ml"]["mask_basis"] = "cartesian"
    assert call(req)["aligned"]["frames"][0]["reason"] == "constraint_basis_conflict"


def test_rigid_group(call):
    args = batch()
    for row in args["aligned_frames"]:
        row.update(adsorbate_indices=[1, 2], surface_indices=[0])
    result = call(args)["aligned"]
    f = result["frames"][0]
    assert f["rigid"]["raw"]["torque_error_ev"] > 0
    assert f["rigid"]["raw"]["ml"]["normal_ev_per_angstrom"] == -1
    assert f["rigid"]["raw"]["dft"]["normal_ev_per_angstrom"] == 1
    assert f["groups"]["surface_local"]["active"]["net_normal_sign_correct"] is None
    assert f["height_review"] == "retain_alternatives"


def paired_case():
    args = batch()
    args["pair_plan"] = dict(
        holdout_metals=["Cu"], validity_rule="intact", arms={"B": "m1", "C": "m2"}
    )
    for row in args["aligned_frames"]:
        row.update(
            pair_id=row["candidate_id"],
            initial_hash=str(row["candidate_id"]) * 64,
            environment="cpu",
            acceptance_rule="relaxed",
        )
    return args


def branch_case():
    args = paired_case()
    template = plan()["abc_plan"]["origins"][0]
    args["abc_plan"] = dict(origins=[], holdout_metals=["Cu"])
    for row in args["aligned_frames"]:
        model = row["ml"]
        model["weights_sha256"] = digest(model["weight_ref"])
        initial = {key: model[key] for key in ("geometry", "active_mask")}
        row["initial_hash"] = digest(initial)
        if model["weight_ref"] != "m2":
            continue
        metadata = {
            key: row[key]
            for key in ("pair_id", "parent_id", "metal", "facet", "adsorbate", "environment",
                        "acceptance_rule")
        }
        args["abc_plan"]["origins"].append(dict(
            metadata, dft_settings_hash="pbe", initial=initial,
            adsorption=dict(adsorbate_indices=[0, 2]), height_scan=template["height_scan"],
            relaxed=[dict(model, initial_hash=row["initial_hash"],
                          trajectory=dict(identity="graph_preserved",
                                          retain_original_label=row["candidate_id"] != "0"))],
        ))
    return args


def test_skill_paired_branch_replay_through_stdio(tmp_path, monkeypatch):
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    sample = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="paired")
    assert (sample["server"], sample["tool"]) == ("mlip", "mlip_compare_model_agreement")
    case = branch_case()
    args = sample["arguments"]
    args.update(abc_plan=case["abc_plan"], aligned_frames=case["aligned_frames"])
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    requests = count(2)

    def invoke(name, data):
        return call_mcp_tool(process, name, data, next(requests))

    def compare():
        reply = invoke("chem_compute_call_tool", sample)
        assert reply["handler_executed"]
        return reply["result"]

    try:
        initialize_mcp(process)
        servers = invoke("chem_compute_list_servers", {"compact": True})
        assert "mlip" in servers["servers"]
        catalog = invoke("chem_compute_list_tools", dict(server="mlip", tool=sample["tool"], detail="full"))
        assert catalog["tools"][0]["inputSchema"]["properties"]["pair_plan"]["type"] == "object"
        assert "budget_comparisons" in catalog["tools"][0]["inputSchema"]["properties"]["pair_plan"]["properties"]
        diagnostic = skill_example(
            "chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="active_projection"
        )
        assert diagnostic["server"] == "mlip" and diagnostic["tool"] == sample["tool"]
        result = invoke("chem_compute_call_tool", diagnostic)["result"]
        active, = result["aligned"]["frames"]
        assert not result["comparisons"] and active["reason"] == "ranking_requires_raw_vectors"
        assert active["groups"]["all"]["active"]["ml_net_normal"] == pytest.approx(0.1)
        assert not active["raw_forces_available"]
        diagnostic["arguments"]["aligned_frames"][0]["ml"]["forces_ev_per_angstrom"][0][2] = 5
        rejected, = invoke("chem_compute_call_tool", diagnostic)["result"]["aligned"]["frames"]
        assert rejected["reason"] == "ml_active_force_outside_allowed_subspace"
        assert "groups" not in rejected
        pending = [r for r in args["aligned_frames"] if r["candidate_id"] == "1"]
        refs = [row.pop("dft") for row in pending]
        for row in pending:
            row["reference_pending"] = True
        branches = compare()["abc"]
        args["pair_plan"]["abc_structures_sha256"] = branches["structures_sha256"]
        first = compare()["aligned"]
        screen = first["screening"][0]
        assert tuple(screen["branch_links"]["0"]["retain_reasons"]) == (
            "endpoint_identity_or_coordination_review",
        )
        assert screen["retained_count"] == 2
        assert screen["false_elimination_bounds"]["upper"] == pytest.approx(1 / 3)
        assert screen["budget_comparison"]["budgets"][0]["top_k_recall"] is None
        assert screen["budget_comparison"]["required_review_candidates"] == ["0"]
        assert screen["budget_comparison"]["first_review_and_target_budget"] is None
        args["pair_plan"]["expected_design_sha256"] = {"CuNO": {"C": screen["design_sha256"]}}
        for row, reference in zip(pending, refs, strict=True):
            row["dft"] = reference
        result = compare()["aligned"]
        assert result["screening"][0]["status"] == "census"
        assert result["screening"][0]["design_pinned"]
        audit = result["screening"][0]
        assert len({r["screen_sha256"] for r in result["paired"]["runs"]}) == 1
        assert result["paired"]["runs"][0]["screen_sha256"] == digest(audit)
        costs = args["pair_plan"]["budget_comparisons"]["CuNO"]["C"]["candidate_costs"]
        costs["1"] = 1.5
        drift = compare()
        assert any(item.get("detail") == "screening_design_drift" for item in drift["issues"])
        costs["1"] = 2
        assert compare()["aligned"]["screening"][0]["design_pinned"]
        assert result["paired"]["runs"][0]["branch_evidence"]["structure_sha256"]
        external = invoke("chem_compute_campaign_evidence_matrix", {"paired": result["paired"]})
        assert external["paired"]["missing"]
        frames = args["aligned_frames"]
        args["aligned_frames"] = [row for row in frames if row["candidate_id"] == "0"]
        args["pair_plan"].pop("expected_design_sha256")
        args["pair_plan"].pop("budget_comparisons")
        single = compare()["aligned"]["screening"][0]
        assert single["total"] == 1 and single["retained_count"] == 1
        args["aligned_frames"] = frames
        args["pair_plan"]["abc_structures_sha256"] = "0" * 64
        mismatch = compare()
        assert any(item.get("detail") == "paired_abc_structure_digest_mismatch"
                   for item in mismatch["issues"])
        origin = args["abc_plan"]["origins"][-1]
        origin["endpoint_pose_limits"] = {"orientation_change_deg": 20}
        origin["relaxed"][0]["trajectory"]["orientation_change_deg"] = 25
        posed = compare()["abc"]
        endpoint = next(row for row in posed["structures"]
                        if row["arm"] == "C" and row["pair_id"] == origin["pair_id"])
        assert endpoint["endpoint_evidence"]["retain_as_alternative"]
        assert endpoint["endpoint_evidence"]["pose_changes"]["orientation_change_deg"]["exceeds_limit"]
        from test_mlp_dynamics import analytic_segment, settings

        candidate = analytic_segment(settings(), 3)["relabel_candidates"][0]
        delta = candidate["geometry"]["positions_angstrom"][1][0] - 2.3
        forces = [[0.0, 0.0, 0.0], [-1.5 * delta, 0.0, 0.0]]
        energy = candidate["prediction"]["energy_ev"]
        label = dict(
            frame_id=candidate["candidate_id"], parent_id=candidate["parent_id"],
            trajectory_id=candidate["trajectory_id"], split="test", geometry=candidate["geometry"],
            energy=energy, energy_unit="eV", forces=forces, force_unit="eV/angstrom", force_basis="raw",
            source=dict(evidence_kind="synthetic", source_ref="harmonic", source_sha256=digest(candidate),
                        source_frame_index=candidate["step"], source_version="analytic.v1",
                        method_ref="harmonic", energy_reference="pair_minimum",
                        energy_kind="total_energy", electronic_converged=True),
        )
        bundle = dict(
            candidate=candidate, label=label,
            state=dict(active_mask=[[False] * 3, [True] * 3], charge=0, magnetic_state="nonmagnetic"),
            score=dict(model_sha256=candidate["model_sha256"], record=dict(
                status="ok", energy_ev=energy, forces_ev_per_angstrom=forces,
                model_sha256=candidate["model_sha256"],
                ordered_geometry_sha256=label_digest(MlpGeometry.model_validate(candidate["geometry"]).model_dump(mode="json")),
                geometry_sha256=candidate["geometry_sha256"])),
        )
        trajectory = dict(
            comparison_group="harmonic", candidate_id=candidate["candidate_id"],
            trajectory_reference=dict(bundle, expected_sha256=digest(bundle)), atom_map=[0, 1],
            near_zero_ev_per_angstrom=0.01, normal=[1, 0, 0], geometry_tolerance_angstrom=1e-6,
        )
        sample["arguments"] = dict(result_rows=[], aligned_frames=[trajectory])
        observation = compare()["aligned"]["frames"][0]
        assert observation["geometry_checked"] and observation["reason"] == "unverified_magnetic_state"
        assert observation["groups"]["all"]["vector_rmse"] == pytest.approx(0)
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_paired_export(call):
    from _mcp_router_helpers import load_mcp_module

    args = paired_case()
    result = call(args)
    plan = result["aligned"]["paired"]
    assert len(plan["origins"]) == 3 and len(plan["runs"]) == 6
    assert all(len(r["evidence_sha256"]) == 64 and "accepted" not in r for r in plan["runs"])
    assert [r["false_elimination_rate"] for r in plan["runs"] if r["arm"] == "B"] == [0, 1, 1]
    assert plan["runs"][0]["pool_false_elimination_rate"] == pytest.approx(2 / 3)
    assert plan["closed"] is False
    matrix = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix(
        {"paired": plan, "validation": {}, "efficiency": {}}
    )
    assert len(matrix["paired"]["missing"]) == 3
    args["aligned_frames"][0]["ml"]["magnetic_state"] = "uncontrolled"
    assert not call(args)["aligned"]["paired"]["runs"]


@pytest.mark.parametrize(
    "energies,tolerance,expected",
    [
        ([-10, -9.995, -9.982], 0.005, ["0", "1"]),
        ([-1.205, -1.2, -1.187], 0.005, ["0", "1"]),
        ([-1.205, -1.1999999999999997, -1.187], 0.005, ["0"]),
        ([-10, -9.999999999999998, -9.982], 0, ["0"]),
        ([-10, -10, -9.982], 0, ["0", "1"]),
    ],
)
def test_paired_tie_cutoff_matches_model_dft_and_screen(call, energies, tolerance, expected):
    args = paired_case()
    args.update(top_k=1, tie_tolerance_ev=tolerance)
    for row in args["aligned_frames"]:
        i = int(row["candidate_id"])
        row["dft"]["energy_ev"] = energies[i]
        row["ml"]["energy_ev"] = energies[i] if row["ml"]["weight_ref"] == "m1" else [20, 21, 22][i]
    result = call(args)
    comparison = result["comparisons"][0]
    assert comparison["dft_check"]["dft_top_k"] == expected
    models = comparison["model_comparisons"]
    assert models["m1"]["top_k_candidate_ids_including_boundary_ties"] == expected
    assert models["m1"]["ranking"]["1"]["is_tied"] == ("1" in expected)
    assert models["m1"]["ranking"]["1"]["relative_energy_ev"] == energies[1] - energies[0]
    assert models["m2"]["top_k_candidate_ids_including_boundary_ties"] == ["0"]
    assert len(result["aligned"]["screening"]) == 2
    for audit in result["aligned"]["screening"]:
        assert audit["target_ids"] == expected
    checks = comparison["dft_check"]["models"]
    assert checks["m2"]["top_k_recall"] == 1 / len(expected)
    assert checks["m1"]["facet_strata"][0]["retrospective_screen"]["selected_including_ties"] == len(expected)
    assert checks["m2"]["facet_strata"][0]["retrospective_screen"]["dft_top_k_recall"] == 1 / len(expected)


@pytest.mark.parametrize("k,guaranteed", [(1, 0), (2, 2)])
def test_partial_screen_keeps_reported_decimal_ties_in_recall_bounds(call, k, guaranteed):
    screen = dict(
        composition="CuN", model_version="m1", dft_settings_hash="pbe",
        validity_rule="intact", k=k, degeneracy_ev=0.005,
        candidates=[
            dict(candidate_id="0", kept=True, valid=True, dft_ev=-1.205),
            dict(candidate_id="1", kept=False, valid=True, dft_ev=-1.200),
            dict(candidate_id="2", kept=False, valid=None),
        ],
    )
    report = call(dict(result_rows=[], screens=[screen]))["screens"][0]
    bounds = report["top_k_recall_bounds"]
    assert bounds["guaranteed_targets"] == guaranteed
    assert bounds["possible_targets"] == 3


def test_near_degeneracy_uses_kth_energy_in_both_screen_and_comparison(call):
    args = paired_case()
    args.update(top_k=2, tie_tolerance_ev=0.1)
    for row in args["aligned_frames"]:
        energy = [0.0, 0.08, 0.16][int(row["candidate_id"])]
        row["ml"]["energy_ev"] = row["dft"]["energy_ev"] = energy
    result = call(args)
    comparison = result["comparisons"][0]
    assert comparison["dft_check"]["dft_top_k"] == ["0", "1", "2"]
    assert comparison["model_comparisons"]["m1"]["top_k_candidate_ids_including_boundary_ties"] == [
        "0", "1", "2",
    ]
    audit = result["aligned"]["screening"][0]
    assert audit["target_ids"] == ["0", "1", "2"] and audit["top_k_recall"] == 1


def test_skill_screen_page_through_stdio(tmp_path, monkeypatch):
    import json
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    sample = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="screen_page")
    screen = sample["arguments"]["screens"][0]
    screen["candidates"] = [
        dict(candidate_id=f"c{i:04d}", kept=i < 2, valid=True if i < 2 else None,
             first_rejected_stage=None if i < 2 else "geometry" if i < 502 else "energy")
        for i in range(1000)
    ]
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    sequence = count(2)

    def tool(name, args):
        return call_mcp_tool(process, name, args, next(sequence))

    def run():
        response = tool("chem_compute_call_tool", sample)
        assert response["handler_executed"]
        return response["result"]

    try:
        initialize_mcp(process)
        assert "mlip" in tool("chem_compute_list_servers", {"compact": True})["servers"]
        schema = tool("chem_compute_list_tools", dict(server="mlip", tool=sample["tool"], detail="full"))
        assert schema["tools"][0]["inputSchema"]["properties"]["screens"]["type"] == "array"
        summary = run()["screens"][0]
        assert summary["total"] == 1000 and summary["stage_counts"] == dict(geometry=500, energy=498)
        assert summary["unvalidated_count"] == 998 and summary["draw_count"] == 4
        pin = summary["detail_page"]["sha256"]
        screen["detail_page"] = dict(limit=8, offset=992, expected_sha256=pin)
        page = run()["screens"][0]["detail_page"]
        assert [row["candidate_id"] for row in page["candidates"]] == [f"c{i:04d}" for i in range(992, 1000)]
        assert page["next_offset"] is None
        assert all(row["design_inclusion_probability"] == pytest.approx(2 / 498)
                   for row in page["candidates"])
        screen.pop("detail_page")
        full = run()["screens"][0]
        assert len(json.dumps(summary)) < len(json.dumps(full)) / 3
        assert summary["false_elimination_bounds"] == full["false_elimination_bounds"]
        assert {item["first_rejected_stage"] for item in full["draw"]} == {"geometry", "energy"}
        for index, item in enumerate(full["draw"]):
            screen["candidates"][int(item["candidate_id"][1:])]["valid"] = index % 2 == 0
        screen["expected_design_sha256"] = full["design_sha256"]
        screen["detail_page"] = dict(limit=0, expected_sha256=pin)
        assert "screen_detail_population_changed" in run()["blockers"]
        screen["detail_page"].pop("expected_sha256")
        estimate = run()["screens"][0]
        assert estimate["design_pinned"] and estimate["status"] == "stratified_estimate"
        assert estimate["false_elimination_rate"] == pytest.approx(499 / 501)
        assert estimate["false_elimination_interval"]["lower"] < 499 / 501
        screen["candidates"][60]["inclusion_probability"] = 0
        blocked = run()["screens"][0]
        assert blocked["false_elimination_rate"] is None
        assert "zero_inclusion_probability" in blocked["limitations"]
        screen.pop("draw")
        screen.pop("expected_design_sha256")
        selected = {row["candidate_id"] for row in full["draw"]}
        for row in screen["candidates"]:
            stage = row["first_rejected_stage"]
            row["sampled"] = row["kept"] or row["candidate_id"] in selected
            row["inclusion_probability"] = 1 if row["kept"] else 2 / (500 if stage == "geometry" else 498)
        recorded = run()["screens"][0]
        assert recorded["sampling_evidence"] == "recorded_stratified_draw"
        assert recorded["false_elimination_rate"] == pytest.approx(estimate["false_elimination_rate"])
        screen["expected_design_sha256"] = recorded["design_sha256"]
        withdrawn = next(row for row in screen["candidates"] if row["candidate_id"] in selected)
        label = withdrawn["valid"]
        withdrawn["valid"] = None
        missing = run()["screens"][0]
        assert missing["missing_planned_validation_count"] == 1 and missing["false_elimination_rate"] is None
        withdrawn["valid"] = label
        assert run()["screens"][0]["design_pinned"]
        screen.pop("expected_design_sha256")
        screen.pop("selection_stages")
        screen["sampling"] = "independent_bernoulli"
        screen["candidates"] = [
            dict(candidate_id="a", kept=True, valid=True, inclusion_probability=1, sampled=True),
            dict(candidate_id="b", kept=False, valid=True, inclusion_probability=0.25, sampled=True),
            dict(candidate_id="c", kept=False, valid=False, inclusion_probability=0.75, sampled=True),
            dict(candidate_id="d", kept=False, valid=None, inclusion_probability=0.5, sampled=False,
                 stratum="unobserved"),
        ]
        weighted = run()["screens"][0]
        assert weighted["false_elimination_rate"] == pytest.approx(4 / 5)
        assert weighted["top_k_recall"] is None
        assert weighted["false_elimination_interval"]["lower"] == pytest.approx(1 / 2)
        assert weighted["false_elimination_interval"]["upper"] == pytest.approx(2 / 3)
        assert "some_strata_have_no_observed_draw" in weighted["limitations"]
        unobserved = next(s for s in weighted["strata"] if s["stratum"] == "unobserved")
        assert (unobserved["population"], unobserved["sampled"], unobserved["valid_total_interval"]) == (
            1, 0, [0, 1],
        )
        screen["expected_design_sha256"] = weighted["design_sha256"]
        screen["candidates"][1]["valid"] = None
        pending = run()["screens"][0]
        assert pending["missing_planned_validation_count"] == 1
        assert pending["false_elimination_rate"] is None
        screen["candidates"][1]["valid"] = True
        screen["candidates"][3]["inclusion_probability"] = 0.6
        assert "screening_design_drift" in run()["blockers"]
        screen.pop("expected_design_sha256")
        screen["candidates"][3]["inclusion_probability"] = 1e-320
        invalid_weights = run()["screens"][0]
        assert "probability_weights_not_finite" in invalid_weights["limitations"]
        assert invalid_weights["false_elimination_rate"] is None
        screen["candidates"][3]["inclusion_probability"] = 0
        no_coverage = run()["screens"][0]
        assert no_coverage["zero_probability_count"] == 1
        assert no_coverage["false_elimination_rate"] is None
        screen.pop("sampling")
        for row in screen["candidates"]:
            row.pop("inclusion_probability")
            row.pop("sampled")
        screen["candidates"][0].update(dft_ev=-0.002, structure_sha256="b" * 64)
        screen["candidates"][1]["dft_ev"] = -0.001
        screen["candidates"].append(dict(
            candidate_id="alias", duplicate_of="a", structure_sha256="b" * 64, kept=False,
        ))
        unique = run()["screens"][0]
        assert unique["input_count"] == 5 and unique["total"] == 4
        assert unique["duplicates_removed"] == 1
        assert unique["top_k_recall_bounds"]["lower"] == pytest.approx(1 / 3)
        screen["candidates"][-1]["structure_sha256"] = "a" * 64
        assert run()["blockers"] == ["incompatible_screening_duplicate"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_skill_atomic_page_through_stdio(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from chem_compute_ml.atomic_results import write_atomic_results

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    request = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="atomic_page")
    assert (request["server"], request["tool"]) == ("mlip", "mlip_compare_model_agreement")
    numbers = np.arange(512 * 3, dtype=float).reshape(-1, 3)
    frame = dict(
        candidate_id="fixture", geometry=dict(species=["Cu"] * 512, positions_angstrom=numbers),
        forces_ev_per_angstrom=numbers / 2, active_forces_ev_per_angstrom=numbers / 3,
    )
    archive = write_atomic_results((frame for _ in range(2048)), tmp_path)
    assert archive["total"] == 1_048_576
    page = request["arguments"]["atomic_detail_page"]
    page.update(sha256=archive["sha256"], index_sha256=archive["index_sha256"], offset=4095)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    })
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert request["server"] in servers["servers"]
        catalog = call_mcp_tool(process, "chem_compute_list_tools",
            dict(server=request["server"], tool=request["tool"], detail="full"), 3)
        assert "atomic_detail_page" in catalog["tools"][0]["inputSchema"]["properties"]
        reply = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert reply["total"] == 1_048_576 and reply["next_offset"] == 4097
        assert reply["integrity_scope"] == "requested_blocks"
        assert reply["positions_angstrom"] == numbers[[511, 0]].tolist()
        assert reply["active_forces_ev_per_angstrom"] == (numbers[[511, 0]] / 3).tolist()
        path = tmp_path / f"mlip-atoms-{archive['sha256']}.bin"
        with path.open("r+b") as stream:
            stream.seek(4096 * 72)
            stream.write(b"bad")
        blocked = call_mcp_tool(process, "chem_compute_call_tool", request, 5)["result"]
        assert blocked["blockers"] == ["atomic_archive_block_digest_mismatch"]
        with path.open("r+b") as stream:
            stream.truncate(72)
        blocked = call_mcp_tool(process, "chem_compute_call_tool", request, 6)["result"]
        assert blocked["blockers"] == ["atomic_archive_digest_mismatch"]
        with ThreadPoolExecutor(max_workers=2) as writers:
            repairs = [writers.submit(write_atomic_results, (frame for _ in range(2048)), tmp_path)
                       for _ in range(2)]
            assert all(repair.result()["sha256"] == archive["sha256"] for repair in repairs)
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 7)["result"] == reply
        index = tmp_path / f"mlip-atoms-index-{archive['index_sha256']}.json"
        index.write_bytes(b"{}")
        blocked = call_mcp_tool(process, "chem_compute_call_tool", request, 8)["result"]
        assert blocked["blockers"] == ["atomic_archive_index_digest_mismatch"]
        assert write_atomic_results((frame for _ in range(2048)), tmp_path) == archive
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 9)["result"] == reply
        page["candidate_id"] = "fixture"
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 10)["result"]["blockers"] == [
            "atomic_archive_candidate_missing_or_ambiguous",
        ]
        single = write_atomic_results([frame, dict(frame, candidate_id="changed")], tmp_path)
        page.update(sha256=single["sha256"], index_sha256=single["index_sha256"],
                    candidate_id="changed", offset=511)
        by_frame = call_mcp_tool(process, "chem_compute_call_tool", request, 11)["result"]
        assert by_frame["archive_offset"] == 1023 and by_frame["next_offset"] is None
        assert by_frame["positions_angstrom"] == numbers[511:].tolist()
        delta = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="atomic_delta")
        changed = write_atomic_results([
            frame, dict(frame, candidate_id="changed", forces_ev_per_angstrom=numbers / 4),
        ], tmp_path)
        args = delta["arguments"]["atomic_delta_page"]
        for side, receipt in [("previous", single), ("current", changed)]:
            args[side] = {key: receipt[key] for key in ("sha256", "index_sha256")}
        result = call_mcp_tool(process, "chem_compute_call_tool", delta, 12)["result"]
        assert result["changed_count"] == 1 and result["changes"][0]["candidate_id"] == "changed"
        args["limit"] = 0
        counts = call_mcp_tool(process, "chem_compute_call_tool", delta, 13)["result"]
        assert counts["changed_count"] == 1 and counts["changes"] == []
        args["current"]["index_sha256"] = single["index_sha256"]
        rejected = call_mcp_tool(process, "chem_compute_call_tool", delta, 14)["result"]
        assert rejected["blockers"] == ["atomic_archive_index_binding_mismatch"]
        trimmed = {**frame, "geometry": dict(species=["Cu"] * 511, positions_angstrom=numbers[:-1]),
                   "forces_ev_per_angstrom": numbers[:-1] / 2, "active_forces_ev_per_angstrom": numbers[:-1] / 3}
        straddled = write_atomic_results([trimmed] * 8 + [frame], tmp_path)
        page.pop("candidate_id")
        page.update(sha256=straddled["sha256"], index_sha256=straddled["index_sha256"], offset=4095)
        across_blocks = call_mcp_tool(process, "chem_compute_call_tool", request, 15)["result"]
        assert across_blocks["positions_angstrom"] == numbers[7:9].tolist()
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_skill_budget_comparison_through_stdio(tmp_path, monkeypatch):
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    request = skill_example("chem-ml-real-compute-runbook", "mlip_compare_model_agreement", case="budget")
    screen = request["arguments"]["screens"][0]
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    sequence = count(2)

    def call_tool(name, arguments):
        return call_mcp_tool(process, name, arguments, next(sequence))

    def run():
        return call_tool("chem_compute_call_tool", request)["result"]

    try:
        initialize_mcp(process)
        assert "mlip" in call_tool("chem_compute_list_servers", {"compact": True})["servers"]
        schema = call_tool("chem_compute_list_tools", dict(server="mlip", tool=request["tool"], detail="full"))
        assert "budget_comparison" in schema["tools"][0]["inputSchema"]["properties"]["screens"]["description"]
        partial = run()["screens"][0]["budget_comparison"]
        low, high = partial["budgets"]
        assert low["retained_count"] == 1 and high["retained_count"] == 2
        assert low["cost_used"] == 1 and high["cost_used"] == 3
        assert high["top_k_recall"] is None
        assert partial["paired_changes"][0]["false_elimination_reduction_bounds"] == [1 / 3, 1 / 2]
        gain = partial["paired_changes"][0]["top_k_recall_gain_bounds"]
        assert (gain["lower"], gain["upper"]) == (0, 1)
        assert partial["strata"]["uncovered"]["labelled"] == 0
        screen["expected_design_sha256"] = run()["screens"][0]["design_sha256"]
        screen["candidates"][2].update(valid=True, dft_ev=-0.02)
        observed = run()["screens"][0]
        exact = observed["budget_comparison"]
        assert [row["top_k_recall"] for row in exact["budgets"]] == [0, 0.5]
        assert exact["paired_changes"][0]["false_elimination_reduction"] == pytest.approx(1 / 3)
        assert exact["first_target_budget"] == 3
        screen["budget_comparison"]["priority"].reverse()
        assert run()["blockers"] == ["screening_design_drift"]
    finally:
        process.terminate()
        process.communicate(timeout=10)


def test_coadsorbate_rigid_groups_and_parent_force_difference(call):
    args = batch()
    for row in args["aligned_frames"]:
        row.update(adsorbate_indices=[1, 2], rigid_groups={"N": [1], "O": [2]},
                   force_error_limit_ev_per_angstrom=1.5)
        if row["ml"]["weight_ref"] == "m2":
            row["ml"]["forces_ev_per_angstrom"][2] = [0, 0, 1]
    result = call(args)
    panels = result["aligned"]["summary"]["force_partition_comparisons"]
    assert len(panels) == 3 and panels[0]["reference_eligible"]
    assert panels[0]["partitions"]["first"]["raw"]["m1"]["net_normal_ev_per_angstrom"] == -1
    changed = deepcopy(args)
    changed["aligned_frames"][1]["groups"]["first"] = [2]
    assert call(changed)["aligned"]["summary"]["incompatible_force_panels"][0]["candidate_id"] == "0"
    observation_request = deepcopy(args)
    for row in observation_request["aligned_frames"]:
        row["dft"].update(label_scope="observation", converged=False)
    observed = call(observation_request)["aligned"]["summary"]
    assert len(observed["force_partition_comparisons"]) == 3
    assert not any(panel["reference_eligible"] for panel in observed["force_partition_comparisons"])
    assert observed["qualification"]["comparable"] == 0
    observation = result["aligned"]["frames"][0]
    assert observation["rigid_groups"]["N"]["raw"]["ml"]["normal_ev_per_angstrom"] == -1
    assert observation["rigid_groups"]["O"]["raw"]["ml"]["normal_ev_per_angstrom"] == 0
    assert observation["force_outliers"]["dft_indices"] == [1]
    paired = result["comparisons"][0]["dft_check"]["paired_parent_force_differences"][0]
    assert paired["parents"] == 3
    assert paired["parent_mean_t95"] == pytest.approx([-2 / 3**0.5] * 2)
    args["aligned_frames"][0]["rigid_groups"]["O"] = [1, 2]
    assert call(args)["aligned"]["frames"][0]["reason"] == "rigid_groups_must_partition_adsorbate"


def test_shared_lateral_force_errors_retain_candidates_without_preselection_leakage(call):
    args = batch()
    for row in args["aligned_frames"]:
        i = int(row["candidate_id"])
        row["dft"]["geometry"]["positions_angstrom"][1][2] = 2 + .2 * i
        row["ml"]["geometry"]["positions_angstrom"][2][2] = 2 + .2 * i
        # ML order O,Cu,N; DFT order Cu,N,O. Opposite lateral errors cancel.
        x = (1 if i == 0 or row["ml"]["weight_ref"] == "m1" else -1) if i < 2 else .01
        row["ml"].update(energy_ev=2-i, forces_ev_per_angstrom=[[-x, 0, 0], [0, 0, 0], [x, 0, 1]])
        row.update(adsorbate_indices=[1, 2], force_error_limit_ev_per_angstrom=.2)
    result = call(dict(args, compact=True))
    screen = result["comparisons"][0]
    assert screen["dft_check"]["missed_by_all_models"] == ["0"]
    assert "0" not in screen["dft_review"]["candidate_ids"]
    frames = result["aligned"]["frames"]
    assert all(r["height_review"] == "scan_required" for r in frames)
    assert [r["force_outliers"]["dft_indices"] for r in frames] == [[1, 2]] * 4 + [[], []]
    assert result["aligned"]["summary"]["retain_candidates"] == [
        dict(comparison_group="CuNO", candidate_id=i) for i in ("0", "1")
    ]


def test_coadsorbate_reversal_survives_same_sign_total_and_compact_output(call):
    row = batch()["aligned_frames"][0]
    row.update(adsorbate_indices=[1, 2], rigid_groups={"N": [1], "O": [2]})
    row["dft"]["forces_ev_per_angstrom"][2] = [0, 0, -2]
    row["ml"]["forces_ev_per_angstrom"][0] = [0, 0, 1]
    row["ml"]["forces_ev_per_angstrom"][2] = [0, 0, -2]
    aligned = call(dict(result_rows=[], aligned_frames=[row], compact=True))["aligned"]
    assert aligned["frames"][0]["height_review"] == "retain_alternatives"
    assert aligned["summary"]["retain_candidates"] == [dict(comparison_group="CuNO", candidate_id="0")]
    reversals = aligned["summary"]["net_reversals"]
    assert {part["fragment"] for part in reversals if "fragment" in part} == {"N", "O"}
    assert not any(part.get("group") == "adsorbate" for part in reversals)


def test_pair_cost_attempts_are_separated_by_hardware_and_terminal_state(call):
    args = plan()
    origin = args["abc_plan"]["origins"][0]
    origin["rotation_group"] = "rotation-family"
    frozen = call(args)["abc"]["paired"]["origins"][0]
    args["abc_plan"]["attempts"] = [
        dict(frozen, arm="A", system_id="direct", attempt=1, hardware="cpu-1",
             state="COMPLETED", accepted=True, dft_core_hours=3.0,
             endpoint_identity="intact", identity_retained=True),
        dict(frozen, arm="B", system_id="scan", attempt=1, hardware="cpu-1",
             state="COMPLETED", accepted=False, dft_core_hours=2.0,
             endpoint_identity="desorbed", identity_retained=False),
        dict(frozen, arm="C", system_id="relaxed", attempt=1, hardware="cpu-2",
             state="CANCELED", dft_core_hours=0.5),
        dict(frozen, arm="C", system_id="relaxed", attempt=2, hardware="cpu-2",
             state="RUNNING", dft_core_hours=1.0),
    ]
    abc = call(args)["abc"]
    base, scan, treatment = abc["observed_cost_strata"]
    assert base["final_states"] == {"COMPLETED": 1}
    assert scan["observed_core_hours"] == 2
    assert (treatment["hardware"], treatment["retries"], treatment["observed_core_hours"]) == (
        "cpu-2", 1, 1.5,
    )
    assert treatment["final_states"] == {"RUNNING": 1} and abc["closed"] is False
    original, desorbed, censored = abc["observed_outcomes"]
    assert original["endpoint_identity"] == "intact" and original["accepted"]
    assert desorbed["endpoint_identity"] == "desorbed" and not desorbed["accepted"]
    assert censored["right_censored"] and not censored["cost_complete"]
    assert censored["final_attempt"] == 2 and censored["endpoint_identity"] is None
    args["abc_plan"]["attempts"][-1]["endpoint_identity"] = "premature"
    assert "invalid_attempt_endpoint_identity" in call(args)["blockers"]
    del args["abc_plan"]["attempts"][-1]["endpoint_identity"]
    args["abc_plan"]["attempts"][-1]["hardware"] = "different"
    assert "unmatched_or_incomplete_attempt_history" in call(args)["blockers"]
    args["abc_plan"]["attempts"] = []
    alternate = deepcopy(origin)
    alternate.update(pair_id="outside", parent_id="other", metal="Ag")
    alternate["initial"]["geometry"]["positions_angstrom"][1][2] += 0.03
    args["abc_plan"]["origins"].append(alternate)
    assert "parent_or_geometry_leakage" in call(args)["blockers"]


@pytest.mark.parametrize("side", ["ml", "dft", "frame"])
def test_energy_units_do_not_corrupt_ranks_or_remove_force_checks(call, side):
    args = batch()
    frames = args["aligned_frames"]
    valid = [dict(deepcopy(row), comparison_group="untouched") for row in frames]
    row = frames[0]
    (row if side == "frame" else row[side])["energy_unit"] = "Ha"
    frames.extend(valid)
    result = call(args)
    assert result["status"] == "partial"
    assert result["aligned"]["excluded_groups"] == ["CuNO"]
    assert [r["comparison_group"] for r in result["comparisons"]] == ["untouched"]
    limited = result["aligned"]["frames"][0]
    assert limited["status"] == "force_only" and limited["reason"] == "energy_unit_conflict"
    assert limited["groups"]["all"]["mean_cosine"] == -1


def test_direct_energy_ranking_cannot_silently_drop_a_conflicting_unit(call):
    rows = [
        dict(candidate_id=str(i), comparison_group=group, model=model, status="ok",
             energy_ev=float(i), energy_units="eV")
        for group in ("good", "bad") for i in range(3) for model in ("m1", "m2")
    ]
    rows[-1]["energy_unit"] = "eV/atom"
    result = call(dict(result_rows=rows))
    assert [item["comparison_group"] for item in result["comparisons"]] == ["good"]
    assert any(item["reason"] == "energy_unit_conflict" and item["comparison_group"] == "bad"
               for item in result["issues"])
    rows[-1].pop("energy_unit")
    rows[-1]["energy_ev"] = 1e308
    rows[-3]["energy_ev"] = -1e308
    overflow = call(dict(result_rows=rows))
    assert [item["comparison_group"] for item in overflow["comparisons"]] == ["good"]
    assert any(item["reason"] == "nonfinite_relative_energy" for item in overflow["issues"])


def test_paired_energy_reference_is_bound_to_screen_design(call):
    args = paired_case()
    for row in args["aligned_frames"]:
        row["dft"].update(energy_kind="free_energy", energy_reference="cell")
    def binding():
        return [item["design_sha256"] for item in call(args)["aligned"]["screening"]]
    before = binding()
    assert before
    for row in args["aligned_frames"]:
        row["dft"]["energy_reference"] = "atom"
    assert binding() != before
    args["pair_plan"]["energy_unit"] = "Ha"
    assert any(r.get("detail") == "energy_unit_conflict" for r in call(args)["issues"])
    args.pop("aligned_frames")
    assert any(r.get("detail") == "pair_plan_requires_aligned_frames" for r in call(args)["issues"])


def test_energy_conventions_within_a_model_must_match_before_ranking(call):
    args = batch()
    for r in args["aligned_frames"]:
        r["ml"].update(energy_kind="total_energy", energy_reference=r["ml"]["weight_ref"])
    assert call(args)["status"] == "ok"
    args["aligned_frames"][-1]["ml"]["energy_reference"] = "per_atom"
    mixed = call(args)
    assert not mixed["comparisons"] and mixed["aligned"]["excluded_groups"] == ["CuNO"]
    assert mixed["aligned"]["frames"][-1]["reason"] == "mixed_ml_energy_conventions"
    assert "groups" in mixed["aligned"]["frames"][-1]
    rows = [dict(r["ml"], model=r["ml"]["weight_ref"], status="ok",
                 comparison_group="bulk", candidate_id=r["candidate_id"]) for r in args["aligned_frames"]]
    raw = call(dict(result_rows=rows))
    assert not raw["comparisons"]
    assert any(i["reason"] == "mixed_ml_energy_conventions" for i in raw["issues"])


def test_endpoint_energy_conventions_are_independent_of_structure_scores(call):
    from chem_compute_ml.dft_validation import validate_predictions

    def scores(row):
        frames = [row]
        return (call(dict(result_rows=[], aligned_frames=frames))["aligned"]["frames"][0],
                validate_predictions({"frames": frames})["frames"][0])

    base = batch()["aligned_frames"][0]
    base.update(endpoint=True, stable_substrate=[0])
    base["ml"].update(dft_settings_hash="pbe", dft_single_point_ev=1.0, site="top",
                      energy_kind="free_energy", energy_reference="cell")
    base["dft"].update(energy_ev=.2, independent_label=True, site="bridge",
                       energy_kind="free_energy", energy_reference="cell")
    for frame in scores(base):
        assert frame["dft_relaxation_drop_ev"] == pytest.approx(.8)
    distinct = deepcopy(base)
    distinct["ml"].update(energy_kind="model_energy", dft_energy_kind="free_energy",
                          dft_energy_reference="cell", dft_energy_unit="eV")
    for frame in scores(distinct):
        assert frame["dft_relaxation_drop_ev"] == pytest.approx(.8)
    distinct["ml"]["dft_energy_unit"] = "Ha"
    for frame in scores(distinct):
        assert frame["dft_relaxation_drop_issue"] == "energy_unit_conflict"
    for changes, issue in [
        (dict(energy_unit="Ha"), "energy_unit_conflict"),
        (dict(energy_units="meV"), "energy_unit_conflict"),
        (dict(energy_kind="sigma_zero_energy"), "mixed_dft_energy_conventions"),
        (dict(energy_reference="atom"), "mixed_dft_energy_conventions"),
        (dict(energy_reference=[]), "incomplete_dft_energy_convention"),
        (dict(energy_kind=" "), "incomplete_dft_energy_convention"),
        (dict(energy_kind="unknown"), "incomplete_dft_energy_convention"),
        (dict(energy_ev=False), "invalid_endpoint_energy"),
    ]:
        row = deepcopy(base)
        row["dft"].update(changes)
        for frame in scores(row):
            assert frame["dft_relaxation_drop_ev"] is None
            assert frame["dft_relaxation_drop_issue"] == issue
            assert frame["site_correct"] is False and frame["rmsd_angstrom"]["all"] >= 0
    base["ml"]["dft_single_point_ev"] = 1e308
    base["dft"]["energy_ev"] = -1e308
    for frame in scores(base):
        assert frame["dft_relaxation_drop_ev"] is None
        assert frame["dft_relaxation_drop_issue"] == "invalid_endpoint_energy"


def test_screen_energy_conflicts_keep_label_counts_and_other_screens(call):
    from chem_compute_ml.dft_validation import validate_predictions

    design = dict(
        composition="PtO", model_version="one", dft_settings_hash="fixed", validity_rule="intact",
        k=1, degeneracy_ev=0., energy_kind="free_energy", energy_reference="surface",
        candidates=[dict(candidate_id=str(i), kept=i == 0, valid=True, ml_ev=float(i),
                         dft_ev=float(i), stratum="all") for i in range(3)],
    )
    screens = [deepcopy(design) for _ in range(5)]
    screens[1]["candidates"][1]["energy_unit"] = "Ha"
    screens[2]["candidates"][1]["energy_kind"] = "sigma_zero_energy"
    screens[3]["candidates"][1]["energy_reference"] = "atom"
    screens[4]["energy_units"] = "eV/atom"
    original = deepcopy(screens)
    result = call(dict(result_rows=[], screens=screens))
    assert result["status"] == "partial"
    assert result["screens"] == validate_predictions(dict(screens=screens))["screens"]
    assert screens == original
    good, *bad = result["screens"]
    assert good["top_k_recall"] == good["spearman"] == 1
    for record in bad:
        assert record["top_k_recall"] is record["spearman"] is None
        assert record["false_elimination_rate"] == pytest.approx(2 / 3)
        assert record["pool_counts"] == good["pool_counts"]
        assert record["energy_conflicts"]
    assert bad[0]["energy_conflicts"] == {"1": "energy_unit_conflict"}
    assert bad[1]["energy_conflicts"] == bad[2]["energy_conflicts"] == {"1": "mixed_dft_energy_conventions"}
    page = call(dict(result_rows=[], screens=[dict(screens[2], detail_page=dict(offset=1, limit=1))]))
    compact = page["screens"][0]
    assert compact["energy_conflict_count"] == 1 and "energy_conflicts" not in compact
    assert compact["detail_page"]["energy_conflicts"] == bad[1]["energy_conflicts"]
    missing = deepcopy(design)
    for field in ("energy_reference", "energy_kind"):
        for row in missing["candidates"]:
            row[field] = missing[field]
        del missing[field]
    assert call(dict(result_rows=[], screens=[missing]))["screens"][0] == good


def test_dft_energy_conventions_cannot_mix(call):
    args = paired_case()
    for row in args["aligned_frames"]:
        row["dft"].update(
            energy_kind="free_energy" if row["candidate_id"] == "1" else "sigma_zero_energy",
            energy_reference="within_cell",
        )
    result = call(args)
    assert result["comparisons"][0]["dft_check"]["reason"] == "mixed_dft_energy_conventions"
    assert not result["aligned"]["screening"]


def test_facet_strata_have_parent_weighted_local_energy_reference(call):
    args = batch()
    for row in args["aligned_frames"]:
        index = int(row["candidate_id"])
        row["facet"] = "100" if index == 2 else "111"
        row["ml"]["energy_ev"] = [100, 102, 1][index]
        row["dft"]["energy_ev"] = [0, 1, 2][index]
    models = call(args)["comparisons"][0]["dft_check"]["models"]
    one, two = models["m1"]["facet_strata"]
    assert one["facet"] == "100" and one["parent_mean_relative_mae_ev"] is None
    assert two["facet"] == "111" and two["parents"] == 2
    assert two["parent_mean_relative_mae_ev"] == 0.5


def test_paired_retains_unsampled_reject_and_replays_design(call):
    args = paired_case()
    args["pair_plan"].update(allow_pending_references=True, dft_settings_hash="pbe", arms={"B": "m1"})
    pending = [r for r in args["aligned_frames"] if r["candidate_id"] == "2"]
    references = [r.pop("dft") for r in pending]
    for row in pending:
        row["reference_pending"] = True
    out = call(args)["aligned"]
    audit = out["screening"][0]
    assert out["summary"]["qualification"]["comparable"] == 2
    assert out["summary"]["qualification"]["strata"][0]["parents"] == 2
    assert audit["total"] == 3 and audit["validated"] == 2
    assert audit["top_k_recall"] is None
    assert audit["false_elimination_bounds"]["lower"] == 0.5
    assert audit["false_elimination_bounds"]["upper"] == pytest.approx(2 / 3)
    assert len(out["paired"]["origins"]) == 3
    assert all(row["false_elimination_rate"] is None for row in out["paired"]["runs"])
    args["pair_plan"]["expected_design_sha256"] = {
        audit["comparison_group"]: {"B": audit["design_sha256"]}
    }
    for row, dft in zip(pending, references, strict=True):
        row["dft"] = dft
    reread = call(args)["aligned"]["screening"][0]
    assert reread["design_pinned"] and reread["status"] == "census"
    assert reread["false_elimination_rate"] == pytest.approx(2 / 3)


def test_paired_sampling_hash_binds_geometry_and_weights(call):
    args = paired_case()
    for row in args["aligned_frames"]:
        row["ml"]["weights_sha256"] = digest(row["ml"]["weight_ref"])
    result = call(args)
    screens = result["aligned"]["screening"]
    args["pair_plan"]["expected_design_sha256"] = {
        screens[0]["comparison_group"]: {a["arm"]: a["design_sha256"] for a in screens}
    }
    args["aligned_frames"][0]["dft"]["valid"] = True
    args["aligned_frames"][1]["dft"]["valid"] = True
    assert "paired" in call(args)["aligned"]
    for row in args["aligned_frames"]:
        if row["ml"]["weight_ref"] == "m1":
            row["ml"]["weights_sha256"] = digest("replaced weights")
    changed = call(args)
    assert "paired" not in changed["aligned"]
    assert any(issue.get("detail") == "screening_design_drift" for issue in changed["issues"])


def test_partial_axis_basis_survives_pending_reference_and_branch_handoff(call):
    args = paired_case()
    args["pair_plan"].update(allow_pending_references=True, dft_settings_hash="pbe", arms={"B": "m1"})
    for row in args["aligned_frames"]:
        row["mask_basis"] = "direct"
        row["ml"]["active_mask"][2] = row["dft"]["active_mask"][1] = [0, 1, 0]
    pending = args["aligned_frames"][:2]
    refs = [r.pop("dft") for r in pending]
    for r in pending:
        r["reference_pending"] = True
    audit, = call(args)["aligned"]["screening"]
    args["pair_plan"]["expected_design_sha256"] = {"CuNO": {"B": audit["design_sha256"]}}
    pending[0]["ml"]["force_basis"] = "active"
    assert call(args)["aligned"]["frames"][0]["reason"] == "ranking_requires_raw_vectors"
    pending[0]["ml"]["force_basis"] = "raw"
    for r, ref in zip(pending, refs, strict=True):
        r["dft"] = ref
        r["mask_basis"] = "cartesian"
    assert any(item.get("detail") == "screening_design_drift" for item in call(args)["issues"])
    for r in pending:
        r["mask_basis"] = "direct"
    assert call(args)["aligned"]["screening"][0]["design_pinned"]


def test_abc_receipt_does_not_authorize_cartesian_reinterpretation(call):
    args = branch_case()
    args["pair_plan"]["arms"] = {"C": "m2"}
    for row in args["aligned_frames"]:
        row["mask_basis"] = "cartesian"
        row["ml"]["active_mask"][2] = row["dft"]["active_mask"][1] = [0, 1, 0]
        row["initial_hash"] = digest({k: row["ml"][k] for k in ("geometry", "active_mask")})
    for initial in args["abc_plan"]["origins"]:
        initial["initial"]["mask_basis"] = "direct"
        initial["relaxed"][0].update(
            initial_hash=digest({k: initial["initial"][k] for k in ("geometry", "active_mask")}),
            mask_basis="direct",
        )
    args["pair_plan"]["abc_structures_sha256"] = call(args)["abc"]["structures_sha256"]
    assert any(item.get("detail") == "paired_abc_constraint_basis_mismatch"
               for item in call(args)["issues"])
    for row in args["aligned_frames"]:
        row["mask_basis"] = "direct"
    assert "paired" in call(args)["aligned"]


def test_compact_and_sampled(call):
    args = paired_case()
    args["tie_tolerance_ev"] = 0.01
    for row in args["aligned_frames"]:
        if row["candidate_id"] == "1":
            row["dft"]["energy_ev"] = 0.005
    full = call(args)["aligned"]
    short = call(dict(args, compact=True))["aligned"]
    assert full["paired_sha256"] == short["paired_sha256"]
    assert short["summary"]["force_partition_comparisons"] == []
    assert short["summary"] == dict(full["summary"], force_partition_comparisons=[])
    assert "groups" not in short["frames"][0]
    assert full["screening"][0]["missed_ids"] == ["1"]
    args["pair_plan"].update(
        arms={"B": "m1"}, sampling="stratified_srswor", draw=dict(seed=2, rejected_per_stratum=2)
    )
    for i in range(3, 6):
        row = deepcopy(args["aligned_frames"][0])
        row.update(candidate_id=str(i), pair_id=str(i), parent_id=str(i), initial_hash=str(i) * 64)
        row["ml"]["energy_ev"] = i
        row["dft"]["energy_ev"] = i
        args["aligned_frames"].append(row)
    args["aligned_frames"] = [r for r in args["aligned_frames"] if r["ml"]["weight_ref"] == "m1"]
    for row in args["aligned_frames"][1:]:
        row["dft"].pop("valid")
    pending = call(args)["aligned"]["screening"][0]
    assert "missing_planned_validation" in pending["limitations"]
    for i, item in enumerate(pending["draw"]):
        assert item["inclusion_probability"] == 0.4
        args["aligned_frames"][int(item["candidate_id"])]["dft"]["valid"] = bool(i)
    audit = call(args)["aligned"]["screening"][0]
    assert next(s for s in audit["strata"] if not s["kept"])["valid_fraction_se"] == pytest.approx(
        (0.6 * 0.5 / 2) ** 0.5
    )
    assert audit["standard_error"] > 0 and audit["top_k_recall"] is None
    assert audit["false_elimination_interval"]["lower"] == 0.5
    assert audit["false_elimination_interval"]["upper"] == 0.8


@pytest.mark.parametrize("key,value", [
    ("rotation_group", "rot"), ("material_id", "material"), ("source_sha256", "a" * 64),
])
def test_force_error_rule_counts_independent_sources_and_rejects_split_leaks(key, value):
    from chem_compute_ml.dft_validation import validate_predictions

    rows = batch()["aligned_frames"][::2]
    for row in rows:
        row.update(force_spread=0.2, model_version="v1")
        row["dft"]["independent_label"] = True
    plan = dict(edges=[0.1], holdout_metals=["Cu"], group="all",
                max_component_rmse=0.1, min_parents=2, rule_id="held-out")

    def record():
        return validate_predictions(dict(frames=rows, calibration=plan))["calibration"]["records"][0]

    assert record()["parents"] == 3 and record()["advice"]
    rows[0][key] = rows[1][key] = value
    rows[1]["ml"]["parent_ref"] = rows[2]["ml"]["parent_ref"] = "alias"
    with pytest.raises(ValueError, match="parent"):
        record()
    for row in rows[1:]:
        row["ml"].pop("parent_ref")
        row["dft"]["rotation_group"] = "rot" if key == "rotation_group" else "shared"
    assert record()["parents"] == 1 and record()["advice"] is None
    rows[2]["metal"] = "Ag"
    with pytest.raises(ValueError, match="leakage"):
        record()


def test_force_calibration_replay_cannot_create_independent_evidence():
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    row.update(force_spread=.2, model_version="v1")
    row["dft"].update(independent_label=True, observation_id="step-1", artifact_sha256="a" * 64)
    duplicate = deepcopy(row)
    duplicate.update(candidate_id="new-name", parent_id="new-parent")
    duplicate["dft"]["artifact_sha256"] = "A" * 64
    plan = dict(edges=[.1], holdout_metals=["Cu"], group="all", rule_id="test",
                min_parents=2, max_component_rmse=.1)

    def audit(*frames):
        return validate_predictions(dict(frames=list(frames), calibration=plan))["calibration"]

    replay = audit(row, duplicate)
    assert replay["records"][0]["parents"] == 1
    assert replay["records"][0]["advice"] is None
    assert replay["repeated_observations"] == 1
    excluded = deepcopy(duplicate)
    excluded["metal"] = "Ag"
    excluded["dft"]["converged"] = False
    with pytest.raises(ValueError, match="leakage"):
        audit(row, excluded)
    independent = deepcopy(duplicate)
    independent["dft"]["artifact_sha256"] = "b" * 64
    assert audit(row, independent)["records"][0]["advice"]
    independent["parent_id"] = row["parent_id"]
    independent["ml"]["forces_ev_per_angstrom"] = [[0, 0, 0]] * 3
    once = audit(row, independent)
    twice = audit(row, independent, duplicate)
    assert twice["records"] == once["records"]
    conflict = deepcopy(duplicate)
    conflict["force_spread"] = .01
    with pytest.raises(ValueError, match="calibration_observation_conflict"):
        audit(row, conflict)


def test_force_calibration_unkeyed_rows_keep_diagnostics_and_split_links_only():
    from chem_compute_ml.dft_validation import validate_predictions

    original = batch()["aligned_frames"][0]
    original.update(force_spread=.2, model_version="v1")
    original["dft"].update(independent_label=True, observation_id="frame", artifact_sha256="a" * 64)
    replay = deepcopy(original)
    replay.update(candidate_id="renamed", parent_id="alias")
    del replay["dft"]["observation_id"]
    plan = dict(edges=[.1], holdout_metals=["Cu"], group="all", rule_id="test",
                min_parents=2, max_component_rmse=.1)

    def audit(*frames):
        return validate_predictions(dict(frames=list(frames), calibration=plan))

    once = audit(original)["calibration"]
    mixed = audit(original, replay)["calibration"]
    assert mixed["records"] == once["records"]
    assert mixed["unkeyed_observations"] == 1
    replay["dft"].pop("artifact_sha256")
    legacy = audit(replay, replay)
    assert legacy["calibration"]["status"] == "insufficient_evidence"
    assert legacy["calibration"]["unkeyed_observations"] == 2
    assert all("groups" in row for row in legacy["frames"])

    # A missing observation id cannot erase known split links.
    original["source_sha256"] = "b" * 64
    replay.update(metal="Ag", source_sha256="B" * 64)
    with pytest.raises(ValueError, match="leakage"):
        audit(original, replay)


def test_endpoint_evidence_counts_once_per_observation_across_aliases_and_models():
    from chem_compute_ml.dft_validation import validate_predictions

    a = batch()["aligned_frames"][0]
    a.update(endpoint=True, stable_substrate=[0])
    a["dft"].update(independent_label=True, observation_id="final", artifact_sha256="c" * 64,
                    site="top", dissociated=False)
    a["ml"].update(site="top", dissociated=False)
    b = deepcopy(a)
    b.update(candidate_id="recovered", parent_id="renamed")
    c = deepcopy(a)
    c["ml"].update(weight_ref="m2", site="bridge")

    def evaluate(*frames):
        return validate_predictions(dict(frames=list(frames)))

    result = evaluate(a, b, c)
    assert result["independent_endpoints"]["site_correct"] == {"n": 1, "accuracy": .5}
    assert result["independent_endpoints"]["dissociated_correct"] == {"n": 1, "accuracy": 1}
    assert len(result["frames"]) == 3
    assert evaluate(c, b, a)["independent_endpoints"] == result["independent_endpoints"]
    first, alias = deepcopy(a), deepcopy(b)
    first["ml"].update(weight_ref="release", weights_sha256="a" * 64)
    alias.update(model_version="alias")
    alias["ml"].update(weight_ref="renamed", weights_sha256="A" * 64)
    assert evaluate(first, alias, c)["independent_endpoints"] == result["independent_endpoints"]
    b["ml"]["site"] = "bridge"
    conflict = evaluate(a, b, c)
    assert conflict["independent_endpoints"]["site_correct"] == {"n": 0, "accuracy": None}
    assert conflict["independent_endpoints"]["dissociated_correct"]["n"] == 1
    assert conflict["endpoint_observations"]["site_correct"]["conflicting"] == 1
    b["ml"]["site"] = "top"
    b["dft"]["site"] = "hollow"
    assert evaluate(c, b)["independent_endpoints"]["site_correct"]["n"] == 0
    b["dft"]["observation_id"] = "new"
    assert evaluate(c, b)["independent_endpoints"]["site_correct"]["n"] == 2
    b["dft"]["observation_id"] = " "
    bad = evaluate(a, b)
    assert bad["frames"][1]["reason"] == "invalid_dft_observation_id"
    assert bad["independent_endpoints"]["site_correct"]["n"] == 1
    b["dft"].update(observation_id="final", artifact_sha256="invalid")
    assert evaluate(a, b)["frames"][1]["reason"] == "invalid_dft_artifact_sha256"


def test_force_calibration_does_not_pool_incompatible_settings_or_model_weights():
    from chem_compute_ml.dft_validation import validate_predictions

    rows = batch()["aligned_frames"][::2]
    for row in rows:
        row.update(force_spread=0.2, model_version="v1")
        row["dft"]["independent_label"] = True
        row["ml"]["weights_sha256"] = "1" * 64
    plan = dict(edges=[0.1], holdout_metals=["Cu"], group="all",
                max_component_rmse=0.1, min_parents=2, rule_id="fixed")

    def audit():
        return validate_predictions(dict(frames=rows, calibration=plan))["calibration"]

    assert audit()["records"][0]["advice"]
    for frame, key, value in (("ml", "weights_sha256", "3" * 64),
                              ("dft", "settings_hash", "PBEsol")):
        original = rows[1][frame][key]
        rows[1][frame][key] = value
        with pytest.raises(ValueError, match="calibration_method_conflict"):
            audit()
        rows[1][frame][key] = original
    rows[2]["parent_id"] = "0 "
    with pytest.raises(ValueError, match="split_identity"):
        audit()


def test_unknown_state_does_not_weight():
    from chem_compute_ml.dft_validation import _calibration

    rows = [
        dict(
            metal="Cu",
            model_version="m",
            adsorbate="O",
            parent_id=str(i),
            force_spread=0.2,
            ml=dict(charge=0, magnetic_state="uncontrolled"),
            dft=dict(charge=0, magnetic_state="ISPIN=1", independent_label=True,
                     observation_id=f"frame-{i}"),
        )
        for i in range(2)
    ]
    report = _calibration(
        rows,
        [dict(groups=dict(all=dict(component_rmse=1)))] * 2,
        dict(
            edges=[0.1],
            holdout_metals=["Cu"],
            group="all",
            max_component_rmse=0.1,
            min_parents=2,
            rule_id="test",
        ),
    )
    assert report["records"][0]["advice"] is None and report["reliability_probability"] is None
    for row in rows:
        row["ml"].update(
            magnetic_state="ISPIN=1",
            applicability=dict(limitations=["magnetic_state_uncontrolled"]),
        )
        row["dft"].update(converged=True, settings_hash="pbe")
    params = dict(edges=[0.1], holdout_metals=["Cu"], group="all",
                  max_component_rmse=0.1, min_parents=2, rule_id="test")
    mapped = [dict(groups=dict(all=dict(component_rmse=1)))] * 2
    record = _calibration(rows, mapped, params)["records"][0]
    assert record["advice"] is None and not record["decision_state_verified"]
    for row in rows:
        row["ml"].pop("applicability")
    assert _calibration(rows, mapped, params)["records"][0]["advice"]


def test_endpoint_is_not_force_or_acceptance(call):
    args = batch()
    row = args["aligned_frames"][0]
    row.update(endpoint=True, stable_substrate=[0])
    row["dft"].update(independent_label=True, site="bridge", dissociated=False)
    row["ml"].update(site="top", dissociated=True)
    result = call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]
    assert result["status"] == "endpoint_only"
    assert not result["dissociated_correct"] and not result["site_correct"]
    assert "groups" not in result
    row["ml"].update(dft_settings_hash="pbe", dft_single_point_ev=1.0)

    def review():
        return call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]

    assert review()["dft_relaxation_drop_ev"] == pytest.approx(1.0)
    row["dft"]["magnetic_state"] = "unknown"
    observation = review()
    assert observation["status"] == "geometry_only"
    assert observation["dft_relaxation_drop_ev"] is observation["site_correct"] is None
    row["ml"]["active_mask"][row["atom_map"][1]] = row["dft"]["active_mask"][1] = [1, 0, 0]
    assert review()["reason"] == "endpoint_partial_constraint_basis_mismatch"
    row.update(mask_basis="direct")
    assert review()["status"] == "geometry_only"


def test_independent_endpoint_metrics_require_typed_observations_in_both_routes(call):
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    row.update(endpoint=True, stable_substrate=[0])
    row["ml"].update(site="", dissociated=True, height_angstrom=True, bond_length_angstrom=1.2)
    row["dft"].update(independent_label=True, site="", dissociated=1,
                      height_angstrom=1.3, bond_length_angstrom=1.1)
    matrix = validate_predictions({"frames": [row]})
    assert matrix["independent_endpoints"]["dissociated_correct"]["n"] == 0
    mapped = call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]
    for result in (matrix["frames"][0], mapped):
        assert result["site_correct"] is result["dissociated_correct"] is None
        assert result["height_angstrom_error"] is None
        assert result["bond_length_angstrom_error"] == pytest.approx(0.1)


@pytest.mark.parametrize(("predicted", "observed", "correct"), [
    ([None], [None], None),
    ({"N": "top", "O": ["unknown"]}, {"N": "top", "O": ["unknown"]}, None),
    (["top", "bridge"], ["top", None], None),
    (["top", False], ["top", 0], None),
    ({"N": "top", "O": [0]}, {"N": "top", "O": [0]}, True),
    (["top", "bridge"], ["top", "hollow"], False),
])
def test_composite_site_needs_complete_labels_in_both_routes(call, predicted, observed, correct):
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    row.update(endpoint=True, stable_substrate=[0])
    row["ml"].update(site=predicted, dissociated=False)
    row["dft"].update(independent_label=True, site=observed, dissociated=False)
    matrix = validate_predictions({"frames": [row]})
    assert matrix["independent_endpoints"]["site_correct"]["n"] == int(correct is not None)
    assert matrix["independent_endpoints"]["dissociated_correct"] == {"n": 1, "accuracy": 1}
    mapped = call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]
    for result in (matrix["frames"][0], mapped):
        assert result["site_correct"] is correct
        assert result["dissociated_correct"] is True


def test_optimizer_state_limits_endpoint_scoring_without_losing_frame_evidence(call):
    from chem_compute_ml.dft_validation import validate_predictions

    direct = batch()["aligned_frames"][0]
    direct["ml"].update(optimizer_steps=5, optimizer_converged=False)
    # Force comparison is on the same input, not a claim about the final basin.
    assert "groups" in validate_predictions({"frames": [direct]})["frames"][0]
    assert "groups" in call(dict(result_rows=[], aligned_frames=[direct]))["aligned"]["frames"][0]
    row = deepcopy(direct)
    row.update(endpoint=True, stable_substrate=[0])
    row["ml"].update(site="top", dissociated=False, dft_settings_hash="pbe", dft_single_point_ev=1.0)
    row["dft"].update(site="top", dissociated=False, independent_label=True)
    rows = []
    for idx, flag in enumerate([False, None, 1, "false", True]):
        item = deepcopy(row)
        item.update(candidate_id=f"state-{idx}")
        item["ml"]["optimizer_converged"] = flag
        rows.append(item)
    omitted = deepcopy(row)
    omitted["candidate_id"] = "missing"
    del omitted["ml"]["optimizer_converged"]
    rows.insert(0, omitted)
    matrix = validate_predictions({"frames": rows})
    panel = call(dict(result_rows=[], aligned_frames=rows))["aligned"]
    assert matrix["independent_endpoints"]["site_correct"] == {"n": 1, "accuracy": 1.0}
    for report in (matrix, panel):
        *excluded, accepted = report["frames"]
        assert accepted["site_correct"] and accepted["dissociated_correct"]
        assert accepted["dft_relaxation_drop_ev"] == pytest.approx(1.0)
        assert len(excluded) == 5
        for frame in excluded:
            assert frame["status"] == "geometry_only"
            assert frame["reason"] == "unverified_ml_endpoint_convergence"
            assert frame["rmsd_angstrom"] == accepted["rmsd_angstrom"]
            assert frame["dft_relaxation_drop_ev"] is frame["site_correct"] is frame["dissociated_correct"] is None


def test_endpoint_translation_crossing_periodic_seam(call):
    row = batch()["aligned_frames"][0]
    row.update(endpoint=True, stable_substrate=[0, 1])
    row["ml"]["geometry"]["positions_angstrom"] = [[3.5, 0, 2], [1.49, 0, 0], [-0.49, 0, 2]]
    output = call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]
    assert output["status"] == "endpoint_only"
    assert output["substrate_translation_angstrom"] == pytest.approx([1.5, 0, 0])
    assert output["stable_substrate_rmsd_angstrom"] == pytest.approx(0.01)
    assert output["max_distance_angstrom"] == pytest.approx(0.01)


def test_partial_references_and_missing_arm(call):
    args = paired_case()
    for row in args["aligned_frames"]:
        if row["candidate_id"] == "1":
            row["dft"].pop("valid")
    audit = call(args)["aligned"]["screening"][0]
    assert audit["top_k_recall"] is None and audit["false_elimination_rate"] is None
    args["pair_plan"]["arms"]["C"] = "absent"
    result = call(args)
    assert result["status"] == "partial" and "paired" not in result["aligned"]


@pytest.mark.parametrize(
    "key", ["order", "mask", "charge", "spin", "cell", "position", "mixed", "missing"]
)
def test_bad_frame(call, key):
    args = batch()
    row = args["aligned_frames"][0]
    ml = row["ml"]
    if key == "order":
        row["atom_map"] = [0, 1, 2]
    if key == "mask":
        ml["active_mask"][0][0] = 0
    if key == "charge":
        ml["charge"] = 1
    if key == "spin":
        ml["magnetic_state"] = "AFM"
    if key == "cell":
        ml["geometry"]["cell_angstrom"] = [[4, 0, 0], [1, 3, 0], [0, 0, 10]]
    if key == "position":
        ml["geometry"]["positions_angstrom"][0][2] += 1
    if key == "mixed":
        for r in args["aligned_frames"][:2]:
            r["ml"]["geometry"]["species"][0] = "H"
            r["dft"]["geometry"]["species"][2] = "H"
    if key == "missing":
        args["aligned_frames"].pop()
    result = call(args)
    assert result["status"] != "ok"
    assert not any(
        c.get("dft_check", {}).get("status") == "compared" for c in result["comparisons"]
    )


def test_initial_screen_preserves_ranking_and_splits_constrained_forces(call):
    predictions = {}
    for key, height in (("far", 4), ("near", 2)):
        forces = [[0, 0, -5], [0, 0, 2], [0, 0, 3]]
        ml = dict(
            weight_ref="screen", weights_sha256=label_digest("screen"),
            geometry=dict(
                species=["Cu", "Cu", "O"], pbc=[True, True, False],
                positions_angstrom=[[0, 0, 0], [2, 0, 0], [0, 0, height]],
                cell_angstrom=[[6, 0, 0], [0, 6, 0], [0, 0, 12]],
            ),
            active_mask=[[False]*3, [True]*3, [True]*3],
            force_basis="raw", forces_ev_per_angstrom=forces, force_unit="eV/angstrom",
            energy_ev=height, energy_unit="eV",
            screening_source=dict(
                candidate_id=key, forces_sha256=label_digest(forces),
                atom_identity_sha256=label_digest("ordered"), structure_sha256=label_digest(key),
                manifest_sha256=label_digest("manifest"), receipt_sha256=label_digest("receipt"),
            ),
        )
        predictions[key] = dict(ml, screening_sha256=label_digest(ml))
    args = dict(result_rows=[], top_k=1, initial_screen=dict(
        comparison_group="Cu2O", initial_predictions=predictions,
        adsorption=dict(adsorbate_indices=[2], ranges={"Cu-O": [0.8, 1.2]}),
    ))
    review = call(args)
    assert review["comparisons"][0]["dft_review"]["candidate_ids"] == ["near"]
    frames = review["initial_screen"]["frames"]
    assert frames["far"]["raw"]["anchor_forces"] == []
    near = frames["near"]
    assert near["active_dof"] == 6 and near["fixed_indices"] == [0]
    assert near["raw"]["slab"]["atom"] == 0 and near["active"]["slab"]["atom"] == 1
    assert near["raw"]["anchor_forces"] == [dict(index=2, species="O", vector=[0, 0, 3])]
    predictions["near"]["forces_ev_per_angstrom"].reverse()
    assert call(args)["blockers"] == ["initial_screening_prediction_mismatch"]
    predictions["near"]["forces_ev_per_angstrom"].reverse()
    ml = predictions["near"]
    ml["screening_source"]["atom_identity_sha256"] = label_digest("swapped")
    del ml["screening_sha256"]
    ml["screening_sha256"] = label_digest(ml)
    assert call(args)["blockers"] == ["initial_screen_batch_or_atom_layout_mismatch"]


def test_shared_endpoint_miss_and_reported_break_survive_compact_review(call):
    rows = batch()["aligned_frames"]
    for row in rows:
        key = row["candidate_id"]
        row.update(endpoint=True, stable_substrate=[0])
        row["dft"].update(independent_label=True, site="bridge", dissociated=key == "1")
        row["ml"].update(site="top" if key == "0" else "bridge", dissociated=key == "1")
    aligned = call(dict(result_rows=[], aligned_frames=rows, compact=True))["aligned"]
    assert aligned["summary"]["retain_candidates"] == [
        dict(comparison_group="CuNO", candidate_id=key) for key in ("0", "1")
    ]
    for frame in aligned["frames"]:
        assert frame["status"] == "endpoint_only" and "groups" not in frame
        assert frame.get("endpoint_review_reasons") == {
            "0": ["site_mismatch"], "1": ["dissociation_reported"],
        }.get(frame["candidate_id"])


def test_abc_endpoint_selector_requires_exact_order_pbc_and_direct_constraints():
    from ase import Atoms
    from ase.constraints import FixCartesian, FixScaled
    from chem_compute_core.project_structure_conversion import select_mlip_frame
    from chem_compute_ml.aligned_validation import plan_branches
    from chem_compute_ml.local_worker import ordered_geometry

    request = plan()["abc_plan"]
    origin = request["origins"][0]
    a = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.5]],
              cell=[[3, 0, 0], [1, 3, 0], [0, 0, 12]], pbc=True)
    mask = [True, False, False]
    a.set_constraint(FixScaled(0, mask=mask))
    frame = dict(geometry=ordered_geometry(a), active_mask=[[False, True, True], [True]*3])
    after = a.copy()
    after.positions[1, 2] += .2
    row = dict(frame, geometry=ordered_geometry(after), mask_basis="direct", initial_hash=digest(frame))
    origin.update(initial=dict(frame, mask_basis="direct"), relaxed=[row], adsorption=dict(adsorbate_indices=[1]))
    branch = plan_branches(request)["structures"][-1]
    assert branch["status"] == "proposal"
    pin = branch["structure_sha256"]
    wrong_basis = after.copy()
    wrong_basis.set_constraint(FixCartesian(0, mask=mask))
    nonperiodic = after.copy()
    nonperiodic.pbc[2] = False
    others = [wrong_basis, a, after[::-1], nonperiodic]
    assert select_mlip_frame([*others, after], pin) == len(others)
    with pytest.raises(ValueError, match="mlip_frame_not_found"):
        select_mlip_frame(others, pin)
    with pytest.raises(ValueError, match="mlip_frame_ambiguous"):
        select_mlip_frame([after, a, after], pin)


def test_reweighting_needs_observed_metals_and_disjoint_training_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_mcp_module

    evidence = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix

    def frame(metal, index):
        row = batch()["aligned_frames"][0]
        sid = f"{metal}-{index}"
        row.update(metal=metal, model_version="v1", force_spread=.2, parent_id=sid, candidate_id=sid)
        row["ml"].update(weights_sha256="a" * 64)
        row["dft"].update(observation_id=sid, independent_label=True)
        for source in ("ml", "dft"):
            geometry = row[source]["geometry"]
            geometry["species"][geometry["species"].index("Cu")] = metal
            geometry["positions_angstrom"][geometry["species"].index("N")][2] += index * .1
        return row

    cu = [frame("Cu", i) for i in range(2)]
    ag = [frame("Ag", i) for i in range(2)]
    train = dict(frame("Ni", 0), split="train")
    rule = dict(edges=[.1], holdout_metals=["Cu", "Ag"], group="all",
                max_component_rmse=.1, min_parents=2, rule_id="held-out")

    def audit(*rows):
        result = evidence(dict(validation=dict(frames=list(rows), calibration=rule)))
        assert result["status"] == "ok", result
        return result["validation"]["calibration"]

    def diagnostic(*rows):
        record = audit(*rows)["records"][0]
        assert record["parents"] == 2 and record["decision_weight"] is None
        assert record["advice"]["action"] == "retain_alternatives_for_dft"
        return record["advice"]["reweighting_withheld_reason"]

    # The second name in the plan, one observation, or a linked parent is not a second domain.
    assert diagnostic(*cu, train) == "insufficient_independent_holdout_metals"
    assert diagnostic(*cu, ag[0], train) == "insufficient_independent_holdout_metals"
    renamed = [dict(frame("Cu", i), metal="Ag", parent_id=f"alias-{i}") for i in (2, 3)]
    assert diagnostic(*cu, *renamed, train) == "insufficient_independent_holdout_metals"
    linked = dict(ag[0], parent_id=cu[0]["parent_id"])
    assert diagnostic(*cu, linked, ag[1], train) == "insufficient_independent_holdout_metals"
    mismatch = deepcopy(ag)
    for row in mismatch:
        row["dft"]["settings_hash"] = "other"
    assert diagnostic(*cu, *mismatch, train) == "insufficient_independent_holdout_metals"
    assert diagnostic(*cu, *ag) == "no_matching_training_split_evidence"
    assert diagnostic(*cu, *ag, dict(train, split="validation")) == "no_matching_training_split_evidence"
    other = dict(train, ml=dict(train["ml"], weights_sha256="b" * 64))
    assert diagnostic(*cu, *ag, other) == "no_matching_training_split_evidence"
    leak = evidence(dict(validation=dict(frames=[*cu, *ag, dict(train, parent_id=cu[1]["parent_id"])],
                                         calibration=rule)))
    assert "material_parent_or_rotation_leakage" in str(leak)
    # A good Ag result supports a cross-metal comparison, not a reduction for Ag.
    for row in ag:
        row["ml"]["forces_ev_per_angstrom"][2][2] = 1
    checked = audit(*cu, *ag, train)
    assert checked["supplied_split_exclusion_verified"] and not checked["training_exclusion_verified"]
    bad, good = checked["records"]
    assert bad["matched_training_metals"] == ["Ni"]
    assert bad["comparable_holdout_metals"] == ["Ag", "Cu"]
    assert bad["advice"]["action"] == "reduce_group_weight_and_retain_alternatives"
    assert bad["decision_weight"] is None and good["advice"] is None
    assert good["advice_withheld_reason"] == "not_persistently_above_limit"


def test_matrix_separates_model_limits_from_missing_spin_and_counts_qualified_votes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_mcp_module

    evidence = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    rows = batch()["aligned_frames"]
    for row in rows:
        row.update(model_version=row["ml"]["weight_ref"], force_spread=.2)
        row["dft"]["independent_label"] = True
    rows[1]["ml"].update(applicability=dict(explicit_spin_control="unsupported"))
    rows[1]["ml"]["forces_ev_per_angstrom"][2][2] = 100
    rows[2]["ml"]["status"] = "failed"
    del rows[3]["ml"]["magnetic_state"]
    rows[4]["ml"].update(optimizer_steps=2, optimizer_converged=False)
    rows[5]["ml"].update(optimizer_steps=2, optimizer_converged=True)
    plan = dict(edges=[.1], holdout_metals=["Cu"], group="all",
                max_component_rmse=.1, min_parents=2, rule_id="fixed")

    def matrix(pool):
        result = evidence(dict(validation=dict(frames=pool, calibration=plan)))
        assert result["status"] == "partial"
        return result["validation"]

    pool = [*rows, rows[0], rows[1]]
    raw = matrix(pool)
    frames = raw["frames"]
    assert frames[0]["observation_id"] == frames[1]["observation_id"] == "frame-0"
    assert [f["weight_ref"] for f in frames[:2]] == ["m1", "m2"]
    assert frames[1]["reason"] == frames[3]["reason"] == "unverified_magnetic_state"
    assert frames[1]["state_review"]["magnetic_state"] == "unsupported_by_model_route"
    assert frames[3]["state_review"]["magnetic_state"] == "check_state_and_model_capability_evidence"
    assert frames[2]["status"] == "not_evaluated" and frames[4]["status"] == "compared"
    assert frames[1]["groups"]["all"]["component_rmse"] > 30  # diagnostic only
    first, second = raw["calibration"]["records"]
    assert first["parents"] == 2 and raw["calibration"]["repeated_observations"] == 1
    assert second["parents"] == 1 and second["excluded_unverified_rows"] == 3
    assert second["mean_rmse"] == frames[5]["groups"]["all"]["component_rmse"]
    assert second["advice"] is None
    empty = matrix([rows[1]])["calibration"]
    assert empty["status"] == "insufficient_evidence"
    assert empty["records"][0]["parents"] == 0 and empty["records"][0]["mean_rmse"] is None

    for row in rows:
        row.update(endpoint=True, stable_substrate=[0])
        row["dft"].update(site="top", dissociated=False)
        row["ml"].update(site="top", dissociated=False)
    rows[5]["ml"]["site"] = "bridge"
    review = matrix(pool)
    assert review["frames"][4]["state_review"]["optimization"] == "not_converged"
    assert review["frames"][4]["site_correct"] is None
    assert review["independent_endpoints"]["site_correct"] == dict(n=2, accuracy=.5)
    assert review["endpoint_observations"]["site_correct"]["repeated"] == 1


def test_matrix_does_not_turn_method_controls_into_weight_votes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_mcp_module

    matrix = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix

    def evaluate(*rows, **options):
        result = matrix(dict(validation=dict(frames=list(rows), **options)))
        assert result["status"] == "ok", result
        return result["validation"]

    model = batch()["aligned_frames"][0]
    model.update(endpoint=True, stable_substrate=[0])
    model["ml"].update(site="bridge", weights_sha256="a" * 64, optimizer_converged=True)
    model["dft"].update(independent_label=True, site="top")
    anonymous = deepcopy(model)
    anonymous["ml"].pop("weight_ref")
    anonymous["ml"].pop("weights_sha256")
    anonymous["ml"]["site"] = "top"
    # A method control copied a model's identity, even its digest.
    control = deepcopy(model)
    control["ml"].update(engine_family="other", engine="xtb", method="GFN2-xTB", site="top")
    unknown = deepcopy(model)
    unknown["ml"].update(engine_family="unknown", site="top")
    legacy = evaluate(anonymous)
    assert legacy["independent_endpoints"]["site_correct"] == dict(n=1, accuracy=1.)
    assert legacy["method_scope"]["independent_endpoints"] == "anonymous"
    assert evaluate(control)["independent_endpoints"]["site_correct"]["n"] == 0
    weighted = evaluate(model)
    assert weighted["independent_endpoints"]["site_correct"] == dict(n=1, accuracy=0.)
    mixed = evaluate(anonymous, control, unknown, model)
    assert mixed["independent_endpoints"] == weighted["independent_endpoints"]
    assert mixed["method_scope"]["endpoints_by_scope"]["anonymous"] == legacy["independent_endpoints"]
    assert mixed["method_scope"]["independent_endpoints"] == "ml_weight"
    assert mixed["frames"][1]["site_correct"] and mixed["frames"][1]["rmsd_angstrom"]
    assert mixed["frames"][1]["prediction_scope"] == "method_control"
    assert mixed["frames"][1]["method"] == "GFN2-xTB"
    for field, value in (("method", "GFN2-xTB"), ("method_kind", "tight_binding")):
        unresolved = deepcopy(model)
        unresolved["ml"].update(engine="ml", site="top", **{field: value})
        contrast = evaluate(unresolved, model)
        assert contrast["independent_endpoints"] == weighted["independent_endpoints"]
        assert contrast["frames"][0][field] == value and contrast["frames"][0]["site_correct"]
    legacy_weight = deepcopy(model)
    del legacy_weight["ml"]["weights_sha256"]
    legacy_weight["ml"]["method"] = "MACE"
    assert evaluate(legacy_weight)["method_scope"]["independent_endpoints"] == "ml_weight"
    control["dft"]["site"] = "bridge"
    conflict = matrix(dict(validation=dict(frames=[control, model])))
    assert conflict["status"] == "partial"
    assert conflict["validation"]["independent_endpoints"]["site_correct"]["n"] == 0
    control["dft"]["site"] = "top"

    for row in (model, anonymous, control, unknown):
        row.update(endpoint=False, model_version="v1", force_spread=.2)
    control["ml"]["forces_ev_per_angstrom"][2][2] = 7
    plan = dict(edges=[.1], holdout_metals=["Cu"], group="all")
    mixed = evaluate(control, model, anonymous, unknown, calibration=plan)
    assert mixed["calibration"] == evaluate(model, calibration=plan)["calibration"]
    assert mixed["frames"][0]["groups"]["all"]["component_rmse"] > 1


@pytest.mark.parametrize(("evidence", "reason"), [
    (dict(stage="static", numerical_convergence=dict(electronic=True, ionic=True)), "dft_single_point_not_endpoint"),
    (dict(calculation="scf"), "dft_single_point_not_endpoint"),
    (dict(optimizer_steps=10), "unverified_dft_endpoint_convergence"),
    (dict(optimization_converged=False), "unverified_dft_endpoint_convergence"),
    (dict(electronic_converged=True), "unverified_dft_endpoint_convergence"),
    (dict(optimizer_converged=False), "unverified_dft_endpoint_convergence"),
    (dict(stage="relax", electronic_converged=True, ionic_converged=False), "unverified_dft_endpoint_convergence"),
    (dict(numerical_convergence=dict(electronic=True, ionic=False)), "unverified_dft_endpoint_convergence"),
    (dict(ionic_converged=True, convergence_summary=dict(ionic_converged=False)), "unverified_dft_endpoint_convergence"),
])
def test_dft_endpoint_requires_relaxation_not_just_scf(call, evidence, reason):
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    row.update(endpoint=True, stable_substrate=[0])
    row["ml"].update(site="top", dissociated=False, dft_settings_hash="pbe", dft_single_point_ev=1.)
    row["dft"].update(independent_label=True, site="bridge", dissociated=True, **evidence)
    good = batch()["aligned_frames"][2]
    good.update(endpoint=True, stable_substrate=[0])
    good["ml"].update(site="top", dissociated=False)
    good["dft"].update(independent_label=True, site="top", dissociated=False, stage="relax",
                       numerical_convergence=dict(electronic=True, ionic=True))
    control = deepcopy(row)
    control["ml"].update(method_kind="tight_binding", method="GFN2-xTB")
    report = validate_predictions({"frames": [row, control, good]})
    for metric in ("site_correct", "dissociated_correct"):
        assert report["independent_endpoints"][metric] == dict(n=1, accuracy=1.)
    for frame in report["frames"][:2] + call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"]:
        assert frame["reason"] == reason and frame["status"] == "geometry_only"
        assert frame["site_correct"] is frame["dissociated_correct"] is frame["dft_relaxation_drop_ev"] is None
        assert "rmsd_angstrom" in frame
    row["endpoint"] = False
    assert "groups" in validate_predictions({"frames": [row]})["frames"][0]
    assert "groups" in call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]


def test_explicit_failed_scf_overrides_generic_convergence_for_same_frame():
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    row["dft"].update(numerical_convergence=dict(electronic=False, ionic=True))
    frame = validate_predictions({"frames": [row]})["frames"][0]
    assert frame["status"] == "not_evaluated"
    assert frame["reason"] == "unconfirmed_dft_settings_or_convergence"
    assert "groups" not in frame


def test_matrix_checks_both_matching_masks_against_pinned_initial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_mcp_module

    matrix = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix
    row = batch()["aligned_frames"][0]
    row["ml"].update(site="top", dissociated=False)
    row["dft"].update(independent_label=True, site="top", dissociated=False)
    legacy = deepcopy(row)
    # ABC start supplied in ML order, with O wrapped through a skew lattice vector.
    start = deepcopy({k: row["ml"][k] for k in ("geometry", "active_mask")})
    row.update(initial=start, initial_hash=digest(start), initial_atom_map=row["atom_map"])
    wrong = deepcopy(row)
    wrong["dft"]["active_mask"][0] = wrong["ml"]["active_mask"][1] = [1] * 3
    endpoint = dict(wrong, endpoint=True, stable_substrate=[0])
    output = matrix(dict(validation=dict(frames=[legacy, row, wrong, endpoint])))
    assert output["status"] == "partial"
    result = output["validation"]
    old, ok, direct, final = result["frames"]
    assert old["constraint_review"] == dict(status="pair_only", initial_hash_checked=False, source_file_verified=False)
    assert old["groups"] == ok["groups"]
    assert ok["constraint_review"]["status"] == "matched_pinned_initial"
    for frame in (direct, final):
        assert frame["reason"] == "initial_constraint_mismatch"
        assert frame["constraint_review"]["mismatched_dft_atoms"] == [0]
        assert frame["constraint_review"]["initial_hash"] == digest(start)
        assert "groups" not in frame
    assert "rmsd_angstrom" in final
    assert result["independent_endpoints"]["site_correct"]["n"] == 0
    assert result["independent_endpoints"]["dissociated_correct"]["n"] == 0
    wrong["initial"]["active_mask"][1] = [1] * 3
    result = matrix(dict(validation=dict(frames=[wrong])))
    assert result["validation"]["frames"][0]["reason"] == "initial_hash_mismatch"


def test_pinned_initial_basis_and_frozen_displacements(call):
    row = batch()["aligned_frames"][0]
    row.update(mask_basis="direct", endpoint=True, stable_substrate=[0])
    row["dft"]["active_mask"][1] = row["ml"]["active_mask"][2] = [0, 1, 0]
    start = deepcopy({k: row["dft"][k] for k in ("geometry", "active_mask")})
    row.update(initial=dict(start, mask_basis="direct"), initial_hash=digest(start))

    def review():
        return call(dict(result_rows=[], aligned_frames=[row]))["aligned"]["frames"][0]

    row["dft"]["geometry"]["positions_angstrom"][1] = [1.1, .3, 2]
    assert review()["status"] == "endpoint_only"  # moved along lattice vector b
    row["mask_basis"] = "cartesian"
    assert review()["reason"] == "initial_constraint_basis_mismatch"
    row["mask_basis"] = "direct"
    row["dft"]["geometry"]["positions_angstrom"][1] = [1, .3, 2]
    assert review()["reason"] == "initial_geometry_mismatch"
    row["initial_atom_map"] = [0, 2, 1]
    assert review()["reason"] == "initial_atom_or_cell_mismatch"


def test_matrix_dissociation_counts_separate_false_alarms_from_detection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "chem_compute_core/tests"))
    from _mcp_router_helpers import load_mcp_module

    matrix = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_evidence_matrix

    def evaluate(*rows):
        result = matrix(dict(validation=dict(frames=list(rows))))
        return result["validation"]

    rows = batch()["aligned_frames"][::2]
    for i, row in enumerate(rows):
        row.update(endpoint=True, stable_substrate=[0])
        row["dft"]["geometry"]["positions_angstrom"][1][2] += i * .1
        row["ml"]["geometry"]["positions_angstrom"][2][2] += i * .1
        row["dft"].update(independent_label=True, dissociated=False, ionic_converged=True)
        row["ml"].update(dissociated=i == 1, weights_sha256="b" * 64)
    alias = deepcopy(rows[1])
    alias["ml"].update(weight_ref="renamed", weights_sha256="B" * 64)
    control = deepcopy(alias)
    control["ml"].update(method_kind="tight_binding", method="GFN2-xTB", dissociated=False)
    anonymous = deepcopy(alias)
    del anonymous["ml"]["weight_ref"], anonymous["ml"]["weights_sha256"]
    report = evaluate(*rows, alias, control, anonymous)
    assert report["independent_endpoints"]["dissociated_correct"] == dict(n=3, accuracy=2/3)
    by_scope = {p["prediction_scope"]: p for p in report["dissociation_by_method"]}
    model = by_scope["ml_weight"]
    assert model["weights_sha256"] == "b" * 64
    assert model["true_negatives"] == 2 and model["false_positives"] == 1
    assert model["false_positive_rate"] == 1/3 and model["dft_intact"] == 3
    assert model["dft_dissociated"] == 0 and model["recall"] is None
    assert by_scope["anonymous"]["false_positives"] == 1
    assert by_scope["method_control"]["method"] == "GFN2-xTB"
    assert by_scope["method_control"]["true_negatives"] == 1
    assert "weights_sha256" not in by_scope["method_control"]

    # A missing independent label, unkeyed row and a contradictory retry
    # cannot create cases. A new positive with a missed prediction can.
    alias["ml"]["dissociated"] = False
    missing = deepcopy(rows[0])
    missing["dft"].update(observation_id="pending", independent_label=False)
    unkeyed = deepcopy(rows[0])
    del unkeyed["dft"]["observation_id"]
    rows[2]["dft"]["dissociated"] = True
    panel, = evaluate(*rows, alias, missing, unkeyed)["dissociation_by_method"]
    assert panel["dft_intact"] == 1 and panel["false_positives"] == 0
    assert panel["false_negatives"] == 1 and panel["recall"] == 0
    rows[2]["ml"]["dissociated"] = True
    positive, = evaluate(rows[2])["dissociation_by_method"]
    assert positive["recall"] == 1 and positive["false_positive_rate"] is None
    control["dft"]["dissociated"] = True
    assert evaluate(rows[1], control)["dissociation_by_method"] == []


@pytest.mark.parametrize("mode", ["mixed", "ionic_steps"])
def test_native_aimd_terminal_frame_not_segment_or_scf(call, mode):
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    row.update(endpoint=True, stable_substrate=[0])
    row["ml"].update(site="top", dissociated=False)
    ref = row["dft"]
    ref.update(independent_label=True, site="top", dissociated=False, ionic_converged=True,
               source=dict(format="cp2k_xyz"), source_calculation_mode=mode, source_optimization_termination="converged",
               scf="converged", native_step=2)
    role = dict(role="converged_numbered_step", last_numbered_step=2, program_ended=True,
                post_optimization_evaluations=1, post_optimization_scf="converged")
    terminal = deepcopy(row)
    terminal["dft"]["cp2k_optimization_frame"] = role
    cases = [
        ({}, "unverified_dft_terminal_frame"),
        (dict(cp2k_optimization_frame=dict(role, role="intermediate")), "unverified_dft_terminal_frame"),
        (dict(cp2k_optimization_frame=role, source=dict(format="qe_pw_output")), "unverified_dft_terminal_frame"),
        (dict(cp2k_optimization_frame=role, native_step=1), "unverified_dft_terminal_frame"),
        (dict(cp2k_optimization_frame=dict(role, program_ended=False)), "unverified_dft_terminal_frame"),
        (dict(cp2k_optimization_frame=role, source_optimization_termination="step_limit"),
         "unverified_dft_endpoint_convergence"),
        (dict(cp2k_optimization_frame=role, scf="unknown"), "unverified_dft_endpoint_scf"),
    ]
    rows = []
    for i, (flags, _) in enumerate(cases):
        item = deepcopy(row)
        item["dft"].update(flags, observation_id=f"excluded-{i}")
        rows.append(item)
    report = validate_predictions(dict(frames=[*rows, terminal]))
    panel = call(dict(result_rows=[], aligned_frames=[*rows, terminal]))["aligned"]
    assert report["independent_endpoints"]["dissociated_correct"] == dict(n=1, accuracy=1.)
    assert report["dissociation_by_method"][0]["dft_intact"] == 1
    for result in (report, panel):
        *excluded, accepted = result["frames"]
        assert accepted["site_correct"] and accepted["dissociated_correct"]
        for frame, (_, reason) in zip(excluded, cases, strict=True):
            assert frame["status"] == "geometry_only" and frame["reason"] == reason
            assert "rmsd_angstrom" in frame and frame["dissociated_correct"] is None
    direct = validate_predictions(dict(frames=[dict(r, endpoint=False) for r in rows]))["frames"]
    assert all("groups" in frame for frame in direct[:-1])
    assert "groups" not in direct[-1] and direct[-1]["reason"] == "unverified_dft_scf"


@pytest.mark.parametrize("source_format", ["cp2k_xyz", "qe_pw_output"])
def test_native_aimd_single_point_keeps_ranking_and_forces_not_survival(call, source_format):
    from chem_compute_ml.dft_validation import validate_predictions

    args = batch()
    for row in args["aligned_frames"]:
        row["ml"].update(site="top", dissociated=False)
        row["dft"].update(source=dict(format=source_format), source_calculation_mode="single_point",
                          scf="converged", independent_label=True, site="top", dissociated=False,
                          survived=True, survival_rule="keep_site")
    endpoint = dict(row, endpoint=True, stable_substrate=[0])
    result = validate_predictions(dict(frames=[endpoint]))
    assert result["frames"][0]["reason"] == "dft_single_point_not_endpoint"
    assert result["dissociation_by_method"] == []
    review = call(args)
    assert all("groups" in frame for frame in review["aligned"]["frames"])
    model = review["comparisons"][0]["dft_check"]["models"]["m1"]
    screen = model["facet_strata"][0]["retrospective_screen"]
    assert screen["dft_top_k_recall"] == 1
    assert screen["survival_fraction"] is None and screen["labelled"] == 0
    assert screen["survival_endpoint_issues"] == {"0": "dft_single_point_not_endpoint"}


def test_cp2k_fixed_path_conflict_overrides_matching_initial_and_final_masks(call):
    from chem_compute_ml.dft_validation import validate_predictions

    row = batch()["aligned_frames"][0]
    start = deepcopy({k: row["ml"][k] for k in ("geometry", "active_mask")})
    row.update(initial=start, initial_hash=digest(start), initial_atom_map=row["atom_map"],
               endpoint=True, stable_substrate=[0])
    row["ml"].update(site="top", dissociated=False, optimizer_converged=True)
    ref = row["dft"]
    ref.update(independent_label=True, site="top", dissociated=False, ionic_converged=True,
               source=dict(format="cp2k_xyz"), source_calculation_mode="mixed",
               source_optimization_termination="converged", scf="converged", native_step=17,
               cp2k_optimization_frame=dict(role="converged_numbered_step", last_numbered_step=17,
                                            program_ended=True))
    positive = dict(status="input_geometry_matched", atom_index_base=0, mask_basis="direct",
                    active_mask=ref["active_mask"])
    for evidence in [dict(status="unverified", reason="fixed_components_changed"),
                     dict(positive, active_mask=[[True]*3]*3), positive, None]:
        test = deepcopy(row)
        if evidence:
            test["dft"]["cp2k_fixed_atoms"] = evidence
        control = deepcopy(test)
        control["ml"].update(method_kind="tight_binding", method="GFN2-xTB")
        cases = [test, control]
        report = validate_predictions(dict(frames=cases))
        kept = not evidence or evidence == positive
        assert report["independent_endpoints"]["site_correct"]["n"] == int(kept)
        assert report["independent_endpoints"]["dissociated_correct"]["n"] == int(kept)
        assert [f["prediction_scope"] for f in report["frames"]] == ["ml_weight", "method_control"]
        panel = call(dict(result_rows=[], aligned_frames=cases))["aligned"]
        for f in report["frames"] + panel["frames"]:
            assert "rmsd_angstrom" in f and f["constraint_review"]["initial_hash_checked"]
            if kept:
                assert f["site_correct"] and f["dissociated_correct"]
            else:
                assert f["status"] == "geometry_only" and f["reason"] == "dft_trajectory_constraint_conflict"
                assert f["constraint_review"]["status"] == "conflict"
                assert f["site_correct"] is None and f["dissociated_correct"] is None
        direct = validate_predictions(dict(frames=[dict(test, endpoint=False)]))["frames"][0]
        assert "groups" in direct
