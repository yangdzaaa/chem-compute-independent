"""Mapped force comparisons must preserve the distinction between observed and allowed forces."""

from copy import deepcopy

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from chem_compute_ml.dft_validation import compare_frame, validate_predictions
from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement
from packages.chem_compute_ml.tests.test_aligned_frames import batch
from packages.chem_compute_ml.tests.test_local_models import local_models as local_models
from packages.chem_compute_ml.tests.test_mlip_reference import inputs
from packages.chem_compute_ml.tests.test_mlp_fitting import frame
from packages.chem_compute_ml.tests.test_mlp_workflow import STATE, _label, _manifest


def sample():
    row = batch()["aligned_frames"][0]
    row.update(adsorbate_indices=[1, 2], rigid_groups={"n": [1], "o": [2]},
               force_error_limit_ev_per_angstrom=0.1)
    for side in ("ml", "dft"):
        row[side]["force_basis"] = "active"
    return row


@pytest.mark.parametrize("side", ["ml", "dft"])
@pytest.mark.parametrize("flags", [[0, 0, 0], [1, 1, 0]])
def test_forbidden_active_components_are_local_to_the_frame(side, flags):
    bad = sample()
    bad["mask_basis"] = "cartesian"
    bad["ml"]["active_mask"][1] = bad["dft"]["active_mask"][0] = flags
    bad[side]["forces_ev_per_angstrom"][int(side == "ml")][2] = 5
    good = deepcopy(bad)
    for s in ("ml", "dft"):
        good[s]["force_basis"] = "raw"
    # Keep the allowed subspace identical, not just the projected zeros.
    projected = sample()
    projected["mask_basis"] = "cartesian"
    projected["ml"]["active_mask"][1] = projected["dft"]["active_mask"][0] = flags
    rejected, raw, active = validate_predictions(dict(frames=[bad, good, projected]))["frames"]
    assert rejected["status"] == "not_evaluated"
    assert rejected["reason"] == f"{side}_active_force_outside_allowed_subspace"
    assert "groups" not in rejected
    assert raw["groups"]["all"]["active"]["ml_net_normal"] == -1
    assert raw["groups"]["all"]["component_rmse"] > 1
    assert active["groups"]["all"]["active"] == raw["groups"]["all"]["active"]
    assert set(active["rigid"]) == set(active["rigid_groups"]["n"]) == {"active"}
    assert "component_rmse" not in active["groups"]["all"]
    assert active["groups"]["all"]["active"]["dof"] == 6 + sum(flags)
    assert active["force_outliers"]["basis"] == "active"
    assert active["force_outliers"]["raw_only_dft_indices"] is None
    assert active["height_review"] == "retain_alternatives"


def test_projected_outliers_use_free_dof_and_do_not_erase_raw_errors():
    args = batch()
    for row in args["aligned_frames"]:
        # N moves only along the skew b vector (1,3,0); Cu and O are fixed.
        row.update(mask_basis="direct", force_error_limit_ev_per_angstrom=.2)
        row["dft"].update(active_mask=[[0]*3, [0, 1, 0], [0]*3],
                          forces_ev_per_angstrom=[[0]*3, [1, 0, 1], [0]*3])
        n = [4.1, -.7, 1] if row["candidate_id"] == "1" else [4, -1, 1]
        row["ml"].update(active_mask=[[0]*3, [0]*3, [0, 1, 0]],
                         forces_ev_per_angstrom=[[0]*3, [5, 0, 0], n])
    result = mlip_compare_model_agreement(dict(args, compact=True))["aligned"]
    assert len(result["summary"]["retain_candidates"]) == 3
    assert result["summary"]["active_force_outlier_candidates"] == [
        dict(comparison_group="CuNO", candidate_id="1")
    ]
    for record in result["frames"]:
        out = record["force_outliers"]
        assert out["dft_indices"] == [0, 1] and out["active_dof"] == 1
        if record["candidate_id"] == "1":
            assert out["active_dft_indices"] == [1] and out["raw_only_dft_indices"] == [0]
            assert out["active_dof_rmse"] == pytest.approx(np.sqrt(.1))
        else:
            assert not out["active_dft_indices"] and out["active_dof_rmse"] == 0
    fixed = compare_frame(args["aligned_frames"][0])["groups"]["second"]["active"]
    assert fixed["dof"] == 0 and fixed["dof_rmse"] is None


def test_active_validation_cannot_dilute_or_trigger_raw_calibration():
    rows = batch()["aligned_frames"][::2]
    for row in rows:
        row.update(force_spread=0.2, model_version="v1")
        row["dft"]["independent_label"] = True
    for side in ("ml", "dft"):
        rows[0][side]["force_basis"] = "active"
    rows[1]["ml"]["forces_ev_per_angstrom"][1][2] = 5
    rows[1]["ml"]["force_basis"] = rows[1]["dft"]["force_basis"] = "active"
    plan = dict(edges=[0.1], holdout_metals=["Cu"], group="all",
                max_component_rmse=0.1, min_parents=2, rule_id="held-out")
    result = validate_predictions(dict(frames=rows, calibration=plan))
    record, = result["calibration"]["records"]
    assert record["parents"] == 1 and record["advice"] is None
    assert record["mean_rmse"] == result["frames"][2]["groups"]["all"]["component_rmse"]


def test_active_only_is_not_ranked_even_with_unverified_state():
    args = batch()
    row = dict(sample(), comparison_group="diagnostic")
    row["ml"].pop("charge")
    args["aligned_frames"].append(row)
    result = mlip_compare_model_agreement(args)
    assert result["status"] == "partial"
    assert [r["comparison_group"] for r in result["comparisons"]] == ["CuNO"]
    aligned = result["aligned"]
    assert aligned["excluded_groups"] == ["diagnostic"]
    assert "raw" not in aligned["frames"][-1].get("rigid", {})
    assert not any(c["comparison_group"] == "diagnostic" and c["basis"] == "raw"
                   for c in aligned["summary"]["net_reversals"])


@pytest.mark.parametrize("angle", [0, 37, 121])
@pytest.mark.parametrize("axes", [[0, 1, 0], [1, 1, 0]])
def test_rotated_direct_virtual_work_and_periodic_images(angle, axes):
    from scipy.spatial.transform import Rotation

    row = sample()
    row["mask_basis"] = "direct"
    rot = Rotation.from_rotvec(np.array([2, -1, 2]) * np.deg2rad(angle) / 3).as_matrix()
    cell = np.array([[4., 0., 1.], [1., 4., 0.], [0., 0., 9.]]) @ rot
    xyz = np.array([[0., 0., 0.], [0., 0., 2.], [1., 0., 2.]]) @ rot + [3, 4, 5]
    vectors = np.array([[0., 0., 5.], [2., 1., -2.], [-1., -3., 1.]]) @ rot
    free = cell[np.array(axes, bool)]
    expected = vectors.copy()
    expected[0] = 0
    expected[1:] = vectors[1:] @ free.T @ np.linalg.solve(free @ free.T, free)
    row["normal"] = rot[2].tolist()
    inverse = np.argsort(row["atom_map"])
    for side, order in (("ml", inverse), ("dft", np.arange(3))):
        frame = row[side]
        frame.update(force_basis="raw", forces_ev_per_angstrom=vectors[order].tolist(),
                     active_mask=np.array([[0]*3, axes, axes])[order].tolist())
        frame["geometry"].update(cell_angstrom=cell.tolist(), positions_angstrom=xyz[order].tolist())
    row["ml"]["geometry"]["positions_angstrom"][0] = (xyz[2] + cell[1]).tolist()
    raw = compare_frame(row)
    for side, order in (("ml", inverse), ("dft", np.arange(3))):
        row[side].update(force_basis="active", forces_ev_per_angstrom=expected[order].tolist())
    active = compare_frame(row)
    assert active["groups"]["all"]["active"]["ml_net_normal"] == pytest.approx(expected.sum(0) @ rot[2])
    assert active["rigid"]["active"]["ml"]["torque_ev"] == pytest.approx(
        raw["rigid"]["active"]["ml"]["torque_ev"], abs=1e-12)
    assert "raw" not in active["rigid"]
    forbidden = np.cross(*cell[:2])
    row["ml"]["forces_ev_per_angstrom"][0] = (expected[2] + forbidden).tolist()
    with pytest.raises(ValueError, match="ml_active_force_outside"):
        compare_frame(row)


def test_raw_companion_after_permutation_and_roundoff():
    row = batch()["aligned_frames"][0]
    for item in ("ml", "dft"):
        side = row[item]
        side["active_forces_ev_per_angstrom"] = deepcopy(side["forces_ev_per_angstrom"])
    row["ml"]["forces_ev_per_angstrom"][1][2] = 5
    row["ml"]["active_forces_ev_per_angstrom"][1][2] = 1e-12
    assert compare_frame(row)["groups"]["all"]["active"]["ml_net_normal"] == -1
    row["ml"]["active_forces_ev_per_angstrom"][2][2] = 0
    with pytest.raises(ValueError, match="ml_inconsistent_active"):
        compare_frame(row)


@pytest.mark.parametrize("fault", [{"force_units": "Ha/bohr"}, {"force_unit": "eV/nm"}])
def test_conflicting_units_block_mapped_and_direct_force_use(fault):
    row = sample()
    row["dft"].update(fault)
    with pytest.raises(ValueError, match="force_unit"):
        compare_frame(row)
    args = inputs()
    args["result_rows"][0].update(fault)
    report = mlip_compare_model_agreement(args)
    assert report["comparisons"][0]["dft_check"]["status"] == "not_evaluated"
    assert report["comparisons"][0]["candidate_count"] == 3
    assert len(report["physical_agreement"]) == 2


@pytest.mark.parametrize("fault", [
    {"force_basis": "active"}, {"force_unit": "Ry/bohr"},
    {"forces_ev_per_angstrom": [[0, 0, False], [0, 0, 0]]},
])
def test_unsupported_force_does_not_poison_energy_calibration(fault):
    from chem_compute_ml.mlp_calibration import ForceCalibration, summarize_force_calibration
    from chem_compute_ml.mlp_fitting_data import MlpLabeledFrame, canonical_labels

    spec = ForceCalibration(coverage=0.5, near_zero_ev_per_angstrom=0.125,
                            coordination_cutoff_angstrom=3, force_bin_boundary_ev_per_angstrom=1)
    rows, records = [], []
    for i, split in enumerate(["validation", "test", "test"]):
        source = frame(i, 2.6 + i / 10, split=split)
        source.update(forces=[[0.125, 0, 0], [0, 0, 0]])
        item = MlpLabeledFrame.model_validate(source)
        rows.append((item, canonical_labels(item)))
        records.append(dict(status="ok", energy_error_ev_per_atom=0,
                            forces_ev_per_angstrom=source["forces"]))
    records[2].update(fault)
    result = summarize_force_calibration(rows, records, spec)
    assert result["test_groups"] == 1 and result["unsupported_groups"]["test"] == 1
    assert result["coverage_by_quantity"]["energy_ev_per_atom"]["test_groups"] == 2
    assert all(r["direction_atoms"] == 0 for r in result["strata"])
    assert result["test_coverage"] == 1


@pytest.mark.parametrize("fault", [
    {"force_basis": "active"}, {"force_units": "Ha/bohr"}, {"status": "failed"},
])
def test_relabel_retry_only_invalid_force_cache(monkeypatch, fault):
    from chem_compute_ml.mlp_aimd import _disagreement_scores

    from chem_compute_ml import mlp_fitting

    pool = _manifest([2.4, 2.5])["frames"]
    key = pool[1]["geometry_sha256"]
    record = dict(energy_ev=0, forces_ev_per_angstrom=[[0]*3, [0]*3])
    cache = {m: {p["geometry_sha256"]: record.copy() for p in pool} for m in ("a", "b")}
    cache["a"][key].update(fault)
    loaded = []

    def score(_, sha, frames):
        loaded.append((sha, len(frames)))
        return dict(records=[dict(record, status="ok")], loads=1, torch_threads=1,
                    load_seconds=0, score_seconds=0)

    def run(previous):
        diagnostics = dict(model_loads=0, predictions_attempted=0, predictions_evaluated=0)
        scores, updated = _disagreement_scores(pool, [(None, m) for m in cache], diagnostics, previous)
        assert len(scores) == 2 and scores[key] == 0
        return diagnostics, updated

    monkeypatch.setattr(mlp_fitting, "score_mlp_frames", score)
    diagnostics, updated = run(cache)
    assert diagnostics["invalid_cached_predictions"] == 1
    assert run(updated)[0]["reused_model_frame_predictions"] == 4
    assert loaded == [("a", 1)]


def test_force_convention_checked_before_import_and_zero_retained():
    from chem_compute_ml.mlp_aimd import AimdFrameBinding, feedback_report, import_aimd_labels
    from chem_compute_ml.mlp_fitting_data import MlpError, frame_from_force_reference

    manifest = _manifest([2.56])
    row = manifest["frames"][0]
    label = _label(row, 0)
    binding = AimdFrameBinding(frame_id=row["frame_id"], parent_id="p", trajectory_id="t",
                               split="train", electronic_state=STATE)
    report = feedback_report(manifest, [label], method_ref=label["method_ref"],
                             energy_kind=label["energy_kind"])
    entry = report["accepted"][0]
    entry["force_basis"] = "active"
    with pytest.raises(MlpError, match="raw_forces"):
        import_aimd_labels(report, [binding], energy_reference="dimer")
    entry["force_basis"] = "raw"
    imported = import_aimd_labels(report, [binding], energy_reference="dimer")["frames"][0]
    assert imported["forces"] == [[0]*3, [0]*3]
    opts = {key: imported[key] for key in ("source", "frame_id", "parent_id", "trajectory_id", "split")}
    ref = dict(geometry=imported["geometry"], force_basis="raw", force_unit="eV/Å",
               forces_ev_per_angstrom=imported["forces"])
    assert frame_from_force_reference(ref, energy_ev=0, **opts)["forces"] == imported["forces"]
    with pytest.raises(MlpError, match="force_unit"):
        frame_from_force_reference(dict(ref, force_units="Ha/bohr"), energy_ev=0, **opts)
    ref["forces_ev_per_angstrom"][1][0] = False
    with pytest.raises(ValueError, match="force_component"):
        frame_from_force_reference(ref, energy_ev=0, **opts)


def test_cartesian_mask_receipt_and_scan_review(local_models, monkeypatch):
    import json
    import subprocess

    from ase.calculators.emt import EMT
    from ase.io import write

    from chem_compute_ml import local_runtime, local_worker

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.2]], pbc=True,
                  cell=[[6, 0, 0], [0, 6, 0], [2, 0, 10]])
    atoms.set_constraint([FixAtoms(indices=[0]), FixCartesian(1, mask=[True, False, False])])
    path = local_models / "Cu.traj"
    write(path, atoms)

    def worker(command, **kwargs):
        result = local_worker._run_payload(json.loads(kwargs["input_text"]))
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), "fixture"))
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {"torch_num_threads": 1})
    monkeypatch.setattr(local_runtime, "run_local_process", worker)
    request = dict(structure=str(path), weight_ref="chgnet-0.3.0", dry_run=False,
                   adsorption=dict(adsorbate_indices=[1], normal=[0, 0, 1]),
                   height_scan=dict(offsets_A=[-0.1, 0, 0.1], budget=3))
    result = local_runtime.local_inference(request)
    assert result["status"] == "ok", result
    for row in result["records"]:
        assert row["mask_basis"] == "cartesian"
        assert row["active_mask"] == [[False]*3, [False, True, True]]
        assert row["active_forces_ev_per_angstrom"][1][0] == 0
        assert row["scan_constraint_compatible"] and "scan_fixed_fractional_shift" not in row
    atoms.set_constraint([*atoms.constraints, FixScaled(1, mask=[False, True, False])])
    write(path, atoms)
    request.pop("height_scan")
    mixed, = local_runtime.local_inference(request)["records"]
    assert "active_mask" not in mixed and "mask_basis" not in mixed


@pytest.mark.parametrize("field", ["groups", "rigid_groups"])
def test_bad_force_partition_does_not_abort_other_panels(field):
    args = batch()
    invalid = dict(sample(), comparison_group="bad", **{field: [1]})
    args["aligned_frames"].insert(0, invalid)
    report = mlip_compare_model_agreement(args)
    assert report["status"] == "partial"
    assert report["aligned"]["excluded_groups"] == ["bad"]
    assert report["aligned"]["frames"][0]["status"] == "not_evaluated"
    assert report["comparisons"][0]["dft_check"]["status"] == "compared"


@pytest.mark.parametrize("field,bad", [
    ("mask_basis", "direct"), ("active_mask", [[1, 1, 1]]),
    ("active_forces_ev_per_angstrom", [[0, 0, 1]]),
])
def test_copied_constraint_hash_cannot_override_explicit_contradiction(field, bad):
    args = inputs()
    for row in args["dft_rows"] + args["result_rows"]:
        row.update(active_mask=[[1, 1, 0]], mask_basis="cartesian",
                   active_forces_ev_per_angstrom=row["forces_ev_per_angstrom"])
    assert mlip_compare_model_agreement(args)["status"] == "ok"
    args["result_rows"][0][field] = bad
    report = mlip_compare_model_agreement(args)
    assert report["status"] == "partial"
    assert len(report["physical_agreement"]) == 2
    assert report["comparisons"][0]["candidate_count"] == 3
    assert report["comparisons"][0]["dft_check"]["status"] == "not_evaluated"


@pytest.mark.parametrize("plane", [False, True])
def test_zero_virtual_work_never_supplies_a_direction(plane):
    row = batch()["aligned_frames"][0]
    row.update(near_zero_ev_per_angstrom=0, mask_basis="direct", normal=[0, 1, 0],
               adsorbate_indices=[1, 2], rigid_groups={"first": [1], "second": [2]})
    axes = [0, 1, int(plane)]
    row["ml"]["active_mask"][2] = row["dft"]["active_mask"][1] = axes
    row["ml"]["forces_ev_per_angstrom"][2] = [3, -1, 0]
    row["dft"]["forces_ev_per_angstrom"][1] = [1, 3, 0]
    checked = compare_frame(row)
    active = checked["groups"]["first"]["active"]
    assert active["ml_net_normal"] == 0
    assert active["mean_cosine"] is active["net_normal_sign_correct"] is None
    assert checked["rigid_groups"]["first"]["active"]["net_normal_sign_correct"] is None
    assert checked["groups"]["first"]["net_normal_sign_correct"] is False


def test_small_resolvable_force_survives_large_orthogonal_reaction():
    row = batch()["aligned_frames"][0]
    row.update(near_zero_ev_per_angstrom=0, mask_basis="direct", normal=[0, 0, 1])
    row["ml"]["active_mask"][2] = row["dft"]["active_mask"][1] = [0, 0, 1]
    for side, idx in (("ml", 2), ("dft", 1)):
        row[side]["forces_ev_per_angstrom"][idx] = [5, 0, 1e-180]
    active = compare_frame(row)["groups"]["first"]["active"]
    assert active["ml_net_normal"] == 1e-180 and active["direction_comparable_n"] == 1
    assert active["mean_cosine"] == 1 and active["net_normal_sign_correct"] is True
    row["near_zero_ev_per_angstrom"] = 1e-180
    active = compare_frame(row)["groups"]["first"]["active"]
    assert active["mean_cosine"] is active["net_normal_sign_correct"] is None


def test_rigid_panel_recomputes_torque_from_bound_vectors():
    from chem_compute_ml.adsorption import force_metrics

    row = sample()["dft"]
    geometry = row["geometry"]
    atoms = Atoms(geometry["species"], cell=geometry["cell_angstrom"],
                  positions=geometry["positions_angstrom"], pbc=geometry["pbc"])
    policy = dict(adsorbate_indices=[1, 2], normal=[0, 0, 1])
    row["active_mask"][1][2] = 0
    raw = row["forces_ev_per_angstrom"]
    active = np.zeros_like(raw)
    metrics = force_metrics(atoms, policy, raw, active_forces=active)
    expected = metrics["raw"]["torque_eV"]
    metrics["raw"]["torque_eV"] = metrics["active"]["torque_eV"] = [100, 0, 0]
    rows = [dict(row, model=m, status="ok", candidate_id="pair", comparison_group="one",
                 geometry_sha256="a"*64, constraints_sha256="b"*64, mask_basis="cartesian",
                 force_basis="raw", adsorption={"normal": policy["normal"], "policy": policy},
                 active_forces_ev_per_angstrom=active.tolist(), force_metrics=metrics)
            for m in ("m1", "m2")]
    result = mlip_compare_model_agreement({"result_rows": rows})
    panel, = result["physical_agreement"]
    assert panel["rigid"]["raw"]["values"][0]["torque_ev"] == pytest.approx(expected)
    assert expected[1] != 0
    assert panel["rigid"]["active"]["values"][0]["torque_ev"] == [0, 0, 0]
    rows[0]["forces_ev_per_angstrom"] = active.tolist()
    assert not mlip_compare_model_agreement({"result_rows": rows})["physical_agreement"]


def test_unrepresentable_force_difference_cannot_be_calibrated_as_infinite_error():
    rows = batch()["aligned_frames"][:2]
    rows[0]["ml"]["forces_ev_per_angstrom"][2][2] = 1e308
    rows[0]["dft"]["forces_ev_per_angstrom"][1][2] = -1e308
    bad, good = validate_predictions({"frames": rows})["frames"]
    assert bad["status"] == "not_evaluated" and "groups" not in bad
    assert good["status"] == "compared" and good["groups"]["first"]["mean_cosine"] == -1


def test_valid_numpy_label_and_legacy_force_unit_aliases_stay_usable():
    from chem_compute_ml.mlp_fitting_data import MlpLabeledFrame

    label = frame(0, 2.6)
    validated = MlpLabeledFrame.model_validate(dict(label, forces=np.array(label["forces"])))
    assert validated.model_dump(mode="json")["forces"] == label["forces"]
    args = inputs()
    rows = args["result_rows"]
    rows.append(dict(rows[0], force_unit="eV/Å"))
    result = mlip_compare_model_agreement(dict(result_rows=rows, top_k=1))
    assert result["status"] == "ok" and result["comparisons"][0]["candidate_count"] == 3
