"""Qualification must survive AIMD export, ASE exchange and partial panels."""

from hashlib import sha256
from pathlib import Path

import pytest
from chem_compute_ml.mlp_aimd import AimdFrameBinding, feedback_report, import_aimd_labels
from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpLabeledFrame,
    labeled_frames_from_extxyz,
)
from chem_compute_ml.sparse_multiobjective import fit_sparse_multiobjective
from packages.chem_compute_ml.tests.test_aligned_frames import batch
from packages.chem_compute_ml.tests.test_aligned_frames import call as call
from packages.chem_compute_ml.tests.test_mlip_reference import inputs
from packages.chem_compute_ml.tests.test_mlp_fitting import frame
from packages.chem_compute_ml.tests.test_mlp_workflow import STATE, _import, _label, _manifest
from packages.chem_compute_ml.tests.test_sparse_multiobjective import panel as panel
from packages.chem_compute_ml.tests.test_split_calibration import plan

from chem_compute_ml import mlp_workflow


@pytest.mark.parametrize("key", ["parent_id", "rotation_group", "trajectory_id", "metal_group"])
def test_unknown_holdout_identity_cannot_be_bound_to_training(key):
    MlpLabeledFrame.model_validate(dict(frame(0, 2.6), **{key: "Na"}))
    with pytest.raises(ValueError):
        MlpLabeledFrame.model_validate(dict(frame(0, 2.6), **{key: "NaN"}))


@pytest.mark.parametrize("fault", [
    {"status": "failed"}, {"source_verified": False}, {"source_status": "failed"},
    {"holdout": True}, {"scf_converged": False}, {"blockers": ["wrong_method"]},
    {"parent_id": "different"}, {"split": "test"}, {"scf": "failed"}, {"scf": "unknown"},
])
def test_reject_conflicting_labels_without_losing_valid_zero(fault):
    manifest = _manifest([2.56])
    item = manifest["frames"][0]
    binding = AimdFrameBinding(
        frame_id=item["frame_id"], parent_id="pair", trajectory_id="s1",
        split="train", electronic_state=STATE,
    )
    label = _label(item, 0)
    report = feedback_report(
        manifest, [label], method_ref=label["method_ref"], energy_kind=label["energy_kind"],
    )

    def restore(split="train"):
        return import_aimd_labels(
            report, [binding.model_copy(update={"split": split})], energy_reference="fixture",
        )["frames"][0]

    label.update(source_optimization_termination="step_limit", scf="converged", dissociated=True)
    resolved = restore()
    assert resolved["energy"] == 0 and resolved["forces"] == label["forces_ev_per_angstrom"][::-1]
    assert "dissociated" not in resolved
    label.update(fault)
    with pytest.raises(MlpError):
        restore()
    if "holdout" in fault or "split" in fault:
        assert restore("test")["forces"] == label["forces_ev_per_angstrom"][::-1]


@pytest.mark.parametrize("extra", [
    "source_status=failed", "status=failed", "label_status=failed", "parent_id=other",
    "scf=unknown", "scf=failed scf_status=converged", "scf=limit_reached electronic_converged=T",
    "method_ref=other", "source_version=old", "split=test", "holdout=T",
])
def test_extxyz_with_contradictory_metadata_cannot_be_rebound(extra):
    text = (
        "2\n"
        'Lattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3:forces:R:3 '
        f"energy=0 {extra}\nNa 0 0 0 0 0 0\nCl 2.6 0 0 0 0 0\n"
    )
    checksum = sha256(text.encode()).hexdigest()
    row = frame(3, 2.6)
    binding = {key: row[key] for key in ("frame_id", "source", "split", "trajectory_id", "parent_id")}
    binding["source"]["source_sha256"] = checksum
    with pytest.raises(MlpError):
        labeled_frames_from_extxyz(text, checksum, [binding])


@pytest.mark.parametrize("field", ["subject", "layer", "evidence"])
def test_sparse_panel_cannot_hide_missing_identity_in_rare_layer(panel, field):
    if field == "subject":
        panel["subjects"][0]["parent_id"] = "NaN"
    elif field == "layer":
        panel["layers"][-1]["settings_hash"] = "null"
    else:
        for observation in panel["layers"][-1]["observations"]:
            observation["label_evidence"]["method"] = "<NA>"
    with pytest.raises(ValueError, match=r"incomplete_subject_identity|sparse_missing"):
        fit_sparse_multiobjective(panel)


@pytest.mark.parametrize("bad", [
    {"scf_status": "failed"}, {"electronic_converged": False}, {"source_status": "failed"},
])
def test_contradictory_dft_frame_does_not_validate_model(call, bad):
    args = batch()
    args["aligned_frames"][0]["dft"].update(bad)
    result = call(args)
    assert result["aligned"]["frames"][0]["reason"] == "unconfirmed_dft_settings_or_convergence"
    assert result["status"] != "ok"
    args = inputs()
    args["dft_rows"][0].update(bad)
    report = call(args)
    assert report["status"] == "partial"
    assert report["comparisons"][0]["dft_check"]["status"] == "not_evaluated"


def test_invalid_structure_is_an_observation_failed_scf_is_not(call):
    rows = [
        dict(candidate_id="a", kept=True, valid=True, dft_ev=-3.0),
        dict(candidate_id="b", kept=False, valid=False),
        dict(candidate_id="c", kept=False, valid=True, dft_ev=-3.01),
    ]
    args = dict(result_rows=[], screens=[dict(
        candidates=rows, k=1, degeneracy_ev=0.01, validity_rule="intact",
        dft_settings_hash="PBE", model_version="model", composition="H2",
    )])
    full = call(args)["screens"][0]
    assert full["false_elimination_rate"] == 0.5
    assert full["validated"] == 3
    rows[2]["scf_converged"] = False
    missing = call(args)["screens"][0]
    assert missing["design_sha256"] == full["design_sha256"]
    assert missing["validated"] == 2
    assert missing["unvalidated_ids"] == ["c"]
    assert missing["false_elimination_rate"] is None and missing["top_k_recall"] is None
    rows[2]["scf_converged"] = True
    assert call(args)["screens"][0] == full
    rows[2].update(scf="failed", source_optimization_termination="step_limit")
    assert call(args)["screens"][0] == missing
    rows[2]["scf"] = "converged"
    assert call(args)["screens"][0] == full  # fixed-geometry energy, not a final basin
    rows[2]["endpoint"] = True
    assert call(args)["screens"][0] == missing
    rows[2].pop("endpoint")
    rows[0]["dft_ev"] = False
    assert call(args)["status"] == "blocked"
    rows[0]["dft_ev"] = 0
    assert call(args)["status"] == "ok"


def test_unknown_family_cannot_support_paired_force_or_calibration(call):
    args = inputs()
    for reference in args["dft_rows"]:
        reference.update(parent_id="NaN", metal="Na", adsorbate="H", facet="100")
    result = call(args)["comparisons"][0]["dft_check"]
    assert result["models"]["A"]["strata"] == []
    assert result["paired_parent_force_differences"] == []
    calibration = plan()
    calibration["rows"][-1]["rotation_group"] = "<NA>"
    assert call(dict(result_rows=[], calibration=calibration))["status"] != "ok"
    calibration["rows"][-1]["rotation_group"] = "Na"
    assert call(dict(result_rows=[], calibration=calibration))["status"] == "ok"


@pytest.mark.parametrize(("field", "invalid"), [
    ("source_version", "NaN"), ("method_ref", "?"), ("energy_reference", "unknown"),
    ("electronic_converged", 1),
])
def test_label_metadata_cannot_be_filled_with_placeholders(field, invalid):
    row = frame(0, 2.6)
    row["source"][field] = invalid
    with pytest.raises(ValueError):
        MlpLabeledFrame.model_validate(row)


@pytest.mark.parametrize("group", ["rotation_group", "parent_id", "trajectory_id"])
def test_group_leakage_stops_import_before_publication(group):
    manifest = _manifest([2.56, 2.65])
    bindings = []
    labels = []
    for index, item in enumerate(manifest["frames"]):
        data = dict(frame_id=item["frame_id"], parent_id=f"p{index}", trajectory_id=f"t{index}",
                    split="train" if not index else "test", electronic_state=STATE)
        data[group] = "shared"
        bindings.append(AimdFrameBinding.model_validate(data))
        labels.append(_label(item, index))
    report = feedback_report(
        manifest, labels, method_ref=labels[0]["method_ref"], energy_kind=labels[0]["energy_kind"],
    )
    with pytest.raises(MlpError, match="cross_split"):
        import_aimd_labels(report, bindings, energy_reference="fixture")
    bindings[1] = bindings[1].model_copy(update={"split": "train"})
    assert len(import_aimd_labels(report, bindings, energy_reference="fixture")["frames"]) == 2


def test_source_required_even_on_cached_import(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    request = _import(tmp_path, _manifest([2.56]), ["train"], filename="source.json")
    args = dict(project_root=str(tmp_path), output_dir=str(tmp_path), request=request)

    def run():
        return mlp_workflow.run_mlp_workflow(args, project=tmp_path)

    with monkeypatch.context() as older:
        older.setattr(mlp_workflow, "AIMD_IMPORT_REVISION", 16)
        old = run()
    resolved = run()
    assert resolved["status"] == "ok" and not resolved["reused"]
    assert resolved["request_sha256"] != old["request_sha256"]
    assert run()["reused"]
    saved = Path(request["report"]["path"])
    absent = saved.rename(saved.with_name("moved.json"))
    missing = run()
    assert missing["status"] == "blocked" and missing["code"] == "mlp_source_file_required"
    absent.rename(saved)
    assert run()["receipt"] == resolved["receipt"]


@pytest.mark.parametrize("extra", [
    "source_calculation_mode=ionic_steps source_optimization_termination=step_limit",
    "source_calculation_mode=single_point source_scf=unknown",
])
def test_stopped_and_single_point_geometry_keep_only_same_frame_labels(extra):
    text = (
        "2\n"
        'Lattice="9 0 0 0 9 0 0 0 9" Properties=species:S:1:pos:R:3:forces:R:3 '
        f"energy=-2.997 scf=converged dissociated=T {extra}\nNa 0 0 0 -0.06 0 0\nCl 2.5 0 0 0.06 0 0\n"
    )
    checksum = sha256(text.encode()).hexdigest()
    row = frame(3, 2.5)
    binding = {key: row[key] for key in ("frame_id", "source", "split", "trajectory_id", "parent_id")}
    binding["source"]["source_sha256"] = checksum
    result, = labeled_frames_from_extxyz(text, checksum, [binding])
    assert result["energy"] == -2.997
    assert result["forces"] == [[-0.06, 0, 0], [0.06, 0, 0]]
    assert "dissociated" not in result
