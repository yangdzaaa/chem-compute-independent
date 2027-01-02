"""Preserve a slab label without enabling simulation or training on it."""

import pytest
from chem_compute_ml.mlp_aimd import AimdFrameBinding, feedback_report, import_aimd_labels
from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpLabeledFrame,
    _aimd_digest,
    canonical_labels,
    check_dataset,
)
from packages.chem_compute_ml.tests.test_mlp_workflow import STATE, _label, _manifest


def test_bound_slab_preserves_nonperiodic_displacements_and_training_boundary():
    manifest = _manifest([2.6])
    frame = manifest["frames"][0]
    geom = frame["geometry"]
    geom["pbc"] = [True, True, False]
    frame["geometry_sha256"] = _aimd_digest(geom)
    frame["frame_id"] = _aimd_digest(dict(geometry=geom, source=frame["source"]))
    binding = AimdFrameBinding(
        frame_id=frame["frame_id"], split="train", parent_id="p", trajectory_id="t", electronic_state=STATE,
    )
    label = _label(frame, 0)  # Atom order reversed; one image wraps along the periodic x axis.

    def ingest():
        report = feedback_report(
            manifest, [label], method_ref=label["method_ref"], energy_kind=label["energy_kind"],
        )
        return import_aimd_labels(report, [binding], energy_reference="fixture")

    result = ingest()
    assert not result["surface_archive"]["training_eligible"]
    bound = MlpLabeledFrame.model_validate(result["frames"][0])
    assert bound.geometry.pbc == (True, True, False)
    assert result["frames"][0]["forces"] == label["forces_ev_per_angstrom"][::-1]
    with pytest.raises(MlpError, match="full_periodicity_required"):
        canonical_labels(bound)
    with pytest.raises(MlpError, match="full_periodicity_required"):
        check_dataset([bound], require_train=False)
    label["pbc"][2] = True
    with pytest.raises(MlpError, match="aimd_label_cell_or_pbc_changed"):
        ingest()
    label["pbc"][2] = False
    label["positions_angstrom"][0][2] += 9
    with pytest.raises(MlpError, match="aimd_label_geometry_changed"):
        ingest()
    label["cell_angstrom"][2][2] = 0
    with pytest.raises(MlpError, match="invalid_periodic_cell"):
        ingest()


def test_slab_rechecks_declared_qe_method_at_archive_boundary():
    manifest = _manifest([2.6])
    frame = manifest["frames"][0]
    geom = frame["geometry"]
    geom["pbc"] = [True, True, False]
    frame["geometry_sha256"] = _aimd_digest(geom)
    frame["frame_id"] = _aimd_digest(dict(geometry=geom, source=frame["source"]))
    binding = AimdFrameBinding(
        frame_id=frame["frame_id"], split="train", parent_id="p", trajectory_id="t", electronic_state=STATE,
    )
    cuts = dict(ecutwfc=45., ecutrho=200.)
    grid = dict(card="automatic", mesh=[4, 2, 1], offsets=[0, 0, 0])
    upfs = {"Na.upf": "a" * 64, "Cl.upf": "b" * 64}
    label = dict(
        _label(frame, 0), source_kind="native_output", force_source="qe_pwscf", energy_kind="potential_ev",
        qe_input_cutoffs_ry=cuts, qe_upf_review=dict(check="matched"),
        qe_kpoint_review=dict(check="on_grid", declared=grid),
        artifact_refs={"input_path": {"sha256": "c" * 64},
                       **{"qe_upf:" + k: {"sha256": v} for k, v in upfs.items()}},
    )
    report = feedback_report(manifest, [label], method_ref=label["method_ref"], energy_kind=label["energy_kind"])
    with pytest.raises(MlpError, match="aimd_qe_surface_contract_mismatch"):
        import_aimd_labels(report, [binding], energy_reference="fixture")
    contract = dict(input_cutoffs_ry=cuts, kpoints=grid, pbc=geom["pbc"], upf_sha256=upfs)
    report["mlp_lineage"] = dict(qe_surface_contract=contract)
    result = import_aimd_labels(report, [binding], energy_reference="fixture")
    assert result["surface_archive"]["qe_surface_contract"] == contract
    label["qe_input_cutoffs_ry"] = dict(cuts, ecutwfc=40.)
    with pytest.raises(MlpError, match="aimd_qe_surface_contract_mismatch"):
        import_aimd_labels(report, [binding], energy_reference="fixture")


@pytest.mark.parametrize("split,reassigned", [("test", "train"), ("train", "test")])
def test_import_respects_upstream_md_partition(split, reassigned):
    manifest = _manifest([2.6])
    frame = manifest["frames"][0]
    label = _label(frame, 0)
    report = feedback_report(manifest, [label], method_ref=label["method_ref"], energy_kind=label["energy_kind"])

    def ingest(role, **fields):
        binding = AimdFrameBinding(
            frame_id=frame["frame_id"], split=role, parent_id="family", trajectory_id="alias",
            electronic_state=STATE,
        )
        return import_aimd_labels(report | fields, [binding], energy_reference="fixture")

    for evidence in [
        dict(feedback_split=split),
        dict(mlp_bindings={frame["filename"]: dict(frame_id=frame["frame_id"], split=split)}),
        dict(mlp_lineage=dict(geometry_splits={frame["geometry_sha256"]: split})),
        dict(mlp_lineage=dict(trajectory_task_splits={frame["source"]["task_ref"]: split})),
    ]:
        assert ingest(split, **evidence)["status"] == "ok"
        with pytest.raises(MlpError, match="aimd_upstream_split_mismatch"):
            ingest(reassigned, **evidence)
