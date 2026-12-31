"""Identity screens with controlled geometry and mock native writers."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from chem_compute_gaussian.conformers import prepare_conformers
from packages.chem_compute_gaussian.tests.test_conformers import (
    native_installation as native_installation,
)
from packages.chem_compute_gaussian.tests.test_molecular_species_identity import (
    changed,
    hydroxylamine,
    mock_stages,
)


def reference(root, atoms):
    path = root / "reference.xyz"
    write(path, atoms)
    return dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                atom_map=list(range(len(atoms))), charge=0, multiplicity=1)


def review(tmp_path, target, frames, **updates):
    source = tmp_path / "frames.xyz"
    write(source, frames)
    ref = reference(tmp_path, target)
    ref.update(updates)
    result = prepare_conformers(dict(
        project_root=str(tmp_path), structure=str(source), workdir=str(tmp_path / "new"),
        charge=0, multiplicity=1, identity_reference=ref, review_only=True,
    ))
    assert result["status"] == "review" and not result["execution_performed"]
    assert not (tmp_path / "new").exists() and not result.get("gaussian_inputs")
    return result["identity_review"]["frames"]


def test_target_is_not_redefined_by_damaged_input(native_installation):
    request, _ = native_installation
    parent = hydroxylamine()
    spec = reference(Path(request["project_root"]), parent)
    for kind in ("dissociation", "water", "loss"):
        write(request["structure"], changed(parent, kind))
        result = prepare_conformers(dict(request, identity_reference=spec))
        assert result["status"] == "failed" and not Path(request["workdir"]).exists()
        assert result["identity_review"]["frames"][0]["excluded_from_target"]
    write(request["structure"], parent)
    assert prepare_conformers(dict(request, identity_reference=spec))["status"] == "preview"
    for patch in (dict(sha256="0"*64), dict(atom_map=[False, 1, 2, 3, 4]),
                  dict(atom_map=[0, 1, 2, 3, 3]), dict(multiplicity=3), dict(charge=False)):
        out = prepare_conformers(dict(request, identity_reference={**spec, **patch}))
        assert out["status"] == "failed"


def test_hydrogen_ownership_components_and_composition(tmp_path):
    parent = hydroxylamine()
    moved = parent.copy()
    moved.positions[2] = [1.95, -.8, 0]
    rows = review(tmp_path, parent, [parent, moved, changed(parent, "water"),
                                     changed(parent, "dissociation"), changed(parent, "loss"), parent])
    assert [r["status"] for r in rows] == ["same_connectivity", "proton_transfer_suspected",
                                           "water_formed", "dissociated", "composition_changed", "same_connectivity"]
    assert rows[1]["hydrogen_transfers"] == [dict(hydrogen=2, donor=0, acceptor=1)]
    assert rows[2]["new_water_atoms"] == [[1, 2, 4]] and rows[2]["hydrogen_transfers"]
    assert rows[3]["fragments"] == [[0, 2, 3], [1, 4]]
    assert not rows[4]["balanced"] and rows[4]["missing_atoms"] == {"H": 1}
    for i, row in enumerate(rows):
        assert row["frame_index"] == i and not row["target_graph_eligible"]
        assert row["excluded_from_target"] is (i not in (0, 5))


def test_anchor_exchange_preserves_complex_and_disconnected_reference(tmp_path):
    parent = Atoms("CuNO", positions=[[-1.85, 0, 0], [0, 0, 0], [1.2, 0, 0]])
    moved = parent.copy()
    moved.positions[0] = [3.05, 0, 0]
    split = parent.copy()
    split.positions[0] = [6, 0, 0]
    first, second = review(tmp_path, parent, [moved, split])
    assert first["status"] == "attachment_changed" and not first["dissociated"]
    assert second["dissociated"]
    assert review(tmp_path, split, [split])[0]["status"] == "same_connectivity"


def test_adjacent_changes_are_not_inferred_across_a_missing_mapping(tmp_path):
    original = hydroxylamine()
    original.new_array("atom_id", np.arange(len(original)))
    detached = changed(original, "dissociation")
    missing = original.copy()
    del missing.arrays["atom_id"]
    frames = [original, detached, detached, original, missing, detached]
    rows = review(tmp_path, original, frames)
    assert rows[1]["change_from_previous"]["broken_bonds"] == [[0, 1]]
    assert rows[2]["status"] == "dissociated" and "change_from_previous" not in rows[2]
    assert rows[3]["status"] == "same_connectivity"
    assert rows[3]["change_from_previous"]["formed_bonds"] == [[0, 1]]
    assert rows[4]["status"] == "mapping_unverified"
    assert rows[5]["status"] == "dissociated"
    assert all("change_from_previous" not in rows[i] for i in (0, 4, 5))


def test_mapped_ids_and_charge(native_installation, monkeypatch):
    request, parent = native_installation
    parent.new_array("atom_id", np.array([6, 2, 3]))
    original = parent[[1, 0, 2]]
    write(request["structure"], original)
    ref = reference(Path(request["project_root"]), parent)
    ref["atom_map"] = [1, 0, 2]
    wrong = original.copy()
    wrong.info["multiplicity"] = 3
    missing = original.copy()
    del missing.arrays["atom_id"]
    swapped = original[[2, 1, 0]]
    rows = review(Path(request["project_root"]), parent, [wrong, missing, swapped, original], atom_map=ref["atom_map"])
    assert [x["excluded_from_target"] for x in rows] == [True, True, True, False]
    mock_stages(monkeypatch, missing, [wrong, missing])
    result = prepare_conformers(dict(request, identity_reference=ref, dry_run=False))
    assert result["status"] == "ok"
    assert result["excluded_species_count"] == 1 and result["clusters"][0]["native_frame_index"] == 1
    assert read(result["output"]).arrays["atom_id"].tolist() == [2, 6, 3]


def test_periodic_dihedral_is_shortest_signed_difference(tmp_path):
    parent = Atoms("HOOH", positions=[[0, .96, 0], [0, 0, 0], [1.47, 0, 0], [1.47, .96, 0]])
    parent.set_dihedral(0, 1, 2, 3, 359)
    rotated = parent.copy()
    rotated.set_dihedral(0, 1, 2, 3, 1)
    row = review(tmp_path, parent, [rotated], measures=[{"atoms": [0, 1, 2, 3], "max_abs_delta": 1.5},
                                                       {"atoms": [1, 2]}, {"atoms": [0, 1, 2]}])[0]
    assert [m["delta"] for m in row["measures"]] == pytest.approx([2, 0, 0], abs=1e-5)
    assert row["excluded_from_target"] and "geometry_outside_tolerance" in row["blockers"]


def test_invalid_electronic_state_does_not_hide_missing_hydrogen(tmp_path):
    parent = hydroxylamine()
    parent.info.update(charge=0, multiplicity=1)
    missing = changed(parent, "loss")
    unknown = parent.copy()
    unknown.info["multiplicity"] = 2
    bad, spin, good = review(tmp_path, parent, [missing, unknown, parent])
    assert bad["status"] == "composition_changed" and bad["missing_atoms"] == {"H": 1}
    assert "invalid_electronic_state" in bad["blockers"] and bad["excluded_from_target"]
    assert spin["status"] == "unverified" and spin["excluded_from_target"]
    assert not good["excluded_from_target"]


def test_review_frame_pin_and_fail_closed_limits(native_installation):
    request, water = native_installation
    root = Path(request["project_root"])
    request.update(identity_reference=reference(root, water), review_only=True)
    path = Path(request["structure"])
    result = prepare_conformers(request)
    sha = result["identity_review"]["frames"][0]["frame_sha256"]
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert prepare_conformers(dict(request, dry_run=False))["status"] == "failed"
    path.write_bytes(path.read_bytes() * 129)
    assert prepare_conformers(request)["blockers"] == ["identity_review_frame_limit"]
    assert prepare_conformers(dict(request, input_sha256=sha))["blockers"] == ["conformer_input_sha256_mismatch"]
    path.write_text("3\ntruncated\nH 0 0 0\n")
    assert prepare_conformers(request)["status"] == "failed"
    write(path, water)
    ok = prepare_conformers(dict(request, review_only=False, input_sha256=sha))
    assert ok["status"] == "preview" and not Path(request["workdir"]).exists()


def test_reference_replaced_during_native_calculation(native_installation, monkeypatch):
    request, water = native_installation
    root = Path(request["project_root"])
    spec = reference(root, water)
    mock_stages(monkeypatch, water)
    from chem_compute_gaussian import conformers

    run = conformers.run_local_process

    def replace(*args, **kwargs):
        (root / spec["path"]).write_text("superseded")
        return run(*args, **kwargs)

    monkeypatch.setattr(conformers, "run_local_process", replace)
    req = dict(request, identity_reference=spec, dry_run=False, search=False, gaussian_route="# HF/STO-3G")
    assert prepare_conformers(req)["blockers"] == ["identity_reference_sha256_mismatch"]
    assert not (Path(request["workdir"]) / "candidates.extxyz").exists()
