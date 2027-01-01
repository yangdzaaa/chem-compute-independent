"""Rotating a constrained slab must rotate the allowed Cartesian step and its force together."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.io.jsonio import encode

from chem_compute_ml import local_worker, mlp_dynamics


def _pair():
    return Atoms(
        "Cu2", cell=[[0, 5, 5], [5, 0, 5], [5, 5, 0]], pbc=True,
        positions=[[0, 0, 0], [1.25, 1.55, 1.32]],
    )


@pytest.mark.parametrize("optimizer", ["FIRE", "BFGS"])
@pytest.mark.parametrize("mask", [(False, True, True), (True, False, False)])
def test_skew_optimization_uses_physical_active_gradient(monkeypatch, optimizer, mask):
    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), "fixture"))
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {})
    frames = []
    for angle in (0, 40, 90, 160):
        atoms = _pair()
        atoms.rotate(angle, "z", rotate_cell=True)
        atoms.set_constraint([FixAtoms(indices=[0]), FixScaled(1, mask=mask)])
        frames.append(atoms)
    response = local_worker._evaluate(dict(
        model_id="chgnet", optimizer_id=optimizer, max_steps=2, fmax_ev_per_angstrom=1e-4,
        capture_trajectory=True, content_identity=True,
        candidates=[dict(candidate_id=f"frame-{i}", encoded_frame=encode(a)) for i, a in enumerate(frames)],
    ))
    displacements = []
    for atoms, row in zip(frames, response["records"], strict=True):
        before, *_, after = row["snapshots"]
        allowed = atoms.cell[~np.array(mask)]
        raw = np.asarray(before["raw_forces"])[1]
        projection = allowed.T @ np.linalg.lstsq(allowed.T, raw, rcond=None)[0]
        assert before["active_max"] == pytest.approx(np.linalg.norm(projection))
        assert row["optimizer_converged"] == (after["active_max"] < 1e-4)
        assert row["energy_ev"] < before["energy_ev"]
        delta = np.array(row["fractional_coordinates"]) - atoms.get_scaled_positions(wrap=False)
        np.testing.assert_allclose(delta[0], 0, atol=1e-12)
        np.testing.assert_allclose(delta[1, list(mask)], 0, atol=1e-12)
        displacements.append(delta[1])
    np.testing.assert_allclose(displacements[1:], [displacements[0]] * 3, atol=1e-12)


def test_joint_direct_and_cartesian_masks_use_the_intersection():
    atoms = _pair()
    atoms.set_constraint([FixScaled(1, [True, False, False]), FixCartesian(1, [True, False, False])])
    active = np.array([[1., 2., 3.], [1., 3., 4.]])
    initial = atoms.positions.copy()
    atoms.set_constraint(local_worker.optimizer_constraints(atoms))
    atoms.set_positions(initial + active)
    for constraint in atoms.constraints:
        constraint.adjust_forces(atoms, active)
    # dx = 0 and -dx + dy + dz = 0 leave just the line parallel to y-z.
    np.testing.assert_allclose(active[1], [0, -0.5, 0.5], atol=1e-12)
    np.testing.assert_allclose(atoms.positions - initial, active, atol=1e-12)
    np.testing.assert_allclose(active[0], [1, 2, 3])


@pytest.mark.parametrize(("mode", "steps", "threshold", "expected"), [
    ("fixed", 0, 0.05, True), ("fixed", 3, 0.05, True), ("fixed", 0, 0.02, False),
    ("variable", 0, 0.05, True), ("variable", 3, 0.05, True), ("variable", 0, 0.02, False),
])
def test_fitted_endpoint_retains_initial_convergence(monkeypatch, mode, steps, threshold, expected):
    from chem_compute_ml.mlp_fitting import PotentialArtifact
    from chem_compute_ml.mlp_fitting_data import MlpGeometry

    atoms = _pair()
    settings = dict(
        geometry=MlpGeometry.from_ase(atoms), cell_mode=mode, steps=steps,
        fmax_ev_per_angstrom=0.05, max_step_angstrom=0.02,
    )
    if mode == "fixed":
        settings.update(fixed_indices=[0], fmax_ev_per_angstrom=threshold)
    else:
        settings.update(stress_fmax_ev_per_angstrom3=threshold)
    # A second geometry has no reference and must never be requested at an accepted endpoint.
    calc = SinglePointCalculator(
        atoms, energy=0., forces=[[4. if mode == "fixed" else -0.02, 0., 0.], [0.02, 0., 0.]],
        stress=[0.02, 0., 0., 0., 0., 0.],
    )
    monkeypatch.setattr(mlp_dynamics, "load_mlp_calculator", lambda *_: calc)
    artifact = PotentialArtifact(
        version="chem_compute_mlp.chgnet_small.v1", dataset_sha256="b" * 64,
        method_ref="fixture", energy_reference="fixed", energy_kind="total_energy",
        atomic_reference_ev={"Cu": 0.}, seen_groups=(), seen_geometry_sha256=(),
        evidence_kinds=("synthetic",), compositions=({"Cu": 2},), weights_f32le_base64="AAAAAA==",
        runtime_versions={}, stress_trained=True, volume_per_atom_angstrom3=(1., 200.),
        min_distance_angstrom=0.5,
    )
    result = mlp_dynamics.relax_mlp_geometry(settings, artifact, "a" * 64)
    assert result["status"] == ("ok" if expected else "partial")
    assert result["converged"] is expected and result["completed_steps"] == 0
    assert result["final_active_fmax_ev_per_angstrom"] == 0.02
    assert result["frames"][0]["geometry"] == settings["geometry"].model_dump(mode="json")


@pytest.mark.parametrize("direction, expected", [([1, 1, 0], [0, 0, 0]), ([0, 1, 1], [0, 3, 3])])
def test_line_and_plane_intersection_matches_displacement(direction, expected):
    from ase.constraints import FixedLine, FixedPlane

    atoms = _pair()
    atoms.set_constraint([FixedLine([0, 1], direction), FixedPlane(1, [1, 0, 0])])
    atoms.set_constraint(local_worker.optimizer_constraints(atoms))
    initial = atoms.positions.copy()
    force = np.array([[1., 2., 4.], [1., 2., 4.]])
    atoms.set_positions(initial + force)
    for constraint in atoms.constraints:
        constraint.adjust_forces(atoms, force)
    np.testing.assert_allclose(force[1], expected, atol=1e-12)
    line = np.asarray(direction)
    np.testing.assert_allclose(force[0], line * (line @ [1., 2., 4.]) / (line @ line), atol=1e-12)
    np.testing.assert_allclose(atoms.positions - initial, force, atol=1e-12)
