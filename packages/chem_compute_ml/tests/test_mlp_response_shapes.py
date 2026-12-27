"""A missing force row must not broadcast across atoms or disappear under FixAtoms."""

from types import SimpleNamespace

import numpy as np
import pytest
from chem_compute_ml.mlp_fitting_data import MlpError

from chem_compute_ml import mlp_dynamics, mlp_fitting


@pytest.mark.parametrize("bad", ["forces", "stress", "missing_force", "energy"])
@pytest.mark.parametrize("backend", ["chgnet", "sevennet"])
def test_training_rejects_broadcastable_predictions_before_update(monkeypatch, backend, bad):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1, bias=False)
    initial = model.weight.detach().clone()

    def predict(*args, **kwargs):
        scalar = model.weight.sum()
        force = scalar.expand(1 if bad == "forces" else 2, 3)
        energy = scalar.expand(2) if bad == "energy" else scalar
        if backend == "sevennet":
            result = {
                key.PRED_TOTAL_ENERGY: energy,
                key.PRED_FORCE: force,
                key.PRED_STRESS: scalar.expand(5 if bad == "stress" else 6),
            }
            if bad == "missing_force":
                del result[key.PRED_FORCE]
            return result
        stress = scalar.expand(1 if bad == "stress" else 3, 3)
        return dict(e=[energy], f=[] if bad == "missing_force" else [force], s=[stress])

    if backend == "sevennet":
        key = pytest.importorskip("sevenn._keys")
    monkeypatch.setattr(model, "forward", predict)
    request = SimpleNamespace(
        backend=backend, seed=13, epochs=1, learning_rate=0.01,
        learning_rate_decay=None, force_weight=1, stress_weight=1,
    )
    graph = SimpleNamespace(num_atoms=2, clone=lambda: None)
    prepared = [(graph, 2., torch.zeros(2, 3), torch.zeros(3, 3), 1.)]
    with pytest.raises(MlpError, match="invalid_training_prediction_shape"):
        mlp_fitting._train(request, model, prepared, torch)
    assert torch.equal(model.weight.detach(), initial)


@pytest.fixture
def injected(monkeypatch):
    pytest.importorskip("torch")
    from ase import Atoms
    from chem_compute_ml.mlp_fitting_data import MlpGeometry

    geometry = MlpGeometry.from_ase(Atoms(
        "Cu2", positions=[[0, 0, 0], [2.4, 0, 0]], cell=[7., 7., 7.], pbc=True,
    ))
    artifact = mlp_fitting.PotentialArtifact(
        version=mlp_fitting.MODEL_VERSION, dataset_sha256="b" * 64, method_ref="fixture",
        energy_reference="fixed", energy_kind="total_energy", atomic_reference_ev={"Cu": 0.},
        seen_groups=(), seen_geometry_sha256=(), evidence_kinds=("synthetic",),
        compositions=({"Cu": 2},), weights_f32le_base64="AAAAAA==",
        runtime_versions={}, stress_trained=True, volume_per_atom_angstrom3=(1., 200.),
        min_distance_angstrom=0.5,
    )
    good = dict(e=0., f=np.array([[2., 0., 0.], [-2., 0., 0.]]), s=np.zeros((3, 3)))
    replies = [good]
    model = SimpleNamespace(eval=lambda: None, predict_graph=lambda *_args, **_kw: replies.pop(0))
    monkeypatch.setattr(mlp_fitting, "_load", lambda *_: (model, artifact))
    monkeypatch.setattr(mlp_fitting, "_graph", lambda *_: None)
    return artifact, geometry, good, replies


@pytest.mark.parametrize("forces", [np.zeros((1, 3)), np.zeros((2, 1))])
def test_truncated_force_cannot_converge_at_step_zero(injected, forces):
    artifact, geometry, good, replies = injected
    replies.insert(0, dict(good, f=forces))
    settings = dict(
        geometry=geometry, fixed_indices=[0], steps=0,
        fmax_ev_per_angstrom=0.05, max_step_angstrom=0.02,
    )
    result = mlp_dynamics.relax_mlp_geometry(settings, artifact, "a" * 64)
    assert result["status"] == "blocked", result
    assert result["code"] == "invalid_prediction_shape"
    assert "converged" not in result
    retry = mlp_dynamics.relax_mlp_geometry(settings, artifact, "a" * 64)
    assert retry["status"] == "partial" and not retry["converged"]
    assert retry["final_active_fmax_ev_per_angstrom"] == 2.


@pytest.mark.parametrize("defect", ["missing", "shape", "nan", "stress"])
def test_batch_recovers_without_caching_a_broken_force_response(injected, defect):
    artifact, geometry, good, replies = injected
    bad = dict(good)
    if defect == "missing":
        bad.pop("f")
    elif defect == "shape":
        bad["f"] = good["f"][:1]
    elif defect == "stress":
        bad["s"] = np.zeros((1, 3))
    else:
        bad["f"] = np.full((2, 3), np.nan)
    replies.insert(0, bad)
    result = mlp_fitting.score_mlp_frames(artifact, "a" * 64, [geometry] * 3)
    assert result["status"] == "partial"
    assert result["evaluated_frames"] == 2 and result["reused_frames"] == 1
    rejected, recovered, duplicate = result["records"]
    assert rejected["code"] == ("nonfinite_prediction" if defect == "nan" else "invalid_prediction_shape")
    assert "forces_ev_per_angstrom" not in rejected
    assert recovered["forces_ev_per_angstrom"] == duplicate["forces_ev_per_angstrom"] == good["f"].tolist()
    assert not replies


@pytest.mark.parametrize("defect", ["force", "stress", "nan"])
def test_sevennet_retry_clears_inner_ase_cache(injected, monkeypatch, defect):
    from ase.calculators.calculator import Calculator

    artifact, geometry, good, _ = injected
    artifact = artifact.model_copy(update={"version": mlp_fitting.mlp_sevennet.VERSION})
    attempts = []

    class Transient(Calculator):
        implemented_properties = ("energy", "forces", "stress")

        def calculate(self, atoms, properties, system_changes):
            super().calculate(atoms, properties, system_changes)
            attempts.append(1)
            # ASE accepts full Cartesian stress as well as a Voigt vector.
            stress = np.array([[1., 6., 5.], [6., 2., 4.], [5., 4., 3.]])
            self.results = dict(energy=0., forces=good["f"], stress=stress)
            if len(attempts) == 1:
                if defect == "force":
                    self.results["forces"] = good["f"][:1]
                elif defect == "stress":
                    self.results["stress"] = np.zeros(5)
                else:
                    self.results["energy"] = np.nan

    monkeypatch.setattr(mlp_fitting, "_load", lambda *_: (SimpleNamespace(eval=lambda: None), artifact))
    monkeypatch.setattr(mlp_fitting.mlp_sevennet, "calculator", lambda _: Transient())
    result = mlp_fitting.score_mlp_frames(artifact, "a" * 64, [geometry] * 3)
    assert result["status"] == "partial"
    assert len(attempts) == 2 and result["reused_frames"] == 1
    rejected, recovered, duplicate = result["records"]
    assert rejected["code"] == ("nonfinite_prediction" if defect == "nan" else "invalid_prediction_shape")
    assert recovered["forces_ev_per_angstrom"] == duplicate["forces_ev_per_angstrom"] == good["f"].tolist()
    assert recovered["stress_ev_per_angstrom3"] == duplicate["stress_ev_per_angstrom3"] == [1, 2, 3, 4, 5, 6]
