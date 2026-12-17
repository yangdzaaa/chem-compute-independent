from __future__ import annotations

import io
import json
import math
from copy import deepcopy
from typing import ClassVar

import numpy as np
import pytest
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement
from chem_compute_ml.mlp_dynamics import (
    DynamicsRequest,
    _run_segment,
    run_mlp_dynamics,
    trajectory_segment_extxyz,
)
from chem_compute_ml.mlp_fitting import fit_mlp, load_mlp_calculator, score_mlp_frames
from chem_compute_ml.mlp_fitting_data import MlpError, digest, frame_from_force_reference
from chem_compute_ml.mlp_neb import NebRequest, _run_neb

from chem_compute_ml import local_worker

GEOMETRY = {
    "species": ["Si", "Si"],
    "positions_angstrom": [[0, 0, 0], [2.5, 0, 0]],
    "cell_angstrom": [[8, 0, 0], [0, 8, 0], [0, 0, 8]],
    "pbc": [True, True, True],
}


def settings(**changes):
    return {
        "trajectory_id": "isolated-silicon-pair",
        "parent_id": "independent-pair",
        "geometry": deepcopy(GEOMETRY),
        "ensemble": "nve",
        "timestep_fs": 0.25,
        "seed": 33,
        "fixed_indices": [0],
        "initial_momenta_ase": [[0, 0, 0], [0, 0, 0]],
        "sample_stride": 2,
        "candidate_stride": 3,
        "max_active_force_ev_per_angstrom": 5,
        "max_step_displacement_angstrom": 0.2,
        "max_temperature_k": 4000,
        "max_nve_drift_ev_per_mobile_atom": 5e-5,
        **changes,
    }


class HarmonicPair(Calculator):
    implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        delta = self.atoms.positions[1, 0] - 2.3
        self.results = {
            "energy": 0.75 * delta**2,
            "forces": np.array([[0, 0, 0], [-1.5 * delta, 0, 0]]),
        }


def analytic_segment(request, steps, previous=None, calculator=None):
    return _run_segment(
        DynamicsRequest.model_validate(request),
        HarmonicPair() if calculator is None else calculator,
        "a" * 64,
        {"ase": "fixture"},
        ("synthetic",),
        steps,
        previous["checkpoint"] if previous else None,
        previous["checkpoint_sha256"] if previous else None,
        0,
    )


def test_nve_solution_and_drift_stop():
    request = settings()
    result = analytic_segment(request, 48)
    assert result["status"] == "ok", result["stop"]
    atom_mass = 28.085
    period_argument = math.sqrt(1.5 / atom_mass) * 48 * request["timestep_fs"] * units.fs
    x_exact = 2.3 + 0.2 * math.cos(period_argument)
    assert result["last_good"]["geometry"]["positions_angstrom"][1][0] == pytest.approx(
        x_exact, abs=3e-6
    )
    assert result["max_nve_abs_drift_ev_per_mobile_atom"] < 2e-6
    request["max_nve_drift_ev_per_mobile_atom"] = 1e-10
    stopped = analytic_segment(request, 10)
    assert stopped["status"] == "stopped"
    assert stopped["stop"]["code"] == "nve_energy_drift_exceeded"
    assert stopped["stop"]["rejected_step"] == stopped["end_step"] + 1


def test_nvt_thermostat_approaches_equipartition_and_restarts():
    request = settings(
        ensemble="nvt",
        timestep_fs=1,
        temperature_k=200,
        friction_per_fs=0.1,
        max_nve_drift_ev_per_mobile_atom=None,
        candidate_stride=None,
        sample_stride=1,
    )
    whole = analytic_segment(request, 900)
    first = analytic_segment(request, 400)
    resumed = analytic_segment(request, 500, first)
    assert whole["status"] == resumed["status"] == "ok"
    assert whole["checkpoint"] == resumed["checkpoint"]
    assert [row["temperature_k"] for row in whole["frames"][401:]] == [
        row["temperature_k"] for row in resumed["frames"]
    ]
    temperatures = [row["temperature_k"] for row in resumed["frames"]]
    mean_temperature = np.mean(temperatures)
    assert mean_temperature == pytest.approx(200, rel=0.35)
    assert resumed["sampled_temperature"]["mean_k"] == pytest.approx(mean_temperature)
    assert resumed["sampled_temperature"]["lag_one_correlation"] == pytest.approx(
        np.corrcoef(temperatures[:-1], temperatures[1:])[0, 1]
    )


def test_displacement_and_backend_failure_preserve_last_accepted_state():
    stopped = analytic_segment(
        settings(max_step_displacement_angstrom=1e-10, sample_stride=1, candidate_stride=1), 5
    )
    assert stopped["stop"]["code"] == "step_displacement_limit_exceeded"
    assert stopped["end_step"] == 0
    assert stopped["relabel_candidates"] == []

    class BrokenAfterOneStep(HarmonicPair):
        calls = 0

        def calculate(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("injected calculator failure")
            super().calculate(*args, **kwargs)

    request = settings(sample_stride=1, candidate_stride=1)
    partial = analytic_segment(request, 5, calculator=BrokenAfterOneStep())
    assert partial["stop"]["code"] == "backend_failure"
    assert partial["end_step"] == 1
    assert [row["step"] for row in partial["frames"]] == [0, 1]
    assert [row["step"] for row in partial["relabel_candidates"]] == [1]
    resumed = analytic_segment(request, 4, partial)
    uninterrupted = analytic_segment(request, 5)
    assert resumed["checkpoint"] == uninterrupted["checkpoint"]


def test_requested_stress_rejects_unsampled_step_before_checkpoint():
    class StressPair(HarmonicPair):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            distance = self.atoms.positions[1, 0]
            self.results["stress"] = np.array(
                [0, 0, 0, 0, 0, np.nan if 2.4997 < distance < 2.5 else 0]
            )

    request = settings(record_stress=True, sample_stride=4, candidate_stride=None)
    whole = analytic_segment(request, 5, calculator=StressPair())
    short = analytic_segment(request, 1, calculator=StressPair())
    assert whole["stop"]["code"] == short["stop"]["code"] == "nonfinite_dynamics_stress"
    assert whole["stop"]["rejected_step"] == short["stop"]["rejected_step"] == 1
    assert whole["checkpoint_sha256"] == short["checkpoint_sha256"]
    assert whole["last_good"]["stress_tensile_ev_per_angstrom3"] == [0] * 6


@pytest.fixture(scope="module")
def silicon_model():
    pytest.importorskip("chgnet")
    frames = []
    for index, distance in enumerate((2.30, 2.50, 2.75, 2.60)):
        geometry = deepcopy(GEOMETRY)
        geometry["positions_angstrom"][1][0] = distance
        d = distance - 2.4
        frames.append(
            frame_from_force_reference(
                {
                    "geometry": geometry,
                    "forces_ev_per_angstrom": [[0.4 * d, 0, 0], [-0.4 * d, 0, 0]],
                    "force_basis": "raw",
                },
                source={
                    "evidence_kind": "synthetic",
                    "source_ref": f"silicon-fixture-{index}",
                    "source_sha256": digest(["silicon-fixture", index]),
                    "source_frame_index": 0,
                    "source_version": "analytic.v1",
                    "method_ref": "analytic-silicon-pair",
                    "energy_reference": "zero-at-pair-equilibrium",
                    "energy_kind": "total_energy",
                    "electronic_converged": True,
                },
                energy_ev=0.2 * d**2,
                frame_id=f"silicon-frame-{index}",
                parent_id=f"silicon-parent-{index}",
                trajectory_id=f"silicon-traj-{index}",
                split="test" if index == 3 else "train",
            )
        )
    result = fit_mlp(
        {
            "frames": frames,
            "seed": 9,
            "epochs": 8,
            "learning_rate": 0.005,
            "force_weight": 1,
            "min_distance_angstrom": 1.5,
        }
    )
    assert result["status"] == "ok", result
    return result["artifact"], result["model_sha256"]


@pytest.mark.parametrize("ensemble", ["nve", "nvt"])
def test_production_segments_restart_and_seed(silicon_model, ensemble):
    options = {}
    if ensemble == "nvt":
        options = {
            "ensemble": "nvt",
            "temperature_k": 240,
            "initial_temperature_k": 180,
            "initial_momenta_ase": None,
            "friction_per_fs": 0.02,
            "max_nve_drift_ev_per_mobile_atom": None,
        }
    request = settings(**options)
    full = run_mlp_dynamics(request, *silicon_model, segment_steps=12)
    first = run_mlp_dynamics(request, *silicon_model, segment_steps=5)
    previous = json.loads(json.dumps(first["checkpoint"], allow_nan=False))
    second = run_mlp_dynamics(
        request,
        *silicon_model,
        segment_steps=7,
        checkpoint=previous,
        checkpoint_sha256=first["checkpoint_sha256"],
    )
    assert full["status"] == first["status"] == second["status"] == "ok", (full, first, second)
    assert full["checkpoint"] == second["checkpoint"]
    assert full["frames"] == first["frames"] + second["frames"]
    assert full["relabel_candidates"] == first["relabel_candidates"] + second["relabel_candidates"]
    for row in full["frames"]:
        assert row["geometry"]["positions_angstrom"][0] == [0, 0, 0]
        assert row["momenta_ase"][0] == [0, 0, 0]
    if ensemble == "nvt":
        different = run_mlp_dynamics({**request, "seed": 34}, *silicon_model, segment_steps=12)
        assert (
            different["checkpoint"]["positions_angstrom"]
            != full["checkpoint"]["positions_angstrom"]
        )
        assert different["max_nve_abs_drift_ev_per_mobile_atom"] is None


def test_variable_cell_relaxation_requires_stress_trained_artifact(silicon_model):
    from chem_compute_ml.mlp_dynamics import relax_mlp_geometry

    artifact, model_sha = silicon_model
    result = relax_mlp_geometry({
        "geometry": GEOMETRY,
        "electronic_state": None,
        "cell_mode": "variable",
        "steps": 1,
        "fmax_ev_per_angstrom": 0.1,
        "max_step_angstrom": 0.01,
        "stress_fmax_ev_per_angstrom3": 0.01,
    }, artifact, model_sha)
    assert result["code"] == "variable_cell_model_not_stress_trained"


def test_checkpoint_and_request_tamper(silicon_model):
    request = settings()
    first = run_mlp_dynamics(request, *silicon_model, segment_steps=3)
    checkpoint, sha = first["checkpoint"], first["checkpoint_sha256"]
    tampered = deepcopy(checkpoint)
    tampered["positions_angstrom"][1][0] += 0.1
    rejected = run_mlp_dynamics(
        request, *silicon_model, segment_steps=1, checkpoint=tampered, checkpoint_sha256=sha
    )
    assert rejected["code"] == "checkpoint_digest_mismatch"
    changed_cell = deepcopy(request["geometry"])
    changed_cell["cell_angstrom"][0][0] += 0.05
    for change in ({"timestep_fs": 0.5}, {"geometry": changed_cell}):
        rejected = run_mlp_dynamics(
            {**request, **change},
            *silicon_model,
            segment_steps=1,
            checkpoint=checkpoint,
            checkpoint_sha256=sha,
        )
        assert rejected["code"] == "checkpoint_run_mismatch"
    new_cell = run_mlp_dynamics(
        {**request, "geometry": changed_cell}, *silicon_model, segment_steps=1
    )
    assert new_cell["status"] == "ok" and new_cell["run_sha256"] != first["run_sha256"]
    assert (
        run_mlp_dynamics(settings(fixed_indices=[0, 1]), *silicon_model, segment_steps=1)["code"]
        == "invalid_input"
    )


def test_candidate_export_feeds_hot_scoring_worker(silicon_model, tmp_path, monkeypatch):
    request = settings()
    segment = run_mlp_dynamics(request, *silicon_model, segment_steps=12)
    candidates = segment["relabel_candidates"]
    text = trajectory_segment_extxyz(segment, candidates_only=True)
    altered = deepcopy(segment)
    altered["relabel_candidates"][0]["geometry"]["positions_angstrom"][1][0] += 0.1
    with pytest.raises(MlpError, match="segment_payload_digest_mismatch"):
        trajectory_segment_extxyz(altered, candidates_only=True)
    path = tmp_path / "candidates.extxyz"
    path.write_text(text, encoding="utf-8")
    exported = read(io.StringIO(text), "::", format="extxyz")
    assert len(exported) == len(candidates) == 4
    assert all(atom.info["label_status"] == "unlabeled" and atom.calc is None for atom in exported)
    assert [atoms.info["candidate_id"] for atoms in exported] == [
        row["candidate_id"] for row in candidates
    ]
    trajectory = read(io.StringIO(trajectory_segment_extxyz(segment)), ":", format="extxyz")
    assert [atoms.info["md_step"] for atoms in trajectory] == list(range(0, 13, 2))
    assert trajectory[-1].constraints[0].index.tolist() == [0]
    np.testing.assert_allclose(
        trajectory[-1].get_momenta(), segment["last_good"]["momenta_ase"], atol=1e-8
    )

    loads = []

    def load(_):
        loads.append(True)
        return load_mlp_calculator(*silicon_model), "0.4.2"

    # Supply the data-only loader at the existing worker's calculator factory.
    monkeypatch.setattr(local_worker, "_calculator", load)
    result = local_worker._evaluate(
        {
            "candidates": [
                {"candidate_id": row["candidate_id"], "path": str(path), "frame": i}
                for i, row in enumerate(candidates)
            ],
            "optimizer_id": "none",
        }
    )
    assert loads == [True]
    assert result["status"] == "ok"
    assert [row["calculator_evaluations"] for row in result["records"]] == [1] * 4
    direct = score_mlp_frames(*silicon_model, [row["geometry"] for row in candidates])
    assert direct["loads"] == 1 and direct["successful_frames_per_second"] > 0
    rows = []
    for candidate, score, reference in zip(
        candidates, result["records"], direct["records"], strict=True
    ):
        assert score["energy_ev"] == pytest.approx(reference["energy_ev"], abs=2e-7)
        np.testing.assert_allclose(
            score["forces_ev_per_angstrom"], reference["forces_ev_per_angstrom"], atol=2e-7
        )
        rows.append(
            {
                **score,
                "status": "ok",
                "model": silicon_model[1],
                "comparison_group": candidate["comparison_group"],
            }
        )
    ranked = mlip_compare_model_agreement({"result_rows": rows, "top_k": 2})
    assert ranked["status"] == "ok", ranked
    print(
        f"Hot scoring {direct['successful_frames_per_second']:.1f} frames/s, "
        f"MD {segment['steps_per_second']:.1f} steps/s, Torch {result['runtime_resources']['torch_num_threads']} thread"
    )


def _neb_request(**changes):
    initial = deepcopy(GEOMETRY)
    final = deepcopy(GEOMETRY)
    initial["positions_angstrom"][1][0] = 2.2
    final["positions_angstrom"][1][0] = 2.8
    initial["positions_angstrom"][1][1] = 0.1
    final["positions_angstrom"][1][1] = 0.1
    return {
        "trajectory_id": "neb-pair",
        "parent_id": "neb-parent",
        "initial": initial,
        "final": final,
        "internal_images": 3,
        "steps": 6,
        "fmax_ev_per_angstrom": 1e-5,
        "max_step_angstrom": 0.01,
        "candidate_count": 2,
        "fixed_indices": [0],
        **changes,
    }


class DoubleWell(HarmonicPair):
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        x, y, _ = self.atoms.positions[1] - self.atoms.positions[0]
        x = (x - 2.5) / 0.3
        force = np.array([-4 * x * (x * x - 1) / 0.3, -3 * y, 0])
        self.results = {"energy": (x * x - 1) ** 2 + 1.5 * y * y, "forces": np.array([-force, force])}


def _analytic_neb(request, steps, checkpoint=None, calculator=None):
    return _run_neb(
        NebRequest.model_validate(request),
        DoubleWell() if calculator is None else calculator,
        "b" * 64,
        {"ase": "fixture"},
        segment_steps=steps,
        checkpoint=checkpoint,
        checkpoint_sha256=digest(checkpoint) if checkpoint is not None else None,
    )


def test_neb_path_checkpoint_and_candidate_identity():
    request = _neb_request()
    whole = _analytic_neb(request, 6)
    first = _analytic_neb(request, 3)
    resumed = _analytic_neb(request, 3, first["checkpoint"])
    assert whole["status"] == resumed["status"] == "ok"
    assert whole["checkpoint"] == resumed["checkpoint"]
    automatic = _analytic_neb(request, None, first["checkpoint"])
    assert automatic["checkpoint"] == whole["checkpoint"]
    assert _analytic_neb(request, None, whole["checkpoint"])["completed_steps"] == 0
    assert whole["path"] == resumed["path"]
    assert whole["path_sha256"] == digest(whole["path"])
    assert len(whole["path"]) == 5
    assert whole["path"][0]["geometry"] == request["initial"]
    assert whole["path"][-1]["geometry"] == request["final"]
    assert whole["completed_steps"] == 6
    assert whole["accepted_band_image_evaluations"] == 5 + 6 * 3
    assert [row["geometry"] for row in whole["path"][1:-1]] != [
        row["geometry"] for row in first["path"][1:-1]
    ]
    assert len(whole["relabel_candidates"]) == 2
    assert "neb_energy_peak" in whole["relabel_candidates"][0]["triggers"]
    assert "neb_raw_force_peak" in whole["relabel_candidates"][1]["triggers"]


def test_neb_known_barrier_and_stays_converged():
    request = _neb_request(climb=True)
    for endpoint in ("initial", "final"):
        request[endpoint]["positions_angstrom"][1][1] = 0
    band = _analytic_neb(request, 3)
    assert band["converged"] and band["completed_steps"] == 0
    assert band["barrier_ev"] == pytest.approx(1.0, abs=1e-12)
    assert band["peak_interior"] and band["peak_image"] == 2
    assert _analytic_neb(request, 3, band["checkpoint"])["checkpoint"] == band["checkpoint"]


def test_neb_restores_last_evaluated_band_after_bad_trial():
    class RejectTrial(DoubleWell):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            if atoms.positions[1][1] < 0.099:
                raise MlpError("trial_outside_test_domain")
            super().calculate(atoms, properties, system_changes)

    stopped = _analytic_neb(_neb_request(), 4, calculator=RejectTrial())
    assert stopped["status"] == "stopped"
    assert stopped["stop"]["rejected_step"] == stopped["end_step"] + 1
    assert stopped["checkpoint"]["internal_positions"] == [
        row["geometry"]["positions_angstrom"] for row in stopped["path"][1:-1]
    ]
    recovered = _analytic_neb(_neb_request(), 3, stopped["checkpoint"])
    assert recovered["checkpoint"] == _analytic_neb(_neb_request(), 3)["checkpoint"]


def test_neb_rejects_endpoint_and_checkpoint_tampering():
    mismatch = _neb_request(final={**GEOMETRY, "positions_angstrom": [[0, 0, 0], [2.8, 0, 0]],
                                  "cell_angstrom": [[8.1, 0, 0], [0, 8, 0], [0, 0, 8]]})
    with pytest.raises(ValueError, match="neb_endpoint_cell_mismatch"):
        NebRequest.model_validate(mismatch)
    first = _analytic_neb(_neb_request(), 2)
    broken = deepcopy(first["checkpoint"])
    broken["internal_positions"][1][1][0] += 0.01
    with pytest.raises(MlpError, match="neb_checkpoint_digest_mismatch"):
        _run_neb(
            NebRequest.model_validate(_neb_request()),
            HarmonicPair(),
            "b" * 64,
            {"ase": "fixture"},
            segment_steps=1,
            checkpoint=broken,
            checkpoint_sha256=first["checkpoint_sha256"],
        )
