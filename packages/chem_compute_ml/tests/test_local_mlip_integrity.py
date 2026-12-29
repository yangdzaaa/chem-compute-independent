from __future__ import annotations

import hashlib
import io
import json
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, FixScaled
from ase.io import read, write
from ase.io.jsonio import encode
from chem_compute_ml.local_catalog import file_digest, select_local_model, verify_recipe

from chem_compute_ml import local_runtime, local_worker


def test_empty_weight_ref_must_not_select_a_default():
    catalog = {"models": {"mace/mh-1": dict(model_id="mace", variant="mp")}}
    with pytest.raises(ValueError, match="local_weight_ref_empty"):
        select_local_model(dict(weight_ref="", system_kind="material"), catalog=catalog)


def test_local_directory_member_must_be_the_verified_weight(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    weights = tmp_path / "ensemble_1.safetensors"
    weights.write_bytes(b"one")
    (tmp_path / "ensemble_0.safetensors").write_bytes(b"zero")
    recipe = dict(
        model_id="aimnet2", weights_path=str(weights), weights_sha256=file_digest(weights),
        config_path=str(config), config_sha256=file_digest(config),
        model_argument=str(tmp_path), ensemble_member=1,
    )
    assert verify_recipe(recipe)["config_sha256"] == file_digest(config)
    with pytest.raises(ValueError, match="local_aimnet_member_mismatch"):
        verify_recipe(dict(recipe, ensemble_member=0))
    with pytest.raises(ValueError, match="local_aimnet_member_mismatch"):
        verify_recipe(dict(recipe, model_argument="other/path"))
    config.unlink()
    with pytest.raises(ValueError, match="local_model_config_unavailable"):
        verify_recipe(dict(recipe, config_sha256=None))


@pytest.fixture
def batch(tmp_path, monkeypatch):
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.2]], cell=[8, 8, 8], pbc=True)
    atoms.set_constraint(FixAtoms(indices=[0]))
    monkeypatch.setattr(local_worker, "_package_version", lambda _: "fixture")
    monkeypatch.setattr(local_worker, "_calculator", lambda _: (EMT(), "fixture"))
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {})
    return dict(
        model_id="chgnet", checkpoint_dir=str(tmp_path), content_identity=True,
        optimizer_id="none", max_steps=2, fmax_ev_per_angstrom=0.05,
        candidates=[dict(candidate_id="frame-0", encoded_frame=encode(atoms))],
    )


@pytest.mark.parametrize("prop", ["forces", "energy"])
def test_transient_native_nan_stops_before_optimizer_and_cache(batch, monkeypatch, tmp_path, prop):
    class Transient(EMT):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            calls.append(1)
            if len(calls) == 1:
                if prop == "forces":
                    self.results[prop][0, 0] = np.nan  # hidden by FixAtoms
                else:
                    self.results[prop] = np.inf

    calls = []
    monkeypatch.setattr(local_worker, "_calculator", lambda _: (Transient(), "fixture"))
    with pytest.raises(ValueError, match="nonfinite_native_prediction"):
        local_worker._run_payload(dict(batch, optimizer_id="FIRE"))
    assert calls == [1]
    assert not list(tmp_path.glob("?" * 64))


def test_worker_emits_one_json_on_serialization_failure(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    monkeypatch.setattr(local_worker.os, "nice", lambda _: None, raising=False)
    monkeypatch.setattr(local_worker, "_run_payload", lambda _: {"status": "ok", "bad": np.nan})
    assert local_worker.main() == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_model_that_returns_energy_with_forces_needs_one_call_and_can_seed_fire(batch, monkeypatch):
    class ForceOnRequest(EMT):
        def calculate(self, atoms, properties, system_changes):
            super().calculate(atoms, properties, system_changes)
            self.results.pop("free_energy", None)
            if "forces" not in properties:
                self.results.pop("forces", None)

    monkeypatch.setattr(local_worker, "_calculator", lambda _: (ForceOnRequest(), "fixture"))
    score = local_worker._run_payload(batch)["records"][0]
    assert score["calculator_evaluations"] == 1
    assert "free_energy_ev" not in score
    relax = local_worker._run_payload(dict(batch, optimizer_id="FIRE"))["records"][0]
    assert relax["initial_score_reused"]
    assert relax["calculator_evaluations"] == relax["optimizer_steps"]
    fresh = local_worker._run_payload(dict(batch, checkpoint_dir=None, optimizer_id="FIRE"))["records"][0]
    assert fresh["geometry"] == relax["geometry"] and fresh["energy_ev"] == relax["energy_ev"]


@pytest.mark.parametrize("key", ["mult", "spin_multiplicity"])
def test_electronic_state_alias_cannot_override_the_declared_spin(tmp_path, key):
    source = tmp_path / "state.extxyz"
    atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 1]])
    atoms.info.update(spin=2, **{key: 4})
    write(source, atoms)
    opts = dict(structure=str(source), weight_ref="aimnet2-nse-0", charge=0, multiplicity=2)
    assert local_runtime.local_inference(opts)["blockers"] == [f"structure_electronic_state_conflict:{key}"]


@pytest.mark.parametrize("model_id,variant", [
    ("aimnet2", "generic"), ("upet", "pet_mad"), ("orb", "orbmol"), ("mace", "omol"),
])
def test_unconditioned_model_cannot_report_a_finite_field_prediction(model_id, variant):
    recipe = dict(model_id=model_id, variant=variant, metadata={})
    catalog = {"models": {"test": recipe}}
    opts = dict(weight_ref="test", system_kind="molecule", charge=0, multiplicity=1, external_field=[0.3, 0, 0])
    with pytest.raises(ValueError, match="local_model_external_field_unsupported"):
        select_local_model(opts, catalog=catalog)
    assert select_local_model(dict(opts, external_field=[0, 0, 0]), catalog=catalog)["variant"] == variant
    recipe.update(model_id="mace", variant="polar")
    assert select_local_model(opts, catalog=catalog)["variant"] == "polar"
    with pytest.raises(ValueError, match="local_external_field_invalid"):
        select_local_model(dict(opts, external_field=[0, np.inf, 0]), catalog=catalog)


def test_upet_unconditioned_molecule_rejects_charge_and_open_shell():
    catalog = {"models": {"test": dict(model_id="upet", variant="pet_mad", metadata={})}}
    for charge, spin in [(1, 2), (0, 3)]:
        with pytest.raises(ValueError, match="local_model_molecular_charge_or_spin_unsupported"):
            select_local_model(
                dict(weight_ref="test", system_kind="molecule", charge=charge, multiplicity=spin),
                catalog=catalog,
            )


def test_partial_budget_reports_only_completed_frame_threads(batch, monkeypatch):
    monkeypatch.setattr(local_worker, "runtime_resources", lambda: {"torch_num_threads": 1})
    shifted = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.4]], cell=[8, 8, 8], pbc=True)
    batch["candidates"].append(dict(candidate_id="frame-1", encoded_frame=encode(shifted)))
    first = local_worker._run_payload(dict(batch, max_new_frames=1))
    assert first["status"] == "budget_exhausted"
    assert first["evaluated_thread_counts"] == {"1": 1}
    cached = local_worker._run_payload(dict(batch, max_new_frames=0))
    assert not cached["model_loaded"] and cached["evaluated_thread_counts"] == {"1": 1}


@pytest.mark.parametrize("bad", [
    "nan", "shape", "missing_stress", "free_energy", "missing_pbc", "active", "units",
    "boolean_energy", "boolean_force", "boolean_stress", "invalid_time", "boolean_threads",
])
def test_bad_checkpoint_rejected_then_repaired_without_violating_budget(batch, tmp_path, bad):
    batch["record_stress"] = True
    first = local_worker._run_payload(batch)
    path, = tmp_path.glob("?" * 64)
    envelope = json.loads(path.read_text())
    record = json.loads(envelope["record"])
    if bad == "active":
        record["force_basis"] = "active"
    elif bad == "units":
        record["force_unit"] = "Ha/bohr"
    elif bad == "nan":
        record["energy_ev"] = np.nan
    elif bad == "boolean_energy":
        record["energy_ev"] = False
    elif bad == "boolean_force":
        record["forces_ev_per_angstrom"][1][2] = True
    elif bad == "boolean_stress":
        record["stress_tensile_ev_per_angstrom3"][0] = False
    elif bad == "boolean_threads":
        record["evaluated_threads"] = True
    elif bad == "invalid_time":
        record["wall_seconds"] = np.inf
    elif bad == "shape":
        record["forces_ev_per_angstrom"][0] = [0]
    elif bad == "free_energy":
        record["free_energy_ev"] = np.inf
    elif bad == "missing_pbc":
        del record["geometry"]["pbc"]
    else:
        del record["stress_tensile_ev_per_angstrom3"]
    envelope["record"] = json.dumps(record)
    envelope["sha256"] = hashlib.sha256((envelope["key"] + envelope["record"]).encode()).hexdigest()
    path.write_text(json.dumps(envelope))
    bounded = local_worker._run_payload(dict(batch, max_new_frames=0))
    assert bounded["status"] == "budget_exhausted" and not bounded["model_loaded"]
    assert bounded["rejected_checkpoint_ids"] == ["frame-0"]
    repaired = local_worker._run_payload(batch)
    assert repaired["records"][0]["energy_ev"] == first["records"][0]["energy_ev"]
    assert not local_worker._run_payload(batch)["model_loaded"]


def test_warm_batch_reuses_ordered_input_without_decoding_ase(batch, monkeypatch):
    cold = local_worker._run_payload(batch)
    monkeypatch.setattr("ase.io.jsonio.decode", lambda _: pytest.fail("unnecessary ASE decode"))
    warm = local_worker._run_payload(batch)
    assert cold["records"][0]["energy_ev"] == warm["records"][0]["energy_ev"]
    assert not warm["model_loaded"]
    assert local_worker._run_payload(dict(batch, charge=1, max_new_frames=0))["status"] == "budget_exhausted"


@pytest.mark.parametrize(("name", "fmt"), [
    ("frame.extxyz", "extxyz"), ("POSCAR@step.extxyz", "extxyz"), ("snap-CONTCAR.traj", "traj"),
])
def test_file_worker_still_checks_ordered_frame_hash(batch, tmp_path, name, fmt):
    source = tmp_path / name
    write(source, Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.2]]), format=fmt)
    candidate = dict(
        path=str(source), candidate_id="frame-0",
        frame_sha256=hashlib.sha256(encode(read(source, format=fmt, do_not_split_by_at_sign=True)).encode()).hexdigest(),
    )
    payload = dict(batch, candidates=[candidate], content_identity=False, checkpoint_dir=None)
    assert local_worker._run_payload(payload)["status"] == "ok"
    candidate["frame_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source_frame_changed"):
        local_worker._run_payload(payload)


@pytest.mark.parametrize("change", ["before", "during"])
def test_changed_weight_never_publishes_a_checkpoint(batch, tmp_path, monkeypatch, change):
    weights = tmp_path / "registered"
    weights.mkdir()
    member = weights / "state.pt"
    member.write_bytes(b"original")
    batch["weights_path"] = str(weights)
    batch["verified_artifacts"] = local_worker.artifact_stats(batch)
    calls = []

    def load(payload):
        calls.append(payload["model_id"])
        member.write_bytes(b"modified")
        return EMT(), "fixture"

    monkeypatch.setattr(local_worker, "_calculator", load)
    if change == "before":
        member.write_bytes(b"replacement")
    with pytest.raises(ValueError, match=f"local_mlip_artifacts_changed_{change}_load"):
        local_worker._run_payload(batch)
    assert len(calls) == (change == "during")
    assert not list(tmp_path.glob("?" * 64))


def test_scaled_constraint_roundtrip_and_invalid_inputs(tmp_path, monkeypatch):
    source = tmp_path / "POSCAR"
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.2]],
                  cell=[[7, 1, 0], [0, 7, 0], [0, 0, 8]], pbc=True)
    atoms.set_constraint([FixAtoms(indices=[0]), FixScaled(1, mask=[True, False, False])])
    write(source, atoms, format="vasp", direct=True)
    opts = dict(structure=str(source), output=str(tmp_path / "endpoint.extxyz"))
    monkeypatch.setattr(local_runtime, "select_local_model", lambda *a, **kw: dict(
        device="cpu", weight_ref="fixture", model_id="chgnet", python=sys.executable,
        applicability={}, mps_fallback=False,
    ))
    monkeypatch.setattr(local_runtime, "verify_recipe", lambda _: {"weights_sha256": "a"*64})
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    result = local_runtime.local_inference(opts, relax=True)
    assert result["blockers"] == ["local_constraints_require_ase_traj_output"]
    opts["output"] = str(tmp_path / "endpoint.traj")
    assert local_runtime.local_inference(opts, relax=True)["output_format"] == "traj"
    atoms.positions[1, 0] = np.nan
    write(source, atoms, format="vasp", direct=True)
    invalid = local_runtime.local_inference(opts, relax=True)
    assert invalid["blockers"] == ["local_structure_nonfinite_geometry"]
    assert read(source).constraints
