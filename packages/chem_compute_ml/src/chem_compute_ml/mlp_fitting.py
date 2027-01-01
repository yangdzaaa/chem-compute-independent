"""Local CHGNet energy/force fitting, independent evaluation and data-only reload."""

from __future__ import annotations

import base64
import binascii
import importlib.metadata
import math
from collections import Counter, defaultdict
from copy import deepcopy
from threading import Lock
from time import perf_counter
from typing import Annotated, ClassVar, Literal

from pydantic import Field, FiniteFloat, ValidationError, model_validator

from chem_compute_ml import mlp_sevennet
from chem_compute_ml.mlp_calibration import summarize_force_calibration
from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    MlpLabeledFrame,
    Name,
    QeSmearingContract,
    canonical_labels,
    check_dataset,
    composition,
    cyclic_geometry_keys,
    digest,
    frame_from_force_reference,
    frame_from_vasp_ionic_health,
    frame_groups,
    geometry_key,
    label_lineage,
    labeled_frames_from_extxyz,
    overlaps_geometry,
    split_geometry_key,
)

__all__ = [
    "FitRequest",
    "PotentialArtifact",
    "fit_mlp",
    "frame_from_force_reference",
    "frame_from_vasp_ionic_health",
    "labeled_frames_from_extxyz",
    "load_mlp_calculator",
    "score_mlp_frames",
    "validate_mlp",
]

MODEL_VERSION = "chem_compute_mlp.chgnet_small.v1"
CUTOFF_ANGSTROM = 4.5
STRESS_GPA_PER_EV_ANGSTROM3 = 160.21766208  # CHGNet 0.4.2 internal factor
TRAINING_RECOVERY = {
    "optimizer_state_persisted": False,
    "model_weights_persisted": True,
    "numpy_rng_state_persisted": False,
    "torch_rng_state_persisted": False,
    "data_permutation_replayable": True,
    "recovery_boundary": "completed_training_stage",
    "interruption_before_boundary": "restart_full_optimization",
}
_MODEL_INITIALIZATION_LOCK = Lock()


class StepLearningRate(MlpInput):
    step_size_epochs: Annotated[int, Field(strict=True, ge=1, le=100)]
    gamma: Annotated[FiniteFloat, Field(gt=0, lt=1)]


class FitSettings(MlpInput):
    backend: Literal["chgnet", "sevennet"] = Field(
        default="chgnet", exclude_if=lambda value: value == "chgnet",
        description="Local model architecture. SevenNet 0.12.1 trains a small CPU potential.",
    )
    seed: Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]
    epochs: Annotated[int, Field(strict=True, ge=1, le=100)]
    learning_rate: Annotated[FiniteFloat, Field(gt=0, le=0.1)]
    learning_rate_decay: StepLearningRate | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    force_weight: Annotated[FiniteFloat, Field(gt=0, le=1000)]
    stress_weight: Annotated[FiniteFloat, Field(ge=0, le=1000)] = 0
    min_distance_angstrom: Annotated[FiniteFloat, Field(ge=0.4, lt=4.5)]
    volume_padding_fraction: Annotated[FiniteFloat, Field(ge=0, le=0.5)] = 0.1
    neighbor_distance_padding_angstrom: Annotated[FiniteFloat, Field(ge=0, le=2)] = 0.35
    # DFT atomic reference energies in eV. Optional when the raw reference is appropriate.
    atomic_reference_ev: dict[str, FiniteFloat] = Field(default_factory=dict, max_length=94)


class FitRequest(FitSettings):
    frames: tuple[MlpLabeledFrame, ...] = Field(min_length=2, max_length=128)


class PotentialArtifact(MlpInput):
    version: Literal["chem_compute_mlp.chgnet_small.v1", "chem_compute_mlp.sevennet_small.v1"]
    runtime_versions: dict[str, str] = Field(max_length=12)
    dataset_sha256: SHA256
    previous_model_sha256: SHA256 | None = None
    method_ref: Name
    energy_reference: Name
    energy_kind: Literal["total_energy", "free_energy", "sigma_zero_energy"]
    upstream_energy_kind: Name | None = Field(default=None, exclude_if=lambda value: value is None)
    qe_smearing_contract: QeSmearingContract | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    electronic_state: MlpElectronicState | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    atomic_reference_ev: dict[str, FiniteFloat] = Field(max_length=94)
    seen_groups: tuple[
        tuple[
            Literal["parent", "trajectory", "source", "origin_trajectory", "metal", "rotation"],
            Name,
        ],
        ...,
    ] = Field(max_length=8192)
    seen_geometry_sha256: tuple[SHA256, ...] = Field(max_length=8192)
    held_out_groups: tuple[tuple[str, Name], ...] = Field(
        default=(), max_length=8192, exclude_if=lambda value: not value
    )
    held_out_geometry_sha256: tuple[SHA256, ...] = Field(
        default=(), max_length=8192, exclude_if=lambda value: not value
    )
    evidence_kinds: tuple[Literal["synthetic", "replay", "native"], ...] = Field(
        min_length=1, max_length=3
    )
    compositions: tuple[dict[str, int], ...] = Field(min_length=1, max_length=128)
    volume_per_atom_angstrom3: tuple[FiniteFloat, FiniteFloat]
    min_distance_angstrom: Annotated[FiniteFloat, Field(ge=0.4, lt=4.5)]
    stress_trained: bool
    # Per-composition bounds on the nearest periodic distance of each observed element pair.
    neighbor_distance_bounds: dict[str, dict[str, tuple[FiniteFloat, FiniteFloat]]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # One contiguous little-endian float32 array, ordered by known model state keys.
    weights_f32le_base64: Annotated[str, Field(min_length=1, max_length=524288)]

    @model_validator(mode="after")
    def _backend_electronic_state(self):
        if self.version == mlp_sevennet.VERSION:
            _check_sevennet_state(self.electronic_state)
        return self


def _check_sevennet_state(state):
    if state is not None and (state.charge != 0 or state.multiplicity != 1):
        raise MlpError("sevennet_requires_neutral_singlet_labels")


def _backend(version=MODEL_VERSION):
    import torch

    if version == mlp_sevennet.VERSION:
        versions = {
            name: importlib.metadata.version(name)
            for name in (*mlp_sevennet.SEVENNET_VERSIONS, "torch", "ase", "numpy")
        }
        return torch, None, versions
    from chgnet.model.model import CHGNet

    versions = {
        name: importlib.metadata.version(name) for name in ("chgnet", "torch", "ase", "numpy")
    }
    if versions["chgnet"] != "0.4.2":
        raise MlpError("chgnet_version_unsupported", versions["chgnet"])
    return torch, CHGNet, versions


def _new_model(torch, chgnet, seed):
    # CHGNet uses Torch's global CPU RNG during layer initialization. Restore it afterward.
    with _MODEL_INITIALIZATION_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = chgnet(
            atom_fea_dim=12,
            bond_fea_dim=12,
            angle_fea_dim=8,
            n_conv=2,
            atom_conv_hidden_dim=12,
            mlp_hidden_dims=(12,),
            mlp_out_bias=True,
            composition_model=None,
            num_radial=8,
            num_angular=5,
            atom_graph_cutoff=CUTOFF_ANGSTROM,
            bond_graph_cutoff=3.0,
            update_bond=False,
            update_angle=False,
            is_intensive=True,
            graph_converter_algorithm="legacy",
            learnable_rbf=False,
            gMLP_norm=None,
            readout_norm=None,
        ).float()
    model.graph_converter.set_isolated_atom_response("error")
    return model


def _new_sevennet(torch, seed, compositions):
    from ase.data import atomic_numbers

    elements = {symbol for row in compositions for symbol in row}
    if not elements or any(not atomic_numbers.get(symbol) for symbol in elements):
        raise MlpError("sevennet_elements_missing")
    numbers = sorted(atomic_numbers[symbol] for symbol in elements)
    with _MODEL_INITIALIZATION_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return mlp_sevennet.build_model(numbers, CUTOFF_ANGSTROM).float()


def _encode_weights(model):
    arrays = [
        tensor.detach().cpu().numpy().astype("<f4", copy=False).tobytes()
        for _, tensor in sorted(model.state_dict().items())
    ]
    return base64.b64encode(b"".join(arrays)).decode("ascii")


def _load(artifact, expected_sha256):
    payload = PotentialArtifact.model_validate(artifact)
    if digest(payload.model_dump(mode="json")) != expected_sha256:
        raise MlpError("model_digest_mismatch")
    torch, chgnet, versions = _backend(payload.version)
    if payload.runtime_versions != versions:
        raise MlpError("model_runtime_version_mismatch", versions)
    low, high = payload.volume_per_atom_angstrom3
    if not 3 <= low <= high:
        raise MlpError("invalid_model_volume_range")
    model = (
        _new_sevennet(torch, 0, payload.compositions)
        if payload.version == mlp_sevennet.VERSION
        else _new_model(torch, chgnet, 0)
    )
    _restore_weights(model, torch, payload.weights_f32le_base64)
    return model, payload


def _restore_weights(model, torch, encoded):
    import numpy as np

    try:
        raw = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise MlpError("invalid_weight_encoding") from exc
    state = sorted(model.state_dict().items())
    if len(raw) != sum(tensor.numel() * 4 for _, tensor in state):
        raise MlpError("weight_size_mismatch")
    values = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if not np.isfinite(values).all():
        raise MlpError("nonfinite_weights")
    offset = 0
    restored = {}
    for key, tensor in state:
        end = offset + tensor.numel()
        value = torch.from_numpy(values[offset:end].reshape(tensor.shape))
        if not tensor.is_floating_point() and not torch.equal(value, tensor):
            raise MlpError("model_static_buffer_mismatch", key)
        restored[key] = value
        offset = end
    model.load_state_dict(restored, strict=True)


def _check_structure(atoms, min_distance_angstrom, payload=None):
    import numpy as np
    from ase.neighborlist import neighbor_list

    numbers = atoms.numbers
    volume = atoms.get_volume() / len(atoms)
    if numbers.min() < 1 or numbers.max() > 94:
        raise MlpError("element_outside_backend")
    if volume < 3 or np.linalg.svd(atoms.cell.array, compute_uv=False).min() < 2:
        raise MlpError("cell_too_dense_for_backend")
    if payload:
        if composition(atoms) not in payload.compositions:
            raise MlpError("composition_outside_training_domain")
        low, high = payload.volume_per_atom_angstrom3
        if not low - 1e-9 <= volume <= high + 1e-9:
            raise MlpError("volume_outside_training_domain")
    indices, neighbors, distances = neighbor_list("ijd", atoms, CUTOFF_ANGSTROM)
    if distances.size and distances.min() < min_distance_angstrom:
        raise MlpError("distance_below_support_limit", float(distances.min()))
    if len(set(indices)) != len(atoms):
        raise MlpError("isolated_atom_outside_backend")
    pairs = {}
    for i, j, distance in zip(indices, neighbors, distances, strict=True):
        a, b = sorted((int(numbers[i]), int(numbers[j])))
        pair = f"{a}-{b}"
        pairs[pair] = min(pairs.get(pair, float("inf")), float(distance))
    if payload is not None and payload.neighbor_distance_bounds is not None:
        bounds = payload.neighbor_distance_bounds.get(digest(composition(atoms)), {})
        for pair, distance in pairs.items():
            interval = bounds.get(pair)
            if interval is None or not interval[0] - 1e-9 <= distance <= interval[1] + 1e-9:
                raise MlpError(
                    "neighbor_distance_outside_training_domain",
                    {
                        "element_pair_atomic_numbers": pair,
                        "distance_angstrom": distance,
                        "support_angstrom": interval,
                    },
                )
    return pairs


def _graph(model, atoms):
    from pymatgen.io.ase import AseAtomsAdaptor

    wrapped = atoms.copy()
    wrapped.wrap(eps=0)
    return model.graph_converter(AseAtomsAdaptor.get_structure(wrapped))


def _reference_energy(atoms, references):
    return math.fsum(references.get(symbol, 0) for symbol in atoms.get_chemical_symbols())


def _label_audit(row, labels, reference_ev):
    from ase.stress import full_3x3_to_voigt_6_stress

    atoms, energy, forces, stress = labels
    return {
        "frame_id": row.frame_id,
        "split": row.split,
        "parent_id": row.parent_id,
        "trajectory_id": row.trajectory_id,
        "metal_group": row.metal_group,
        "rotation_group": row.rotation_group,
        "structure_class": row.structure_class,
        "geometry_sha256": geometry_key(atoms),
        "source": row.source.model_dump(mode="json"),
        "atoms": len(atoms),
        "total_energy_ev": energy,
        "atomic_reference_sum_ev": reference_ev,
        "residual_energy_ev_per_atom": (energy - reference_ev) / len(atoms),
        "canonical_force_sha256": digest(forces.tolist()),
        "label_to_geometry": row.label_to_geometry,
        "input_stress_sign": row.stress_sign,
        "input_force_unit": row.force_unit,
        "sample_weight": row.sample_weight,
        "input_stress_unit": row.stress_unit,
        "stress_tensile_ev_per_angstrom3": None
        if stress is None
        else full_3x3_to_voigt_6_stress(stress).tolist(),
    }


def load_mlp_calculator(artifact, expected_sha256):
    """Return a hot, energy-conserving ASE calculator from digest-bound numeric data."""
    import numpy as np
    import torch
    from ase.calculators.calculator import Calculator, all_changes
    from ase.stress import full_3x3_to_voigt_6_stress

    model, payload = _load(artifact, expected_sha256)
    model.eval()
    native = mlp_sevennet.calculator(model) if payload.version == mlp_sevennet.VERSION else None

    class FittedPotentialCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            try:
                clean = MlpGeometry.from_ase(self.atoms).to_ase()
                if payload.electronic_state is not None:
                    payload.electronic_state.check_atoms(clean)
                _check_structure(clean, payload.min_distance_angstrom, payload)
                # Runtime requires derivatives even during inference.
                with torch.enable_grad():
                    if native is None:
                        prediction = model.predict_graph(_graph(model, clean), task="efs")
                        if (
                            prediction.get("e") is None or np.size(prediction["e"]) != 1
                            or np.shape(prediction.get("f")) != (len(clean), 3)
                            or np.shape(prediction.get("s")) != (3, 3)
                        ):
                            raise MlpError("invalid_prediction_shape")
                        results = {
                            "energy": float(np.asarray(prediction["e"]).item()) * len(clean),
                            "forces": np.asarray(prediction["f"], dtype=float),
                            "stress": full_3x3_to_voigt_6_stress(np.asarray(prediction["s"], dtype=float))
                            / STRESS_GPA_PER_EV_ANGSTROM3,
                        }
                    else:
                        clean.calc = native
                        results = {
                            "energy": float(clean.get_potential_energy()),
                            "forces": np.asarray(clean.get_forces(), dtype=float),
                            # Check the native shape before Atoms.get_stress
                            # would assert on a truncated Voigt vector.
                            "stress": np.asarray(native.get_stress(clean), dtype=float),
                        }
                        if results["stress"].shape == (3, 3):
                            results["stress"] = full_3x3_to_voigt_6_stress(results["stress"])
                if results["forces"].shape != (len(clean), 3) or results["stress"].shape != (6,):
                    raise MlpError("invalid_prediction_shape")
                results["energy"] += _reference_energy(clean, payload.atomic_reference_ev)
                if not all(np.isfinite(value).all() for value in results.values()):
                    raise MlpError("nonfinite_prediction")
                self.results = results
            except Exception:
                # The inner SevenNet calculator also caches results by geometry.
                # A repeated frame must be able to retry a transient failure.
                self.reset()
                if native is not None:
                    native.reset()
                raise

    return FittedPotentialCalculator()


def _failure(exc, stage):
    if isinstance(exc, ValidationError):
        return {
            "status": "blocked",
            "stage": stage,
            "code": "invalid_input",
            "detail": exc.errors(include_input=False, include_url=False, include_context=False),
        }
    if isinstance(exc, MlpError):
        return {"status": "blocked", "stage": stage, "code": exc.code, "detail": exc.detail}
    return {
        "status": "failed",
        "stage": stage,
        "code": "backend_failure",
        "detail": f"{type(exc).__name__}: {exc}",
    }


def _epoch_snapshot(model, optimizer, rng, torch, losses, scheduler):
    return {
        "losses": losses.copy(),
        "weights": _encode_weights(model),
        "shuffle": rng.bit_generator.state,
        "torch_cpu_rng": torch.random.get_rng_state().tolist(),
        **({"scheduler": scheduler.state_dict()} if scheduler is not None else {}),
        "adam": [
            {key: value.tolist() for key, value in optimizer.state[parameter].items()}
            if parameter in optimizer.state else None
            for parameter in model.parameters()
        ],
    }


def _restore_scheduler(optimizer, scheduler, state, epoch):
    if scheduler is None:
        if state is not None:
            raise MlpError("mlp_epoch_invalid_scheduler_state")
        return
    expected = scheduler.state_dict()
    rate = scheduler.base_lrs[0]
    for _ in range(epoch // scheduler.step_size):
        rate *= scheduler.gamma
    expected.update(last_epoch=epoch, _step_count=epoch + 1, _last_lr=[rate])
    if state != expected:
        raise MlpError("mlp_epoch_invalid_scheduler_state")
    scheduler.load_state_dict(state)
    optimizer.param_groups[0]["lr"] = rate


def _restore_epoch(model, optimizer, rng, torch, snapshot, expected_steps):
    _restore_weights(model, torch, snapshot["weights"])
    states = snapshot["adam"]
    parameters = list(model.parameters())
    if not isinstance(states, list) or len(states) != len(parameters):
        raise MlpError("mlp_epoch_invalid_optimizer_state")
    for parameter, state in zip(parameters, states, strict=True):
        if state is None:
            continue
        if not isinstance(state, dict) or state.keys() != {"step", "exp_avg", "exp_avg_sq"}:
            raise MlpError("mlp_epoch_invalid_optimizer_state")
        if type(state["step"]) not in {int, float} or state["step"] != expected_steps:
            raise MlpError("mlp_epoch_invalid_optimizer_step")
        restored = {"step": torch.tensor(float(expected_steps), dtype=torch.float32)}
        for name in ("exp_avg", "exp_avg_sq"):
            moments = torch.tensor(state[name], dtype=parameter.dtype, device=parameter.device)
            if moments.shape != parameter.shape or not torch.isfinite(moments).all():
                raise MlpError("mlp_epoch_invalid_optimizer_state")
            if name == "exp_avg_sq" and (moments < 0).any():
                raise MlpError("mlp_epoch_invalid_optimizer_state")
            restored[name] = moments
        optimizer.state[parameter] = restored
    cpu_rng = snapshot["torch_cpu_rng"]
    if (
        not isinstance(cpu_rng, list) or len(cpu_rng) != torch.random.get_rng_state().numel()
        or any(type(word) is not int or not 0 <= word <= 255 for word in cpu_rng)
    ):
        raise MlpError("mlp_epoch_invalid_rng_state")
    try:
        rng.bit_generator.state = snapshot["shuffle"]
    except (KeyError, TypeError, ValueError) as exc:
        raise MlpError("mlp_epoch_invalid_rng_state") from exc
    torch.random.set_rng_state(torch.tensor(cpu_rng, dtype=torch.uint8))


def _train(request, model, prepared, torch, *, snapshot=None, on_epoch=None, on_step=None):
    import numpy as np

    optimizer = torch.optim.Adam(model.parameters(), lr=request.learning_rate)
    decay = request.learning_rate_decay
    scheduler = (
        torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=decay.step_size_epochs, gamma=decay.gamma
        )
        if decay is not None else None
    )
    rng = np.random.default_rng(request.seed)
    steps = []
    count = len(prepared)
    offset, permutation, loss_sum = 0, [], 0.0
    if snapshot is not None:
        steps = list(snapshot["losses"])
        if len(steps) > request.epochs or any(
            type(loss) not in {int, float} or not math.isfinite(loss) or loss < 0 for loss in steps
        ):
            raise MlpError("mlp_epoch_invalid_loss_history")
        if on_step is not None:
            offset = snapshot.get("offset")
            permutation = snapshot.get("permutation")
            loss_sum = snapshot.get("loss_sum")
            if (
                type(offset) is not int or not 0 <= offset < count
                or not isinstance(permutation, list)
                or any(type(index) is not int for index in permutation)
                or sorted(permutation) != (list(range(count)) if offset else [])
                or type(loss_sum) not in {float, int} or not math.isfinite(loss_sum)
                or loss_sum < 0 or (not offset and loss_sum != 0)
                or (len(steps) == request.epochs and offset)
            ):
                raise MlpError("mlp_step_checkpoint_invalid_cursor")
        _restore_epoch(model, optimizer, rng, torch, snapshot, len(steps) * count + offset)
        _restore_scheduler(optimizer, scheduler, snapshot.get("scheduler"), len(steps))
    for epoch in range(len(steps) + 1, request.epochs + 1):
        if not offset:
            permutation = rng.permutation(count).tolist()
        for position in range(offset, count):
            index = permutation[position]
            graph, target_e, forces, stress, sample_weight = prepared[index]
            optimizer.zero_grad(set_to_none=True)
            if request.backend == "sevennet":
                predicted_e, predicted_f, predicted_stress = mlp_sevennet.predict(model, graph)
            else:
                predicted = model([graph], task="efs" if request.stress_weight else "ef")
                if any(
                    predicted.get(key) is None or len(predicted[key]) != 1 or predicted[key][0] is None
                    for key in (("e", "f", "s") if request.stress_weight else ("e", "f"))
                ):
                    raise MlpError("invalid_training_prediction_shape")
                predicted_e, predicted_f = predicted["e"][0], predicted["f"][0]
                predicted_stress = (
                    predicted["s"][0] / STRESS_GPA_PER_EV_ANGSTROM3 if request.stress_weight else None
                )
            # Broadcasting a single force row against N labels produces a
            # finite loss and an invalid update. Check before subtraction.
            if (
                predicted_e.numel() != 1
                or predicted_f.shape != forces.shape
                or (request.stress_weight and predicted_stress.shape != stress.shape)
            ):
                raise MlpError("invalid_training_prediction_shape")
            loss = (predicted_e - target_e).square()
            loss = loss + request.force_weight * (predicted_f - forces).square().mean()
            if request.stress_weight:
                loss = loss + request.stress_weight * (predicted_stress - stress).square().mean()
            loss = loss * sample_weight
            if not torch.isfinite(loss):
                raise MlpError("nonfinite_training_loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=100.0, error_if_nonfinite=True
            )
            optimizer.step()
            loss_sum += float(loss.detach())
            update = (epoch - 1) * count + position + 1
            if on_step is not None and position + 1 < count and update % on_step[0] == 0:
                state = _epoch_snapshot(model, optimizer, rng, torch, steps, scheduler)
                on_step[1](update, dict(state, offset=position + 1,
                                        permutation=permutation, loss_sum=loss_sum))
        steps.append(loss_sum / count)
        if scheduler is not None:
            scheduler.step()
        update = epoch * count
        if on_step is not None and (update % on_step[0] == 0 or epoch == request.epochs):
            state = _epoch_snapshot(model, optimizer, rng, torch, steps, scheduler)
            on_step[1](update, dict(state, offset=0, permutation=[], loss_sum=0.0))
        if on_epoch is not None and (epoch % on_epoch[0] == 0 or epoch == request.epochs):
            on_epoch[1](epoch, _epoch_snapshot(model, optimizer, rng, torch, steps, scheduler))
        offset, loss_sum = 0, 0.0
    return steps


def fit_mlp(
    request,
    *,
    initial_artifact=None,
    initial_sha256=None,
    protected_holdouts=(),
    dataset_holdout=None,
    trained=None,
    on_trained=None,
    snapshot=None,
    on_epoch=None,
    on_step=None,
):
    """Fit or fine-tune a versioned small CPU potential."""
    started = perf_counter()
    stage = "validate_input"
    try:
        spec = FitRequest.model_validate(request)
        if on_step is not None and on_epoch is not None:
            raise MlpError("conflicting_optimizer_checkpoint_cadence")
        if snapshot is not None and on_step is None and on_epoch is None:
            raise MlpError("optimizer_resume_requires_checkpoint_cadence")
        canonical = [(frame, canonical_labels(frame)) for frame in spec.frames]
        lineage, groups, keys = check_dataset(
            spec.frames, geometries_in_order=(labels[0] for _, labels in canonical)
        )
        train = [(frame, labels) for frame, labels in canonical if frame.split == "train"]
        held_out = [(frame, labels) for frame, labels in canonical if frame.split != "train"]
        if trained is not None:
            stage = "resume_evaluation"
            artifact = PotentialArtifact.model_validate(trained["artifact"])
            if (
                artifact.dataset_sha256 != digest(spec.model_dump(mode="json"))
                or artifact.previous_model_sha256 != initial_sha256
                or not trained["training_completed"]
                or (
                    dataset_holdout is not None
                    and (
                        not dataset_holdout[0] <= set(artifact.held_out_groups)
                        or not dataset_holdout[1] <= set(artifact.held_out_geometry_sha256)
                    )
                )
            ):
                raise MlpError("mlp_training_checkpoint_binding_mismatch")
            return _finish_fit(trained, held_out, started)
        holdout_groups = {group for frame, _ in held_out for group in frame_groups(frame)}
        holdout_keys = {split_geometry_key(labels[0]) for _, labels in held_out}
        if dataset_holdout is not None:
            reserved_groups, reserved_keys = dataset_holdout
            for frame, labels in train:
                if any(group in reserved_groups for group in frame_groups(frame)) or (
                    overlaps_geometry(labels[0], reserved_keys)
                ):
                    raise MlpError("mlp_training_overlaps_dataset_holdout", frame.frame_id)
            holdout_groups.update(reserved_groups)
            holdout_keys.update(reserved_keys)
        references = spec.atomic_reference_ev
        if references and set(references) != {
            symbol for _, (a, *_) in train for symbol in composition(a)
        }:
            raise MlpError("atomic_reference_elements_must_match_training")
        if spec.stress_weight and any(labels[3] is None for _, labels in train):
            raise MlpError("stress_labels_required_for_all_training_frames")
        if (initial_artifact is None) != (initial_sha256 is None):
            raise MlpError("initial_artifact_and_sha256_required_together")
        stage = "prepare_training"
        prepared_started = perf_counter()
        version = mlp_sevennet.VERSION if spec.backend == "sevennet" else MODEL_VERSION
        if version == mlp_sevennet.VERSION:
            _check_sevennet_state(train[0][0].source.electronic_state)
        torch, chgnet, versions = _backend(version)
        train_compositions = [composition(labels[0]) for _, labels in train]
        evidence_kinds = {frame.source.evidence_kind for frame in spec.frames}
        if initial_artifact is not None:
            model, prior = _load(initial_artifact, initial_sha256)
            if prior.version != version:
                raise MlpError("fine_tune_backend_mismatch")
            if version == mlp_sevennet.VERSION and (
                {symbol for row in train_compositions for symbol in row}
                != {symbol for row in prior.compositions for symbol in row}
            ):
                raise MlpError("sevennet_fine_tune_elements_mismatch")
            if lineage != _lineage(prior) or references != prior.atomic_reference_ev:
                raise MlpError("fine_tune_reference_mismatch")
            _check_independence(prior, held_out)
            prior_holdout_groups = set(prior.held_out_groups)
            prior_holdout_keys = set(prior.held_out_geometry_sha256)
            for protected in protected_holdouts:
                prior_holdout_groups.update(map(tuple, protected["groups"]))
                prior_holdout_keys.update(protected["geometry_sha256"])
            for frame, labels in canonical:
                if any(group in prior_holdout_groups for group in frame_groups(frame)) or (
                    overlaps_geometry(labels[0], prior_holdout_keys)
                ):
                    code = (
                        "fine_tune_overlaps_prior_holdout"
                        if frame.split == "train"
                        else "evaluation_overlaps_prior_dataset"
                    )
                    raise MlpError(code, frame.frame_id)
            groups.update(prior.seen_groups)
            groups.update(prior_holdout_groups)
            keys.update(prior.seen_geometry_sha256)
            keys.update(prior_holdout_keys)
            holdout_groups.update(prior_holdout_groups)
            holdout_keys.update(prior_holdout_keys)
            evidence_kinds.update(prior.evidence_kinds)
        elif protected_holdouts:
            raise MlpError("protected_holdouts_require_initial_model")
        else:
            model = (
                _new_sevennet(torch, spec.seed, train_compositions)
                if version == mlp_sevennet.VERSION
                else _new_model(torch, chgnet, spec.seed)
            )
        prepared, compositions, volumes = [], [], []
        pair_samples = defaultdict(lambda: defaultdict(list))
        for row, (atoms, energy, forces, stress) in train:
            pairs = _check_structure(atoms, spec.min_distance_angstrom)
            structures = composition(atoms)
            for pair, distance in pairs.items():
                pair_samples[digest(structures)][pair].append(distance)
            if structures not in compositions:
                compositions.append(structures)
            volumes.append(atoms.get_volume() / len(atoms))
            prepared.append(
                (
                    mlp_sevennet.graph(atoms, CUTOFF_ANGSTROM)
                    if version == mlp_sevennet.VERSION else _graph(model, atoms),
                    (energy - _reference_energy(atoms, references)) / len(atoms),
                    torch.tensor(forces, dtype=torch.float32),
                    None if stress is None else torch.tensor(stress, dtype=torch.float32),
                    row.sample_weight,
                )
            )
        stage = "train"
        training_started = perf_counter()
        if on_epoch is None and on_step is None:
            losses = _train(spec, model.train(), prepared, torch)
        else:
            with _MODEL_INITIALIZATION_LOCK, torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(spec.seed)
                losses = _train(spec, model.train(), prepared, torch, snapshot=snapshot,
                                on_epoch=on_epoch, on_step=on_step)
        training_ended = perf_counter()
        stage = "training_checkpoint"
        pad = spec.volume_padding_fraction
        distance_padding = spec.neighbor_distance_padding_angstrom
        distance_bounds = {
            key: {
                pair: (
                    max(spec.min_distance_angstrom, min(values) - distance_padding),
                    min(CUTOFF_ANGSTROM, max(values) + distance_padding),
                )
                for pair, values in pairs.items()
            }
            for key, pairs in pair_samples.items()
        }
        artifact = PotentialArtifact(
            version=version,
            runtime_versions=versions,
            dataset_sha256=digest(spec.model_dump(mode="json")),
            previous_model_sha256=initial_sha256,
            method_ref=lineage[0],
            energy_reference=lineage[1],
            energy_kind=lineage[2],
            upstream_energy_kind=lineage[3],
            qe_smearing_contract=train[0][0].source.qe_smearing_contract,
            electronic_state=train[0][0].source.electronic_state,
            atomic_reference_ev=references,
            seen_groups=sorted(groups),
            seen_geometry_sha256=sorted(keys),
            held_out_groups=sorted(holdout_groups),
            held_out_geometry_sha256=sorted(holdout_keys),
            evidence_kinds=sorted(evidence_kinds),
            compositions=compositions,
            volume_per_atom_angstrom3=(max(3, min(volumes) * (1 - pad)), max(volumes) * (1 + pad)),
            min_distance_angstrom=spec.min_distance_angstrom,
            stress_trained=bool(spec.stress_weight),
            neighbor_distance_bounds=distance_bounds,
            weights_f32le_base64=_encode_weights(model),
        ).model_dump(mode="json")
        sha = digest(artifact)
        trained = {
            "artifact": artifact,
            "training_completed": True,
            "model_sha256": sha,
            "epochs": spec.epochs,
            "epoch_weighted_mse": losses,
            "training_frames": len(train),
            "optimizer_steps": len(train) * spec.epochs,
            "label_audit": [
                _label_audit(row, labels, _reference_energy(labels[0], references))
                for row, labels in canonical
            ],
            "evidence_kinds": sorted(evidence_kinds),
            "scientific_qualification": "not_assessed",
            "training_recovery": {
                **TRAINING_RECOVERY,
                **({
                    "recovery_boundary": "completed_optimizer_step" if on_step else "completed_epoch",
                    "interruption_before_boundary": (
                        "repeat_work_since_latest_step_checkpoint" if on_step
                        else "repeat_work_since_latest_epoch_checkpoint"
                    ),
                    "optimizer_state_persisted": True,
                    "numpy_rng_state_persisted": True,
                    "torch_rng_state_persisted": True,
                    "learning_rate_schedule": "step_lr" if spec.learning_rate_decay else "constant",
                    "resumed_epochs": len(snapshot["losses"]) if snapshot is not None else 0,
                } if on_epoch is not None or on_step is not None else {}),
                **({
                    "resumed_optimizer_steps": (
                        len(snapshot["losses"]) * len(train) + snapshot["offset"]
                        if snapshot is not None else 0
                    ),
                    "sample_cursor_persisted": True,
                } if on_step is not None else {}),
            },
            "training_seconds": perf_counter() - started,
            "phase_seconds": {
                "validate_input": prepared_started - started,
                "prepare_training": training_started - prepared_started,
                "optimize": training_ended - training_started,
                "package_weights": perf_counter() - training_ended,
            },
        }
        if on_trained is not None:
            on_trained(trained)
        stage = "reload_evaluate"
        return _finish_fit(trained, held_out, started)
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        return _failure(exc, stage)


def _finish_fit(trained, held_out, started):
    reloading = perf_counter()
    calculator = load_mlp_calculator(trained["artifact"], trained["model_sha256"])
    evaluating = perf_counter()
    validation = _evaluate(calculator, held_out)
    return {
        **trained,
        "status": validation["status"],
        "stage": "reload_evaluate",
        "validation": validation,
        "phase_seconds": {
            **trained.get("phase_seconds", {}),
            "reload": evaluating - reloading,
            "evaluate": perf_counter() - evaluating,
        },
        "wall_seconds": perf_counter() - started,
    }


def _lineage(payload):
    return label_lineage(payload)


def _check_independence(payload, labeled, *, primary_disjoint=False):
    seen, geometries = set(payload.seen_groups), set(payload.seen_geometry_sha256)
    for frame, (atoms, *_) in labeled:
        if (not primary_disjoint and (
            any(group in seen for group in frame_groups(frame))
            or geometry_key(atoms) in geometries
            or split_geometry_key(atoms) in geometries
        )) or not geometries.isdisjoint(cyclic_geometry_keys(atoms)):
            raise MlpError("evaluation_overlaps_prior_dataset", frame.frame_id)


class GenerationTolerance(MlpInput):
    energy_ev_per_atom: Annotated[FiniteFloat, Field(ge=0)] | None = None
    force_ev_per_angstrom: Annotated[FiniteFloat, Field(ge=0)] | None = None
    stress_ev_per_angstrom3: Annotated[FiniteFloat, Field(ge=0)] | None = None


def validate_mlp(
    artifact, expected_sha256, frames, *, previous=None, tolerance=None, calibration=None
):
    """Evaluate a saved model against separately provided independent labeled frames."""
    try:
        if not 1 <= len(frames) <= 128:
            raise MlpError("validation_frame_count_out_of_range")
        rows = [MlpLabeledFrame.model_validate(frame) for frame in frames]
        if any(row.split == "train" for row in rows):
            raise MlpError("validation_must_exclude_training_split")
        labeled = [(row, canonical_labels(row)) for row in rows]
        lineage, groups, geometries = check_dataset(
            rows, require_train=False, geometries_in_order=(values[0] for _, values in labeled)
        )
        payload = PotentialArtifact.model_validate(artifact)
        if lineage != _lineage(payload):
            raise MlpError("evaluation_reference_mismatch")
        evaluation_sha = digest([row.model_dump(mode="json") for row in rows])
        if previous is not None and previous.get("evaluation_sha256") != evaluation_sha:
            raise MlpError("mlp_generation_evaluation_dataset_mismatch")
        if previous is not None and previous.get("model_sha256") != payload.previous_model_sha256:
            raise MlpError("mlp_evaluation_not_previous_generation")
        protected_keys = set(payload.held_out_geometry_sha256)
        protected_groups = set(payload.held_out_groups)
        # A pinned ancestor evaluation can be repeated on explicitly protected holdouts.
        # A historical artifact holds only the original basis; an empty
        # intersection of literal hashes does not rule out a cyclic reindexing.
        _check_independence(
            payload,
            (
                (row, values) for row, values in labeled
                if previous is None
                or not set(frame_groups(row)) <= protected_groups
                or split_geometry_key(values[0]) not in protected_keys
            ),
            primary_disjoint=groups.isdisjoint(payload.seen_groups) and geometries.isdisjoint(
                payload.seen_geometry_sha256
            ),
        )
        calculator = load_mlp_calculator(artifact, expected_sha256)
        result = _evaluate(calculator, labeled)
        if calibration is not None:
            result["force_calibration"] = summarize_force_calibration(
                labeled, result["records"], calibration
            )
        if previous is not None:
            result["generation_comparison"] = _generation_review(result, previous, tolerance, expected_sha256)
        return {
            **result,
            "model_sha256": expected_sha256,
            "evaluation_sha256": evaluation_sha,
            "holdout_identity": {
                "groups": sorted(groups),
                "geometry_sha256": sorted(geometries),
            },
        }
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        return _failure(exc, "independent_evaluation")


def _generation_review(current, previous, limits, candidate_sha):
    """Check pooled force RMSE on each fixed split as well as paired trajectory errors."""
    comparison = _compare_generations(current["records"], previous, limits)
    tolerance = comparison["tolerances"].get("force_ev_per_angstrom")
    by_split = {}
    exceeded = []
    count = len(current["records"])
    complete = comparison["common_supported_frames"] == comparison["paired_frames"]["force_ev_per_angstrom"] == count
    if complete:
        for split, metrics in current["metrics"].items():
            new = metrics["overall"]
            old = previous.get("metrics", {}).get(split, {}).get("overall", {})
            field = "force_component_rmse_ev_per_angstrom"
            if old.get("frames") != new["frames"] or old.get(field) is None:
                raise MlpError("mlp_generation_evaluation_dataset_mismatch", split)
            delta = new[field] - old[field]
            by_split[split] = {
                "frames": new["frames"],
                "previous_rmse_ev_per_angstrom": old[field],
                "candidate_rmse_ev_per_angstrom": new[field],
                "delta_ev_per_angstrom": delta,
            }
            if tolerance is not None and delta > tolerance:
                exceeded.append(split)
    decision, chosen = "insufficient_evidence", None
    if (
        complete and tolerance is not None
        and all(comparison["paired_frames"][q] == count for q in comparison["tolerances"])
    ):
        if comparison["regressed_trajectories"] or exceeded:
            decision, chosen = "retain_previous", previous["model_sha256"]
        else:
            decision, chosen = "candidate_for_review", candidate_sha
    if exceeded:
        comparison["diagnosis"] = "regression_detected"
    comparison["force_handoff"] = {
        "decision": decision,
        "model_sha256": chosen,
        "by_split": by_split,
        "exceeded_splits": exceeded,
    }
    return comparison


def _compare_generations(records, previous, tolerance):
    old_records = {row["frame_id"]: row for row in previous["records"]}
    compared = []
    by_trajectory = defaultdict(list)
    limits = tolerance.model_dump(exclude_none=True) if tolerance is not None else {}
    metrics = {
        "energy_error_ev_per_atom": "energy_ev_per_atom",
        "force_rmse_ev_per_angstrom": "force_ev_per_angstrom",
        "stress_rmse_ev_per_angstrom3": "stress_ev_per_angstrom3",
    }
    if len(old_records) != len(records) or len(old_records) != len(previous["records"]):
        raise MlpError("mlp_generation_evaluation_dataset_mismatch")
    for row in records:
        old = old_records.get(row["frame_id"])
        if old is None or old.get("label_sha256") != row["label_sha256"]:
            raise MlpError("mlp_generation_evaluation_dataset_mismatch", row["frame_id"])
        delta = {
            key: abs(row[key]) - abs(old[key])
            for key in metrics
            if row.get(key) is not None and old.get(key) is not None
        }
        compared.append(
            {
                "frame_id": row["frame_id"],
                "label_sha256": row["label_sha256"],
                "parent_id": row["parent_id"],
                "trajectory_id": row["trajectory_id"],
                "previous_status": old["status"],
                "current_status": row["status"],
                "previous_code": old.get("code"),
                "current_code": row.get("code"),
                "absolute_error_delta": delta,
            }
        )
        by_trajectory[(row["parent_id"], row["trajectory_id"])].append(compared[-1])
    trajectory_diagnostics = []
    for (parent, trajectory), pairs in sorted(by_trajectory.items()):
        lost = sum(
            pair["previous_status"] == "ok" and pair["current_status"] != "ok" for pair in pairs
        )
        common = sum(pair["previous_status"] == pair["current_status"] == "ok" for pair in pairs)
        changes = {}
        exceeded = []
        for metric, quantity in metrics.items():
            values = [
                pair["absolute_error_delta"][metric]
                for pair in pairs
                if metric in pair["absolute_error_delta"]
            ]
            mean = math.fsum(values) / len(values) if values else None
            changes[metric] = {"pairs": len(values), "mean_absolute_error_delta": mean}
            if quantity in limits and mean is not None and mean > limits[quantity]:
                exceeded.append(quantity)
        trajectory_diagnostics.append(
            {
                "parent_id": parent,
                "trajectory_id": trajectory,
                "frames": len(pairs),
                "common_supported_frames": common,
                "lost_supported_frames": lost,
                "error_changes": changes,
                "tolerances_exceeded": exceeded,
            }
        )
    regressed = sum(
        bool(row["lost_supported_frames"] or row["tolerances_exceeded"])
        for row in trajectory_diagnostics
    )
    common = sum(row["common_supported_frames"] for row in trajectory_diagnostics)
    # Two supported predictions need not have a paired reference for every
    # quantity. A single stress-labelled frame cannot qualify a whole trajectory.
    paired_frames = {
        quantity: sum(row["error_changes"][metric]["pairs"] for row in trajectory_diagnostics)
        for metric, quantity in metrics.items()
    }
    incomplete = common < len(compared) or any(
        paired_frames[quantity] < len(compared) for quantity in limits
    )
    return {
        "previous_model_sha256": previous["model_sha256"],
        "tolerances": limits,
        "regressed_trajectories": regressed,
        "common_supported_frames": common,
        "paired_frames": paired_frames,
        "diagnosis": (
            "regression_detected"
            if regressed
            else "incomplete_comparison"
            if incomplete
            else "within_declared_tolerances"
            if limits
            else "descriptive_only"
        ),
        "trajectories": trajectory_diagnostics,
        "status_counts": dict(
            Counter(f"{row['previous_status']}_to_{row['current_status']}" for row in compared)
        ),
        "frames": compared,
    }


def _prediction(atoms, calculator):
    atoms.calc = calculator
    return {
        "energy_ev": float(atoms.get_potential_energy()),
        "force_basis": "raw",
        "force_unit": "eV/angstrom",
        "forces_ev_per_angstrom": atoms.get_forces(apply_constraint=False).tolist(),
        "stress_ev_per_angstrom3": atoms.get_stress(
            voigt=True, apply_constraint=False, include_ideal_gas=False
        ).tolist(),
    }


def _outside_support(code):
    return code.endswith("_outside_training_domain") or code in {
        "element_outside_backend",
        "cell_too_dense_for_backend",
        "distance_below_support_limit",
        "isolated_atom_outside_backend",
    }


def _evaluate(calculator, rows, *, transferred=None):
    import numpy as np
    from ase.stress import full_3x3_to_voigt_6_stress

    errors = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(lambda: defaultdict(Counter))
    records = []
    for row, (atoms, energy, forces, stress) in rows:
        record = {
            "frame_id": row.frame_id,
            "split": row.split,
            "parent_id": row.parent_id,
            "trajectory_id": row.trajectory_id,
            "evidence_kind": row.source.evidence_kind,
            "label_sha256": digest(row.model_dump(mode="json")),
        }
        strata = [
            ("overall", None),
            ("by_parent", row.parent_id),
            ("by_trajectory", row.trajectory_id),
            ("by_evidence", row.source.evidence_kind),
            ("by_composition", atoms.get_chemical_formula()),
            ("by_structure_class", row.structure_class or "unknown"),
        ]
        for stratum in strata:
            coverage[row.split][stratum]["attempted"] += 1
        try:
            pred = _prediction(atoms, calculator) if transferred is None else transferred[row.frame_id]
        except (ValueError, RuntimeError, OverflowError) as exc:
            failure = _failure(exc, "predict")
            category = "outside_support" if _outside_support(failure["code"]) else "failed"
            for stratum in strata:
                coverage[row.split][stratum][category] += 1
            records.append({**record, **failure, "support": category})
            continue
        e = (pred["energy_ev"] - energy) / len(atoms)
        f = np.asarray(pred["forces_ev_per_angstrom"]) - forces
        s = (
            None
            if stress is None or pred.get("stress_ev_per_angstrom3") is None
            else (np.asarray(pred["stress_ev_per_angstrom3"]) - full_3x3_to_voigt_6_stress(stress))
        )
        values = (e, f.ravel(), s)
        for stratum in strata:
            errors[row.split][stratum].append(values)
            coverage[row.split][stratum]["evaluated"] += 1
        records.append(
            {
                **record,
                **pred,
                "status": "ok",
                "support": "within_support" if transferred is None else "unverified",
                "energy_error_ev_per_atom": e,
                "force_rmse_ev_per_angstrom": float(np.sqrt(np.mean(f * f))),
                "stress_rmse_ev_per_angstrom3": None
                if s is None
                else float(np.sqrt(np.mean(s * s))),
            }
        )
    summaries = {}
    for split, attempted in coverage.items():
        strata_metrics = {}
        for (kind, key), counts in attempted.items():
            metric = {**_metrics(errors[split][(kind, key)]), **counts}
            if key is None:
                strata_metrics[kind] = metric
            else:
                strata_metrics.setdefault(kind, {})[key] = metric
        summaries[split] = strata_metrics
    successful = sum(row["status"] == "ok" for row in records)
    return {
        "status": "ok" if successful == len(records) else "partial" if successful else "blocked",
        "metrics": summaries,
        "records": records,
        "scientific_qualification": "not_assessed",
        "uncertainty": "not_estimated",
    }


def _metrics(group):
    import numpy as np

    def rmse(values):
        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None

    energy, forces, stress = zip(*group, strict=True) if group else ((), (), ())
    stress_values = [value for value in stress if value is not None]
    return {
        "frames": len(group),
        "stress_label_frames": len(stress_values),
        "energy_rmse_ev_per_atom": rmse(energy),
        "force_component_rmse_ev_per_angstrom": rmse(np.concatenate(forces)) if forces else None,
        "stress_component_rmse_ev_per_angstrom3": rmse(stress_values),
    }


def score_mlp_frames(artifact, expected_sha256, geometries):
    """Reload once and score geometries in input order with per-frame diagnostics."""
    started = perf_counter()
    try:
        if not 1 <= len(geometries) <= 128:
            raise MlpError("score_frame_count_out_of_range")
        calculator = load_mlp_calculator(artifact, expected_sha256)
    except (ValueError, RuntimeError, OverflowError, ImportError) as exc:
        return _failure(exc, "load")
    import torch

    loaded = perf_counter()
    records, predictions = [], {}
    evaluated = reused = reused_rejections = 0
    for index, geometry in enumerate(geometries):
        spec = None
        try:
            spec = MlpGeometry.model_validate(geometry)
            if spec in predictions:
                row = deepcopy(predictions[spec])
                reused += 1
                reused_rejections += row["status"] != "ok"
            else:
                atoms = spec.to_ase()
                evaluated += 1
                row = {
                    "status": "ok",
                    "model_sha256": expected_sha256,
                    "geometry_sha256": geometry_key(atoms),
                    **_prediction(atoms, calculator),
                }
                predictions[spec] = row
            # The split key ignores atom order. Bind each force array to the
            # actual ordered input, even for equal specs with signed zeros.
            if row["status"] == "ok":
                row["ordered_geometry_sha256"] = digest(spec.model_dump(mode="json"))
        except (ValueError, RuntimeError, OverflowError) as exc:
            row = _failure(exc, "predict")
            # A fixed model's support checks are deterministic. Allow later
            # copies to retry transient errors and numerical failures.
            if spec is not None and _outside_support(row["code"]):
                predictions[spec] = row
        records.append({"index": index, **row})
    elapsed = perf_counter() - loaded
    successful = sum(row["status"] == "ok" for row in records)
    return {
        "status": "ok" if successful == len(records) else "partial" if successful else "blocked",
        "model_sha256": expected_sha256,
        "records": records,
        "loads": 1,
        "evaluated_frames": evaluated,
        "reused_frames": reused,
        "reused_rejections": reused_rejections,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "load_seconds": loaded - started,
        "score_seconds": elapsed,
        "successful_frames_per_second": successful / elapsed if elapsed > 0 else None,
        "scientific_qualification": "not_assessed",
    }
