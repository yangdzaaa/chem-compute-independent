"""SevenNet graph and ASE adapters for the bounded fitted-potential workflow."""

from __future__ import annotations

import importlib.metadata
from copy import deepcopy

from chem_compute_ml.mlp_fitting_data import MlpError

VERSION = "chem_compute_mlp.sevennet_small.v1"
SEVENNET_VERSIONS = ("sevenn", "e3nn", "torch-geometric")


def build_model(numbers, cutoff):
    import sevenn._keys as key
    from sevenn._const import DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG
    from sevenn.model_build import build_E3_equivariant_model

    if importlib.metadata.version("sevenn") != "0.12.1":
        raise MlpError("sevennet_version_unsupported")
    config = deepcopy(DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG)
    config.update({
        key.CUTOFF: cutoff,
        key.NUM_SPECIES: len(numbers),
        key.TYPE_MAP: {number: i for i, number in enumerate(numbers)},
        key.NODE_FEATURE_MULTIPLICITY: 4,
        key.NUM_CONVOLUTION: 2,
        key.CONVOLUTION_WEIGHT_NN_HIDDEN_NEURONS: [8, 8],
        key.CONV_DENOMINATOR: 1.0,
        key.SHIFT: 0.0,
        key.SCALE: 1.0,
    })
    model = build_E3_equivariant_model(config)
    model.set_is_batch_data(False)
    return model


def graph(atoms, cutoff):
    from sevenn.atom_graph_data import AtomGraphData
    from sevenn.train.dataload import unlabeled_atoms_to_graph

    return AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(atoms, cutoff))


def predict(model, prepared):
    import sevenn._keys as key
    import torch

    # SevenNet mutates graph fields and differentiates with respect to edge vectors.
    prediction = model(prepared.clone())
    if (
        any(prediction.get(k) is None for k in (key.PRED_TOTAL_ENERGY, key.PRED_FORCE, key.PRED_STRESS))
        or prediction[key.PRED_STRESS].shape != (6,)
    ):
        raise MlpError("invalid_training_prediction_shape")
    energy = prediction[key.PRED_TOTAL_ENERGY] / prepared.num_atoms
    # SevenNet 0.12.1 pressure-positive order is xx yy zz xy yz zx.
    xx, yy, zz, yz, xz, xy = -prediction[key.PRED_STRESS][[0, 1, 2, 4, 5, 3]]
    # Build the symmetric tensor without detaching its training gradients.
    stress = torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz)).reshape(3, 3)
    return energy, prediction[key.PRED_FORCE], stress


def calculator(model):
    from sevenn.calculator import SevenNetCalculator

    return SevenNetCalculator(model=model, file_type="model_instance", device="cpu")
