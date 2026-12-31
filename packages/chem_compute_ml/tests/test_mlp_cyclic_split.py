"""Equivalent lattice bases should not turn a training frame into a test sample."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.mlp_calibration import ForceCalibration, summarize_force_calibration
from chem_compute_ml.mlp_dataset import revise_dataset
from chem_compute_ml.mlp_fitting import fit_mlp
from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpGeometry,
    MlpLabeledFrame,
    canonical_labels,
    split_geometry_key,
)
from packages.chem_compute_ml.tests.test_mlp_indexed_extxyz import _server
from packages.chem_compute_ml.tests.test_mlp_workflow import SETTINGS, _dataset_frame


def _pair(shift: int) -> tuple[JsonDict, JsonDict]:
    frame: Callable[[int], JsonDict] = _dataset_frame
    train, held = frame(0), frame(1)
    held["split"] = "test"
    geometry = train["geometry"]
    cell = np.array([[7., 0, 0], [1., 8., 0], [-.75, .5, 9.]])
    positions = np.array([[.3, .5, .6], [2.5, .75, .9]])
    geometry.update(cell_angstrom=cell.tolist(), positions_angstrom=positions.tolist())
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = positions + np.array([.15, -.9, .1])
    moved[0] += cell[1]
    held["geometry"].update(
        cell_angstrom=(np.roll(cell, shift, axis=0) @ rotation).tolist(),
        positions_angstrom=(moved[::-1] @ rotation).tolist(), species=geometry["species"][::-1],
    )
    held["forces"] = (np.asarray(train["forces"])[::-1] @ rotation).tolist()
    return train, held


@pytest.mark.parametrize("shift", [1, 2])
def test_cyclic_reindexing_before_model_load(shift: int) -> None:
    revise: Callable[..., JsonDict] = revise_dataset
    fit: Callable[..., JsonDict] = fit_mlp
    key: Callable[..., str] = split_geometry_key
    atoms: Callable[..., object] = MlpGeometry.to_ase
    train, held = _pair(shift)
    original = key(atoms(MlpGeometry.model_validate(train["geometry"])))
    assert original != key(atoms(MlpGeometry.model_validate(held["geometry"])))
    assert fit(dict(SETTINGS, frames=[train, held]))["code"] == "cross_split_duplicate_geometry"
    with pytest.raises(MlpError, match="cross_split_duplicate_geometry"):
        revise([held, train], None, {}, ())
    distinct = deepcopy(held)
    distinct["geometry"]["positions_angstrom"][0][1] += .01
    reserved = key(atoms(MlpGeometry.model_validate(held["geometry"])))
    blocked = fit(dict(SETTINGS, frames=[train, distinct]), dataset_holdout=(set(), {reserved}))
    assert blocked["code"] == "mlp_training_overlaps_dataset_holdout"
    result = revise([train, distinct], None, {}, ())
    assert result["entries"][train["frame_id"]]["geometry_sha256"] == original
    # Same Cartesian coordinates and volume, different cell metric.
    held["geometry"]["cell_angstrom"][shift][2] += .25
    assert revise([train, held], None, {}, ())["frame_count"] == 2


def test_cyclic_axes_in_sharded_history_and_retirement(tmp_path: Path) -> None:
    train, held = _pair(1)
    with _server(tmp_path) as ml:
        def publish(*rows: JsonDict, **extra: object) -> JsonDict:
            return ml(dict(operation="revise_dataset", frames=dict(inline=list(rows)), **extra))

        assert publish(train, held)["code"] == "cross_split_duplicate_geometry"
        baseline = publish(train)["receipt"]
        assert publish(held, previous=baseline)["code"] == "cross_split_duplicate_geometry"
        previous = publish(held)["receipt"]
        assert publish(train, previous=previous)["code"] == "cross_split_duplicate_geometry"
        page = ml(dict(operation="inspect", section="dataset_labels", receipt=previous))["value"]
        item, = page["items"]
        removed = publish(
            previous=previous, expected_labels={item["frame_id"]: item["label_sha256"]},
            remove=[item["frame_id"]],
        )["receipt"]
        assert publish(train, previous=removed)["code"] == "cross_split_duplicate_geometry"
        train["geometry"]["positions_angstrom"][1][0] += .01
        assert publish(train, previous=removed)["status"] == "ok"


def test_cyclic_copies_do_not_inflate_calibration_support() -> None:
    original, copy = _pair(2)
    original["split"] = copy["split"] = "validation"
    frame: Callable[[int], JsonDict] = _dataset_frame
    test = dict(frame(3), split="test")
    labels: Callable[..., tuple[object, ...]] = canonical_labels
    summarize: Callable[..., JsonDict] = summarize_force_calibration
    frames = [MlpLabeledFrame.model_validate(row) for row in (original, copy, test)]
    result = summarize(
        [(row, labels(row)) for row in frames],
        [dict(status="ok", forces_ev_per_angstrom=row["forces"]) for row in (original, copy, test)],
        ForceCalibration(
            coverage=.6, near_zero_ev_per_angstrom=.01, force_bin_boundary_ev_per_angstrom=.5,
            coordination_cutoff_angstrom=3.,
        ),
    )
    assert result["calibration_groups"] == 1
    assert result["coverage_status"] == "insufficient_calibration_groups"
    assert result["force_error_bound_ev_per_angstrom"] is None
