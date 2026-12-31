"""Check an external ExtXYZ evaluation against an original held-out page or split."""

from __future__ import annotations

import io
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.mlp_calibration import _independent_blocks
from chem_compute_ml.mlp_fitting import _evaluate
from chem_compute_ml.mlp_fitting_data import (
    MlpError,
    MlpLabeledFrame,
    _ase_label_properties,
    _extxyz_selection,
    canonical_labels,
    check_extxyz_state,
    check_label_binding,
    digest,
)

if TYPE_CHECKING:
    from ase import Atoms

    from chem_compute_ml.mlp_workflow import ExtxyzPredictionFile


def _read(raw: bytes, count: int, *, batch: bool = False) -> list[Atoms]:
    from ase.io.extxyz import XYZError, read_extxyz

    parse: Callable[..., Any] = read_extxyz
    text, actual = _extxyz_selection(raw.decode("utf-8"), count, None, allow_short=batch)
    try:
        images = list(parse(io.StringIO(text), index=slice(None), properties_parser=_ase_label_properties))
    except MlpError:
        raise
    except (XYZError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise MlpError("invalid_extxyz", str(exc)) from exc
    if len(images) != actual:
        raise MlpError("extxyz_frame_count_mismatch")
    return images


def _prediction(atoms: Atoms, columns: str, frame_id: str) -> JsonDict:
    import numpy as np

    if columns == "MACE":
        energy = atoms.info.get("MACE_energy")
        forces = atoms.arrays.get("MACE_forces")
        stress = atoms.info.get("MACE_stress")
    else:
        results = atoms.calc.results if atoms.calc is not None else {}
        energy = results.get("energy")
        forces = results.get("forces")
        stress = results.get("stress")
    # Never fall back to REF_* training labels or fill absent stress with zero.
    if energy is None or forces is None:
        raise MlpError("missing_extxyz_prediction", frame_id)
    for value in (energy, forces, stress):
        if value is not None:
            array = np.asarray(value)
            if array.dtype.kind not in "fiu" or not np.isfinite(array).all() or (np.abs(array) > 1e140).any():
                raise MlpError("invalid_extxyz_prediction", frame_id)
    if np.shape(energy) != () or np.shape(forces) != (len(atoms), 3):
        raise MlpError("invalid_extxyz_prediction_shape", frame_id)
    if stress is not None:
        tensor = np.asarray(stress)
        if tensor.shape in ((9,), (3, 3)):
            tensor = tensor.reshape(3, 3)
            if not np.allclose(tensor, tensor.T, atol=1e-10, rtol=0):
                raise MlpError("nonsymmetric_extxyz_stress", frame_id)
            tensor = tensor[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        if tensor.shape != (6,):
            raise MlpError("invalid_extxyz_stress_shape", frame_id)
        stress = tensor.tolist()
    return dict(
        energy_ev=float(energy), forces_ev_per_angstrom=np.asarray(forces).tolist(),
        force_basis="raw", force_unit="eV/angstrom", stress_ev_per_angstrom3=stress,
    )


def prediction_report(items: list[JsonDict], source: JsonDict, raw: bytes) -> JsonDict:
    """Rejoin by immutable label digest. No minimum-image or atom order guessing."""
    images = _read(raw, len(items))
    if any(not isinstance(image.info.get("label_digest"), str) for image in images):
        raise MlpError("prediction_page_label_mismatch")
    by_id = {image.info["label_digest"]: image for image in images}
    if len(by_id) != len(items) or set(by_id) != {"sha256:" + item["label_sha256"] for item in items}:
        raise MlpError("prediction_page_label_mismatch")
    return _joined_report(items, source, by_id)


def prediction_files_report(
    items: list[JsonDict], role: str, files: tuple[ExtxyzPredictionFile, ...],
    load: Callable[[ExtxyzPredictionFile, int], bytes],
) -> JsonDict:
    """Join complete, independently pinned files without assuming page order or stitching partial frames."""
    expected = {"sha256:" + row["label_sha256"] for row in items}
    by_id: dict[str, Atoms] = {}
    locations: dict[str, JsonDict] = {}
    context = files[0].model_dump(exclude={"path", "sha256"})
    remaining = 8_000_000
    for index, ref in enumerate(files):
        where = dict(role=role, file_index=index, file_sha256=ref.sha256)
        if ref.model_dump(exclude={"path", "sha256"}) != context:
            raise MlpError("prediction_file_context_mismatch", where)
        if remaining <= 0:
            raise MlpError("prediction_file_budget_exceeded", where)
        try:
            raw = load(ref, remaining)
            images = _read(raw, 512, batch=True)
        except MlpError as exc:
            raise MlpError(exc.code, where) from exc
        remaining -= len(raw)
        for offset, image in enumerate(images):
            key = image.info.get("label_digest")
            location = dict(where, file_frame_index=offset)
            if not isinstance(key, str) or key not in expected or (
                "split" in image.info and str(image.info["split"]) != items[0]["split"]
            ):
                raise MlpError("prediction_label_outside_split", dict(
                    location, expected_split=items[0]["split"],
                    label_digest=key[:80] if isinstance(key, str) else None,
                ))
            if key in locations:
                raise MlpError("duplicate_prediction_label", dict(location, label_digest=key, first=locations[key]))
            locations[key] = location
            by_id[key] = image
    if len(by_id) != len(items):
        missing = [
            dict(split_index=i, frame_id=row["frame_id"], label_sha256=row["label_sha256"])
            for i, row in enumerate(items) if "sha256:" + row["label_sha256"] not in by_id
        ]
        raise MlpError("missing_prediction_labels", dict(role=role, count=len(missing), examples=missing[:8]))
    result = _joined_report(items, context, by_id)
    result["prediction_file_sha256s"] = [ref.sha256 for ref in files]
    for row in result["records"]:
        row["prediction_location"] = locations["sha256:" + row["label_sha256"]]
    return result


def _joined_report(items: list[JsonDict], source: JsonDict, by_id: dict[str, Atoms]) -> JsonDict:
    import numpy as np

    labels: Callable[..., Any] = canonical_labels
    evaluate: Callable[..., JsonDict] = _evaluate
    components: Callable[..., Any] = _independent_blocks
    rows = []
    predictions = {}
    for item in items:
        row = MlpLabeledFrame.model_validate(item["frame"])
        if (
            digest(item["frame"]) != item["label_sha256"] or row.frame_id != item["frame_id"]
            or row.split != item["split"] or row.split == "train"
        ):
            raise MlpError("mlp_dataset_label_pin_mismatch", row.frame_id)
        prediction = by_id["sha256:" + item["label_sha256"]]
        info = prediction.info
        check_label_binding(info, item["frame"])
        check_extxyz_state(info, row.source)
        if (
            row.source.energy_reference != source["energy_reference"]
            or row.source.energy_kind != source["energy_kind"]
            or any(k in info and str(info[k]) != source[k] for k in ("energy_reference", "energy_kind", "model_sha256"))
            or any(k in info and str(info[k]) != row.frame_id for k in ("frame_id", "aimd_frame_id"))
            or ("origin_trajectory_ref" in info and str(info["origin_trajectory_ref"]) != row.source.origin_trajectory_ref)
        ):
            raise MlpError("prediction_context_mismatch", row.frame_id)
        values = labels(row)
        reference = values[0]
        if (
            not np.array_equal(prediction.numbers, reference.numbers)
            or not np.array_equal(prediction.pbc, reference.pbc)
            or not np.allclose(prediction.cell.array, reference.cell.array, rtol=0, atol=5.1e-9)
            or not np.allclose(prediction.positions, reference.positions, rtol=0, atol=5.1e-9)
        ):
            raise MlpError("prediction_ordered_geometry_mismatch", row.frame_id)
        predictions[row.frame_id] = _prediction(prediction, source["columns"], row.frame_id)
        rows.append((row, values))
    result = evaluate(None, rows, transferred=predictions)
    blocks = components(rows)
    groups = len(set(blocks.values()))
    for i, record in enumerate(result["records"]):
        record["group"] = rows[blocks[i][1]][0].frame_id
        for key in ("forces_ev_per_angstrom", "energy_ev", "stress_ev_per_angstrom3"):
            record.pop(key)
        if not math.isfinite(record["force_rmse_ev_per_angstrom"]):
            raise MlpError("nonfinite_prediction_error", record["frame_id"])
    return dict(
        **result, prediction_sha256=source.get("sha256"), model_sha256=source["model_sha256"],
        model_digest_verified=False, energy_reference=source["energy_reference"], energy_kind=source["energy_kind"],
        groups=groups, scope_status="single_group_descriptive_only" if groups == 1 else "descriptive",
        stress_reference_frames=sum(values[3] is not None for _, values in rows),
        residual_direction="prediction_minus_reference", force_weighting="one_vote_per_cartesian_component",
    )


def paired_errors(current: JsonDict, baseline: JsonDict, split: str) -> JsonDict:
    """Never compare two stress scores evaluated on different subsets."""
    new = current["metrics"][split]["overall"]
    old = baseline["metrics"][split]["overall"]
    energy = "energy_rmse_ev_per_atom"
    force = "force_component_rmse_ev_per_angstrom"
    stress = "stress_component_rmse_ev_per_angstrom3"
    complete = new["stress_label_frames"] == old["stress_label_frames"] == current["stress_reference_frames"] > 0
    return dict(
        direction="predictions_minus_baseline", lower_is_better=True,
        **{
            energy: new[energy] - old[energy], force: new[force] - old[force],
            stress: new[stress] - old[stress] if complete else None,
        },
        stress_complete=complete,
    )


def compact_errors(report: JsonDict, split: str) -> None:
    """Retain exact pooled metrics and locators, not every trajectory breakdown."""
    report["metrics"] = {split: {"overall": report["metrics"][split]["overall"]}}
    records = report.pop("records")
    worst = {}
    for metric in ("energy_error_ev_per_atom", "force_rmse_ev_per_angstrom", "stress_rmse_ev_per_angstrom3"):
        available = [(i, row) for i, row in enumerate(records) if row[metric] is not None]
        if available:
            index, row = max(available, key=lambda pair: abs(pair[1][metric]))
            worst[metric] = dict(
                frame_id=row["frame_id"], label_sha256=row["label_sha256"], split_index=index,
                parent_id=row["parent_id"], trajectory_id=row["trajectory_id"], value=row[metric],
            )
            if "prediction_location" in row:
                worst[metric]["prediction_location"] = row["prediction_location"]
    report["largest_absolute_errors"] = worst
