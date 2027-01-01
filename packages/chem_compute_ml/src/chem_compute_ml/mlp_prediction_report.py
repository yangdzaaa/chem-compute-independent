"""Check an external ExtXYZ evaluation against an original held-out page or split."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.force_conventions import raw_prediction
from chem_compute_ml.local_worker import finite_json_number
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
    result = _joined_report(items, source, by_id)
    locations = {key: i for i, key in enumerate(by_id)}
    for row in result["records"]:
        row["prediction_location"] = dict(
            file_sha256=source["sha256"], file_frame_index=locations["sha256:" + row["label_sha256"]],
        )
    return result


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
            or any(k in info and str(info[k]) != row.source.origin_trajectory_ref
                   for k in ("origin_trajectory_ref", "source_trajectory_id"))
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
    return _measure(rows, predictions, source, items)


def saved_prediction_report(
    items: list[JsonDict], role: str, operation: str, result: JsonDict, file_sha: str,
) -> JsonDict:
    """Recompute from recorded predictions, not cached scores. Require a complete named partition."""
    if operation not in ("validate", "fit"):
        raise MlpError("mlp_receipt_operation_mismatch", role)
    model = result.get("model_sha256")
    if not isinstance(model, str) or len(model) != 64 or any(c not in "0123456789abcdef" for c in model):
        raise MlpError("mlp_model_provenance_mismatch", role)
    if operation == "fit" and digest(result.get("artifact")) != model:
        raise MlpError("mlp_model_provenance_mismatch", role)
    evaluation = result["validation"] if operation == "fit" else result
    split = items[0]["split"]
    expected = {item["frame_id"]: item for item in items}
    predictions: JsonDict = {}
    locations: JsonDict = {}
    for offset, record in enumerate(evaluation["records"]):
        key = record["frame_id"]
        where = dict(role=role, file_sha256=file_sha, file_frame_index=offset, frame_id=key)
        if record.get("split") not in ("test", "validation"):
            raise MlpError("prediction_label_outside_split", where)
        if record["split"] != split:
            if key in expected:
                raise MlpError("prediction_label_outside_split", where)
            continue
        if key in predictions:
            raise MlpError("duplicate_prediction_label", where)
        item = expected.get(key)
        if (
            item is None or record.get("label_sha256") != item["label_sha256"]
            or any(record.get(k) != item["frame"][k] for k in ("parent_id", "trajectory_id"))
            or record.get("model_sha256", model) != model
        ):
            raise MlpError("mlp_dataset_label_pin_mismatch", where)
        if record.get("status") != "ok":
            raise MlpError("saved_prediction_unavailable", dict(where, reason=record.get("code")))
        stress = record.get("stress_ev_per_angstrom3")
        if (
            not raw_prediction(record, len(item["frame"]["geometry"]["species"]))
            or not finite_json_number(record.get("energy_ev"))
            or record.get("energy_unit", "eV") != "eV"
            or record.get("stress_unit", "eV/angstrom^3") != "eV/angstrom^3"
            or record.get("stress_sign", "tensile_positive") != "tensile_positive"
            or (stress is not None and (
                not isinstance(stress, list) or len(stress) != 6 or not all(map(finite_json_number, stress))
            ))
        ):
            raise MlpError("invalid_saved_prediction", where)
        predictions[key] = dict(
            energy_ev=record["energy_ev"], forces_ev_per_angstrom=record["forces_ev_per_angstrom"],
            stress_ev_per_angstrom3=stress,
        )
        locations[key] = where
    labels: Callable[..., Any] = canonical_labels
    rows = []
    for index, item in enumerate(items):
        frame = MlpLabeledFrame.model_validate(item["frame"])
        if frame.frame_id not in predictions:
            raise MlpError("missing_prediction_labels", dict(role=role, split_index=index, frame_id=frame.frame_id))
        if frame.split != split or frame.frame_id != item["frame_id"] or digest(item["frame"]) != item["label_sha256"]:
            raise MlpError("mlp_dataset_label_pin_mismatch", item["frame_id"])
        rows.append((frame, labels(frame)))
    report = _measure(rows, predictions, dict(
        sha256=file_sha, model_sha256=model, energy_kind=rows[0][0].source.energy_kind,
        energy_reference=rows[0][0].source.energy_reference,
    ), items)
    report["evaluation_operation"] = operation
    for row in report["records"]:
        row["prediction_location"] = locations[row["frame_id"]]
    return report


def _peak_atom(frame: MlpLabeledFrame, j: int, forces: Any, predicted: Any) -> JsonDict:
    order = frame.label_to_geometry
    upstream = frame.source.upstream_source_to_label_atom_index
    if upstream is not None and sorted(upstream) != list(range(len(frame.geometry.species))):
        raise MlpError("invalid_upstream_atom_mapping", frame.frame_id)
    return dict(
        geometry_atom_index=j, stored_force_index=order.index(j) if order else j,
        upstream_label_atom_index=upstream[j] if upstream else None,
        element=frame.geometry.species[j], position_angstrom=list(frame.geometry.positions_angstrom[j]),
        reference_ev_per_angstrom=forces[j].tolist(), prediction_ev_per_angstrom=predicted[j].tolist(),
        error_ev_per_angstrom=(predicted[j] - forces[j]).tolist(),
    )


def _measure(
    rows: list[tuple[MlpLabeledFrame, Any]], predictions: JsonDict, source: JsonDict, items: list[JsonDict],
) -> JsonDict:
    import numpy as np

    evaluate: Callable[..., JsonDict] = _evaluate
    components: Callable[..., Any] = _independent_blocks
    result = evaluate(None, rows, transferred=predictions)
    history = {r["frame_id"]: r["source_history"] for r in items if r.get("source_history")}
    blocks = components(rows, source_history=history)
    groups = len(set(blocks.values()))
    for i, record in enumerate(result["records"]):
        record["group"] = rows[blocks[i][1]][0].frame_id
        frame, (atoms, energy, forces, _) = rows[i]
        predicted = np.asarray(record["forces_ev_per_angstrom"])
        residual = predicted - forces
        norms = np.linalg.norm(residual, axis=1)
        index = int(norms.argmax())
        record.update(
            reference_ev_per_atom=energy / len(atoms),
            prediction_ev_per_atom=record["energy_ev"] / len(atoms),
            max_force_vector_error_ev_per_angstrom=float(norms[index]),
            peak_atom=_peak_atom(frame, index, forces, predicted),
        )
        if frame.cartesian_move_mask is not None:
            mask = np.asarray(frame.cartesian_move_mask)
            record["movable_cartesian_components"] = int(mask.sum())
            record["peak_atom"]["cartesian_move_mask"] = mask[index].tolist()
            if mask.any():
                active = np.where(mask, residual, 0.)
                sizes = np.linalg.norm(active, axis=1)
                j = int(np.argmax(np.where(mask.any(axis=1), sizes, -1.)))
                record.update(
                    max_movable_force_vector_error_ev_per_angstrom=float(sizes[j]),
                    movable_peak_atom=dict(
                        _peak_atom(frame, j, forces, predicted), cartesian_move_mask=mask[j].tolist(),
                        movable_error_ev_per_angstrom=active[j].tolist(),
                    ),
                )
        for key in ("forces_ev_per_angstrom", "energy_ev", "stress_ev_per_angstrom3"):
            record.pop(key)
        if not all(
            math.isfinite(record[k]) for k in (
                "energy_error_ev_per_atom", "force_rmse_ev_per_angstrom",
                "stress_rmse_ev_per_angstrom3", "max_force_vector_error_ev_per_angstrom",
            ) if record[k] is not None
        ):
            raise MlpError("nonfinite_prediction_error", record["frame_id"])
    return dict(
        **result, prediction_sha256=source.get("sha256"), model_sha256=source["model_sha256"],
        model_digest_verified=False, energy_reference=source["energy_reference"], energy_kind=source["energy_kind"],
        frames_with_source_history=len(history),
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
    report["movable_force_scope"] = dict(
        evaluated=sum(bool(r.get("movable_cartesian_components")) for r in records),
        all_fixed=sum(r.get("movable_cartesian_components") == 0 for r in records),
        unrecorded=sum("movable_cartesian_components" not in r for r in records),
        note="Explicit dataset Cartesian masks only. Raw peaks retained. Already labelled holdout; review only.",
    )
    for metric in (
        "energy_error_ev_per_atom", "force_rmse_ev_per_angstrom", "stress_rmse_ev_per_angstrom3",
        "max_force_vector_error_ev_per_angstrom", "max_movable_force_vector_error_ev_per_angstrom",
    ):
        available = [(i, row) for i, row in enumerate(records) if row.get(metric) is not None]
        if available:
            index, row = max(available, key=lambda pair: abs(pair[1][metric]))
            worst[metric] = dict(
                frame_id=row["frame_id"], label_sha256=row["label_sha256"], split_index=index,
                parent_id=row["parent_id"], trajectory_id=row["trajectory_id"], value=row[metric],
            )
            if metric == "max_force_vector_error_ev_per_angstrom":
                worst[metric]["peak_atom"] = row["peak_atom"]
            if metric == "max_movable_force_vector_error_ev_per_angstrom":
                worst[metric]["peak_atom"] = row["movable_peak_atom"]
            if "prediction_location" in row:
                worst[metric]["prediction_location"] = row["prediction_location"]
    report["largest_absolute_errors"] = worst


def review_csv(page: JsonDict, reports: JsonDict) -> JsonDict:
    """One row per role and frame. Preserve IDs and distinguish missing stress from zero."""
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    metrics = (
        "reference_ev_per_atom", "prediction_ev_per_atom", "energy_error_ev_per_atom",
        "force_rmse_ev_per_angstrom", "stress_rmse_ev_per_angstrom3", "max_force_vector_error_ev_per_angstrom",
    )
    atom_ids = ("geometry_atom_index", "stored_force_index", "upstream_label_atom_index", "element")
    vectors = ("position_angstrom", "reference_ev_per_angstrom", "prediction_ev_per_angstrom", "error_ev_per_angstrom")
    writer.writerow([
        "role", "split", "split_index", "frame_id", "parent_id", "trajectory_id", "group", "atoms",
        "method_ref", "energy_reference", "energy_kind", *metrics, *atom_ids,
        *(f"{v}_{axis}" for v in vectors for axis in "xyz"),
        "source_ref", "source_frame_index", "source_sha256", "dataset_sha256", "label_sha256",
        "model_sha256_declared", "prediction_file_sha256", "prediction_file_frame_index",
    ])
    for role, report in reports.items():
        for index, (item, row) in enumerate(zip(page["items"], report["records"], strict=True), page.get("offset", 0)):
            if item["label_sha256"] != row["label_sha256"]:
                raise MlpError("mlp_dataset_label_pin_mismatch", item["frame_id"])
            source = item["frame"]["source"]
            atom = row["peak_atom"]
            location = row.get("prediction_location", {})
            writer.writerow([
                role, row["split"], item.get("split_index", index),
                *("id:" + row[key] for key in ("frame_id", "parent_id", "trajectory_id", "group")),
                len(item["frame"]["geometry"]["species"]), "id:" + source["method_ref"],
                "id:" + source["energy_reference"], source["energy_kind"],
                *(row[k] for k in metrics), *(atom[k] for k in atom_ids), *(x for v in vectors for x in atom[v]),
                "id:" + source["source_ref"], source["source_frame_index"],
                *("sha256:" + pin for pin in (
                    source["source_sha256"], page["dataset_sha256"], row["label_sha256"], report["model_sha256"],
                    location.get("file_sha256") or report["prediction_sha256"],
                )), location.get("file_frame_index"),
            ])
            if data.tell() > 4_000_000:
                raise MlpError("prediction_csv_too_large_export_one_role")
    content = data.getvalue()
    raw = content.encode()
    if len(raw) > 4_000_000:
        raise MlpError("prediction_csv_too_large_export_one_role")
    return dict(
        format="csv", media_type="text/csv", content=content, sha256=sha256(raw).hexdigest(),
        scope="One peak vector per frame and role. Zero-based indices. Prediction minus reference. "
              "Prefixes id: and sha256: protect text. Not an atom population or verified model provenance.",
    )
