"""Data-only forest snapshots. No pickle, dynamic classes or native tree restoration."""

import platform
from statistics import median
from typing import Literal

from pydantic import Field

from chem_compute_ml.grouped_regression import (
    Candidate,
    Column,
    _dataset_version,
    _Record,
    label_provenance,
)
from chem_compute_ml.matrix_regression import DescriptorMatrix, digest, electronic_features
from chem_compute_ml.regression_acquisition import Acquisition, propose
from chem_compute_ml.regression_screen import Screen, evaluate_screen


class PredictGrouped(_Record):
    acquisition: Acquisition | None = None
    grid_rows: list[dict] | None = Field(default=None, min_length=1)
    dataset: dict | None = None
    datasets: list[dict] | None = None
    feature_matrices: list[DescriptorMatrix] | None = Field(default=None, min_length=1)
    screen: Screen | None = None
    compact: bool = False
    operation: Literal["predict_grouped_v1"]
    artifact: dict
    expected_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    expected_dataset_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    feature_matrix: DescriptorMatrix | None = None
    features: list[Column] | None = None
    candidates: list[Candidate] | None = None


def versions():
    import numpy
    import sklearn

    return dict(
        python=platform.python_version(), numpy=numpy.__version__, sklearn=sklearn.__version__
    )


def export(model, result, batch, spec):
    from chem_compute_ml.feature_domain import fit_feature_domain

    names = [f.name for f in batch.features]
    selected = [names.index(n) for n in result["selected_features"]]
    trees = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        trees.append(
            [
                [int(left), int(right), selected[f] if f >= 0 else int(f), float(t), float(v)]
                for left, right, f, t, v in zip(
                    tree.children_left,
                    tree.children_right,
                    tree.feature,
                    tree.threshold,
                    tree.value[:, 0, 0],
                    strict=True,
                )
            ]
        )
    dataset_version = result.get("dataset_version")
    if dataset_version is None:
        dataset_version = _dataset_version(batch)
    artifact = dict(
        format="grouped_rf_json_v1",
        dataset_version=dataset_version,
        versions=versions(),
        preprocessing="ordered_float32",
        selected_features=result["selected_features"],
        training_bounds=result["training_bounds"],
        feature_domain=fit_feature_domain([r for r in batch.rows if r.split in (None, "train")]),
        features=result["request"]["features"],
        target=result["request"]["target"],
        matrix_spec=spec,
        replay_inputs={
            r.sample_id: digest([r.source_sha256.lower(), r.values])
            for r in batch.rows
            if spec and r.source_sha256
        },
        label_context=result["label_context"],
        **({"label_provenance": lineage} if (lineage := label_provenance(batch)) else {}),
        training_median=median(r.label for r in batch.rows if r.split in (None, "train")),
        identity_bound=bool(
            spec
            and spec.get("compatibility_policy")
            and all(r.task_id and r.source_sha256 and r.rotation_group for r in batch.rows)
        ),
        calibration={
            k: v
            for k, v in result.get("calibration", {}).items()
            if k in ("status", "nominal", "radius", "calibration_groups")
        },
        seen={
            field: sorted(
                {
                    getattr(r, field).lower() if field == "source_sha256" else getattr(r, field)
                    for r in batch.rows
                    if getattr(r, field)
                }
            )
            for field in (
                "sample_id",
                "source_sha256",
                "task_id",
                "material_id",
                "rotation_group",
                "parent_id",
            )
        },
        leave_out_by=batch.leave_out_by,
        held_out_categories=sorted(
            {
                getattr(r, batch.leave_out_by)
                for r in batch.rows
                if batch.leave_out_by and r.split in ("calibration", "test")
            }
        ),
        request_sha256=result["request_sha256"],
        trees=trees,
    )
    result.update(
        artifact=artifact,
        artifact_sha256=digest(artifact),
        export_check=[
            dict(sample_id=r.sample_id, prediction=float(v))
            for r, v in zip(
                batch.rows,
                model.predict([[r.values[j] for j in selected] for r in batch.rows]),
                strict=True,
            )
        ],
    )


def _coarse_values(matrices, values, rows):
    """Apply original minus coarse DOS moment differences with provenance checks."""
    from math import isfinite

    def signature(r):
        return tuple(r[k] for k in ("site", "orbital", "spin"))

    by_key = {(r["id"], signature(r)): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate_grid_row")
    coarse = []
    for matrix in matrices:
        for src in matrix.provenance:
            vector = list(values[len(coarse)])
            used = set()
            for j, col in enumerate(matrix.columns):
                key = (src["id"], signature(col))
                r = by_key.get(key)
                metric = col["metric"]
                if (
                    not r
                    or r["source_sha256"] != src["source_sha256"]
                    or r.get(metric) != vector[j]
                ):
                    raise ValueError("grid_source_or_value_mismatch:" + src["id"])
                used.add(key)
                check = r["grid_check"]
                if (
                    check["metrics"] != ["states", "center_ev", "width_ev"]
                    or len(check["delta"]) != 3
                    or not 2 <= check["coarse_points"] < check["points"]
                ):
                    raise ValueError("unavailable_grid_check")
                if metric in check["metrics"]:
                    delta = check["delta"][check["metrics"].index(metric)]
                    if type(delta) not in (int, float) or not isfinite(delta):
                        raise ValueError("missing_grid_delta")
                    vector[j] -= delta
            for key in used:
                del by_key[key]
            coarse.append(vector)
    if by_key:
        raise ValueError("unexpected_grid_row")
    return coarse


def predict(raw):
    import numpy as np

    request = PredictGrouped.model_validate(raw)
    artifact = request.artifact
    if digest(artifact) != request.expected_sha256:
        raise ValueError("artifact_digest_mismatch")
    if (
        request.expected_dataset_sha256 is not None
        and artifact.get("dataset_version", {}).get("sha256") != request.expected_dataset_sha256
    ):
        raise ValueError("prediction_dataset_version_mismatch")
    if (
        artifact.get("format") != "grouped_rf_json_v1"
        or artifact.get("preprocessing") != "ordered_float32"
    ):
        raise ValueError("unknown_forest_format")
    if artifact.get("versions") != versions():
        raise ValueError("dependency_version_mismatch")
    provenance = []
    candidate_context = {}
    if request.feature_matrix is not None or request.feature_matrices:
        if request.features is not None or request.candidates is not None:
            raise ValueError("ambiguous_prediction_input")
        if request.feature_matrix and request.feature_matrices:
            raise ValueError("ambiguous_matrix_batch")
        ids, values = [], []
        matrices = request.feature_matrices or [request.feature_matrix]
        if request.datasets is not None and request.dataset is not None:
            raise ValueError("ambiguous_dataset_batch")
        datasets = (
            request.datasets if request.datasets is not None else [request.dataset] * len(matrices)
        )
        for matrix, data in zip(matrices, datasets, strict=True):
            features, spec, vectors = electronic_features(matrix, data)
            if artifact["features"] != features or artifact["matrix_spec"] != spec:
                raise ValueError("preprocessing_mismatch")
            ids.extend(matrix.samples)
            values.extend(vectors)
            provenance.extend(matrix.provenance)
            if request.acquisition and data:
                candidate_context.update(data["sample_metadata"])
        bindings = artifact.get("replay_inputs", {})
        for src, vector in zip(provenance, values, strict=True):
            key = src["id"]
            if key in bindings and bindings[key] != digest(
                [src["source_sha256"].lower(), list(map(float, vector))]
            ):
                raise ValueError("replay_input_drift:" + key)
        tasks = [s["task_id"] for s in provenance if s.get("task_id")]
        if len({s["source_sha256"].lower() for s in provenance}) != len(ids) or len(tasks) != len(
            set(tasks)
        ):
            raise ValueError("duplicate_source_or_task_across_batches")
    else:
        if (
            request.dataset is not None
            or request.datasets is not None
            or not request.features
            or not request.candidates
        ):
            raise ValueError("missing_prediction_inputs")
        features = [f.model_dump() for f in request.features]
        spec = None
        ids = [c.sample_id for c in request.candidates]
        values = [c.values for c in request.candidates]
    if artifact["features"] != features or artifact["matrix_spec"] != spec:
        raise ValueError("preprocessing_mismatch")
    x = np.asarray(values, dtype=np.float32)
    if (
        x.shape != (len(ids), len(features))
        or not np.isfinite(x).all()
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid_candidate_matrix")
    trees = artifact["trees"]
    if request.grid_rows:
        if not provenance:
            raise ValueError("grid_requires_matrix")
        coarse = np.array(_coarse_values(matrices, values, request.grid_rows), dtype=np.float32)
        if not np.isfinite(coarse).all():
            raise ValueError("invalid_coarse_values")
        x = np.concatenate([x, coarse])
    if not isinstance(trees, list) or not 1 <= len(trees) <= 256:
        raise ValueError("invalid_forest_size")
    sums = np.zeros(len(x))
    square_sums = np.zeros(len(ids)) if request.acquisition else None
    for tree in trees:
        if not isinstance(tree, list) or not tree:
            raise ValueError("invalid_tree")
        pending = {0}
        for i, node in enumerate(tree):
            if not isinstance(node, list) or len(node) != 5 or i not in pending:
                raise ValueError("invalid_node")
            left, right, f, t, v = node
            if (
                any(type(a) is not int for a in (left, right, f))
                or type(t) is not float
                or type(v) is not float
            ):
                raise ValueError("invalid_node_types")
            if left == right == -1 and f == -2:
                continue
            if (
                not (i < left < right < len(tree) and 0 <= f < len(features))
                or left in pending
                or right in pending
            ):
                raise ValueError("invalid_tree_edges")
            pending.update((left, right))
        for j, row in enumerate(x):
            i = 0
            while tree[i][0] != -1:
                left, right, f, t, _ = tree[i]
                i = left if float(row[f]) <= t else right
            sums[j] += tree[i][4]
            if square_sums is not None and j < len(ids):
                square_sums[j] += tree[i][4] ** 2
    if not np.isfinite(sums).all():
        raise ValueError("nonfinite_prediction")
    predictions = [
        dict(sample_id=k, prediction=float(v))
        for k, v in zip(ids, sums[: len(ids)] / len(trees), strict=True)
    ]
    calibration = artifact.get("calibration", {})
    if calibration.get("status") == "empirical":
        radius = calibration["radius"]
        if type(radius) not in (int, float) or radius < 0:
            raise ValueError("invalid_calibration_radius")
        for prediction in predictions:
            prediction.update(
                lower=prediction["prediction"] - radius, upper=prediction["prediction"] + radius
            )
    result = dict(
        target=Column.model_validate(artifact["target"]).model_dump(),
        artifact_sha256=request.expected_sha256,
        origin_authenticated=False,
        predictions=predictions,
        calibration=calibration,
        independent_validation=False,
    )
    if "label_provenance" in artifact:
        result["training_label_provenance"] = artifact["label_provenance"]
    if provenance:
        result["input_links"] = [
            dict(
                sample_id=s["id"],
                task_id=s.get("task_id"),
                source_sha256=s["source_sha256"],
                values_sha256=digest(v),
            )
            for s, v in zip(provenance, values, strict=True)
        ]
        result["input_links_sha256"] = digest(result["input_links"])
    if request.grid_rows:
        result["grid_sensitivity"] = [
            dict(
                sample_id=p["sample_id"],
                coarse_prediction=float(v),
                delta_prediction=p["prediction"] - float(v),
            )
            for p, v in zip(predictions, sums[len(ids) :] / len(trees), strict=True)
        ]
        if request.screen:
            by_id = {r["sample_id"]: r for r in result["grid_sensitivity"]}
            lookup = {r["sample_id"]: r["prediction"] for r in predictions}
            for group in {r.comparison_group for r in request.screen.rows}:
                pool = [r.sample_id for r in request.screen.rows if r.comparison_group == group]
                if len(pool) < request.screen.k or not set(pool) <= by_id.keys():
                    raise ValueError("invalid_grid_screen_pool")
                bound = (
                    sorted(lookup[k] for k in pool)[request.screen.k - 1]
                    + request.screen.degeneracy_ev
                )
                coarse_bound = (
                    sorted(by_id[k]["coarse_prediction"] for k in pool)[request.screen.k - 1]
                    + request.screen.degeneracy_ev
                )
                for key in pool:
                    by_id[key]["selection_changed"] = (lookup[key] <= bound) != (
                        by_id[key]["coarse_prediction"] <= coarse_bound
                    )
        result["grid_scope"] = (
            "Only DOS states, center and width perturbed. No independent convergence or prediction interval."
        )
    if "training_bounds" in artifact:
        from chem_compute_ml.feature_domain import feature_support

        low, high = artifact["training_bounds"]
        result["domain"] = [
            dict(
                sample_id=k,
                outside_features=[
                    f["name"]
                    for f, v, a, b in zip(features, row, low, high, strict=True)
                    if not a <= v <= b
                ],
                seen_id=k in artifact["seen"]["sample_id"],
            )
            for k, row in zip(ids, values, strict=True)
        ]
        feature_support(artifact.get("feature_domain", {}), values, result["domain"])
        result["domain_scope"] = (
            "Training range and joint nearest-neighbor support. Exploratory and unrelated to interval coverage."
        )
    if request.screen:
        result.update(
            evaluate_screen(
                request,
                predictions,
                provenance,
            )
        )
    if request.acquisition:
        variability = square_sums / len(trees) - (sums[: len(ids)] / len(trees)) ** 2
        for row, value in zip(predictions, np.sqrt(np.maximum(variability, 0)), strict=True):
            row["tree_std"] = float(value)
        domain = artifact.get("feature_domain", {})
        low, high = artifact["training_bounds"]
        scale = domain.get("scale", [b - a or 1 for a, b in zip(low, high, strict=True)])
        center = domain.get("center", low)
        result["acquisition"] = propose(
            request,
            predictions,
            result.get("input_links", []),
            result["domain"],
            scale,
            np.asarray(values, dtype=float) - center,
            candidate_context,
        )
    if request.compact:
        result.update(count=len(predictions), prediction_sha256=digest(predictions))
        result.pop("input_links", None)
        if "domain" in result:
            domain = result.pop("domain")
            result["domain_summary"] = dict(
                outside_count=sum(item["status"] == "outside" for item in domain),
                unverified_count=sum(item["status"] == "unverified" for item in domain),
                seen_count=sum(item["seen_id"] for item in domain),
                sha256=digest(domain),
            )
        if request.screen or request.acquisition:
            result.pop("predictions")
    return result
