"""Data-only snapshots for grouped tree regression."""

import platform
from collections.abc import Callable, Iterable
from hashlib import sha256
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING, Literal

from chem_compute_core.runtime_support import JsonDict
from pydantic import Field

from chem_compute_ml.candidate_eligibility import ExactIdentifier, is_identifier
from chem_compute_ml.grouped_regression import (
    Candidate,
    Column,
    _dataset_version,
    _Record,
    group_scope_digest,
    label_provenance,
    training_scope,
)
from chem_compute_ml.matrix_regression import (
    DescriptorMatrix,
    candidate_metadata_matches,
    digest,
    electronic_features,
    electronic_identity,
)
from chem_compute_ml.portable_boosting import (
    FORMATS,
    MAX_MODEL_BYTES,
    booster_version,
    check_booster,
    export_booster,
    replay_booster,
)
from chem_compute_ml.regression_acquisition import Acquisition, propose
from chem_compute_ml.regression_cache import RegressionCache
from chem_compute_ml.regression_screen import Screen, evaluate_screen

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    _Index = NDArray[np.intp]
    _Scores = NDArray[np.float64]
    _TreeColumns = tuple[_Index, _Index, _Index, _Scores, _Scores]

_VIEW_FIELDS = {
    "cache_policy", "compact", "page_offset", "page_size", "expected_pool_sha256",
    "expected_prediction_sha256", "expected_analysis_sha256",
}
_CACHE = RegressionCache()


class _PredictionPoolMismatch(ValueError):
    def __init__(self, actual):
        super().__init__("prediction_pool_digest_mismatch")
        self.actual = actual


class _PredictionView(_Record):
    compact: bool = False
    page_offset: int = Field(default=0, ge=0)
    page_size: int | None = Field(default=None, ge=1, le=1000)
    expected_pool_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    expected_prediction_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    expected_analysis_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    cache_policy: Literal["bypass", "use", "refresh", "discard"] = "bypass"


class IntervalContext(_Record):
    element: str
    species: str
    settings_hash: str
    reference: str


class _PredictionCandidate(Candidate):
    sample_id: ExactIdentifier


class PredictGrouped(_PredictionView):
    acquisition: Acquisition | None = None
    grid_rows: list[dict] | None = Field(default=None, min_length=1)
    dataset: dict | None = None
    datasets: list[dict] | None = None
    feature_matrices: list[DescriptorMatrix] | None = Field(default=None, min_length=1)
    screen: Screen | None = None
    operation: Literal["predict_grouped_v1"]
    artifact: dict
    expected_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    expected_dataset_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    feature_matrix: DescriptorMatrix | None = None
    features: list[Column] | None = None
    candidates: list[_PredictionCandidate] | None = None
    local_sample_ids: list[ExactIdentifier] = Field(default_factory=list, max_length=32)
    interval_policy: Literal["diagnostic", "supported_only", "transfer_supported_only"] = Field(
        default="diagnostic",
        description="transfer_supported_only adds CSV training element and joint material-class coverage checks.",
    )
    interval_contexts: dict[str, IntervalContext] = Field(default_factory=dict)


def versions() -> dict[str, str]:
    import numpy
    import sklearn

    return dict(
        python=platform.python_version(), numpy=numpy.__version__, sklearn=sklearn.__version__
    )


def verify_group_scope(artifact: dict[str, object], *, require: bool) -> None:
    """Check the training projection independently of the outer model digest."""
    version = artifact.get("dataset_version")
    if not isinstance(version, dict) or "group_scope_sha256" not in version:
        if require or "group_identity_complete" in artifact:
            raise ValueError("group_scope_unverified_reexport_from_training")
        return  # Legacy numerical replay only.
    if (
        not isinstance(artifact.get("group_identity_complete"), bool)
        or not {"seen", "leave_out_by", "held_out_categories"} <= artifact.keys()
        or not isinstance(version.get("partitions"), dict)
        or digest(version["partitions"]) != version.get("sha256")
        or group_scope_digest(version["partitions"], artifact) != version["group_scope_sha256"]
    ):
        raise ValueError("group_scope_mismatch")


def _input_digest(
    source: str, values: list[float], task: str | None = None, observation: str | None = None,
) -> str:
    # Preserve the legacy input digest for snapshots without electronic evidence.
    fields: list[object] = [source.lower(), values]
    if observation is not None:
        fields.extend([task, observation])
    return digest(fields)


def export(model, result, batch, spec):
    import numpy as np

    names = [f.name for f in batch.features]
    selected = [names.index(n) for n in result["selected_features"]]
    family = batch.model_family
    values = np.asarray([r.values for r in batch.rows + batch.candidates])[:, selected]
    if family == "random_forest":
        model_fields = dict(
            format="grouped_rf_json_v1", preprocessing="ordered_float32",
            versions=versions(), trees=_forest_nodes(model, selected),
        )
    elif family in ("pysr", "sissopp"):
        import json

        from chem_compute_ml.symbolic_regression import evaluate_formula

        formula = json.loads(json.dumps(model.formula, allow_nan=False))
        if not np.array_equal(
            model.predict(values),
            evaluate_formula(formula, values, model.selected, model.target),
        ):
            raise ValueError("symbolic_reload_drift")
        formula_format = f"grouped_{family}_formula_v1"
        result["reload"] = dict(
            identical_predictions=True, checked_rows=len(values), format=formula_format,
            preprocessing="ordered selected columns in declared units", persisted=False,
        )
        if not batch.export_model:
            return
        model_fields = dict(
            format=formula_format, preprocessing="ordered_numeric",
            versions=versions(), model_family=family, symbolic=model.report,
        )
    else:
        payload = export_booster(model, family)
        reload = check_booster(model, family, payload, values)
        result["reload"] = reload
        if not batch.export_model:
            return
        payload_bytes = payload.encode()
        summary = dict(
            native_format=FORMATS[family], bytes=len(payload_bytes),
            native_sha256=sha256(payload_bytes).hexdigest(),
        )
        result["native_model_summary"] = summary | {"columns": len(selected)}
        model_fields = dict(
            format="grouped_booster_native_v1", preprocessing="ordered_numeric",
            versions=versions() | {family: booster_version(family)},
            model_family=family, native_format=FORMATS[family],
            native_model=payload, native_sha256=summary["native_sha256"],
        )
    attach_artifact(model_fields, result, batch, spec)
    result["export_check"] = [
        dict(sample_id=r.sample_id, prediction=float(v))
        for r, v in zip(batch.rows, model.predict(values[:len(batch.rows)]), strict=True)
    ]


def attach_artifact(model_fields, result, batch, spec):
    """Bind an already checked numeric model without evaluating any withheld row."""
    from chem_compute_ml.feature_domain import fit_feature_domain

    dataset_version = result.get("dataset_version")
    if dataset_version is None:
        dataset_version = _dataset_version(batch)
    artifact = dict(
        **model_fields,
        dataset_version=dataset_version,
        selected_features=result["selected_features"],
        training_bounds=result["training_bounds"],
        feature_domain=fit_feature_domain([r for r in batch.rows if r.split in (None, "train")]),
        features=result["request"]["features"],
        target=result["request"]["target"],
        matrix_spec=spec,
        replay_inputs={
            r.sample_id: _input_digest(r.source_sha256, r.values, r.task_id, r.electronic_observation_sha256)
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
        **training_scope(batch),
        model_driven_expansion=result.get("group_validation", {}).get(
            "model_driven_expansion", "unassessed"
        ),
        request_sha256=result["request_sha256"],
        **({"tuning": result["tuning"]} if result.get("tuning") else {}),
    )
    if spec and "structure_sha256" in artifact["seen"]:
        context = artifact["label_context"]
        method = (artifact.get("label_provenance") or {}).get("method")
        purpose = None
        if context and all(is_identifier(v) for v in context.values()) and (not method or is_identifier(method)):
            purpose = digest([artifact["target"], context, method, spec])
        artifact["electronic_scope"] = dict(
            purpose_sha256=purpose,
            held_structures=sorted({
                r.structure_sha256 for r in batch.rows if r.split in ("test", "calibration")
            }),
            training_observations=sorted({
                r.electronic_observation_sha256 for r in batch.rows if r.split in (None, "train")
            }) if purpose else [],
        )
    verify_group_scope(artifact, require=True)
    if batch.export_bayesian_reference:
        from chem_compute_ml.regression_acquisition import bayesian_reference

        if not artifact["identity_bound"]:
            raise ValueError("bayesian_reference_requires_bound_electronic_matrix")
        artifact["bayesian_reference"] = bayesian_reference(batch, dataset_version)
    if artifact["calibration"].get("status") == "empirical":
        artifact["interval_support"] = {
            split: [
                list(pair) for pair in sorted({
                    (row.element, row.species) for row in batch.rows
                    if row.split == split and row.element and row.species
                })
            ]
            for split in ("train", "calibration")
        }
    if "label_provenance" in artifact:
        artifact["label_observation_sha256"] = sorted({
            digest([row.label_evidence.artifact_sha256, row.label_evidence.observation_id])
            for row in batch.rows
        })
    result.update(artifact=artifact, artifact_sha256=digest(artifact))


def _forest_nodes(model, selected):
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
    return trees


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


def _forest_columns(
    trees: list[list[list[int | float]]], feature_count: int,
) -> Iterable["_TreeColumns"]:
    import numpy as np

    for tree in trees:
        if not isinstance(tree, list) or not tree:
            raise ValueError("invalid_tree")
        pending = {0}
        for i, node in enumerate(tree):
            if not isinstance(node, list) or len(node) != 5 or i not in pending:
                raise ValueError("invalid_node")
            left, right, f, threshold, value = node
            if (
                type(left) is not int or type(right) is not int or type(f) is not int
                or type(threshold) is not float or not isfinite(threshold)
                or type(value) is not float or not isfinite(value)
            ):
                raise ValueError("invalid_node_types")
            if left == right == -1 and f == -2:
                continue
            if (
                not (i < left < right < len(tree) and 0 <= f < feature_count)
                or left in pending or right in pending
            ):
                raise ValueError("invalid_tree_edges")
            pending.update((left, right))
        links = np.asarray([node[:3] for node in tree], dtype=np.intp).T
        data = np.asarray([node[3:] for node in tree], dtype=np.float64).T
        yield links[0], links[1], links[2], data[0], data[1]


def _population_spread(votes: "_Scores") -> "_Scores":
    """Reuse the vote buffer. Keep squares in range and remove common offsets."""
    import numpy as np

    # Scaling by powers of two preserves represented differences. Centering
    # before std also makes identical votes (including 0.1) exactly zero.
    magnitude = np.maximum(votes.max(axis=0), -votes.min(axis=0))
    exponent = np.frexp(magnitude)[1]
    np.ldexp(votes, -exponent, out=votes)
    votes -= votes[0].copy()
    return np.asarray(np.ldexp(votes.std(axis=0, ddof=0), exponent), dtype=np.float64)


def _score_forest(
    trees: object, values: "NDArray[np.float32] | _Scores", spread_rows: int,
) -> "tuple[_Scores, _Scores | None]":
    import numpy as np

    if not isinstance(trees, list) or not 1 <= len(trees) <= 256:
        raise ValueError("invalid_forest_size")
    if not 0 <= spread_rows <= len(values):
        raise ValueError("invalid_tree_spread_rows")
    sums = np.zeros(len(values))
    spread = np.empty(spread_rows) if spread_rows else None
    # Bound the vote buffer to 8 MiB. Without acquisition keep the original
    # streaming path and never retain votes or a second copy of the forest.
    block = (1 << 20) // len(trees) if spread_rows else max(1, len(values))
    columns = _forest_columns(trees, values.shape[1])
    if len(values) > block:
        columns = list(columns)
    for start in range(0, max(1, len(values)), block):
        x = values[start:start + block]
        size = min(len(x), spread_rows - start)
        votes = np.empty((len(trees), size)) if size > 0 else None
        for i, (left, right, features, thresholds, outputs) in enumerate(columns):
            rows = np.arange(len(x))
            positions = np.zeros(len(x), dtype=np.intp)
            while len(rows):
                rows = rows[left[positions[rows]] != -1]
                current = positions[rows]
                positions[rows] = np.where(
                    x[rows, features[current]].astype(float) <= thresholds[current],
                    left[current],
                    right[current],
                )
            predictions = outputs[positions]
            sums[start:start + block] += predictions
            if votes is not None:
                votes[i] = predictions[:size]
        if votes is not None and spread is not None:
            spread[start:start + size] = _population_spread(votes)
    means = sums / len(trees)
    if spread is not None and not np.isfinite(spread).all():
        raise ValueError("nonfinite_tree_spread")
    return means, spread


def _local_forest(
    artifact: JsonDict, rows: list[int], values: list[list[float]], predictions: list[JsonDict],
) -> list[JsonDict]:
    """Reuse explanation's root-to-leaf deltas on already validated portable nodes."""
    from chem_compute_ml.feature_explanation_model import portable_contributions

    attribute: Callable[..., JsonDict] = portable_contributions
    names = [column["name"] for column in artifact["features"]]
    selected = artifact["selected_features"]
    if (
        len(set(names)) != len(names) or not isinstance(selected, list) or not selected
        or len(set(selected)) != len(selected) or not set(selected) <= set(names)
    ):
        raise ValueError("invalid_forest_selected_features")
    allowed = {i for i, name in enumerate(names) if name in selected}
    if any(
        node[0] != -1 and node[2] not in allowed
        for tree in artifact["trees"] for node in tree
    ):
        raise ValueError("forest_split_outside_selected_features")
    result = []
    for i in rows:
        prediction = predictions[i]
        path = attribute(artifact["trees"], values[i], prediction["prediction"])
        path["contributions"] = dict(zip(names, path["contributions"], strict=True))
        result.append(dict(
            **path, sample_id=prediction["sample_id"], method="tree_path",
            feature_values=dict(zip(names, values[i], strict=True)), values_sha256=digest(values[i]),
            baseline_scope="mean training root across fitted trees",
            **({"interval_evidence": prediction["interval_evidence"]} if "interval_evidence" in prediction else {}),
        ))
    return result


def _local_booster(scores, rows, selected, features, ids, predictions):
    import numpy as np

    scores = np.asarray(scores)
    if scores.shape != (len(rows), len(selected) + 1) or not np.isfinite(scores).all():
        raise ValueError("invalid_native_shap_result")
    result = []
    for i, record in zip(rows, scores, strict=True):
        bias = float(record[-1])
        terms = dict.fromkeys((column["name"] for column in features), 0.0)
        for column, value in zip(selected, record[:-1], strict=True):
            terms[features[column]["name"]] = float(value)
        prediction = predictions[i]["prediction"]
        residual = bias + sum(terms.values()) - prediction
        tolerance = 2e-5 * max(1.0, abs(prediction), abs(bias) + sum(map(abs, terms.values())))
        if abs(residual) > tolerance:
            raise ValueError(f"native_shap_additivity_mismatch:{ids[i]}")
        result.append(dict(
            sample_id=ids[i], baseline=bias, contributions=terms, prediction=prediction,
            additivity_residual=residual, additivity_tolerance=tolerance,
            method="native_tree_shap", baseline_scope="native tree training path distribution",
        ))
    return result


def _check_runtime_versions(artifact: dict[str, object]) -> None:
    expected = versions()
    family = artifact.get("model_family")
    if (
        artifact.get("format") == "grouped_booster_native_v1"
        and isinstance(family, str) and family in FORMATS
    ):
        expected[family] = booster_version(family)
    if artifact.get("versions") != expected:
        raise ValueError("dependency_version_mismatch")


def predict(raw, *, cache=None, candidate_csv_sha256=None, csv_records=None, csv_export=False):
    view = _PredictionView.model_validate({k: raw[k] for k in _VIEW_FIELDS if k in raw})
    if view.page_offset and view.page_size is None:
        raise ValueError("prediction_page_offset_requires_page_size")
    bind_pool = (
        view.expected_pool_sha256 is not None or view.expected_prediction_sha256 is not None
        or view.expected_analysis_sha256 is not None or view.page_size is not None
        or view.cache_policy != "bypass"
    )

    def compute():
        request = PredictGrouped.model_validate(raw)
        if digest(request.artifact) != request.expected_sha256:
            raise ValueError("artifact_digest_mismatch")
        return _predict(
            request, bind_pool=bind_pool, candidate_csv_sha256=candidate_csv_sha256,
            csv_records=csv_records,
        )

    if view.cache_policy == "bypass":
        analysis = compute()
        checksum = digest(analysis) if bind_pool else None
        status = None
    else:
        if digest(raw.get("artifact")) != raw.get("expected_sha256"):
            raise ValueError("artifact_digest_mismatch")
        if isinstance(raw.get("artifact"), dict):
            _check_runtime_versions(raw["artifact"])
        cache = _CACHE if cache is None else cache
        key = digest({
            field: value for field, value in raw.items()
            if field not in _VIEW_FIELDS and field != "artifact"
        })
        if candidate_csv_sha256:
            key = digest([key, candidate_csv_sha256])
        try:
            analysis, checksum, status = cache.resolve(key, compute, view.cache_policy)
        except _PredictionPoolMismatch as exc:
            if view.expected_pool_sha256 is not None and view.expected_pool_sha256 != exc.actual:
                raise
            # A simultaneous caller may have supplied a stale cursor for this
            # pool. Its failure must not block a request that can score the pool.
            analysis = compute()
            checksum, status = digest(analysis), "bypassed"
    return _page_prediction(analysis, view, status, checksum, csv_export=csv_export)


def _selection_conflicts(request, joint, metadata, fields):
    # Candidate identity is shared. Reference and settings are per target.
    mismatches, unresolved = {}, {}
    for plan in (joint.selection if joint else None, request.acquisition, request.screen):
        if plan is None or not request.interval_contexts:
            continue
        for row in plan.rows:
            sid = row.sample_id
            context = request.interval_contexts.get(sid)
            if context is None:
                continue
            for field in fields:
                value = getattr(row, field, None)
                if value:
                    if value != getattr(context, field):
                        mismatches.setdefault(sid, {})[field] = value
                    continue
                # No shared evidence to arbitrate conflicting declarations.
                if not joint or field not in ("element", "species") or metadata.get(sid, {}).get(field):
                    continue
                if any(sid in other and getattr(other[sid], field) != getattr(context, field)
                       for other in joint.interval_contexts.values()):
                    unresolved.setdefault(sid, []).append(field)
    return mismatches, unresolved


def _qualify_intervals(
    request, predictions, domains, metadata, provenance, calibration, *, csv_records=None, joint=None,
):
    """Filter numeric bounds to candidates with matching declared evidence."""
    pool = {row["sample_id"] for row in predictions}
    if request.interval_policy == "transfer_supported_only" and not csv_records:
        raise ValueError("transfer_intervals_require_saved_candidate_csv")
    if request.interval_contexts.keys() - pool:
        raise ValueError("interval_context_sample_mismatch")
    if request.interval_policy == "diagnostic":
        if request.interval_contexts:
            raise ValueError("interval_context_requires_supported_only")
        return
    artifact = request.artifact
    support = artifact.get("interval_support", {})
    train = {tuple(pair) for pair in support.get("train", [])}
    calibrated = {tuple(pair) for pair in support.get("calibration", [])}
    by_id = {row["sample_id"]: row for row in domains}
    previous = artifact.get("seen", {})
    seen_sources = set(previous.get("source_sha256", []))
    seen_tasks = set(previous.get("task_id", []))
    replayed = {
        source["id"] for source in provenance
        if source["source_sha256"].lower() in seen_sources or source.get("task_id") in seen_tasks
    }
    fields = ("element", "species", "reference", "settings_hash")
    mismatches, unresolved = _selection_conflicts(request, joint, metadata, fields)
    for prediction in predictions:
        key = prediction["sample_id"]
        domain = by_id.get(key, {})
        context = request.interval_contexts.get(key)
        reasons = []
        recorded = (csv_records or {}).get(key, {})
        if request.interval_policy == "transfer_supported_only":
            reasons.extend(recorded["training_context"]["reasons"])
        conflicts = []
        if recorded and context is not None:
            conflicts = [k for k in fields if recorded.get(k) and getattr(context, k) != recorded[k]]
            if conflicts:
                reasons.append("candidate_csv_context_conflict")
        if not request.interval_contexts and all(is_identifier(recorded.get(k)) for k in fields):
            context = IntervalContext.model_validate({k: recorded[k] for k in fields})
        if key in mismatches:
            reasons.append("selection_context_conflict")
        if key in unresolved:
            conflicts.extend(unresolved[key])
            reasons.append("cross_target_context_conflict")
        if calibration.get("status") != "empirical":
            reasons.append("calibration_unavailable")
        if domain.get("status") != "inside":
            reasons.append("descriptor_support_outside_or_unverified")
        if domain.get("seen_id") or key in replayed:
            reasons.append("replayed_sample")
        if recorded.get("replayed_descriptor_samples"):
            reasons.append("replayed_descriptor_source")
        if domain.get("seen_structure"):
            reasons.append("known_structure")
        if recorded.get("element") and recorded.get("training_element_status") == "unknown":
            reasons.append("candidate_element_support_unverified")
        if context is None:
            reasons.append("missing_candidate_context")
        else:
            declared = context.model_dump()
            # Assess the recorded sample, not a conflicting interval claim.
            # Contradictory input never receives a numeric interval.
            declared.update({k: recorded[k] for k in conflicts if k in recorded})
            if key in mismatches:
                declared.update(mismatches[key])
                conflicts = [k for k in fields if k in mismatches[key] or k in conflicts]
            if not candidate_metadata_matches(declared, metadata.get(key, {})):
                raise ValueError(f"interval_candidate_metadata_mismatch:{key}")
            reference = {k: declared[k] for k in ("reference", "settings_hash")}
            if (
                reference != artifact.get("label_context")
                or any(value.lower() in {"unknown", "none", "?", "n/a"} for value in reference.values())
            ):
                reasons.append("label_reference_or_settings_unmatched")
            pair = (declared["element"], declared["species"])
            if pair not in train:
                reasons.append("element_species_absent_from_train")
            if pair not in calibrated:
                reasons.append("element_species_absent_from_calibration")
        if reasons:
            prediction.pop("lower", None)
            prediction.pop("upper", None)
        prediction["interval_evidence"] = {
            "status": "withheld" if reasons else "empirical_radius",
            "reasons": reasons,
            **({"conflicting_fields": conflicts} if conflicts else {}),
        }


def _predict(request, *, bind_pool, prepared_matrix=None, candidate_csv_sha256=None, csv_records=None, joint=None):
    import numpy as np

    artifact = request.artifact
    if (
        request.expected_dataset_sha256 is not None
        and artifact.get("dataset_version", {}).get("sha256") != request.expected_dataset_sha256
    ):
        raise ValueError("prediction_dataset_version_mismatch")
    forest = artifact.get("format") == "grouped_rf_json_v1"
    family = artifact.get("model_family")
    symbolic = family in ("pysr", "sissopp") and artifact.get("format") == f"grouped_{family}_formula_v1"
    if forest:
        if artifact.get("preprocessing") != "ordered_float32":
            raise ValueError("unknown_forest_format")
    elif symbolic and artifact.get("preprocessing") == "ordered_numeric":
        if request.local_sample_ids:
            raise ValueError("symbolic_replay_has_explicit_formula")
    elif (
        artifact.get("format") == "grouped_booster_native_v1"
        and artifact.get("preprocessing") == "ordered_numeric"
        and isinstance(family, str)
        and family in FORMATS
        and artifact.get("native_format") == FORMATS[family]
    ):
        payload = artifact.get("native_model")
        if not isinstance(payload, str) or not payload or len(payload) > MAX_MODEL_BYTES:
            raise ValueError("invalid_native_model_payload")
        if sha256(payload.encode()).hexdigest() != artifact.get("native_sha256"):
            raise ValueError("native_model_digest_mismatch")
    else:
        raise ValueError("unknown_forest_format")
    _check_runtime_versions(artifact)
    verify_group_scope(
        artifact, require=bool(request.acquisition or request.screen or (forest and request.local_sample_ids)),
    )
    provenance: list[JsonDict] = []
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
            features, spec, vectors = (
                prepared_matrix if prepared_matrix is not None else electronic_features(matrix, data)
            )
            if artifact["features"] != features or artifact["matrix_spec"] != spec:
                raise ValueError("preprocessing_mismatch")
            ids.extend(matrix.samples)
            values.extend(vectors)
            if data is None:
                provenance.extend(
                    {k: v for k, v in src.items() if k not in ("structure_sha256", "electronic_observation_sha256")}
                    for src in matrix.provenance
                )
            else:
                for src, vector in zip(matrix.provenance, vectors, strict=True):
                    provenance.append(dict(src, **electronic_identity(data, src, vector)))
                candidate_context.update(data["sample_metadata"])
        bindings = artifact.get("replay_inputs", {})
        for src, vector in zip(provenance, values, strict=True):
            key = src["id"]
            if key in bindings and bindings[key] != _input_digest(
                src["source_sha256"], list(map(float, vector)), src.get("task_id"),
                src.get("electronic_observation_sha256") if artifact.get("electronic_scope") else None,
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
    for name, plan in (("acquisition", request.acquisition), ("screen", request.screen)):
        if plan is not None and (
            len(plan.rows) != len(ids) or {row.sample_id for row in plan.rows} != set(ids)
        ):
            raise ValueError(f"{name}_candidate_set_mismatch")
    dtype = np.float32 if forest else np.float64
    x = np.asarray(values, dtype=dtype)
    if (
        x.shape != (len(ids), len(features))
        or not np.isfinite(x).all()
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid_candidate_matrix")
    pool_sha = (
        digest([request.expected_sha256, ids, values, provenance, candidate_context, request.grid_rows])
        if bind_pool else None
    )
    if candidate_csv_sha256 and bind_pool:
        # The expanded numeric vectors omit parent, source and task identities.
        # Bind all CSV rows, including those outside the requested page.
        pool_sha = digest([pool_sha, candidate_csv_sha256])
    if request.expected_pool_sha256 is not None and request.expected_pool_sha256 != pool_sha:
        raise _PredictionPoolMismatch(pool_sha)
    if request.grid_rows:
        if not provenance:
            raise ValueError("grid_requires_matrix")
        coarse = np.array(_coarse_values(matrices, values, request.grid_rows), dtype=dtype)
        if not np.isfinite(coarse).all():
            raise ValueError("invalid_coarse_values")
        x = np.concatenate([x, coarse])
    local_rows = []
    if request.local_sample_ids:
        index = {key: i for i, key in enumerate(ids)}
        requested = request.local_sample_ids
        if len(set(requested)) != len(requested) or not set(requested) <= index.keys():
            raise ValueError("invalid_local_prediction_sample_ids")
        local_rows = [index[key] for key in requested]
    spread = None
    if forest:
        means, spread = _score_forest(artifact["trees"], x, len(ids) if request.acquisition else 0)
    else:
        columns = {feature["name"]: i for i, feature in enumerate(features)}
        selected = artifact.get("selected_features", [])
        if (
            not isinstance(selected, list) or not selected
            or any(not isinstance(name, str) or name not in columns for name in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("invalid_native_selected_features")
        selected = [columns[name] for name in selected]
        x = x[:, selected]
        if symbolic:
            from chem_compute_ml.symbolic_regression import (
                check_displayed_formula,
                evaluate_formula,
            )

            report = artifact["symbolic"]
            check_displayed_formula(family, report, artifact["selected_features"], artifact["target"]["unit"])
            means = evaluate_formula(
                report["formula"], x, [Column.model_validate(features[i]) for i in selected],
                Column.model_validate(artifact["target"]),
            )
        else:
            means, contributions = replay_booster(family, artifact["native_model"], x, local_rows)
            means = np.asarray(means)
    if means.shape != (len(x),) or not np.isfinite(means).all():
        raise ValueError("nonfinite_prediction")
    predictions = [
        dict(sample_id=k, prediction=float(v))
        for k, v in zip(ids, means[:len(ids)], strict=True)
    ]
    calibration = artifact.get("calibration", {})
    if calibration.get("status") == "empirical":
        radius = calibration["radius"]
        if type(radius) not in (int, float) or radius < 0 or not isfinite(radius):
            raise ValueError("invalid_calibration_radius")
        for prediction in predictions:
            prediction.update(
                lower=prediction["prediction"] - radius, upper=prediction["prediction"] + radius
            )
    result = dict(
        target=Column.model_validate(artifact["target"]).model_dump(),
        artifact_sha256=request.expected_sha256,
        origin_authenticated=False,
        model_driven_expansion=artifact.get("model_driven_expansion", "unassessed"),
        group_scope_status=(
            "matched" if "group_identity_complete" in artifact else "legacy_unverified"
        ),
        predictions=predictions,
        calibration=calibration,
        independent_validation=False,
        _pool_sha256=pool_sha,
    )
    if calibration.get("status") == "empirical":
        result["interval_scope"] = (
            "Fixed group-residual radius. Coverage on these candidates is unverified; "
            "use training feature support and independent reference evidence before screening."
        )
    if "label_provenance" in artifact:
        result["training_label_provenance"] = artifact["label_provenance"]
    if symbolic:
        result["model_family"] = family
        result["symbolic"] = artifact["symbolic"]
    elif not forest:
        result["model_family"] = family
        result["native_format"] = artifact["native_format"]
        result["native_sha256"] = artifact["native_sha256"]
    if provenance:
        result["input_links"] = [
            dict(
                sample_id=s["id"],
                task_id=s.get("task_id"),
                source_sha256=s["source_sha256"],
                values_sha256=digest(v),
                **{k: s[k] for k in ("structure_sha256", "electronic_observation_sha256") if k in s},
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
            for p, v in zip(predictions, means[len(ids):], strict=True)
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
        known_ids = set(artifact["seen"]["sample_id"])
        result["domain"] = [
            dict(
                sample_id=k,
                outside_features=[
                    f["name"]
                    for f, v, a, b in zip(features, row, low, high, strict=True)
                    if not a <= v <= b
                ],
                seen_id=k in known_ids,
            )
            for k, row in zip(ids, values, strict=True)
        ]
        if provenance and candidate_context:
            known = set(artifact["seen"].get("structure_sha256", []))
            for row, src in zip(result["domain"], provenance, strict=True):
                row["seen_structure"] = src["structure_sha256"] in known if known else None
        if csv_records:
            for row in result["domain"]:
                recorded = csv_records[row["sample_id"]]
                if recorded.get("structure_partitions"):
                    row["seen_structure"] = True
                if "training_element_status" in recorded:
                    row["training_element_status"] = recorded["training_element_status"]
        feature_support(artifact.get("feature_domain", {}), values, result["domain"])
        result["domain_scope"] = (
            "Training range and joint nearest-neighbor support. Exploratory and unrelated to interval coverage."
        )
    _qualify_intervals(
        request, predictions, result.get("domain", []), candidate_context, provenance, calibration,
        csv_records=csv_records, joint=joint,
    )
    if local_rows:
        if forest:
            attribution = _local_forest(artifact, local_rows, values, predictions)
            version = artifact["dataset_version"]
            result["local_model_context"] = dict(
                training_request_sha256=artifact["request_sha256"], dataset_sha256=version["sha256"],
                partitions=version["partitions"], features=features, selected_features=artifact["selected_features"],
                label_context=artifact["label_context"], leave_out_by=artifact["leave_out_by"],
                held_out_categories=artifact["held_out_categories"],
                scope="Prediction path deltas in target units. Not SHAP, causal effects or validation.",
            )
        else:
            attribution = _local_booster(
                contributions, local_rows, selected, features, ids, predictions
            )
        domains = {row["sample_id"]: row for row in result.get("domain", [])}
        for item in attribution:
            key = item["sample_id"]
            item["domain"] = domains.get(key, {"status": "unverified"})
            axis = artifact.get("leave_out_by")
            if forest and axis:
                csv_category = (csv_records or {}).get(key, {}).get(axis)
                labels = {candidate_context.get(key, {}).get(axis),
                          csv_category or getattr(request.interval_contexts.get(key), axis, None)}
                for plan in (request.acquisition, request.screen):
                    if plan:
                        labels.update(getattr(row, axis, None) for row in plan.rows if row.sample_id == key)
                labels.discard(None)
                if len(labels) > 1:
                    raise ValueError("conflicting_local_candidate_category:" + key)
                protected = labels.intersection(artifact["held_out_categories"])
                if protected:
                    item["held_out_category"] = protected.pop()
        result["local_attribution"] = attribution
    if request.screen:
        result.update(
            evaluate_screen(
                request,
                predictions,
                provenance,
                candidate_context,
            )
        )
    if request.acquisition:
        if spread is not None:
            for row, value in zip(predictions, spread, strict=True):
                row["tree_std"] = float(value)
        domain = artifact.get("feature_domain", {})
        low, high = artifact["training_bounds"]
        scale = domain.get("scale", [b - a or 1 for a, b in zip(low, high, strict=True)])
        center = domain.get("center", low)
        # Attach only requested decisions, outside the hash-bound charge/feedback plan.
        decisions = {
            item["sample_id"]: item.setdefault("acquisition_decision", {})
            for item in result.get("local_attribution", [])
        }
        result["acquisition"] = propose(
            request,
            predictions,
            result.get("input_links", []),
            result["domain"],
            scale,
            center,
            np.asarray(values, dtype=float),
            candidate_context, decisions=decisions,
        )
    if bind_pool:
        result["_prediction_sha256"] = digest(predictions)
    return result


def compact_prediction(result: JsonDict, prediction_sha: str, *, csv_export: bool = False) -> None:
    """Project the complete scored pool only after consumers finish verifying source links."""
    result.update(count=len(result["predictions"]), prediction_sha256=prediction_sha)
    result.pop("input_links", None)
    if "domain" in result:
        domain = result["domain"] if csv_export else result.pop("domain")
        result["domain_summary"] = dict(
            outside_count=sum(item["status"] == "outside" for item in domain),
            unverified_count=sum(item["status"] == "unverified" for item in domain),
            seen_count=sum(item["seen_id"] for item in domain),
            sha256=digest(domain),
        )


def _page_prediction(analysis, request, status, checksum, *, csv_export=False):
    result = analysis.copy()
    predictions = result["predictions"]
    count = len(predictions)
    pool_sha = result.pop("_pool_sha256")
    prediction_sha = result.pop("_prediction_sha256", None)
    if request.expected_pool_sha256 is not None and request.expected_pool_sha256 != pool_sha:
        raise ValueError("prediction_pool_digest_mismatch")
    if request.expected_prediction_sha256 is not None and request.expected_prediction_sha256 != prediction_sha:
        raise ValueError("prediction_records_digest_mismatch")
    if request.expected_analysis_sha256 is not None and request.expected_analysis_sha256 != checksum:
        raise ValueError("prediction_analysis_digest_mismatch")
    if request.page_size is not None and request.page_offset >= count:
        raise ValueError("prediction_page_offset_out_of_range")
    if status is not None:
        result["cache_status"] = status
    if request.compact:
        compact_prediction(result, prediction_sha or digest(predictions), csv_export=csv_export)
        if ("screens" in result or "acquisition" in result) and request.page_size is None:
            result.pop("predictions")
    if request.page_size is not None:
        start, stop = request.page_offset, min(count, request.page_offset + request.page_size)
        result["page"] = dict(
            offset=start, next_offset=stop if stop < count else None, count=count,
            pool_sha256=pool_sha,
            prediction_sha256=prediction_sha or digest(predictions),
            analysis_sha256=checksum,
        )
        for key in ("predictions", "input_links", "domain", "grid_sensitivity"):
            if key in result:
                result[key] = result[key][start:stop]
    return result
