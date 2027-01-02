"""Small, incomplete response panels on one predeclared subject partition."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from math import isclose, sqrt
from statistics import fmean, median
from sys import float_info
from typing import Annotated, Any, Literal, Protocol

from chem_compute_core.runtime_support import JsonDict
from pydantic import Field

from chem_compute_ml.acquisition_continuation import AcquisitionBalance
from chem_compute_ml.candidate_eligibility import ExactIdentifier, GroupKey
from chem_compute_ml.grouped_csv import (
    AdsorptionCsv,
    ContrastCsv,
    CsvReference,
    TableInput,
    _joined_rows,
    _parse,
)
from chem_compute_ml.grouped_regression import (
    Column,
    LabelEvidence,
    _metrics,
    _Record,
    group_scope_digest,
    grouped_regression,
    missing_group_label,
    training_element_states,
)
from chem_compute_ml.matrix_regression import (
    DescriptorMatrix,
    candidate_metadata_matches,
    digest,
    electronic_features,
    electronic_identity,
)
from chem_compute_ml.multiobjective_regression import blind_front
from chem_compute_ml.regression_acquisition import _pareto_ranks
from chem_compute_ml.split_calibration import components


class ReactionContext(_Record):
    """Declared common surface and chemical state, not inferred from a descriptor or a name."""

    facet: ExactIdentifier
    site: ExactIdentifier
    conditions: ExactIdentifier
    stoichiometric_basis: ExactIdentifier


class SparseSubject(_Record):
    sample_id: ExactIdentifier
    material_id: GroupKey
    parent_id: GroupKey
    rotation_group: GroupKey
    task_id: GroupKey
    source_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    split: Literal["train", "calibration", "test"]
    element: str | None = None
    species: str | None = None
    values: list[float] | None = Field(default=None, min_length=1, max_length=128)
    reaction_context: ReactionContext | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="If supplied, require this same declared surface and basis on every layer, including returns.",
    )


class _ElectronicSubject(SparseSubject):
    """Internal only: never trust geometry hashes supplied on individual subjects."""

    structure_sha256: str
    electronic_observation_sha256: str


class EnergyContrast(_Record):
    left: ExactIdentifier
    right: ExactIdentifier
    degeneracy_ev: float = Field(ge=0)
    include_ridge_equations: bool = False


class ContrastTable(_Record):
    operation: Literal["sparse_multiobjective_v1"]
    contrast_csv: ContrastCsv
    energy_contrast: EnergyContrast
    features: list[Column] = Field(min_length=1, max_length=128)
    seed: int = Field(ge=0, le=4294967295)
    trees: int = Field(default=16, ge=2, le=64)


def _contrast_gaps(rows: list[JsonDict], keys: list[str]) -> list[JsonDict]:
    return [
        dict(csv_record_number=i, sample_id=r["sample_id"], material_id=r["material_id"], split=r["split"],
             reaction_context={k: r[k] for k in ReactionContext.model_fields}, label_columns=r["labels"],
             missing_layers=[k for k in keys if k not in r["labels"]])
        for i, r in enumerate(rows, 2) if len(r["labels"]) < len(keys)
    ]


class SparseCompletion(_Record):
    """Review missing measurements only, not model-driven acquisition or execution."""

    budget: AcquisitionBalance
    max_parents: int = Field(ge=1, le=128)
    layer_costs: dict[ExactIdentifier, Annotated[int, Field(ge=1)]]


class SparseAdsorptionTable(_Record):
    operation: Literal["sparse_multiobjective_v1"]
    adsorption_csv: AdsorptionCsv
    completion: SparseCompletion | None = None
    objectives: dict[ExactIdentifier, Literal["minimize", "maximize"]] = Field(min_length=1, max_length=8)
    features: list[Column] = Field(min_length=1, max_length=128)
    seed: int = Field(ge=0, le=4294967295)
    trees: int = Field(default=16, ge=2, le=64)


def _surface_observations(
    rows: list[JsonDict], layers: dict[str, JsonDict], table: AdsorptionCsv | ContrastCsv,
) -> None:
    materials: dict[str, str] = {}
    for row in rows:
        sid = row["sample_id"]
        element = row["element"]
        if missing_group_label(element) or materials.setdefault(element.casefold(), row["material_id"]) != row["material_id"]:
            prefix = "contrast_csv" if isinstance(table, ContrastCsv) else "adsorption_csv"
            raise ValueError(prefix + "_requires_one_material_id_per_element:" + sid)
        context = {k: row.pop(k) for k in ReactionContext.model_fields}
        row["reaction_context"] = context
        for key, value in row.pop("labels").items():
            layers[key]["observations"].append(dict(
                sample_id=sid, label=value, reaction_context=context,
                label_evidence=dict(kind=table.kind, method=table.method, unit="eV",
                                    artifact_sha256=table.expected_file_sha256, observation_id=digest([sid, key])),
            ))


def expand_adsorption_csv(request: SparseAdsorptionTable, content: TableInput) -> tuple[JsonDict, JsonDict]:
    """Keep distinct species as separate responses, never a shared-reference contrast."""
    table = request.adsorption_csv
    if table.references.keys() != request.objectives.keys():
        raise ValueError("adsorption_csv_requires_reference_per_objective")
    targets = {key.casefold() for key in request.objectives}
    if any(name.casefold() in targets for src in table.descriptor_tables for name in src.columns.values()):
        raise ValueError("adsorption_csv_target_in_descriptor_table")
    columns = [Column(name=k, unit="eV", source=table.method) for k in request.objectives]
    rows, audit = _joined_rows(request.features, table, content, columns)
    layers = {
        c.name: dict(key=c.name, target=c.model_dump(), observations=[], reference=table.references[c.name],
                     settings_hash=table.settings_hash, fidelity=table.fidelity)
        for c in columns
    }
    audit.update(record_sample_ids=[r["sample_id"] for r in rows], missing_targets=_contrast_gaps(rows, list(layers)),
                 label_kind=table.kind)
    if request.completion:
        audit["completion_basis"] = dict(
            csv_sha256=table.expected_file_sha256, references=table.references, method=table.method,
            settings_hash=table.settings_hash, fidelity=table.fidelity, kind=table.kind, unit="eV",
            **request.completion.model_dump(),
        )
    _surface_observations(rows, layers, table)
    return dict(request.model_dump(exclude={"adsorption_csv"}), subjects=rows, layers=list(layers.values())), audit


def expand_contrast_csv(
    request: ContrastTable, content: bytes, previous: JsonDict | None = None,
) -> tuple[JsonDict, JsonDict]:
    """A wide CSV is declared evidence, not verification of the underlying calculations."""
    table, pair = request.contrast_csv, request.energy_contrast
    columns = [Column(name=k, unit="eV", source=table.method) for k in (pair.left, pair.right)]
    rows, audit = _parse(request.features, table, content, columns)
    layers = {
        c.name: dict(key=c.name, target=c.model_dump(), observations=[],
                     **table.model_dump(include={"settings_hash", "reference", "fidelity", "energy_kind"}))
        for c in columns
    }
    # A file hash changes with row order or an appended descriptor. Bind every
    # subject (including gaps), target and shared input independently of those changes.
    ordered = sorted(rows, key=lambda r: r["sample_id"])
    audit["contrast_cohort_sha256"] = digest([
        table.model_dump(exclude={"csv_path", "expected_file_sha256"}), pair.left, pair.right, pair.degeneracy_ev,
        [{k: v for k, v in r.items() if k != "values"} for r in ordered],
    ])
    audit["descriptor_sha256"] = {
        feature.name: digest([feature.model_dump(), [r["values"][i] for r in ordered]])
        for i, feature in enumerate(request.features)
    }
    audit.update(missing_branches=_contrast_gaps(rows, list(layers)), label_kind=table.kind)
    _surface_observations(rows, layers, table)
    audit.update(column_keys=[pair.left, pair.right], record_sample_ids=[r["sample_id"] for r in rows])
    expanded = dict(request.model_dump(exclude={"contrast_csv"}), subjects=rows, layers=list(layers.values()))
    if previous is not None:
        _restore_contrast_csv(expanded, audit, previous)
    return expanded, audit


class SparseObservation(_Record):
    sample_id: ExactIdentifier
    label: float
    label_evidence: LabelEvidence
    # A pinned electronic observation survives row reorder/append even though its study CSV changes.
    observation_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda v: v is None)
    completion_key: str | None = Field(default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda v: v is None)
    reaction_context: ReactionContext | None = Field(default=None, exclude_if=lambda value: value is None)


class SparseLayer(_Record):
    key: GroupKey
    target: Column
    fidelity: str
    settings_hash: str
    reference: str
    observations: list[SparseObservation] = Field(max_length=128)
    paired_baseline: ExactIdentifier | None = None
    energy_kind: Literal[
        "reaction_energy", "reaction_free_energy", "activation_energy", "activation_free_energy",
    ] | None = Field(default=None, exclude_if=lambda value: value is None)
    max_group_mae: float | None = Field(default=None, ge=0)
    coverage: float | None = Field(default=None, gt=0, lt=1)


class SparseMultiobjective(_Record):
    operation: Literal["sparse_multiobjective_v1"]
    completion: SparseCompletion | None = None
    subjects: list[SparseSubject] = Field(min_length=1, max_length=128)
    features: list[Column] | None = Field(default=None, min_length=1, max_length=128)
    feature_matrix: DescriptorMatrix | None = None
    dataset: JsonDict | None = Field(default=None, exclude_if=lambda value: value is None)
    layers: list[SparseLayer] = Field(min_length=1, max_length=8)
    objectives: dict[ExactIdentifier, Literal["minimize", "maximize"]] = Field(default_factory=dict, min_length=1)
    energy_contrast: EnergyContrast | None = None
    seed: int = Field(ge=0, le=4294967295)
    trees: int = Field(default=16, ge=2, le=64)
    export_model: bool = False


def _partition(subjects: list[SparseSubject]) -> dict[str, str]:
    for column in ("sample_id", "task_id", "source_sha256"):
        if len({getattr(s, column) for s in subjects}) != len(subjects):
            raise ValueError("duplicate_subject_" + column)
    for s in subjects:
        if any(missing_group_label(v) for v in (
            s.sample_id, s.task_id, s.parent_id, s.material_id, s.rotation_group
        )):
            raise ValueError("incomplete_subject_identity:" + s.sample_id)
    first: dict[int, str] = {}
    return {
        s.sample_id: first.setdefault(group, s.sample_id)
        for s, group in zip(subjects, components(subjects), strict=True)
    }


def _descriptors(
    panel: SparseMultiobjective, subjects: list[SparseSubject],
) -> tuple[list[JsonDict], dict[str, list[float]], JsonDict | None, list[SparseSubject]]:
    import numpy as np

    matrix = panel.feature_matrix
    if matrix is None:
        if panel.dataset is not None:
            raise ValueError("sparse_dataset_requires_matrix")
        if not panel.features or any(
            s.values is None or len(s.values) != len(panel.features) for s in subjects
        ):
            raise ValueError("sparse_feature_width_or_missing")
        features = [c.model_dump() for c in panel.features]
        vectors = {s.sample_id: s.values for s in subjects if s.values is not None}
        spec = None
    else:
        if panel.features or any(s.values is not None for s in subjects):
            raise ValueError("sparse_choose_one_feature_source")
        convert: Callable[
            [DescriptorMatrix, JsonDict | None], tuple[list[JsonDict], JsonDict, list[list[float | None]]]
        ] = electronic_features
        features, spec, values = convert(matrix, panel.dataset)
        if not spec.get("compatibility_policy") or set(matrix.samples) != {s.sample_id for s in subjects}:
            raise ValueError("sparse_matrix_identity_required")
        provenance = {row["id"]: row for row in matrix.provenance}
        for s in subjects:
            source = provenance[s.sample_id]
            if source["source_sha256"].lower() != s.source_sha256 or source.get("task_id") != s.task_id:
                raise ValueError("sparse_matrix_source_mismatch:" + s.sample_id)
        vectors = {
            k: [float(x) for x in row if x is not None]
            for k, row in zip(matrix.samples, values, strict=True)
        }
        if any(len(v) != len(features) for v in vectors.values()):
            raise ValueError("missing_sparse_descriptor")
        if panel.dataset is not None:
            bound: list[SparseSubject] = []
            matches: Callable[[JsonDict, JsonDict], bool] = candidate_metadata_matches
            for subject in subjects:
                sid = subject.sample_id
                meta = panel.dataset["sample_metadata"][sid]
                if meta.get("parent_id", subject.parent_id) != subject.parent_id or not matches(subject.model_dump(), meta):
                    raise ValueError("sparse_dataset_metadata_mismatch:" + sid)
                identity = electronic_identity(panel.dataset, provenance[sid], vectors[sid])
                bound.append(_ElectronicSubject.model_validate(dict(subject.model_dump(), **identity)))
            subjects = bound
    names = {c["name"].casefold() for c in features}
    reserved = set(SparseSubject.model_fields) | {"label", "target", "group", "fold"}
    reserved.update(layer.target.name.casefold() for layer in panel.layers)
    reserved.update(layer.key.casefold() for layer in panel.layers)
    if len(names) != len(features) or names & reserved:
        raise ValueError("sparse_identity_or_target_in_features")
    limit = float(np.finfo(np.float32).max)
    if any(abs(v) > limit for row in vectors.values() for v in row):
        raise ValueError("sparse_descriptor_exceeds_forest_range")
    return features, vectors, spec, subjects


def _check_observation_pins(rows: list[SparseObservation]) -> None:
    # An individual observation pin survives re-export under a different CSV
    # hash. It cannot become another sample by renaming the surface or group.
    pins = [r.observation_sha256 for r in rows if r.observation_sha256]
    if len(set(pins)) != len(pins):
        raise ValueError("sparse_reused_observation_pin")


def _observations(
    panel: SparseMultiobjective, groups: dict[str, str],
) -> dict[str, dict[str, SparseObservation]]:
    layers = {layer.key: layer for layer in panel.layers}
    pairs = {(v.target.name.casefold(), v.fidelity.casefold()) for v in layers.values()}
    if len(pairs) != len(panel.layers) or len({k.casefold() for k in layers}) != len(layers):
        raise ValueError("duplicate_layer_or_target_fidelity")
    contrast = panel.energy_contrast
    if contrast is not None:
        if contrast.left == contrast.right or not {contrast.left, contrast.right} <= layers.keys():
            raise ValueError("sparse_contrast_requires_two_distinct_layers")
    elif not panel.objectives:
        raise ValueError("sparse_objectives_or_energy_contrast_required")
    if not panel.objectives.keys() <= layers.keys():
        raise ValueError("sparse_unknown_objective")
    labels: dict[str, dict[str, SparseObservation]] = {}
    contexts = {s.sample_id: s.reaction_context for s in panel.subjects if s.reaction_context}
    owners: dict[tuple[str, str], str] = {}
    seen = set()
    for key, layer in layers.items():
        if any(missing_group_label(value) for value in (
            layer.key, layer.fidelity, layer.settings_hash, layer.reference,
            layer.target.name, layer.target.unit, layer.target.source,
        )):
            raise ValueError("sparse_missing_layer_context:" + key)
        if layer.paired_baseline is not None:
            low = layers.get(layer.paired_baseline)
            if (
                not low or low.key == key or low.target.name != layer.target.name
                or low.target.unit != layer.target.unit or low.reference != layer.reference
            ):
                raise ValueError("incompatible_paired_baseline:" + key)
        _check_observation_pins(layer.observations)
        rows = {r.sample_id: r for r in layer.observations}
        if len(rows) != len(layer.observations) or not rows.keys() <= groups.keys():
            raise ValueError("sparse_duplicate_or_unknown_sample:" + key)
        methods = set()
        # Forest leaves and RMSE accumulate squared deviations in double precision.
        bound = sqrt(float_info.max / (4 * max(1, len(rows))))
        for sid, row in rows.items():
            if sid in contexts and row.reaction_context != contexts[sid]:
                raise ValueError(f"sparse_subject_reaction_context_mismatch:{sid}:{key}")
            if abs(row.label) > bound:
                raise ValueError("sparse_label_exceeds_metric_range:" + key)
            evidence = row.label_evidence
            if missing_group_label(evidence.observation_id) or missing_group_label(evidence.method):
                raise ValueError("sparse_missing_observation_identity:" + sid)
            token = (evidence.artifact_sha256, evidence.observation_id)
            identity = (layer.target.name.casefold(), token)
            if owners.setdefault(token, sid) != sid or identity in seen:
                raise ValueError("sparse_reused_observation:" + sid)
            seen.add(identity)
            methods.add((evidence.kind, evidence.method))
            if evidence.unit != layer.target.unit or len(methods) > 1:
                raise ValueError("sparse_inconsistent_label_method_or_unit:" + key)
        labels[key] = rows
    return labels


def _errors(records: list[JsonDict], layer: SparseLayer | None) -> JsonDict:
    """Weight each subject family equally. Pair only matching measured rows."""
    grouped = defaultdict(list)
    for r in records:
        grouped[r["group"]].append(r)
    errors = {}
    for group, rows in sorted(grouped.items()):
        errors[group] = dict(
            **_metrics(rows),
            median_mae=fmean(abs(r["baseline_prediction"] - r["label"]) for r in rows),
            ridge_mae=fmean(abs(r["ridge_prediction"] - r["label"]) for r in rows),
            forest_ridge_gap=fmean(abs(r["prediction"] - r["ridge_prediction"]) for r in rows),
        )
    if not records:
        return {"count": 0, "groups": {}, "reason": "no_observations"}
    result: JsonDict = dict(
        **_metrics(records), groups=errors,
        macro_mae=fmean(g["mae"] for g in errors.values()),
        macro_median_mae=fmean(g["median_mae"] for g in errors.values()),
        macro_ridge_mae=fmean(g["ridge_mae"] for g in errors.values()),
        outside_count=sum(bool(r["outside_features"]) for r in records),
    )
    if layer and layer.max_group_mae is not None:
        agreeing = [k for k, g in errors.items() if g["forest_ridge_gap"] <= layer.max_group_mae]
        result["agreement"] = dict(
            tolerance=layer.max_group_mae, groups=agreeing,
            both_above_tolerance=[
                k for k in agreeing
                if min(errors[k]["mae"], errors[k]["ridge_mae"]) > layer.max_group_mae
            ],
        )
    if layer and layer.paired_baseline:
        pairs = [r for r in records if "paired_label" in r]
        matched = defaultdict(list)
        for row in pairs:
            matched[row["group"]].append(row)

        def macro_error(field: str) -> float | None:
            if not matched:
                return None
            return fmean(
                fmean(abs(r[field] - r["label"]) for r in rows) for rows in matched.values()
            )

        result["paired"] = dict(
            count=len(pairs), group_count=len(matched),
            sample_ids=[r["sample_id"] for r in pairs],
            baseline_mae=fmean(abs(r["paired_label"] - r["label"]) for r in pairs) if pairs else None,
            model_mae=_metrics(pairs).get("mae"),
            macro_baseline_mae=macro_error("paired_label"), macro_model_mae=macro_error("prediction"),
        )
    return result


def _assess(layer: SparseLayer, oof: JsonDict, test: JsonDict) -> list[str]:
    reasons = []
    if oof["macro_mae"] >= min(oof["macro_median_mae"], oof["macro_ridge_mae"]):
        reasons.append("no_grouped_gain_over_simple_baselines")
    if layer.max_group_mae is None:
        reasons.append("missing_group_error_tolerance")
    if len(test["groups"]) < 2:
        reasons.append("insufficient_independent_test_groups")
    if test["count"]:
        if test["outside_count"]:
            reasons.append("test_outside_training_range")
        if test["macro_mae"] >= min(test["macro_median_mae"], test["macro_ridge_mae"]):
            reasons.append("no_test_gain_over_simple_baselines")
        if layer.paired_baseline:
            pair = test["paired"]
            if pair["count"] != test["count"]:
                reasons.append("incomplete_test_pairs")
            elif pair["macro_model_mae"] >= pair["macro_baseline_mae"]:
                reasons.append("no_gain_over_paired_baseline")
    if layer.max_group_mae is not None and any(
        row["mae"] > layer.max_group_mae for part in (oof, test) for row in part["groups"].values()
    ):
        reasons.append("group_error_above_tolerance")
    return reasons


class _PanelFit(Protocol):
    def __call__(
        self, raw: JsonDict, *, matrix_spec: JsonDict | None, shared_groups: dict[str, int],
        include_test_predictions: bool,
    ) -> JsonDict: ...


def _ridge_design(scaler: Any, training: Any) -> JsonDict:
    """Diagnose the fitted design, without intercept or artificial Ridge penalty rows."""
    import numpy as np

    z = scaler.transform(training)
    z -= z.mean(axis=0)  # Ridge fits an intercept after scaling.
    rows, columns = z.shape
    result = dict(rows=rows, columns=columns)
    try:
        singular = np.linalg.svd(z, compute_uv=False)
    except np.linalg.LinAlgError:
        return dict(result, status="rank_unavailable")
    if not np.isfinite(singular).all():
        return dict(result, status="rank_unavailable")
    tolerance = float(singular[0] * max(z.shape) * np.finfo(z.dtype).eps)
    rank = int(np.count_nonzero(singular > tolerance))
    return dict(
        result, status="rank_deficient" if rank < columns else "full_column_rank",
        rank=rank, tolerance=tolerance, singular_values=singular.tolist(),
        condition_number=float(singular[0] / singular[-1]) if rank == columns else None,
    )


def _ridge_equation(model: Any, training: Any, inputs: Any, predicted: Any) -> JsonDict:
    """Recover native slopes and intercept from this fold's already fitted pipeline."""
    import numpy as np

    scaler, ridge = model.steps[0][1], model.steps[1][1]
    design = _ridge_design(scaler, training)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        slopes = ridge.coef_ / scaler.scale_
        intercept = float(ridge.intercept_ - np.dot(scaler.mean_, slopes))
        replay = inputs @ slopes + intercept
    if not np.isfinite(replay).all() or not np.allclose(replay, predicted, rtol=1e-10, atol=1e-12):
        return {"status": "unstable_raw_basis", "training_design": design}
    return dict(status="checked", intercept=intercept, slopes=slopes.tolist(), training_design=design)


def _context_issues(first: SparseObservation, second: SparseObservation) -> list[str]:
    u, v = first.reaction_context, second.reaction_context
    if not u or not v:
        return ["missing_reaction_context"]
    return [k + "_mismatch" for k in ReactionContext.model_fields if getattr(u, k) != getattr(v, k)]


def _evaluate(
    panel: SparseMultiobjective, layer: SparseLayer, subjects: list[SparseSubject],
    features: list[JsonDict], vectors: dict[str, list[float]], spec: JsonDict | None,
    labels: dict[str, dict[str, SparseObservation]], groups: dict[str, str],
    folds: dict[str, int], blank: list[SparseSubject],
) -> JsonDict:
    obs = labels[layer.key]
    train = [s for s in subjects if s.split == "train" and s.sample_id in obs]
    test = [s for s in subjects if s.split == "test" and s.sample_id in obs]
    calibration = [s for s in subjects if s.split == "calibration" and s.sample_id in obs]
    train_groups = {groups[s.sample_id] for s in train}
    report: JsonDict = dict(
        **layer.model_dump(exclude={"observations"}),
        observations=[obs[k].model_dump() for k in sorted(obs)],
        count=len(obs), train_count=len(train), test_count=len(test),
        calibration_count=len(calibration),
        training_groups=len(train_groups), status="not_evaluable",
    )
    low: dict[str, SparseObservation] = {}
    if layer.paired_baseline:
        # Fidelity and method may differ; the physical quantity and the
        # declared reaction must still match. Keep both layers intact.
        baseline = next(item for item in panel.layers if item.key == layer.paired_baseline)
        excluded = {}
        for sid, row in sorted(labels[baseline.key].items()):
            if sid not in obs:
                continue
            issues = []
            if layer.energy_kind != baseline.energy_kind:
                issues.append("missing_or_different_energy_kind")
            if layer.energy_kind or baseline.energy_kind or row.reaction_context or obs[sid].reaction_context:
                issues.extend(_context_issues(row, obs[sid]))
            if issues:
                excluded[sid] = issues
            else:
                low[sid] = row
        if excluded:
            report["excluded_pairs"] = excluded
        report["observed_pairs"] = {}
        for split, part in (("train", train), ("calibration", calibration), ("test", test)):
            ids = [s.sample_id for s in part if s.sample_id in low]
            deltas = {k: low[k].label - obs[k].label for k in ids}
            report["observed_pairs"][split] = dict(
                count=len(ids), baseline_minus_target=deltas,
                mae=fmean(map(abs, deltas.values())) if ids else None,
            )
    if len(train_groups) < 3:
        reason = "insufficient_training_groups" if train else "no_training_labels"
        return dict(report, reasons=[reason])
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    support: JsonDict = {"status": "not_requested"}
    if layer.coverage is not None:
        if not calibration or not test:
            support = {"status": "missing_calibration_labels" if not calibration else "missing_test_labels"}
        elif any(
            missing_group_label(value)
            for s in train + calibration + test for value in (s.element, s.species)
        ):
            support = {"status": "missing_interval_context"}
        else:
            support = {"status": "requested"}
    calibrate = support["status"] == "requested"
    rows = [
        dict(
            **s.model_dump(exclude={"values", "split", "reaction_context"}), values=vectors[s.sample_id],
            split=s.split if calibrate else None,
            reference=layer.reference, settings_hash=layer.settings_hash,
            label=obs[s.sample_id].label, label_evidence=obs[s.sample_id].label_evidence.model_dump(),
        )
        for s in (train + calibration + test if calibrate else train)
    ]
    batch = dict(
        operation="grouped_regression_v1", rows=rows, features=features,
        target=layer.target.model_dump(), seed=panel.seed, trees=panel.trees,
        coverage=layer.coverage if calibrate else None,
        candidates=[
            dict(sample_id=s.sample_id, values=vectors[s.sample_id]) for s in ([] if calibrate else test) + blank
        ],
        export_model=panel.export_model,
    )
    fit: _PanelFit = grouped_regression
    fitted = fit(batch, matrix_spec=spec, shared_groups=folds, include_test_predictions=calibrate)
    # Reuse the forest's exact partitions; no fitting on a held-out descriptor.
    predictions = fitted["predictions"]
    candidates = {r["sample_id"]: r for r in fitted["candidates"]}
    held = fitted["test_predictions"] if calibrate else [candidates[s.sample_id] for s in test]
    x = np.asarray([vectors[s.sample_id] for s in train])
    y = np.asarray([obs[s.sample_id].label for s in train])
    by_group = defaultdict(list)
    for index, pred in enumerate(predictions):
        pred.update(group=groups[pred["sample_id"]], fold=folds[pred["sample_id"]])
        by_group[pred["group"]].append(index)
    contrast = panel.energy_contrast
    show = contrast and contrast.include_ridge_equations and layer.key in (contrast.left, contrast.right)
    equations: dict[str, JsonDict] = {}
    for indices in by_group.values():
        mask = np.ones(len(train), dtype=bool)
        mask[indices] = False
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x[mask], y[mask])
        values = model.predict(x[indices])
        if show:
            partition = f"fold:{predictions[indices[0]]['fold']}"
            equations[partition] = dict(_ridge_equation(model, x[mask], x[indices], values), training_count=int(mask.sum()))
        # A held family can be just another facet of a fitted element.
        # Count only labels actually present in this layer and training fold.
        fold_states = training_element_states(s.element for s, keep in zip(train, mask, strict=True) if keep)
        for i, value in zip(indices, values, strict=True):
            predictions[i].update(
                ridge_prediction=float(value),
                training_element_status=fold_states.get(train[i].element, "unknown"),
            )
    if held or blank:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x, y)
        states = training_element_states(s.element for s in train)
    if blank:
        # Separate these outright from held predictions, residuals and observed pairs.
        ridge = model.predict(np.asarray([vectors[s.sample_id] for s in blank]))
        report["unlabelled"] = {
            s.sample_id: dict(candidates[s.sample_id], ridge_prediction=float(value),
                              training_element_status=states.get(s.element, "unknown"),
                              related_training_group=groups[s.sample_id] in train_groups)
            for s, value in zip(blank, ridge, strict=True)
        }
    if held:
        held_x = np.asarray([vectors[s.sample_id] for s in test])
        values = model.predict(held_x)
        if show:
            equations["test"] = dict(_ridge_equation(model, x, held_x, values), training_count=len(train))
        test_elements = {s.sample_id: s.element for s in test}
        for r, value in zip(held, values, strict=True):
            sid = r["sample_id"]
            r.update(
                element=test_elements[sid], training_element_status=states.get(test_elements[sid], "unknown"),
                group=groups[sid], label=obs[sid].label, baseline_prediction=median(y),
                ridge_prediction=float(value),
            )
    if show:
        report["ridge_equations"] = equations
    for r in predictions + held:
        sid = r["sample_id"]
        if sid in low:
            r["paired_label"] = low[sid].label
    oof = _errors(predictions, layer)
    independent = _errors(held, layer)
    for summary, records in ((oof, predictions), (independent, held)):
        if not records:
            continue
        transfer = {}
        for status in ("seen", "unseen", "unknown"):
            subset = [r for r in records if r["training_element_status"] == status]
            elements = sorted({r["element"] for r in subset if r["element"]})
            transfer[status] = dict(rows=len(subset), elements=elements)
        summary["element_transfer"] = transfer
    reasons = _assess(layer, oof, independent)
    if calibrate:
        support = {k: v for k, v in fitted["calibration"].items() if k != "tests"}
        contexts = {(s.element, s.species) for s in train} & {
            (s.element, s.species) for s in calibration
        }
        unsupported = [s.sample_id for s in test if (s.element, s.species) not in contexts]
        support["unsupported_test_subjects"] = unsupported
        if unsupported:
            reasons.append("unsupported_test_context")
    if layer.coverage is not None:
        if support["status"] != "empirical":
            reasons.append(support["status"])
        elif fitted["calibration"]["group_coverage"] < layer.coverage:
            reasons.append("test_coverage_below_requested")
    report.update(
        status="evaluated", oof=oof, test=independent, reasons=reasons,
        calibration=support,
        oof_predictions=predictions, test_predictions=held,
        fold_comparison=fitted["fold_comparison"], estimator=fitted["estimator"],
        sklearn=fitted["sklearn"], request_sha256=fitted["request_sha256"],
    )
    if panel.export_model:
        artifact = fitted["artifact"]
        # Exclude test families and connected, unlabelled relatives during later acquisition.
        for field, seen in artifact["seen"].items():
            artifact["seen"][field] = sorted(set(seen) | {
                getattr(s, field) for s in subjects if s.split != "train" or groups[s.sample_id] in train_groups
            })
        if "electronic_scope" in artifact:
            # A held subject may have no label in this layer, or be scored
            # as a candidate only. It is still held out of every layer.
            artifact["electronic_scope"]["held_structures"] = sorted({
                s.structure_sha256 for s in subjects if isinstance(s, _ElectronicSubject) and s.split != "train"
            })
        # Keep the fitted partitions unchanged, but bind the final exclusions.
        # They also cover relatives not observed at this fidelity.
        version = artifact["dataset_version"]
        version["group_scope_sha256"] = group_scope_digest(version["partitions"], artifact)
        # Even without calibration, a test reference cannot be presented again
        # as a fresh screening observation under a new geometry ID.
        artifact["label_observation_sha256"] = sorted(
            digest([r.label_evidence.artifact_sha256, r.label_evidence.observation_id])
            for r in obs.values()
        )
        report.update(artifact=artifact, artifact_sha256=digest(artifact))
    return report


def _affordable_bundles(
    pending: list[tuple[int, str, list[str]]], groups: dict[str, str], available: int, limit: int,
) -> list[tuple[int, str, list[str]]]:
    """Cheapest complete bundles, at most one subject per connected training family."""
    families = set()
    selected = []
    for cost, sid, missing in sorted(pending):
        if groups[sid] in families or cost > available:
            continue
        selected.append((cost, sid, missing))
        families.add(groups[sid])
        available -= cost
        if len(selected) == limit:
            break
    return selected


def _completion_plan(
    panel: SparseMultiobjective, subjects: list[SparseSubject], groups: dict[str, str],
    labels: dict[str, dict[str, SparseObservation]], binding: str, available: int,
) -> JsonDict:
    """One complete missing-objective bundle per family, cheapest first, no test or predicted values."""
    options = panel.completion
    if options is None or not panel.objectives or options.layer_costs.keys() != panel.objectives.keys():
        raise ValueError("sparse_completion_requires_cost_per_objective")
    # Bind incremental labels to this exact observation history, including the
    # per-layer method and kind, not merely a matching set of subject names.
    history = digest({k: [rows[sid].model_dump() for sid in sorted(rows)] for k, rows in labels.items()})
    by_geometry: dict[tuple[str, str], list[str]] = defaultdict(list)
    for subject in subjects:
        if isinstance(subject, _ElectronicSubject):
            for layer in panel.objectives:
                if subject.sample_id in labels[layer]:
                    by_geometry[subject.structure_sha256, layer].append(subject.sample_id)
    aliases = {}
    pending = []
    for subject in subjects:
        sid = subject.sample_id
        missing = sorted(k for k in panel.objectives if sid not in labels[k])
        if subject.split == "train" and missing:
            if isinstance(subject, _ElectronicSubject):
                linked = {k: by_geometry[subject.structure_sha256, k] for k in missing
                          if (subject.structure_sha256, k) in by_geometry}
                if linked:
                    # A matching geometry suggests reuse review, never automatic transfer.
                    aliases[sid] = linked
                    continue
            pending.append((sum(options.layer_costs[k] for k in missing), sid, missing))
    owners = {s.sample_id: s for s in subjects}
    selected = []
    remaining = available
    unknown = sorted(k for k in panel.objectives if not labels[k])
    for cost, sid, missing in _affordable_bundles([] if unknown else pending, groups, available, options.max_parents):
        s = owners[sid]
        selected.append(dict(
            sample_id=sid, parent_id=s.parent_id, material_id=s.material_id, group=groups[sid],
            descriptor_task_id=s.task_id, source_sha256=s.source_sha256, cost=cost,
            structure_sha256=s.structure_sha256 if isinstance(s, _ElectronicSubject) else None,
            **({"reaction_context": s.reaction_context.model_dump()} if s.reaction_context else {}),
            missing_layers=missing,
            completion_keys={k: digest([binding, history, sid, k]) for k in missing},
        ))
        remaining -= cost
    return dict(
        binding_sha256=binding, selected=selected, remaining_before_plan=available,
        planned_cost=available - remaining, remaining_after_plan=remaining,
        cost_unit=options.budget.cost_unit,
        unknown_method_layers=unknown, same_structure_review=aliases,
        status="review_only" if selected else "budget_exhausted" if not available
        else "missing_layer_method" if unknown else "insufficient_budget" if pending
        else "review_existing_structures" if aliases else "complete",
        scope="Cheapest complete training bundles, then sample ID. No predictions, authorization or reservation. "
              "Unselected rows remain pending. Evidence declared, original sources not verified.",
    )


def _completion_binding(panel: SparseMultiobjective, subject_sha: str, features: list[JsonDict], spec: JsonDict | None) -> str:
    contract = {layer.key: layer.model_dump(exclude={"observations"}) for layer in panel.layers}
    return digest([subject_sha, features, spec, contract, panel.model_dump(
        exclude={"subjects", "features", "layers", "feature_matrix", "dataset"},
    )])


def _open_completion(
    panel: SparseMultiobjective, subjects: list[SparseSubject], groups: dict[str, str],
    previous: JsonDict, binding: str, ceiling: int,
) -> JsonDict:
    if (previous.get("method") != panel.operation
            or previous.get("receipt_sha256") != digest({k: v for k, v in previous.items() if k != "receipt_sha256"})
            or not isinstance(previous.get("completion"), dict)
            or previous["completion"].get("binding_sha256") != binding):
        raise ValueError("sparse_completion_previous_panel_mismatch")
    prior = previous["completion"]
    available = prior["remaining_before_plan"]
    if type(available) is not int or not 0 <= available <= ceiling:
        raise ValueError("sparse_completion_invalid_balance")
    for layer in panel.layers:
        old = previous["layers"][layer.key]
        if any(old[k] != v for k, v in layer.model_dump(exclude={"observations"}).items()):
            raise ValueError("sparse_completion_layer_changed")
        if layer.observations and not old["observations"]:
            raise ValueError("sparse_completion_requires_existing_method:" + layer.key)
        layer.observations = [SparseObservation.model_validate(r) for r in old["observations"]]
    labels = _observations(panel, groups)
    plan = _completion_plan(panel, subjects, groups, labels, binding, available)
    if not plan["selected"] or any(prior[k] != v for k, v in plan.items()):
        raise ValueError("sparse_completion_no_matching_open_plan")
    return plan


def _replay_completion(
    raw: JsonDict, previous: JsonDict,
) -> tuple[SparseMultiobjective, JsonDict, dict[str, dict[str, SparseObservation]]]:
    panel = SparseMultiobjective.model_validate(raw)
    if not panel.completion or not panel.features:
        raise ValueError("joined_completion_requires_features_and_budget")
    subjects = sorted(panel.subjects, key=lambda s: s.sample_id)
    features, vectors, spec, subjects = _descriptors(panel, subjects)
    groups = _partition(subjects)
    current = _observations(panel, groups)
    subject_sha = digest([dict(s.model_dump(), values=vectors[s.sample_id]) for s in subjects])
    binding = _completion_binding(panel, subject_sha, features, spec)
    ledger = panel.completion.budget
    ceiling = max(0, ledger.total - ledger.spent - ledger.reserved)
    plan = _open_completion(panel, subjects, groups, previous, binding, ceiling)
    return panel, plan, current


def preview_completion(raw: JsonDict, previous: JsonDict) -> tuple[SparseMultiobjective, JsonDict]:
    """Reconstruct only the pinned open plan. New observations belong to the return path."""
    panel, plan, current = _replay_completion(raw, previous)
    if any(current.values()) and any(
        current[layer.key] != {o.sample_id: o for o in layer.observations} for layer in panel.layers
    ):
        raise ValueError("completion_preview_cannot_change_observations")
    return panel, plan


def joined_completion_delta(raw: JsonDict, previous: JsonDict) -> JsonDict:
    """Return only pinned new observations from refreshed complete studies, without fitting or charging."""
    return _completion_delta(raw, previous, declared_csv=False)


def adsorption_csv_delta(raw: JsonDict, previous: JsonDict, audit: JsonDict) -> JsonDict:
    """Reconcile a declared replacement sheet, not an independently verified calculation."""
    prior = previous.get("adsorption_audit", {})
    basis = previous.get("completion", {}).get("adsorption_sources", {})
    if (not basis or basis.get("csv_sha256") != prior.get("file_sha256")
            or prior.get("source_verified") is not False or prior.get("label_kind") != audit["label_kind"]):
        raise ValueError("adsorption_csv_previous_plan_required")
    delta = _completion_delta(raw, previous, declared_csv=True)
    costs = audit["completion_basis"]["layer_costs"]
    records = {sid: i for i, sid in enumerate(audit["record_sample_ids"], 2)}
    for row in delta["returned"]:
        row.update(csv_record_number=records[row["sample_id"]], cost=costs[row["layer"]])
    returned_cost = sum(row["cost"] for row in delta["returned"])
    delta.update(
        previous_receipt_sha256=previous["receipt_sha256"], csv_sha256=audit["file_sha256"],
        source_verified=False, returned_cost=returned_cost, pending_cost=delta["planned_cost"] - returned_cost,
        remaining_after_returns=delta["remaining_before_plan"] - returned_cost,
    )
    return delta


def _completion_delta(raw: JsonDict, previous: JsonDict, *, declared_csv: bool) -> JsonDict:
    panel, plan, current = _replay_completion(raw, previous)
    expected = {(r["sample_id"], k): token for r in plan["selected"] for k, token in r["completion_keys"].items()}
    returned = []
    for layer in panel.layers:
        refreshed = current[layer.key]
        for old in layer.observations:
            row = refreshed.pop(old.sample_id, None)
            # Joined studies require individual source pins. Declared adsorption CSV
            # returns compare cells only and retain the original evidence unchanged.
            if not declared_csv and not old.observation_sha256:
                raise ValueError("joined_completion_requires_pinned_observations")
            exclude: JsonDict = {"completion_key": True, "label_evidence": {"artifact_sha256"}}
            if not row or old.model_dump(exclude=exclude) != row.model_dump(exclude=exclude):
                raise ValueError(f"joined_completion_prior_observation_changed:{layer.key}:{old.sample_id}")
        layer.observations = []
        for sid, row in sorted(refreshed.items()):
            key = expected.pop((sid, layer.key), None)
            if not key:
                raise ValueError(f"joined_completion_unplanned_observation:{layer.key}:{sid}")
            row.completion_key = key
            layer.observations.append(row)
            returned.append(dict(sample_id=sid, layer=layer.key))
    return dict(
        status="awaiting_complete_bundle" if expected else "ready_for_review",
        returned=returned, pending=[dict(sample_id=s, layer=k) for s, k in sorted(expected)],
        planned_cost=plan["planned_cost"], cost_unit=plan["cost_unit"],
        remaining_before_plan=plan["remaining_before_plan"], remaining_after_plan=plan["remaining_after_plan"],
        scope="Complete bundles only. Remaining after plan is projected; no new charge, reservation or retry. "
              "While pending, retain successful measurements and the same previous panel.",
        request=None if expected else panel.model_dump(exclude_none=True),
    )


def _restore_completion(
    panel: SparseMultiobjective, subjects: list[SparseSubject], groups: dict[str, str],
    previous: JsonDict, binding: str, ceiling: int,
) -> int:
    additions = {layer.key: layer.observations for layer in panel.layers}
    plan = _open_completion(panel, subjects, groups, previous, binding, ceiling)
    expected = {(row["sample_id"], k): token for row in plan["selected"] for k, token in row["completion_keys"].items()}
    for layer in panel.layers:
        for row in additions[layer.key]:
            if not row.completion_key or expected.pop((row.sample_id, layer.key), None) != row.completion_key:
                raise ValueError("sparse_completion_unplanned_or_mismatched_label")
            layer.observations.append(row)
    if expected:
        raise ValueError("sparse_completion_incomplete_bundle")
    return int(plan["remaining_after_plan"])


def fit_sparse_multiobjective(
    raw: JsonDict, *, previous: JsonDict | None = None, paired_csv: bool = False,
) -> JsonDict:
    panel = SparseMultiobjective.model_validate(raw)
    subjects = sorted(panel.subjects, key=lambda s: s.sample_id)
    features, vectors, spec, subjects = _descriptors(panel, subjects)
    groups = _partition(subjects)
    training = [s.sample_id for s in subjects if s.split == "train"]
    order = {key: i for i, key in enumerate(sorted({groups[k] for k in training}))}
    for key in sorted(set(groups.values()) - order.keys()):
        order[key] = len(order)
    folds = {sid: order[group] for sid, group in groups.items()}
    subject_sha = digest([dict(s.model_dump(), values=vectors[s.sample_id]) for s in subjects])
    if panel.completion:
        binding = _completion_binding(panel, subject_sha, features, spec)
        ledger = panel.completion.budget
        available = max(0, ledger.total - ledger.spent - ledger.reserved)
        if previous is not None:
            available = _restore_completion(panel, subjects, groups, previous, binding, available)
    elif previous is not None:
        raise ValueError("sparse_previous_panel_requires_completion")
    labels = _observations(panel, groups)
    # Only wide paired tables declare a single shared method, reference and
    # per-row context even for two blank cells. Never infer this on arbitrary layers.
    blank = [s for s in subjects if paired_csv and s.split == "train"
             and all(s.sample_id not in obs for obs in labels.values())]
    layers = {
        layer.key: _evaluate(panel, layer, subjects, features, vectors, spec, labels, groups, folds, blank)
        for layer in sorted(panel.layers, key=lambda x: x.key)
    }
    contrast = panel.energy_contrast
    comparison = _energy_contrast(contrast, subjects, layers, labels, groups, paired_csv) if contrast else None
    keys = sorted(panel.objectives)
    if contrast and not keys:
        keys = [contrast.left, contrast.right]
    complete, missing, held, calibration = [], [], [], []
    for s in subjects:
        sid = s.sample_id
        absent = [key for key in keys if sid not in labels[key]]
        if s.split == "calibration":
            calibration.append(sid)
        elif s.split == "test":
            held.append(sid)
        elif absent:
            missing.append(dict(sample_id=sid, missing_layers=absent))
        else:
            complete.append(sid)
    if comparison and not panel.objectives:
        complete = [sid for sid in complete if sid in comparison["rows"]]
    scores = [
        [labels[k][sid].label * (1 if panel.objectives[k] == "minimize" else -1) for k in keys]
        for sid in complete if panel.objectives
    ]
    blocked = {k: layers[k]["reasons"] for k in keys if layers[k]["reasons"]}
    panel_reasons = [] if complete else ["no_complete_measured_subject"]
    # Two tests per layer can still refer to entirely different subjects.
    joint_test = [sid for sid in held if all(sid in labels[k] for k in keys)]
    if comparison and not panel.objectives:
        joint_test = [sid for sid in joint_test if sid in comparison["rows"]]
    joint_groups = len({groups[sid] for sid in joint_test})
    joint = dict(complete_subjects=joint_test, independent_groups=joint_groups)
    if joint_groups < 2:
        panel_reasons.append("insufficient_joint_test_groups")
    elif len(panel.objectives) >= 2 and all(layers[k]["status"] == "evaluated" for k in keys):
        # Keep the full partition: dropping partially observed subjects can
        # disconnect relatives and inflate the independent group count.
        common = set(joint_test)
        predictions = {
            k: {p["sample_id"]: p for p in layers[k]["test_predictions"] if p["sample_id"] in common}
            for k in keys
        }
        compare_front: Callable[..., JsonDict] = blind_front
        front = compare_front(panel.objectives, predictions, joint_test, joint_groups)
        joint["blind_front"] = front
        if not front["recall"]:
            panel_reasons.append("no_measured_front_hit_on_joint_test")
    if not panel.objectives:
        panel_reasons.append("contrast_only_no_ranking")
    rank: Callable[[list[str], list[list[float]]], dict[str, int]] = _pareto_ranks
    result = dict(
        method="sparse_multiobjective_v1", seed=panel.seed, trees=panel.trees,
        features=features, groups=groups, folds={k: folds[k] for k in training},
        test_subjects=held, calibration_subjects=calibration, layers=layers,
        joint_test=joint,
        subject_sha256=subject_sha,
        fitted_layers=[k for k, layer in layers.items() if layer["status"] == "evaluated"],
        observation_count=sum(len(v) for v in labels.values()),
        objectives=panel.objectives, observed_pareto_ranks=rank(complete, scores) if panel.objectives else {},
        needs_labels=missing, expansion=dict(
            decision="hold" if blocked or panel_reasons else "review",
            reasons=blocked, panel_reasons=panel_reasons,
            calibration={k: layers[k].get("calibration", {}).get("status", "not_evaluable") for k in keys},
            generalization_verified=False,
        ),
        scope="Shared family leave-one-out. Only measured training labels enter ranks. "
              "Fold-local median and standardized ridge (alpha=1). Sources declared, not reread.",
    )
    if panel.completion:
        plan = _completion_plan(panel, subjects, groups, labels, binding, available)
        if previous is not None:
            plan.update(previous_receipt_sha256=previous["receipt_sha256"], completed=previous["completion"]["selected"])
        result["completion"] = plan
    if panel.feature_matrix is not None:
        result["structure_groups"] = (
            {s.sample_id: s.structure_sha256 for s in subjects if isinstance(s, _ElectronicSubject)}
            if panel.dataset is not None else None
        )
    if contrast and comparison:
        if contrast.include_ridge_equations:
            comparison["ridge_equations"] = _contrast_equations(
                comparison, layers[contrast.left], layers[contrast.right], features, vectors,
            )
        result["energy_contrast"] = comparison
    return dict(result, receipt_sha256=digest(result))


def saved_layer(panel: JsonDict, key: str, *, review_only: bool = False) -> tuple[JsonDict, list[SparseObservation]]:
    """Plotting and inference require evaluation; a label inventory does not."""
    if panel.get("method") != "sparse_multiobjective_v1" or (
        digest({k: v for k, v in panel.items() if k != "receipt_sha256"}) != panel.get("receipt_sha256")
    ):
        raise ValueError("saved_sparse_panel_digest_mismatch")
    layer = panel["layers"].get(key)
    allowed = ("evaluated", "not_evaluable") if review_only else ("evaluated",)
    if not layer or layer["key"] != key or layer["status"] not in allowed:
        raise ValueError("saved_sparse_layer_not_evaluable:" + key)
    groups, folds = panel["groups"], panel["folds"]
    train, held, calibration = set(folds), set(panel["test_subjects"]), set(panel["calibration_subjects"])
    partitions = (train, held, calibration)
    if set(groups) != train | held | calibration or len(groups) != sum(map(len, partitions)):
        raise ValueError("saved_sparse_partition_mismatch")
    owners: dict[str, tuple[int, int | None]] = {}
    for index, part in enumerate(partitions):
        for sid in part:
            slot = (index, folds.get(sid))
            if owners.setdefault(groups[sid], slot) != slot:
                raise ValueError("saved_sparse_group_leakage:" + sid)
    obs = [SparseObservation.model_validate(r) for r in layer["observations"]]
    _check_observation_pins(obs)
    labels = {r.sample_id: r.label for r in obs}
    target = layer["target"]
    if (
        len(labels) != len(obs) or not labels.keys() <= groups.keys()
        or any(layer[name] != len(split & labels.keys()) for name, split in zip(
            ("train_count", "test_count", "calibration_count"), partitions, strict=True,
        ))
        or any(r.label_evidence.unit != target["unit"] for r in obs)
    ):
        raise ValueError("saved_sparse_invalid_observations")
    return layer, obs


class ContrastTaskReceipt(_Record):
    """Caller-declared current task and charge, not a verified label or scheduler lookup."""

    panel_receipt_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    task_id: ExactIdentifier
    sample_id: ExactIdentifier
    layer: ExactIdentifier
    status: Literal["running", "pending", "failed", "completed"]
    accounting: Literal["reserved", "spent", "released"]


class ContrastCompletionBudget(AcquisitionBalance):
    priority: Literal["coverage", "opposite_only"] = Field(
        default="coverage", exclude_if=lambda value: value == "coverage",
        description="Replace coverage with fully unlabelled training pairs of opposite resolved signs.",
    )
    task_receipts: list[ContrastTaskReceipt] = Field(
        default_factory=list, min_length=1, max_length=256, exclude_if=lambda v: not v,
        description="Optional per-branch snapshot included in cumulative balance. Continue only named pairs.",
    )


def _contrast_tasks(panel: JsonDict, gaps: JsonDict, budget: ContrastCompletionBudget) -> JsonDict:
    tasks: JsonDict = {}
    seen = set()
    for task in budget.task_receipts:
        sid = task.sample_id
        if (task.panel_receipt_sha256 != panel["receipt_sha256"]
                or task.layer not in gaps.get(sid, {}).get("missing_layers", [])):
            raise ValueError("contrast_task_requires_current_training_gap")
        if task.task_id in seen or task.layer in tasks.get(sid, {}):
            raise ValueError("duplicate_contrast_task_or_branch")
        if task.accounting == "released" and task.status != "failed":
            raise ValueError("contrast_task_requires_charge_or_reservation")
        seen.add(task.task_id)
        tasks.setdefault(sid, {})[task.layer] = task.status
    for category in ("spent", "reserved"):
        if sum(t.accounting == category for t in budget.task_receipts) > getattr(budget, category):
            raise ValueError("contrast_tasks_not_in_balance:" + category)
    return tasks


def _contrast_completion(
    panel: JsonDict, budget: ContrastCompletionBudget, compare_to: JsonDict | None = None,
) -> JsonDict:
    """Count recoverable training pairs only, never predicted accuracy gains."""
    audit = panel.get("table_audit", {})
    if budget.cost_unit != "covered_states" or "missing_branches" not in audit:
        raise ValueError("requires_contrast_csv_gap_inventory_and_covered_states")
    keys = audit["column_keys"]
    labels = {k: {r["sample_id"] for r in panel["layers"][k]["observations"]} for k in keys}
    gaps = {r["sample_id"]: r for r in audit["missing_branches"] if r["split"] == "train"}
    tasks = _contrast_tasks(panel, gaps, budget)
    eligible = gaps
    challenge = budget.priority == "opposite_only"
    if challenge:
        if not panel.get("energy_contrast") or (compare_to is not None and not compare_to.get("energy_contrast")):
            raise ValueError("opposite_pairs_require_saved_contrast")
        baseline = compare_to["energy_contrast"] if compare_to is not None else None
        options = _unlabelled_contrasts(panel, None, baseline)
        eligible = {sid: row for sid, row in options.items() if row["direction_check"] == "opposite"}
        if tasks.keys() - eligible.keys():
            raise ValueError("contrast_tasks_outside_opposite_pairs_review_original_budget")
    available = max(0, budget.total - budget.spent - budget.reserved)
    pending = []
    continuation: JsonDict = {}
    for sid in panel["folds"]:
        missing = sorted(k for k in keys if sid not in labels[k])
        if missing != sorted(gaps.get(sid, {}).get("missing_layers", [])):
            raise ValueError("contrast_csv_gap_inventory_mismatch:" + sid)
        if sid not in eligible:
            continue
        if tasks:
            if sid not in tasks:
                continue
            work = tasks[sid]
            missing = [k for k in missing if k not in work]
            status = ("failed_requires_review" if "failed" in work.values() else
                      "awaiting_label_import" if "completed" in work.values() else
                      "continue_pair" if missing else "awaiting_tasks")
            continuation[sid] = dict(
                status="budget_exhausted" if status == "continue_pair" and not available else status,
                task_status=work, unobserved_layers=gaps[sid]["missing_layers"],
                to_calculate=missing if status == "continue_pair" and available else [],
            )
            if status != "continue_pair":
                continue
        if missing:
            pending.append((len(missing), sid, missing))
    choices = _affordable_bundles(pending, panel["groups"], available, len(gaps))
    selected = [dict(eligible[sid], cost=cost) for cost, sid, _ in choices]
    if challenge:
        for item in selected:
            item.update(group=panel["groups"][item["sample_id"]], file_sha256=audit["file_sha256"])
    if tasks:
        for item in selected:
            item.update(continuation[item["sample_id"]])
            item["missing_layers"] = item["to_calculate"]
    cost = sum(r["cost"] for r in selected)
    # Multiple sites on one facet need not all become paired with a single return.
    facets = {(r["material_id"], r["reaction_context"]["facet"]) for r in gaps.values()}
    chosen = {r["sample_id"] for r in selected}
    remaining = {(r["material_id"], r["reaction_context"]["facet"]) for sid, r in gaps.items() if sid not in chosen}
    if not pending:
        status = "awaiting_task_review" if tasks else ("no_opposite_pairs" if challenge else "complete")
    elif not selected:
        status = "insufficient_budget" if available else "budget_exhausted"
    else:
        status = "review_only"
    return dict(
        **({"task_review": continuation} if tasks else {}),
        status=status,
        budget=budget.model_dump(), remaining_before_plan=available, planned_cost=cost,
        remaining_after_plan=available - cost, selected=selected,
        unpaired_training_rows=len(gaps), potential_new_pairs=len(selected),
        incomplete_training_facets=len(facets), potential_completed_facets=len(facets - remaining),
        scope=("Declared tasks only; cumulative charges counted once. No retries or reassignment. "
               "A task is not a label. Gains require successful comparable returns from every branch. "
               if tasks else "") +
              ("Opposite signs on unlabelled training pairs only, in place of coverage. Targeted challenges, "
               "not blind validation. " if challenge else "") +
              "Missing training labels only, one covered state per empty cell. Cheapest complete rows, "
              "then sample ID, one per family. A material/facet completes only if all its rows pair. "
              "Conditional on comparable returns. No assumed accuracy gain, authorization or reservation.",
    )


def _review_covered_states(panel: JsonDict, balance: AcquisitionBalance) -> JsonDict:
    """Budget a read-only evidence audit, never a new completion or label."""
    contrast = panel.get("energy_contrast", {})
    if "facet_review" not in contrast or balance.cost_unit != "covered_states":
        raise ValueError("requires_saved_facet_review_and_covered_states")
    if panel.get("completion"):
        raise ValueError("contrast_review_cannot_reallocate_completion_budget")
    keys = (contrast["left"], contrast["right"])
    observations = {
        k: {r["sample_id"]: r for r in panel["layers"][k]["observations"]} for k in keys
    }
    candidates = []
    for item in contrast["facet_review"]:
        facets = item["facet_sample_ids"]
        if item["split"] != "train" or len(facets) != 2 or any(len(ids) != 1 for ids in facets.values()):
            continue
        states = []
        for facet, (sid,) in sorted(facets.items()):
            row = contrast["rows"][sid]
            if (
                sid not in panel["folds"] or row.get("fold") != panel["folds"][sid]
                or row["split"] != "train" or row["material_id"] != item["material_id"]
                or row["reaction_context"]["facet"] != facet
            ):
                break
            for k in keys:
                obs = observations[k].get(sid)
                if not obs or obs["reaction_context"] != row["reaction_context"]:
                    raise ValueError("contrast_review_label_mismatch")
                states.append(dict(facet=facet, layer=k, **obs))
        if len(states) != 4:
            continue
        wrong = bool(item["opposite_sample_ids"])
        priority = 0 if wrong and item["observed"] == "switch" else 1 if wrong else 2
        candidates.append((priority, item["material_id"], sorted(facets), dict(**item, states=states)))

    available = max(0, balance.total - balance.spent - balance.reserved)
    selected = [bundle for *_, bundle in sorted(candidates, key=lambda x: x[:3])[:available // 4]]
    cost = len(selected) * 4
    return dict(
        status="review_only" if selected else "insufficient_budget" if candidates else "no_eligible_pairs",
        budget=balance.model_dump(), eligible_bundles=len(candidates), selected=selected,
        remaining_before_plan=available, planned_cost=cost, remaining_after_plan=available - cost,
        scope="Existing observations only. Two unambiguous training facets, both branches per facet. "
              "Sign errors on observed switches first, then other sign errors, then remaining flags; "
              "ties by material and facets. Missing labels separate. No reference costs, authorization, "
              "reservation, retraining or replacement of labels.",
    )


def _restore_contrast_csv(raw: JsonDict, audit: JsonDict, previous: JsonDict) -> None:
    """Validate a complete replacement file but retain every old observation and source."""
    old = previous.get("table_audit", {})
    contract = previous.get("energy_contrast", {})
    if (old.get("column_keys") != audit["column_keys"] or not old.get("record_sample_ids")
            or old.get("label_kind", audit["label_kind"]) != audit["label_kind"]
            or any(previous[k] != raw[k] for k in ("features", "seed", "trees"))
            or any(contract.get(k) != v for k, v in raw["energy_contrast"].items())):
        raise ValueError("contrast_csv_previous_contract_mismatch")
    subjects = sorted(raw["subjects"], key=lambda s: s["sample_id"])
    if digest([SparseSubject.model_validate(s).model_dump() for s in subjects]) != previous["subject_sha256"]:
        raise ValueError("contrast_csv_subjects_or_split_changed")
    added = []
    retained = {}
    for layer in raw["layers"]:
        key = layer["key"]
        prior, rows = saved_layer(previous, key, review_only=True)
        if any(prior[k] != v for k, v in layer.items() if k != "observations"):
            raise ValueError("contrast_csv_method_or_reference_changed:" + key)
        remaining = {r.sample_id: r for r in rows}
        for row in layer["observations"]:
            sid, pin = row["sample_id"], row["label_evidence"]
            before = remaining.pop(sid, None)
            if before is None:
                if sid not in previous["folds"]:
                    raise ValueError("contrast_csv_cannot_extend_holdout:" + sid)
                added.append(dict(sample_id=sid, layer=key))
                continue
            original = before.label_evidence.model_dump()
            if (before.label != row["label"] or original != dict(pin, artifact_sha256=original["artifact_sha256"])):
                raise ValueError(f"contrast_csv_existing_label_changed:{sid}:{key}")
            row["label_evidence"] = original
            retained[original["observation_id"]] = original["artifact_sha256"]
        if remaining:
            raise ValueError("contrast_csv_removed_observation:" + key)
    if not added:
        raise ValueError("contrast_csv_no_new_training_labels")
    audit.update(previous_receipt_sha256=previous["receipt_sha256"], added=added,
                 retained_source_sha256=retained, retained_count=len(retained))


def _contrast_source_records(panel: JsonDict, source: tuple[CsvReference, bytes]) -> list[JsonDict]:
    audit = panel["table_audit"]
    keys, ids, layers = audit["column_keys"], audit["record_sample_ids"], panel["layers"]
    first = layers[keys[0]]
    method = first["target"]["source"]
    declarations = {k: first[k] for k in ("reference", "settings_hash", "energy_kind", "fidelity")}
    if source[0].expected_file_sha256 != audit["file_sha256"]:
        raise ValueError("contrast_trace_requires_original_table")
    kind = next((obs["label_evidence"]["kind"] for k in keys for obs in layers[k]["observations"]),
                audit.get("label_kind"))
    if not kind:
        raise ValueError("contrast_trace_missing_label_kind")
    table = ContrastCsv(**source[0].model_dump(), method=method, kind=kind, **declarations)
    records, checked = _parse(
        [Column.model_validate(c) for c in panel["features"]], table, source[1],
        [Column.model_validate(layers[k]["target"]) for k in keys],
    )
    if checked["rows_sha256"] != audit["rows_sha256"] or [r["sample_id"] for r in records] != ids:
        raise ValueError("contrast_trace_source_records_mismatch")
    return records


def _completion_sources(panel: JsonDict, plan: JsonDict, source: tuple[CsvReference, bytes]) -> JsonDict:
    """Only the selected training records; a CSV digest cannot qualify a structure."""
    audit = panel["table_audit"]
    keys = audit["column_keys"]
    records = _contrast_source_records(panel, source)
    if _contrast_gaps(records, keys) != audit["missing_branches"]:
        raise ValueError("contrast_completion_source_gap_mismatch")
    selected = []
    for item in plan["selected"]:
        sid = item["sample_id"]
        row = records[item["csv_record_number"] - 2]
        if (row["sample_id"] != sid or row["split"] != "train" or sid not in panel["folds"]
                or row["material_id"] != item["material_id"] or row["labels"] != item["label_columns"]
                or any(row[k] != v for k, v in item["reaction_context"].items())
                or not set(item["missing_layers"]) <= set(keys) - row["labels"].keys()):
            raise ValueError("contrast_completion_source_identity_mismatch:" + sid)
        selected.append(dict(
            **{k: row[k] for k in ("sample_id", "element", "material_id", "parent_id", "source_sha256", "split")},
            csv_record_number=item["csv_record_number"], group=panel["groups"][sid],
            reaction_context=item["reaction_context"], known_labels_ev=row["labels"],
            to_calculate=item["missing_layers"], cost=item["cost"],
        ))
    first = panel["layers"][keys[0]]
    return dict(
        panel_receipt_sha256=panel["receipt_sha256"], csv_sha256=audit["file_sha256"],
        method=first["target"]["source"], **{k: first[k] for k in ("reference", "settings_hash", "energy_kind", "fidelity")},
        selected_records=selected, structures_verified=False,
        scope="Coverage handoff only. source_sha256 is declared, not a verified geometry. Supply the clean slab, "
              "site and anchor mapping, adsorbate connectivity, coverage and constraints before modeling. "
              "No authorization, reservation or new budget.",
    )


def _contrast_trace(panel: JsonDict, material: str, source: tuple[CsvReference, bytes] | None) -> JsonDict:
    """Project the saved evidence, never join an updated table to old predictions."""
    audit = panel.get("table_audit", {})
    contrast = panel.get("energy_contrast", {})
    if "record_sample_ids" not in audit or "rows" not in contrast:
        raise ValueError("contrast_trace_requires_saved_contrast_csv")
    keys = [contrast["left"], contrast["right"]]
    ids = audit["record_sample_ids"]
    if audit["column_keys"] != keys or len(set(ids)) != len(ids) or set(ids) != panel["groups"].keys():
        raise ValueError("contrast_trace_table_identity_mismatch")
    layers = panel["layers"]
    observations = {k: {r["sample_id"]: r for r in layers[k]["observations"]} for k in keys}
    rows = []
    for number, sid in enumerate(ids, 2):
        point = contrast["rows"].get(sid)
        if not point or point["material_id"] != material:
            continue
        labels, origins = {}, {}
        for k in keys:
            obs = observations[k][sid]
            pin = obs["label_evidence"]
            origins[k] = audit.get("retained_source_sha256", {}).get(pin["observation_id"], audit["file_sha256"])
            if (pin["artifact_sha256"] != origins[k] or pin["observation_id"] != digest([sid, k])
                    or obs["reaction_context"] != point["reaction_context"]):
                raise ValueError("contrast_trace_label_mismatch")
            labels[k] = obs["label"]
        rows.append(dict(**point, csv_record_number=number, label_columns=labels, label_source_sha256=origins))
    gaps = audit.get("missing_branches", [])
    first = layers[keys[0]]
    method = first["target"]["source"]
    declarations = {k: first[k] for k in ("reference", "settings_hash", "energy_kind", "fidelity")}
    if source is not None:
        records = _contrast_source_records(panel, source)
        gaps = _contrast_gaps(records, keys)
        for row in rows:
            raw = records[row["csv_record_number"] - 2]
            if (raw["labels"] != row["label_columns"] or raw["material_id"] != material
                    or any(raw[k] != v for k, v in row["reaction_context"].items())):
                raise ValueError("contrast_trace_source_label_mismatch")
            row["source_record"] = raw
    missing = [gap for gap in gaps if gap["material_id"] == material]
    if not rows and not missing:
        raise ValueError("contrast_trace_no_paired_rows_for_material")
    return dict(
        missing_branches=missing, **declarations, method=method, material_id=material, csv_sha256=audit["file_sha256"],
        **{k: contrast[k] for k in ("left", "right", "operation", "unit", "degeneracy_ev")},
        rows=rows, source_table_checked=source is not None,
        **({"features": panel["features"]} if source is not None else {}),
        facet_review=[item for item in contrast["facet_review"] if item["material_id"] == material],
        scope="Only paired rows have contrasts. CSV records count the header as 1. Train predictions are out of fold. "
              "CSV identity is not verification of calculations, activity or generalization.",
    )


def _compare_contrasts(panel: JsonDict, base: JsonDict, completion: JsonDict | None) -> JsonDict:
    """Paired ablation from stored predictions. Never choose features on the holdout."""
    before, after = base.get("table_audit", {}), panel.get("table_audit", {})
    if not all(a.get("contrast_cohort_sha256") and a.get("descriptor_sha256") for a in (before, after)):
        raise ValueError("contrast_comparison_requires_audited_csv_panels")
    if (before["contrast_cohort_sha256"] != after["contrast_cohort_sha256"]
            or any(panel[k] != base[k] for k in ("groups", "folds", "test_subjects", "calibration_subjects"))):
        raise ValueError("contrast_comparison_unpaired_subjects_labels_or_split")
    old, new = before["descriptor_sha256"], after["descriptor_sha256"]
    n = len(base["features"])
    if (len(new) <= len(old) or panel["features"][:n] != base["features"]
            or any(new.get(k) != v for k, v in old.items())):
        raise ValueError("contrast_comparison_requires_unchanged_features_plus_appended_columns")
    for key in before["column_keys"]:
        layer, _ = saved_layer(base, key)
        if any(layer.get(k) != panel["layers"][key].get(k) for k in ("estimator", "sklearn")):
            raise ValueError("contrast_comparison_estimator_mismatch")
    if base["seed"] != panel["seed"] or base["trees"] != panel["trees"]:
        raise ValueError("contrast_comparison_estimator_mismatch")
    a, b = base["energy_contrast"], panel["energy_contrast"]
    if a["rows"].keys() != b["rows"].keys() or a["excluded"] != b["excluded"]:
        raise ValueError("contrast_comparison_unpaired_predictions")
    comparison: JsonDict = dict(
        baseline_receipt_sha256=base["receipt_sha256"], added_features=panel["features"][n:],
        left=a["left"], right=a["right"], unit=a["unit"], degeneracy_ev=a["degeneracy_ev"],
        scope="Forest errors on paired rows. MAE change = extended minus baseline; negative is lower. "
              "Use training OOF only for selection. Test is a shared audit, not new evidence or a selection rule.",
    )
    for name, split in (("oof", "train"), ("test", "test")):
        groups: JsonDict = {}
        for sid, row in a["rows"].items():
            if row["split"] != split:
                continue
            other = b["rows"][sid]
            if ("prediction" not in row or "prediction" not in other
                    or any(row.get(k) != other.get(k) for k in ("group", "fold", "split", "label"))):
                raise ValueError("contrast_comparison_unpaired_predictions:" + sid)
            group = groups.setdefault(row["group"], dict(fold=row.get("fold"), rows=[]))
            group["rows"].append(dict(
                sample_id=sid, material_id=row["material_id"], facet=row["reaction_context"]["facet"],
                observed=row["label"], observed_direction=row["observed_direction"],
                baseline=row["prediction"], baseline_direction=row["predicted_direction"],
                extended=other["prediction"], extended_direction=other["predicted_direction"],
            ))
        for group in groups.values():
            for model in ("baseline", "extended"):
                group[model + "_mae"] = fmean(abs(r[model] - r["observed"]) for r in group["rows"])
            group["mae_change"] = group["extended_mae"] - group["baseline_mae"]
        comparison[name] = dict(
            groups=groups, macro_mae_change=fmean(g["mae_change"] for g in groups.values()) if groups else None,
            **{title: {k: result[name][k] for k in ("count", "macro_mae", "opposite", "unresolved") if k in result[name]}
               for title, result in (("baseline", a), ("extended", b))},
        )
    _contrast_alternatives(comparison, panel, completion, baseline=a)
    return comparison


def _unlabelled_contrasts(
    panel: JsonDict, completion: JsonDict | None, baseline: JsonDict | None,
) -> JsonDict:
    b = panel["energy_contrast"]
    after = panel["table_audit"]
    models = (("baseline", baseline, "prediction"), ("extended", b, "prediction")) if baseline is not None else (
        ("forest", b, "prediction"), ("ridge", b, "ridge_prediction"),
    )
    # Never use OOF/test outcomes to pick a prospective measurement.
    # Each alternative uses the same *original* balance, not a second budget.
    alternatives = {}
    for gap in after["missing_branches"]:
        if gap["split"] != "train" or len(gap["missing_layers"]) != 2:
            continue
        sid = gap["sample_id"]
        item = dict(gap)
        for title, result, field in models:
            forecast = result.get("unlabelled_predictions", {}).get(sid, {})
            if field not in forecast:
                break
            if (forecast["split"] != "train" or forecast["material_id"] != gap["material_id"]
                    or forecast["reaction_context"] != gap["reaction_context"]):
                raise ValueError("contrast_comparison_candidate_mismatch:" + sid)
            branches = forecast["branches"]
            value = forecast[field]
            if (any(branches[result[key]].get("sample_id") != sid for key in ("left", "right"))
                    or value != _contrast_delta(branches[result["left"]][field], branches[result["right"]][field])):
                raise ValueError("contrast_comparison_branch_mismatch:" + sid)
            item[title] = dict(
                prediction=value, direction=_direction(value, result["degeneracy_ev"]),
                outside_features=sorted({f for branch in branches.values() for f in branch["outside_features"]}),
                training_element_status={k: r["training_element_status"] for k, r in branches.items()},
            )
        if not all(title in item for title, _, _ in models):
            continue
        signs = {item[title]["direction"] for title, _, _ in models}
        if "unresolved" in signs:
            item["direction_check"] = "both_unresolved" if len(signs) == 1 else "one_unresolved"
        else:
            item["direction_check"] = "agree" if len(signs) == 1 else "opposite"
        if completion is not None:
            cost = len(gap["missing_layers"])
            available = completion["remaining_before_plan"]
            if "task_review" in completion:
                task = completion["task_review"].get(sid, {})
                item.update(task_review_status=task.get("status", "outside_task_scope"),
                            to_calculate=task.get("to_calculate", []))
                cost = len(item["to_calculate"])
            selected = any(r["sample_id"] == sid for r in completion["selected"])
            item.update(cost=cost, affordable_alone=0 < cost <= available)
            if completion["budget"].get("priority") == "opposite_only":
                item["in_challenge_plan"] = selected
            else:
                item["in_coverage_plan"] = selected
        alternatives[sid] = item
    return alternatives


def _contrast_alternatives(
    comparison: JsonDict, panel: JsonDict, completion: JsonDict | None, *, baseline: JsonDict | None = None,
) -> None:
    alternatives = _unlabelled_contrasts(panel, completion, baseline)
    if alternatives:
        comparison["unlabelled"] = alternatives
        comparison["scope"] += (
            " Unlabelled directions are hypotheses, not accuracy or kinetics. Disagreement can motivate a "
            "targeted check; agreement is not validation. Affordable alone means against the original balance, "
            "never additional spending. No ranking, reservation or new independent groups."
        )


def _direction_review(panel: JsonDict, plan: JsonDict) -> JsonDict:
    """Use saved paired test residuals as a descriptive scale, never an acquisition score."""
    contrast = panel["energy_contrast"]
    threshold = contrast["degeneracy_ev"]
    review: JsonDict = dict(
        left=contrast["left"], right=contrast["right"], degeneracy_ev=threshold,
        scope="Margin = absolute predicted difference minus degeneracy tolerance (eV). "
              "Nonpositive means unresolved. A positive margin within test group MAE is sensitive "
              "on that descriptive error scale. Larger margins are not guarantees. "
              "Held-out rows never enter the coverage plan or select a model.",
    )
    _contrast_alternatives(review, panel, plan)
    measured = [r for r in contrast["rows"].values() if r["split"] == "test" and "prediction" in r]
    if any(r["sample_id"] not in panel["test_subjects"] or r["group"] != panel["groups"][r["sample_id"]]
           for r in measured) or len(measured) != contrast["test"]["count"]:
        raise ValueError("contrast_test_membership_mismatch")
    test = [{r["sample_id"]: r for r in panel["layers"][k].get("test_predictions", [])}
            for k in (contrast["left"], contrast["right"])]
    for row in measured:
        sid = row["sample_id"]
        if any(sid not in layer for layer in test) or any(
            _contrast_delta(test[0][sid][k], test[1][sid][k]) != row[k]
            for k in ("prediction", "ridge_prediction", "label")
        ):
            raise ValueError("contrast_test_branch_mismatch:" + sid)
    review["test_rows"] = len(measured)
    review["test_groups"] = len({r["group"] for r in measured})
    for model, field, metric in (("forest", "prediction", "macro_mae"), ("ridge", "ridge_prediction", "macro_ridge_mae")):
        errors = defaultdict(list)
        for row in measured:
            errors[row["group"]].append(abs(row[field] - row["label"]))
        scale = fmean(fmean(values) for values in errors.values()) if errors else None
        if scale is not None and not isclose(scale, contrast["test"][metric], rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError("contrast_test_error_mismatch")
        review[model + "_test_group_mae_ev"] = scale
        review[model + "_test_unresolved"] = sorted(r["sample_id"] for r in measured if abs(r[field]) <= threshold)
        review[model + "_test_opposite"] = sorted(
            r["sample_id"] for r in measured if abs(r[field]) > threshold and abs(r["label"]) > threshold
            and (r[field] > 0) != (r["label"] > 0)
        )
        for item in review.get("unlabelled", {}).values():
            branch = item[model]
            margin = _contrast_delta(abs(branch["prediction"]), threshold)
            branch.update(margin_ev=margin, within_error_scale=None if scale is None else margin <= scale)
    return review


def _contrast_delta(first: float, second: float) -> float:
    from decimal import Decimal

    # A nominal 0.4 - 0.3 eV must not resolve a 0.1 eV tie due to binary rounding.
    return float(Decimal(str(first)) - Decimal(str(second)))


def _direction(value: float, threshold: float) -> str:
    if abs(value) <= threshold:
        return "unresolved"
    return "left_lower" if value < 0 else "right_lower"


def contrast_endpoint_review(
    panel: JsonDict, audit: JsonDict, endpoints: dict[tuple[str, str], JsonDict],
) -> JsonDict:
    """Apply the same per-cell veto before scoring or adding any observation."""
    added = {(entry["sample_id"], entry["layer"]) for entry in audit["added"]}
    if endpoints.keys() - added:
        raise ValueError("contrast_endpoint_not_new_training_branch")
    gaps = {g["sample_id"]: g for g in panel["table_audit"]["missing_branches"]}
    numbers = {sid: n for n, sid in enumerate(audit["record_sample_ids"], 2)}
    rows: JsonDict = {}
    for sid, layer in sorted(added):
        gap = gaps[sid]
        row = rows.setdefault(sid, dict(
            sample_id=sid, material_id=gap["material_id"], reaction_context=gap["reaction_context"],
            csv_record_number=numbers[sid], endpoint_checks={}, eligible_layers=[], excluded_layers=[],
            identity_conflicts=[],
        ))
        check = endpoints.get((sid, layer), dict(identity_blockers=["missing_endpoint_receipt"]))
        if (sid, layer) in endpoints and any(check[k] != gap["reaction_context"][k] for k in ("facet", "site")):
            check = dict(check, identity_blockers=[*check["identity_blockers"], "declared_site_mismatch"])
        row["endpoint_checks"][layer] = check
        if check["identity_blockers"]:
            row["identity_conflicts"].append(layer)
        if check["identity_blockers"] or not check.get("qualification_passed"):
            row["excluded_layers"].append(layer)
        else:
            row["eligible_layers"].append(layer)
    for row in rows.values():
        row["status"] = ("endpoint_conflict" if row["identity_conflicts"] else
                         "qualification_required" if row["excluded_layers"] else "endpoint_checks_passed")
    return dict(
        rows=rows, all_eligible=all(not row["excluded_layers"] for row in rows.values()),
        csv_sha256=audit["file_sha256"], previous_receipt_sha256=panel["receipt_sha256"],
        scope="New cells only. Eligibility concerns declared endpoint checks, not CSV energy provenance. "
              "If blocked, no rows were fitted. Keep the original table; review a separate copy with only "
              "eligible additions and their receipts.",
    )


def _review_returns(
    panel: JsonDict, comparison: JsonDict | None, source: tuple[ContrastCsv, bytes],
    endpoints: dict[tuple[str, str], JsonDict] | None,
) -> JsonDict:
    """Validate the exact training delta before refit, not against regenerated fold predictions."""
    pair = EnergyContrast.model_validate({k: panel["energy_contrast"][k] for k in EnergyContrast.model_fields})
    request = ContrastTable(operation="sparse_multiobjective_v1", contrast_csv=source[0], energy_contrast=pair,
                            features=panel["features"], seed=panel["seed"], trees=panel["trees"])
    raw, audit = expand_contrast_csv(request, source[1], panel)
    labels = {layer["key"]: {r["sample_id"]: r["label"] for r in layer["observations"]} for layer in raw["layers"]}
    if comparison is None:
        forecasts = _unlabelled_contrasts(panel, None, None)
        models = ("forest", "ridge")
    else:
        forecasts = comparison.get("unlabelled", {})
        models = ("baseline", "extended")
    returns: JsonDict = {}
    gaps = {g["sample_id"]: g for g in panel["table_audit"]["missing_branches"]}
    numbers = {sid: n for n, sid in enumerate(audit["record_sample_ids"], 2)}
    review = contrast_endpoint_review(panel, audit, endpoints) if endpoints is not None else None
    for sid in sorted({entry["sample_id"] for entry in audit["added"]}):
        gap = gaps[sid]
        forecast = forecasts.get(sid)
        values = {k: layer[sid] for k, layer in labels.items() if sid in layer}
        row = returns[sid] = dict(
            sample_id=sid, material_id=gap["material_id"], reaction_context=gap["reaction_context"],
            csv_record_number=numbers[sid], previous_record_number=gap["csv_record_number"],
            label_columns=values, missing_layers=sorted(labels.keys() - values.keys()),
        )
        if review:
            row.update(review["rows"][sid])
            if row["excluded_layers"]:
                continue
        if row["missing_layers"]:
            row.update(status="incomplete_pair")
            continue
        delta = _contrast_delta(values[pair.left], values[pair.right])
        direction = _direction(delta, pair.degeneracy_ev)
        row.update(observed=delta, observed_direction=direction)
        if not forecast:
            row.update(status="no_paired_prior_predictions")
            continue
        row.update(status="compared")
        for key in models:
            pred = forecast[key]
            sign = pred["direction"]
            row[key] = dict(
                prediction=pred["prediction"], direction=sign,
                absolute_error=abs(_contrast_delta(pred["prediction"], delta)),
                direction_check="unresolved" if "unresolved" in (direction, sign) else
                                "match" if sign == direction else "opposite",
            )
    return dict(
        rows=returns, added=audit["added"], retained_count=audit["retained_count"],
        csv_sha256=audit["file_sha256"], reference=source[0].reference, settings_hash=source[0].settings_hash,
        scope="Declared training returns against both saved predictions before refit. Not an independent "
              "test, verified DFT, model selection or a budget adjustment. No labels written.",
    )


def _compare_adsorption_round(panel: JsonDict, base: JsonDict) -> JsonDict:
    """Pair the measured fixed test only, never a changing OOF set or a partial intersection."""
    from chem_compute_ml.grouped_parity import _sparse_points

    delta = panel["adsorption_audit"].get("completion_return", {})
    plan, prior = panel.get("completion", {}), base.get("completion", {})
    shared = ("subject_sha256", "groups", "folds", "test_subjects", "calibration_subjects",
              "features", "objectives", "seed", "trees")
    if (not delta or delta.get("pending") or not prior.get("adsorption_sources")
            or delta["previous_receipt_sha256"] != base["receipt_sha256"]
            or plan.get("previous_receipt_sha256") != base["receipt_sha256"]
            or plan.get("binding_sha256") != prior["binding_sha256"]
            or plan.get("completed") != prior["selected"] or delta["returned_cost"] != prior["planned_cost"]
            or plan["remaining_before_plan"] != prior["remaining_after_plan"]
            or panel["layers"].keys() != base["layers"].keys() or any(panel[k] != base[k] for k in shared)):
        raise ValueError("adsorption_compare_requires_direct_parent_and_fixed_split")
    expected = {(s["sample_id"], k): token for s in prior["selected"] for k, token in s["completion_keys"].items()}
    layers: JsonDict = {}
    for key in sorted(panel["layers"]):
        before, old = saved_layer(base, key, review_only=True)
        after, new = saved_layer(panel, key, review_only=True)
        added = {r.sample_id: r for r in new}
        if (any(before[k] != after[k] for k in ("target", "reference", "fidelity", "settings_hash"))
                or any(added.pop(r.sample_id, None) != r for r in old)):
            raise ValueError("adsorption_compare_changed_prior_label_or_method:" + key)
        for sid, obs in added.items():
            if sid not in base["folds"] or not obs.completion_key or expected.pop((sid, key), None) != obs.completion_key:
                raise ValueError("adsorption_compare_unplanned_observation:" + sid)
        if not before["test_count"] or any(layer["status"] != "evaluated" for layer in (before, after)):
            layers[key] = dict(status="no_paired_evaluation", added_training_ids=sorted(added))
            continue
        if any(before[k] != after[k] for k in ("estimator", "sklearn")):
            raise ValueError("adsorption_compare_estimator_mismatch")
        paired = []
        for source, layer in ((base, before), (panel, after)):
            _sparse_points(source, key, "independent_test")
            paired.append({r["sample_id"]: r for r in layer["test_predictions"]})
        a, b = paired
        if a.keys() != b.keys():
            raise ValueError("adsorption_compare_unpaired_test")
        rows = []
        for sid in sorted(a):
            left, right = a[sid], b[sid]
            if left.get("element") != right.get("element"):
                raise ValueError("adsorption_compare_element_mismatch:" + sid)
            rows.append(dict(
                sample_id=sid, element=left.get("element"), group=left["group"], label=left["label"],
                prediction_before=left["prediction"], prediction_after=right["prediction"],
                error_before=abs(left["label"] - left["prediction"]), error_after=abs(right["label"] - right["prediction"]),
                support_before=left.get("training_element_status"), support_after=right.get("training_element_status"),
            ))
        x, y = (_errors(list(records.values()), None) for records in paired)
        for scores, layer in ((x, before), (y, after)):
            if any(not isclose(scores[k], layer["test"][k], rel_tol=1e-12, abs_tol=1e-14)
                   for k in ("macro_mae", "macro_ridge_mae")):
                raise ValueError("adsorption_compare_metric_mismatch:" + key)
        change = y["macro_mae"] - x["macro_mae"]
        layers[key] = dict(
            status="descriptive", added_training_ids=sorted(added), unit=after["target"]["unit"],
            missing_labels=sorted(set(panel["test_subjects"]) - a.keys()), rows=rows, groups=len(x["groups"]),
            group_mae_before=x["macro_mae"], group_mae_after=y["macro_mae"], group_mae_change=change,
            ridge_group_mae_before=x["macro_ridge_mae"], ridge_group_mae_after=y["macro_ridge_mae"],
            error_direction="unchanged" if isclose(change, 0, abs_tol=1e-14) else "higher" if change > 0 else "lower",
        )
    if expected:
        raise ValueError("adsorption_compare_incomplete_return")
    return dict(
        baseline_receipt_sha256=base["receipt_sha256"], returned_cost=delta["returned_cost"],
        cost_unit=prior["cost_unit"], remaining=plan["remaining_before_plan"], layers=layers,
        scope="Equal group MAE on reused measured test rows only; change = after minus before. "
              "Declared costs, not charges. No fresh validation, causal gain, model selection or authorization.",
    )


def _contrast_baselines(contrast: JsonDict) -> JsonDict:
    """Project saved paired metrics only; layer expansion checks answer a different question."""
    def partition(name: str) -> JsonDict:
        scores = contrast.get(name, {})
        mean = scores.get("macro_training_mean_mae")
        errors = dict(forest=scores.get("macro_mae"), ridge=scores.get("macro_ridge_mae"))
        groups = len(scores.get("groups", {}))
        return dict(
            pairs=scores.get("count"), groups=groups, descriptive_only=groups < 2,
            group_mae_ev=dict(training_mean=mean, **errors),
            excess_over_mean_ev={k: v - mean if v is not None and mean is not None else None
                                 for k, v in errors.items()},
        )

    return dict(
        left=contrast["left"], right=contrast["right"], oof=partition("oof"), test=partition("test"),
        scope="Left minus right; equal weight per declared group. Nonnegative excess means no MAE gain "
              "over the paired training mean. Missing comparisons are not wins. Do not expand on that "
              "basis. For transfer, predeclare new independent material groups, not more sites of the "
              "same metal. Never tune or acquire from test errors. No model selection or authorization.",
    )


def review_sparse_panel(
    panel: JsonDict, balance: AcquisitionBalance | None = None, *, material: str | None = None,
    source: tuple[CsvReference, bytes] | None = None, completion_budget: ContrastCompletionBudget | None = None,
    compare_to: JsonDict | None = None, returns: tuple[ContrastCsv, bytes] | None = None,
    endpoints: dict[tuple[str, str], JsonDict] | None = None,
) -> JsonDict:
    """Review the retained split and budget, never generate a new fit or acquisition."""
    inventory = {}
    for key in panel["layers"]:
        layer, obs = saved_layer(panel, key, review_only=True)
        groups = panel["groups"]
        labels = {r.sample_id for r in obs}
        training = labels.intersection(panel["folds"])
        test = labels.intersection(panel["test_subjects"])
        inventory[key] = dict(
            training_labels=len(training), training_groups=len({groups[s] for s in training}),
            held_out_labels=len(test), held_out_groups=len({groups[s] for s in test}),
            status=layer["status"], reasons=layer["reasons"],
        )
    if not inventory:
        raise ValueError("empty_sparse_panel")
    plan = panel.get("completion")
    retained = None
    if plan:
        retained = {k: plan[k] for k in (
            "status", "remaining_before_plan", "planned_cost", "remaining_after_plan", "cost_unit", "selected",
        )}
        if "adsorption_sources" in plan:
            retained["adsorption_sources"] = plan["adsorption_sources"]
    completion = _contrast_completion(panel, completion_budget, compare_to) if completion_budget else None
    if completion is not None and source is not None:
        completion["selected_sources"] = _completion_sources(panel, completion, source)
    if completion is not None and compare_to is None and panel.get("energy_contrast", {}).get("rows") is not None:
        completion["direction_review"] = _direction_review(panel, completion)
    adsorption = None
    comparison = None
    if compare_to is not None:
        if "adsorption_audit" in panel:
            adsorption = _compare_adsorption_round(panel, compare_to)
        else:
            comparison = _compare_contrasts(panel, compare_to, completion)
    returned = None
    if returns:
        if completion or balance or material or not panel.get("energy_contrast"):
            raise ValueError("contrast_returns_require_saved_contrast_without_budget")
        returned = _review_returns(panel, comparison, returns, endpoints)
        if comparison is not None:
            comparison["returns"] = returned
    return dict(
        source_receipt_sha256=panel["receipt_sha256"], label_inventory=inventory,
        **({"contrast_returns": returned} if returned is not None and comparison is None else {}),
        **({"contrast_baselines": _contrast_baselines(panel["energy_contrast"])} if panel.get("energy_contrast") else {}),
        **({"contrast_comparison": comparison} if comparison is not None else {}),
        **({"adsorption_comparison": adsorption} if adsorption is not None else {}),
        **({"contrast_review": _review_covered_states(panel, balance)} if balance else {}),
        **({"contrast_completion": completion} if completion else {}),
        **({"contrast_trace": _contrast_trace(panel, material, source)} if material is not None else {}),
        expansion=panel["expansion"], joint_test=panel["joint_test"], needs_labels=panel["needs_labels"],
        retained_plan=retained,
        scope="Review only. Labels can be retained even without an evaluable model. Hold means no model-based "
              "narrowing; any retained selection is for missing measurements only. Not a new budget, validation "
              "or authorization. Declared groups and observation pins checked; original calculation files not reread.",
    )


def saved_layer_model(panel: JsonDict, key: str, expected: str) -> tuple[JsonDict, JsonDict]:
    """Match retained label identities, not an unarchived original training table."""
    layer, obs = saved_layer(panel, key)
    artifact = layer.get("artifact")
    if not isinstance(artifact, dict) or artifact.get("format") != "grouped_rf_json_v1":
        raise ValueError("saved_sparse_layer_requires_export_model:" + key)
    if layer.get("artifact_sha256") != expected or digest(artifact) != expected:
        raise ValueError("artifact_digest_mismatch")
    version = artifact["dataset_version"]
    train = {r.sample_id for r in obs if r.sample_id in panel["folds"]}
    groups = panel["groups"]
    measured = {groups[sid] for sid in train}
    seen = {sid for sid, group in groups.items() if sid not in panel["folds"] or group in measured}
    if (
        artifact["features"] != panel["features"] or artifact["target"] != layer["target"]
        or artifact["request_sha256"] != layer["request_sha256"]
        or artifact["label_context"] != dict(reference=layer["reference"], settings_hash=layer["settings_hash"])
        or set(artifact["seen"]["sample_id"]) != seen
    ):
        raise ValueError("saved_sparse_model_layer_mismatch:" + key)
    # Only calibrated fits included their calibration and test rows in the
    # original label binding. Exclusion evidence covers all observations.
    fitted = {r.sample_id: r.label_evidence.model_dump(mode="json") for r in obs
              if "train" in version["partitions"] or r.sample_id in train}
    evidence = artifact["label_provenance"]
    if (
        digest(fitted) != evidence["binding_sha256"]
        or any((r.label_evidence.kind, r.label_evidence.method) != (evidence["kind"], evidence["method"]) for r in obs)
        or artifact["label_observation_sha256"] != sorted(
            digest([r.label_evidence.artifact_sha256, r.label_evidence.observation_id]) for r in obs
        )
    ):
        raise ValueError("saved_sparse_label_evidence_mismatch:" + key)
    return artifact, dict(
        layer=key, fidelity=layer["fidelity"], panel_sha256=panel["receipt_sha256"],
        unevaluated_layers=sorted(k for k, v in panel["layers"].items() if v["status"] == "not_evaluable"),
        expansion_decision=panel["expansion"]["decision"],
        subject_sha256=panel["subject_sha256"], training_request_sha256=layer["request_sha256"],
        dataset_sha256=version["sha256"], partitions=version["partitions"], label_context=artifact["label_context"],
        label_provenance=evidence, refitted=False, original_label_sources_reread=False,
        scope="Stored model, panel membership and label evidence only. Training inputs not reconstructed.",
    )


def _facet_review(rows: dict[str, JsonDict]) -> list[JsonDict]:
    """Identify within-material order reversals, not a ranking or a job list."""
    def order(directions: set[str | None]) -> str:
        if {"left_lower", "right_lower"} <= directions:
            return "switch"
        if None in directions:
            return "unscored"
        return "unresolved" if "unresolved" in directions else "same_order"

    grouped: dict[tuple[str, str | None, str, str, str, str], list[JsonDict]] = defaultdict(list)
    for row in rows.values():
        ctx = row["reaction_context"]
        key = (row["material_id"], row["element"], row["split"], ctx["site"], ctx["conditions"],
               ctx["stoichiometric_basis"])
        grouped[key].append(row)

    review = []
    for (material, element, split, site, conditions, basis), members in grouped.items():
        facets: dict[str, list[str]] = defaultdict(list)
        for row in members:
            facets[row["reaction_context"]["facet"]].append(row["sample_id"])
        if len(facets) < 2:
            continue

        observed, predicted = (
            order({row.get(field) for row in members}) if len(facets) == len(members)
            else "ambiguous_facet_replicates"
            for field in ("observed_direction", "predicted_direction")
        )
        wrong = [row["sample_id"] for row in members if
                 {row["observed_direction"], row.get("predicted_direction")} == {"left_lower", "right_lower"}]
        if observed == predicted == "same_order" and not wrong:
            continue
        review.append(dict(
            material_id=material, element=element, split=split, site=site, conditions=conditions,
            stoichiometric_basis=basis, facet_sample_ids=dict(facets), observed=observed,
            predicted=predicted, opposite_sample_ids=wrong,
        ))
    return review


def _energy_contrast(
    contrast: EnergyContrast, subjects: list[SparseSubject], layers: dict[str, JsonDict],
    labels: dict[str, dict[str, SparseObservation]], groups: dict[str, str], paired_csv: bool,
) -> JsonDict:
    """Score fixed left-minus-right contrasts, never fit or choose a branch here."""
    left, right = contrast.left, contrast.right
    a, b = layers[left], layers[right]
    reasons = [key + "_mismatch" for key in ("settings_hash", "reference", "fidelity")
               if a[key] != b[key]]
    if not a.get("energy_kind") or a.get("energy_kind") != b.get("energy_kind"):
        reasons.append("missing_or_different_energy_kind")
    if a["target"]["unit"] != "eV" or b["target"]["unit"] != "eV":
        reasons.append("requires_eV")
    indexes = {
        key: {r["sample_id"]: r for part in ("oof_predictions", "test_predictions")
              for r in layers[key].get(part, [])}
        for key in (left, right)
    }
    paired: dict[str, list[JsonDict]] = {"train": [], "test": []}
    excluded: dict[str, list[str]] = {}
    observations: dict[str, JsonDict] = {}
    unlabelled: dict[str, JsonDict] = {}

    for subject in subjects:
        sid = subject.sample_id
        first, second = labels[left].get(sid), labels[right].get(sid)
        if first is None or second is None:
            excluded[sid] = ["missing:" + key for key in (left, right) if sid not in labels[key]]
            if paired_csv and first is None and second is None:
                if subject.split != "train":
                    unlabelled[sid] = dict(unscored="reserved_" + subject.split)
                    continue
                missing = [k for k in (left, right) if sid not in layers[k].get("unlabelled", {})]
                if missing or reasons:
                    unlabelled[sid] = dict(unscored="unavailable_contrast", missing_layers=missing, reasons=reasons)
                    continue
                branches = {k: layers[k]["unlabelled"][sid] for k in (left, right)}
                forest = _contrast_delta(branches[left]["prediction"], branches[right]["prediction"])
                linear = _contrast_delta(branches[left]["ridge_prediction"], branches[right]["ridge_prediction"])
                unlabelled[sid] = dict(
                    material_id=subject.material_id, element=subject.element, split=subject.split,
                    reaction_context=subject.reaction_context.model_dump() if subject.reaction_context else None,
                    branches=branches, prediction=forest, predicted_direction=_direction(forest, contrast.degeneracy_ev),
                    ridge_prediction=linear, ridge_direction=_direction(linear, contrast.degeneracy_ev),
                    scope="Training-only estimates, not observations. Numeric range does not imply element "
                          "support. Neither agreement nor point signs validate kinetics or selectivity.",
                )
            continue
        issues = reasons.copy()
        x, y = first.label_evidence, second.label_evidence
        if (x.kind, x.method) != (y.kind, y.method):
            issues.append("method_mismatch")
        if (x.artifact_sha256, x.observation_id) == (y.artifact_sha256, y.observation_id):
            issues.append("same_observation")
        issues.extend(_context_issues(first, second))
        if issues:
            excluded[sid] = issues
            continue
        assert first.reaction_context is not None  # _context_issues checked both branches
        delta = _contrast_delta(first.label, second.label)
        point: JsonDict = dict(sample_id=sid, material_id=subject.material_id, parent_id=subject.parent_id,
                     group=groups[sid], split=subject.split, label=delta, observed_direction=_direction(delta, contrast.degeneracy_ev))
        point.update(element=subject.element, reaction_context=first.reaction_context.model_dump())
        observations[sid] = point
        if subject.split == "calibration":
            point["unscored"] = "reserved_calibration"
            continue
        p, q = indexes[left].get(sid), indexes[right].get(sid)
        if p is None or q is None:
            point["unscored"] = "missing_layer_prediction"
            continue
        if p["group"] != q["group"] or p.get("fold") != q.get("fold"):
            raise ValueError("sparse_contrast_partition_mismatch")
        if subject.split == "train":
            point["fold"] = p["fold"]
        for name in ("prediction", "baseline_prediction", "ridge_prediction"):
            point[name] = _contrast_delta(p[name], q[name])
        point.update(predicted_direction=_direction(point["prediction"], contrast.degeneracy_ev), residual=point["prediction"] - delta,
                     outside_features=sorted(set(p["outside_features"]) | set(q["outside_features"])))
        if contrast.include_ridge_equations:
            point.update(ridge_direction=_direction(point["ridge_prediction"], contrast.degeneracy_ev),
                         ridge_residual=point["ridge_prediction"] - delta)
        paired[subject.split].append(point)

    if unlabelled and paired["train"]:
        mean = fmean(r["label"] for r in paired["train"])
        for estimate in unlabelled.values():
            if "prediction" in estimate:
                estimate["training_mean_prediction"] = mean

    def summary(rows: list[JsonDict]) -> JsonDict:
        report = _errors(rows, None)
        if contrast.include_ridge_equations and rows:
            # Use only paired training deltas. With missing branches this is
            # not the difference between two independently computed means.
            for group, stats in report["groups"].items():
                train = [r["label"] for r in paired["train"] if r["group"] != group]
                if not train:
                    continue
                baseline = fmean(train)
                held = [r for r in rows if r["group"] == group]
                for point in held:
                    point["training_mean_prediction"] = baseline
                stats["training_mean_mae"] = fmean(abs(r["label"] - baseline) for r in held)
            scores = [g["training_mean_mae"] for g in report["groups"].values() if "training_mean_mae" in g]
            report["macro_training_mean_mae"] = fmean(scores) if len(scores) == len(report["groups"]) else None
        decisive = [r for r in rows if "unresolved" not in (r["observed_direction"], r["predicted_direction"])]
        return dict(**report, decisive=len(decisive), unresolved=len(rows) - len(decisive),
                    opposite=sum(r["observed_direction"] != r["predicted_direction"] for r in decisive),
                    descriptive_only=len(report["groups"]) < 2)

    return dict(
        **contrast.model_dump(), operation="left_minus_right", unit="eV", incompatibilities=reasons,
        status="paired" if observations else "no_compatible_pairs",
        facet_review=_facet_review(observations),
        **({"unlabelled_predictions": unlabelled} if unlabelled else {}),
        rows=observations, excluded=excluded, oof=summary(paired["train"]), test=summary(paired["test"]),
        scope="Differences of separately fitted layer predictions, training medians and ridge baselines. "
              "Shared declared context only; balance not verified. Facet review flags switches, sign errors "
              "and uncertain comparisons among paired samples only; not a new budget or job list. "
              "Not rates, activity or selectivity.",
    )


def _contrast_equations(
    comparison: JsonDict, left: JsonDict, right: JsonDict, features: list[JsonDict], vectors: dict[str, list[float]],
) -> JsonDict:
    """Subtract raw-unit coefficients only after each layer has removed its own training-fold scaling."""
    import numpy as np

    grouped: dict[str, list[JsonDict]] = defaultdict(list)
    for row in comparison["rows"].values():
        if "ridge_prediction" in row:
            partition = f"fold:{row['fold']}" if row["split"] == "train" else "test"
            row["ridge_inputs"] = vectors[row["sample_id"]]
            row["training_element_status"] = {}
            grouped[partition].append(row)
    partitions: dict[str, JsonDict] = {}
    for partition, records in grouped.items():
        a, b = left["ridge_equations"][partition], right["ridge_equations"][partition]
        bounds = {}
        for layer in (left, right):
            train = [r for r in layer["oof_predictions"] if partition != f"fold:{r['fold']}"]
            inputs = np.asarray([vectors[r["sample_id"]] for r in train])
            bounds[layer["key"]] = [inputs.min(axis=0).tolist(), inputs.max(axis=0).tolist()]
            states = training_element_states(r["element"] for r in train)
            for point in records:
                point["training_element_status"][layer["key"]] = states.get(point["element"], "unknown")
        partitions[partition] = dict(
            status="unstable_raw_basis", training_bounds=bounds,
            design_status={layer["key"]: layer["ridge_equations"][partition]["training_design"]["status"]
                           for layer in (left, right)},
        )
        if a["status"] != "checked" or b["status"] != "checked":
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            slopes = np.asarray(a["slopes"]) - b["slopes"]
            intercept = a["intercept"] - b["intercept"]
            replay = np.asarray([vectors[r["sample_id"]] for r in records]) @ slopes + intercept
        expected = [r["ridge_prediction"] for r in records]
        if np.isfinite(replay).all() and np.allclose(replay, expected, rtol=1e-10, atol=1e-12):
            partitions[partition].update(status="checked", intercept=intercept, slopes=slopes.tolist(),
                                         checked_rows=len(records))
    return dict(
        partitions=partitions, intercept_unit="eV",
        columns=[dict(name=f["name"], input_unit=f["unit"], slope_unit=f"eV/({f['unit']})") for f in features],
        scope="Ridge difference: intercept + sum(slopes * ridge_inputs). Per-layer [min,max] in column order; "
              "in range does not imply element support. Training mean uses only paired in-fold differences. "
              "Check each layer training_design: centered scaled training features only, not penalty rows. "
              "Rank deficiency means individual slopes cannot be isolated from these data. Checked means "
              "numerical replay only; even full rank does not establish stability or causal effects.",
    )
