"""Bounded local MLP operations and verification of their JSON receipts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections.abc import Callable
from contextlib import contextmanager, suppress
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from time import perf_counter, sleep
from typing import Annotated, Literal

from chem_compute_core.engine_worker import worker_artifact_read_root, worker_local_input
from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
from chem_compute_core.runtime_support import JsonDict
from pydantic import Field, field_validator, model_validator

from chem_compute_ml import mlp_sevennet
from chem_compute_ml.mlp_aimd import (
    DISAGREEMENT_VERSION,
    FORCE_SCORING_CONVENTION,
    AimdFrameBinding,
    LocalRelabel,
    RelabelBudget,
    feedback_report,
    import_aimd_labels,
    plan_relabel_candidates,
    relabel_extxyz,
)
from chem_compute_ml.mlp_calibration import ForceCalibration
from chem_compute_ml.mlp_dataset import (
    MAX_DATASET_BYTES,
    dataset_bucket,
    dataset_publication_missing,
    dataset_quality,
    read_dataset_identities,
    read_dataset_shards,
    relabel_dataset_identity,
    revise_published_dataset,
)
from chem_compute_ml.mlp_dynamics import (
    DynamicsRequest,
    RelaxationSettings,
    relax_mlp_geometry,
    run_mlp_dynamics,
    trajectory_segment_extxyz,
)
from chem_compute_ml.mlp_fitting import (
    MODEL_VERSION,
    TRAINING_RECOVERY,
    FitRequest,
    FitSettings,
    GenerationTolerance,
    PotentialArtifact,
    _failure,
    fit_mlp,
    score_mlp_frames,
    validate_mlp,
)
from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    FrameBinding,
    GroupName,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    MlpLabeledFrame,
    Name,
    digest,
    geometry_key,
    json_bytes,
    labeled_frames_from_extxyz,
    mace_label_extxyz,
    review_extxyz_labels,
)
from chem_compute_ml.mlp_neb import VERSION as NEB_VERSION
from chem_compute_ml.mlp_neb import NebRequest, run_mlp_neb
from chem_compute_ml.mlp_registered import (
    RegisteredMlpModel,
    registered_binding,
    run_registered_relaxation,
    run_registered_segment,
)
from chem_compute_ml.mlp_relaxation_seed import (
    GeometryLimits,
    SeedPreview,
    holdout_preview,
    relaxation_seed,
    review_endpoint,
    review_first_force,
)

VERSION = "chem.compute.ml.mlp-workflow.v1"
OPERATION_REVISION = 14
AIMD_IMPORT_REVISION = 19
GENERATION_COMPARISON_REVISION = 3
MAX_ARTIFACT_BYTES = 24_000_000
MAX_CACHED_INSPECTION_BYTES = 1_048_576
FORCE_PAGE_LIMIT = 16
FORCE_PAGE_BYTES = 200_000
FORCE_INDEX_VERSION = "chem.compute.ml.mlp-force-index.v1"


class FileRef(MlpInput):
    path: Name
    sha256: SHA256


class ModelRef(MlpInput):
    receipt: FileRef
    model_sha256: SHA256


class InferenceModelRef(ModelRef):
    force_comparison: FileRef | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description=(
            "Optional validate receipt comparing successive fits on the same holdout. "
            "Requires a declared force tolerance and a complete comparison. The fitted model "
            "must match generation_comparison.force_handoff.model_sha256."
        ),
    )


class ImportRef(FileRef):
    splits: tuple[Literal["train", "validation", "test"], ...] = Field(
        default=("train", "validation", "test"),
        min_length=1,
        max_length=3,
    )

    def file_ref(self):
        return FileRef(path=self.path, sha256=self.sha256)

    @field_validator("splits")
    @classmethod
    def _ordered_splits(cls, values):
        return tuple(sorted(set(values)))


class AseLabelFile(FileRef):
    select_by_source_index: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description="Read only the bound, strictly increasing zero-based source_frame_index values from the pinned file.",
    )
    bindings: tuple[FrameBinding, ...] = Field(min_length=1, max_length=128)

    def file_ref(self):
        return FileRef(path=self.path, sha256=self.sha256)


class FrameSet(MlpInput):
    inline: tuple[MlpLabeledFrame, ...] = Field(default=(), max_length=128)
    imports: tuple[ImportRef, ...] = Field(default=(), max_length=16)
    ase_labels: tuple[AseLabelFile, ...] = Field(
        default=(), max_length=16, exclude_if=lambda value: not value,
        description="Pinned ASE extxyz label files, one partition per file, with ordered provenance.",
    )
    dataset: FileRef | None = None
    frame_ids: tuple[Name, ...] = Field(default=(), max_length=128)

    @field_validator("imports")
    @classmethod
    def _unique_imports(cls, values):
        return tuple(dict.fromkeys(values))

    @model_validator(mode="after")
    def _dataset_selection(self):
        if bool(self.frame_ids) != (self.dataset is not None):
            raise ValueError("dataset and frame_ids are required together")
        if self.dataset and (
            self.imports or self.inline or self.ase_labels
            or len(set(self.frame_ids)) != len(self.frame_ids)
        ):
            raise ValueError("select unique frame_ids without inline frames or imports")
        return self


class ReviseDatasetOperation(MlpInput):
    operation: Literal["revise_dataset"]
    frames: FrameSet = Field(default_factory=FrameSet)
    previous: FileRef | None = None
    expected_labels: dict[Name, SHA256] = Field(default_factory=dict, max_length=128)
    remove: tuple[Name, ...] = Field(default=(), max_length=128)

    @field_validator("remove")
    @classmethod
    def _unique_removals(cls, rows):
        if len(set(rows)) != len(rows):
            raise ValueError("duplicate dataset removals")
        return rows


class FitOperation(MlpInput):
    operation: Literal["fit"]
    frames: FrameSet
    settings: FitSettings
    initial: ModelRef | None = None
    independent_holdouts: tuple[FileRef, ...] = Field(default=(), max_length=8)
    checkpoint_every_epochs: Annotated[int, Field(strict=True, ge=1, le=100)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Local CPU. Publish Adam and RNG state at this epoch interval and at the final epoch.",
    )
    checkpoint_every_steps: Annotated[int, Field(strict=True, ge=1, le=2048)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Publish optimizer, scheduler, RNG and sample cursor after this many updates.",
    )

    @model_validator(mode="after")
    def _checkpoint_cadence(self):
        if self.checkpoint_every_epochs is not None and self.checkpoint_every_steps is not None:
            raise ValueError("choose one optimizer checkpoint cadence")
        return self


class EvaluateOperation(MlpInput):
    operation: Literal["validate"]
    frames: FrameSet
    model: ModelRef
    previous_evaluation: FileRef | None = None
    regression_tolerance: GenerationTolerance | None = None
    force_calibration: ForceCalibration | None = None

    @model_validator(mode="after")
    def _tolerance_needs_previous(self):
        if self.regression_tolerance is not None and self.previous_evaluation is None:
            raise ValueError("regression_tolerance requires previous_evaluation")
        return self


class ScoreOperation(MlpInput):
    operation: Literal["score"]
    geometries: tuple[MlpGeometry, ...] = Field(default=(), max_length=128)
    model: InferenceModelRef
    electronic_state: MlpElectronicState | None = None
    trajectory_frame: TrajectoryFrameRef | None = None

    @model_validator(mode="after")
    def _validate_source(self):
        if bool(self.geometries) == (self.trajectory_frame is not None):
            raise ValueError("provide either geometries or trajectory_frame")
        return self


class TrajectoryFrameRef(MlpInput):
    receipt: FileRef
    step: Annotated[int, Field(strict=True, ge=0, le=2000)]


class DynamicsOperation(MlpInput):
    operation: Literal["dynamics"]
    settings: DynamicsRequest
    model: InferenceModelRef | RegisteredMlpModel
    steps: Annotated[int, Field(strict=True, ge=1, le=500)]
    previous: FileRef | None = None
    restart_mode: Literal["continue", "fork"] = "continue"

    @model_validator(mode="after")
    def _fork_needs_previous(self):
        if self.restart_mode == "fork" and self.previous is None:
            raise ValueError("fork requires previous")
        return self


class NebOperation(MlpInput):
    operation: Literal["neb"]
    settings: NebRequest
    model: InferenceModelRef | RegisteredMlpModel
    steps: Annotated[int, Field(strict=True, ge=1, le=100)] | None = None
    previous: FileRef | None = None


class RelaxOperation(MlpInput):
    operation: Literal["relax"]
    settings: RelaxationSettings
    model: InferenceModelRef | RegisteredMlpModel


class AimdEventRef(MlpInput):
    selection: FileRef
    parent_id: GroupName
    trajectory_id: GroupName
    electronic_state: MlpElectronicState
    metal_group: GroupName | None = None
    rotation_group: GroupName | None = None


class PlanOperation(MlpInput):
    operation: Literal["plan_relabel"]
    segments: tuple[FileRef, ...] = Field(default=(), max_length=8)
    neb_paths: tuple[FileRef, ...] = Field(
        default=(), max_length=4, exclude_if=lambda value: not value,
    )
    budget: RelabelBudget
    previous_plans: tuple[FileRef, ...] = Field(default=(), max_length=8)
    known_labels: tuple[FileRef, ...] = Field(default=(), max_length=8)
    known_datasets: tuple[FileRef, ...] = Field(default=(), max_length=2)
    protected_models: tuple[ModelRef, ...] = Field(default=(), max_length=8)
    comparison_models: tuple[ModelRef, ...] | None = Field(default=None, min_length=2, max_length=4)
    local: LocalRelabel | None = None
    aimd_events: tuple[AimdEventRef, ...] = Field(default=(), max_length=8)
    max_event_candidates: Annotated[int, Field(strict=True, ge=1, le=128)] | None = None
    reuse_scoring: FileRef | None = None
    scoring_sources: tuple[FileRef, ...] = Field(default=(), max_length=4)
    isolate_model_failures: bool = False
    retry_feedback: FileRef | None = None

    @model_validator(mode="after")
    def _local_needs_models(self):
        if not self.segments and not self.neb_paths:
            raise ValueError("plan_relabel_requires_dynamics_or_neb_path")
        if self.local is not None and not self.comparison_models:
            raise ValueError("local relabel windows require comparison_models")
        if self.aimd_events and (self.local is None or self.max_event_candidates is None):
            raise ValueError("aimd_events require local and max_event_candidates")
        if self.retry_feedback is not None and not self.previous_plans:
            raise ValueError("retry_feedback requires previous_plans")
        if (
            self.reuse_scoring is not None or self.scoring_sources or self.isolate_model_failures
        ) and not self.comparison_models:
            raise ValueError("reuse_scoring requires comparison_models")
        return self


class SinglePointFeedback(MlpInput):
    method_ref: Name
    energy_kind: Literal["potential_ev", "electronic_free_energy_ev"]
    labels: tuple[FileRef, ...] = Field(
        min_length=1, max_length=128,
        description="Pinned result JSON objects from md_analysis_aimd operation=label.",
    )


class AimdOperation(MlpInput):
    operation: Literal["import_aimd"]
    report: FileRef | None = Field(default=None, exclude_if=lambda value: value is None)
    bindings: tuple[AimdFrameBinding, ...] = Field(max_length=128)
    energy_reference: Name
    feedback_plan: FileRef | None = None
    previous_import: FileRef | None = None
    single_point_feedback: SinglePointFeedback | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _label_source(self):
        if (self.report is None) == (self.single_point_feedback is None):
            raise ValueError("provide a report or single_point_feedback")
        if self.single_point_feedback is not None and self.feedback_plan is None:
            raise ValueError("single_point_feedback requires a pinned feedback_plan")
        return self


class ExtxyzPredictionFile(FileRef):
    """Transferred predictions. The model digest is a declaration, not a model load."""

    model_sha256: SHA256
    energy_reference: GroupName
    energy_kind: Literal["total_energy", "free_energy", "sigma_zero_energy"]
    columns: Literal["ase", "MACE"]


class SavedEvaluation(MlpInput):
    evaluation_receipt: FileRef = Field(description="Existing validate or fit receipt. No inference or training.")


PredictionInput = SavedEvaluation | ExtxyzPredictionFile | Annotated[
    tuple[ExtxyzPredictionFile, ...], Field(min_length=1, max_length=64)
]


class InspectOperation(MlpInput):
    operation: Literal["inspect"]
    receipt: FileRef
    section: Literal[
        "summary",
        "artifact",
        "checkpoint",
        "path",
        "frames",
        "records",
        "relabel_candidates",
        "validation_records",
        "evaluation_metrics",
        "generation_comparison",
        "generation_trajectories",
        "label_audit",
        "dataset_labels",
        "dataset_quality",
        "dataset_diff",
        "dataset_export",
        "dataset_mace_extxyz",
        "dataset_prediction_extxyz",
        "dataset_prediction_errors",
        "dataset_prediction_summary",
        "force_calibration_strata",
        "calibration_stratum_coverage",
        "manifest",
        "manifest_frames",
        "scoring_forces",
        "trajectory_extxyz",
        "relaxation_seed",
        "candidates_extxyz",
        "relabel_extxyz",
        "relabel_resume",
        "neb_path",
        "neb_candidates",
    ] = Field(default="summary", description=(
        "For a plan_relabel or bound import_aimd receipt use relabel_resume. "
        "Check other branches, supply a new budget to plan_inputs and only pass "
        "retry_feedback_for_review as retry_feedback after confirming release."
    ))
    offset: Annotated[int, Field(strict=True, ge=0)] = 0
    limit: Annotated[int, Field(strict=True, ge=1, le=128)] = 20
    dataset_split: Literal["train", "validation", "test"] | None = None
    compare_dataset: FileRef | None = None
    ase_label_file: FileRef | None = Field(
        default=None, description="Recheck this export page against its pinned original ExtXYZ file.",
    )
    frame_ids: tuple[Name, ...] | None = Field(
        default=None, min_length=1, max_length=128,
        description="Unique IDs in export order. One split, for label exports or label-free prediction pages and their errors.",
    )
    seed_preview: SeedPreview | None = None
    include_force_review: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    export_format: Literal["csv"] | None = None
    predictions: PredictionInput | None = None
    baseline: PredictionInput | None = None

    @model_validator(mode="after")
    def _dataset_options(self):
        if self.ase_label_file and (
            self.section not in {"dataset_export", "dataset_mace_extxyz"} or self.dataset_split is None
        ):
            raise ValueError("ase_label_file requires a named split and a label export")
        if self.section == "dataset_quality" and self.offset:
            raise ValueError("dataset_quality scans all active frames; limit controls training peaks only")
        if self.frame_ids is not None and (
            self.section not in {
                "dataset_export", "dataset_mace_extxyz", "dataset_prediction_extxyz", "dataset_prediction_errors",
            }
            or self.dataset_split is None or len(set(self.frame_ids)) != len(self.frame_ids)
        ):
            raise ValueError("frame_ids requires unique IDs for a single-split export or prediction page")
        if self.include_force_review and self.section != "relaxation_seed":
            raise ValueError("include_force_review requires relaxation_seed")
        if self.seed_preview is not None and self.section != "relaxation_seed" and (
            self.section != "dataset_prediction_extxyz" or not self.frame_ids or self.seed_preview.task_family != "static"
        ):
            raise ValueError("holdout previews require dataset_prediction_extxyz, frame_ids and static")
        if (self.compare_dataset is not None) != (self.section == "dataset_diff"):
            raise ValueError("compare_dataset is required only for dataset_diff")
        score = self.section in {"dataset_prediction_errors", "dataset_prediction_summary"}
        if self.export_format and not score:
            raise ValueError("export_format requires prediction summary or errors")
        if (self.predictions is not None) != score or (
            self.baseline is not None and self.predictions is None
        ):
            raise ValueError("predictions are required only for prediction errors or summary")
        if self.section != "dataset_prediction_summary" and (
            isinstance(self.predictions, (tuple, SavedEvaluation)) or isinstance(self.baseline, (tuple, SavedEvaluation))
        ):
            raise ValueError("saved evaluations and multiple files require dataset_prediction_summary")
        if self.section == "dataset_prediction_summary" and self.offset:
            raise ValueError("prediction summary requires the entire split, not a page")
        if score or self.section == "dataset_prediction_extxyz":
            if self.dataset_split not in ("validation", "test"):
                raise ValueError("prediction comparison requires validation or test")
            return self
        if self.dataset_split is not None and self.section not in {
            "dataset_labels", "dataset_diff", "dataset_export", "dataset_mace_extxyz"
        }:
            raise ValueError("dataset_split requires a dataset section")
        if self.section == "dataset_mace_extxyz" and self.dataset_split is None:
            raise ValueError("dataset_mace_extxyz requires dataset_split")
        return self


Operation = Annotated[
    FitOperation
    | EvaluateOperation
    | ScoreOperation
    | DynamicsOperation
    | NebOperation
    | RelaxOperation
    | PlanOperation
    | AimdOperation
    | ReviseDatasetOperation,
    Field(discriminator="operation"),
]


class MlpWorkflowRequest(MlpInput):
    project_root: Name
    artifact_read_root: Name | None = None
    output_dir: Name
    compact: bool = True
    publish_scoring_pages: bool = False
    training_checkpoint_sha256: SHA256 | None = None
    optimizer_resume: FileRef | None = Field(
        default=None,
        description=(
            "Pin a step checkpoint of this fit inside the evidence read scope. "
            "For rollback, use an earlier verified checkpoint and a fresh output directory."
        ),
    )
    request: Operation


class RelaxationEntry(MlpInput):
    sample_id: GroupName
    receipt: FileRef | None
    expected_initial_structure_sha256: SHA256 | None = None
    first_force_receipt: FileRef | None = Field(
        default=None, description="Pinned vasp_diagnose_convergence result or trajectory_health with first_force_reference.",
    )


class ReviewRelaxations(MlpInput):
    operation: Literal["review_relaxations"]
    samples: tuple[RelaxationEntry, ...] = Field(min_length=1, max_length=64)
    limits: GeometryLimits
    seed_preview: SeedPreview | None = None
    include_force_review: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)


class MlpReadRequest(MlpInput):
    project_root: Name
    artifact_read_root: Name | None = None
    cold_read: bool = False
    scoring_index: FileRef | None = None
    request: Annotated[InspectOperation | ReviewRelaxations, Field(discriminator="operation")]


def _file_sha(data):
    return hashlib.sha256(data).hexdigest()


def _receipt_bytes(result, **metadata):
    encoded = json_bytes(result)
    fields = dict(version=VERSION, result_sha256=_file_sha(encoded), **metadata)
    # Reuse the canonical result bytes for both the checksum and the receipt.
    items = [(json_bytes(key), json_bytes(value)) for key, value in fields.items()]
    items.append((b'"result"', encoded))
    pieces = [b"{"]
    for key, value in sorted(items):
        pieces.extend((key, b":", value, b","))
    pieces[-1] = b"}"
    return b"".join(pieces)


def _json_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise MlpError("duplicate_mlp_json_key")
    return value


def _decode(data):
    try:
        return json.loads(
            data.decode("utf-8"), object_pairs_hook=_json_object, parse_constant=_invalid_constant
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise MlpError("invalid_mlp_json") from exc


def _invalid_constant(value):
    raise MlpError("nonfinite_mlp_json", value)


def _read_ref(project, scope, reference, *, max_bytes=MAX_ARTIFACT_BYTES, resume_role=None):
    dependency = dict(role=resume_role, expected=reference.model_dump(mode="json")) if resume_role else None
    try:
        path = worker_local_input(reference.path, project_root=project, artifact_read_root=scope)
    except ValueError as exc:
        if str(exc) == "explicit_existing_local_file_required":
            raise MlpError("mlp_source_file_required", dependency) from exc
        raise
    with PinnedOutputDirectory(path.parent) as directory:
        raw, _ = directory.read_bytes(path.name, max_bytes=max_bytes)
    if _file_sha(raw) != reference.sha256:
        raise MlpError("mlp_source_digest_mismatch", dependency or path.name)
    return raw


def _result_envelope(data, expected_operation=None, request_sha256=None):
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise MlpError("mlp_receipt_version_mismatch")
    if expected_operation is not None and data.get("operation") != expected_operation:
        raise MlpError("mlp_receipt_operation_mismatch", expected_operation)
    if request_sha256 is not None and data.get("request_sha256") != request_sha256:
        raise MlpError("mlp_cached_request_mismatch")
    if digest(data["result"]) != data.get("result_sha256"):
        raise MlpError("mlp_receipt_result_digest_mismatch")
    return data["result"]


@lru_cache(maxsize=4)
def _inspection_document(raw):
    envelope = _decode(raw)
    return envelope, _result_envelope(envelope)


def _source_refs(operation):
    yield from (event.selection for event in getattr(operation, "aimd_events", ()))
    if isinstance(operation, AimdOperation) and operation.single_point_feedback is not None:
        yield from operation.single_point_feedback.labels
    for key in (
        "report",
        "previous",
        "feedback_plan",
        "previous_import",
        "previous_evaluation",
        "reuse_scoring",
        "retry_feedback",
    ):
        reference = getattr(operation, key, None)
        if reference is not None:
            yield reference
    for key in ("model", "initial"):
        model = getattr(operation, key, None)
        if isinstance(model, ModelRef):
            yield model.receipt
            if isinstance(model, InferenceModelRef) and model.force_comparison is not None:
                yield model.force_comparison
    yield from getattr(operation, "neb_paths", ())
    frames = getattr(operation, "frames", None)
    if frames is not None:
        if frames.dataset is not None:
            yield frames.dataset
        yield from (reference.file_ref() for reference in frames.imports)
        yield from (reference.file_ref() for reference in frames.ase_labels)
    yield from getattr(operation, "segments", ())
    yield from getattr(operation, "previous_plans", ())
    yield from getattr(operation, "independent_holdouts", ())
    yield from getattr(operation, "known_labels", ())
    yield from getattr(operation, "known_datasets", ())
    yield from getattr(operation, "scoring_sources", ())
    yield from (model.receipt for model in getattr(operation, "protected_models", ()))
    yield from (model.receipt for model in (getattr(operation, "comparison_models", None) or ()))
    trajectory_frame = getattr(operation, "trajectory_frame", None)
    if trajectory_frame is not None:
        yield trajectory_frame.receipt


def _model(source, receipts):
    result = _result_envelope(receipts[source.receipt], "fit")
    artifact = result.get("artifact")
    if artifact is None or result.get("model_sha256") != source.model_sha256:
        raise MlpError("mlp_model_provenance_mismatch")
    return artifact, source.model_sha256


def _check_force_handoff(model, envelope):
    evaluation = _result_envelope(envelope, "validate")
    comparison = evaluation.get("generation_comparison", {})
    handoff = comparison.get("force_handoff", {})
    selected = {
        "retain_previous": comparison.get("previous_model_sha256"),
        "candidate_for_review": evaluation.get("model_sha256"),
    }.get(handoff.get("decision"))
    if not selected or handoff.get("model_sha256") != selected:
        raise MlpError("mlp_force_handoff_incomplete")
    if selected != model.model_sha256:
        raise MlpError("mlp_force_handoff_model_mismatch", handoff["decision"])
    return {
        "decision": handoff["decision"],
        "model_sha256": selected,
        "evaluation_sha256": evaluation["evaluation_sha256"],
        "receipt_sha256": model.force_comparison.sha256,
    }


def _plan_force_table(manifest):
    comparison = manifest.get("comparison", {})
    scoring = manifest.get("scoring")
    if (
        comparison.get("scoring_version") != DISAGREEMENT_VERSION
        or comparison.get("force_convention") != FORCE_SCORING_CONVENTION
        or not isinstance(scoring, dict)
        or len(scoring) > 4
        or scoring.keys() != set(comparison["model_sha256"])
    ):
        raise MlpError("mlp_relabel_scoring_provenance_mismatch")
    return scoring


def _force_rows(manifest):
    return [
        {"model_sha256": model, "geometry_sha256": geometry, **prediction}
        for model, entries in sorted(_plan_force_table(manifest).items())
        for geometry, prediction in sorted(entries.items())
    ]


def _publish_scoring_index(directory, manifest, receipt_sha, request_sha):
    from itertools import batched

    written = False

    def publish(name, data, max_bytes):
        nonlocal written
        try:
            existing, _ = directory.read_bytes(name, max_bytes=max_bytes)
        except FileNotFoundError:
            publish_new_bytes(Path(name), data, parent_fd=directory.fd)
            written = True
        else:
            if existing != data:
                raise MlpError("mlp_scoring_page_output_conflict", name)

    rows = _force_rows(manifest)
    blocks = []
    for batch in batched(rows, FORCE_PAGE_LIMIT):
        raw = json_bytes(list(batch))
        if len(raw) > FORCE_PAGE_BYTES:
            raise MlpError("mlp_scoring_page_size_exceeded")
        sha = _file_sha(raw)
        publish(f"mlp-force-page-{sha}.json", raw, FORCE_PAGE_BYTES)
        blocks.append(sha)
    index = json_bytes(
        dict(
            version=FORCE_INDEX_VERSION,
            receipt_sha256=receipt_sha,
            request_sha256=request_sha,
            total=len(rows),
            blocks=blocks,
        )
    )
    sha = _file_sha(index)
    name = f"mlp-force-index-{sha}.json"
    publish(name, index, 4096)
    return {"path": str(directory.path / name), "sha256": sha}, written


def _read_scoring_index(spec, project, scope):
    ref, request = spec.scoring_index, spec.request
    raw = _read_ref(project, scope, ref, max_bytes=4096)
    index = _decode(raw)
    total, blocks = index["total"], index["blocks"]
    if (
        index["version"] != FORCE_INDEX_VERSION
        or index["receipt_sha256"] != request.receipt.sha256
        or type(total) is not int
        or not 0 <= total <= 256
        or not isinstance(blocks, list)
        or len(blocks) != (total + FORCE_PAGE_LIMIT - 1) // FORCE_PAGE_LIMIT
        or any(
            not isinstance(sha, str)
            or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
            for sha in blocks
        )
    ):
        raise MlpError("mlp_scoring_index_binding_mismatch")
    stop = min(total, request.offset + min(request.limit, FORCE_PAGE_LIMIT))
    selected = []
    if stop > request.offset:
        first = request.offset // FORCE_PAGE_LIMIT
        last = (stop - 1) // FORCE_PAGE_LIMIT
        path = worker_local_input(ref.path, project_root=project, artifact_read_root=scope)
        with PinnedOutputDirectory(path.parent) as directory:
            for i in range(first, last + 1):
                sha = blocks[i]
                try:
                    payload, _ = directory.read_bytes(
                        f"mlp-force-page-{sha}.json", max_bytes=FORCE_PAGE_BYTES
                    )
                except FileNotFoundError:
                    return None
                if _file_sha(payload) != sha:
                    return None
                selected.extend(_decode(payload))
        start = request.offset % FORCE_PAGE_LIMIT
        selected = selected[start : start + stop - request.offset]
    return (
        {
            "items": selected,
            "offset": request.offset,
            "total": total,
            "next_offset": stop if stop < total else None,
            "force_convention": FORCE_SCORING_CONVENTION,
        },
        index["request_sha256"],
    )


def _frames(source, receipts, *, minimum=1, maximum=128, dataset_loader=None):
    if source.dataset is not None:
        entries = dataset_loader(source.dataset, source.frame_ids)["entries"]
        rows = []
        for frame_id in source.frame_ids:
            if frame_id not in entries:
                raise MlpError("mlp_dataset_frame_missing", frame_id)
            entry = entries[frame_id]
            if digest(entry["frame"]) != entry["label_sha256"]:
                raise MlpError("mlp_dataset_label_pin_mismatch", frame_id)
            rows.append(entry["frame"])
        return rows
    frames = {}

    def keep(row):
        if frames.setdefault(row["frame_id"], row) != row:
            raise MlpError("mlp_repeated_frame_conflict", row["frame_id"])

    for frame in source.inline:
        keep(frame.model_dump(mode="json"))
    for reference in source.imports:
        imported = _result_envelope(receipts[reference.file_ref()], "import_aimd")
        for row in imported["frames"]:
            if row["split"] in reference.splits:
                keep(row)
    for reference in source.ase_labels:
        raw = receipts[reference.file_ref()]
        for row in labeled_frames_from_extxyz(
            raw.decode("utf-8"), reference.sha256, reference.bindings,
            select_by_source_index=reference.select_by_source_index,
        ):
            keep(row)
    if not minimum <= len(frames) <= maximum:
        raise MlpError("mlp_frame_budget_exceeded")
    return list(frames.values())


def _score_trajectory_frame(reference, receipts, artifact, model_sha, electronic_state):
    segment = _result_envelope(receipts[reference.receipt], "dynamics")
    declared_state = segment["electronic_state"]
    state = None if declared_state is None else MlpElectronicState.model_validate(declared_state)
    if segment["model_sha256"] != model_sha or state != electronic_state:
        raise MlpError("mlp_trajectory_model_or_state_mismatch")
    frame = next(
        (row for row in segment["frames"] if row["step"] == reference.step),
        segment["last_good"] if segment["end_step"] == reference.step else None,
    )
    if frame is None:
        raise MlpError("mlp_trajectory_step_not_saved", reference.step)
    geometry = MlpGeometry.model_validate(frame["geometry"])
    if geometry_key(geometry.to_ase()) != frame["geometry_sha256"]:
        raise MlpError("mlp_trajectory_frame_digest_mismatch")
    scored = score_mlp_frames(artifact, model_sha, [geometry])
    record = next(iter(scored.get("records", ())), {})
    scored["trajectory_frame"] = {
        "step": reference.step,
        "geometry_sha256": frame["geometry_sha256"],
        "run_sha256": segment["run_sha256"],
        "saved_potential_energy_ev": frame["potential_energy_ev"],
        "energy_delta_ev": record["energy_ev"] - frame["potential_energy_ev"]
        if record.get("status") == "ok"
        else None,
    }
    return scored


def _perform(
    operation,
    receipts,
    *,
    runtime=None,
    trained=None,
    on_trained=None,
    snapshot=None,
    on_epoch=None,
    on_step=None,
    dataset_loader=None,
    dataset_identities=None,
    selected_frames=None,
    dataset_holdout=None,
    registered=None,
):
    match operation:
        case AimdOperation():
            manifest = None
            if operation.feedback_plan is not None:
                manifest = _result_envelope(receipts[operation.feedback_plan], "plan_relabel")[
                    "manifest"
                ]
            previous = (
                _result_envelope(receipts[operation.previous_import], "import_aimd")
                if operation.previous_import
                else None
            )
            feedback = operation.single_point_feedback
            report = (
                feedback_report(
                    manifest, [receipts[ref] for ref in feedback.labels],
                    method_ref=feedback.method_ref, energy_kind=feedback.energy_kind,
                )
                if feedback is not None else receipts[operation.report]
            )
            return import_aimd_labels(
                report,
                operation.bindings,
                energy_reference=operation.energy_reference,
                expected_manifest=manifest,
                previous=previous,
                standalone=feedback is not None,
            )
        case FitOperation():
            options = operation.settings.model_dump(mode="json")
            frames = (
                selected_frames
                if selected_frames is not None
                else _frames(operation.frames, receipts)
            )
            request = FitRequest.model_validate(dict(frames=frames, **options))
            if (
                operation.settings.epochs * sum(row.split == "train" for row in request.frames)
                > 2048
            ):
                raise MlpError("mlp_optimizer_step_budget_exceeded")
            initial = _model(operation.initial, receipts) if operation.initial else (None, None)
            holdouts = []
            for reference in operation.independent_holdouts:
                validation = _result_envelope(receipts[reference], "validate")
                if validation.get("model_sha256") != initial[1]:
                    raise MlpError("mlp_holdout_model_mismatch")
                if not validation.get("holdout_identity"):
                    raise MlpError("mlp_holdout_identity_missing")
                holdouts.append(validation["holdout_identity"])
            return fit_mlp(
                request,
                initial_artifact=initial[0],
                initial_sha256=initial[1],
                protected_holdouts=holdouts,
                dataset_holdout=dataset_holdout,
                trained=trained,
                on_trained=on_trained,
                snapshot=snapshot,
                on_epoch=on_epoch,
                on_step=on_step,
            )
        case EvaluateOperation():
            artifact, sha = _model(operation.model, receipts)
            previous = None
            if operation.previous_evaluation is not None:
                previous = _result_envelope(receipts[operation.previous_evaluation], "validate")
                if previous.get("model_sha256") != artifact.get("previous_model_sha256"):
                    raise MlpError("mlp_evaluation_not_previous_generation")
            return validate_mlp(
                artifact,
                sha,
                selected_frames
                if selected_frames is not None
                else _frames(operation.frames, receipts),
                previous=previous,
                tolerance=operation.regression_tolerance,
                calibration=operation.force_calibration,
            )
        case ScoreOperation():
            artifact, sha = _model(operation.model, receipts)
            if (
                operation.electronic_state
                != PotentialArtifact.model_validate(artifact).electronic_state
            ):
                raise MlpError("score_electronic_state_mismatch")
            if operation.trajectory_frame is not None:
                return _score_trajectory_frame(
                    operation.trajectory_frame,
                    receipts,
                    artifact,
                    sha,
                    operation.electronic_state,
                )
            return score_mlp_frames(artifact, sha, operation.geometries)
        case RelaxOperation():
            if registered is not None:
                return run_registered_relaxation(operation, registered)
            return relax_mlp_geometry(operation.settings, *_model(operation.model, receipts))
        case DynamicsOperation():
            previous, previous_sha = None, None
            fork = None
            if operation.previous:
                result = _result_envelope(receipts[operation.previous], "dynamics")
                previous, previous_sha = result["checkpoint"], result["checkpoint_sha256"]
                if digest(previous) != previous_sha:
                    raise MlpError("checkpoint_digest_mismatch")
                if operation.restart_mode == "fork":
                    settings = operation.settings
                    if (
                        settings.trajectory_id == result["trajectory_id"]
                        or settings.parent_id != result["parent_id"]
                        or settings.metal_group != result.get("metal_group")
                        or settings.rotation_group != result.get("rotation_group")
                        or settings.geometry.model_dump(mode="json")
                        != result["last_good"]["geometry"]
                        or (
                            settings.electronic_state.model_dump(mode="json")
                            if settings.electronic_state
                            else None
                        )
                        != result["electronic_state"]
                    ):
                        raise MlpError("mlp_dynamics_fork_identity_mismatch")
                    fork = {
                        "run_sha256": result["run_sha256"],
                        "step": result["end_step"],
                        "checkpoint_sha256": previous_sha,
                        "stop": result["stop"],
                    }
                    previous, previous_sha = None, None
            segment = (
                run_registered_segment(operation, registered, previous, previous_sha)
                if registered is not None else run_mlp_dynamics(
                    operation.settings, *_model(operation.model, receipts),
                    segment_steps=operation.steps, checkpoint=previous, checkpoint_sha256=previous_sha,
                )
            )
            return {**segment, "forked_from": fork} if fork is not None else segment
        case NebOperation():
            previous = None
            previous_sha = None
            if operation.previous is not None:
                previous_result = _result_envelope(receipts[operation.previous], "neb")
                previous = previous_result["checkpoint"]
                previous_sha = previous_result["checkpoint_sha256"]
            if registered is not None:
                return run_registered_segment(operation, registered, previous, previous_sha)
            return run_mlp_neb(
                operation.settings,
                *_model(operation.model, receipts),
                segment_steps=operation.steps,
                checkpoint=previous,
                checkpoint_sha256=previous_sha,
            )
        case PlanOperation():
            comparison_refs = operation.comparison_models or ()
            refs = dict.fromkeys((*comparison_refs, *operation.protected_models))
            models = {ref: _model(ref, receipts) for ref in refs}
            comparison = [models[ref] for ref in comparison_refs]
            previous_scoring = {}
            scoring_refs = (
                (operation.reuse_scoring,) if operation.reuse_scoring is not None else ()
            ) + operation.scoring_sources
            prior_manifests = {
                ref: _result_envelope(receipts[ref], "plan_relabel")["manifest"]
                for ref in dict.fromkeys((*scoring_refs, *operation.previous_plans))
            }
            active_models = {sha for _, sha in comparison}
            model_versions = {
                sha: PotentialArtifact.model_validate(artifact).runtime_versions
                for artifact, sha in comparison
            }
            for ref in dict.fromkeys(scoring_refs):
                source_versions = receipts[ref].get("runtime_versions", {})
                for sha, predictions in _plan_force_table(prior_manifests[ref]).items():
                    if sha in active_models:
                        if any(
                            source_versions.get(name) != version or runtime.get(name) != version
                            for name, version in model_versions[sha].items()
                        ):
                            raise MlpError("mlp_relabel_scoring_provenance_mismatch")
                        current = previous_scoring.setdefault(sha, {})
                        for key, prediction in predictions.items():
                            if current.setdefault(key, prediction) != prediction:
                                raise MlpError("mlp_relabel_scoring_sources_conflict", key)
            protected = []
            for ref in refs:
                artifact, sha = models[ref]
                model = PotentialArtifact.model_validate(artifact)
                if digest(model.model_dump(mode="json")) != sha:
                    raise MlpError("mlp_model_provenance_mismatch")
                protected.append(model)
            priors = [prior_manifests[ref] for ref in dict.fromkeys(operation.previous_plans)]
            retry_frames = []
            retry_accepted = ()
            retry_missing, retry_rejected = set(), set()
            if operation.retry_feedback is not None:
                feedback = _result_envelope(receipts[operation.retry_feedback], "import_aimd")
                prior = next(
                    (
                        prior
                        for prior in priors
                        if digest(prior) == feedback.get("feedback_manifest_sha256")
                    ),
                    None,
                )
                if prior is None:
                    raise MlpError("aimd_previous_feedback_plan_mismatch")
                retry_missing = set(feedback["missing_frame_ids"])
                retry_rejected = {row["frame_id"] for row in feedback["rejected"]}
                retry_ids = retry_missing | retry_rejected
                prior_models = set(prior.get("comparison", {}).get("model_sha256", ()))
                retry_frames = [row for row in prior["frames"] if row["frame_id"] in retry_ids]
                if {row["frame_id"] for row in retry_frames} != retry_ids:
                    raise MlpError("mlp_retry_frames_missing_from_plan")
                if active_models != prior_models:
                    retry_frames = [_without_stale_disagreement(row, prior_models) for row in retry_frames]
                # Only release reservations in the failed attempt's own history.
                # A newer plan containing this ID is still outstanding, even if
                # the original feedback is replayed with the plans reordered.
                history = {digest(item): item for item in priors}
                ancestor = feedback["feedback_manifest_sha256"]
                while ancestor in history:
                    ancestor = history.pop(ancestor).get("retry_of_manifest_sha256")
                reserved = {r["frame_id"] for item in history.values() for r in item["frames"]}
                retry_frames = [r for r in retry_frames if r["frame_id"] not in reserved]
                retry_accepted = feedback["frames"]
            segments = [
                _result_envelope(receipts[ref], "dynamics") for ref in operation.segments
            ]
            manifest = plan_relabel_candidates(
                segments,
                operation.budget,
                priors,
                [
                    *retry_accepted,
                    *(
                        row
                        for ref in operation.known_labels
                        for row in _result_envelope(receipts[ref], "import_aimd")["frames"]
                    ),
                ],
                protected,
                comparison,
                operation.local,
                aimd_events=[(ref, receipts[ref.selection]) for ref in operation.aimd_events],
                max_event_candidates=operation.max_event_candidates,
                previous_scoring=previous_scoring,
                isolate_model_failures=operation.isolate_model_failures,
                retry_frames=retry_frames,
                dataset_identities=[
                    dataset_identities(ref)
                    for ref in dict.fromkeys(operation.known_datasets)
                ],
                neb_bands=[_result_envelope(receipts[ref], "neb") for ref in operation.neb_paths],
            )
            if operation.retry_feedback is not None:
                selected = {row["frame_id"] for row in manifest["frames"]}
                manifest["retry_of_manifest_sha256"] = feedback["feedback_manifest_sha256"]
                manifest["retry_feedback_counts"] = {
                    "accepted_in_prior_round": len(retry_accepted),
                    "missing_in_prior_round": len(retry_missing),
                    "rejected_in_prior_round": len(retry_rejected),
                    "selected_from_missing": len(selected & retry_missing),
                    "selected_from_rejected": len(selected & retry_rejected),
                }
            return {"status": manifest["status"], "manifest": manifest}
    raise MlpError("unsupported_mlp_operation")


def _without_stale_disagreement(row, prior_models):
    row = row.copy()
    score = row.pop("force_disagreement_ev_per_angstrom", None)
    if score is not None:
        row["prior_disagreement"] = {
            "force_disagreement_ev_per_angstrom": score,
            "model_sha256": sorted(prior_models),
        }
    return row


def _runtime(operation, sources, decoded):
    models = (
        operation.comparison_models or () if isinstance(operation, PlanOperation)
        else (operation.model,) if isinstance(
            operation, (ScoreOperation, EvaluateOperation, DynamicsOperation, NebOperation, RelaxOperation)
        ) else ()
    )
    names = {"numpy", "ase"}
    if isinstance(operation, FitOperation):
        names.add("torch")
        names.update(mlp_sevennet.SEVENNET_VERSIONS if operation.settings.backend == "sevennet"
                     else ("chgnet",))
    for model in models:
        if not isinstance(model, ModelRef):
            continue
        if model.receipt not in decoded:
            decoded[model.receipt] = _decode(sources[model.receipt])
        artifact, _ = _model(model, decoded)
        payload = PotentialArtifact.model_validate(artifact)
        names.add("torch")
        names.update(mlp_sevennet.SEVENNET_VERSIONS if payload.version == mlp_sevennet.VERSION
                     else ("chgnet",))
    return {name: importlib.metadata.version(name) for name in names}


def _frame_failures(result):
    failures = {}
    for offset, row in enumerate(result.get("records", ())):
        if row.get("status") == "ok":
            continue
        code = row.get("code", "unknown")
        failures.setdefault(code, {"count": 0, "first_offset": offset})["count"] += 1
    return failures


def _summary(result):
    hidden = {
        "artifact",
        "checkpoint",
        "frames",
        "records",
        "relabel_candidates",
        "last_good",
        "initial_settings",
        "manifest",
        "holdout_identity",
        "label_audit",
        "generation_comparison",
        "boundary",
        "entries",
        "shards",
        "identities",
        "changed_shards",
        "changed_identities",
    }
    summary = {name: value for name, value in result.items() if name not in hidden}
    if result.get("path_version") == NEB_VERSION:
        summary["path_count"] = len(summary.pop("path"))
    for name in ("frames", "records", "relabel_candidates"):
        if name in result:
            summary[f"{name}_count"] = len(result[name])
    if failures := _frame_failures(result):
        summary["frame_failures"] = failures
    if "manifest" in result:
        manifest = result["manifest"]
        summary["manifest"] = {
            key: value for key, value in manifest.items() if key not in {"frames", "scoring"}
        }
        summary["manifest"]["frames_count"] = len(manifest["frames"])
    if "validation" in summary:
        summary["validation"] = {
            key: value for key, value in result["validation"].items() if key != "records"
        }
        summary["validation"]["metrics"] = _compact_metrics(result["validation"]["metrics"])
        if failures := _frame_failures(result["validation"]):
            summary["validation"]["frame_failures"] = failures
    if "metrics" in summary:
        summary["metrics"] = _compact_metrics(result["metrics"])
    if comparison := result.get("generation_comparison"):
        summary["generation_comparison"] = {
            key: value for key, value in comparison.items() if key not in {"frames", "trajectories"}
        }
    if calibration := result.get("force_calibration"):
        summary["force_calibration"] = {
            key: value
            for key, value in calibration.items()
            if key not in {"strata", "stratum_coverage"}
        }
    return summary


def _compact_metrics(metrics):
    return {split: {"overall": strata["overall"]} for split, strata in metrics.items()}


@contextmanager
def _lock_output(directory, request_sha, *, shared_artifacts):
    import fcntl

    deadline = perf_counter() + 4

    def acquire(fd, mode):
        while True:
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                return
            except BlockingIOError as exc:
                if perf_counter() >= deadline:
                    raise MlpError("mlp_output_busy") from exc
                sleep(0.025)

    # Revisions and force indexes can publish shared content-addressed pages.
    # Other writers only touch files bound to their own request digest.
    acquire(directory.fd, fcntl.LOCK_EX if shared_artifacts else fcntl.LOCK_SH)
    if shared_artifacts:
        yield
        return

    name = f".mlp-{request_sha}.lock"

    def current(fd):
        try:
            entry = os.stat(name, dir_fd=directory.fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return os.path.samestat(entry, os.fstat(fd))

    while perf_counter() < deadline:
        with suppress(FileExistsError):
            os.mkdir(name, 0o700, dir_fd=directory.fd)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory.fd)
        except FileNotFoundError:
            continue
        try:
            acquire(fd, fcntl.LOCK_EX)
            # A waiter may still hold the inode retired by the previous writer.
            if not current(fd):
                continue
            directory.verify()
            try:
                yield
            finally:
                if current(fd):
                    os.rmdir(name, dir_fd=directory.fd)
            return
        finally:
            os.close(fd)
    raise MlpError("mlp_output_busy")


def _read_sources(project, scope, operation, *, relabel_resume=False):
    sources = {}
    remaining_bytes = MAX_ARTIFACT_BYTES
    for ref in dict.fromkeys(_source_refs(operation)):
        role = None
        if relabel_resume:
            role = next((field for field in ("segments", "previous_plans", "known_labels", "known_datasets",
                                             "neb_paths", "scoring_sources") if ref in getattr(operation, field)),
                        "other_plan_dependency")
        source = _read_ref(project, scope, ref, max_bytes=remaining_bytes, resume_role=role)
        remaining_bytes -= len(source)
        sources[ref] = source
    return sources


def _read_dataset(project, scope, ref, index, frame_ids, *, identities_only=False, include_holdouts=False):
    path = worker_local_input(ref.path, project_root=project, artifact_read_root=scope)
    with PinnedOutputDirectory(path.parent) as directory:
        if identities_only:
            return read_dataset_identities(index, directory, _decode)
        buckets = None
        if include_holdouts:
            buckets = {dataset_bucket(frame_id) for frame_id in frame_ids}
            buckets.update(bucket for bucket, info in index["shards"].items() if info["holdouts"])
        return read_dataset_shards(index, directory, _decode, frame_ids=frame_ids, buckets=buckets)


def _dataset_count(ref: JsonDict, split: str | None) -> int:
    if split is None:
        active: int = ref["active"]
        return active
    if "splits" not in ref:
        raise MlpError("mlp_dataset_split_requires_indexed_revision")
    count: int = ref["splits"].get(split, 0)
    return count


def _dataset_item(frame_id, entry):
    return {
        "frame_id": frame_id,
        "label_sha256": entry["label_sha256"],
        "split": entry["frame"]["split"],
        "parent_id": entry["frame"]["parent_id"],
    }


def _dataset_rows(entries: JsonDict, split: str | None) -> JsonDict:
    if split is None:
        return entries
    return {key: entry for key, entry in entries.items() if entry["frame"]["split"] == split}


def _reference_context(frame):
    # Dataset revisions enforce a common label lineage across all active shards.
    source = frame["source"]
    return {field: source.get(field) for field in (
        "energy_kind", "energy_reference", "method_ref", "electronic_state", "qe_smearing_contract",
    ) if field != "qe_smearing_contract" or field in source}


def _dataset_slice(
    request: InspectOperation, revision: JsonDict, directory: PinnedOutputDirectory, page_end: int,
) -> tuple[JsonDict, list[str], int, int]:
    read: Callable[..., tuple[JsonDict, int]] = read_dataset_shards
    if request.frame_ids is not None:
        # Validate the *whole* pinned selection before emitting even its first page.
        ids = request.frame_ids
        selected = ids[request.offset:page_end]
        by_bucket: dict[str, list[str]] = {}
        for frame_id in ids:
            by_bucket.setdefault(dataset_bucket(frame_id), []).append(frame_id)
        # In a selected prediction page the offset is relative to the
        # caller's ID list. Keep the actual split position for review CSVs.
        starts: dict[str, int] = {}
        if request.section in {"dataset_prediction_extxyz", "dataset_prediction_errors"}:
            count_before = 0
            for key, ref in sorted(revision["shards"].items()):
                starts[key] = count_before
                count_before += _dataset_count(ref, request.dataset_split)
        entries: JsonDict = {}
        size = 0
        for bucket, keys in by_bucket.items():
            document, count = read(revision, directory, _decode, buckets=[bucket])
            size += count
            if size > MAX_DATASET_BYTES:
                raise MlpError("mlp_dataset_capacity_exceeded")
            positions: dict[str, int] = {}
            if starts and bucket in starts:
                members = _dataset_rows(document["entries"], request.dataset_split)
                positions = {key: i for i, key in enumerate(sorted(members), starts[bucket])}
                del members
            for frame_id in keys:
                if frame_id not in document["entries"]:
                    raise MlpError("mlp_dataset_frame_missing", frame_id)
                entry = document["entries"][frame_id]
                if entry["frame"]["split"] != request.dataset_split:
                    raise MlpError("mlp_dataset_frame_wrong_split", frame_id)
                if frame_id in selected:
                    entries[frame_id] = dict(entry, split_index=positions[frame_id]) if starts else entry
            del document
        return entries, list(selected), len(ids), size
    preceding = 0
    slices: dict[str, slice] = {}
    for bucket, ref in sorted(revision["shards"].items()):
        count = _dataset_count(ref, request.dataset_split)
        end = preceding + count
        if count and request.offset < end and page_end > preceding:
            slices[bucket] = slice(max(0, request.offset - preceding), page_end - preceding)
        preceding = end
    document, size = read(revision, directory, _decode, buckets=slices)
    entries = _dataset_rows(document["entries"], request.dataset_split)
    grouped: dict[str, list[str]] = {}
    for frame_id in sorted(entries):
        grouped.setdefault(dataset_bucket(frame_id), []).append(frame_id)
    frame_ids = [
        frame_id for bucket, selection in slices.items() for frame_id in grouped[bucket][selection]
    ]
    return entries, frame_ids, preceding, size


def _selection(ref: FileRef, split: str, ids: list[str]) -> JsonDict:
    receipt = ref.model_dump(mode="json")
    return {
        "frames": {"dataset": receipt, "frame_ids": ids},
        "export_request": {
            "operation": "inspect", "section": "dataset_export", "receipt": receipt,
            "dataset_split": split, "frame_ids": ids,
        },
    }


def _dataset_page(request, revision, directory, *, ase_raw=None):
    export = request.section in {"dataset_export", "dataset_prediction_errors"}
    mace_export = request.section in {"dataset_mace_extxyz", "dataset_prediction_extxyz"}
    limit = min(request.limit, 16) if export or mace_export else request.limit
    page_end = request.offset + limit
    entries, frame_ids, preceding, size = _dataset_slice(request, revision, directory, page_end)
    result = {
        "total": preceding,
        "offset": request.offset,
        "next_offset": page_end if page_end < preceding else None,
        "shard_bytes_read": size,
        "dataset_sha256": revision["dataset_sha256"],
        "items": [
            {
                **_dataset_item(frame_id, entries[frame_id]),
                **({"frame": entries[frame_id]["frame"]} if export else {}),
            }
            for frame_id in frame_ids
        ],
    }
    if request.frame_ids is not None and request.section in {"dataset_prediction_extxyz", "dataset_prediction_errors"}:
        result.update(scope="selected_frame_ids", split=request.dataset_split)
        for item in result["items"]:
            item["split_index"] = entries[item["frame_id"]]["split_index"]
    if request.section == "dataset_prediction_errors":
        for item in result["items"]:
            item["source_history"] = entries[item["frame_id"]].get("superseded_sources", ())
    if request.section in {"dataset_labels", "dataset_export", "dataset_mace_extxyz", "dataset_prediction_extxyz"}:
        for item in result["items"]:
            mask = entries[item["frame_id"]]["frame"].get("cartesian_move_mask")
            item["cartesian_move_mask"] = mask
    if request.section == "dataset_labels":
        for item in result["items"]:
            frame = entries[item["frame_id"]]["frame"]
            source = frame["source"]
            item.update(
                trajectory_id=frame["trajectory_id"], source_ref=source["source_ref"],
                source_sha256=source["source_sha256"], source_frame_index=source["source_frame_index"],
            )
        if request.dataset_split and frame_ids:
            result["selection"] = _selection(request.receipt, request.dataset_split, frame_ids)
    if request.section in {"dataset_export", "dataset_mace_extxyz"}:
        for item in result["items"]:
            source = entries[item["frame_id"]]["frame"]["source"]
            item.update(source_sha256=source["source_sha256"], source_frame_index=source["source_frame_index"])
        result["ase_review"] = dict(status="not_rechecked")
        if request.ase_label_file:
            result["ase_review"] = review_extxyz_labels(
                entries, result["items"], request.ase_label_file.sha256, ase_raw,
            )
            if mace_export and result["ase_review"]["changed_frame_ids"]:
                return dict(result, export_withheld=True, split=request.dataset_split)
    if mace_export:
        blind = request.section == "dataset_prediction_extxyz"
        extxyz, missing_stress = mace_label_extxyz(
            (entries[frame_id] for frame_id in frame_ids), omit_labels=blind,
        )
        result.update(
            split=request.dataset_split,
            extxyz=extxyz,
            extxyz_sha256=_file_sha(extxyz.encode()),
            reference_context=_reference_context(entries[frame_ids[0]]["frame"]) if frame_ids else None,
            missing_stress_frames=missing_stress,
            units={"energy": "eV", "force": "eV/angstrom", "stress": "eV/angstrom^3"},
            stress_sign="tensile_positive",
            stress_order=["xx", "yy", "zz", "yz", "xz", "xy"],
        )
        if blind:
            result.pop("missing_stress_frames")
            result["labels_included"] = False
            if request.seed_preview:
                request.seed_preview.check_axes()
                for item in result["items"]:
                    item["structure_review"] = holdout_preview(entries[item["frame_id"]]["frame"], request.seed_preview)
    return result


def _dataset_diff(request, before, after, old_directory, new_directory):
    old, new = before["shards"], after["shards"]
    total, size, items = 0, 0, []
    for bucket in sorted(old.keys() | new.keys()):
        if old.get(bucket, {}).get("sha256") == new.get(bucket, {}).get("sha256"):
            continue
        if request.dataset_split is not None and not any(
            ref and ("splits" not in ref or _dataset_count(ref, request.dataset_split))
            for ref in (old.get(bucket), new.get(bucket))
        ):
            continue
        previous, old_bytes = read_dataset_shards(before, old_directory, _decode, buckets=[bucket])
        current, new_bytes = read_dataset_shards(after, new_directory, _decode, buckets=[bucket])
        size += old_bytes + new_bytes
        left = _dataset_rows(previous["entries"], request.dataset_split)
        right = _dataset_rows(current["entries"], request.dataset_split)
        for frame_id in sorted(left.keys() | right.keys()):
            old_entry, new_entry = left.get(frame_id), right.get(frame_id)
            old_split = old_entry["frame"]["split"] if old_entry else None
            new_split = new_entry["frame"]["split"] if new_entry else None
            old_sha = old_entry["label_sha256"] if old_entry else None
            new_sha = new_entry["label_sha256"] if new_entry else None
            if old_sha == new_sha:
                continue
            if request.offset <= total < request.offset + request.limit:
                items.append({
                    "frame_id": frame_id,
                    "split": new_split or old_split,
                    **({"before_split": old_split} if old_split and new_split and old_split != new_split else {}),
                    "before_label_sha256": old_sha,
                    "after_label_sha256": new_sha,
                    "change": "added" if old_sha is None else "removed" if new_sha is None else "changed",
                })
            total += 1
    page_end = request.offset + request.limit
    # Independent branches may assign an old test group to training.
    # A comparison is not evidence of a protected incremental update.
    direct_update = after.get("parent_dataset_sha256") == before["dataset_sha256"]
    selections = {}
    if request.dataset_split and direct_update:
        for change in ("added", "changed"):
            ids = [row["frame_id"] for row in items if row["change"] == change]
            if ids:
                selections[change] = _selection(request.receipt, request.dataset_split, ids)
    return {
        "total": total,
        "offset": request.offset,
        "next_offset": page_end if page_end < total else None,
        "shard_bytes_read": size,
        "direct_update": direct_update,
        "page_selections": selections,
        "dataset_sha256": after["dataset_sha256"],
        "previous_dataset_sha256": before["dataset_sha256"],
        "items": items,
    }


def _prediction_split(request, revision, directory):
    """Keep only the selected partition, reading one mixed label shard at a time."""
    shards = revision["shards"]
    split = request.dataset_split
    if sum(_dataset_count(ref, split) for ref in shards.values()) > 512:
        raise MlpError("prediction_split_exceeds_512_frames")
    items, size = [], 0
    for bucket, ref in sorted(shards.items()):
        if not _dataset_count(ref, split):
            continue
        document, count = read_dataset_shards(revision, directory, _decode, buckets=(bucket,))
        size += count
        if size > MAX_DATASET_BYTES:
            raise MlpError("mlp_dataset_capacity_exceeded")
        for key, entry in sorted(document["entries"].items()):
            if entry["frame"]["split"] == split:
                items.append(dict(
                    _dataset_item(key, entry), frame=entry["frame"], source_history=entry.get("superseded_sources", ()),
                ))
        del document
    return dict(total=len(items), items=items, dataset_sha256=revision["dataset_sha256"], shard_bytes_read=size)


def _dataset_detail(project, scope, request, revision):
    path = worker_local_input(request.receipt.path, project_root=project, artifact_read_root=scope)
    with PinnedOutputDirectory(path.parent) as directory:
        if request.section == "dataset_quality":
            report = dataset_quality(revision, directory, _decode, min(16, request.limit))
            ids = [peak["frame_id"] for peak in report["training_force_peaks"]]
            if ids:
                report["peak_export_request"] = _selection(request.receipt, "train", ids)["export_request"]
            return report
        if request.compare_dataset is None:
            summary = request.section == "dataset_prediction_summary"
            if request.ase_label_file:
                raw = _read_ref(project, scope, request.ase_label_file, max_bytes=8_000_000)
                return _dataset_page(request, revision, directory, ase_raw=raw)
            page = (_prediction_split if summary else _dataset_page)(request, revision, directory)
            if request.predictions:
                from chem_compute_ml.mlp_prediction_report import (
                    compact_errors,
                    paired_errors,
                    prediction_files_report,
                    prediction_report,
                    review_csv,
                    saved_prediction_report,
                )

                if not page["items"]:
                    raise MlpError("empty_prediction_page")
                page["reference_context"] = _reference_context(page["items"][0]["frame"])
                reports = {}
                for role in ("predictions", "baseline"):
                    ref = getattr(request, role)
                    if isinstance(ref, SavedEvaluation):
                        pin = ref.evaluation_receipt
                        envelope = _decode(_read_ref(project, scope, pin))
                        result = _result_envelope(envelope)
                        reports[role] = saved_prediction_report(
                            page["items"], role, envelope["operation"], result, pin.sha256,
                        )
                    elif isinstance(ref, tuple):
                        def load(part: ExtxyzPredictionFile, remaining: int) -> bytes:
                            read: Callable[..., bytes] = _read_ref
                            return read(project, scope, part, max_bytes=remaining)

                        reports[role] = prediction_files_report(page["items"], role, ref, load)
                    elif ref:
                        raw = _read_ref(project, scope, ref, max_bytes=8_000_000)
                        reports[role] = prediction_report(page["items"], ref.model_dump(), raw)
                if request.baseline:
                    page["rmse_delta"] = paired_errors(
                        reports["predictions"], reports["baseline"], request.dataset_split,
                    )
                if request.export_format:
                    page["export"] = review_csv(page, reports)
                if summary:
                    page.pop("items")
                    for report in reports.values():
                        compact_errors(report, request.dataset_split)
                        ids = list(dict.fromkeys(row["frame_id"] for row in report["largest_absolute_errors"].values()))
                        report["geometry_request"] = _selection(request.receipt, request.dataset_split, ids)["export_request"]
                else:
                    for item in page["items"]:
                        item.pop("frame")
                        item.pop("source_history")
                page.update(
                    split=request.dataset_split, reports=reports,
                    scope="entire_split" if summary else page.get("scope", "selected_page"),
                    independent_validation=False, model_executed=False,
                    limitation="Declared models and held-out split only; training independence, support "
                               "and estimator origin are not verified. No model selection.",
                )
            return page
        ref = request.compare_dataset
        before = _result_envelope(_decode(_read_ref(project, scope, ref)), "revise_dataset")
        old_path = worker_local_input(ref.path, project_root=project, artifact_read_root=scope)
        with PinnedOutputDirectory(old_path.parent) as old_directory:
            return _dataset_diff(request, before, revision, old_directory, directory)


def _revise_dataset(operation, receipts, dataset_loader, directory, project, scope, *, cached=None):
    previous = None
    if operation.previous is not None:
        path = worker_local_input(
            operation.previous.path, project_root=project, artifact_read_root=scope
        )
        if path.parent != directory.path:
            raise MlpError("mlp_dataset_revision_requires_original_directory")
        previous = _result_envelope(receipts[operation.previous], "revise_dataset")
    rows = _frames(
        operation.frames, receipts, minimum=0, maximum=2048, dataset_loader=dataset_loader
    )
    return revise_published_dataset(
        rows,
        previous,
        operation.expected_labels,
        operation.remove,
        directory,
        _decode,
        cached=cached,
    )


def run_mlp_workflow(arguments, *, project: Path):
    """Run and publish a complete receipt. Readers replay by its independently held hash."""
    try:
        started = perf_counter()
        spec = MlpWorkflowRequest.model_validate(arguments)
        output = worker_artifact_read_root(Path(spec.output_dir))
        scope = (
            worker_artifact_read_root(Path(spec.artifact_read_root))
            if spec.artifact_read_root
            else output
        )
        operation = spec.request
        name = operation.operation
        if spec.training_checkpoint_sha256 is not None and not isinstance(operation, FitOperation):
            raise MlpError("mlp_training_pin_requires_fit")
        if spec.optimizer_resume is not None and (
            not isinstance(operation, FitOperation) or operation.checkpoint_every_steps is None
        ):
            raise MlpError("mlp_optimizer_resume_requires_step_checkpointing")
        if spec.publish_scoring_pages and (
            not isinstance(operation, PlanOperation) or not operation.comparison_models
        ):
            raise MlpError("mlp_scoring_pages_require_comparison_plan")
        sources = _read_sources(project, scope, operation)
        decoded = {}
        shard_bytes_read = 0
        identity_bytes_read = 0

        datasets = {}

        def dataset_loader(ref, frame_ids, *, identities_only=False, include_holdouts=False):
            nonlocal shard_bytes_read
            if ref not in datasets:
                if ref not in decoded:
                    decoded[ref] = _decode(sources[ref])
                datasets[ref] = _result_envelope(decoded[ref], "revise_dataset")
            result, size = _read_dataset(
                project, scope, ref, datasets[ref], frame_ids,
                identities_only=identities_only, include_holdouts=include_holdouts,
            )
            shard_bytes_read += size
            return result

        selected_frames = None
        dataset_holdout = None
        request_data = operation.model_dump(mode="json")
        if isinstance(operation, (ReviseDatasetOperation, FitOperation, EvaluateOperation, PlanOperation)):
            # Earlier results missed split leakage after cyclic lattice reindexing.
            request_data["cyclic_split_revision"] = 1
        if isinstance(operation, AimdOperation):
            # Do not reuse imports made before strict SCF and raw-label checks.
            request_data["aimd_numeric_label_revision"] = 1
        if isinstance(operation, PlanOperation) and operation.aimd_events:
            # Older selections could accept Boolean event times as numeric offsets.
            request_data["aimd_event_revision"] = 1
        if isinstance(operation, (FitOperation, EvaluateOperation)) and operation.frames.dataset:
            frame_set = operation.frames
            document = dataset_loader(
                frame_set.dataset,
                frame_set.frame_ids,
                include_holdouts=isinstance(operation, FitOperation),
            )
            selected_frames = _frames(frame_set, decoded, dataset_loader=lambda *_: document)
            request_data["frames"] = {
                "ordered_label_sha256": [digest(row) for row in selected_frames]
            }
            if isinstance(operation, FitOperation):
                _, groups, keys = relabel_dataset_identity(document, include_known=False)
                dataset_holdout = (groups, keys)
                request_data["frames"]["holdout_sha256"] = digest([sorted(groups), sorted(keys)])
        source_read_seconds = perf_counter() - started
        registered = None
        if isinstance(getattr(operation, "model", None), RegisteredMlpModel):
            settings = operation.settings
            geometry = settings.initial if isinstance(operation, NebOperation) else settings.geometry
            registered = registered_binding(operation.model, settings, geometry)
            request_data["registered_model_identity"] = registered[1]
        if isinstance(operation, NebOperation) or (
            isinstance(operation, PlanOperation) and operation.neb_paths
        ):
            request_data["neb_version"] = NEB_VERSION
        if isinstance(operation, PlanOperation):
            request_data["relabel_eligibility_revision"] = 2 if operation.retry_feedback else 1
        if isinstance(operation, NebOperation):
            # Keep v2 checkpoints restorable while refreshing old summaries.
            request_data["neb_endpoint_force_revision"] = 1
        if isinstance(operation, RelaxOperation):
            request_data["relaxation_input_snapshot_revision"] = 1
        if isinstance(operation, RelaxOperation) and registered is None:
            # Older fitted relaxations discarded a converged initial snapshot.
            request_data["initial_convergence_revision"] = 1
        runtime = (
            registered[1]["runtime_versions"] if registered else _runtime(operation, sources, decoded)
        )
        model = getattr(operation, "model", None)
        if (
            isinstance(operation, FitOperation) or isinstance(model, ModelRef)
            or (isinstance(operation, PlanOperation) and operation.comparison_models)
        ):
            # Older receipts could accept a broadcastable, incomplete force
            # matrix during fitting or treat it as a converged endpoint.
            request_data["fitted_prediction_shape_revision"] = 1
        force_handoff = None
        if isinstance(model, InferenceModelRef) and model.force_comparison is not None:
            # Validate once before either a cached response or a fresh run.
            ref = model.force_comparison
            decoded[ref] = _decode(sources[ref])
            force_handoff = _check_force_handoff(model, decoded[ref])
        frames = getattr(operation, "frames", None)
        ase_files = {ref.file_ref() for ref in frames.ase_labels} if frames else set()
        if ase_files and ase_files & {ref.file_ref() for ref in frames.imports}:
            raise MlpError("mlp_conflicting_label_file_formats")
        if ase_files:
            # Recheck segmented ASE files whose declared mother used to be discarded.
            request_data["ase_label_revision"] = 8 if any(
                b"source_trajectory_id" in sources[ref] for ref in ase_files
            ) else 7
        if any(b"qe_smearing" in sources[ref] or b"qe_degauss_ry" in sources[ref] for ref in ase_files):
            request_data["ase_label_revision"] = 9
        if any(b"move_mask" in sources[ref].lower() for ref in ase_files):
            request_data["ase_label_revision"] = 10
        if any(b"scf" in sources[ref] for ref in ase_files):
            # Earlier receipts did not check a native scf declaration.
            request_data["ase_label_revision"] = 11
        if isinstance(operation, EvaluateOperation) and operation.previous_evaluation:
            request_data["generation_comparison_revision"] = GENERATION_COMPARISON_REVISION
        if isinstance(operation, ScoreOperation):
            # Old predictions do not bind force order or weights per record.
            request_data["score_identity_revision"] = 2

        def decode_sources():
            for ref, source in sources.items():
                if ref not in decoded:
                    decoded[ref] = source if ref in ase_files else _decode(source)

        training_environment = (
            {
                "platform": sys.platform,
                "machine": platform.machine(),
                "python": platform.python_version(),
                "device": "cpu",
                "threads": {
                    key: os.environ[key]
                    for key in (
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS",
                    )
                    if key in os.environ
                },
            }
            if isinstance(operation, FitOperation)
            else None
        )
        request_sha = digest(
            [
                VERSION,
                AIMD_IMPORT_REVISION if isinstance(operation, AimdOperation) else OPERATION_REVISION,
                MODEL_VERSION,
                runtime,
                training_environment,
                request_data,
            ]
        )
        filename = f"mlp-{name}-{request_sha}.json"
        shard_bytes_restored = 0
        optimizer_seed = None
        with PinnedOutputDirectory(output) as directory, _lock_output(
            directory,
            request_sha,
            shared_artifacts=isinstance(operation, ReviseDatasetOperation) or spec.publish_scoring_pages,
        ):
            if spec.optimizer_resume is not None:
                ref = spec.optimizer_resume
                path = worker_local_input(ref.path, project_root=output, artifact_read_root=scope)
                if (
                    (path.parent != output and not path.is_relative_to(scope))
                    or not path.name.startswith(f"mlp-fit-step-{request_sha}-")
                ):
                    raise MlpError("mlp_step_checkpoint_binding_mismatch")
                if path.parent == output:
                    pinned, _ = directory.read_bytes(path.name, max_bytes=MAX_ARTIFACT_BYTES)
                else:
                    with PinnedOutputDirectory(path.parent) as source:
                        pinned, _ = source.read_bytes(path.name, max_bytes=MAX_ARTIFACT_BYTES)
                if ref.sha256 != _file_sha(pinned):
                    raise MlpError("mlp_step_checkpoint_pin_mismatch")
                envelope = _decode(pinned)
                _result_envelope(envelope, "fit_step", request_sha)
                if (
                    envelope.get("runtime_versions") != runtime
                    or envelope.get("training_environment") != training_environment
                ):
                    raise MlpError("mlp_step_checkpoint_binding_mismatch", path.name)
                optimizer_seed = (path, envelope, len(pinned), ref.sha256)
            try:
                raw, _ = directory.read_bytes(filename, max_bytes=MAX_ARTIFACT_BYTES)
            except FileNotFoundError:
                raw = None
            if raw is None:
                reused = False
                decode_sources()
                if isinstance(operation, FitOperation):
                    result = _fit_with_checkpoint(
                        directory,
                        operation,
                        decoded,
                        runtime,
                        request_sha,
                        training_environment,
                        spec.training_checkpoint_sha256,
                        optimizer_seed=optimizer_seed,
                        selected_frames=selected_frames,
                        dataset_holdout=dataset_holdout,
                    )
                elif isinstance(operation, ReviseDatasetOperation):
                    result, revision_bytes, identity_bytes_read = _revise_dataset(
                        operation, decoded, dataset_loader, directory, project, scope
                    )
                    shard_bytes_read += revision_bytes
                else:
                    result = _perform(
                        operation,
                        decoded,
                        runtime=runtime,
                        dataset_loader=dataset_loader,
                        dataset_identities=lambda ref: dataset_loader(ref, None, identities_only=True),
                        selected_frames=selected_frames,
                        dataset_holdout=dataset_holdout,
                        registered=registered,
                    )
                if (
                    result["status"] in {"blocked", "failed"}
                    and not {"artifact", "holdout_identity", "records"} & result.keys()
                ):
                    return result
                if force_handoff:
                    result["applied_force_handoff"] = force_handoff
                links = {}
                if isinstance(operation, PlanOperation):
                    links["relabel_plan"] = operation.model_dump(mode="json", exclude_none=True)
                elif isinstance(operation, AimdOperation) and operation.feedback_plan:
                    links["feedback_plan"] = operation.feedback_plan.model_dump(mode="json")
                raw = _receipt_bytes(
                    result, operation=name, request_sha256=request_sha, runtime_versions=runtime, **links
                )
                if len(raw) > MAX_ARTIFACT_BYTES:
                    raise MlpError("mlp_result_byte_budget_exceeded")
                directory.verify()
                publish_new_bytes(Path(filename), raw, parent_fd=directory.fd)
                directory.verify()
            else:
                reused = True
                result = _result_envelope(_decode(raw), name, request_sha)
                if isinstance(operation, ReviseDatasetOperation) and dataset_publication_missing(
                    result, directory
                ):
                    decode_sources()
                    repaired, revision_bytes, identity_bytes_read = _revise_dataset(
                        operation, decoded, dataset_loader, directory, project, scope, cached=result
                    )
                    shard_bytes_read += revision_bytes
                    shard_bytes_restored = (
                        repaired["shard_bytes_written"] + repaired["identity_index_bytes_written"]
                    )
                if (
                    spec.training_checkpoint_sha256 is not None
                    and result.get("training_receipt", {}).get("sha256")
                    != spec.training_checkpoint_sha256
                ):
                    raise MlpError("mlp_training_checkpoint_pin_mismatch")
            receipt_sha = _file_sha(raw)
            scoring_index, pages_written = None, False
            if spec.publish_scoring_pages:
                scoring_index, pages_written = _publish_scoring_index(
                    directory, result["manifest"], receipt_sha, request_sha
                )
        comparison = result.get("manifest", {}).get("comparison", {})
        executes_model = name in {"fit", "score", "validate", "dynamics", "relax", "neb"}
        requested = executes_model or bool(
            isinstance(operation, PlanOperation) and operation.comparison_models
        )
        performed = not reused and (executes_model or bool(comparison.get("model_loads")))
        response = _summary(result) if spec.compact else dict(result)
        response.pop("entries", None)
        response.pop("shards", None)
        response.pop("changed_shards", None)
        response.pop("identities", None)
        response.pop("changed_identities", None)
        if not spec.compact and comparison:
            response["manifest"] = {
                key: value for key, value in result["manifest"].items() if key != "scoring"
            }
        return {
            **response,
            "operation": name,
            "request_sha256": request_sha,
            "receipt": {"path": str(output / filename), "sha256": receipt_sha},
            **({"scoring_index": scoring_index} if scoring_index else {}),
            "files_written": not reused or pages_written or shard_bytes_restored > 0,
            **({"dataset_shard_bytes_restored": shard_bytes_restored} if shard_bytes_restored else {}),
            "reused": reused,
            "source_read_seconds": source_read_seconds,
            **({"dataset_shard_bytes_read": shard_bytes_read} if shard_bytes_read else {}),
            **({"dataset_identity_bytes_read": identity_bytes_read} if identity_bytes_read else {}),
            "source_mode": "real.local" if performed else "mcp.handler",
            "backend": "ml" if performed else "local.file",
            "execution_requested": requested,
            "execution_performed": performed,
            "execution_completed": performed
            and (result["status"] == "ok" or result.get("training_completed", False)),
            "output_collected": True,
            "output_parsed": True,
            "integrity_passed": True,
            "output_hash": receipt_sha,
            "input_hash": request_sha,
            "publication_ready": False,
        }
    except (
        ValueError,
        RuntimeError,
        OSError,
        OverflowError,
        ImportError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        return _failure(exc, "mlp_workflow")


def _page(rows, request, *, max_limit=128):
    items = rows[request.offset : request.offset + min(request.limit, max_limit)]
    end = request.offset + len(items)
    return {
        "total": len(rows),
        "offset": request.offset,
        "next_offset": end if end < len(rows) else None,
        "items": items,
    }


def _fit_with_checkpoint(
    directory,
    operation,
    decoded,
    runtime,
    request_sha,
    training_environment,
    checkpoint_pin,
    *,
    optimizer_seed=None,
    selected_frames=None,
    dataset_holdout=None,
):
    filename = f"mlp-training-{request_sha}.json"
    checkpoint_raw = None
    trained = None
    checkpoint_write_seconds = None
    snapshot, on_epoch, on_step, optimizer_receipt = None, None, None, None
    optimizer_io = {"checkpoints_written": 0, "bytes_written": 0, "read_bytes": 0}

    def publish(result):
        nonlocal checkpoint_raw, checkpoint_write_seconds
        started = perf_counter()
        payload = _receipt_bytes(
            result,
            operation="fit_training",
            request_sha256=request_sha,
            runtime_versions=runtime,
            training_environment=training_environment,
        )
        if len(payload) > MAX_ARTIFACT_BYTES:
            raise MlpError("mlp_result_byte_budget_exceeded")
        directory.verify()
        publish_new_bytes(Path(filename), payload, parent_fd=directory.fd)
        directory.verify()
        checkpoint_raw = payload
        checkpoint_write_seconds = perf_counter() - started

    read_started = perf_counter()
    try:
        checkpoint_raw, _ = directory.read_bytes(filename, max_bytes=MAX_ARTIFACT_BYTES)
    except FileNotFoundError:
        if checkpoint_pin is not None:
            raise MlpError("mlp_training_checkpoint_missing") from None
    else:
        if checkpoint_pin is not None and _file_sha(checkpoint_raw) != checkpoint_pin:
            raise MlpError("mlp_training_checkpoint_pin_mismatch")
        envelope = _decode(checkpoint_raw)
        trained = _result_envelope(envelope, "fit_training", request_sha)
        if (
            envelope.get("runtime_versions") != runtime
            or envelope.get("training_environment") != training_environment
        ):
            raise MlpError("mlp_training_checkpoint_binding_mismatch")
    checkpoint_read_seconds = perf_counter() - read_started if trained is not None else None
    interval = operation.checkpoint_every_epochs
    step_interval = operation.checkpoint_every_steps
    if trained is None and (interval is not None or step_interval is not None):
        operator = "step" if step_interval is not None else "epoch"
        field = "update" if operator == "step" else "epoch"
        total = operation.settings.epochs
        width = 4 if operator == "step" else 3
        if operator == "step":
            interval = step_interval
            selected_frames = (
                selected_frames if selected_frames is not None
                else _frames(operation.frames, decoded)
            )
            count = sum(row["split"] == "train" for row in selected_frames)
            if not count:
                raise MlpError("train_and_test_splits_required")
            total *= count
            if total > 2048:
                raise MlpError("mlp_optimizer_step_budget_exceeded")

        def checkpoint_name(position):
            return f"mlp-fit-{operator}-{request_sha}-{position:0{width}d}.json"

        def publish_optimizer(position, state):
            nonlocal optimizer_receipt
            name = checkpoint_name(position)
            payload = _receipt_bytes(
                state, operation=f"fit_{operator}", request_sha256=request_sha,
                runtime_versions=runtime, training_environment=training_environment,
                **{field: position},
            )
            if len(payload) > MAX_ARTIFACT_BYTES:
                raise MlpError("mlp_result_byte_budget_exceeded")
            directory.verify()
            publish_new_bytes(Path(name), payload, parent_fd=directory.fd)
            directory.verify()
            optimizer_receipt = {"path": str(directory.path / name), "sha256": _file_sha(payload)}
            optimizer_io["checkpoints_written"] += 1
            optimizer_io["bytes_written"] += len(payload)

        # List candidate names once. A cold start or early interruption must
        # not issue a failed file lookup for every future optimizer update.
        final_name = checkpoint_name(total)
        if final_name in (names := set(os.listdir(directory.fd))):
            position = total
        else:
            position = next((
                offset for offset in reversed(range(interval, total, interval))
                if checkpoint_name(offset) in names
            ), None)
        seed_position = optimizer_seed[1].get("update") if optimizer_seed is not None else None
        if optimizer_seed is not None and (
            type(seed_position) is not int or not 1 <= seed_position <= total
            or (seed_position != total and seed_position % interval != 0)
            or optimizer_seed[0].name != checkpoint_name(seed_position)
        ):
            raise MlpError("mlp_step_checkpoint_binding_mismatch")
        if seed_position is not None and (position is None or seed_position >= position):
            position = seed_position
            source, envelope, size, source_sha = optimizer_seed
        elif position is not None:
            name = checkpoint_name(position)
            raw, _ = directory.read_bytes(name, max_bytes=MAX_ARTIFACT_BYTES)
            envelope = _decode(raw)
            source, size, source_sha = directory.path / name, len(raw), _file_sha(raw)
        if position is not None:
            snapshot = _result_envelope(envelope, f"fit_{operator}", request_sha)
            epochs, cursor = divmod(position, count) if operator == "step" else (position, None)
            if (
                envelope.get("runtime_versions") != runtime
                or envelope.get("training_environment") != training_environment
                or envelope.get(field) != position
                or not isinstance(snapshot.get("losses"), list)
                or len(snapshot["losses"]) != epochs
                or snapshot.get("offset") != cursor
            ):
                raise MlpError(f"mlp_{operator}_checkpoint_binding_mismatch", source.name)
            optimizer_receipt = {"path": str(source), "sha256": source_sha}
            optimizer_io["read_bytes"] = size
        if operator == "step":
            on_step = (interval, publish_optimizer)
        else:
            on_epoch = (interval, publish_optimizer)

    def publish_completed(result):
        if optimizer_receipt is not None:
            result["optimizer_checkpoint"] = optimizer_receipt
            if step_interval is not None:
                result["optimizer_checkpoint_io"] = optimizer_io
        publish(result)

    result = _perform(
        operation,
        decoded,
        trained=trained,
        on_trained=publish_completed,
        snapshot=snapshot,
        on_epoch=on_epoch,
        on_step=on_step,
        runtime=runtime,
        selected_frames=selected_frames,
        dataset_holdout=dataset_holdout,
    )
    if checkpoint_raw is not None:
        result["training_receipt"] = {
            "path": str(directory.path / filename),
            "sha256": _file_sha(checkpoint_raw),
        }
        result["training_reused"] = trained is not None
        result["training_environment"] = training_environment
        result.setdefault("training_recovery", TRAINING_RECOVERY)
        result["training_checkpoint_io"] = {
            "bytes": len(checkpoint_raw),
            "read_seconds": checkpoint_read_seconds,
            "write_seconds": checkpoint_write_seconds,
        }
    return result


def _review_relaxations(project, scope, request):
    if request.seed_preview:
        request.seed_preview.check_axes()
    if len({sample.sample_id for sample in request.samples}) != len(request.samples):
        raise MlpError("duplicate_relaxation_sample_id")
    rows = []

    @lru_cache(maxsize=4)
    def load(ref: FileRef) -> JsonDict:
        value = _decode(_read_ref(project, scope, ref, max_bytes=1_000_000))
        if not isinstance(value, dict):
            raise MlpError("invalid_receipt_object")
        return value

    first_seen: dict[str, str] = {}
    counts = {"unavailable": 0, "review": 0, "preview_available": 0}
    for sample in request.samples:
        ref = sample.receipt
        result = None
        try:
            if ref is None:
                raise MlpError("missing_relaxation_receipt")
            result = _result_envelope(load(ref), "relax")
            if result.get("status") in ("stopped", "failed", "blocked"):
                raise MlpError("relaxation_" + result["status"])
            item = review_endpoint(result, request.limits, sample.expected_initial_structure_sha256)
            if item["status"] == "preview_available":
                item["inspect_request"] = InspectOperation(
                    operation="inspect", section="relaxation_seed", receipt=ref,
                    seed_preview=request.seed_preview, include_force_review=request.include_force_review,
                ).model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        except MlpError as exc:
            item = dict(status="unavailable", reasons=[exc.code])
        except (ValueError, TypeError, OSError, RuntimeError, ArithmeticError, LookupError, AttributeError):
            item = dict(status="unavailable", reasons=["invalid_or_unreadable_relaxation"])
        pin = sample.first_force_receipt
        if pin:
            try:
                if result is None or item["status"] == "unavailable":
                    raise MlpError("relaxation_unavailable")
                review = review_first_force(result, load(pin), sample.sample_id)
                previous = first_seen.setdefault(review["reference_sha256"], sample.sample_id)
                if previous != sample.sample_id:
                    review["same_reference_as"] = previous
            except MlpError as exc:
                review = dict(status="unavailable", reason=exc.code)
            except (ValueError, TypeError, OSError, RuntimeError, ArithmeticError, LookupError, AttributeError):
                review = dict(status="unavailable", reason="invalid_or_unreadable_first_force_receipt")
            item["first_force_review"] = dict(receipt_sha256=pin.sha256, **review)
        counts[item["status"]] += 1
        rows.append(dict(sample_id=sample.sample_id, receipt_sha256=ref.sha256 if ref else None, **item))
    return dict(
        status="partial" if counts["unavailable"] or any(
            row.get("first_force_review", {}).get("status") == "unavailable" for row in rows
        ) else "ok", operation=request.operation,
        limits=request.limits.model_dump(mode="json"), counts=counts, records=rows,
        execution_performed=False, submission_requested=False, scientific_qualification="not_assessed",
        scope="Ordered endpoints only; periodic MIC after affine cell change. No path, chemical identity, "
              "energy ranking or DFT validation. Inspect before use.",
    )


def _relabel_resume(project, scope, receipt, envelope, result):
    """Reopen just the pinned branch. Never discover siblings by directory order."""
    plan_ref = receipt
    feedback = None
    if envelope["operation"] == "import_aimd":
        if not envelope.get("feedback_plan"):
            raise MlpError("mlp_relabel_history_unavailable")
        feedback = receipt
        plan_ref = FileRef.model_validate(envelope["feedback_plan"])
        envelope = _decode(_read_ref(project, scope, plan_ref, resume_role="feedback_plan"))
        parent = _result_envelope(envelope, "plan_relabel")
        if digest(parent["manifest"]) != result.get("feedback_manifest_sha256"):
            raise MlpError("aimd_previous_feedback_plan_mismatch")
    elif envelope["operation"] != "plan_relabel":
        raise MlpError("mlp_detail_unavailable", "relabel_resume")
    if not envelope.get("relabel_plan"):
        raise MlpError("mlp_relabel_history_unavailable")
    plan = PlanOperation.model_validate(envelope["relabel_plan"])
    history = list(dict.fromkeys((*plan.previous_plans, plan_ref)))
    labels = list(plan.known_labels)
    if plan.retry_feedback:
        # Previous retries also carried accepted frames, even when the new
        # feedback contains only failures.
        labels.append(plan.retry_feedback)
    if feedback:
        # Preserve even an all-failed return as an inspectable pin. Its empty
        # frames array excludes no geometry and never releases a reservation.
        labels.append(feedback)
    inputs = plan.model_dump(mode="json", exclude_none=True, exclude={"retry_feedback"})
    inputs["previous_plans"] = [ref.model_dump(mode="json") for ref in history]
    inputs["known_labels"] = [ref.model_dump(mode="json") for ref in dict.fromkeys(labels)]
    # Check pins and existing request bounds before suggesting the handoff;
    # do not silently drop reservations to fit the history window.
    next_plan = PlanOperation.model_validate(inputs)
    _read_sources(project, scope, next_plan, relabel_resume=True)
    inputs.pop("budget")
    return {
        "plan_inputs": inputs,
        "budget_required": True,
        "scope": "pinned_branch_only_check_other_plans_and_returns_separately",
        "prior_cost_is_payment": False,
        "feedback_plan": plan_ref.model_dump(mode="json"),
        "prior_retry_feedback": plan.retry_feedback.model_dump(mode="json") if plan.retry_feedback else None,
        "retry_feedback_for_review": (
            feedback.model_dump(mode="json") if feedback and (result["rejected"] or result["missing_frame_ids"])
            else None
        ),
    }


def inspect_mlp_workflow(arguments, *, project: Path):
    try:
        started = perf_counter()
        spec = MlpReadRequest.model_validate(arguments)
        scope = (
            worker_artifact_read_root(Path(spec.artifact_read_root))
            if spec.artifact_read_root
            else None
        )
        request = spec.request
        if isinstance(request, ReviewRelaxations):
            if spec.scoring_index is not None:
                raise MlpError("scoring_index_not_applicable")
            return _review_relaxations(project, scope, request)
        if spec.scoring_index is not None:
            if request.section != "scoring_forces":
                raise MlpError("mlp_scoring_index_requires_force_page")
            indexed = _read_scoring_index(spec, project, scope)
            if indexed is not None:
                value, request_sha = indexed
                return {
                    "status": "ok",
                    "section": request.section,
                    "value": value,
                    "receipt": request.receipt.model_dump(mode="json"),
                    "operation": "plan_relabel",
                    "request_sha256": request_sha,
                    "integrity_scope": "indexed_blocks",
                    "source_read_seconds": perf_counter() - started,
                }
        raw = _read_ref(project, scope, request.receipt)
        source_read_seconds = perf_counter() - started
        cached = not spec.cold_read and len(raw) <= MAX_CACHED_INSPECTION_BYTES
        envelope, result = (
            _inspection_document(raw) if cached else _inspection_document.__wrapped__(raw)
        )
        section = request.section
        if section == "summary":
            value = _summary(result)
        elif section == "relabel_resume":
            value = _relabel_resume(project, scope, request.receipt, envelope, result)
        elif section == "relaxation_seed":
            if envelope["operation"] != "relax":
                raise MlpError("mlp_detail_unavailable", section)
            value = relaxation_seed(result, request.seed_preview, include_force_review=request.include_force_review)
        elif section in {"trajectory_extxyz", "candidates_extxyz"}:
            if envelope["operation"] != "dynamics":
                raise MlpError("mlp_detail_unavailable", section)
            field = "relabel_candidates" if section == "candidates_extxyz" else "frames"
            rows = result[field]
            value = _page(rows, request)
            page = value.pop("items")
            value["extxyz"] = trajectory_segment_extxyz(
                {**result, field: page, f"{field}_sha256": digest(page)},
                candidates_only=section == "candidates_extxyz",
            )
        elif section == "relabel_extxyz":
            if envelope["operation"] != "plan_relabel":
                raise MlpError("mlp_detail_unavailable", section)
            rows = result["manifest"]["frames"]
            value = _page(rows, request)
            value["extxyz"] = relabel_extxyz(value.pop("items"))
        elif section in {"neb_path", "neb_candidates"}:
            if envelope["operation"] != "neb":
                raise MlpError("mlp_detail_unavailable", section)
            field = "path" if section == "neb_path" else "relabel_candidates"
            value = _page(result.get(field, []), request)
        elif section == "scoring_forces":
            manifest = result.get("manifest", {})
            if "scoring" not in manifest:
                raise MlpError("mlp_detail_unavailable", section)
            rows = _force_rows(manifest)
            value = {
                **_page(rows, request, max_limit=FORCE_PAGE_LIMIT),
                "force_convention": FORCE_SCORING_CONVENTION,
            }
        else:
            value = result.get(section)
            if section == "generation_comparison" and isinstance(value, dict):
                value = {
                    **{key: fields for key, fields in value.items() if key != "trajectories"},
                    "frames": _page(value["frames"], request),
                }
            if section == "generation_trajectories":
                value = result.get("generation_comparison", {}).get("trajectories")
            if section == "validation_records":
                value = result.get("validation", {}).get("records")
            elif section == "evaluation_metrics":
                value = result.get("metrics", result.get("validation", {}).get("metrics"))
            elif section == "manifest_frames":
                value = result.get("manifest", {}).get("frames")
            elif section in {
                "dataset_labels", "dataset_quality", "dataset_diff", "dataset_export", "dataset_mace_extxyz",
                "dataset_prediction_extxyz", "dataset_prediction_errors", "dataset_prediction_summary",
            } and "shards" in result:
                value = _dataset_detail(project, scope, request, result)
            elif section == "force_calibration_strata":
                value = result.get("force_calibration", {}).get("strata")
            elif section == "calibration_stratum_coverage":
                value = result.get("force_calibration", {}).get("stratum_coverage")
            elif section == "manifest" and value is not None:
                value = {key: item for key, item in value.items() if key != "scoring"}
            if value is None:
                raise MlpError("mlp_detail_unavailable", section)
            if isinstance(value, list):
                value = _page(value, request)
        return {
            "status": "ok",
            "section": section,
            "value": deepcopy(value) if cached else value,
            "integrity_scope": "receipt_fallback" if spec.scoring_index else "receipt",
            "source_read_seconds": source_read_seconds,
            "receipt": request.receipt.model_dump(mode="json"),
            "operation": envelope["operation"],
            "request_sha256": envelope["request_sha256"],
        }
    except (
        ValueError,
        RuntimeError,
        OSError,
        OverflowError,
        ImportError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        return _failure(exc, "mlp_inspection")
