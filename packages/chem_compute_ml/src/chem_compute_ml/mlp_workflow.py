"""Bounded local MLP operations and verification of their JSON receipts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from time import perf_counter, sleep
from typing import Annotated, Literal

from chem_compute_core.engine_worker import worker_artifact_read_root, worker_local_input
from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
from pydantic import Field, field_validator, model_validator

from chem_compute_ml.mlp_aimd import (
    DISAGREEMENT_VERSION,
    FORCE_SCORING_CONVENTION,
    AimdFrameBinding,
    LocalRelabel,
    RelabelBudget,
    import_aimd_labels,
    plan_relabel_candidates,
    relabel_extxyz,
)
from chem_compute_ml.mlp_dynamics import (
    DynamicsRequest,
    run_mlp_dynamics,
    trajectory_segment_extxyz,
)
from chem_compute_ml.mlp_fitting import (
    MODEL_VERSION,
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
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    MlpLabeledFrame,
    Name,
    digest,
    geometry_key,
    json_bytes,
)

VERSION = "chem.compute.ml.mlp-workflow.v1"
OPERATION_REVISION = 8
MAX_ARTIFACT_BYTES = 24_000_000
MAX_CACHED_INSPECTION_BYTES = 1_048_576
FORCE_PAGE_LIMIT = 16


class FileRef(MlpInput):
    path: Name
    sha256: SHA256


class ModelRef(MlpInput):
    receipt: FileRef
    model_sha256: SHA256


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


class FrameSet(MlpInput):
    inline: tuple[MlpLabeledFrame, ...] = Field(default=(), max_length=128)
    imports: tuple[ImportRef, ...] = Field(default=(), max_length=16)

    @field_validator("imports")
    @classmethod
    def _unique_imports(cls, values):
        return tuple(dict.fromkeys(values))


class FitOperation(MlpInput):
    operation: Literal["fit"]
    frames: FrameSet
    settings: FitSettings
    initial: ModelRef | None = None
    independent_holdouts: tuple[FileRef, ...] = Field(default=(), max_length=8)


class EvaluateOperation(MlpInput):
    operation: Literal["validate"]
    frames: FrameSet
    model: ModelRef
    previous_evaluation: FileRef | None = None
    regression_tolerance: GenerationTolerance | None = None

    @model_validator(mode="after")
    def _tolerance_needs_previous(self):
        if self.regression_tolerance is not None and self.previous_evaluation is None:
            raise ValueError("regression_tolerance requires previous_evaluation")
        return self


class ScoreOperation(MlpInput):
    operation: Literal["score"]
    geometries: tuple[MlpGeometry, ...] = Field(default=(), max_length=128)
    model: ModelRef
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
    model: ModelRef
    steps: Annotated[int, Field(strict=True, ge=1, le=500)]
    previous: FileRef | None = None


class AimdEventRef(MlpInput):
    selection: FileRef
    parent_id: Name
    trajectory_id: Name
    electronic_state: MlpElectronicState


class PlanOperation(MlpInput):
    operation: Literal["plan_relabel"]
    segments: tuple[FileRef, ...] = Field(min_length=1, max_length=8)
    budget: RelabelBudget
    previous_plans: tuple[FileRef, ...] = Field(default=(), max_length=8)
    known_labels: tuple[FileRef, ...] = Field(default=(), max_length=8)
    protected_models: tuple[ModelRef, ...] = Field(default=(), max_length=8)
    comparison_models: tuple[ModelRef, ...] | None = Field(default=None, min_length=2, max_length=4)
    local: LocalRelabel | None = None
    aimd_events: tuple[AimdEventRef, ...] = Field(default=(), max_length=8)
    max_event_candidates: Annotated[int, Field(strict=True, ge=1, le=128)] | None = None
    reuse_scoring: FileRef | None = None

    @model_validator(mode="after")
    def _local_needs_models(self):
        if self.local is not None and not self.comparison_models:
            raise ValueError("local relabel windows require comparison_models")
        if self.aimd_events and (self.local is None or self.max_event_candidates is None):
            raise ValueError("aimd_events require local and max_event_candidates")
        if self.reuse_scoring is not None and not self.comparison_models:
            raise ValueError("reuse_scoring requires comparison_models")
        return self


class AimdOperation(MlpInput):
    operation: Literal["import_aimd"]
    report: FileRef
    bindings: tuple[AimdFrameBinding, ...] = Field(max_length=128)
    energy_reference: Name
    feedback_plan: FileRef | None = None
    previous_import: FileRef | None = None


class InspectOperation(MlpInput):
    operation: Literal["inspect"]
    receipt: FileRef
    section: Literal[
        "summary",
        "artifact",
        "checkpoint",
        "frames",
        "records",
        "relabel_candidates",
        "validation_records",
        "evaluation_metrics",
        "generation_comparison",
        "generation_trajectories",
        "label_audit",
        "manifest",
        "manifest_frames",
        "scoring_forces",
        "trajectory_extxyz",
        "candidates_extxyz",
        "relabel_extxyz",
    ] = "summary"
    offset: Annotated[int, Field(strict=True, ge=0)] = 0
    limit: Annotated[int, Field(strict=True, ge=1, le=128)] = 20


Operation = Annotated[
    FitOperation
    | EvaluateOperation
    | ScoreOperation
    | DynamicsOperation
    | PlanOperation
    | AimdOperation,
    Field(discriminator="operation"),
]


class MlpWorkflowRequest(MlpInput):
    project_root: Name
    artifact_read_root: Name | None = None
    output_dir: Name
    compact: bool = True
    request: Operation


class MlpReadRequest(MlpInput):
    project_root: Name
    artifact_read_root: Name | None = None
    cold_read: bool = False
    request: InspectOperation


def _file_sha(data):
    return hashlib.sha256(data).hexdigest()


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


def _read_ref(project, scope, reference, *, max_bytes=MAX_ARTIFACT_BYTES):
    path = worker_local_input(reference.path, project_root=project, artifact_read_root=scope)
    with PinnedOutputDirectory(path.parent) as directory:
        raw, _ = directory.read_bytes(path.name, max_bytes=max_bytes)
    if _file_sha(raw) != reference.sha256:
        raise MlpError("mlp_source_digest_mismatch", path.name)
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
    for key in (
        "report",
        "previous",
        "feedback_plan",
        "previous_import",
        "previous_evaluation",
        "reuse_scoring",
    ):
        reference = getattr(operation, key, None)
        if reference is not None:
            yield reference
    for key in ("model", "initial"):
        model = getattr(operation, key, None)
        if model is not None:
            yield model.receipt
    frames = getattr(operation, "frames", None)
    if frames is not None:
        yield from (reference.file_ref() for reference in frames.imports)
    yield from getattr(operation, "segments", ())
    yield from getattr(operation, "previous_plans", ())
    yield from getattr(operation, "independent_holdouts", ())
    yield from getattr(operation, "known_labels", ())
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


def _frames(source, receipts):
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
    if not 1 <= len(frames) <= 128:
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


def _perform(operation, receipts, *, runtime=None):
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
            return import_aimd_labels(
                receipts[operation.report],
                operation.bindings,
                energy_reference=operation.energy_reference,
                expected_manifest=manifest,
                previous=previous,
            )
        case FitOperation():
            options = operation.settings.model_dump(mode="json")
            frames = _frames(operation.frames, receipts)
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
                _frames(operation.frames, receipts),
                previous=previous,
                tolerance=operation.regression_tolerance,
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
        case DynamicsOperation():
            previous, previous_sha = None, None
            if operation.previous:
                result = _result_envelope(receipts[operation.previous], "dynamics")
                previous, previous_sha = result["checkpoint"], result["checkpoint_sha256"]
            return run_mlp_dynamics(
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
            previous_scoring = None
            if ref := operation.reuse_scoring:
                envelope = receipts[ref]
                prior = _result_envelope(envelope, "plan_relabel")["manifest"]
                if envelope.get("runtime_versions") != (runtime or _runtime(operation)):
                    raise MlpError("mlp_relabel_scoring_provenance_mismatch")
                previous_scoring = _plan_force_table(prior)
            protected = []
            protected_refs = set(operation.protected_models)
            if operation.local is not None:
                protected_refs.update(comparison_refs)
            verified_refs = (
                protected_refs.union(comparison_refs)
                if previous_scoring is not None
                else protected_refs
            )
            for ref in refs:
                if ref not in verified_refs:
                    continue
                artifact, sha = models[ref]
                model = PotentialArtifact.model_validate(artifact)
                if digest(model.model_dump(mode="json")) != sha:
                    raise MlpError("mlp_model_provenance_mismatch")
                if ref in protected_refs:
                    protected.append(model)
            manifest = plan_relabel_candidates(
                [_result_envelope(receipts[ref], "dynamics") for ref in operation.segments],
                operation.budget,
                [
                    _result_envelope(receipts[ref], "plan_relabel")["manifest"]
                    for ref in operation.previous_plans
                ],
                [
                    row
                    for ref in operation.known_labels
                    for row in _result_envelope(receipts[ref], "import_aimd")["frames"]
                ],
                protected,
                comparison,
                operation.local,
                aimd_events=[(ref, receipts[ref.selection]) for ref in operation.aimd_events],
                max_event_candidates=operation.max_event_candidates,
                previous_scoring=previous_scoring,
            )
            return {"status": manifest["status"], "manifest": manifest}
    raise MlpError("unsupported_mlp_operation")


def _runtime(operation):
    names = (
        ("numpy", "ase", "chgnet", "torch")
        if operation.operation in {"fit", "score", "validate", "dynamics"}
        or (isinstance(operation, PlanOperation) and operation.comparison_models)
        else ("numpy", "ase")
    )
    return {name: importlib.metadata.version(name) for name in names}


def _summary(result):
    hidden = {
        "artifact",
        "checkpoint",
        "frames",
        "records",
        "relabel_candidates",
        "last_good",
        "manifest",
        "holdout_identity",
        "label_audit",
        "generation_comparison",
        "boundary",
    }
    summary = {name: value for name, value in result.items() if name not in hidden}
    for name in ("frames", "records", "relabel_candidates"):
        if name in result:
            summary[f"{name}_count"] = len(result[name])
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
    if "metrics" in summary:
        summary["metrics"] = _compact_metrics(result["metrics"])
    if comparison := result.get("generation_comparison"):
        summary["generation_comparison"] = {
            key: value for key, value in comparison.items() if key not in {"frames", "trajectories"}
        }
    return summary


def _compact_metrics(metrics):
    return {split: {"overall": strata["overall"]} for split, strata in metrics.items()}


def _lock_output(directory):
    import fcntl

    deadline = perf_counter() + 4
    while True:
        try:
            fcntl.flock(directory.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError as exc:
            if perf_counter() >= deadline:
                raise MlpError("mlp_output_busy") from exc
            sleep(0.025)


def _read_sources(project, scope, operation):
    sources = {}
    remaining_bytes = MAX_ARTIFACT_BYTES
    for ref in dict.fromkeys(_source_refs(operation)):
        source = _read_ref(project, scope, ref, max_bytes=remaining_bytes)
        remaining_bytes -= len(source)
        sources[ref] = source
    return sources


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
        sources = _read_sources(project, scope, operation)
        source_read_seconds = perf_counter() - started
        runtime = _runtime(operation)
        request_sha = digest(
            [VERSION, OPERATION_REVISION, MODEL_VERSION, runtime, operation.model_dump(mode="json")]
        )
        filename = f"mlp-{name}-{request_sha}.json"
        with PinnedOutputDirectory(output) as directory:
            _lock_output(directory)
            try:
                raw, _ = directory.read_bytes(filename, max_bytes=MAX_ARTIFACT_BYTES)
            except FileNotFoundError:
                raw = None
            if raw is None:
                reused = False
                decoded = {ref: _decode(source) for ref, source in sources.items()}
                result = _perform(operation, decoded, runtime=runtime)
                if (
                    result["status"] in {"blocked", "failed"}
                    and not {"artifact", "holdout_identity", "records"} & result.keys()
                ):
                    return result
                envelope = {
                    "version": VERSION,
                    "operation": name,
                    "request_sha256": request_sha,
                    "runtime_versions": runtime,
                    "result_sha256": digest(result),
                    "result": result,
                }
                raw = json_bytes(envelope)
                if len(raw) > MAX_ARTIFACT_BYTES:
                    raise MlpError("mlp_result_byte_budget_exceeded")
                directory.verify()
                publish_new_bytes(Path(filename), raw, parent_fd=directory.fd)
                directory.verify()
            else:
                reused = True
                result = _result_envelope(_decode(raw), name, request_sha)
        comparison = result.get("manifest", {}).get("comparison", {})
        requested = name in {"fit", "score", "validate", "dynamics"} or bool(
            isinstance(operation, PlanOperation) and operation.comparison_models
        )
        performed = not reused and (
            name in {"fit", "score", "validate", "dynamics"} or bool(comparison.get("model_loads"))
        )
        response = _summary(result) if spec.compact else dict(result)
        if not spec.compact and comparison:
            response["manifest"] = {
                key: value for key, value in result["manifest"].items() if key != "scoring"
            }
        return {
            **response,
            "operation": name,
            "request_sha256": request_sha,
            "receipt": {"path": str(output / filename), "sha256": _file_sha(raw)},
            "files_written": not reused,
            "reused": reused,
            "source_read_seconds": source_read_seconds,
            "source_mode": "real.local" if performed else "mcp.handler",
            "backend": "ml" if performed else "local.file",
            "execution_requested": requested,
            "execution_performed": performed,
            "execution_completed": performed
            and (result["status"] == "ok" or result.get("training_completed", False)),
            "output_collected": True,
            "output_parsed": True,
            "integrity_passed": True,
            "output_hash": _file_sha(raw),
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
        raw = _read_ref(project, scope, request.receipt)
        source_read_seconds = perf_counter() - started
        cached = not spec.cold_read and len(raw) <= MAX_CACHED_INSPECTION_BYTES
        envelope, result = (
            _inspection_document(raw) if cached else _inspection_document.__wrapped__(raw)
        )
        section = request.section
        if section == "summary":
            value = _summary(result)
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
        elif section == "scoring_forces":
            manifest = result.get("manifest", {})
            if "scoring" not in manifest:
                raise MlpError("mlp_detail_unavailable", section)
            scoring = _plan_force_table(manifest)
            rows = [
                {
                    "model_sha256": model,
                    "geometry_sha256": geometry,
                    "forces_ev_per_angstrom": forces,
                }
                for model, entries in sorted(scoring.items())
                for geometry, forces in sorted(entries.items())
            ]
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
