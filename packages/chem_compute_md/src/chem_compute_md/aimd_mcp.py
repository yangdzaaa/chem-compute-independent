"""Project-local request and response contracts for the AIMD domain tool."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import stat
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from .aimd_models import (
    EXPORT_SCHEMA,
    BiasOptions,
    DisplacementOptions,
    SamplingOptions,
    SamplingWindow,
    Segment,
    SelectionOptions,
    TrajectorySourceError,
    VibrationOptions,
)

PathText = Annotated[str, Field(min_length=1, max_length=4096)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
AtomMap = Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1, max_length=50000)]
Step = Annotated[int, Field(ge=-(2**63), le=2**63 - 1)]
Energy = Literal["potential_ev", "electronic_free_energy_ev"]
WireDetail = Literal["summary", "full"]
MAX_RESPONSE_BYTES = 512_000
MAX_MANIFEST_BYTES = 16_000_000
MAX_SELECTION_ATOMS = 50_000


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    store_path: PathText = Field(description="Project-local AIMD SQLite cache path.")


class RingPolymerOptions(SamplingWindow):
    first_saved_step: int = Field(ge=0, le=2**63 - 1)
    first_time_fs: float = Field(ge=0)
    timestep_fs: float = Field(gt=0)
    save_stride: int = Field(default=1, ge=1)
    pbc: tuple[bool, bool, bool] = (True, True, True)
    max_link_distance_angstrom: float | None = Field(
        default=None,
        gt=0,
        description="Use minimum-image bead links under this bound. Omit for already unwrapped beads.",
    )
    max_frames: int = Field(default=512, ge=1, le=4096)
    max_export_bytes: int | None = Field(default=None, ge=1)


class RingPolymer(BaseModel):
    model_config = Request.model_config

    operation: Literal["ipi_centroid"]
    bead_paths: list[PathText] = Field(min_length=2, max_length=64)
    options: RingPolymerOptions
    destination: PathText | None = None


class EngineRunInspection(BaseModel):
    model_config = Request.model_config

    operation: Literal["inspect_engine_run"]
    qe_xml_path: PathText | None = Field(
        default=None, description="Optional project-local QE data-file-schema.xml for creator version "
                                  "inspection. Use full stdout for a paired check; no checkpoint restoration.",
    )
    engine: Literal["cp2k", "qe"]
    input_path: PathText
    output_path: PathText | None = None
    log_mode: Literal["excerpt", "full"] = Field(
        default="excerpt",
        description="Read the first and last 256 KiB, or stream and hash a stable stdout in full.",
    )
    artifacts: dict[PathText, PathText] = Field(
        default_factory=dict,
        max_length=32,
        description="Map literal input file references to staged project-local copies.",
    )
    expected_version: str | None = Field(default=None, min_length=1, max_length=64)


class Ingest(Request):
    operation: Literal["ingest"]
    start_segment: int = Field(
        default=0,
        ge=0,
        le=127,
        description="Zero-based start of a suffix window. Earlier segments are left untouched and verified on read.",
    )
    replace_open_tail_paths: bool = Field(
        default=False,
        description="Allow replacement artifact paths for the last open segment if its committed frames match.",
    )
    replace_changed_suffix: bool = Field(
        default=False,
        description=(
            "Atomically replay from the first changed sealed segment through the supplied suffix. "
            "Use after parser_refresh_from_segment, including legacy XYZ or vasprun.xml checks."
        ),
    )
    segments: list[Segment] = Field(
        min_length=1,
        max_length=128,
        description="Complete ordered prefix plus new segments. Only the final segment can be open. Timing is in fs.",
    )


class Inspect(Request):
    operation: Literal["inspect"]
    segment_offset: int = Field(default=0, ge=0)
    segment_limit: int = Field(default=8, ge=1, le=32)
    check_integrity: bool = Field(
        default=False, description="Check SQLite structure and indexes with PRAGMA integrity_check."
    )
    report_stale_segments: bool = Field(
        default=False,
        description="Report per-segment source verification without reading stale frames.",
    )


class Frame(Request):
    operation: Literal["frame"]
    step: Step = Field(description="Global step after applying the segment step offset.")
    atom_offset: int = Field(default=0, ge=0, description="Zero-based starting atom index.")
    atom_limit: int = Field(default=2048, ge=1, le=2048)


class Analyze(Request):
    operation: Literal["analyze"]
    options: SamplingOptions = Field(default_factory=SamplingOptions)
    detail: WireDetail = "summary"


class BiasColvar(BaseModel):
    model_config = Request.model_config

    cv_field: str = Field(min_length=1, max_length=128, pattern=r"^[^\s]+$")
    rbias_field: str = Field(min_length=1, max_length=128, pattern=r"^(?:[^\s]+\.)?rbias$")
    time_unit: Literal["fs", "ps", "ns"]
    first_step: Step = Field(description="Global trajectory step of the first COLVAR row.")
    step_interval: int = Field(ge=1, le=2**63 - 1, description="Global step increment per COLVAR row.")
    time_offset_fs: float = Field(default=0, description="Add to COLVAR time after conversion to fs.")

    @model_validator(mode="after")
    def distinct_columns(self) -> BiasColvar:
        if self.cv_field in {"time", self.rbias_field}:
            raise ValueError("COLVAR time, CV and rbias fields must be distinct")
        return self


class BiasEvidence(Request):
    operation: Literal["bias_evidence"]
    observation_path: PathText
    observation_sha256: Digest
    options: BiasOptions
    colvar: BiasColvar | None = Field(
        default=None, description="Read native PLUMED COLVAR rbias for well-tempered metadynamics."
    )
    detail: WireDetail = "summary"

    @model_validator(mode="after")
    def colvar_method(self) -> BiasEvidence:
        if self.colvar is not None and self.options.method.kind != "well_tempered_metadynamics":
            raise ValueError("native COLVAR rbias requires well_tempered_metadynamics")
        return self


class BlueMoonWindow(Request):
    observation_path: PathText
    observation_sha256: Digest
    options: BiasOptions


class BlueMoonIntegration(BaseModel):
    """Integrate constrained gradients. Block SEMs assume independent windows and shared trapezoid endpoints."""

    model_config = Request.model_config

    operation: Literal["integrate_blue_moon"]
    windows: list[BlueMoonWindow] = Field(min_length=2, max_length=32)


class EvidenceRequest(Request):
    expected_evidence_sha256: Digest | None = Field(
        default=None,
        description="Pin a preceding page's trajectory and analysis input fingerprint.",
    )


class Vibrations(EvidenceRequest):
    operation: Literal["vibrations"]
    options: VibrationOptions
    destination: PathText | None = Field(
        default=None,
        description="With execute=true, save all in-band bins and groups, VACF and plots to a new project directory. Velocity power, not IR absorption.",
    )
    bin_offset: int = Field(default=0, ge=0, le=8191)
    bin_limit: int = Field(default=512, ge=1, le=2048)
    group_offset: int = Field(default=0, ge=0)
    group_limit: int = Field(default=4, ge=1, le=8)
    detail: WireDetail = "full"


class VelocityReport(BaseModel):
    model_config = Request.model_config

    label: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,19}$")
    manifest_path: PathText
    manifest_sha256: Digest


class CompareVibrations(BaseModel):
    model_config = Request.model_config

    operation: Literal["compare_vibrations"]
    reports: list[VelocityReport] = Field(min_length=2, max_length=6)
    frequency_edges_thz: list[Annotated[float, Field(ge=0)]] = Field(
        min_length=2, max_length=33,
        description="Strictly increasing frequency edges. Include bin centers on the left; only the final band includes its right edge.",
    )
    destination: PathText | None = None


class Displacement(EvidenceRequest):
    operation: Literal["displacement"]
    options: DisplacementOptions
    detail: WireDetail = "summary"


class ExportWindow(Request):
    operation: Literal["export_window"]
    first_step: Step
    last_step: Step
    destination: PathText
    max_export_bytes: int | None = Field(default=None, ge=1)


class EventPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=8, ge=1, le=32)


class ForceDisagreementScore(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    step: Step
    score_ev_per_angstrom: float = Field(ge=0)


class ForceDisagreement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    source_ref: Annotated[str, Field(min_length=1, max_length=256)]
    scores: list[ForceDisagreementScore] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def unique_steps(self) -> ForceDisagreement:
        if len({item.step for item in self.scores}) != len(self.scores):
            raise ValueError("force disagreement requires one score per retry step")
        return self


class SelectionFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    selection_manifest_path: PathText
    selection_manifest_sha256: Digest
    training_manifest_path: PathText
    training_manifest_sha256: Digest
    split: Literal["train", "validation", "test"]
    retry_steps: list[Step] = Field(default_factory=list, max_length=128)
    force_disagreement: ForceDisagreement | None = Field(
        default=None, description="Caller-supplied force disagreement ranking for retry steps."
    )


class PriorEventSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    manifest_path: PathText
    manifest_sha256: Digest


class Select(EvidenceRequest):
    operation: Literal["select"]
    options: SelectionOptions
    feedback: SelectionFeedback | None = None
    prior_event_selections: list[PriorEventSelection] = Field(
        default_factory=list,
        max_length=8,
        description="Pinned selection bundles whose exact event observations are excluded as replay.",
    )
    event_page: EventPage | None = Field(
        default=None,
        description="Read event windows without sampling or publishing representative frames.",
    )
    frame_page: EventPage | None = Field(
        default=None,
        description="Page representative frames by ordinal with a pinned evidence fingerprint.",
    )
    cache_selection: bool = Field(
        default=False,
        description="With execute=true and frame_page, materialize or repair the selection in the AIMD store.",
    )
    destination: PathText | None = Field(
        default=None, description="New project-local bundle directory."
    )
    detail: WireDetail = "summary"


class LabelLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    frame_id: Digest
    label_step: Step
    source_to_label_atom_index: AtomMap = Field(
        description="Complete zero-based permutation from selected atoms to single-point atoms."
    )


class Label(Request, LabelLocation):
    operation: Literal["label"]
    energy_kind: Energy
    detail: WireDetail = "summary"


class StressCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    tensor_ev_per_angstrom3: list[float] = Field(
        min_length=6, max_length=6, description="Tensile-positive xx, yy, zz, yz, xz, xy."
    )
    absolute_tolerance_ev_per_angstrom3: float = Field(gt=0)


class BoundLabel(LabelLocation):
    label_store_path: PathText
    expected_artifact_sha256: Digest | None = None
    expected_artifact_hashes: dict[str, Digest] | None = Field(
        default=None,
        min_length=1,
        max_length=10,
        description="Exact role-to-SHA-256 mapping, including force and convergence side files.",
    )
    expected_stress: StressCheck | None = Field(
        default=None, description="Optional independent per-component label stress check."
    )


class MlpBackfill(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    split: Literal["train", "validation", "test"]
    energy_reference: Annotated[str, Field(min_length=1, max_length=128)]
    require_stress_tensor: bool = Field(
        default=False,
        description="Require a six-component Cauchy stress tensor on every new or reused label.",
    )
    previous_manifest_path: PathText | None = None
    previous_manifest_sha256: Digest | None = None
    reuse_frame_ids: list[Digest] = Field(
        default_factory=list,
        max_length=128,
        description="Reuse accepted EXTXYZ artifacts recorded by the pinned previous bundle, including inherited artifacts.",
    )
    retract_frame_ids: list[Digest] = Field(
        default_factory=list,
        max_length=128,
        description="Withdraw accepted labels from the pinned lineage within its existing split.",
    )


class Bind(Request):
    operation: Literal["bind"]
    selection_manifest_path: PathText
    selection_manifest_sha256: Digest
    labels: list[BoundLabel] = Field(
        max_length=128, description="May be empty when publishing verified reused label artifacts."
    )
    method_ref: Annotated[str, Field(min_length=1, max_length=256)]
    energy_kind: Energy
    max_export_bytes: int | None = Field(default=None, ge=1)
    mlp_backfill: MlpBackfill | None = None
    destination: PathText | None = Field(
        default=None, description="New project-local training bundle directory."
    )
    detail: WireDetail = "summary"

    @model_validator(mode="after")
    def check_label_batch(self) -> Bind:
        if not self.labels and not (
            self.mlp_backfill
            and (self.mlp_backfill.reuse_frame_ids or self.mlp_backfill.retract_frame_ids)
        ):
            raise ValueError("bind requires new labels, reusable frame IDs or retractions")
        return self


REQUEST = TypeAdapter(
    Annotated[
        Ingest
        | EngineRunInspection
        | Inspect
        | Frame
        | Analyze
        | BiasEvidence
        | BlueMoonIntegration
        | RingPolymer
        | Vibrations
        | CompareVibrations
        | Displacement
        | ExportWindow
        | Select
        | Label
        | Bind,
        Field(discriminator="operation"),
    ]
)


class ProjectPaths:
    def __init__(self, root: Path, resolve_scoped: Callable[[Path], Path]):
        self.root = root
        self.resolve_scoped = resolve_scoped

    def file(self, value: str | Path) -> Path:
        path = self.resolve_scoped(Path(value))
        _regular_file(path)
        return path

    def store(self, value: str, *, create: bool = False) -> Path:
        path = self.resolve_scoped(Path(value))
        if not create or path.exists():
            _regular_file(path)
        elif not path.parent.is_dir():
            raise ValueError("cache_parent_directory_missing")
        for extension in ("-journal", "-wal", "-shm"):
            sidecar = self.resolve_scoped(path.with_name(path.name + extension))
            _regular_file(sidecar, missing_ok=True)
        return path

    def destination(self, value: str | None) -> Path | None:
        if value is None:
            return None
        path = self.resolve_scoped(Path(value))
        if path.exists():
            raise FileExistsError("destination_already_exists")
        if not path.parent.is_dir():
            raise ValueError("destination_parent_directory_missing")
        return path


def _regular_file(path: Path, *, missing_ok: bool = False) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return
        raise
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise ValueError("project_file_must_be_regular_and_unlinked")


def _window(items, offset, limit):
    return {
        "items": items[offset : offset + limit],
        "count": len(items),
        "offset": offset,
        "next_offset": offset + limit if offset + limit < len(items) else None,
    }


def _summary_metadata(result):
    segments = result.pop("segments")
    symbols = result.pop("symbols")
    result["segment_count"] = len(segments)
    result["atom_count"] = len(symbols)
    return result, segments


def _frame_page(frame, request):
    symbols = frame["symbols"]
    if request.atom_offset >= len(symbols):
        raise ValueError("atom_offset_out_of_range")
    keys = ("symbols", "positions_angstrom", "forces_ev_per_angstrom", "velocities_angstrom_per_fs")
    end = request.atom_offset + request.atom_limit
    frame["atom_count"] = len(symbols)
    frame["atom_offset"] = request.atom_offset
    frame["next_atom_offset"] = end if end < len(symbols) else None
    for key in keys:
        if frame.get(key) is not None:
            frame[key] = frame[key][request.atom_offset : end]
    if review := frame.get("qe_relax_force_review"):
        for key in ("if_pos", "projected_forces_ev_per_angstrom"):
            if key in review:
                review[key] = review[key][request.atom_offset : end]
    return frame


def _manifest_receipt(result):
    if "manifest_path" in result:
        with Path(result["manifest_path"]).open("rb") as handle:
            result["manifest_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        result["files_written"] = True


def _load_pinned_manifest(paths, filename, sha256, kind):
    path = paths.file(filename)
    with path.open("rb") as handle:
        raw = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{kind}_manifest_hash_or_size_mismatch")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != EXPORT_SCHEMA:
        raise ValueError(f"{kind}_manifest_required")
    return manifest


def _bind(paths, store, request, destination):
    from .aimd_sampling_export import (
        bind_aimd_dft_labels,
        read_selection_identity,
        read_single_point_frame,
        verify_aimd_event_evidence,
    )
    from .aimd_trajectory import trajectory_metadata, trajectory_snapshot

    manifest = _load_pinned_manifest(
        paths, request.selection_manifest_path, request.selection_manifest_sha256, "selection"
    )
    if not isinstance(manifest.get("frames"), list) or not manifest["frames"]:
        raise ValueError("selection_manifest_required")
    backfill = request.mlp_backfill
    previous = previous_bundle = None
    if backfill is not None:
        if bool(backfill.previous_manifest_path) != bool(backfill.previous_manifest_sha256):
            raise ValueError("previous MLP manifest requires both path and SHA-256")
        if backfill.previous_manifest_path is not None:
            previous_bundle = _load_pinned_manifest(
                paths, backfill.previous_manifest_path, backfill.previous_manifest_sha256, "MLP"
            )
            previous = previous_bundle.get("mlp_lineage")
            if not isinstance(previous, dict):
                raise ValueError("previous MLP manifest lacks lineage")
    with trajectory_snapshot(store, check_source=paths.file) as connection:
        metadata = trajectory_metadata(connection, extent=False)
        segments = metadata["segments"]
        verify_aimd_event_evidence(manifest, segments)
        stale = metadata.get("parser_refresh_from_segment", len(segments))

        def identity(step):
            frame = read_selection_identity(connection, metadata, step)
            if frame["source"]["segment"] >= stale:
                raise ValueError(
                    "refresh mother trajectory with replace_changed_suffix before binding"
                )
            return frame

        checked_prefix = 0
        for item in manifest["frames"]:
            expected = identity(item["step"])
            if any(item.get(key) != value for key, value in expected.items()):
                raise ValueError("selection_manifest_frame_does_not_match_store")
            # frame_id pins the selected segment only. A GEO_OPT restart
            # annotation also depends on earlier segments, but not later appends.
            index = expected["source"]["segment"]
            boundary = segments[index]["companions"].get("cp2k_optimization_boundary")
            if boundary is None and "source_optimization_boundary" not in item:
                continue
            archived = manifest.get("source_segments")
            if not isinstance(archived, list) or len(archived) <= index:
                raise ValueError("selection lacks CP2K restart sources; verify the originals and reselect")
            while checked_prefix < index:
                old, new = archived[checked_prefix], segments[checked_prefix]
                keys = ("task_ref", "method_ref", "trajectory_id", "step_offset", "cp2k_position_unit")
                if (
                    not isinstance(old, dict) or not isinstance(old.get("source"), dict)
                    or old.get("artifacts") != new["artifacts"]
                    or any(old["source"].get(key) != new["source"].get(key) for key in keys)
                ):
                    raise ValueError(
                        f"CP2K optimization source segment {checked_prefix} differs from the selection; "
                        "verify the original inputs, XYZ and logs or reselect the intended geometry"
                    )
                checked_prefix += 1
            if ("source_optimization_boundary" in item and
                    item["source_optimization_boundary"] != (boundary or {"check": "unverified"})):
                raise ValueError("CP2K restart evidence changed; inspect the boundary and reselect")
        manifest["source_segments"] = segments
        if manifest.get("trajectory_id") != segments[0]["source"].get("trajectory_id"):
            raise ValueError("selection_manifest_mother_trajectory_does_not_match_store")
        if backfill is not None and backfill.retract_frame_ids:
            previous = _retract_labels(manifest, backfill, previous_bundle)
        if previous is not None:
            pinned = previous.get("trajectory_frame_ids", {}).get(manifest["trajectory_id"], {})
            for step, frame_id in pinned.items():
                restored = identity(int(step))
                if restored["frame_id"] != frame_id:
                    raise ValueError(f"accepted MLP frame source changed at step {step}")
    reused = _reused_bindings(paths, request, manifest, previous_bundle)
    source_scf = {item["frame_id"]: item["source_scf"] for item in manifest["frames"]}
    groups = defaultdict(list)
    for label in request.labels:
        groups[label.label_store_path].append(label)
    labels = []
    rejected = []
    for label_store, entries in groups.items():
        try:
            frame = read_single_point_frame(paths.store(label_store), check_source=paths.file)
        except (OSError, sqlite3.DatabaseError, ValueError) as exc:
            rejected.extend(dict(frame_id=item.frame_id, reason=str(exc)) for item in entries)
        else:
            for item in entries:
                try:
                    label = _bound_label(frame, item, request.energy_kind)
                    if (
                        backfill is not None
                        and backfill.require_stress_tensor
                        and label["stress_ev_per_angstrom3"] is None
                    ):
                        raise ValueError("MLP label requires tensor stress evidence")
                    labels.append(label)
                except ValueError as exc:
                    refusal = dict(frame_id=item.frame_id, reason=str(exc))
                    if item.frame_id in source_scf and frame["step"] == item.label_step:
                        refusal.update(source_scf=source_scf[item.frame_id], candidate_scf=frame["scf"])
                    rejected.append(refusal)
    return bind_aimd_dft_labels(
        manifest,
        labels,
        method_ref=request.method_ref,
        energy_kind=request.energy_kind,
        destination=destination,
        max_export_bytes=request.max_export_bytes,
        source_rejections=rejected,
        mlp_split=backfill.split if backfill is not None else None,
        mlp_energy_reference=backfill.energy_reference if backfill is not None else None,
        previous_mlp_lineage=previous,
        selection_manifest_sha256=request.selection_manifest_sha256,
        reused_labels=reused,
        label_stores_read=len(groups),
        retracted_labels=backfill.retract_frame_ids if backfill else (),
    )


def _retract_labels(selection, backfill, bundle):
    """Remove active labels while retaining source, geometry and split assignments."""
    retract = set(backfill.retract_frame_ids)
    if bundle is None or len(retract) != len(backfill.retract_frame_ids):
        raise ValueError("retractions require distinct frame IDs and a pinned previous MLP bundle")
    if retract.intersection(backfill.reuse_frame_ids):
        raise ValueError("a label cannot be reused and retracted in one iteration")
    lineage = bundle["mlp_lineage"]
    mother = selection.get("trajectory_id")
    if lineage["trajectory_splits"].get(mother) != backfill.split:
        raise ValueError("retractions must keep the mother trajectory split")
    pinned = lineage["trajectory_frame_ids"].get(mother, {})
    steps = {step for step, frame_id in pinned.items() if frame_id in retract}
    bindings = {item["frame_id"]: item for item in bundle["mlp_bindings"].values()}
    bindings.update({item["frame_id"]: item["binding"] for item in bundle["reused_labels"]})
    active_tasks = lineage.get("frame_label_tasks", {}).copy()
    for frame_id in retract:
        if frame_id not in active_tasks and frame_id in bindings:
            active_tasks[frame_id] = bindings[frame_id]["source"]["source_ref"]
    if len(steps) != len(retract) or not retract <= active_tasks.keys():
        raise ValueError("retractions require accepted labels with known original DFT tasks")
    withdrawn = {
        key: list(tasks) for key, tasks in lineage.get("retracted_label_tasks", {}).items()
    }
    for frame_id in retract:
        withdrawn.setdefault(frame_id, []).append(active_tasks.pop(frame_id))
    return lineage | dict(
        frame_ids=sorted(set(lineage["frame_ids"]) - retract),
        trajectory_steps=lineage["trajectory_steps"]
        | {
            mother: [step for step in lineage["trajectory_steps"][mother] if str(step) not in steps]
        },
        trajectory_frame_ids=lineage["trajectory_frame_ids"]
        | {mother: {step: frame_id for step, frame_id in pinned.items() if step not in steps}},
        frame_label_tasks=active_tasks,
        retracted_label_tasks=withdrawn,
    )


def _reuse_provenance(label, frame, binding, lineage):
    """Copy only pinned source facts, not the original label's coordinates or values."""
    from .aimd_sampling_export import _digest

    if label is None:  # Older carry-forward bundles retained only the EXTXYZ binding.
        return {}
    task = binding["source"]["source_ref"]
    mapping = label["source_to_label_atom_index"]
    if (
        label["frame_id"] != frame["frame_id"]
        or label["task_ref"] != task
        or sorted(mapping) != list(range(len(frame["geometry"]["symbols"])))
    ):
        raise ValueError("reused label provenance disagrees with frame, task or atom permutation")
    if "artifact_refs" in label:
        hashes = {role: ref["sha256"] for role, ref in label["artifact_refs"].items()}
    else:
        hashes = label["artifact_hashes"]
    receipt = _digest(dict(primary=label["artifact_sha256"], artifacts=hashes))
    expected = lineage.get("dft_task_receipts", {}).get(task)
    if expected is not None and receipt != expected:
        raise ValueError("reused label source artifacts disagree with pinned DFT task")
    return dict(label_provenance=dict(
        frame_id=label["frame_id"], task_ref=task,
        artifact_sha256=label["artifact_sha256"], artifact_hashes=hashes,
        source_to_label_atom_index=mapping,
        **({"unit_conversion": label["unit_conversion"]} if "unit_conversion" in label else {}),
    ))


def _reused_bindings(paths, request, selection, previous):
    backfill = request.mlp_backfill
    if backfill is None or not backfill.reuse_frame_ids:
        return []
    ids = set(backfill.reuse_frame_ids)
    if (
        previous is None
        or len(ids) != len(backfill.reuse_frame_ids)
        or ids.intersection(item.frame_id for item in request.labels)
    ):
        raise ValueError("reuse requires distinct frame IDs and a pinned previous MLP bundle")
    frames = {item["frame_id"]: item for item in selection["frames"]}
    if not ids <= frames.keys():
        raise ValueError("reused frame is absent from the pinned selection")
    mother = selection["trajectory_id"]
    lineage = previous["mlp_lineage"]
    if lineage["trajectory_splits"].get(mother) != backfill.split or not ids <= set(
        lineage["frame_ids"]
    ):
        raise ValueError("reused label lineage disagrees with the requested mother or split")
    bundle = paths.file(backfill.previous_manifest_path).parent
    inherited = {item["frame_id"]: item for item in previous.get("reused_labels", [])}
    accepted = {item["frame_id"]: item["label"] for item in previous.get("accepted", [])}
    results = []
    for frame_id in sorted(ids):
        frame = frames[frame_id]
        name = frame["filename"]
        if receipt := inherited.get(frame_id):
            label = receipt.get("label_provenance")
            binding = receipt["binding"]
            artifact = Path(receipt["path"])
            expected_digest = binding["source"]["source_sha256"]
            origin_manifest = receipt["manifest_sha256"]
        else:
            label = accepted.get(frame_id)
            binding = previous["mlp_bindings"].get(name)
            artifact = bundle / name
            expected_digest = previous["file_sha256"].get(name)
            origin_manifest = backfill.previous_manifest_sha256
        if (
            not binding
            or binding["frame_id"] != frame_id
            or binding["split"] != backfill.split
            or binding["trajectory_id"] != mother
            or binding["parent_id"] != mother
            or lineage["trajectory_frame_ids"].get(mother, {}).get(str(frame["step"])) != frame_id
            or lineage["geometry_splits"].get(frame["geometry_sha256"]) != backfill.split
            or any(
                binding["source"].get(key) != value for key, value in lineage["contract"].items()
            )
            or binding["source"].get("origin_trajectory_ref") != mother
            or artifact.name != name
        ):
            raise ValueError("reused frame has no accepted binding in the requested split")
        path = paths.file(artifact)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != binding["source"]["source_sha256"] or digest != expected_digest:
            raise ValueError("reused binding artifact hash differs from the previous MLP manifest")
        if backfill.require_stress_tensor:
            from ase.io import read

            atoms = read(path, format="extxyz", do_not_split_by_at_sign=True)
            if atoms.calc is None or "stress" not in atoms.calc.results:
                raise ValueError("reused label lacks tensor stress evidence")
        results.append(
            dict(
                frame_id=frame_id,
                path=str(path),
                binding=binding,
                manifest_sha256=origin_manifest,
                **_reuse_provenance(label, frame, binding, lineage),
            )
        )
    return results


def _bound_label(frame, item, energy_kind):
    from .aimd_sampling_export import aimd_dft_label_from_frame

    if frame["step"] != item.label_step:
        raise ValueError(f"no committed AIMD frame at step {item.label_step}")
    expected = item.expected_artifact_sha256
    if expected and frame["artifacts"]["path"]["sha256"] != expected:
        raise ValueError("DFT source artifact hash differs from the requested receipt")
    if item.expected_artifact_hashes is not None and item.expected_artifact_hashes != {
        role: receipt["sha256"] for role, receipt in frame["artifacts"].items()
    }:
        raise ValueError("DFT source artifact manifest differs from the requested receipt")
    label = aimd_dft_label_from_frame(
        frame, item.frame_id, energy_kind, item.source_to_label_atom_index
    )
    if expected := item.expected_stress:
        observed = label["stress_ev_per_angstrom3"]
        if observed is None:
            raise ValueError("expected label stress tensor is missing")
        maximum_error = max(
            abs(actual - target)
            for actual, target in zip(observed, expected.tensor_ev_per_angstrom3, strict=True)
        )
        if maximum_error > expected.absolute_tolerance_ev_per_angstrom3:
            raise ValueError("label stress disagrees with expected tensile-positive tensor")
    return label


def _response_summary(request, result):
    summary = result.copy()
    source_segments = summary.pop("source_segments", None)
    if source_segments is not None:
        summary["source_segment_count"] = len(source_segments)
    if isinstance(request, Analyze) and (interface := summary.get("interface")) is not None:
        summary["interface"] = {
            key: value
            for key, value in interface.items()
            if key not in {"residences", "transfer_candidates"}
        }
    if isinstance(request, Select):
        history = summary.pop("proposal_geometry_by_step", {})
        summary.pop("proposal_source_by_step", None)
        summary["proposal_history_count"] = len(history)
        frames = summary.pop("frames")
        summary.setdefault("selected_frame_count", len(frames))
        summary["frames"] = [
            {
                key: item[key]
                for key in (
                    "frame_id",
                    "step",
                    "time_fs",
                    "source_scf",
                    "stratum",
                    "filename",
                    "pair_event",
                    "interface_event",
                    "event_cohort",
                    "static_geometry",
                    "force_disagreement_ev_per_angstrom",
                )
                if key in item
            }
            for item in frames[:128]
        ]
        summary["frames_shown"] = len(summary["frames"])
        # Static exports are geometry only. Show earlier PWscf movement flags
        # in target order once per segment, without writing them into a new deck.
        reviews = {}
        for row, item in zip(summary["frames"], frames[:128], strict=True):
            source = item["source"]
            index = source["segment"]
            if source_segments and source_segments[index]["source"]["format"] == "qe_pw_output":
                # A corrected analysis mask changes frame_id, not the native observation.
                row["qe_observation"] = dict(
                    output_sha256=source["artifacts"]["path"]["sha256"],
                    native_step=source["native_step"],
                    analysis_pbc=item["geometry"]["pbc"],
                )
            if "cp2k_optimization_frame" in item:
                row.update({
                    key: item[key] for key in (
                        "source_optimization_termination", "source_optimization_boundary",
                        "cp2k_optimization_frame", "cp2k_optimization_scope",
                    ) if key in item
                })
            elif "static_geometry" not in item:
                continue
            row["source"] = {
                key: source[key] for key in ("segment", "native_step", "source_frame", "task_ref", "method_ref")
            }
            if "static_geometry" not in item or index in reviews or not source_segments:
                continue
            pwscf = source_segments[index]["companions"].get("pwscf", {})
            original = pwscf.get("input_metadata") or {}
            flags = original.get("sites", {}).get("explicit_cartesian_if_pos", [])
            card = original.get("sampling_declarations", {}).get("constraints_card", False)
            if not flags and not card:
                continue
            permutation = item["static_geometry"].get("source_to_label_atom_index")
            mapped = []
            for flag in flags:
                atom = flag["atom_1based"]
                target = permutation[atom - 1] + 1 if permutation else atom
                mapped.append(dict(source_atom_1based=atom, target_atom_1based=target, if_pos=flag["if_pos"]))
            mapped.sort(key=lambda flag: flag["target_atom_1based"])
            reviews[index] = dict(
                segment=index, basis="cartesian", applied_to_static_geometry=False,
                site_label_check=pwscf.get("site_label_check"), separate_constraints_card=card,
                explicit_if_pos=mapped[:16], explicit_if_pos_count=len(mapped),
            )
        if reviews:
            summary["qe_input_constraints"] = list(reviews.values())
        if "event_clips" in summary:
            summary["event_clips"] = [
                dict(
                    event_step=clip["event_step"],
                    filename=clip["filename"],
                    frame_count=len(clip["frames"]),
                )
                for clip in summary["event_clips"]
            ]
    if isinstance(request, Label):
        for key in (
            "positions_angstrom",
            "forces_ev_per_angstrom",
            "symbols",
            "source_to_label_atom_index",
        ):
            summary.pop(key, None)
        summary["atom_count"] = len(result["symbols"])
    if isinstance(request, Bind):
        accepted = summary.pop("accepted")
        summary["accepted_count"] = len(accepted)
        summary["accepted"] = [
            dict(
                frame_id=item["frame_id"],
                filename=item["frame"]["filename"],
                source_kind=item["label"]["source_kind"],
                task_ref=item["label"]["task_ref"],
                source_scf=item["frame"]["source_scf"],
                label_scf=item["label"]["scf_status"],
                max_geometry_error_angstrom=item["max_geometry_error_angstrom"],
            )
            for item in accepted
        ]
        summary["missing_frame_count"] = len(summary["missing_frame_ids"])
        summary["missing_frame_ids"] = summary["missing_frame_ids"][:128]
    return summary


def _response_size(response: dict) -> int:
    return len(json.dumps(response, allow_nan=False, separators=(",", ":")).encode())


def _bounded_response(operation, result):
    summary_requested = getattr(operation, "detail", "full") == "summary"
    response = _response_summary(operation, result) if summary_requested else result
    if _response_size(response) <= MAX_RESPONSE_BYTES:
        return response
    if not summary_requested:
        response = _response_summary(operation, result) | {"detail_truncated": True}
        if _response_size(response) <= MAX_RESPONSE_BYTES:
            return response
    if isinstance(operation, Inspect):
        segments = response["segments"]
        segments["items"] = segments["items"][:1]
        segments["next_offset"] = (
            segments["offset"] + 1 if segments["offset"] + 1 < segments["count"] else None
        )
        response["detail_truncated"] = True
        if _response_size(response) <= MAX_RESPONSE_BYTES:
            return response
    keys = (
        "status",
        "project_root",
        "store_path",
        "operation",
        "access",
        "files_written",
        "manifest_path",
        "manifest_sha256",
        "scientific_qualification",
        "evidence_sha256",
        "selection_cache",
        "selected_frame_count",
        "frame_page",
    )
    return {key: response[key] for key in keys if key in response} | {
        "detail_truncated": True,
        "detail_reason": "response_budget_exceeded_request_a_smaller_window",
    }


def aimd_request(arguments: dict, paths: ProjectPaths) -> dict:
    """Run one validated operation inside the project-local file boundary."""
    try:
        operation = REQUEST.validate_python(arguments["request"])
        writes = (
            isinstance(operation, (Ingest, ExportWindow))
            or (isinstance(operation, (Select, Bind, RingPolymer, Vibrations, CompareVibrations)) and operation.destination is not None)
            or (isinstance(operation, Select) and operation.cache_selection)
        )
        if writes != (arguments.get("execute") is True):
            raise ValueError("write_operations_require_execute_true_and_reads_require_false")
        store = (
            None if isinstance(operation, (RingPolymer, BlueMoonIntegration, EngineRunInspection, CompareVibrations))
            else paths.store(operation.store_path, create=isinstance(operation, Ingest))
        )
        result = _execute(operation, paths, store)
        if isinstance(operation, EvidenceRequest) and (
            not isinstance(operation, Select) or operation.event_page is not None
        ):
            options = operation.options.model_dump(
                mode="json",
                exclude={
                    "block_offset",
                    "block_limit",
                    "sample_offset",
                    "sample_limit",
                    "spectral_block_offset",
                    "spectral_block_limit",
                },
            )
            if isinstance(operation, Select):
                options["page_kind"] = "events"
                options["prior_event_manifests"] = sorted(
                    item.manifest_sha256 for item in operation.prior_event_selections
                )
                options["feedback"] = (
                    operation.feedback.model_dump(mode="json") if operation.feedback else None
                )
            sources = [(seg["source"], seg["artifacts"]) for seg in result["source_segments"]]
            payload = json.dumps(
                [operation.operation, result.get("schema_version"), options, sources],
                sort_keys=True,
                separators=(",", ":"),
            )
            token = hashlib.sha256(payload.encode()).hexdigest()
            if operation.expected_evidence_sha256 not in (None, token):
                raise ValueError("analysis evidence changed since the preceding page")
            result["evidence_sha256"] = token
        if isinstance(operation, Vibrations) and operation.destination is not None:
            from .aimd_vibration_report import publish

            complete = result.pop("complete_spectrum")
            result["manifest_path"] = publish(
                paths.destination(operation.destination),
                result | {"spectrum": complete},
                operation.options.model_dump(mode="json"),
            )
        _manifest_receipt(result)
        response = dict(
            status="ok",
            operation=operation.operation,
            access="write" if writes else "read_only",
            project_root=str(paths.root),
            **({"store_path": str(store)} if store is not None else {}),
            files_written=False,
        )
        response.update(result)
        response["scientific_qualification"] = "not_evaluated"
        return _bounded_response(operation, response)
    except TrajectorySourceError as exc:
        result = {"status": "blocked", "blockers": [exc.code], "error": exc.as_dict()}
        if exc.ingest_attempt is not None:
            result["ingest_attempt"] = exc.ingest_attempt
        return result
    except FileExistsError:
        return {"status": "blocked", "blockers": ["destination_already_exists"]}
    except ValidationError as exc:
        return {
            "status": "blocked",
            "blockers": ["invalid_aimd_request"],
            "details": exc.errors(include_context=False, include_input=False, include_url=False),
        }
    except ImportError as exc:
        return {
            "status": "blocked",
            "blockers": ["aimd_dependencies_unavailable"],
            "message": str(exc),
        }
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        return {"status": "blocked", "blockers": ["aimd_operation_failed"], "message": str(exc)}


def _execute(operation, paths, store):
    if isinstance(operation, CompareVibrations):
        from .aimd_vibration_compare import compare

        return compare(paths, operation)

    if isinstance(operation, EngineRunInspection):
        from .aimd_engine_run import inspect_engine_run

        return inspect_engine_run(
            operation.engine,
            paths.file(operation.input_path),
            paths.file(operation.output_path) if operation.output_path is not None else None,
            {name: paths.file(path) for name, path in operation.artifacts.items()},
            operation.expected_version,
            log_mode=operation.log_mode,
            qe_xml_path=paths.file(operation.qe_xml_path) if operation.qe_xml_path is not None else None,
        )

    if isinstance(operation, RingPolymer):
        from .aimd_ipi import centroid_trajectory

        beads = [paths.file(path) for path in operation.bead_paths]
        if len(set(beads)) != len(beads):
            raise ValueError("i-PI beads require distinct files")
        return centroid_trajectory(beads, operation.options, paths.destination(operation.destination))

    if isinstance(operation, BlueMoonIntegration):
        from .aimd_bias_evidence import integrate_blue_moon

        windows = [
            (paths.store(item.store_path), paths.file(item.observation_path), item.observation_sha256, item.options)
            for item in operation.windows
        ]
        return integrate_blue_moon(windows, check_source=paths.file)

    from .aimd_sampling import analyze_aimd_trajectory
    from .aimd_sampling_export import (
        aimd_dft_label_from_store,
        export_aimd_frames,
        export_aimd_window,
        prior_event_observations,
    )
    from .aimd_trajectory import (
        get_aimd_frame,
        ingest_aimd_trajectory,
        trajectory_metadata,
        trajectory_snapshot,
        verify_aimd_sources,
    )

    if isinstance(operation, Ingest):
        segments = [segment.resolved(paths.file).model_dump() for segment in operation.segments]
        existed = store.exists()
        result, _ = _summary_metadata(
            ingest_aimd_trajectory(
                store,
                segments,
                start_segment=operation.start_segment,
                replace_open_tail_paths=operation.replace_open_tail_paths,
                replace_changed_suffix=operation.replace_changed_suffix,
                check_source=paths.file,
            )
        )
        error = result.get("error", {})
        if error.get("code") in {"committed_source_changed", "periodicity_changed"}:
            failed = operation.segments[result["failed_segment"] - operation.start_segment]
            if failed.format == "qe_pw_output" and result["pbc"] and result["pbc"] != list(failed.pbc):
                error.update(stored_pbc=result["pbc"], requested_pbc=list(failed.pbc))
                error["message"] += (
                    ". QE analysis PBC mismatch. The reported frames belong to the stored axes. "
                    "Verify the intended axes, then ingest into a new store_path and reselect "
                    "and bind there. Do not reuse old labels or count the same output SHA-256 "
                    "and native step as another sample."
                )
        result["files_written"] = bool(
            (not existed and store.exists())
            or result["committed_segments_added"]
            or result["committed_segments_updated"]
        )
        return result
    if isinstance(operation, Inspect):
        if operation.check_integrity:
            try:
                with trajectory_snapshot(store) as connection:
                    diagnostics = [
                        row[0] for row in connection.execute("PRAGMA integrity_check(10)")
                    ]
            except sqlite3.DatabaseError as exc:
                diagnostics = [str(exc)]
            if diagnostics != ["ok"]:
                return dict(
                    status="blocked",
                    integrity="failed",
                    diagnostics=diagnostics,
                    recovery="reingest_verified_sources_into_a_new_store_path",
                )
        if operation.report_stale_segments:
            with trajectory_snapshot(store) as connection:
                result, segments = _summary_metadata(trajectory_metadata(connection))
                verification = verify_aimd_sources(connection, paths.file, report=True)
            for segment, evidence in zip(segments, verification, strict=True):
                segment["source_verification"] = evidence
            result["stale_segment_indices"] = [
                item["index"] for item in verification if not item["verified"]
            ]
            result["status"] = "partial" if result["stale_segment_indices"] else "ok"
            result["frames_available_for_analysis"] = not result["stale_segment_indices"]
            if result["stale_segment_indices"] and (hint := result.get("cp2k_fixed_atoms_refresh")):
                hint.pop("optional_suffix_replay", None)
                hint["next_step"] = "Restore the original sources and verify them before rechecking constraints."
            result["segments"] = _window(
                segments, operation.segment_offset, operation.segment_limit
            )
            if operation.check_integrity:
                result["integrity"] = "ok"
            return result
        with trajectory_snapshot(store, check_source=paths.file) as connection:
            result, segments = _summary_metadata(trajectory_metadata(connection))
        result["segments"] = _window(segments, operation.segment_offset, operation.segment_limit)
        if operation.check_integrity:
            result["integrity"] = "ok"
        return result
    if isinstance(operation, Frame):
        return _frame_page(
            get_aimd_frame(store, operation.step, check_source=paths.file), operation
        )
    if isinstance(operation, Analyze):
        return analyze_aimd_trajectory(
            store, operation.options.model_dump(), check_source=paths.file
        )
    if isinstance(operation, BiasEvidence):
        from .aimd_bias_evidence import aimd_bias_evidence

        return aimd_bias_evidence(
            store,
            paths.file(operation.observation_path),
            operation.observation_sha256,
            operation.options,
            check_source=paths.file,
            colvar=operation.colvar,
        )
    if isinstance(operation, Displacement):
        from .aimd_displacement import analyze_aimd_displacement

        return analyze_aimd_displacement(
            store, operation.options.model_dump(), check_source=paths.file
        )
    if isinstance(operation, ExportWindow):
        return export_aimd_window(
            store,
            operation.first_step,
            operation.last_step,
            paths.destination(operation.destination),
            check_source=paths.file,
            max_atoms=MAX_SELECTION_ATOMS,
            max_bytes=operation.max_export_bytes,
        )
    if isinstance(operation, Vibrations):
        from .aimd_vibrations import analyze_aimd_vibrations

        return analyze_aimd_vibrations(
            store,
            operation.options.model_dump(),
            check_source=paths.file,
            bin_page=(operation.bin_offset, operation.bin_limit),
            group_page=(operation.group_offset, operation.group_limit),
            capture_spectrum=operation.destination is not None,
        )
    if isinstance(operation, Select):
        page = operation.event_page
        frame_page = operation.frame_page
        if page is None and frame_page is None and operation.expected_evidence_sha256 is not None:
            raise ValueError(
                "expected_evidence_sha256 requires event_page or frame_page for select"
            )
        if frame_page is not None and (page is not None or operation.destination is not None):
            raise ValueError("frame_page requires a selection without destination or event_page")
        if operation.cache_selection and frame_page is None:
            raise ValueError("cache_selection requires frame_page")
        if page is not None and (
            operation.destination is not None
            or operation.feedback is not None
            or operation.options.retry_only
            or operation.options.event_clip_max_frames is not None
            or (operation.options.pair_event is None and operation.options.interface_event is None)
        ):
            raise ValueError("event_page requires an event filter and read-only selection options")
        feedback = None
        retry_disagreement = None
        prior_events = {}
        if operation.prior_event_selections and not (
            operation.options.pair_event or operation.options.interface_event
        ):
            raise ValueError("prior event selections require an event filter")
        for item in operation.prior_event_selections:
            if item.manifest_sha256 in prior_events:
                raise ValueError("prior event selections require distinct manifest hashes")
            bundle = _load_pinned_manifest(
                paths, item.manifest_path, item.manifest_sha256, "prior_event"
            )
            prior_events[item.manifest_sha256] = prior_event_observations(bundle)
        if operation.feedback is not None:
            spec = operation.feedback
            selection = _load_pinned_manifest(
                paths, spec.selection_manifest_path, spec.selection_manifest_sha256, "selection"
            )
            training = _load_pinned_manifest(
                paths, spec.training_manifest_path, spec.training_manifest_sha256, "MLP"
            )
            if training.get("selection_manifest_sha256") != spec.selection_manifest_sha256:
                raise ValueError("training feedback must come from the pinned selection")
            feedback = (selection, training, spec.split, spec.retry_steps)
            if scores := spec.force_disagreement:
                retry_disagreement = dict(
                    source_ref=scores.source_ref,
                    scores={item.step: item.score_ev_per_angstrom for item in scores.scores},
                )
        result = export_aimd_frames(
            store,
            operation.options.model_dump(),
            paths.destination(operation.destination),
            check_source=paths.file,
            max_selection_atoms=MAX_SELECTION_ATOMS,
            feedback=feedback,
            retry_disagreement=retry_disagreement,
            event_page=(page.offset, page.limit) if page is not None else None,
            frame_page=(frame_page.offset, frame_page.limit) if frame_page is not None else None,
            cache_selection=operation.cache_selection,
            expected_evidence_sha256=operation.expected_evidence_sha256 if frame_page else None,
            feedback_evidence=operation.feedback.model_dump(mode="json")
            if operation.feedback
            else None,
            prior_event_manifests=prior_events,
        )
        if result.get("selection_cache") == "materialized":
            result["files_written"] = True
        return result
    if isinstance(operation, Label):
        return aimd_dft_label_from_store(
            store,
            operation.label_step,
            operation.frame_id,
            energy_kind=operation.energy_kind,
            source_to_label_atom_index=operation.source_to_label_atom_index,
            check_source=paths.file,
        )
    return _bind(paths, store, operation, paths.destination(operation.destination))
