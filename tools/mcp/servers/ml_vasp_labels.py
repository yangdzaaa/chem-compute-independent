"""Read-only conversion of recovered VASP ionic steps to an MLP dataset revision."""

from collections.abc import Callable, Iterator
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    GroupName,
    MlpElectronicState,
    MlpError,
    MlpLabeledFrame,
    canonical_labels,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from servers.ml_data import _check_dataset_paths

if TYPE_CHECKING:
    from chem_compute_md.aimd_trajectory_sources import SourceFrame


class VaspTrajectoryLabels(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation: Literal["vasp_trajectory_labels_v1"]
    xml_path: str
    xml_sha256: SHA256
    outcar_path: str
    outcar_sha256: SHA256
    steps: list[Annotated[int, Field(ge=1)]] = Field(min_length=1, max_length=128)
    task_ref: GroupName
    parent_id: GroupName
    trajectory_id: GroupName
    method_ref: GroupName
    energy_reference: GroupName
    evidence_kind: Literal["native", "replay", "synthetic"]
    split: Literal["train", "validation", "test"]
    electronic_state: MlpElectronicState | None = None
    accept_complete_prefix: bool = False


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _pin(project: Path, path: Path, expected: str) -> tuple[int, ...]:
    _check_dataset_paths(project, {str(path)})
    stamp = _stamp(path)
    if stamp[2] > 512 * 1024 * 1024:
        raise ValueError("vasp_label_file_exceeds_512_mib")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("vasp_label_source_digest_mismatch")
    return stamp


def _label(spec: VaspTrajectoryLabels, frame: "SourceFrame") -> JsonDict:
    if frame.scf_status != "converged":
        raise MlpError("scf_failed" if frame.scf_status in {"limit_reached", "failed"} else "scf_unconfirmed")
    energy = frame.thermo.get("electronic_free_energy_ev")
    if energy is None:
        raise MlpError("missing_electronic_free_energy")
    if frame.forces is None or frame.force_source not in ("vasprun_xml", "vasp_outcar"):
        raise MlpError("missing_raw_forces")
    item: JsonDict = dict(
        frame_id=f"vasp:{spec.xml_sha256}:{frame.native_step}",
        parent_id=spec.parent_id, trajectory_id=spec.trajectory_id, split=spec.split,
        source=dict(
            evidence_kind=spec.evidence_kind, source_ref=spec.task_ref, source_sha256=spec.xml_sha256,
            upstream_log_sha256=spec.outcar_sha256, source_frame_index=frame.source_frame,
            source_version="vasprun.xml+OUTCAR.v1", origin_trajectory_ref=spec.task_ref,
            method_ref=spec.method_ref, energy_reference=spec.energy_reference, energy_kind="free_energy",
            upstream_energy_kind="electronic_free_energy_ev", upstream_force_source=frame.force_source,
            electronic_state=spec.electronic_state, electronic_converged=True,
        ),
        geometry=dict(species=frame.symbols, cell_angstrom=frame.cell.tolist(),
                      positions_angstrom=frame.positions.tolist(), pbc=[True]*3),
        energy=energy, energy_unit="eV", forces=frame.forces.tolist(), force_species=frame.symbols,
        force_basis="raw", force_unit="eV/angstrom",
    )
    if frame.stress is not None:
        item.update(stress=frame.stress.tolist(), stress_unit="eV/angstrom^3", stress_sign="tensile_positive")
    validated = MlpLabeledFrame.model_validate(item)
    check: Callable[..., object] = canonical_labels
    check(validated)
    return validated.model_dump(mode="json", exclude_none=True)


def vasp_trajectory_labels(project: Path, raw: JsonDict) -> JsonDict:
    # Keep the cross-engine adapter here at the MCP boundary. Use the existing
    # ordered XML + log reader, not a second parser nor unrelated last values.
    from chem_compute_md.aimd_models import Segment, TrajectorySourceError
    from chem_compute_md.aimd_trajectory_sources import SourceFrame, read_frames

    spec = VaspTrajectoryLabels.model_validate(raw)
    if spec.steps != sorted(set(spec.steps)):
        raise ValueError("vasp_steps_must_increase_without_duplicates")
    xml, log = Path(spec.xml_path), Path(spec.outcar_path)
    if xml.suffix.lower() != ".xml" or not log.name.upper().endswith("OUTCAR"):
        raise ValueError("vasp_xml_and_outcar_required")
    stamps = _pin(project, xml, spec.xml_sha256), _pin(project, log, spec.outcar_sha256)
    segment = Segment(
        path=xml, log_path=log, format="vasprun_xml", task_ref=spec.task_ref, method_ref=spec.method_ref,
        source_kind="native_output" if spec.evidence_kind == "native" else spec.evidence_kind,
        allow_partial_tail=spec.accept_complete_prefix,
    )
    read: Callable[[Segment, JsonDict], Iterator[SourceFrame]] = read_frames
    labels: list[JsonDict] = []
    outcomes: dict[int, JsonDict] = {i: dict(step=i, reason="step_unavailable") for i in spec.steps}
    tail = None
    count = 0
    symbols = None
    try:
        for frame in read(segment, {}):
            if symbols is None:
                symbols = frame.symbols
            count += 1
            if frame.symbols != symbols or frame.native_step != count or frame.source_frame != count-1:
                raise ValueError("vasp_frame_order_changed")
            if count not in outcomes:
                continue
            result = dict(step=count, source_frame_index=frame.source_frame, scf=frame.scf_status)
            outcomes[count] = result
            try:
                label = _label(spec, frame)
            except MlpError as exc:
                result.update(reason=exc.code)
            except ValidationError:
                result.update(reason="invalid_mlp_frame")
            else:
                labels.append(label)
                result.update(frame_id=label["frame_id"], force_source=frame.force_source, stress_source=frame.stress_source)
    except TrajectorySourceError as exc:
        if spec.accept_complete_prefix and exc.code in {"truncated_xml_tail", "incomplete_companion_tail"}:
            tail = dict(reason=exc.code, step=exc.step)
        else:
            raise ValueError("vasp_source_alignment:" + exc.code) from exc
    if stamps != (_stamp(xml), _stamp(log)):
        raise ValueError("vasp_source_changed_during_read")
    return dict(
        steps=list(outcomes.values()), scanned_steps=count, incomplete_tail=tail, accepted=len(labels),
        xml_sha256=spec.xml_sha256, outcar_sha256=spec.outcar_sha256,
        revision_request=dict(operation="revise_dataset", frames=dict(inline=labels)) if labels else None,
        scope="SCF-confirmed electronic free energy and raw forces. Declared method and parent. "
              "Not ionic convergence, an independent validation or permission to train.",
    )
