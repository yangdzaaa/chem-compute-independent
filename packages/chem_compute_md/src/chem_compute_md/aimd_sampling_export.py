"""Stratified AIMD frame export and geometry-bound DFT label handoff."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import write
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .aimd_sampling import (
    SamplingOptions,
    SamplingWindow,
    _analyze,
    frame_observables,
)
from .aimd_sampling_interface import InterfaceAnalysis, InterfaceOptions
from .aimd_trajectory import (
    _json,
    decode_frame,
    get_aimd_frame,
    trajectory_metadata,
    trajectory_snapshot,
)

EXPORT_SCHEMA = "chem.compute.md.aimd-relabel.v1"


class SelectionOptions(SamplingWindow):
    observable: Literal[
        "temperature_k",
        "potential_ev",
        "volume_angstrom3",
        "interface_oxygen_count",
        "interfacial_water_count",
        "surface_coordination_sum",
    ] = "potential_ev"
    edges: list[float] = Field(default_factory=list, max_length=100)
    per_stratum: int = Field(default=1, ge=1, le=20)
    minimum_spacing_fs: float | None = Field(default=None, gt=0)
    seed: int = 0
    maximum_lag_frames: int = Field(default=128, ge=4, le=4096)
    interface: InterfaceOptions | None = None

    @model_validator(mode="after")
    def check_bins(self) -> SelectionOptions:
        if self.edges and (
            len(self.edges) < 2
            or any(a >= b for a, b in zip(self.edges, self.edges[1:], strict=False))
        ):
            raise ValueError("edges must contain at least two strictly increasing boundaries")
        if (
            self.observable
            in {"interface_oxygen_count", "interfacial_water_count", "surface_coordination_sum"}
            and not self.interface
        ):
            raise ValueError("the selected observable requires interface options")
        return self


def _selection(connection, metadata, request):
    varying = request.observable == "volume_angstrom3" or request.interface is not None
    fields = "step, time_fs, gap_before, thermo, scf, forces IS NOT NULL AS has_forces"
    if varying:
        fields += ", structure"
    query = f"SELECT {fields} FROM frames WHERE step BETWEEN ? AND ? ORDER BY step"
    sampling = None
    if request.minimum_spacing_fs is None:
        analysis = SamplingOptions(
            first_step=request.first_step,
            last_step=request.last_step,
            interface=request.interface,
            observable=request.observable,
            maximum_lag_frames=request.maximum_lag_frames,
        )
        estimate = _analyze(
            metadata, analysis, connection.execute(query, request.sql_args()), varying
        )
        sampling = estimate["sampling"]
        if sampling["status"] != "conditional_estimate":
            return dict(
                status="blocked",
                reason="spacing_unknown_supply_minimum_spacing_fs",
                sampling=sampling,
            )
        spacing = sampling["recommended_spacing_fs"]
    else:
        spacing = request.minimum_spacing_fs
    interface = (
        InterfaceAnalysis(request.interface, metadata["symbols"], metadata["pbc"])
        if request.interface
        else None
    )
    proposals = defaultdict(list)
    potential, eligible, omitted = Counter(), Counter(), Counter()
    rng = random.Random(request.seed)
    previous_time = None
    for row in connection.execute(query, request.sql_args()):
        time = row["time_fs"]
        step = row["step"]
        if time is None:
            omitted["missing_time"] += 1
            continue
        cell = None
        if varying:
            structure = json.loads(row["structure"])
            cell = structure["cell_angstrom"]
        values = frame_observables(
            json.loads(row["thermo"]), float(np.linalg.det(cell)) if cell else None
        )
        if interface:
            values.update(
                interface.frame(
                    np.asarray(structure["positions_angstrom"]),
                    cell,
                    step,
                    time,
                    reset=bool(row["gap_before"]),
                )
            )
        value = values.get(request.observable)
        if value is None:
            omitted["missing_observable"] += 1
            continue
        stratum = 0
        if request.edges:
            if not request.edges[0] <= value <= request.edges[-1]:
                omitted["out_of_range"] += 1
                continue
            stratum = min(
                int(np.searchsorted(request.edges, value, side="right")) - 1, len(request.edges) - 2
            )
        potential[stratum] += 1
        if previous_time is not None and time - previous_time + 1e-8 < spacing:
            omitted["spacing"] += 1
            continue
        previous_time = time
        eligible[stratum] += 1
        sample = dict(step=step, time_fs=time, stratum=stratum, observable_value=value)
        bucket = proposals[stratum]
        if len(bucket) < request.per_stratum:
            bucket.append(sample)
        elif (index := rng.randrange(eligible[stratum])) < len(bucket):
            bucket[index] = sample
    selected = sorted(
        (sample for bucket in proposals.values() for sample in bucket), key=lambda row: row["step"]
    )
    return dict(
        status="ok" if selected else "empty",
        selection_basis="global_chronological_spacing_then_seeded_uniform_reservoir_per_stratum",
        spacing_fs=spacing,
        spacing_basis="conditional_autocorrelation" if sampling else "caller_declared",
        sampling=sampling,
        selected=selected,
        omitted=dict(omitted),
        strata=[
            dict(
                index=i,
                edges=request.edges[i : i + 2] if request.edges else None,
                in_bin=potential[i],
                after_spacing=eligible[i],
                selected=len(proposals[i]),
            )
            for i in range(max(1, len(request.edges) - 1))
        ],
    )


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _write_new_bundle(destination: Path, files, manifest) -> str:
    """Stage all artifacts, then publish the manifest last. Readers use it as commit marker."""
    destination.mkdir()
    created = []
    try:
        for filename, atoms in files:
            path = destination / filename
            with path.open("x") as handle:
                created.append(path)
                write(handle, atoms, format="extxyz", write_results=True)
            with path.open("rb") as handle:
                manifest["file_sha256"][filename] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
        path = destination / "manifest.json"
        staged = destination / ".manifest.json"
        with staged.open("x") as handle:
            created.append(staged)
            handle.write(_json(manifest) + "\n")
        staged.rename(path)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        destination.rmdir()
        raise
    return str(path)


def export_aimd_frames(
    store_path: str | Path, options: dict, destination: str | Path | None = None
) -> dict:
    """Select frames under one read snapshot and optionally export a re-label bundle."""
    request = SelectionOptions.model_validate(options)
    with trajectory_snapshot(store_path) as connection:
        metadata = trajectory_metadata(connection)
        result = _selection(connection, metadata, request)
        entries = result.pop("selected", [])
        manifest = dict(
            schema_version=EXPORT_SCHEMA,
            settings=request.model_dump(mode="json"),
            scientific_qualification="not_evaluated",
            source_segments=metadata["segments"],
            **result,
            frames=[],
            file_sha256={},
        )
        for target in entries:
            row = connection.execute(
                "SELECT * FROM frames WHERE step=?", (target["step"],)
            ).fetchone()
            frame = decode_frame(row, len(metadata["symbols"]))
            geometry = dict(
                symbols=metadata["symbols"],
                pbc=metadata["pbc"],
                cell_angstrom=frame["cell_angstrom"],
                positions_angstrom=frame["positions_angstrom"],
            )
            segment = metadata["segments"][frame["segment"]]
            source = dict(
                segment=frame["segment"],
                native_step=frame["native_step"],
                source_frame=frame["source_frame"],
                task_ref=segment["source"]["task_ref"],
                method_ref=segment["source"]["method_ref"],
                source_kind=segment["source"]["source_kind"],
                artifacts=segment["artifacts"],
            )
            frame_id = _digest(dict(geometry=geometry, source=source))
            manifest["frames"].append(
                dict(
                    frame_id=frame_id,
                    source=source,
                    geometry=geometry,
                    geometry_sha256=_digest(geometry),
                    **target,
                    filename=f"{frame_id}.extxyz",
                    source_scf=frame["scf"],
                    source_forces_present=frame["forces"] is not None,
                    import_status="needs_dft_label",
                    atom_index_base=0,
                )
            )
    if destination is not None and manifest["frames"]:
        files = (
            (frame["filename"], _atoms(frame["geometry"], frame["frame_id"]))
            for frame in manifest["frames"]
        )
        manifest["manifest_path"] = _write_new_bundle(Path(destination).resolve(), files, manifest)
    return manifest


def _atoms(geometry, frame_id):
    return Atoms(
        geometry["symbols"],
        positions=geometry["positions_angstrom"],
        cell=geometry["cell_angstrom"],
        pbc=geometry["pbc"],
        info={"aimd_frame_id": frame_id},
    )


class DFTLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    frame_id: str
    method_ref: str = Field(min_length=1)
    task_ref: str = Field(min_length=1)
    artifact_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    artifact_refs: dict[str, dict] = Field(default_factory=dict)
    scf_status: Literal["converged", "failed", "unknown"]
    source_kind: Literal["native_output", "replay", "synthetic", "unknown"] = "unknown"
    symbols: list[str]
    pbc: tuple[bool, bool, bool]
    positions_angstrom: list[list[float]]
    cell_angstrom: list[list[float]]
    forces_ev_per_angstrom: list[list[float]]
    energy_ev: float
    energy_kind: str = Field(min_length=1)
    source_to_label_atom_index: list[int]


def aimd_dft_label_from_store(
    label_store_path: str | Path,
    label_step: int,
    frame_id: str,
    *,
    energy_kind: Literal["potential_ev", "electronic_free_energy_ev"],
    source_to_label_atom_index: list[int],
) -> dict:
    """Build a relabel record from parsed VASP/CP2K output and its source receipts."""
    if energy_kind not in {"potential_ev", "electronic_free_energy_ev"}:
        raise ValueError("choose the explicitly parsed potential or electronic free energy")
    frame = get_aimd_frame(label_store_path, label_step)
    energy = frame["thermo"].get(energy_kind)
    if energy is None or frame["forces_ev_per_angstrom"] is None:
        raise ValueError("the label step requires the chosen energy convention and native forces")
    source = frame["source"]
    scf = {"limit_reached": "failed", "failed": "failed", "converged": "converged"}.get(
        frame["scf"], "unknown"
    )
    return DFTLabel(
        frame_id=frame_id,
        method_ref=source["method_ref"],
        task_ref=source["task_ref"],
        artifact_sha256=frame["artifacts"]["path"]["sha256"],
        artifact_refs=frame["artifacts"],
        scf_status=scf,
        source_kind=source["source_kind"],
        symbols=frame["symbols"],
        pbc=frame["pbc"],
        cell_angstrom=frame["cell_angstrom"],
        positions_angstrom=frame["positions_angstrom"],
        forces_ev_per_angstrom=frame["forces_ev_per_angstrom"],
        energy_ev=energy,
        energy_kind=energy_kind,
        source_to_label_atom_index=source_to_label_atom_index,
    ).model_dump(mode="json")


def _accept_label(frame, label, method_ref, energy_kind):
    if label.scf_status != "converged":
        raise ValueError("label SCF convergence required")
    if label.method_ref != method_ref or label.energy_kind != energy_kind:
        raise ValueError("label method or energy convention differs from requested training set")
    geometry = frame["geometry"]
    count = len(geometry["symbols"])
    mapping = label.source_to_label_atom_index
    if sorted(mapping) != list(range(count)) or len(label.symbols) != count:
        raise ValueError("source_to_label_atom_index must be a complete zero-based permutation")
    if [label.symbols[i] for i in mapping] != geometry["symbols"]:
        raise ValueError("ordered elements disagree under the supplied map")
    cell, positions, forces = map(
        np.asarray, (label.cell_angstrom, label.positions_angstrom, label.forces_ev_per_angstrom)
    )
    if cell.shape != (3, 3) or positions.shape != (count, 3) or forces.shape != (count, 3):
        raise ValueError("invalid DFT cell, coordinate or force shape")
    if tuple(geometry["pbc"]) != label.pbc or not np.allclose(
        cell, geometry["cell_angstrom"], rtol=0, atol=2e-6
    ):
        raise ValueError("DFT label changed cell or periodic boundary flags")
    _, distances = find_mic(positions[mapping] - geometry["positions_angstrom"], cell, label.pbc)
    if np.max(distances) > 2e-5:
        raise ValueError("DFT label changed geometry after atom mapping and MIC")
    return forces[mapping].tolist(), float(np.max(distances))


def bind_aimd_dft_labels(
    manifest: dict,
    labels: list[dict],
    *,
    method_ref: str,
    energy_kind: str,
    destination: str | Path | None = None,
) -> dict:
    """Join already parsed eV / eV Å⁻¹ single-point results to the original frame order."""
    if manifest.get("schema_version") != EXPORT_SCHEMA or not method_ref or not energy_kind:
        raise ValueError("selection manifest, method_ref and energy_kind are required")
    frames = {frame["frame_id"]: frame for frame in manifest["frames"]}
    if len(frames) != len(manifest["frames"]):
        raise ValueError("duplicate frame IDs in manifest")
    for key, frame in frames.items():
        if (
            _digest(frame["geometry"]) != frame["geometry_sha256"]
            or _digest(dict(geometry=frame["geometry"], source=frame["source"])) != key
        ):
            raise ValueError("selection manifest geometry or source digest disagrees")
    parsed = [DFTLabel.model_validate(raw) for raw in labels]
    if len({label.frame_id for label in parsed}) != len(parsed):
        raise ValueError("duplicate DFT labels for one frame")
    accepted, rejected = [], []
    for label in sorted(parsed, key=lambda item: item.frame_id):
        frame = frames.get(label.frame_id)
        try:
            if frame is None:
                raise ValueError("label frame ID is absent from the selection")
            forces, position_error = _accept_label(frame, label, method_ref, energy_kind)
        except ValueError as exc:
            rejected.append(dict(frame_id=label.frame_id, reason=str(exc)))
            continue
        accepted.append(
            dict(
                frame_id=label.frame_id,
                frame=frame,
                label=label.model_dump(mode="json"),
                mapped_forces_ev_per_angstrom=forces,
                max_geometry_error_angstrom=position_error,
            )
        )
    result = dict(
        schema_version=EXPORT_SCHEMA,
        method_ref=method_ref,
        energy_kind=energy_kind,
        accepted=accepted,
        rejected=rejected,
        file_sha256={},
        missing_frame_ids=sorted(set(frames) - {label.frame_id for label in parsed}),
        scientific_qualification="not_evaluated",
        force_units="eV/angstrom",
        energy_units="eV",
        accepted_by_source_kind=dict(
            Counter(record["label"]["source_kind"] for record in accepted)
        ),
        status="ok" if len(accepted) == len(frames) and accepted and not rejected else "partial",
    )
    if destination is not None and accepted:
        result["manifest_path"] = _write_new_bundle(
            Path(destination).resolve(), _training_files(accepted), result
        )
    return result


def _training_files(accepted):
    for record in accepted:
        frame = record["frame"]
        label = record["label"]
        atoms = _atoms(frame["geometry"], frame["frame_id"])
        atoms.info["dft_source_kind"] = label["source_kind"]
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=label["energy_ev"],
            forces=np.asarray(record["mapped_forces_ev_per_angstrom"]),
        )
        yield frame["filename"], atoms
