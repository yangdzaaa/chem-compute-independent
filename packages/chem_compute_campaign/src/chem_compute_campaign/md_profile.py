"""Consume a single md_analysis_interface run without importing an MD engine."""

import hashlib
import json
from typing import Annotated, Literal

import numpy as np
from ase.data import atomic_numbers
from pydantic import ConfigDict, Field

from .kinetic_handoff import Input, Name

Vector = Annotated[list[float], Field(min_length=3, max_length=3)]
Indices = Annotated[list[int], Field(min_length=1)]


class Snapshot(Input):
    time_ps: float
    box_nm: Vector
    xyz_nm: list[Vector]

    def cell(self):
        return np.diag(self.box_nm)


class CellSnapshot(Snapshot):
    frame: int
    cell_nm: list[Vector] = Field(min_length=3, max_length=3)
    whole_xyz_nm: list[Vector]
    normal: Vector
    atom_indices: Indices
    nm_to_angstrom: Literal[10]
    edges_nm: list[float]
    concentration_block_sem_mol_L: dict[str, list[float]]
    concentration_replica_sem_mol_L: dict[str, list[float]] | None = None

    def cell(self):
        return np.array(self.cell_nm)


class SegmentSnapshot(CellSnapshot):
    source_path: Name
    source_frame: int = Field(ge=0)
    joined_frame: int = Field(ge=0)
    step: int
    topology: Name
    atom_serials: list[int | None]
    atom_names: list[Name]
    seed: int | None


class Profile(Input):
    model_config = ConfigDict(extra="ignore")
    number_nm3: list[float]
    mol_L: list[float]
    block_means_mol_L: list[list[float]]
    block_sem_mol_L: list[float]


class Result(Input):
    model_config = ConfigDict(extra="ignore")
    status: Literal["ok"]
    frames: int = Field(ge=2)
    time_ps: list[float]
    edges_nm: list[float] = Field(min_length=2)
    blocks: int = Field(ge=2)
    snapshots: list[SegmentSnapshot | CellSnapshot | Snapshot] = Field(default_factory=list)
    seed: int | None = None
    normals: list[Vector] | None = None
    area_nm2: list[float] | None = None
    height_nm: list[float] | None = None
    bin_volumes_nm3: list[list[float]] | None = None
    C: Profile
    N: Profile
    readiness: dict = Field(default_factory=dict)
    blockers: list = Field(default_factory=list)


class Analysis(Input):
    result: Result
    paths: list[Name] = Field(min_length=1)
    topology: Name
    sampling_ref: Name
    temperature_k: float = Field(gt=0)
    symbols: list[Name]
    particle_ids: Indices
    surface: Indices
    carbon: Indices
    nitrogen: Indices

    def checked(self):
        r = self.result
        ids = self.particle_ids
        selected = self.surface + self.carbon + self.nitrogen
        if (
            len(ids) != len(self.symbols)
            or len(set(ids)) != len(ids)
            or len(set(selected)) != len(selected)
            or min(selected) < 0
            or max(selected) >= len(ids)
            or any(not atomic_numbers.get(s) for s in self.symbols)
            or any(self.symbols[i] != "C" for i in self.carbon)
            or any(self.symbols[i] != "N" for i in self.nitrogen)
        ):
            raise ValueError("topology_selection_mismatch")
        t = np.array(r.time_ps)
        edges = np.array(r.edges_nm)
        if (
            r.blockers
            or r.readiness.get("blockers")
            or len(t) != r.frames
            or r.frames % r.blocks
            or np.any(np.diff(t) <= 0)
            or not np.allclose(
                t - t[0],
                np.linspace(0, t[-1] - t[0], len(t)),
                rtol=0,
                atol=max(1e-7, 2 * float(np.spacing(np.float32(abs(t).max())))),
            )
            or np.any(np.diff(edges) <= 0)
        ):
            raise ValueError("invalid_sampling_or_bins")
        for p in (r.C, r.N):
            b = np.asarray(p.block_means_mol_L)
            if b.shape != (r.blocks, len(edges) - 1) or b.min() < 0:
                raise ValueError("invalid_block_shape_or_sign")
            for actual, expected in (
                (p.mol_L, b.mean(0)),
                (p.number_nm3, b.mean(0) * 0.602214076),
                (p.block_sem_mol_L, b.std(0, ddof=1) / np.sqrt(r.blocks)),
            ):
                if len(actual) != len(edges) - 1 or not np.allclose(
                    actual, expected, rtol=1e-8, atol=1e-12
                ):
                    raise ValueError("inconsistent_atomic_density_or_sem")
        if r.snapshots:
            self._verify_frames(edges)
        return self

    def _verify_metadata(self, f, i, cell, normal):
        r = self.result
        first = r.snapshots[0]
        if (
            f.frame != i
            or f.atom_indices != list(range(len(self.symbols)))
            or f.edges_nm != r.edges_nm
            or not np.allclose(f.normal, normal, rtol=1e-8, atol=1e-10)
            or f.concentration_block_sem_mol_L
            != {k: getattr(r, k).block_sem_mol_L for k in ("C", "N")}
        ):
            raise ValueError("inconsistent_frame_metadata")
        replica = f.concentration_replica_sem_mol_L
        if replica != first.concentration_replica_sem_mol_L or (
            replica is not None
            and (
                set(replica) != {"C", "N"}
                or any(len(v) != len(r.edges_nm) - 1 or min(v) < 0 for v in replica.values())
            )
        ):
            raise ValueError("inconsistent_replica_sem")
        if len(f.whole_xyz_nm) != len(f.xyz_nm):
            raise ValueError("incomplete_whole_coordinates")
        shift = (np.array(f.whole_xyz_nm) - f.xyz_nm) @ np.linalg.inv(cell)
        if not np.allclose(shift, np.rint(shift), rtol=0, atol=1e-6):
            raise ValueError("whole_coordinates_not_periodic_images")
        if isinstance(f, SegmentSnapshot):
            if (
                f.topology != self.topology
                or f.source_path not in self.paths
                or f.seed != r.seed
                or len(f.atom_names) != len(self.symbols)
                or len(f.atom_serials) != len(self.symbols)
                or f.atom_names != first.atom_names
                or f.atom_serials != first.atom_serials
            ):
                raise ValueError("inconsistent_source_or_atom_order")
            if i:
                prev = r.snapshots[i - 1]
                stride = f.joined_frame - prev.joined_frame
                if (
                    stride <= 0
                    or stride != r.snapshots[1].joined_frame - first.joined_frame
                    or self.paths.index(f.source_path) < self.paths.index(prev.source_path)
                    or (
                        f.source_path == prev.source_path
                        and f.source_frame - prev.source_frame != stride
                    )
                ):
                    raise ValueError("inconsistent_source_frames")

    def _verify_frames(self, edges):
        r = self.result
        if [s.time_ps for s in r.snapshots] != r.time_ps:
            raise ValueError("complete_ordered_extract_required")
        if len({type(s) for s in r.snapshots}) != 1:
            raise ValueError("mixed_snapshot_formats")
        cells = np.array([s.cell() for s in r.snapshots])
        vectors = np.cross(cells[:, 0], cells[:, 1])
        areas = np.linalg.norm(vectors, axis=1)
        volumes = np.linalg.det(cells)
        if not np.all(np.isfinite(volumes) & (volumes > 0) & (areas > 0)):
            raise ValueError("invalid_right_handed_cell")
        normals = vectors / areas[:, None]
        heights = volumes / areas
        bins = areas[:, None] * np.diff(edges)
        for actual, expected in (
            (r.normals, normals),
            (r.area_nm2, areas),
            (r.height_nm, heights),
            (r.bin_volumes_nm3, bins),
        ):
            if actual is not None and (
                not isinstance(r.snapshots[0], CellSnapshot)
                or np.shape(actual) != expected.shape
                or not np.allclose(actual, expected, rtol=1e-8, atol=1e-12)
            ):
                raise ValueError("inconsistent_cell_observables")
        densities = []
        for i, f in enumerate(r.snapshots):
            h = heights[i]
            if (
                min(f.box_nm) <= 0
                or abs(edges).max() > h / 2
                or len(f.xyz_nm) != len(self.symbols)
                or not np.allclose(
                    np.linalg.norm(cells[i], axis=1), f.box_nm, rtol=1e-8, atol=1e-12
                )
            ):
                raise ValueError("snapshot_cell_or_topology_mismatch")
            if isinstance(f, CellSnapshot):
                self._verify_metadata(f, i, cells[i], normals[i])
            z = np.einsum("aj,j->a", f.xyz_nm, normals[i])
            z -= z[self.surface[0]]
            plane = z[self.surface] - h * np.rint(z[self.surface] / h)
            if np.ptp(plane) >= h / 2:
                raise ValueError("noncompact_surface")
            z -= plane.mean()
            z -= h * np.rint(z / h)
            densities.append(
                [np.histogram(z[idx], edges)[0] / bins[i] for idx in (self.carbon, self.nitrogen)]
            )
        blocks = np.array(densities).reshape(r.blocks, -1, 2, len(edges) - 1).mean(1) / 0.602214076
        for i, p in enumerate((r.C, r.N)):
            if not np.allclose(blocks[:, i], p.block_means_mol_L, rtol=1e-8, atol=1e-12):
                raise ValueError("snapshot_density_mismatch")

    def provenance(self):
        r = self.result
        digest = hashlib.sha256(json.dumps(r.model_dump(), sort_keys=True).encode()).hexdigest()
        return {
            **self.model_dump(exclude={"result"}),
            "profile_sha256": digest,
            "edges_nm": r.edges_nm,
            "frames": r.frames,
            "blocks": r.blocks,
            "time_range_ps": [r.time_ps[0], r.time_ps[-1]],
            "weighting": "uniform_frames",
            "snapshot_checked": bool(r.snapshots),
        }


def snapshot_input(data):
    md = Analysis.model_validate(data["md_analysis"]).checked()
    if not md.result.snapshots or data.get("center") not in [
        md.particle_ids[i] for i in md.surface
    ]:
        raise ValueError("surface_center_and_complete_extract_required")
    args = {k: v for k, v in data.items() if k != "md_analysis"}
    frames = [
        dict(
            time_ps=f.time_ps,
            positions=f.whole_xyz_nm if isinstance(f, CellSnapshot) else f.xyz_nm,
            cell=f.cell().tolist(),
            particle_ids=md.particle_ids,
            symbols=md.symbols,
        )
        for f in md.result.snapshots
    ]
    derived = dict(
        frames=frames,
        source=md.sampling_ref,
        topology=md.topology,
        pbc=[True] * 3,
        length_unit="nm",
        equilibrated_after_ps=md.result.time_ps[0],
        neighbors=[md.particle_ids[i] for i in md.carbon + md.nitrogen],
        resolve_elements=["C", "N"],
    )
    if args.keys() & derived.keys():
        raise ValueError("ambiguous_snapshot_override")
    return args | derived, md
