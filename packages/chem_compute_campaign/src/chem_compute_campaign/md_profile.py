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
    snapshots: list[Snapshot] = Field(default_factory=list)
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

    def _verify_frames(self, edges):
        r = self.result
        if [s.time_ps for s in r.snapshots] != r.time_ps:
            raise ValueError("complete_ordered_extract_required")
        densities = []
        for f in r.snapshots:
            a, b, h = f.box_nm
            if min(f.box_nm) <= 0 or abs(edges).max() > h / 2 or len(f.xyz_nm) != len(self.symbols):
                raise ValueError("snapshot_cell_or_topology_mismatch")
            z = np.array(f.xyz_nm)[:, 2]
            z -= z[self.surface[0]]
            plane = z[self.surface] - h * np.rint(z[self.surface] / h)
            if np.ptp(plane) >= h / 2:
                raise ValueError("noncompact_surface")
            z -= plane.mean()
            z -= h * np.rint(z / h)
            densities.append(
                [
                    np.histogram(z[idx], edges)[0] / (a * b * np.diff(edges))
                    for idx in (self.carbon, self.nitrogen)
                ]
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
            positions=f.xyz_nm,
            cell=np.diag(f.box_nm).tolist(),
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
    return args | derived, md.provenance()
