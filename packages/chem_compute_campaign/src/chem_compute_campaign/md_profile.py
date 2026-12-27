"""Consume a single md_analysis_interface run without importing an MD engine."""

import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from ase.data import atomic_numbers
from pydantic import ConfigDict, Field, PrivateAttr
from scipy.signal import correlate

from .bridge_md_elapsed import (
    block_evidence,
    charge_evidence,
    check_window_duration,
    matching_values,
    residence_entries,
    snap_time_boundaries,
)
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
    time_mean_mol_L: list[float] | None = None
    time_block_sem_mol_L: list[float] | None = None


class Molecule(Input):
    model_config = ConfigDict(extra="ignore")
    atom_indices: Indices


class ChargeMapping(Input):
    source_ref: Name
    charges_e: list[float]


def _correlation(series):
    """Positive-lag truncation diagnostic, never proof of independent blocks."""
    x = series - series.mean()
    n = len(x)
    if n < 4 or np.ptp(series) == 0:
        return {"effective_frames": None, "reason": "constant_or_short_trace"}
    c = correlate(x, x, mode="full", method="auto")[n - 1 :]
    rho = c[1:] / c[0]
    positive = np.flatnonzero(rho <= 0)
    stop = int(positive[0]) if len(positive) else len(rho)
    g = 1 + 2 * float(rho[:stop].sum())
    return {"effective_frames": n / g, "lag_one": float(rho[0]), "statistical_inefficiency": g}


def _uniform_time_grid(times):
    times = np.asarray(times)
    return np.allclose(
        times - times[0],
        np.linspace(0, times[-1] - times[0], len(times)),
        rtol=0,
        atol=max(1e-7, 2 * float(np.spacing(np.float32(abs(times).max())))),
    )


class StepClock(Input):
    dt_ps: float = Field(gt=0)
    origin_ps: float
    max_step_gap: int = Field(gt=0)
    first_step: int | None = None

    def check_time(self, step: int, time_ps: float) -> None:
        # XDR stores single-precision times. Match the producer's tolerance.
        expected = self.origin_ps + step * self.dt_ps
        tolerance = max(1e-7, 2 * float(np.spacing(np.float32(abs(time_ps)))))
        if not math.isfinite(expected) or abs(time_ps - expected) > tolerance:
            raise ValueError("XDR_step_clock_mismatch")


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
    molecules: list[Molecule] = Field(default_factory=list)
    precision: dict = Field(default_factory=dict)
    shell: dict | None = None
    equilibration: dict | None = None
    duplicates_removed: int = Field(default=0, ge=0)
    joint_blocks: dict | None = None
    charge_profile: dict | None = None
    source_format: str | None = None
    declared_time_grid: dict | None = None
    validated_step_clock: StepClock | None = None
    lammps_ids: Indices | None = None

    @property
    def embedded_topology(self):
        return self.source_format in {"extxyz", "vasp-xdatcar"}


class Analysis(Input):
    _correlation: dict = PrivateAttr(default_factory=dict)
    _elapsed_blocks: np.ndarray | None = PrivateAttr(default=None)
    _elapsed_geometry: np.ndarray | None = PrivateAttr(default=None)
    _elapsed_molecules: np.ndarray | None = PrivateAttr(default=None)
    _joint_residence: list | None = PrivateAttr(default=None)
    _elapsed_conditional: np.ndarray | None = PrivateAttr(default=None)
    _elapsed_frame_data: dict = PrivateAttr(default_factory=dict)
    _retain_elapsed_frames: bool = PrivateAttr(default=False)
    _elapsed_blocks_share_samples: bool = PrivateAttr(default=False)
    _elapsed_evidence: dict | None = PrivateAttr(default=None)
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
    charge_mapping: ChargeMapping | None = None

    def checked(self, *, allow_partial_elapsed=False, retain_elapsed_frames=False):
        self._retain_elapsed_frames = retain_elapsed_frames
        r = self.result
        ids = self.particle_ids
        if r.lammps_ids is not None and r.lammps_ids != ids:
            raise ValueError("LAMMPS_particle_id_mismatch")
        grid = r.declared_time_grid or {}
        engine = grid.get("engine")
        if (r.lammps_ids is not None) != (engine in ("lammps_real", "lammps_metal")):
            raise ValueError("LAMMPS_ids_and_native_step_grid_required_together")
        if r.declared_time_grid is not None and not r.embedded_topology:
            dt = grid.get("dt")
            if (
                engine not in ("openmm", "lammps_real", "lammps_metal")
                or isinstance(dt, bool)
                or not isinstance(dt, (int, float))
                or not math.isfinite(dt)
                or dt <= 0
                or type(grid.get("first_step")) is not int
                or type(grid.get("step_interval")) is not int
                or grid["step_interval"] <= 0
            ):
                raise ValueError("native_step_grid_mismatch")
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
        has_elapsed = r.joint_blocks is not None and "elapsed" in r.joint_blocks
        if (
            r.blockers
            or (r.equilibration is not None and r.equilibration.get("within_limits") is not True)
            or r.readiness.get("blockers")
            or len(t) != r.frames
            or r.frames % r.blocks
            or np.any(np.diff(t) <= 0)
            or (not has_elapsed and not _uniform_time_grid(t))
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
        if self.charge_mapping is not None and (
            len(self.charge_mapping.charges_e) != len(ids)
            or not np.isfinite(self.charge_mapping.charges_e).all()
        ):
            raise ValueError("charge_mapping_requires_one_finite_charge_per_topology_atom")
        if has_elapsed and len(r.snapshots) != r.frames and not allow_partial_elapsed:
            raise ValueError("elapsed_joint_blocks_require_complete_coordinates")
        if len(r.snapshots) == r.frames or (r.snapshots and not has_elapsed):
            self._verify_frames(edges)
        elif r.joint_blocks is not None:
            self._verify_joint()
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
            grid = r.declared_time_grid or {}
            if r.embedded_topology:
                if (
                    self.paths != [self.topology]
                    or f.atom_names != self.symbols
                    or any(serial is not None for serial in f.atom_serials)
                    or f.joined_frame != f.source_frame
                    or grid["frame_interval_fs"] <= 0
                    or type(grid["step_interval"]) is not int
                    or grid["step_interval"] <= 0
                    or type(grid["first_step"]) is not int
                    or f.step != grid["first_step"] + f.source_frame * grid["step_interval"]
                    or not math.isclose(
                        f.time_ps,
                        grid.get("first_time_ps", 0)
                        + f.source_frame * grid["frame_interval_fs"] / 1000,
                        rel_tol=0,
                        abs_tol=1e-10,
                    )
                ):
                    raise ValueError("AIMD_embedded_topology_or_time_grid_mismatch")
            elif grid:
                dt_ps = grid["dt"] * (0.001 if grid["engine"] == "lammps_real" else 1)
                if (
                    f.step != grid["first_step"] + f.joined_frame * grid["step_interval"]
                    or not math.isclose(f.time_ps, f.step * dt_ps, rel_tol=1e-12, abs_tol=1e-10)
                ):
                    raise ValueError("native_step_grid_mismatch")
            if clock := r.validated_step_clock:
                clock.check_time(f.step, f.time_ps)
                # first_step precedes discard. A retained stride may span
                # multiple saves with unequal but bounded step intervals.
                start = r.snapshots[i - 1].step if i else clock.first_step
                saves = f.joined_frame - (r.snapshots[i - 1].joined_frame if i else 0)
                if start is not None and not saves <= f.step - start <= saves * clock.max_step_gap:
                    raise ValueError("XDR_step_gap_mismatch")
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
        counts = []
        charges = []
        molecule_counts = []
        molecule_owner = {}
        if r.joint_blocks is not None and "elapsed" in r.joint_blocks:
            for index, molecule in enumerate(r.molecules):
                for atom in molecule.atom_indices:
                    if not 0 <= atom < len(self.symbols) or atom in molecule_owner:
                        raise ValueError("invalid_elapsed_molecule_identity")
                    molecule_owner[atom] = index
        mapped = set(self.carbon + self.nitrogen) <= molecule_owner.keys()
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
            counts.append([np.histogram(z[idx], edges)[0] for idx in (self.carbon, self.nitrogen)])
            if self.charge_mapping is not None:
                charges.append(np.histogram(z, edges, weights=self.charge_mapping.charges_e)[0])
            if mapped:
                frame_counts = np.zeros((2, len(edges) - 1))
                for marker, indices in enumerate((self.carbon, self.nitrogen)):
                    used = set()
                    for atom in indices:
                        layer = int(np.searchsorted(edges, z[atom], side="right")) - 1
                        if z[atom] == edges[-1]:
                            layer -= 1
                        if 0 <= layer < frame_counts.shape[1]:
                            used.add((molecule_owner[atom], layer))
                    for _, layer in used:
                        frame_counts[marker, layer] += 1
                molecule_counts.append(frame_counts)
        counts = np.asarray(counts)
        densities = counts / bins[:, None, :]
        paired = np.array(densities).reshape(r.blocks, -1, 2, len(edges) - 1) / 0.602214076
        blocks = paired.mean(1)
        uniform = _uniform_time_grid(r.time_ps)
        for i, p in enumerate((r.C, r.N)):
            self._correlation[("C", "N")[i]] = [
                _correlation(x)
                if uniform
                else {"effective_frames": None, "reason": "irregular_time_grid"}
                for x in np.asarray(densities)[:, i, :].T
            ]
            if not np.allclose(blocks[:, i], p.block_means_mol_L, rtol=1e-8, atol=1e-12):
                raise ValueError("snapshot_density_mismatch")
        if r.joint_blocks is not None:
            if "elapsed" in r.joint_blocks:
                geometry = np.stack((counts[:, 0], counts[:, 1], bins), axis=1)
                self._elapsed_geometry = self._elapsed_integrals(geometry)
                if self._retain_elapsed_frames:
                    self._elapsed_frame_data["geometry"] = geometry
                if mapped:
                    molecules = np.asarray(molecule_counts)
                    self._elapsed_molecules = self._elapsed_integrals(molecules)
                    if self._retain_elapsed_frames:
                        self._elapsed_frame_data["molecules"] = molecules
            charge = None
            if charges and self._elapsed_geometry is not None:
                areal = np.asarray(charges) / areas[:, None]
                charge_density = areal / np.diff(edges)
                if self._retain_elapsed_frames:
                    self._elapsed_frame_data["charge"] = charge_density[:, None, :]
                charge = self._elapsed_integrals(
                    np.stack((charge_density, np.cumsum(areal, axis=1), charges), axis=1)
                )
            self._verify_joint(paired, charge)

    def _verify_joint(self, paired=None, charge=None):
        r = self.result
        joint = r.joint_blocks
        width = r.frames // r.blocks
        if (
            joint["schema_version"] != "chem.compute.md.joint-blocks.v1"
            or joint["edges_nm"] != r.edges_nm
            or joint["seed"] != r.seed
            or joint["weighting"]
            != "equal sampled frames; one record per contiguous per-replica block"
            or len(joint["blocks"]) != r.blocks
        ):
            raise ValueError("joint_block_context_mismatch")
        previous_step = None
        for i, row in enumerate(joint["blocks"]):
            first, last = i * width, (i + 1) * width - 1
            if (
                [row["first_frame"], row["last_frame"], row["frames"]] != [first, last, width]
                or [row["first_time_ps"], row["last_time_ps"]]
                != [r.time_ps[first], r.time_ps[last]]
                or any(type(row[key]) is not int for key in ("first_step", "last_step"))
                or row["last_step"] < row["first_step"] + width - 1
                or (previous_step is not None and row["first_step"] <= previous_step)
            ):
                raise ValueError("joint_block_window_not_contiguous")
            previous_step = row["last_step"]
            if clock := r.validated_step_clock:
                clock.check_time(row["first_step"], r.time_ps[first])
                clock.check_time(row["last_step"], r.time_ps[last])
            for label in ("C", "N"):
                actual = row[f"{label}_mean_mol_L"]
                expected = getattr(r, label).block_means_mol_L[i]
                if np.shape(actual) != np.shape(expected) or not np.allclose(
                    actual, expected, atol=1e-12, rtol=1e-8
                ):
                    raise ValueError("joint_block_marginal_mismatch")
            counts = row["joint_occupied_frames"]
            products = np.asarray(row["CN_mean_product_mol_L2"])
            if (
                len(counts) != len(r.edges_nm) - 1
                or np.shape(products) != (len(counts),)
                or any(type(n) is not int or not 0 <= n <= width for n in counts)
                or not np.isfinite(products).all()
                or np.any(products < 0)
                or not np.array_equal(np.asarray(counts) > 0, products > 0)
            ):
                raise ValueError("invalid_joint_block_moments")
            if paired is not None:
                carbon, nitrogen = paired[i].transpose(1, 0, 2)
                if (
                    not np.allclose(products, (carbon * nitrogen).mean(0), atol=1e-12, rtol=1e-8)
                    or not np.array_equal(counts, ((carbon > 0) & (nitrogen > 0)).sum(0))
                    or not isinstance(r.snapshots[first], SegmentSnapshot)
                    or row["first_step"] != r.snapshots[first].step
                    or row["last_step"] != r.snapshots[last].step
                ):
                    raise ValueError("joint_block_snapshot_mismatch")
        if "elapsed" in joint:
            self._verify_elapsed(joint["elapsed"], paired, charge)

    def _verify_elapsed(self, elapsed, paired, charge):
        result = self.result
        times = np.asarray(result.time_ps)
        duration = (times[-1] - times[0]) / result.blocks
        if (
            elapsed["weighting"]
            != "left-held samples in equal-duration blocks over the observed time span"
            or [elapsed["first_time_ps"], elapsed["last_time_ps"]] != [times[0], times[-1]]
            or not math.isclose(elapsed["block_duration_ps"], duration, rel_tol=1e-10)
        ):
            raise ValueError("elapsed_joint_window_mismatch")
        boundaries = np.linspace(times[0], times[-1], result.blocks + 1)
        bins = len(result.edges_nm) - 1
        summaries = elapsed["joint_residence"]
        if not isinstance(summaries, list) or len(summaries) != bins:
            raise ValueError("joint_residence_layer_count_mismatch")
        if paired is None:
            self._elapsed_evidence = dict(
                verification="summary_consistent",
                blocks=block_evidence(elapsed, boundaries, bins),
                charge=charge_evidence(
                    result.charge_profile, elapsed, result.edges_nm, self.charge_mapping, None
                ),
            )
            return
        carbon, nitrogen = paired.reshape(result.frames, 2, -1).transpose(1, 0, 2)
        occupied = (carbon > 0) & (nitrogen > 0)
        raw = np.stack((carbon, nitrogen, carbon * nitrogen, occupied), axis=1)
        blocks = self._elapsed_integrals(raw)
        idx = np.searchsorted(times, boundaries[1:-1])
        distance = np.minimum(
            abs(times[idx] - boundaries[1:-1]), abs(times[idx - 1] - boundaries[1:-1])
        )
        self._elapsed_blocks_share_samples = bool(
            np.any(distance > 8 * np.finfo(float).eps * max(abs(times).max(), duration))
        )
        fields = (
            (result.C.time_mean_mol_L, result.C.time_block_sem_mol_L),
            (result.N.time_mean_mol_L, result.N.time_block_sem_mol_L),
            (elapsed["CN_mean_product_mol_L2"], elapsed["CN_product_block_sem_mol_L2"]),
            (elapsed["joint_occupied_time_fraction"], elapsed["joint_occupied_time_block_sem"]),
        )
        for i, (mean, sem) in enumerate(fields):
            values = blocks[:, i]
            if (
                np.shape(mean) != values.shape[1:]
                or np.shape(sem) != values.shape[1:]
                or not np.allclose(mean, values.mean(0), rtol=1e-8, atol=1e-12)
                or not np.allclose(
                    sem, values.std(0, ddof=1) / np.sqrt(len(values)), rtol=1e-8, atol=1e-12
                )
            ):
                raise ValueError("elapsed_joint_statistics_mismatch")
        c, n, cn, _ = blocks.transpose(1, 0, 2)
        difference = c - n
        excluded = [(values.sum(0) - values) / (result.blocks - 1) for values in (c, n, cn)]
        covariance = excluded[2] - excluded[0] * excluded[1]
        for key, expected in (
            ("C_minus_N_mean_mol_L", difference.mean(0)),
            ("C_minus_N_block_sem_mol_L", difference.std(0, ddof=1) / np.sqrt(result.blocks)),
            ("CN_covariance_mol_L2", cn.mean(0) - c.mean(0) * n.mean(0)),
            (
                "CN_covariance_block_jackknife_sem_mol_L2",
                covariance.std(0) * np.sqrt(result.blocks - 1),
            ),
        ):
            matching_values(elapsed[key], expected, "elapsed_joint_statistics_mismatch")
        self._elapsed_blocks = blocks
        conditional = np.stack((carbon * occupied, nitrogen * occupied), axis=1)
        self._elapsed_conditional = self._elapsed_integrals(conditional)
        if self._retain_elapsed_frames:
            self._elapsed_frame_data.update(moments=raw, conditional=conditional)
        entries, self._joint_residence = residence_entries(times, boundaries, occupied)
        for expected, supplied in zip(self._joint_residence, summaries, strict=True):
            for key, value in expected.items():
                actual = supplied.get(key)
                if actual != value and (
                    key != "mean_complete_residence_ps"
                    or value is None
                    or actual is None
                    or not math.isclose(actual, value)
                ):
                    raise ValueError("joint_residence_censoring_mismatch")
        self._elapsed_evidence = dict(
            verification="recomputed",
            blocks=[
                dict(row, C_mean_mol_L=moments[0].tolist(), N_mean_mol_L=moments[1].tolist())
                for row, moments in zip(
                    block_evidence(
                        elapsed,
                        boundaries,
                        bins,
                        geometry=self._elapsed_geometry,
                        moments=blocks,
                        entries=entries,
                    ),
                    blocks,
                    strict=True,
                )
            ],
            charge=charge_evidence(
                result.charge_profile, elapsed, result.edges_nm, self.charge_mapping, charge
            ),
        )

    def _elapsed_integrals(self, values):
        times = np.asarray(self.result.time_ps)
        boundaries = np.linspace(times[0], times[-1], self.result.blocks + 1)
        raw = values.reshape(len(times), -1)
        cumulative = np.vstack(
            (np.zeros(raw.shape[1]), np.cumsum(raw[:-1] * np.diff(times)[:, None], axis=0))
        )
        edges = np.column_stack([np.interp(boundaries, times, col) for col in cumulative.T])
        return np.diff(edges, axis=0).reshape(self.result.blocks, *values.shape[1:]) / (
            (times[-1] - times[0]) / self.result.blocks
        )

    def elapsed_geometry(self, layer):
        return self._elapsed_geometry[:, :, layer]

    def elapsed_window(self, layer, window, max_gap):
        """Integrate one layer over a supported segment of the native time axis."""
        times = np.asarray(self.result.time_ps)
        bounds = snap_time_boundaries(times, window)
        start, end = bounds
        if not times[0] <= start < end <= times[-1]:
            raise ValueError("MD_window_outside_replica_support")
        check_window_duration(window, bounds)
        overlap = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
        if np.any((overlap > 0) & (np.diff(times) > max_gap)):
            raise ValueError("MD_window_contains_unresolved_gap")
        weight = overlap / (end - start)
        values = {
            name: (weight @ rows[:-1, :, layer])[None, :]
            for name, rows in self._elapsed_frame_data.items()
        }
        grid = np.r_[start, times[(times > start) & (times < end)], end]
        held = np.searchsorted(times, grid, side="right") - 1
        occupied = self._elapsed_frame_data["moments"][held, 3, layer, None].astype(bool)
        occupied[-1] &= occupied[-2]
        first = held[0]
        observed_at_start = bool(
            first
            and times[first] == start
            and times[first] - times[first - 1] <= max_gap
            and not self._elapsed_frame_data["moments"][first - 1, 3, layer]
        )
        entries, summaries = residence_entries(
            grid, [start, end], occupied, observed_at_start=observed_at_start
        )
        return dict(
            values,
            native_window_ps=bounds,
            residence=dict(
                summaries[0],
                observed_entries=int(entries[0, :2, 0].sum()),
                right_censored_entries=int(entries[0, 1, 0]),
                fragment_intervals=int(np.count_nonzero(overlap)),
            ),
        )

    def elapsed_conditional(self, layer):
        return self._elapsed_conditional[:, :, layer]

    def elapsed_molecules(self, layer):
        return None if self._elapsed_molecules is None else self._elapsed_molecules[:, :, layer]

    def marker_molecules(self, label, composition, charge):
        markers = set(self.carbon if label == "C" else self.nitrogen)
        other_markers = set(self.nitrogen if label == "C" else self.carbon)
        seen = set()
        mapped_atoms = set()
        for row in self.result.molecules:
            atoms = row.atom_indices
            covered = markers.intersection(atoms)
            if not covered:
                continue
            if (
                len(covered) != 1
                or covered & seen
                or len(set(atoms)) != len(atoms)
                or mapped_atoms.intersection(atoms)
                or other_markers.intersection(atoms)
                or any(not 0 <= i < len(self.symbols) or i in self.surface for i in atoms)
                or Counter(self.symbols[i] for i in atoms) != composition
            ):
                raise ValueError(f"MD_marker_molecule_composition_mismatch:{label}")
            if self.charge_mapping is not None:
                mapped = math.fsum(self.charge_mapping.charges_e[i] for i in atoms)
                if not math.isclose(mapped, charge, rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f"MD_marker_molecule_charge_mismatch:{label}")
            elif charge:
                raise ValueError(f"MD_charged_marker_requires_atom_charge_mapping:{label}")
            seen.update(covered)
            mapped_atoms.update(atoms)
        if seen != markers:
            raise ValueError(f"MD_marker_molecule_mapping_incomplete:{label}")
        return dict(
            count=len(seen),
            charge_source=self.charge_mapping.source_ref if self.charge_mapping else None,
        )

    @property
    def elapsed_blocks(self):
        return self._elapsed_blocks

    @property
    def elapsed_blocks_share_samples(self):
        return self._elapsed_blocks_share_samples

    def joint_sources(self):
        joint = self.result.joint_blocks
        records = [joint["topology"], *joint["segments"]]
        names = [self.topology, *self.paths]
        if len(records) != len(names):
            raise ValueError("joint_block_sources_incomplete")
        hashes = {}
        for name, record in zip(names, records, strict=True):
            path = Path(name)
            if str(path.resolve()) != record["path"] or path.stat().st_size != record["bytes"]:
                raise ValueError("joint_block_source_identity_mismatch")
            if hashes.setdefault(name, record["sha256"]) != record["sha256"]:
                raise ValueError("conflicting_embedded_topology_hash")
        return hashes

    def provenance(self):
        r = self.result
        # Do not change historical profile IDs merely by adding optional checks.
        absent = {k for k in ("lammps_ids", "validated_step_clock") if getattr(r, k) is None}
        payload = json.dumps(r.model_dump(exclude=absent), sort_keys=True).encode()
        digest = hashlib.sha256(payload).hexdigest()
        return {
            **self.model_dump(exclude={"result"}),
            "profile_sha256": digest,
            "edges_nm": r.edges_nm,
            "frames": r.frames,
            "blocks": r.blocks,
            "time_range_ps": [r.time_ps[0], r.time_ps[-1]],
            "weighting": "uniform_frames",
            "snapshot_checked": len(r.snapshots) == r.frames,
            "correlation": self._correlation,
            "precision": r.precision,
        }


def checked_runs(data, **checks):
    request = dict(data)
    expected = request.pop("input_sha256", None)
    mlp_page = request.pop("mlp_trajectory", None)
    runs, source = _checked_runs(request, **checks)
    joint_runs = [run for run in runs if run.result.joint_blocks is not None]
    if joint_runs:
        if len(joint_runs) != len(runs):
            raise ValueError("joint_blocks_required_for_all_replicas")
        combined = {}
        for run in joint_runs:
            for name, digest in run.joint_sources().items():
                if combined.setdefault(name, digest) != digest:
                    raise ValueError("conflicting_joint_source_hash")
        if expected is not None and expected != combined:
            raise ValueError("joint_block_input_hash_mismatch")
        expected = combined
        source["joint_blocks"] = [
            dict(
                seed=run.result.seed,
                coordinates_verified=len(run.result.snapshots) == run.result.frames,
                elapsed_blocks_share_samples=run.elapsed_blocks_share_samples,
                residence=run._joint_residence,
                elapsed=run._elapsed_evidence,
                moments=run.result.joint_blocks["blocks"],
            )
            for run in joint_runs
        ]
    source["input_identity_checked"] = False
    if expected is not None:
        paths = list(dict.fromkeys(path for run in runs for path in [run.topology, *run.paths]))
        if (
            not isinstance(expected, dict)
            or len(paths) != len(expected)
            or set(paths) != set(expected)
        ):
            raise ValueError("incomplete_input_sha256")
        resolved = verify_md_files(expected)
        source.update(
            input_identity_checked=True, input_sha256=expected, input_resolved_paths=resolved
        )
    if "mlp_trajectory" in data:
        if not source["input_identity_checked"] or any(
            run.result.source_format != "extxyz" for run in runs
        ):
            raise ValueError("MLP_trajectory_requires_verified_extxyz_sources")
        if isinstance(mlp_page, dict) and "replicas" in mlp_page:
            per_seed = _mlp_replica_sources(mlp_page, {run.result.seed for run in runs})
            lineages = [
                dict(
                    seed=run.result.seed,
                    **_bind_mlp_trajectory(per_seed[run.result.seed], run, expected),
                )
                for run in runs
            ]
            if any(
                len({row[key] for row in lineages}) != 1 for key in ("parent_id", "model_sha256")
            ):
                raise ValueError("MLP_replicas_require_one_parent_and_model")
            if len({row["trajectory_id"] for row in lineages}) != len(runs):
                raise ValueError("MLP_replicas_require_distinct_trajectory_ids")
            source["mlp_trajectory"] = {"replicas": lineages}
        elif len(runs) == 1:
            source["mlp_trajectory"] = _bind_mlp_trajectory(mlp_page, runs[0], expected)
        else:
            raise ValueError("MLP_trajectory_requires_explicit_replica_sources")
    return runs, source


def _mlp_replica_sources(source, seeds):
    rows = source["replicas"]
    if (
        source.keys() != {"replicas"}
        or not isinstance(rows, list)
        or any(
            not isinstance(row, dict)
            or row.keys() != {"seed", "trajectory"}
            or type(row["seed"]) is not int
            for row in rows
        )
    ):
        raise ValueError("MLP_trajectory_requires_explicit_replica_sources")
    by_seed = {row["seed"]: row["trajectory"] for row in rows}
    if by_seed.keys() != seeds or len(by_seed) != len(rows):
        raise ValueError("MLP_trajectory_sources_must_match_replica_seeds")
    return by_seed


def _mlp_pages(segment):
    pages = segment.get("pages", [segment]) if isinstance(segment, dict) else None
    if not isinstance(pages, list) or not pages:
        raise ValueError("MLP_requires_complete_trajectory_page_and_receipt_identity")
    identity = None
    end = 0
    for page in pages:
        if not isinstance(page, dict) or (
            page.get("status") != "ok"
            or page.get("section") != "trajectory_extxyz"
            or page.get("operation") != "dynamics"
            or page.get("integrity_scope") != "receipt"
        ):
            raise ValueError("MLP_requires_dynamics_trajectory_receipt")
        ref, value = page.get("receipt"), page.get("value")
        request_sha = page.get("request_sha256")
        if (
            not isinstance(ref, dict)
            or not isinstance(ref.get("path"), str)
            or not ref["path"]
            or any(
                not isinstance(sha, str) or re.fullmatch("[a-f0-9]{64}", sha) is None
                for sha in (ref.get("sha256"), request_sha)
            )
            or not isinstance(value, dict)
            or type(value.get("offset")) is not int
            or value["offset"] != end
            or type(value.get("total")) is not int
            or value["total"] <= end
            or "next_offset" not in value
            or not isinstance(value.get("extxyz"), str)
        ):
            raise ValueError("MLP_requires_complete_trajectory_page_and_receipt_identity")
        current = (ref["path"], ref["sha256"], request_sha, value["total"])
        if identity is not None and current != identity:
            raise ValueError("MLP_trajectory_pages_require_one_source_receipt")
        identity = current
        next_offset = value["next_offset"]
        end = value["total"] if next_offset is None else next_offset
        if (
            type(end) is not int
            or not 1 <= end - value["offset"] <= 128
            or (next_offset is not None and end >= value["total"])
        ):
            raise ValueError("MLP_trajectory_segment_next_offset_mismatch")
        yield identity, value["extxyz"], end - value["offset"]
    if end != identity[-1]:
        raise ValueError("MLP_requires_complete_trajectory_page_and_receipt_identity")


def _mlp_segment_run(summary, receipt, grid, offset, frame_identity, previous):
    """Match producer restart metadata to the pages and to the preceding segment."""
    if (
        not isinstance(summary, dict)
        or summary.get("status") != "ok"
        or summary.get("section") != "summary"
        or summary.get("operation") != "dynamics"
        or summary.get("integrity_scope") != "receipt"
        or summary.get("receipt") != receipt["source_receipt"]
        or summary.get("request_sha256") != receipt["request_sha256"]
        or not isinstance(value := summary.get("value"), dict)
    ):
        raise ValueError("MLP_segment_requires_matching_summary_receipt")
    run = value.get("run_sha256")
    start, end = value.get("segment_start_step"), value.get("end_step")
    stride = grid["step_interval"]
    first = grid["first_step"] + offset * stride
    if (
        not isinstance(run, str)
        or re.fullmatch("[a-f0-9]{64}", run) is None
        or value.get("status") not in ("ok", "stopped")
        or any(value.get(key) != expected for key, expected in frame_identity.items())
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end
        or type(value.get("sample_stride")) is not int
        or value["sample_stride"] != stride
        or value.get("frames_count") != receipt["frame_count"]
        or (0 if start == 0 else (start // stride + 1) * stride) != first
        or (end // stride) * stride != first + (receipt["frame_count"] - 1) * stride
        or (start > 0 and value.get("momenta_restored") is not True)
        or (
            previous is not None
            and (previous["run_sha256"] != run or previous["end_step"] != start)
        )
    ):
        raise ValueError("MLP_segment_run_or_checkpoint_boundary_mismatch")
    return dict(run_sha256=run, start_step=start, end_step=end, status=value["status"])


def _bind_mlp_trajectory(page, run, expected):
    """Check exact assembled bytes and validate each retained frame once."""
    from ase.io import iread

    segments = page.get("segments", [page]) if isinstance(page, dict) else None
    if not isinstance(segments, list) or not segments:
        raise ValueError("MLP_requires_ordered_trajectory_segments")
    grid = run.result.declared_time_grid
    if not grid:
        raise ValueError("MLP_trajectory_requires_time_and_step_grid")
    snapshots = run.result.snapshots
    if not all(isinstance(row, SegmentSnapshot) for row in snapshots):
        raise ValueError("MLP_trajectory_requires_complete_profile_coordinates")
    frames = {row.source_frame: row for row in snapshots}
    if len(frames) != run.result.frames or min(frames) < 0:
        raise ValueError("MLP_trajectory_requires_complete_profile_coordinates")
    validated = [list(_mlp_pages(segment)) for segment in segments]
    byte_hash = hashlib.sha256()
    for pages in validated:
        for _, raw, _ in pages:
            byte_hash.update(raw.encode())
    trajectory_sha = byte_hash.hexdigest()
    if expected[run.topology] != trajectory_sha:
        raise ValueError("MLP_trajectory_page_digest_mismatch")

    count = 0
    provenance = None
    lineage = []
    seen = set()
    previous_segment = None
    for segment, pages in zip(segments, validated, strict=True):
        (path, receipt_sha, request_sha, total), _, _ = pages[0]
        if receipt_sha in seen:
            raise ValueError("MLP_trajectory_repeated_segment_receipt")
        seen.add(receipt_sha)
        lineage.append(
            dict(
                offset=count,
                frame_count=total,
                source_receipt=dict(path=path, sha256=receipt_sha),
                request_sha256=request_sha,
                page_count=len(pages),
            )
        )
        for _, raw, size in pages:
            page_start = count
            for atoms in iread(StringIO(raw), format="extxyz"):
                provenance = _verify_mlp_frame(
                    atoms, grid, count, frames.get(count), run, provenance
                )
                count += 1
            if count - page_start != size:
                raise ValueError("MLP_trajectory_page_count_mismatch")
        if len(segments) > 1:
            record = lineage[-1]
            previous_segment = _mlp_segment_run(
                segment.get("summary"), record, grid, record["offset"], provenance, previous_segment
            )
            record["dynamics_run"] = previous_segment
    if count < 2 or max(frames) >= count:
        raise ValueError("MLP_trajectory_page_count_mismatch")
    return dict(
        provenance,
        **(
            {key: lineage[0][key] for key in ("source_receipt", "request_sha256")}
            if len(lineage) == 1
            else {}
        ),
        **({"segments": lineage} if "segments" in page else {}),
        trajectory_sha256=trajectory_sha,
        sampled_frames=count,
        native_grid=dict(grid),
        evidence_kind="unlabeled_geometry",
    )


def _verify_mlp_frame(atoms, grid, index, frame, run, previous):
    info = atoms.info
    identity = {name: info.get(name) for name in ("trajectory_id", "parent_id", "model_sha256")}
    step, time = info.get("md_step"), info.get("time_fs")
    if (
        not all(isinstance(value, str) and value for value in identity.values())
        or re.fullmatch("[a-f0-9]{64}", identity["model_sha256"]) is None
        or (previous is not None and identity != previous)
        or info.get("label_status") != "unlabeled"
        or not isinstance(step, (int, np.integer))
        or isinstance(step, (bool, np.bool_))
        or step != grid["first_step"] + index * grid["step_interval"]
        or not isinstance(time, (int, float, np.integer, np.floating))
        or isinstance(time, (bool, np.bool_))
        or not math.isclose(
            time,
            1000 * grid.get("first_time_ps", 0.0) + index * grid["frame_interval_fs"],
            abs_tol=1e-7,
            rel_tol=0,
        )
    ):
        raise ValueError("MLP_trajectory_identity_or_native_grid_mismatch")
    cell = atoms.cell.array
    if atoms.get_chemical_symbols() != run.symbols or not atoms.pbc.all():
        raise ValueError("MLP_trajectory_profile_geometry_mismatch")
    if frame is not None:
        if not np.allclose(cell, np.asarray(frame.cell()) * 10, atol=1e-6, rtol=0):
            raise ValueError("MLP_trajectory_profile_geometry_mismatch")
        shift = (np.asarray(frame.xyz_nm) * 10 - atoms.positions) @ np.linalg.inv(cell)
        if not np.allclose(shift, np.rint(shift), atol=1e-6, rtol=0):
            raise ValueError("MLP_trajectory_profile_geometry_mismatch")
    return identity


def md_replica(data, seed):
    """Project one explicitly selected replica from the producer's ensemble receipt."""
    result = data.get("result") or {}
    rows = result.get("replicas")
    partial = result.get("status") == "partial" and result.get("blockers") == [
        "incomplete_replicas"
    ]
    if (
        type(seed) is not int
        or seed < 1
        or (not partial and (result.get("status") != "ok" or result.get("blockers")))
        or (result.get("readiness") or {}).get("blockers")
        or not isinstance(rows, list)
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError("replica_seed_requires_a_complete_ensemble_receipt")
    indices = [i for i, row in enumerate(rows) if row.get("seed") == seed]
    if len(indices) != 1:
        raise ValueError("replica_seed_must_identify_one_MD_member")
    i = indices[0]
    selected = rows[i]
    if selected.get("status", "ok") != "ok" or (
        not partial and selected["edges_nm"] != result["edges_nm"]
    ):
        raise ValueError("invalid_selected_MD_replica")
    snapshots = [
        {k: v for k, v in frame.items() if k != "concentration_replica_sem_mol_L"}
        for frame in selected["snapshots"]
    ]
    repeated = data.get("replica_paths")
    if partial:
        failures = result.get("failed_replicas")
        if (
            not isinstance(failures, list)
            or not failures
            or set(r["seed"] for r in failures) & {r["seed"] for r in rows}
            or selected.get("joint_blocks") is None
        ):
            raise ValueError("partial_MD_requires_bound_successful_replica")
        # A partial ensemble has no order linking its successful rows to
        # caller-declared paths. Coverage and digests belong to the member.
        paths = [segment["path"] for segment in selected["joint_blocks"]["segments"]]
    elif repeated is None:
        paths = list(dict.fromkeys(row["source_path"] for row in snapshots))
    elif isinstance(repeated, list) and len(repeated) == len(rows):
        paths = repeated[i]
    else:
        raise ValueError("replica_paths_mismatch")
    if not isinstance(paths, list) or not paths or any(not isinstance(path, str) for path in paths):
        raise ValueError("selected_MD_replica_requires_source_paths")
    projection = {
        k: v for k, v in data.items() if k not in {"replica_paths", "independent_replicas_ref"}
    }
    projection.update(result={"status": "ok", **selected, "snapshots": snapshots}, paths=paths)
    if "mlp_trajectory" in projection:
        source = projection["mlp_trajectory"]
        if partial or not isinstance(source, dict) or "replicas" not in source:
            raise ValueError("MLP_trajectory_requires_explicit_replica_sources")
        projection["mlp_trajectory"] = _mlp_replica_sources(source, {row["seed"] for row in rows})[
            seed
        ]
    if selected.get("source_format") in {"extxyz", "vasp-xdatcar"}:
        if len(paths) != 1:
            raise ValueError("AIMD_requires_one_embedded_topology_per_replica")
        projection["topology"] = paths[0]
    if "input_sha256" in projection:
        projection["input_sha256"] = {
            key: data["input_sha256"][key]
            for key in dict.fromkeys([projection["topology"], *paths])
        }
    return projection


def verify_md_files(expected, *, digests=None):
    seen, resolved = set(), {}
    if digests is None:
        digests = {}

    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    for name, expected_digest in expected.items():
        try:
            path = Path(name)
            if not path.is_file():
                raise ValueError("missing_md_input")
            target = path.resolve(strict=True)
            fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("missing_md_input")
                key = (target, stamp(before))
                digest = digests.get(key)
                if digest is None:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                after = os.fstat(stream.fileno())
            current = target.stat()
            if (
                path.resolve(strict=True) != target
                or key[1] != stamp(after)
                or key[1] != stamp(current)
            ):
                raise ValueError("changed_or_duplicated_md_input")
        except OSError as exc:
            raise ValueError("unreadable_md_input") from exc
        if digest != expected_digest or digest in seen:
            raise ValueError("changed_or_duplicated_md_input")
        digests[key] = digest
        seen.add(digest)
        resolved[name] = str(target)
    return resolved


def _replica_observation(values, supplied, mean_key, sem_key, independent, error):
    mean = values.mean(axis=0)
    sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    for key, expected in ((mean_key, mean), (sem_key, sem)):
        if np.shape(supplied.get(key)) != expected.shape or not np.allclose(
            supplied[key], expected, rtol=1e-8, atol=1e-12
        ):
            raise ValueError(error)
    return {
        mean_key: mean.tolist(),
        "observed_replica_range": np.stack((values.min(0), values.max(0)), axis=-1).tolist(),
        **({sem_key: sem.tolist()} if independent else {}),
    }


def _checked_runs(data, **checks):
    """Keep the common topology and independent trajectory origins separate."""
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("result"), dict)
        or "replicas" not in data["result"]
    ):
        md = Analysis.model_validate(data).checked(**checks)
        return [md], md.provenance()
    common = dict(data)
    result = common.pop("result")
    runs = result["replicas"]
    if (
        result.get("status") != "ok"
        or result.get("blockers")
        or not isinstance(result.get("readiness", {}), dict)
        or result.get("readiness", {}).get("blockers")
        or not isinstance(runs, list)
        or not 2 <= len(runs) <= 64
        or result.get("weighting")
        != "equal per replica; independent seeds declared, independence not verified"
    ):
        raise ValueError("invalid_replica_result")
    ref = common.pop("independent_replicas_ref", None)
    if ref is not None and (not isinstance(ref, str) or not ref.strip()):
        raise ValueError("invalid_replica_evidence")
    groups = common.pop("replica_paths", None)
    paths = common.pop("paths", None)
    if groups is not None and (not isinstance(groups, list) or len(groups) != len(runs)):
        raise ValueError("replica_paths_mismatch")
    checked = []
    seeds = set()
    seen = set()
    identities = set()
    traces = set()
    for i, raw in enumerate(runs):
        if (
            not isinstance(raw, dict)
            or raw.get("status", "ok") != "ok"
            or raw.get("edges_nm") != result["edges_nm"]
        ):
            raise ValueError("incompatible_replica_profile")
        if any(key in raw and raw[key] != value for key, value in common.items()):
            raise ValueError("heterogeneous_replica_context")
        r = Result.model_validate({"status": "ok", **raw})
        if not r.seed or r.seed < 1 or r.seed in seeds:
            raise ValueError("distinct_positive_replica_seeds_required")
        seeds.add(r.seed)
        snapshots = [f for f in r.snapshots if isinstance(f, SegmentSnapshot)]
        if len(snapshots) != len(r.snapshots):
            raise ValueError("replica_snapshot_source_required")
        files = (
            groups[i]
            if groups is not None
            else list(dict.fromkeys(f.source_path for f in snapshots))
        )
        context = common
        if r.embedded_topology:
            if len(files) != 1 or (i == 0 and common["topology"] != files[0]):
                raise ValueError("AIMD_requires_one_embedded_topology_per_replica")
            context = dict(common, topology=files[0])
        md = Analysis(**context, paths=files, result=r).checked(**checks)
        for path in md.paths:
            try:
                canonical = Path(path).resolve()
            except (OSError, RuntimeError) as exc:
                raise ValueError("unresolvable_replica_path") from exc
            if canonical in seen:
                raise ValueError("reused_replica_trajectory")
            seen.add(canonical)
        if snapshots:
            first = snapshots[0]
            identities.add((tuple(first.atom_names), tuple(first.atom_serials)))
            # Keep binary64 precision without letting the sign of a zero
            # turn a copied trajectory into a second independent observation.
            trace = hashlib.sha256()
            for frame in snapshots:
                geometry = np.asarray([*frame.xyz_nm, *frame.cell_nm], dtype="<f8")
                geometry[geometry == 0] = 0.0
                trace.update(geometry)
            digest = trace.digest()
            if digest in traces:
                raise ValueError("duplicate_replica_coordinates")
            traces.add(digest)
        checked.append(md)
    if (
        len({r.result.embedded_topology for r in checked}) != 1
        or len(identities) > 1
        or (
            paths is not None
            and paths not in (checked[0].paths, [p for m in checked for p in m.paths])
        )
    ):
        raise ValueError("inconsistent_replica_identity_or_paths")
    ensemble = {}
    elapsed_count = sum(run._elapsed_evidence is not None for run in checked)
    joint_elapsed = result.get("joint_elapsed")
    if joint_elapsed is not None and elapsed_count != len(checked):
        raise ValueError("incomplete_elapsed_replica_statistics")
    for label in ("C", "N"):
        values = np.asarray([getattr(m.result, label).mol_L for m in checked])
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(len(checked))
        supplied = result["ensemble"][label]
        for key, expected in (("mol_L", mean), ("replica_sem_mol_L", sem)):
            if np.shape(supplied[key]) != expected.shape or not np.allclose(
                supplied[key], expected, rtol=1e-8, atol=1e-12
            ):
                raise ValueError("inconsistent_replica_statistics")
        for m in checked:
            if m.result.snapshots:
                reported = m.result.snapshots[0].concentration_replica_sem_mol_L
                if reported is not None and not np.allclose(
                    reported[label], sem, rtol=1e-8, atol=1e-12
                ):
                    raise ValueError("inconsistent_snapshot_replica_sem")
        ensemble[label] = {"mol_L": mean.tolist()}
        if ref:
            ensemble[label]["replica_sem_mol_L"] = sem.tolist()
        if elapsed_count == len(checked) and "time_mean_mol_L" in supplied:
            if supplied.get("time_contributing_replicas") != elapsed_count:
                raise ValueError("incomplete_elapsed_replica_statistics")
            timed = np.asarray([getattr(run.result, label).time_mean_mol_L for run in checked])
            ensemble[label]["elapsed"] = _replica_observation(
                timed,
                supplied,
                "time_mean_mol_L",
                "time_replica_sem_mol_L",
                ref,
                "inconsistent_elapsed_replica_statistics",
            )
    elapsed_ensemble = {}
    if joint_elapsed is not None and all(run.elapsed_blocks is not None for run in checked):
        carbon, nitrogen, product, occupancy = np.asarray(
            [run.elapsed_blocks.mean(0) for run in checked]
        ).transpose(1, 0, 2)
        for key, values in (
            ("CN_mean_product_mol_L2", product),
            ("joint_occupied_time_fraction", occupancy),
            ("CN_covariance_mol_L2", product - carbon * nitrogen),
            ("C_minus_N_mean_mol_L", carbon - nitrogen),
        ):
            elapsed_ensemble[key] = _replica_observation(
                values,
                joint_elapsed.get(key, {}),
                "mean",
                "replica_sem",
                ref,
                "inconsistent_joint_elapsed_replica_statistics",
            )
    return checked, {
        "weighting": "equal_per_replica",
        "independent_replicas_ref": ref,
        "uncertainty": "conditional_on_declared_independence"
        if ref
        else "independence_not_established",
        "ensemble": ensemble,
        **({"joint_elapsed_ensemble": elapsed_ensemble} if elapsed_ensemble else {}),
        "replicas": [dict(m.provenance(), seed=m.result.seed) for m in checked],
    }


def snapshot_input(data, md):
    if len(md.result.snapshots) != md.result.frames or data.get("center") not in [
        md.particle_ids[i] for i in md.surface
    ]:
        raise ValueError("surface_center_and_complete_extract_required")
    args = {k: v for k, v in data.items() if k not in {"md_analysis", "shell_radius_angstrom"}}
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
    return args | derived
