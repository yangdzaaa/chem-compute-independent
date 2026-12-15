"""Select a complete periodic snapshot from an equilibrated interface sample."""

from collections import Counter
from io import StringIO
from typing import Annotated, Literal

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import write
from pydantic import BaseModel, ConfigDict, Field

Vector = Annotated[list[float], Field(min_length=3, max_length=3)]


class Frame(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    time_ps: float
    particle_ids: list[int]
    symbols: list[str]
    positions: list[Vector]
    cell: list[Vector] = Field(min_length=3, max_length=3)


class InterfaceSample(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )
    source: str = Field(min_length=1)
    topology: str = Field(min_length=1)
    length_unit: Literal["angstrom", "nm"]
    center: int
    neighbors: list[int] = Field(min_length=1)
    cutoff_angstrom: float = Field(gt=0)
    equilibrated_after_ps: float
    target: Literal["dft", "aimd"]
    pbc: list[bool] = Field(min_length=3, max_length=3)
    frames: list[Frame] = Field(min_length=2)


def select_snapshot(data):
    sample = InterfaceSample.model_validate(data)
    first = sample.frames[0]
    ids = first.particle_ids
    index = {pid: i for i, pid in enumerate(ids)}
    group = [sample.center, *sample.neighbors]
    if len(index) != len(ids) or len(set(group)) != len(group) or not set(group) <= index.keys():
        raise ValueError("invalid_particle_selection")
    if len(first.symbols) != len(ids) or any(not atomic_numbers.get(x) for x in first.symbols):
        raise ValueError("invalid_element_mapping")
    scale = 10.0 if sample.length_unit == "nm" else 1.0
    counts = Counter()
    representatives = {}
    previous = -np.inf
    for frame in sample.frames:
        if frame.time_ps <= previous:
            raise ValueError("nonmonotonic_time_ps")
        previous = frame.time_ps
        if (
            frame.particle_ids != ids
            or frame.symbols != first.symbols
            or len(frame.positions) != len(ids)
        ):
            raise ValueError("trajectory_identity_changed")
        cell = np.array(frame.cell) * scale
        positions = np.array(frame.positions) * scale
        if (
            not np.isfinite(positions).all()
            or not np.isfinite(cell).all()
            or not np.linalg.det(cell) > 0
        ):
            raise ValueError("invalid_geometry_or_cell")
        if frame.time_ps < sample.equilibrated_after_ps:
            continue
        atoms = Atoms(first.symbols, positions=positions, cell=cell, pbc=sample.pbc)
        distances = atoms.get_distances(
            index[sample.center], [index[i] for i in sample.neighbors], mic=True
        )
        if not np.isfinite(distances).all() or min(distances) <= 0:
            raise ValueError("invalid_neighbor_distance")
        contacts = [
            i
            for i, d in zip(sample.neighbors, distances, strict=True)
            if d <= sample.cutoff_angstrom
        ]
        counts[len(contacts)] += 1
        representatives.setdefault(len(contacts), (frame.time_ps, atoms, contacts))
    if counts.total() < 2:
        raise ValueError("insufficient_post_equilibration_frames")
    mode = counts.most_common(1)[0][0]
    time, atoms, contacts = representatives[mode]
    output = StringIO()
    write(output, atoms, format="vasp", sort=False)
    return {
        **sample.model_dump(exclude={"frames"}),
        "type": sample.target,
        "time_ps": time,
        "particle_ids": ids,
        "contact_ids": contacts,
        "coordination_histogram": {str(k): v for k, v in counts.items()},
        "selection": "first_frame_of_most_frequent_count",
        "geometry_only": True,
        "poscar": output.getvalue(),
        "poscar_unit": "angstrom",
        "requires": [
            "review_periodicity_and_constraints",
            "set_electronic_state_and_method",
            *(["initialize_velocities_and_ensemble"] if sample.target == "aimd" else []),
        ],
    }
