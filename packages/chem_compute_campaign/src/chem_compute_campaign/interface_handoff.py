"""Select a complete periodic snapshot from an equilibrated interface sample."""

import hashlib
import re
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from io import StringIO
from typing import Annotated, Literal

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import write
from pydantic import BaseModel, ConfigDict, Field

from .external_observation import OutputFile, fragment_hash, observe

Vector = Annotated[list[float], Field(min_length=3, max_length=3)]


class Frame(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    time_ps: float
    joined_frame: int | None = Field(default=None, ge=0)
    step: int | None = None
    particle_ids: list[int]
    symbols: list[str]
    positions: list[Vector]
    cell: list[Vector] = Field(min_length=3, max_length=3)


class SinglePoint(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    input_sha256: str
    exit_code: int
    stdout: str
    stderr: str

    def parse(self, name, files):
        if self.exit_code or name not in files:
            raise ValueError(f"failed_or_unrequested_single_point:{name}")
        fragment = files[name]
        digest = hashlib.sha256(fragment["xyz"].encode()).hexdigest()
        command = " ".join([name, "input.xyz", *fragment["args"], "--sp"])
        if (
            digest != self.input_sha256
            or len(re.findall(r"(?:^|[/ ])" + re.escape(command) + r"[ \t]*$", self.stdout, re.M))
            != 1
        ):
            raise ValueError(f"single_point_input_mismatch:{name}")
        if name == "xtb":
            complete = (
                "normal termination of xtb" in self.stderr
                and "convergence criteria satisfied after" in self.stdout
            )
        else:
            complete = self.stdout.rstrip().endswith("CREST terminated normally.")
        energies = re.findall(r"^[ \t|]*TOTAL ENERGY[ \t]+(\S+)[ \t]+Eh[ \t|]*$", self.stdout, re.M)
        if not complete or len(energies) != 1 or not np.isfinite(float(energies[0])):
            raise ValueError(f"incomplete_or_ambiguous_single_point:{name}")
        return {
            "input_sha256": digest,
            "energy_eh": float(energies[0]),
            "stdout_sha256": hashlib.sha256(self.stdout.encode()).hexdigest(),
            "scientific_qualification": False,
        }


class InterfaceSample(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )
    source: str = Field(min_length=1)
    topology: str = Field(min_length=1)
    length_unit: Literal["angstrom", "nm"]
    center: int
    neighbors: list[int] = Field(min_length=1)
    resolve_elements: list[str] = Field(default_factory=list)
    cutoff_angstrom: float = Field(gt=0)
    equilibrated_after_ps: float
    target: Literal["dft", "aimd"]
    pbc: list[bool] = Field(min_length=3, max_length=3)
    frames: list[Frame] = Field(min_length=1)
    frame_time_ps: float | None = None
    output_files: dict[Literal["cp2k", "qe", "lammps", "plumed", "pyscf"], OutputFile] = Field(
        default_factory=dict
    )
    exports: list[Literal["cp2k", "qe", "xtb", "crest", "plumed", "pyscf", "lammps"]] = Field(
        default_factory=list
    )
    charge: int | None = None
    spin: int | None = Field(default=None, ge=0)
    single_points: dict[Literal["xtb", "crest"], SinglePoint] = Field(default_factory=dict)


class FrameTimeNotFound(ValueError):
    """Bracket a missing point only after validating the entire ordered input."""

    def __init__(self, sample: InterfaceSample):
        super().__init__("requested_time_ps_not_in_retained_frames")
        frames = sample.frames
        target = sample.frame_time_ps
        assert target is not None
        right = bisect_left(
            frames, max(target, sample.equilibrated_after_ps), key=lambda f: f.time_ps
        )
        self.lookup = {
            "requested_time_ps": target,
            "equilibrated_after_ps": sample.equilibrated_after_ps,
            "retained_neighbors": [
                {
                    "input_frame_index": i,
                    **frames[i].model_dump(
                        include={"time_ps", "joined_frame", "step"}, exclude_none=True
                    ),
                }
                for i in (right - 1, right)
                if 0 <= i < len(frames) and frames[i].time_ps >= sample.equilibrated_after_ps
            ],
        }


def _fragments(sample, atoms, index):
    files = {}
    periodic = "".join(axis for axis, enabled in zip("XYZ", sample.pbc, strict=True) if enabled)
    cell = [" ".join(map(str, row)) for row in atoms.cell.tolist()]
    xyz = StringIO()
    write(xyz, atoms, format="xyz")
    coords = "\n".join(xyz.getvalue().splitlines()[2:])
    if "lammps" in sample.exports:
        data = StringIO()
        write(data, atoms, format="lammps-data", atom_style="atomic", units="metal", masses=True)
        files["lammps"] = data.getvalue()
    if "cp2k" in sample.exports:
        vectors = "\n".join(f"{k} {v}" for k, v in zip("ABC", cell, strict=True))
        files["cp2k"] = (
            f"&SUBSYS\n&CELL\n{vectors}\nPERIODIC {periodic or 'NONE'}\n&END CELL\n"
            f"&COORD\n{coords}\n&END COORD\n&END SUBSYS\n"
        )
    if "qe" in sample.exports:
        if periodic != "XYZ":
            raise ValueError("qe_requires_periodic_cell")
        files["qe"] = (
            "CELL_PARAMETERS angstrom\n"
            + "\n".join(cell)
            + "\nATOMIC_POSITIONS angstrom\n"
            + coords
            + "\n"
        )
    if "plumed" in sample.exports:
        if periodic and periodic != "XYZ":
            raise ValueError("plumed_partial_pbc_not_supported")
        suffix = "" if periodic else " NOPBC"
        files["plumed"] = "UNITS LENGTH=A\n" + "".join(
            f"d{i}: DISTANCE ATOMS={index[sample.center] + 1},{index[pid] + 1}{suffix}\n"
            for i, pid in enumerate(sample.neighbors, 1)
        )
    molecular = set(sample.exports) & {"xtb", "crest", "pyscf"}
    if molecular:
        if periodic or sample.charge is None or sample.spin is None:
            raise ValueError("isolated_molecule_charge_and_2S_required")
        electrons = int(atoms.numbers.sum()) - sample.charge
        if electrons <= 0 or electrons < sample.spin or (electrons - sample.spin) % 2:
            raise ValueError("incompatible_charge_and_spin")
        for name in sorted(molecular - {"pyscf"}):
            files[name] = {
                "xyz": xyz.getvalue(),
                "args": ["--chrg", str(sample.charge), "--uhf", str(sample.spin)],
            }
        if "pyscf" in molecular:
            files["pyscf"] = {
                "atom": [[a.symbol, a.position.tolist()] for a in atoms],
                "unit": "Angstrom",
                "charge": sample.charge,
                "spin": sample.spin,
            }
    return files


def _shell(md, frame, center, radius):
    if (
        type(radius) not in (float, int)
        or not np.isfinite(radius)
        or radius <= 0
        or not hasattr(frame, "whole_xyz_nm")
    ):
        raise ValueError("positive_radius_and_whole_coordinates_required")
    atoms = Atoms(
        md.symbols, positions=np.asarray(frame.whole_xyz_nm) * 10, cell=frame.cell() * 10, pbc=True
    )
    origin = md.particle_ids.index(center)
    keep = set(md.surface)
    seen = set(keep)
    for group in md.result.molecules:
        ids = group.atom_indices
        if (
            seen.intersection(ids)
            or len(set(ids)) != len(ids)
            or min(ids) < 0
            or max(ids) >= len(atoms)
        ):
            raise ValueError("invalid_molecule_membership")
        seen.update(ids)
        vectors = atoms.get_distances(origin, ids, mic=True, vector=True)
        distances = np.linalg.norm(vectors, axis=1)
        closest = int(distances.argmin())
        if distances[closest] <= radius:
            shift = atoms.positions[origin] + vectors[closest] - atoms.positions[ids[closest]]
            atoms.positions[ids] += shift
            keep.update(ids)
    if len(seen) != len(atoms):
        raise ValueError("complete_solvent_partition_required")
    output = StringIO()
    write(output, atoms[sorted(keep)], format="vasp", sort=False)
    return dict(
        poscar=output.getvalue(),
        particle_ids=[md.particle_ids[j] for j in sorted(keep)],
        radius_angstrom=radius,
        geometry_only=True,
    )


def select_snapshot(data):
    if isinstance(data, dict) and "md_analysis" in data:
        from .md_profile import checked_runs, md_replica, snapshot_input

        if "frame_time_ps" in data:
            raise ValueError("frame_time_ps_requires_direct_frames")
        if "replica_seed" in data:
            data = dict(data)
            seed = data.pop("replica_seed")
            if "shell_seed" in data:
                raise ValueError("choose_replica_seed_or_shell_seed")
            data["md_analysis"] = md_replica(data["md_analysis"], seed)
        runs, source = checked_runs(data["md_analysis"])
        if "shell_seed" in data:
            from .shell_handoff import select_shell

            return select_shell(data, runs, source)
        samples = [_scan(snapshot_input(data, md)) for md in runs]
        probabilities = Counter()
        for _, _, counts, joint, _ in samples:
            for key, n in joint.items():
                probabilities[key] += Fraction(n, counts.total() * len(runs))
        mode = probabilities.most_common(1)[0][0]
        i = next(i for i, s in enumerate(samples) if mode in s[-1])
        md = runs[i]
        selected = _render(*samples[i], mode)
        frame = md.result.snapshots[md.result.time_ps.index(selected["time_ps"])]
        selected["unique_geometry_count"] = len(
            {
                hashlib.sha256(np.round(np.vstack([f.cell(), f.xyz_nm]), 9).tobytes()).digest()
                for run in runs
                for f in run.result.snapshots
            }
        )
        if "shell_radius_angstrom" in data:
            groups = [m.atom_indices for m in md.result.molecules]
            if not groups or any(
                [m.atom_indices for m in run.result.molecules] != groups for run in runs
            ):
                raise ValueError("common_molecule_partition_required")
            selected["shell"] = _shell(md, frame, selected["center"], data["shell_radius_angstrom"])
        source["selected_frame"] = frame.model_dump(exclude={"xyz_nm", "whole_xyz_nm"})
        if len(runs) > 1:
            source["selected_replica_index"] = i
            if not source["independent_replicas_ref"]:
                source["selected_frame"].pop("concentration_replica_sem_mol_L", None)
            selected["selection"] = "first_frame_of_equal_replica_modal_composition"
            selected["joint_probabilities"] = []
            for key, p in probabilities.items():
                values = [joint[key] / counts.total() for _, _, counts, joint, _ in samples]
                row = dict(
                    counts=dict(zip(("C", "N"), key, strict=True)),
                    probability=float(p),
                    per_replica=values,
                )
                if source["independent_replicas_ref"]:
                    row["replica_sem"] = float(np.std(values, ddof=1) / np.sqrt(len(values)))
                selected["joint_probabilities"].append(row)
            selected["selected_replica_joint_counts"] = selected.pop("joint_counts")
            selected["selected_replica_coordination_histogram"] = selected.pop(
                "coordination_histogram"
            )
        return {**selected, "md_source": source}
    return _render(*_scan(data))


def _scan(data):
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
    elements = sample.resolve_elements
    if elements and (
        len(set(elements)) != len(elements)
        or set(elements) != {first.symbols[index[i]] for i in sample.neighbors}
    ):
        raise ValueError("elements_must_match_neighbor_selection")
    joint = Counter()
    representatives = {}
    previous = -np.inf
    previous_joined = -1
    for frame in sample.frames:
        if frame.time_ps <= previous:
            raise ValueError("nonmonotonic_time_ps")
        previous = frame.time_ps
        if frame.joined_frame is not None:
            if frame.joined_frame <= previous_joined:
                raise ValueError("nonmonotonic_joined_frame")
            previous_joined = frame.joined_frame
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
        # Keep checking order, geometry and particle identity across the full
        # input. A point request must never fall back to a nearby or modal frame.
        if sample.frame_time_ps is not None and frame.time_ps != sample.frame_time_ps:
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
        key = len(contacts)
        if elements:
            by_element = Counter(first.symbols[index[i]] for i in contacts)
            key = tuple(by_element[e] for e in elements)
            joint[key] += 1
        representatives.setdefault(key, (frame.time_ps, atoms, contacts))
    if sample.frame_time_ps is not None:
        if not representatives:
            raise FrameTimeNotFound(sample)
    elif counts.total() < 2:
        raise ValueError("insufficient_post_equilibration_frames")
    return sample, index, counts, joint, representatives


def _render(sample, index, counts, joint, representatives, mode=None):
    elements = sample.resolve_elements
    frame_info = {}
    if sample.frame_time_ps is not None:
        time, atoms, contacts = next(iter(representatives.values()))
        selection = "exact_frame_time_ps"
        position = next(i for i, f in enumerate(sample.frames) if f.time_ps == time)
        frame_info = {
            **sample.frames[position].model_dump(include={"joined_frame", "step"}, exclude_none=True),
            "input_frame_index": position,
            "input_frame_count": len(sample.frames),
            "input_time_window_ps": [sample.frames[0].time_ps, sample.frames[-1].time_ps],
            "counts_scope": "selected_frame_only",
        }
    else:
        if mode is None:
            mode = (joint or counts).most_common(1)[0][0]
        time, atoms, contacts = representatives[mode]
        selection = "first_frame_of_modal_composition" if joint else "first_frame_of_most_frequent_count"
    output = StringIO()
    write(output, atoms, format="vasp", sort=False)
    files = _fragments(sample, atoms, index)
    digests = {k: fragment_hash(v) for k, v in files.items()}
    return {
        **sample.model_dump(exclude={"frames", "single_points", "frame_time_ps"}),
        "single_points": {name: r.parse(name, files) for name, r in sample.single_points.items()},
        "type": sample.target,
        "time_ps": time,
        "particle_ids": sample.frames[0].particle_ids,
        "contact_ids": contacts,
        "coordination_histogram": {str(k): v for k, v in counts.items()},
        "joint_counts": [
            {"counts": dict(zip(elements, key, strict=True)), "frames": n}
            for key, n in joint.items()
        ],
        "selection": selection,
        **frame_info,
        "geometry_only": True,
        "fragments": files,
        "fragment_sha256": digests,
        "observations": observe(
            sample.output_files, digests, len(sample.neighbors), pyscf_fragment=files.get("pyscf")
        ),
        "poscar": output.getvalue(),
        "poscar_unit": "angstrom",
        "requires": [
            "review_periodicity_and_constraints",
            "set_electronic_state_and_method",
            *(["initialize_velocities_and_ensemble"] if sample.target == "aimd" else []),
        ],
    }
