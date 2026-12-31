"""Build centroids only from complete, time-aligned i-PI ring polymers."""

import math
import re
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
from ase import Atoms, units
from ase.cell import Cell
from ase.data import atomic_numbers
from ase.geometry import minkowski_reduce

from .aimd_models import TrajectorySourceError
from .aimd_sampling_export import _write_new_bundle
from .aimd_sampling_interface import _images
from .aimd_trajectory import _fingerprint, _receipt

_TITLE = re.compile(
    r"^\s*#\s*CELL\(abcABC\):\s*(.+?)\s+Step:\s*(\d+)\s+Bead:\s*(\d+)"
    r"\s+positions\{([^}]+)\}\s+cell\{([^}]+)\}\s*$"
)
_LENGTH = {"angstrom": 1.0, "atomic_unit": units.Bohr, "bohr": units.Bohr}
_MAX_FRAME_ATOMS = 50_000
_MAX_FRAME_BYTES = 512 * 1024


@dataclass(frozen=True)
class BeadFrame:
    step: int
    symbols: tuple[str, ...]
    cell: np.ndarray
    positions: np.ndarray


def _coordinate_rows(handle, count):
    lines, byte_count = [], 0
    for _ in range(count):
        row = handle.readline()
        if not row.endswith("\n"):
            raise EOFError("incomplete i-PI coordinate row")
        byte_count += len(row.encode("utf-8"))
        if byte_count > _MAX_FRAME_BYTES:
            raise ValueError("i-PI coordinate frame exceeds the 512 KiB safety budget")
        lines.append(row)
    yield from lines


def _frames(handle, path, bead, bead_count, incomplete_tails, window, grid, decoded):
    lower, upper = window
    anchor, stride = grid
    previous = -1
    while size := handle.readline():
        try:
            count = int(size)
            if not 1 <= count <= _MAX_FRAME_ATOMS // bead_count:
                raise ValueError("invalid i-PI atom count")
            title = handle.readline()
            if not title.endswith("\n"):
                raise EOFError("incomplete i-PI frame title")
            metadata = _TITLE.match(title)
            if metadata is None:
                raise ValueError("expected i-PI positions XYZ with abcABC cell, explicit units, Step and Bead")
            cell, raw_step, raw_bead, position_unit, cell_unit = metadata.groups()
            step, recorded_bead = int(raw_step), int(raw_bead)
            if recorded_bead != bead or step <= previous or step > 2**63 - 1:
                raise ValueError("i-PI bead identity or monotone step order disagrees with the manifest")
            if step > upper:
                return
            if step < anchor or (step - anchor) % stride:
                raise ValueError("i-PI step disagrees with the declared save grid")
            previous = step
            if step < lower:
                for _ in _coordinate_rows(handle, count):
                    pass
                continue
            lengths = list(map(float, cell.split()))
            if (
                len(lengths) != 6 or not all(math.isfinite(value) for value in lengths)
                or not all(length > 0 for length in lengths[:3])
                or not all(0 < angle < 180 for angle in lengths[3:])
            ):
                raise ValueError("invalid i-PI cell parameters")
            if position_unit not in _LENGTH or cell_unit not in _LENGTH:
                raise ValueError("i-PI coordinates and cell require supported explicit length units")
            lengths[:3] = [value * _LENGTH[cell_unit] for value in lengths[:3]]
            lattice = Cell.fromcellpar(lengths).array
            positions, symbols = [], []
            for line in _coordinate_rows(handle, count):
                symbol, x, y, z = line.split()
                if symbol not in atomic_numbers or symbol == "X":
                    raise ValueError("invalid i-PI element label")
                symbols.append(symbol)
                positions.append((float(x), float(y), float(z)))
            xyz = np.asarray(positions) * _LENGTH[position_unit]
            if not np.isfinite(xyz).all() or not np.isfinite(lattice).all() or np.linalg.det(lattice) <= 1e-8:
                raise ValueError("i-PI frame has unusable coordinates or cell")
        except EOFError:
            incomplete_tails.append(bead)
            return
        except (ValueError, AssertionError, np.linalg.LinAlgError) as exc:
            raise TrajectorySourceError("ipi_invalid_bead_frame", str(exc), path=path) from exc
        decoded[bead] += 1
        yield BeadFrame(step, tuple(symbols), lattice, xyz)


def _centroid(beads, options):
    reference = beads[0]
    if any(
        bead.symbols != reference.symbols
        or not np.allclose(bead.cell, reference.cell, atol=2e-5, rtol=0)
        for bead in beads[1:]
    ):
        return None, "bead_geometry_mismatch"
    center = np.zeros_like(reference.positions)
    if options.max_link_distance_angstrom is None:
        for bead in beads:
            center += bead.positions / len(beads)
        return center, None
    bound = options.max_link_distance_angstrom
    reduced = reference.cell
    if any(options.pbc):
        reduced, _ = minkowski_reduce(reference.cell, pbc=options.pbc)
        if 2 * bound >= np.linalg.norm(reduced[np.asarray(options.pbc)], axis=1).min():
            return None, "ambiguous_periodic_link_bound"
    # ASE's general minimum-image calculation considers a set of lattice translations per link.
    atom_batch = 8192 // len(beads)
    for start in range(0, len(center), atom_batch):
        section = slice(start, start + atom_batch)
        positions = np.asarray([bead.positions[section] for bead in beads])
        raw_links = np.roll(positions, -1, axis=0) - positions
        links, distances = _images(raw_links.reshape(-1, 3), reduced, options.pbc)
        if np.any(distances > bound):
            return None, "ring_link_exceeds_bound"
        links = links.reshape(raw_links.shape)
        if not np.allclose(links.sum(axis=0), 0, atol=1e-6, rtol=0):
            return None, "periodic_ring_does_not_close"
        center[section] = positions[0] + np.cumsum(links[:-1], axis=0).sum(axis=0) / len(beads)
    return center, None


def centroid_trajectory(paths, options, destination):
    receipts = [_receipt(path) for path in paths]
    observed, rejected, incomplete_tails = [], Counter(), []
    atoms_written = 0
    lower, upper = options.sql_args()
    anchor, stride = options.first_saved_step, options.save_stride
    decoded = [0] * len(paths)
    next_step = anchor + max(0, (lower - anchor + stride - 1) // stride) * stride
    with ExitStack() as stack:
        streams = [
            _frames(
                stack.enter_context(path.open()), path, bead, len(paths), incomplete_tails,
                (lower, upper), (anchor, stride), decoded,
            )
            for bead, path in enumerate(paths)
        ]
        heads = [next(stream, None) for stream in streams]
        frames, missing = [], []
        symbols = None
        while any(head is not None for head in heads):
            step = min(head.step for head in heads if head is not None)
            present = [i for i, head in enumerate(heads) if head is not None and head.step == step]
            if step > next_step:
                rejected["all_beads_missing"] += (step - next_step) // stride
            next_step = step + stride
            if len(present) == len(paths):
                centroid, reason = _centroid(heads, options)
                if symbols is not None and heads[0].symbols != symbols:
                    reason = "trajectory_atom_order_changed"
                if reason is None:
                    symbols = heads[0].symbols
                    atoms_written += len(symbols)
                    if atoms_written > _MAX_FRAME_ATOMS or len(observed) >= options.max_frames:
                        raise ValueError("centroid geometry budget exceeded; narrow the requested step window")
                    time = options.first_time_fs + (step - anchor) * options.timestep_fs
                    if not math.isfinite(time) or (observed and time <= observed[-1]["time_fs"]):
                        raise ValueError("i-PI timestep does not give finite, distinct frame times")
                    if not np.isfinite(centroid).all():
                        raise ValueError("nonfinite i-PI centroid")
                    if destination is not None:
                        frames.append(
                            Atoms(symbols, positions=centroid, cell=heads[0].cell, pbc=options.pbc,
                                  info=dict(aimd_step=step, aimd_time_fs=time))
                        )
                    observed.append(dict(step=step, time_fs=time))
                else:
                    rejected[reason] += 1
            else:
                rejected["missing_beads"] += 1
                if len(missing) < 32:
                    missing.append(dict(step=step, bead_indices=sorted(set(range(len(paths))) - set(present))))
            for bead in present:
                heads[bead] = next(streams[bead], None)
        if options.last_step is not None and next_step <= upper:
            rejected["all_beads_missing"] += (upper - next_step) // stride + 1
    if any(_fingerprint(path) != receipt[1] for path, receipt in zip(paths, receipts, strict=True)):
        raise ValueError("i-PI source changed during centroid read; retry after outputs settle")
    result = dict(
        schema_version="chem.compute.md.aimd-ipi-centroid.v1",
        bead_count=len(paths),
        frame_count=len(observed),
        first=observed[0] if observed else None,
        last=observed[-1] if observed else None,
        rejected_steps=dict(rejected),
        missing_examples=missing,
        truncated_bead_tails=incomplete_tails,
        decoded_bead_frames=decoded,
        centroid_basis="minimum_image_closed_ring" if options.max_link_distance_angstrom is not None else "caller_declared_unwrapped_beads",
        source_artifacts=[item[0] for item in receipts],
        units={"positions": "angstrom", "cell": "angstrom", "time": "fs"},
        atom_identity_basis="zero_based_file_order_and_element_sequence",
        same_element_permutations_verifiable=False,
        scientific_qualification="not_evaluated",
    )
    if not observed:
        return result | {"status": "blocked", "blockers": ["no_complete_ipi_ring_polymer"]}
    result["status"] = "partial" if rejected or incomplete_tails else "ok"
    if destination is not None:
        manifest = result | dict(observations=observed, options=options.model_dump(mode="json"), file_sha256={})
        result["manifest_path"] = _write_new_bundle(
            destination, [("centroids.extxyz", frames)], manifest, max_bytes=options.max_export_bytes
        )
        result["file_sha256"] = manifest["file_sha256"]
    return result
