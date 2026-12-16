"""Bounded reduction of VASP volumetric data in x-fastest file order."""

import gzip
import zlib
from contextlib import contextmanager
from itertools import islice, product
from math import prod

from chem_compute_core.project_field import (
    MAX_HEADER_BYTES,
    MAX_STRUCTURE_ATOMS,
    bounded_line,
    checked_dimensions,
    read_scalar_block,
)

BLOCK_POINTS = 65536
MAX_EXPANDED_BYTES = 512_000_000


class BoundedGridStream:
    def __init__(self, stream):
        self.stream = stream
        self.expanded_bytes = 0

    def readline(self, size=-1):
        line = self.stream.readline(size)
        self.expanded_bytes += len(line)
        if self.expanded_bytes > MAX_EXPANDED_BYTES:
            raise ValueError("expanded_grid_byte_limit")
        return line


@contextmanager
def open_grid(path):
    if path.suffix.lower() == ".gz":
        try:
            with gzip.open(path, "rb") as stream:
                yield BoundedGridStream(stream)
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise ValueError("compressed_grid_corrupt_or_truncated") from exc
    else:
        with path.open("rb") as stream:
            yield stream


def read_grid_header(stream):
    import numpy as np
    from pymatgen.io.vasp.inputs import Poscar

    header = bytearray()
    while line := bounded_line(stream):
        if not line.strip() and header:
            break
        header.extend(line)
        if len(header) > MAX_HEADER_BYTES:
            raise ValueError("field_structure_header_byte_limit_exceeded")
    else:
        raise ValueError("field_structure_header_truncated")
    poscar = Poscar.from_str(header.decode(), read_velocities=False)
    structure = poscar.structure
    if (
        not poscar.true_names
        or not 0 < len(structure) <= MAX_STRUCTURE_ATOMS
        or not (
            np.isfinite(structure.volume)
            and structure.volume > 0
            and np.isfinite(structure.frac_coords).all()
        )
    ):
        raise ValueError("field_structure_invalid")
    while line := bounded_line(stream):
        if line.strip():
            return structure, tuple(checked_dimensions(list(map(int, line.split()))))
    raise ValueError("field_grid_missing")


def grid_blocks(stream, shape):
    import numpy as np

    pending = []
    count = prod(shape)
    for offset in range(0, count, BLOCK_POINTS):
        length = min(count - offset, BLOCK_POINTS)
        while len(pending) < length:
            line = bounded_line(stream)
            if not line:
                raise ValueError("field_grid_truncated")
            pending.extend(line.replace(b"D", b"E").replace(b"d", b"e").split())
        if length == count - offset and len(pending) > length:
            raise ValueError("field_grid_extra_values")
        values = np.asarray(pending[:length], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite_grid")
        yield values
        del pending[:length]


def remaining_components(stream, shape):
    count = 1
    while line := bounded_line(stream):
        if not line.strip():
            continue
        fields = line.split()
        if fields[:2] == [b"augmentation", b"occupancies"]:
            occupancies = int(fields[-1])
            if occupancies < 0:
                raise ValueError("invalid_augmentation_count")
            if occupancies:
                read_scalar_block(stream, [occupancies, 1, 1])
            continue
        if tuple(map(int, fields)) != shape or count >= 4:
            raise ValueError("field_component_grid_shape_or_count_mismatch")
        for _ in grid_blocks(stream, shape):
            pass
        count += 1
    if count not in (1, 2, 4):
        raise ValueError("field_component_grid_shape_or_count_mismatch")
    return count


def site_stencil(fractional, shape):
    """Periodic trilinear stencil as sorted file offsets and their weights."""
    import numpy as np

    coordinates = (np.asarray(fractional, dtype=float) % 1.0) * shape
    base = np.floor(coordinates).astype(int)
    fraction = coordinates - base
    corners = np.asarray(list(product((0, 1), repeat=3)))
    x, y, z = np.moveaxis((base[:, None] + corners) % shape, -1, 0)
    offsets = (x + shape[0] * (y + shape[1] * z)).ravel()
    weights = np.where(corners, fraction[:, None], 1 - fraction[:, None]).prod(axis=-1).ravel()
    order = np.argsort(offsets)
    return offsets[order], weights[order], np.repeat(np.arange(len(base)), 8)[order]


def reduce_grid(streams, shape, fractional=(), *, elf=False, difference=False, planar=True):
    import numpy as np

    nx, ny, nz = shape
    plane_size = nx * ny
    if planar and nz > 100000:
        raise ValueError("plane_count_limit")
    profile = np.zeros(nz) if planar else None
    offsets, weights, sites = site_stencil(fractional, shape) if len(fractional) else ((), (), ())
    sampled = np.zeros(len(fractional))
    totals = np.zeros(len(streams))
    positive = negative = difference_total = 0.0
    for i, blocks in enumerate(
        zip(*(grid_blocks(stream, shape) for stream in streams), strict=True)
    ):
        for j, block in enumerate(blocks):
            totals[j] += block.sum(dtype=float)
        values = blocks[0]
        if difference:
            if len(blocks) > 1:
                values = values.copy()
            for fragment in islice(blocks, 1, None):
                values -= fragment
            difference_total += values.sum(dtype=float)
            positive += np.maximum(values, 0).sum(dtype=float)
            negative += np.minimum(values, 0).sum(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite_grid")
        if elf and (values.min() < -1e-6 or values.max() > 1 + 1e-6):
            raise ValueError("elf_outside_unit_interval")
        start = i * BLOCK_POINTS
        if profile is not None:
            plane = np.arange(start, start + len(values)) // plane_size
            profile[plane[0] : plane[-1] + 1] += np.bincount(plane - plane[0], weights=values)
        if len(offsets):
            lo, hi = np.searchsorted(offsets, [start, start + len(values)])
            np.add.at(sampled, sites[lo:hi], weights[lo:hi] * values[offsets[lo:hi] - start])
    metadata = {
        "profile": profile / plane_size if profile is not None else None,
        "sites": sampled,
        "component_counts": [remaining_components(stream, shape) for stream in streams],
        "input_means": (totals / prod(shape)).tolist(),
    }
    if difference:
        metadata.update(
            accumulation=float(positive / prod(shape)), depletion=float(negative / prod(shape)),
            difference_integral=float(difference_total / prod(shape)),
        )
    return metadata
