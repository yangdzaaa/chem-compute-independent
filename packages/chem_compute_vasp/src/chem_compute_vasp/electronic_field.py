"""Bounded reduction of VASP volumetric data in x-fastest file order."""

import gzip
import hashlib
import zlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import chain, islice, product
from math import isfinite, prod
from pathlib import Path
from typing import Any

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
    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.expanded_bytes = 0

    def readline(self, size: int = -1) -> bytes:
        line: bytes = self.stream.readline(size)
        self.expanded_bytes += len(line)
        if self.expanded_bytes > MAX_EXPANDED_BYTES:
            raise ValueError("expanded_grid_byte_limit")
        return line


@contextmanager
def open_grid(path: Path) -> Iterator[Any]:
    if path.suffix.lower() == ".gz":
        try:
            with gzip.open(path, "rb") as stream:
                yield BoundedGridStream(stream)
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise ValueError("compressed_grid_corrupt_or_truncated") from exc
    else:
        with path.open("rb") as stream:
            yield stream


class _GridDigest:
    def __init__(self, source: Any) -> None:
        self.stream = source
        self.digest = hashlib.sha256()

    def readline(self, size: int = -1) -> bytes:
        raw: bytes = self.stream.readline(size)
        self.digest.update(raw)
        return raw


@contextmanager
def observed_grid(path: Path, identity: dict[str, Any]) -> Iterator[Any]:
    """Bind a complete native grid reduction to the bytes it consumed."""
    from chem_compute_vasp.electronic_descriptors import file_stamp, incremental_digest, unchanged

    stamp = file_stamp(path)
    with open_grid(path) as stream:
        reader = _GridDigest(stream)
        yield reader
        if reader.readline(1):
            raise ValueError("grid_source_partially_read")
    unchanged([(path, stamp)])
    payload = reader.digest.hexdigest()
    identity.update(
        payload_sha256=payload, source_bytes=stamp[2],
        source_sha256=incremental_digest(path, stamp) if path.suffix.lower() == ".gz" else payload,
    )


def plane_geometry(structure: Any, axis: int) -> dict[str, Any]:
    """Normal increases with the selected fractional coordinate, also for skew cells."""
    import numpy as np

    lattice = structure.lattice.matrix
    first, second = [i for i in range(3) if i != axis]
    normal = np.cross(lattice[first], lattice[second])
    area = float(np.linalg.norm(normal))
    normal /= area
    if normal @ lattice[axis] < 0:
        normal = -normal
    return {
        "axis": "abc"[axis], "lattice_angstrom": lattice.tolist(), "plane_area_angstrom2": area,
        "normal_cartesian": normal.tolist(), "period_normal_angstrom": float(normal @ lattice[axis]),
    }


def _grid_poscar(stream: Any, *, require_names: bool = True) -> tuple[Any, tuple[int, ...]]:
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
        (require_names and not poscar.true_names)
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
            return poscar, tuple(checked_dimensions(list(map(int, line.split()))))
    raise ValueError("field_grid_missing")


def read_grid_header(stream: Any) -> tuple[Any, tuple[int, ...]]:
    poscar, shape = _grid_poscar(stream)
    return poscar.structure, shape


def bader_reference_alignment(primary: Path, reference: Path) -> dict[str, Any]:
    """Compare native grid headers, not the valence and all-electron populations."""
    # The native program also handles other formats, notably Gaussian cube.
    # Check the scale and lattice signature before using any POSCAR parser.
    for path in (primary, reference):
        with open_grid(path) as stream:
            bounded_line(stream)
            scale = bounded_line(stream).split()
            axes = [bounded_line(stream).split() for _ in range(3)]
        try:
            if len(scale) not in (1, 3) or any(len(axis) != 3 for axis in axes):
                raise ValueError
            for value in chain(scale, *axes):
                float(value)
        except ValueError:
            return {"scope": "not_checked", "reason": "non_vasp_grid_header"}

    import numpy as np
    from pymatgen.util.coord import coord_list_mapping_pbc

    with open_grid(primary) as stream:
        main, mesh = _grid_poscar(stream, require_names=False)
    with open_grid(reference) as stream:
        ref, ref_mesh = _grid_poscar(stream, require_names=False)
    if mesh != ref_mesh:
        raise ValueError("bader_reference_grid_mismatch")
    system, other = main.structure, ref.structure
    if not np.allclose(system.lattice.matrix, other.lattice.matrix, rtol=0, atol=1e-6):
        raise ValueError("bader_reference_lattice_mismatch")
    if len(system) != len(other):
        raise ValueError("bader_reference_atom_count_mismatch")
    # The reference provides a scalar field, not the row order of ACF.dat.
    # Permit periodic images and permutations; never register a shifted grid.
    tolerance = 1e-5
    first, second = system.frac_coords, other.frac_coords
    lattice = system.lattice

    def aligned(coords: Any) -> bool:
        delta = first - coords
        distances = np.linalg.norm((delta - np.rint(delta)) @ lattice.matrix, axis=1)
        return bool(np.all(distances <= tolerance))

    order = np.arange(len(system))
    if not aligned(second):
        try:
            bound = tolerance * np.linalg.norm(lattice.inv_matrix, axis=0)
            order = np.asarray(coord_list_mapping_pbc(first, second, atol=bound))
        except (ValueError, IndexError, TypeError) as exc:
            raise ValueError("bader_reference_positions_mismatch") from exc
        if len(np.unique(order)) != len(system) or not aligned(second[order]):
            raise ValueError("bader_reference_positions_mismatch")
    known = bool(main.true_names and ref.true_names)
    if known and any(system[i].specie.symbol != other[j].specie.symbol for i, j in enumerate(order)):
        raise ValueError("bader_reference_elements_mismatch")
    return {
        "scope": "grid_headers_only", "grid_shape": list(mesh), "atom_count": len(system),
        "site_order": "same" if np.array_equal(order, np.arange(len(system))) else "permuted",
        "elements_verified": known, "position_tolerance_angstrom": tolerance,
        "all_electron_content_verified": False,
    }


def grid_blocks(stream: Any, shape: Sequence[int]) -> Iterator[Any]:
    import numpy as np

    pending: list[bytes] = []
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


def component_headers(stream: Any, shape: Sequence[int]) -> Iterator[int]:
    count = 0
    imaginary_part = False
    pending_metadata = False
    saw_spinor_metadata = False
    while line := bounded_line(stream):
        if not line.strip():
            continue
        fields = line.split()
        if fields[:2] == [b"augmentation", b"occupancies"] and not pending_metadata:
            imaginary = fields[2:4] == [b"(imaginary", b"part)"]
            if len(fields) != (6 if imaginary else 4):
                raise ValueError("invalid_augmentation_count")
            try:
                ion, occupancies = map(int, fields[-2:])
            except ValueError as exc:
                raise ValueError("invalid_augmentation_count") from exc
            if ion < 1 or occupancies < 0:
                raise ValueError("invalid_augmentation_count")
            if occupancies:
                read_scalar_block(stream, [occupancies, 1, 1])
            imaginary_part |= imaginary
            continue
        if imaginary_part and not pending_metadata and any(b"." in value for value in fields):
            # Native noncollinear CHGCAR can place a numeric trailer between
            # the imaginary PAW occupancies and the following mesh.
            try:
                values = [float(value.lower().replace(b"d", b"e")) for value in fields]
            except ValueError as exc:
                raise ValueError("invalid_spinor_grid_metadata") from exc
            if not all(map(isfinite, values)):
                raise ValueError("invalid_spinor_grid_metadata")
            pending_metadata = saw_spinor_metadata = True
            continue
        try:
            dimensions = tuple(map(int, fields))
        except ValueError as exc:
            raise ValueError("field_component_grid_shape_or_count_mismatch") from exc
        if dimensions != shape or count >= 3:
            raise ValueError("field_component_grid_shape_or_count_mismatch")
        count += 1
        imaginary_part = pending_metadata = False
        yield count
    if pending_metadata or (saw_spinor_metadata and count != 3):
        raise ValueError("incomplete_spinor_grid_metadata")


def remaining_components(stream: Any, shape: Sequence[int]) -> int:
    count = 1
    for _ in component_headers(stream, shape):
        for _ in grid_blocks(stream, shape):
            pass
        count += 1
    if count == 3:
        raise ValueError("field_component_grid_shape_or_count_mismatch")
    return count


def grid_sections(
    stream: Any, shape: Sequence[int], axis: int, index: int | None, requested: Sequence[str], *, field: str,
) -> tuple[dict[str, Any], int]:
    """Reduce only the requested components in one validated voxel pass."""
    import numpy as np

    depth = shape[axis]
    if depth > 100000:
        raise ValueError("plane_count_limit")
    other_axes = [i for i in range(3) if i != axis]
    plane_shape = tuple(shape[i] for i in other_axes)
    plane_size = prod(plane_shape)
    if index is not None and (not 0 <= index < depth or plane_size > 65536):
        raise ValueError("field_slice_index_or_size_invalid")
    component_map = (
        {"total": 0, "diff": 1, "diff_x": 1, "diff_y": 2, "diff_z": 3}
        if field == "charge" else {"total": 0, "spin_up": 0, "spin_down": 1}
    )
    if not requested or len(set(requested)) != len(requested) or set(requested) - component_map.keys():
        raise ValueError("component_unavailable")
    selected = {component_map[name] for name in requested}
    profiles = {component: np.zeros(depth) for component in selected}
    slices = {component: np.empty(plane_size) for component in selected} if index is not None else {}
    strides = (1, shape[0], shape[0] * shape[1])
    count = 0
    for component in chain((0,), component_headers(stream, shape)):
        count = component + 1
        for block_index, values in enumerate(grid_blocks(stream, shape)):
            if field == "elf" and (values.min() < -1e-6 or values.max() > 1 + 1e-6):
                raise ValueError("elf_outside_unit_interval")
            if component not in selected:
                continue
            offset = block_index * BLOCK_POINTS
            points = np.arange(offset, offset + len(values))
            planes = points // strides[axis] % depth
            profiles[component] += np.bincount(planes, weights=values, minlength=depth)
            if index is not None:
                keep = planes == index
                first, second = other_axes
                grid = points[keep]
                flat = grid // strides[first] % shape[first] + shape[first] * (
                    grid // strides[second] % shape[second]
                )
                slices[component][flat] = values[keep]
    if count not in (1, 2, 4):
        raise ValueError("field_component_grid_shape_or_count_mismatch")
    if field != "charge" and count > 2:
        raise ValueError("unsupported_vector_field")
    results = {}
    for name in requested:
        component = component_map[name]
        if (
            (name in {"spin_up", "spin_down", "diff"} and count != 2)
            or (name.startswith("diff_") and count != 4)
        ):
            continue
        results[name] = {
            "profile": (profiles[component] / plane_size).tolist(),
            "plane": slices[component].reshape(plane_shape, order="F").tolist() if index is not None else None,
        }
    return results, count


def site_stencil(fractional: Any, shape: Sequence[int]) -> tuple[Any, Any, Any]:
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


def reduce_grid(
    streams: Sequence[Any], shape: Sequence[int], fractional: Any = (), *,
    elf: bool = False, difference: bool = False, planar: bool = True, collinear_spin: bool = False,
    axis: int = 2, difference_sink: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    import numpy as np

    depth = shape[axis]
    stride = prod(shape[:axis])
    plane_size = prod(shape) // depth
    if planar and depth > 100000:
        raise ValueError("plane_count_limit")
    profile = np.zeros(depth) if planar else None
    if len(fractional):
        offsets, weights, sites = site_stencil(fractional, shape)
    sampled = np.zeros(len(fractional))
    totals = np.zeros(len(streams))
    positive = negative = difference_total = 0.0
    if collinear_spin:
        headers = [component_headers(stream, shape) for stream in streams]
        charge_means = []
        for stream, header in zip(streams, headers, strict=True):
            charge_means.append(sum(float(block.sum(dtype=float)) for block in grid_blocks(stream, shape)) / prod(shape))
            if next(header, None) != 1:
                raise ValueError("collinear_spin_density_missing")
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
        if difference_sink is not None:
            difference_sink(values)
        if profile is not None:
            plane = np.arange(start, start + len(values)) // stride
            if axis == 2:
                profile[plane[0] : plane[-1] + 1] += np.bincount(plane - plane[0], weights=values)
            else:
                profile += np.bincount(plane % depth, weights=values, minlength=depth)
        if len(fractional):
            lo, hi = np.searchsorted(offsets, [start, start + len(values)])
            np.add.at(sampled, sites[lo:hi], weights[lo:hi] * values[offsets[lo:hi] - start])
    if collinear_spin:
        if any(next(header, None) is not None for header in headers):
            raise ValueError("collinear_spin_density_required")
        counts = [2] * len(streams)
    else:
        counts = [remaining_components(stream, shape) for stream in streams]
    metadata = {
        "profile": profile / plane_size if profile is not None else None,
        "sites": sampled,
        "component_counts": counts,
        "input_means": (totals / prod(shape)).tolist(),
    }
    if collinear_spin:
        metadata["charge_means_e"] = charge_means
    if difference:
        metadata.update(
            accumulation=float(positive / prod(shape)), depletion=float(negative / prod(shape)),
            difference_integral=float(difference_total / prod(shape)),
        )
    return metadata
