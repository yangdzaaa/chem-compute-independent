"""Standalone Python 3.6-compatible remote checkpoint integrity probe (no content export)."""

import hashlib
import json
import math
import os
import struct
import sys
from collections.abc import Iterator
from typing import Any


def scaled_lattice(scale_line: str, rows: "list[str]") -> "tuple[list[list[float]], float]":
    """POSCAR scaling shared with the standalone probe. Negative scale gives volume."""
    scale = [float(v) for v in scale_line.split()]
    matrix = [[float(v) for v in row.split()[:3]] for row in rows]
    if (
        len(scale) not in (1, 3)
        or not all(math.isfinite(v) and v != 0 for v in scale)
        or (len(scale) == 3 and min(scale) < 0)
        or len(matrix) != 3
        or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in matrix)
    ):
        raise ValueError("poscar_lattice_invalid")
    a, b, c = matrix
    volume = abs(
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("poscar_lattice_invalid")
    if scale[0] < 0:
        target = -scale[0]
        scale = [(target / volume) ** (1.0 / 3)] * 3
        volume = target
    else:
        if len(scale) == 1:
            scale *= 3
        volume *= scale[0] * scale[1] * scale[2]
    # Three factors multiply Cartesian components, not the three lattice vectors.
    cell = [[v * scale[i] for i, v in enumerate(row)] for row in matrix]
    if (
        not math.isfinite(volume) or volume <= 0 or min(scale) <= 0
        or any(not all(map(math.isfinite, row)) for row in cell)
    ):
        raise ValueError("poscar_lattice_invalid")
    return cell, volume


def consume_charge_grids(
    text: "Iterator[str]", grid: "list[str]", atoms: int, *, spinor: bool = False,
) -> "tuple[int, int]":
    """Consume finite FFT blocks and their native per-ion records exactly once."""
    expected = int(grid[0]) * int(grid[1]) * int(grid[2])

    def consume_numbers(number: int) -> None:
        consumed = 0
        while consumed < number:
            tokens = next(text).split()
            if not all(math.isfinite(float(token)) for token in tokens):
                raise ValueError("chgcar_density_nonfinite")
            consumed += len(tokens)
        if consumed != number:
            raise ValueError("chgcar_grid_invalid_length")

    grids, augmentation, extra = 1, 0, 0
    augmented: set[int] = set()
    imaginary: set[int] = set()
    try:
        consume_numbers(expected)
        for line in text:
            tokens = line.split()
            if not tokens:
                continue
            if (spinor and tokens[:4] == ["augmentation", "occupancies", "(imaginary", "part)"]
                    and len(tokens) == 6):
                atom, number = int(tokens[4]), int(tokens[5])
                if atom not in augmented or atom in imaginary or number < 0 or extra:
                    raise ValueError("chgcar_imaginary_augmentation_invalid")
                consume_numbers(number)
                imaginary.add(atom)
            elif tokens[:2] == ["augmentation", "occupancies"] and len(tokens) == 4:
                atom, number = int(tokens[2]), int(tokens[3])
                if not 1 <= atom <= atoms or number < 0 or extra:
                    raise ValueError("chgcar_augmentation_invalid")
                consume_numbers(number)
                if atom in augmented:
                    raise ValueError("chgcar_augmentation_duplicate")
                augmented.add(atom)
                augmentation += 1
            elif tokens == grid:
                if extra not in (0, atoms):
                    raise ValueError("chgcar_intergrid_record_invalid")
                if augmented and len(augmented) != atoms:
                    raise ValueError("chgcar_augmentation_incomplete")
                augmented.clear()
                imaginary.clear()
                extra = 0
                consume_numbers(expected)
                grids += 1
            elif all("." in token and math.isfinite(float(token)) for token in tokens):
                # VASP 6 can write one value per ion before the spin grid.
                # As in pymatgen's VolumetricData.parse_file, this is not FFT data.
                if imaginary:
                    # A spinor file can include a single numeric metadata
                    # record before each magnetization grid.
                    if extra:
                        raise ValueError("chgcar_intergrid_record_invalid")
                    extra = atoms
                else:
                    extra += len(tokens)
                if extra > atoms:
                    raise ValueError("chgcar_intergrid_record_invalid")
            else:
                raise ValueError("chgcar_unrecognized_trailing_content")
    except StopIteration as exc:
        raise ValueError("chgcar_grid_or_augmentation_truncated") from exc
    if extra:
        raise ValueError("chgcar_unrecognized_trailing_content")
    if augmentation and (augmentation != grids * atoms or len(augmented) != atoms):
        raise ValueError("chgcar_augmentation_incomplete")
    return grids, augmentation


def inspect_file(path: str, name: str) -> "dict[str, Any]":
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError("checkpoint_missing_or_symlink:" + name)
    before = os.stat(path)
    if before.st_size == 0:
        raise ValueError("checkpoint_empty")
    result: dict[str, Any] = {"bytes": before.st_size}
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        if name == "WAVECAR":
            if before.st_size < 24:
                raise ValueError("wavecar_truncated")
            record, spin, tag = struct.unpack("<3d", stream.read(24))
            if (
                any(not math.isfinite(v) or int(v) != v for v in (record, spin, tag))
                or record < 104
                or spin not in (1, 2)
                or tag not in (45200, 45210)
            ):
                raise ValueError("wavecar_header_unsupported")
            record, spin = int(record), int(spin)
            if before.st_size < 4 * record:
                raise ValueError("wavecar_truncated")
            stream.seek(record)
            values = struct.unpack("<12d", stream.read(96))
            nk, nb, cutoff = values[:3]
            if (
                not all(math.isfinite(v) for v in values)
                or nk < 1
                or nb < 1
                or int(nk) != nk
                or int(nb) != nb
                or cutoff <= 0
            ):
                raise ValueError("wavecar_dimensions_invalid")
            if before.st_size < record * (2 + spin * int(nk) * (int(nb) + 1)):
                raise ValueError("wavecar_truncated")
            result.update(
                nkpts=int(nk), nbands=int(nb), encut_ev=cutoff, ispin=spin, cell=list(values[3:])
            )
            stream.seek(0)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        else:
            # Validate and hash the same bytes in one pass through every density grid.
            def records() -> "Iterator[str]":
                for line in stream:
                    digest.update(line)
                    yield line.decode("utf-8", errors="replace")

            text = records()
            next(text)
            cell, _ = scaled_lattice(next(text), [next(text) for _ in range(3)])
            count_tokens = next(text).split()
            symbols: list[str] = []
            if not all(v.isdigit() for v in count_tokens):
                symbols = count_tokens
                count_tokens = next(text).split()
            counts = [int(v) for v in count_tokens]
            if not counts or min(counts) < 1 or (symbols and len(symbols) != len(counts)):
                raise ValueError("chgcar_header_invalid")
            mode = next(text).strip().lower()
            if mode.startswith("s"):
                mode = next(text).strip().lower()
            if not mode.startswith(("d", "c", "k")):
                raise ValueError("chgcar_coordinates_invalid")
            for _ in range(sum(counts)):
                coords = next(text).split()[:3]
                if len(coords) != 3 or not all(math.isfinite(float(v)) for v in coords):
                    raise ValueError("chgcar_coordinates_nonfinite")
            grid = next(line.split() for line in text if line.strip())
            if len(grid) != 3 or not all(v.isdigit() and int(v) > 0 for v in grid):
                raise ValueError("chgcar_grid_invalid")
            grids, augmentation = consume_charge_grids(text, grid, sum(counts))
            result.update(
                atom_counts=counts,
                symbols=symbols,
                cell=[v for row in cell for v in row],
                grid=[int(v) for v in grid],
                density_grids=grids,
                augmentation_blocks=augmentation,
            )
    after = os.stat(path)
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise ValueError("checkpoint_changed_during_inspection")
    result["sha256"] = digest.hexdigest()
    return result


def inspect_directory(directory: str, names: "list[str]") -> "dict[str, dict[str, Any]]":
    result = {name: inspect_file(os.path.join(directory, name), name) for name in names}
    if "WAVECAR" not in result:
        return result
    # Effective dimensions are authoritative, including automatic NBANDS padding.
    import re

    log = os.path.join(directory, "OUTCAR")
    if os.path.islink(log) or not os.path.isfile(log):
        raise ValueError("wavecar_outcar_missing_or_symlink")
    before = os.stat(log)
    headers = 0
    dimension = re.compile(r"\b(NKPTS|NBANDS)\s*=\s*(\d+)")
    dimensions: dict[str, int] = {}
    with open(log, errors="replace") as stream:
        for line in stream:
            if "vasp." in line and line.lstrip().startswith("vasp."):
                headers += 1
                if headers > 1:
                    raise ValueError("wavecar_outcar_multiple_runs")
            if "NKPTS" in line or "NBANDS" in line:
                for key, count in dimension.findall(line):
                    dimensions[key.lower()] = int(count)
    after = os.stat(log)
    if os.path.islink(log) or any(
        getattr(before, key) != getattr(after, key)
        for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    ):
        raise ValueError("wavecar_outcar_changed")
    if any(
        result["WAVECAR"][key] != dimensions.get(key) for key in ("nkpts", "nbands")
    ):
        raise ValueError("wavecar_outcar_dimensions_mismatch")
    return result


if __name__ == "__main__":
    diagnostic = sys.argv[1] == "--diagnostics"
    args = sys.argv[2:] if diagnostic else sys.argv[1:]
    try:
        data = inspect_directory(args[0], args[1:])
    except (ValueError, struct.error, OverflowError, StopIteration) as exc:
        # Never send tokens, coordinates or binary headers back in a traceback.
        import re

        reason = str(exc)
        if not re.fullmatch(r"(?:wavecar|chgcar|checkpoint|poscar)_[a-z_]+", reason):
            reason = "checkpoint_invalid_or_truncated"
        if not diagnostic:
            sys.exit(reason)
        data = {name: {"failure": reason} for name in args[1:]}
    print(json.dumps(data))
