"""Bounded reads of native VASP spectral tables."""

import hashlib
import math
import re
import struct
from contextlib import contextmanager

from chem_compute_vasp.electronic_field import open_grid

MAX_LINE_BYTES = 65536
MAX_DOS_POINTS = 100000
MAX_SELECTED_POINTS = 200000


@contextmanager
def spectral_lines(path, *, keep_blank_prefix=0):
    with open_grid(path) as stream:
        def iter_lines():
            line_number = 0
            while line := stream.readline(MAX_LINE_BYTES + 1):
                line_number += 1
                if len(line) > MAX_LINE_BYTES:
                    raise ValueError("spectral_line_byte_limit")
                if line.lstrip().startswith(b"k-point "):
                    line = re.sub(rb"(?<=\d)-", b" -", line)
                fields = line.decode("utf-8", "surrogateescape").split()
                if fields or line_number <= keep_blank_prefix:
                    yield fields

        yield iter_lines()


def numbers(fields):
    values = [float(field.replace("D", "E").replace("d", "e")) for field in fields]
    if not all(map(math.isfinite, values)):
        raise ValueError("spectral_nonfinite")
    return values


def selected_ions(options, structure, count):
    if "atoms" in options and "element" in options:
        raise ValueError("doscar_select_atoms_or_element")
    if "element" in options and structure is None:
        raise ValueError("doscar_element_requires_structure")
    if structure is not None and len(structure) != count:
        raise ValueError("doscar_structure_atom_count_mismatch")
    if "element" in options:
        ids = [
            i for i, site in enumerate(structure, 1)
            if site.specie.symbol == options["element"]
        ]
    else:
        ids = options.get("atoms", list(range(1, count + 1)))
    if not ids or len(set(ids)) != len(ids) or not all(1 <= i <= count for i in ids):
        raise ValueError("doscar_atom_selection_invalid")
    return set(ids)


def doscar_table(path, options, structure=None):
    """Read total DOS or sum selected ion and orbital columns on the native grid."""
    if path.name.removesuffix(".gz") != "DOSCAR":
        raise ValueError("DOSCAR_required")
    with spectral_lines(path, keep_blank_prefix=5) as lines:
        try:
            return _doscar_table(lines, options, structure)
        except StopIteration as exc:
            raise ValueError("doscar_truncated") from exc


def _doscar_table(lines, options, structure):
    import numpy as np

    first = next(lines)
    if not first or not first[0].lstrip("+-").isdigit():
        raise ValueError("doscar_atom_count_invalid")
    atoms = int(first[0])
    if not 1 <= atoms <= 1000000:
        raise ValueError("doscar_invalid_atom_count")
    for _ in range(4):
        next(lines)
    header = next(lines)
    nedos = int(header[2])
    fermi = numbers(header[:4])[3]
    if not 2 <= nedos <= MAX_DOS_POINTS:
        raise ValueError("doscar_invalid_grid_size")
    total = [numbers(next(lines)) for _ in range(nedos)]
    width = len(total[0])
    if width not in (3, 5) or any(len(row) != width for row in total):
        raise ValueError("doscar_invalid_total_table")
    total = np.asarray(total)
    axis = total[:, 0]
    if not (np.diff(axis) > 0).all():
        raise ValueError("doscar_energy_grid_invalid")
    projection = options.get("projection")
    channels = {"scalar": total[:, 1]} if width == 3 else {"up": total[:, 1], "down": total[:, 2]}
    chosen = []
    mode = None
    if projection is not None:
        if atoms < 1:
            raise ValueError("doscar_projection_empty_spheres_unsupported")
        selected = selected_ions(projection, structure, atoms)
        chosen = sorted(selected)
        mode = projection["spin_mode"]
        basis = projection["orbital_columns"]
        if (mode == "collinear") != (width == 5):
            raise ValueError("doscar_spin_mode_conflict")
        orbitals = projection["orbitals"]
        if len(set(basis)) != len(basis) or set(orbitals).difference(basis):
            raise ValueError("doscar_orbital_labels_missing_or_ambiguous")
        labels = {
            "scalar": ["scalar"], "collinear": ["up", "down"],
            "noncollinear": ["charge", "mx", "my", "mz"],
        }[mode]
        sums = np.zeros((nedos, len(labels)))
        offsets = [1 + len(labels) * basis.index(orbital) for orbital in orbitals]
        for ion in range(1, atoms + 1):
            block = next(lines)
            if int(block[2]) != nedos or abs(numbers(block[:4])[3] - fermi) > 1e-6:
                raise ValueError("doscar_projection_reference_mismatch")
            keep_ion = ion in selected
            for i in range(nedos):
                fields = next(lines)
                if len(fields) != 1 + len(labels) * len(basis):
                    raise ValueError("doscar_projection_column_mismatch")
                # Check all grids and numeric values, retaining only requested ions.
                row = numbers(fields)
                if abs(row[0] - axis[i]) > 1e-6:
                    raise ValueError("doscar_projection_energy_grid_mismatch")
                if keep_ion:
                    for start in offsets:
                        sums[i] += row[start : start + len(labels)]
        channels = {label: sums[:, i] for i, label in enumerate(labels)}
    # Consume the rest in the total-DOS case to validate a gzip trailer.
    for _ in lines:
        if projection is not None:
            raise ValueError("doscar_unexpected_extra_table")
    if "up" in channels:
        channels["sum"] = channels["up"] + channels["down"]
    return {
        "fermi_ev": fermi,
        "energy_ev": (axis - fermi).tolist(),
        "density_states_per_ev": {name: values.tolist() for name, values in channels.items()},
        "atoms_1based": chosen,
        "declared_spin_mode": mode,
        "spin_axes_verified": False,
    }


def selection_indices(options, field, size):
    values = options.get(field)
    if values is None:
        return None
    if not values or len(set(values)) != len(values) or any(not 1 <= i <= size for i in values):
        raise ValueError(f"procar_invalid_{field}")
    return set(values)


def procar_table(path, options):
    """Keep selected weights while validating the full collinear table."""
    if path.name.removesuffix(".gz") != "PROCAR":
        raise ValueError("PROCAR_required")
    with spectral_lines(path) as lines:
        try:
            return _procar_table(lines, options)
        except (StopIteration, IndexError) as exc:
            raise ValueError("procar_truncated") from exc


def _procar_table(lines, options):
    header = next(lines)
    counts = next(lines) if header[0] == "PROCAR" else header
    kpoints, bands, ions = procar_dimensions(counts)
    atom, orbital = options["atom"], options["orbital"]
    if not 1 <= atom <= ions:
        raise ValueError("procar_invalid_atom")
    k_selection = selection_indices(options, "kpoints_1based", kpoints)
    band_selection = selection_indices(options, "bands_1based", bands)
    n_k = len(k_selection) if k_selection is not None else kpoints
    n_bands = len(band_selection) if band_selection is not None else bands
    if n_k * n_bands > MAX_SELECTED_POINTS // 2:
        raise ValueError("procar_selection_point_limit")
    selected_k = sorted(k_selection) if k_selection is not None else list(range(1, kpoints + 1))
    selected_bands = sorted(band_selection) if band_selection is not None else list(range(1, bands + 1))
    orbital_header = None
    spins = []
    axes = []
    first_geometry = None
    for spin in range(2):
        table = {"energy_ev": [], "weight": [], "occupation": []}
        geometry = hashlib.sha256()
        for kpoint in range(1, kpoints + 1):
            row = next(lines)
            if row[:3] != ["k-point", str(kpoint), ":"] or row[6:8] != ["weight", "="]:
                raise ValueError("procar_kpoint_sequence_mismatch")
            position = numbers([*row[3:6], row[8]])
            geometry.update(struct.pack("!4d", *(p + 0.0 for p in position)))
            keep_k = k_selection is None or kpoint in k_selection
            if spin == 0 and keep_k:
                axes.append(position)
            columns = {name: [] for name in table}
            for band in range(1, bands + 1):
                row = next(lines)
                if row[:4] != ["band", str(band), "#", "energy"] or row[5:7] != ["#", "occ."]:
                    raise ValueError("procar_incomplete_or_noncollinear")
                energy, occupation = numbers([row[4], row[7]])
                header = next(lines)
                if header[0] != "ion" or header[-1] != "tot":
                    raise ValueError("procar_incomplete_or_noncollinear")
                if orbital_header is None:
                    orbital_header = header
                    if header[1:].count(orbital) != 1:
                        raise ValueError("procar_orbital_unavailable")
                elif header != orbital_header:
                    raise ValueError("procar_orbital_basis_mismatch")
                keep = keep_k and (band_selection is None or band in band_selection)
                weight = procar_weight(lines, ions, atom, header.index(orbital), len(header), keep)
                if keep:
                    columns["energy_ev"].append(energy)
                    columns["occupation"].append(occupation)
                    columns["weight"].append(weight)
            if keep_k:
                for name, values in columns.items():
                    table[name].append(values)
        if spin == 0:
            first_geometry = geometry.digest()
        elif geometry.digest() != first_geometry:
            raise ValueError("procar_spin_kpoint_grid_mismatch")
        spins.append(table)
        counts = next(lines, None)
        if counts is None:
            break
        if counts[0] == "PROCAR":
            counts = next(lines)
        if spin or not counts[0].startswith("#"):
            raise ValueError("procar_incomplete_or_noncollinear")
        if procar_dimensions(counts) != (kpoints, bands, ions):
            raise ValueError("procar_spin_dimension_mismatch")
    names = ["up", "down"] if len(spins) == 2 else ["unpolarized"]
    return {
        "channels": dict(zip(names, spins, strict=True)),
        "kpoints_fractional": [row[:3] for row in axes],
        "k_weights": [row[3] for row in axes],
        "kpoints_1based": selected_k,
        "bands_1based": selected_bands,
    }


def procar_dimensions(fields):
    if fields[:3] != ["#", "of", "k-points:"] or fields[4:7] != ["#", "of", "bands:"] or fields[8:11] != ["#", "of", "ions:"]:
        raise ValueError("procar_dimension_header_invalid")
    counts = tuple(int(fields[index]) for index in (3, 7, 11))
    if min(counts) < 1 or max(counts) > 1000000:
        raise ValueError("procar_dimension_limit")
    return counts


def procar_weight(lines, ions, atom, orbital, width, keep):
    weight = None
    for imin in range(1, ions + 1):
        row = next(lines)
        if row[0] != str(imin) or len(row) != width:
            raise ValueError("procar_ion_sequence_or_column_mismatch")
        values = numbers(row[1:])
        if keep and imin == atom:
            weight = values[orbital - 1]
    row = next(lines)
    if row[0] != "tot" or len(row) != width:
        raise ValueError("procar_missing_total")
    numbers(row[1:])
    return weight
