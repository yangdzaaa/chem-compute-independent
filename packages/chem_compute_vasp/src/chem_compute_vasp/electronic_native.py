"""Bounded reads of native VASP spectral tables."""

import hashlib
import math
import re
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any

from chem_compute_vasp.electronic_field import open_grid

MAX_LINE_BYTES = 65536
MAX_DOS_POINTS = 100000
MAX_SELECTED_POINTS = 200000


@contextmanager
def spectral_lines(path, *, keep_blank_prefix=0, contents=None):
    with (open_grid(path) if contents is None else BytesIO(contents)) as stream:
        def iter_lines():
            line_number = 0
            # Also shipped to VASPKIT hosts with Python 3.6.
            while True:
                line = stream.readline(MAX_LINE_BYTES + 1)
                if not line:
                    break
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


def parse_doscar(path):
    """Summarize only the NEDOS total rows. Projected blocks can be orders of magnitude larger."""
    nedos = fermi = width = None
    count = 0
    previous = -math.inf
    try:
        with spectral_lines(path, keep_blank_prefix=6) as lines:
            for _ in range(5):
                next(lines)
            header = next(lines)
            nedos = int(header[2])
            fermi = numbers(header[:4])[3]
            if nedos <= 0:
                raise ValueError
            for _ in range(nedos):
                row = numbers(next(lines))
                if width is None:
                    # The legacy summary also accepts energy,DOS pairs.
                    width = len(row)
                if width not in (2, 3, 5) or len(row) != width or row[0] <= previous:
                    raise ValueError
                previous = row[0]
                count += 1
    except (OSError, IndexError, ValueError, StopIteration):
        complete = False
    else:
        complete = True
    return {
        "path": str(path), "point_count": count, "declared_point_count": nedos,
        "fermi_energy": fermi if complete else None, "energy_unit": "eV",
        "total_dos_complete": complete, "total_dos_columns": width,
    }


def parse_eigenval(path, *, occupancy_cutoff=None, contents=None):
    """Stream k-point blocks. Never infer edges from a prefix or a shifted column."""
    cutoff = 0.5 if occupancy_cutoff is None else occupancy_cutoff
    inclusive = occupancy_cutoff is not None and cutoff > 0
    nelect = nkpts = nbands = width = None
    observed = 0
    extrema = {}
    locations = {}
    try:
        with spectral_lines(path, keep_blank_prefix=6, contents=contents) as lines:
            first = next(lines)
            declared_spin = int(first[3]) if len(first) == 4 and first[3] in ("1", "2") else None
            for _ in range(4):
                next(lines)
            count, nk, nb = next(lines)
            nelect, nkpts, nbands = numbers([count])[0], int(nk), int(nb)
            if nelect < 0 or nkpts < 1 or nbands < 1:
                raise ValueError
            for _ in range(nkpts):
                kx, ky, kz, _weight = numbers(next(lines))
                point = (kx, ky, kz)
                for index in range(1, nbands + 1):
                    row = numbers(next(lines))
                    if width is None:
                        width = len(row)
                    if len(row) != width or width not in (3, 5) or row[0] != index:
                        raise ValueError
                    if declared_spin and width != 1 + 2 * declared_spin:
                        raise ValueError
                    channels = ("up", "down") if width == 5 else ("total",)
                    for j, channel in enumerate(channels, 1):
                        energy, occupancy = row[j], row[len(channels) + j]
                        occupied = occupancy >= cutoff if inclusive else occupancy > cutoff
                        edge = (channel, "vbm" if occupied else "cbm")
                        current = extrema.get(edge)
                        if current is None or (energy > current if occupied else energy < current):
                            extrema[edge] = energy
                            locations[edge] = {}
                        if occupancy_cutoff is not None and energy == extrema[edge]:
                            locations[edge][point] = None
                    observed += 1
            if next(lines, None) is not None:
                raise ValueError
    except (OSError, ValueError, StopIteration):
        complete = False
    else:
        complete = True
    channels = ("up", "down") if width == 5 else ("total",)
    if not math.isfinite(cutoff) or not 0 <= cutoff <= 2 / len(channels):
        raise ValueError("occupancy_cutoff_exceeds_spin_channel_capacity")
    edges = {
        channel: {kind: extrema.get((channel, kind)) for kind in ("vbm", "cbm")}
        for channel in channels if complete
    }
    gaps = {
        channel: values["cbm"] - values["vbm"]
        for channel, values in edges.items()
        if None not in values.values()
    }
    vbm = max((e["vbm"] for e in edges.values() if e["vbm"] is not None), default=None)
    cbm = min((e["cbm"] for e in edges.values() if e["cbm"] is not None), default=None)
    fundamental = cbm - vbm if cbm is not None and vbm is not None else None
    if any(v is not None and not math.isfinite(v) for v in (fundamental, *gaps.values())):
        complete, edges, gaps, vbm, cbm, fundamental = False, {}, {}, None, None, None
    return {
        "path": str(path),
        "electron_count": nelect, "kpoint_count": nkpts, "band_count": nbands,
        "energy_unit": "eV", "vbm": vbm, "cbm": cbm,
        "band_gap": min(gaps.values(), default=None),
        "fundamental_band_gap": fundamental,
        "spin_channels": len(channels) if width in (3, 5) else None,
        "spin_edges": edges, "spin_band_gaps": gaps,
        "occupancy_cutoff": cutoff, "occupancy_comparison": ">=" if inclusive else ">",
        "band_table_complete": complete, "observed_band_rows": observed,
        "band_edge_kpoints": {
            channel: {
                kind + "_fractional": [list(p) for p in locations.get((channel, kind), {})]
                for kind in ("vbm", "cbm")
            }
            for channel in channels
        } if complete and occupancy_cutoff is not None else None,
    }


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


def orbital_label(name: str) -> str:
    """VASP and pymatgen releases use several names for d(x^2-y^2)."""
    return "dx2" if name in {"dx2", "dx2_y2", "dx2-y2", "x2-y2"} else name


def verify_orbital_selection(orbitals):
    labels = {orbital_label(label.lower()).replace("_", "") for label in orbitals}
    if len(labels) != len(orbitals) or (
        len(labels) > 1 and labels.intersection({"tot", "total", "ldos"})
    ) or any(
        shell in labels and any(label != shell and label.startswith(shell) for label in labels)
        for shell in ("p", "d", "f")
    ):
        raise ValueError("doscar_overlapping_orbital_selections")


def doscar_table(
    path: Path, options: dict[str, Any], structure: Any = None, *, plot_projection: str | None = None
) -> dict[str, Any]:
    """Read total DOS or sum selected ion and orbital columns on the native grid."""
    if path.name.removesuffix(".gz") != "DOSCAR":
        raise ValueError("DOSCAR_required")
    with spectral_lines(path, keep_blank_prefix=5) as lines:
        try:
            return _doscar_table(lines, options, structure, plot_projection=plot_projection)
        except StopIteration as exc:
            raise ValueError("doscar_truncated") from exc
        except IndexError as exc:
            raise ValueError("doscar_header_invalid") from exc


def _doscar_table(
    lines: Iterator[list[str]], options: dict[str, Any], structure: Any,
    *, plot_projection: str | None = None,
) -> dict[str, Any]:
    import numpy as np

    first = next(lines)
    if len(first) != 4:
        raise ValueError("doscar_atom_count_invalid")
    count, atoms, projected_dos, _ = map(int, first)
    if not 1 <= atoms <= count <= 1000000 or projected_dos not in (0, 1):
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
    cell = {"scalar": total[:, 1]} if width == 3 else {
        "up": total[:, 1], "down": total[:, 2], "sum": total[:, 1] + total[:, 2],
    }
    cumulative = {"scalar": total[:, 2]} if width == 3 else {
        "up": total[:, 3], "down": total[:, 4], "sum": total[:, 3] + total[:, 4],
    }
    channels = dict(cell)
    if plot_projection is not None:
        if plot_projection not in ("total", "spd") or options.get("projection") is not None:
            raise ValueError("doscar_projection_unsupported")
        if nedos > 10000:
            raise ValueError("vasp_dos_point_limit")
        if plot_projection == "spd" and (not projected_dos or count != atoms):
            raise ValueError("doscar_projection_missing")
    shell_sums = {}
    nspin = 2 if width == 5 else 1
    chosen = []
    mode = None
    selected = set()
    expected_width = None
    if projection is not None:
        if count != atoms:
            raise ValueError("doscar_projection_empty_spheres_unsupported")
        if not projected_dos:
            raise ValueError("doscar_projection_missing")
        selected = selected_ions(projection, structure, atoms)
        chosen = sorted(selected)
        mode = projection["spin_mode"]
        basis = [orbital_label(k) for k in projection["orbital_columns"]]
        if (mode == "collinear") != (width == 5):
            raise ValueError("doscar_spin_mode_conflict")
        orbitals = [orbital_label(k) for k in projection["orbitals"]]
        if len(set(basis)) != len(basis) or set(orbitals).difference(basis):
            raise ValueError("doscar_orbital_labels_missing_or_ambiguous")
        verify_orbital_selection(orbitals)
        labels = {
            "scalar": ["scalar"], "collinear": ["up", "down"],
            "noncollinear": ["charge", "mx", "my", "mz"],
        }[mode]
        sums = np.zeros((nedos, len(labels)))
        offsets = [1 + len(labels) * basis.index(orbital) for orbital in orbitals]
        expected_width = 1 + len(labels) * len(basis)
    # A request for total DOS alone does not depend on any trailing site blocks.
    sections = count if projected_dos and plot_projection != "total" else 0
    for ion in range(1, sections + 1):
        block = next(lines)
        if int(block[2]) != nedos or abs(numbers(block[:4])[3] - fermi) > 1e-6:
            raise ValueError("doscar_projection_reference_mismatch")
        keep_ion = ion in selected
        for i in range(nedos):
            row = numbers(next(lines))
            if expected_width is None:
                expected_width = len(row)
                if plot_projection == "spd":
                    # LORBIT l and lm groups in DOSCAR order. Never interpret
                    # noncollinear charge/magnetization tuples as orbitals.
                    columns, remainder = divmod(expected_width - 1, nspin)
                    layout: dict[int, tuple[int, ...]] = {3: (1, 1, 1), 9: (1, 3, 5)}
                    if nspin == 2:
                        layout.update({4: (1, 1, 1, 1), 16: (1, 3, 5, 7)})
                    if remainder or columns not in layout:
                        raise ValueError("doscar_projection_layout_ambiguous")
                    if nedos * nspin * (1 + len(layout[columns])) > 50000:
                        raise ValueError("vasp_dos_total_point_limit")
                    offset = 1
                    for index, size in enumerate(layout[columns]):
                        end = offset + nspin * size
                        shell_sums["spdf"[index]] = (slice(offset, end), np.zeros((nedos, nspin)))
                        offset = end
            if len(row) != expected_width or len(row) < 2:
                raise ValueError("doscar_projection_column_mismatch")
            if abs(row[0] - axis[i]) > 1e-6:
                raise ValueError("doscar_projection_energy_grid_mismatch")
            for group, density in shell_sums.values():
                density[i] += np.asarray(row[group]).reshape(-1, nspin).sum(axis=0)
            if keep_ion:
                for start in offsets:
                    sums[i] += row[start : start + len(labels)]
    if projection is not None:
        channels = {label: sums[:, i] for i, label in enumerate(labels)}
    if plot_projection != "total" and next(lines, None) is not None:
        raise ValueError("doscar_unexpected_extra_table")
    if "up" in channels and "sum" not in channels:
        channels["sum"] = channels["up"] + channels["down"]
    return {
        "ion_count": atoms,
        "fermi_ev": fermi,
        **({"shells": {key: data.T.tolist() for key, (_, data) in shell_sums.items()}}
           if shell_sums else {}),
        "energy_ev": (axis - fermi).tolist(),
        "density_states_per_ev": {name: values.tolist() for name, values in channels.items()},
        **({
            "_cell_dos": {name: values.tolist() for name, values in cell.items()} if projection else None,
            "_cell_integrated_dos": {name: values.tolist() for name, values in cumulative.items()},
        } if options.get("normalization_check") else {}),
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
    noncollinear = options.get("noncollinear", False)
    if not 1 <= atom <= ions:
        raise ValueError("procar_invalid_atom")
    k_selection = selection_indices(options, "kpoints_1based", kpoints)
    band_selection = selection_indices(options, "bands_1based", bands)
    n_k = len(k_selection) if k_selection is not None else kpoints
    n_bands = len(band_selection) if band_selection is not None else bands
    if n_k * n_bands > MAX_SELECTED_POINTS // (4 if noncollinear else 2):
        raise ValueError("procar_selection_point_limit")
    selected_k = sorted(k_selection) if k_selection is not None else list(range(1, kpoints + 1))
    selected_bands = sorted(band_selection) if band_selection is not None else list(range(1, bands + 1))
    orbital_header = None
    spins = []
    axes = []
    first_geometry = None
    magnetization_axes = ("mx", "my", "mz") if noncollinear else ()
    for spin in range(1 if noncollinear else 2):
        table = {"energy_ev": [], "weight": [], "occupation": []}
        table.update({axis: [] for axis in magnetization_axes})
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
                magnetization = [
                    procar_weight(lines, ions, atom, header.index(orbital), len(header), keep)
                    for _ in magnetization_axes
                ]
                if keep:
                    columns["energy_ev"].append(energy)
                    columns["occupation"].append(occupation)
                    columns["weight"].append(weight)
                    for axis, value in zip(magnetization_axes, magnetization, strict=True):
                        columns[axis].append(value)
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
        if noncollinear:
            raise ValueError("procar_unexpected_extra_noncollinear_table")
        if counts[0] == "PROCAR":
            counts = next(lines)
        if spin or not counts[0].startswith("#"):
            raise ValueError("procar_incomplete_or_noncollinear")
        if procar_dimensions(counts) != (kpoints, bands, ions):
            raise ValueError("procar_spin_dimension_mismatch")
    if noncollinear:
        table["projected_magnetization"] = {axis: table.pop(axis) for axis in magnetization_axes}
        names = ["noncollinear"]
    else:
        names = ["up", "down"] if len(spins) == 2 else ["unpolarized"]
    return {
        "channels": dict(zip(names, spins, strict=True)),
        "dimensions": {"kpoints": kpoints, "bands": bands, "ions": ions},
        "kpoints_fractional": [row[:3] for row in axes],
        "k_weights": [row[3] for row in axes],
        "kpoints_1based": selected_k,
        "bands_1based": selected_bands,
        **({"spin_axes_verified": False} if noncollinear else {}),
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
