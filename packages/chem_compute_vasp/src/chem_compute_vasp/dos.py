"""Bounded, hash-bound DOS observations from VASP XML and DOSCAR outputs."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from typing import Any

from chem_compute_core.contracts import ArtifactReceipt
from chem_compute_core.local_engine_files import verify_artifact_file

_VASPKIT_SHELL_COLUMNS = {
    "s": ("s",),
    "p": ("px", "py", "pz"),
    "d": ("dxy", "dyz", "dz2", "dxz", "dx2-y2"),
    "f": ("fz3", "fyz2", "fxz2", "fxyz", "f(x2-y2)z", "f(x3-3xy2)", "f(y3-3yx2)"),
}


def render_vaspkit_pdos_png(channels: dict[str, dict[str, Any]]) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for spin, data in channels.items():
        is_down = spin == "down"
        density = [-abs(value) if is_down else value for value in data["density"]]
        axes.plot(
            data["energy_ev"], density, label=spin, color="tab:blue",
            linestyle="--" if is_down else "-",
        )
    axes.axhline(0, color="0.35", linewidth=0.6)
    axes.set(xlabel="Energy as stored (eV)", ylabel="Projected DOS")
    if len(channels) > 1:
        axes.legend()
    output = BytesIO()
    figure.savefig(output, format="png", dpi=160)
    return output.getvalue()


def vaspkit_projected_dos_sum(path: Path, orbitals: Sequence[str]) -> dict[str, Any]:
    """Read one VASPKIT spin channel and sum the selected plot_dos.py columns."""
    import numpy as np

    if not 0 < path.stat().st_size <= 8_000_000:
        raise ValueError("vaspkit_pdos_file_size_invalid")
    with path.open(encoding="utf-8") as handle:
        header = next((line.strip() for line in handle if line.strip()), "")
        if not header.startswith("#"):
            raise ValueError("vaspkit_pdos_column_header_required")
        columns = header[1:].lower().split()[1:]
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("vaspkit_pdos_column_header_invalid")
        rows = np.loadtxt(handle, ndmin=2, max_rows=10_001)
    if (
        not 2 <= len(rows) <= 10_000
        or rows.shape[1] != len(columns) + 1
        or not np.isfinite(rows).all()
        or not (np.diff(rows[:, 0]) > 0).all()
    ):
        raise ValueError("vaspkit_pdos_invalid_table")
    selected: list[str] = []
    for orbital in orbitals:
        token = orbital.lower()
        names = (token,) if token in columns else _VASPKIT_SHELL_COLUMNS.get(token, ())
        if token == "f" and token not in columns and not set(names).issubset(columns):
            names = tuple(name for name in columns if name.startswith("f"))
            if len(names) != 7:
                names = ()
        if not names or not set(names).issubset(columns) or set(names).intersection(selected):
            raise ValueError(f"vaspkit_pdos_missing_or_overlapping_orbital:{orbital}")
        selected.extend(names)
    if not selected or ("tot" in selected and len(selected) > 1):
        raise ValueError("vaspkit_pdos_orbital_selection_invalid")
    density = rows[:, [columns.index(name) + 1 for name in selected]].sum(axis=1)
    if not np.isfinite(density).all():
        raise ValueError("vaspkit_pdos_nonfinite_sum")
    return {
        "source": str(path),
        "columns_summed": selected,
        "energy_ev": rows[:, 0].tolist(),
        "density": density.tolist(),
    }


def dos_reader():
    """Validate the XML energy columns before pymatgen discards projected axes."""
    import numpy as np
    from pymatgen.electronic_structure.core import Orbital, OrbitalType
    from pymatgen.io.vasp.outputs import Vasprun

    from chem_compute_vasp.electronic_native import orbital_label

    class CheckedDos(Vasprun):
        def _parse_dos(self, elem):
            # KPOINTS_OPT is parsed into a separate object; it must not reset
            # identity checks for the ordinary DOS that these readers export.
            if elem.get("comment") == "kpoints_opt":
                return super()._parse_dos(elem)

            def spin_labels(groups: Sequence[Any]) -> set[str]:
                # Pymatgen otherwise treats every non-"spin 1" label as down.
                labels = set()
                for group in groups:
                    tag = group.get("comment", "").strip()
                    if match := re.fullmatch(r"spin\s*([12])", tag):
                        tag = "spin " + match[1]
                        group.set("comment", tag)
                    labels.add(tag)
                return labels

            def axis(group, width=None):
                def energies() -> Iterator[float]:
                    for row in group.findall("r"):
                        parts = (row.text or "").split()
                        if width is not None and len(parts) != width:
                            raise ValueError("projection_orbital_conflict")
                        yield float(parts[0])

                return np.fromiter(energies(), float)

            def duplicate_spin(groups):
                return len({g.get("comment") for g in groups}) != len(groups)

            totals = elem.findall("total/array/set/set")
            total_labels = spin_labels(totals)
            self.invalid_total_spin = not total_labels <= {"spin 1", "spin 2"}
            self.duplicate_total_spin = duplicate_spin(totals)
            self.invalid_projection_spins = set()
            ions = elem.findall("partial/array/set/set")
            # All-unlabelled legacy arrays use row order. Never guess when
            # explicit numbering conflicts with that order or is incomplete.
            labels = [ion.get("comment", "").strip() for ion in ions]
            self.projection_ion_order_mismatch = bool(ions) and len(ions) != len(self.atomic_symbols)
            if any(labels):
                for i, tag in enumerate(labels, 1):
                    match = re.fullmatch(r"ion\s*([0-9]+)", tag)
                    if not match or match[1].lstrip("0") != str(i):
                        self.projection_ion_order_mismatch = True
                        break
            # Pymatgen assigns enums by column number. Resolve labels before
            # elem.clear(), preserving only the legacy f block in native order.
            fields = elem.findall("partial/array/field")
            columns = [orbital_label((f.text or "").strip()) for f in fields[1:]]
            columns = ["d" + k if k in {"xy", "yz", "z2", "xz"} else k for k in columns]
            shells: dict[str, Orbital | OrbitalType] = {k.name: k for k in OrbitalType}
            names = shells if set(columns) <= shells.keys() else {
                orbital_label(k.name): k for k in Orbital if not k.name.startswith("f")
            }
            if len(columns) == 16 and all(k.startswith("f") for k in columns[9:]):
                names.update(zip(columns[9:], list(Orbital)[9:], strict=True))
            self.invalid_projection_orbitals: set[int] = set()
            if not columns or len(set(columns)) != len(columns) or not set(columns) <= names.keys():
                self.invalid_projection_orbitals.update(range(1, len(ions) + 1))
                if (partial := elem.find("partial")) is not None:
                    elem.remove(partial)
                ions = []
            self.duplicate_projection_spins = set()
            self.bad_projection_axes = set()
            self.total_grid_conflict = False
            if totals:
                grid = axis(totals[0])
                self.total_grid_conflict = any(
                    not np.array_equal(grid, axis(g)) for g in totals[1:]
                )
                for index, ion in enumerate(ions, 1):
                    groups = ion.findall("set")
                    if not spin_labels(groups) <= total_labels:
                        self.invalid_projection_spins.add(index)
                        # Isolate unreadable channels before the library can
                        # mislabel them or discard a valid total DOS.
                        for group in groups:
                            ion.remove(group)
                        continue
                    if duplicate_spin(groups):
                        self.duplicate_projection_spins.add(index)
                    for group in groups:
                        try:
                            points = axis(group, len(fields))
                        except (IndexError, ValueError):
                            self.invalid_projection_orbitals.add(index)
                            ion.remove(group)
                            continue
                        if not np.array_equal(grid, points):
                            self.bad_projection_axes.add((index, group.get("comment")))
                            if not len(points):
                                ion.remove(group)
            total, integrated, pdos = super()._parse_dos(elem)
            for index, channels in enumerate(pdos, 1):
                if not channels:  # selective reader omits unrequested sites
                    continue
                if len(channels) != len(columns):
                    self.invalid_projection_orbitals.add(index)
                    continue
                keys = [names[columns[k.value]] for k in channels]
                if keys != list(channels):
                    pdos[index - 1] = dict(zip(keys, channels.values(), strict=True))
            return total, integrated, pdos

    return CheckedDos


def _load_vasprun(path: Path) -> Any:
    # Optional existing modeling extra; never search for proprietary POTCARs.
    return dos_reader()(
        path,
        parse_dos=True,
        parse_eigen=False,
        parse_projected_eigen=False,
        parse_potcar_file=False,
        exception_on_bad_xml=True,
    )


def parse_project_doscar(path: Path, projection: str) -> dict[str, Any]:
    """Read a verified DOSCAR snapshot without requiring any sibling files."""
    from chem_compute_vasp.electronic_native import doscar_table

    table = doscar_table(path, {}, plot_projection=projection)
    density = table["density_states_per_ev"]
    axis = table["energy_ev"]
    total = [density["scalar"]] if "scalar" in density else [density["up"], density["down"]]
    channels = {"Total": total, **table.get("shells", {})}
    series = []
    for label, spins in channels.items():
        for index, values in enumerate(spins):
            if not all(map(math.isfinite, values)) or not all(map(math.isfinite, axis)):
                raise ValueError("vasp_dos_density_nonfinite")
            series.append({
                "label": label if len(spins) == 1 else label + (" ↑", " ↓")[index],
                "spin": "unpolarized" if len(spins) == 1 else (1, -1)[index],
                "points": [[x, y] for x, y in zip(axis, values, strict=True)],
            })
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema_version": "chem.compute.vasp.dos-plot.v1",
        "source_sha256": digest, "source_name": "DOSCAR",
        "projection": projection, "elements": [],
        "fermi_energy_ev": table["fermi_ev"], "energy_reference": "E-E_F",
        "x_axis_unit": "eV", "y_axis_unit": "states/eV/cell",
        "spin_convention": "raw_channels_no_mirroring",
        "sampled": False, "row_count": len(axis), "series": series,
    }


def parse_vasp_dos(
    artifact: ArtifactReceipt, *, projection: str = "total", elements: Sequence[str] = ()
) -> dict[str, Any]:
    """Return raw DOS with E-E_F coordinates; no smoothing, mirroring or qualification.

    Projected values sum the selected atoms in the original cell, with no per-atom
    or volume normalization. Completeness and scientific suitability remain separate.
    """
    if (
        projection not in {"total", "spd", "element_spd"}
        or isinstance(elements, str)
        or (projection == "element_spd" and not 1 <= len(elements) <= 4)
        or (projection != "element_spd" and elements)
        or len(set(elements)) != len(elements)
        or any(not isinstance(el, str) or not re.fullmatch(r"[A-Z][a-z]?", el) for el in elements)
    ):
        raise ValueError("vasp_dos_selection_invalid")
    if not 0 < artifact.byte_size <= 128_000_000:
        raise ValueError("vasp_dos_size_limit")
    if not re.fullmatch(r"[a-fA-F0-9]{64}", artifact.sha256):
        raise ValueError("vasp_dos_source_hash_invalid")
    elements = sorted(elements)
    path = verify_artifact_file(artifact)
    if path.suffix.lower() != ".xml":
        raise ValueError("vasp_dos_uncompressed_xml_required")
    try:
        run = _load_vasprun(path)
    except ImportError as exc:
        raise ValueError("vasp_dos_modeling_dependency_required") from exc
    except Exception as exc:
        raise ValueError("vasp_dos_xml_parse_failed") from exc
    verify_artifact_file(artifact)
    if getattr(run, "dos_has_errors", False):
        raise ValueError("vasp_dos_data_invalid")
    parameters = run.parameters
    if parameters.get("LNONCOLLINEAR") or parameters.get("LSORBIT"):
        raise ValueError("vasp_dos_noncollinear_not_supported")
    if getattr(run, "duplicate_total_spin", False):
        raise ValueError("vasp_dos_duplicate_total_spin")
    if getattr(run, "invalid_total_spin", False):
        raise ValueError("vasp_dos_spin_channels_invalid")
    if getattr(run, "total_grid_conflict", False):
        raise ValueError("vasp_dos_spin_energy_grid_mismatch")
    if getattr(run, "tdos", None) is None:
        raise ValueError("vasp_dos_data_missing")
    if run.efermi is None or not math.isfinite(float(run.efermi)):
        raise ValueError("vasp_dos_fermi_missing_or_nonfinite")
    efermi = float(run.efermi)
    energies = [float(v) for v in run.tdos.energies]
    if not 2 <= len(energies) <= 10000:
        raise ValueError("vasp_dos_point_limit")
    if any(not math.isfinite(v) for v in energies):
        raise ValueError("vasp_dos_energy_nonfinite")
    if any(b <= a for a, b in pairwise(energies)):
        raise ValueError("vasp_dos_energy_grid_invalid")
    selected = [("Total", run.tdos)]
    if projection != "total":
        if getattr(run, "projection_ion_order_mismatch", False):
            raise ValueError("vasp_dos_projection_ion_order_mismatch")
        for i in getattr(run, "invalid_projection_orbitals", ()):
            if projection == "spd" or run.atomic_symbols[i - 1] in elements:
                raise ValueError("vasp_dos_projection_orbital_conflict")
        for i in getattr(run, "invalid_projection_spins", ()):
            if projection == "spd" or run.atomic_symbols[i - 1] in elements:
                raise ValueError("vasp_dos_invalid_projection_spin")
        for i in getattr(run, "duplicate_projection_spins", ()):
            if projection == "spd" or run.atomic_symbols[i - 1] in elements:
                raise ValueError("vasp_dos_duplicate_projection_spin")
        for i, _ in getattr(run, "bad_projection_axes", ()):
            if projection == "spd" or run.atomic_symbols[i - 1] in elements:
                raise ValueError("vasp_dos_projection_energy_grid_mismatch")
        if not run.complete_dos.pdos:
            raise ValueError("vasp_dos_projection_missing")
        try:
            if projection == "spd":
                projected = [(str(k), v) for k, v in run.complete_dos.get_spd_dos().items()]
            else:
                if not set(elements).issubset(set(run.atomic_symbols)):
                    raise ValueError("vasp_dos_element_missing")
                projected = [
                    (f"{el} {orbital}", value)
                    for el in elements
                    for orbital, value in run.complete_dos.get_element_spd_dos(el).items()
                ]
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("vasp_dos_projection_invalid") from exc
        if not projected:
            raise ValueError("vasp_dos_projection_missing")
        selected.extend(projected)
    if len(energies) * sum(len(data.densities) for _, data in selected) > 50000:
        raise ValueError("vasp_dos_total_point_limit")
    series = []
    total_spins = {int(spin) for spin in run.tdos.densities}
    if total_spins not in ({1}, {1, -1}):
        raise ValueError("vasp_dos_spin_channels_invalid")
    if parameters.get("ISPIN") == 1 and total_spins != {1}:
        raise ValueError("vasp_dos_spin_channels_mismatch")
    if parameters.get("ISPIN") == 2 and total_spins != {1, -1}:
        raise ValueError("vasp_dos_spin_channels_missing")
    for label, data in selected:
        if [float(v) for v in data.energies] != energies:
            raise ValueError("vasp_dos_projection_grid_mismatch")
        if {int(spin) for spin in data.densities} != total_spins:
            raise ValueError("vasp_dos_spin_channels_mismatch")
        for spin, density in sorted(data.densities.items(), key=lambda item: -int(item[0])):
            values = [float(v) for v in density]
            if len(values) != len(energies):
                raise ValueError("vasp_dos_density_shape_invalid")
            if any(not math.isfinite(v) for v in values):
                raise ValueError("vasp_dos_density_nonfinite")
            suffix = (" ↑" if int(spin) == 1 else " ↓") if len(total_spins) == 2 else ""
            series.append(
                {
                    "label": label + suffix,
                    "spin": int(spin) if len(total_spins) == 2 else "unpolarized",
                    "points": [
                        [e - efermi, value] for e, value in zip(energies, values, strict=True)
                    ],
                }
            )
    if len(series) > 32:
        raise ValueError("vasp_dos_series_limit")
    verify_artifact_file(artifact)
    return {
        "schema_version": "chem.compute.vasp.dos-plot.v1",
        "source_sha256": artifact.sha256.lower(),
        "source_name": path.name,
        "projection": projection,
        "elements": list(elements),
        "fermi_energy_ev": efermi,
        "energy_reference": "E-E_F",
        "x_axis_unit": "eV",
        "y_axis_unit": "states/eV/cell",
        "spin_convention": "raw_channels_no_mirroring",
        "sampled": False,
        "row_count": len(energies),
        "series": series,
    }
