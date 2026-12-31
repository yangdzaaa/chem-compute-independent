"""Conservative fixed-cell electronic checkpoint compatibility."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chem_compute_vasp.calculation_analysis import incar_values


def validate_restart(
    incar_text: str, geometry_text: str, metadata: Mapping[str, Any], mode: str
) -> dict[str, int]:
    from ase.io import read

    modes = {
        "wavefunction": ({"WAVECAR"}, {"ISTART": 1, "ICHARG": 0}),
        "charge": ({"CHGCAR"}, {"ISTART": 0, "ICHARG": 1}),
        "wavefunction_and_charge": ({"WAVECAR", "CHGCAR"}, {"ISTART": 1, "ICHARG": 1}),
    }
    if mode not in modes:
        raise ValueError("electronic_restart_mode_invalid")
    names, updates = modes[mode]
    if set(metadata) != names:
        raise ValueError("checkpoint_set_mismatch")
    incar = incar_values(incar_text)
    if incar.get("ISIF", "2") not in {"0", "1", "2"}:
        raise ValueError("electronic_restart_requires_fixed_cell")
    if any(
        incar.get(key, "F").strip(".").upper().startswith("T")
        for key in ("LSORBIT", "LNONCOLLINEAR", "LDAU")
    ) or incar.get("METAGGA", "NONE").upper() not in {"NONE", "--"}:
        raise ValueError("checkpoint_method_requires_specialized_restart")
    parsed = read(io.StringIO(geometry_text), format="vasp")
    if isinstance(parsed, list):
        raise ValueError("checkpoint_geometry_multiple_images")
    # ASE Atoms methods are untyped; keep the narrowed object dynamic.
    atoms: Any = parsed
    cell = list(atoms.cell.array.flat)
    for name, details in metadata.items():
        if len(details.get("cell", [])) != 9 or not all(
            math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-9)
            for a, b in zip(cell, details["cell"], strict=True)
        ):
            raise ValueError("checkpoint_cell_mismatch:" + name)
        if name == "WAVECAR":
            if details["ispin"] != int(incar.get("ISPIN", "1")) or not math.isclose(
                details["encut_ev"], float(incar["ENCUT"]), abs_tol=1e-6
            ):
                raise ValueError("checkpoint_electronic_parameters_mismatch")
            if "NBANDS" in incar and int(incar["NBANDS"]) != details["nbands"]:
                raise ValueError("checkpoint_nbands_mismatch")
            updates["NBANDS"] = details["nbands"]
        else:
            if sum(details["atom_counts"]) != len(atoms):
                raise ValueError("checkpoint_atom_count_mismatch")
            symbols = [
                symbol
                for symbol, count in zip(
                    details.get("symbols", []),
                    details["atom_counts"],
                    strict=bool(details.get("symbols")),
                )
                for _ in range(count)
            ]
            if symbols and symbols != atoms.get_chemical_symbols():
                raise ValueError("checkpoint_species_order_mismatch")
            if details.get("density_grids") != int(incar.get("ISPIN", "1")):
                raise ValueError("checkpoint_magnetization_grid_mismatch")
    return updates


def fixed_density_geometry(workdir: Path) -> dict[str, Any]:
    """Compare only the ordered geometry in a local CHGCAR header for ICHARG=11."""
    from chem_compute_core.project_field import MAX_HEADER_BYTES

    from chem_compute_vasp.electronic_descriptors import file_stamp, unchanged
    from chem_compute_vasp.electronic_field import read_grid_header
    from chem_compute_vasp.endpoint_identity import image_distances

    poscar, charge = workdir / "POSCAR", workdir / "CHGCAR"
    unknown = {"status": "unverified", "reason": "fixed_density_geometry_unavailable"}
    try:
        import numpy as np
        from pymatgen.io.vasp.inputs import Poscar

        if any(path.is_symlink() or not path.is_file() for path in (poscar, charge)):
            return unknown
        stamps = [(path, file_stamp(path)) for path in (poscar, charge)]
        with poscar.open("rb") as stream:
            raw = stream.read(MAX_HEADER_BYTES + 1)
        if len(raw) > MAX_HEADER_BYTES:
            return unknown
        target = Poscar.from_str(raw.decode(), read_velocities=False)
        if not target.true_names:
            return unknown
        with charge.open("rb") as stream:
            source, grid = read_grid_header(stream)
        unchanged(stamps)
        structure = target.structure
        cell = structure.lattice.matrix
        if not np.isfinite(cell).all() or not 0 < structure.volume < math.inf:
            return unknown
        review: dict[str, Any] = {"status": "mismatch", "scope": "geometry_header_only", "grid": list(grid)}
        if not np.allclose(source.lattice.matrix, cell, atol=1e-6, rtol=0):
            return {**review, "reason": "fixed_density_cell_mismatch"}
        if source.species != structure.species:
            return {**review, "reason": "fixed_density_species_or_order_mismatch"}
        # A periodic image is the same site, but permutations (even of
        # like elements) change the per-ion augmentation correspondence.
        distances = image_distances(source.cart_coords - structure.cart_coords, structure.to_ase_atoms().cell)
        if not np.isfinite(distances).all():
            return unknown
        index = int(np.argmax(distances))
        review["max_position_delta_ang"] = float(distances[index])
        if distances[index] > 2e-5:
            return {**review, "reason": "fixed_density_position_mismatch", "atom_1based": index + 1}
        return {**review, "status": "matched"}
    except (ImportError, OSError, ValueError, ArithmeticError, TypeError, KeyError, IndexError, RuntimeError):
        return unknown
