"""Planar average of the total charge difference used by zwyang's chgdiff-auto."""

from __future__ import annotations

import gzip
import hashlib
import math
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def _validate_fragments(system: Any, slab: Any, adsorbate: Any) -> None:
    import numpy as np

    for fragment in (slab, adsorbate):
        if not np.allclose(fragment.lattice.matrix, system.lattice.matrix, rtol=0, atol=1e-6):
            raise ValueError("charge_grid_lattice_mismatch")
    # The fragment grids must describe atoms at the same sites as the parent.
    parent_sites = list(system)
    fragment_sites = [site for fragment in (slab, adsorbate) for site in fragment]
    symbols = {site.species_string for site in parent_sites}
    if len(parent_sites) != len(fragment_sites) or symbols != {
        site.species_string for site in fragment_sites
    }:
        raise ValueError("charge_fragment_composition_mismatch")
    for symbol in symbols:
        parent_coords = [site.frac_coords for site in parent_sites if site.species_string == symbol]
        fragment_coords = [
            site.frac_coords for site in fragment_sites if site.species_string == symbol
        ]
        if len(parent_coords) != len(fragment_coords):
            raise ValueError("charge_fragment_composition_mismatch")
        matches = system.lattice.get_all_distances(parent_coords, fragment_coords) <= 1e-5
        if not (np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1)):
            raise ValueError("charge_fragment_geometry_mismatch")


def _publish_volume(staging: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    with staging.open("rb") as source:
        output = destination.open("xb")
        try:
            with output:
                while block := source.read(1 << 20):
                    output.write(block)
                    digest.update(block)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return digest.hexdigest()


def planar_charge_difference(
    system_path: Path,
    slab_path: Path,
    adsorbate_path: Path,
    *,
    volume_output: Path | None = None,
    axis: str = "c",
) -> dict[str, Any]:
    """Reduce native total-density blocks. Positive values mean electron accumulation."""
    import numpy as np
    from pymatgen.io.vasp.inputs import Poscar

    from chem_compute_vasp.electronic_field import (
        observed_grid,
        plane_geometry,
        read_grid_header,
        reduce_grid,
    )

    index = "abc".index(axis)
    paths = {"system": system_path, "slab": slab_path, "adsorbate": adsorbate_path}
    sources: dict[str, dict[str, Any]] = {role: {} for role in paths}
    artifact: dict[str, Any] = {}
    with ExitStack() as scratch:
        with ExitStack() as inputs:
            streams = [
                inputs.enter_context(observed_grid(path, sources[role])) for role, path in paths.items()
            ]
            headers = [read_grid_header(stream) for stream in streams]
            system, shape = headers[0]
            if any(grid != shape for _, grid in headers[1:]):
                raise ValueError("charge_grid_shape_mismatch")
            _validate_fragments(system, headers[1][0], headers[2][0])
            geometry = plane_geometry(system, index)
            volume = system.volume
            depth = shape[index]
            if volume_output is not None:
                folder = scratch.enter_context(TemporaryDirectory(prefix="chgdiff-", dir=volume_output.parent))
                staging = Path(folder) / "CHGDIFF"
                if volume_output.suffix == ".gz":
                    stream = inputs.enter_context(gzip.open(staging, "wt"))
                else:
                    stream = inputs.enter_context(staging.open("w"))
                poscar = Poscar(system, comment="CHGDIFF: system - slab - adsorbate")
                stream.write(poscar.get_str().rstrip() + "\n\n" + " ".join(map(str, shape)) + "\n")
                pending = np.empty(0)

                def write_block(values: Any) -> None:
                    nonlocal pending
                    combined = np.concatenate((pending, values))
                    stop = len(combined) // 5 * 5
                    np.savetxt(stream, combined[:stop].reshape(-1, 5), fmt="%.14E")
                    pending = combined[stop:].copy()

            reduced = reduce_grid(
                streams, shape, difference=True, axis=index,
                difference_sink=write_block if volume_output is not None else None,
            )
            if volume_output is not None and len(pending):
                np.savetxt(stream, pending[None, :], fmt="%.14E")
        planar = reduced["profile"] / volume
        cumulative = np.r_[0., np.cumsum(reduced["profile"]) / depth]
        if not np.isfinite(planar).all() or not np.isfinite(cumulative).all() or not all(map(
            math.isfinite, [*reduced["input_means"], reduced["accumulation"], reduced["depletion"]]
        )):
            raise ValueError("nonfinite_charge_density")
        if volume_output is not None:
            artifact = {
                "total_density_artifact": str(volume_output),
                "total_density_sha256": _publish_volume(staging, volume_output),
            }
    for role, value, count in zip(paths, reduced["input_means"], reduced["component_counts"], strict=True):
        sources[role].update(integral_e=value, component_count=count)
    height = geometry["period_normal_angstrom"]
    cuts = (np.arange(depth + 1) * height / depth).tolist()
    return {
        "status": "ok",
        "schema_version": "chem.compute.vasp.planar-charge-difference.v1",
        "paths": {k: str(v) for k, v in paths.items()},
        "sources": sources, "grid_shape": list(shape), "cell_volume_angstrom3": volume,
        **geometry, **artifact,
        **({"distance_along_ab_plane_normal_angstrom": cuts[:-1]} if index == 2 else {}),
        "distance_angstrom": cuts[:-1], "delta_density_e_per_angstrom3": planar.tolist(),
        "cut_distance_angstrom": cuts, "cumulative_delta_electrons_e": cumulative.tolist(),
        "integrated_delta_charge_e": reduced["difference_integral"],
        "accumulation_e": reduced["accumulation"], "depletion_e": reduced["depletion"],
        "convention": "electron_number_system_minus_slab_minus_adsorbate",
        "integration_interval": "[0,cut) native planes", "nelect_verified": False,
    }


def charge_difference_fragment_plan(
    system_path: Path,
    adsorbate_indices: list[int],
    *,
    fft_grid: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Split the exact density-reference structure without relaxing either fragment."""
    from pymatgen.io.vasp.inputs import Poscar

    parent_density: dict[str, Any] = {}
    if fft_grid is None:
        from chem_compute_vasp.electronic_field import observed_grid, read_grid_header, reduce_grid

        # The first CHGCAR block stores V*rho. Its voxel mean (not its
        # voxel sum, nor the mean of a spin difference) is the electron count.
        with observed_grid(system_path, parent_density) as stream:
            parent, mesh = read_grid_header(stream)
            reduced = reduce_grid([stream], mesh, planar=False)
        integral = reduced["input_means"][0]
        if not math.isfinite(integral):
            raise ValueError("nonfinite_charge_density")
        parent_density.update(
            integral_e=integral, component_count=reduced["component_counts"][0],
            grid_shape=list(mesh), same_run_verified=False,
        )
        poscar = Poscar(parent)
    else:
        poscar = Poscar.from_file(system_path, check_for_potcar=False)
        mesh = fft_grid
    structure = poscar.structure
    selected = set(adsorbate_indices)
    n_atoms = len(structure)
    if (
        not 0 < len(selected) < n_atoms or len(selected) != len(adsorbate_indices)
        or min(selected) < 0 or max(selected) >= n_atoms
    ):
        raise ValueError("charge_fragment_requires_unique_zero_based_adsorbate_indices")
    if len(mesh) != 3 or min(mesh) <= 0:
        raise ValueError("invalid_charge_grid")
    settings = {
        "IBRION": -1, "NSW": 0, "ISTART": 0, "ICHARG": 2, "LCHARG": True, "ISYM": -1,
        **dict(zip(("NGXF", "NGYF", "NGZF"), mesh, strict=True)),
    }
    fragments = {}
    partitions: tuple[tuple[str, list[int]], ...] = (
        ("slab", sorted(set(range(n_atoms)) - selected)),
        ("adsorbate", sorted(selected)),
    )
    if fft_grid is not None:
        partitions = (("system", list(range(n_atoms))), *partitions)
    for role, keep in partitions:
        subset = type(structure).from_sites([structure[index] for index in keep])
        fragment_poscar = Poscar(subset, comment=f"CHGDIFF {role} in the parent cell")
        fragments[role] = {
            "source_atom_indices": keep,
            "species_order": fragment_poscar.site_symbols,
            "poscar": fragment_poscar.get_str(),
        }
    return {
        "status": "planned",
        "method": "chgdiff_auto.fixed_parent_geometry.v1",
        "parent_structure_file" if fft_grid is not None else "parent_chgcar": str(system_path),
        **({"parent_density": parent_density} if parent_density else {}),
        "parent_species_order": poscar.site_symbols,
        "parent_species_counts": poscar.natoms,
        "index_base": 0,
        "incar_overrides": settings,
        "vacuum_review": charge_difference_vacuum_review(structure),
        "fragments": fragments,
    }


def charge_difference_vacuum_review(structure: Any) -> dict[str, Any]:
    """Use the site script's maximum periodic gap rule for a geometry review."""
    import numpy as np

    widths = {}
    for axis, label in enumerate("abc"):
        fractional = np.sort(structure.frac_coords[:, axis] % 1.0)
        gaps = np.diff(np.r_[fractional, fractional[0] + 1.0])
        widths[label] = float(gaps.max() * structure.lattice.abc[axis])
    candidates = [axis for axis, width in widths.items() if width > 10.0]
    return {
        "method": "chgdiff_auto.periodic_axis_gap.v1",
        "threshold_angstrom": 10.0,
        "axis_gaps_angstrom": widths,
        "candidate_axes": candidates,
        "unique_candidate_idipol": "abc".index(candidates[0]) + 1 if len(candidates) == 1 else None,
        "status": "review",
    }


def charge_difference_nbands_review(outcar: Path, *, explicit_nbands: bool) -> dict[str, Any]:
    """Apply the site NBANDS heuristic when the referenced OUTCAR supplies its inputs."""
    patterns = {
        "NBANDS": re.compile(r"\bNBANDS\s*=\s*(\d+)"),
        "NELECT": re.compile(r"\bNELECT\s*=\s*(\d+(?:\.\d*)?)"),
        "NIONS": re.compile(r"\bNIONS\s*=\s*(\d+)"),
    }
    observed: dict[str, str] = {}
    with outcar.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for key, pattern in patterns.items():
                if key not in observed and (match := pattern.search(line)):
                    observed[key] = match[1]
            if len(observed) == len(patterns):
                break
    if len(observed) != len(patterns):
        return {"status": "insufficient_evidence", "observed": observed}
    base = (
        math.ceil(float(observed["NELECT"]) / 2 + int(observed["NIONS"]) / 2)
        if explicit_nbands else int(observed["NBANDS"])
    )
    return {
        "status": "review", "method": "chgdiff_auto.nbands_multiplier.v1",
        "observed": observed, "explicit_parent_nbands": explicit_nbands,
        "baseline": base, "multiplier": 1.6, "recommended_nbands": math.ceil(base * 1.6),
    }


def charge_difference_fragment_inputs(
    plan: dict[str, Any], reference: Path,
) -> dict[str, dict[str, bytes]]:
    """Render neutral static fragments using the density reference's local input files."""
    from pymatgen.io.vasp.inputs import Incar, Potcar

    parent_order = plan["parent_species_order"]
    parent_counts = plan["parent_species_counts"]
    potentials = Potcar.from_file(str(reference / "POTCAR"))
    if len(set(parent_order)) != len(parent_order) or parent_order != [p.element for p in potentials]:
        raise ValueError("charge_reference_requires_matching_unique_paw_species_order")
    incar = Incar.from_file(reference / "INCAR")
    if "ENCUT" not in incar:
        raise ValueError("charge_reference_requires_explicit_encut")
    if (incar.get("LDIPOL") or incar.get("IDIPOL")) and "DIPOL" not in incar:
        raise ValueError("charge_reference_requires_explicit_dipole_center")
    if any(tag in incar for tag in ("FERWE", "FERDO", "NUPDOWN", "M_CONSTR", "I_CONSTRAINED_M")):
        raise ValueError("charge_reference_requires_unconstrained_fragment_occupations_and_moments")
    neutral = math.fsum(n * p.nelectrons for n, p in zip(parent_counts, potentials, strict=True))
    if not math.isfinite(neutral) or not math.isclose(
        float(incar.pop("NELECT", neutral)), neutral, rel_tol=0, abs_tol=1e-6
    ):
        raise ValueError("charge_reference_requires_neutral_electron_count")
    if density := plan.get("parent_density"):
        residual = density["integral_e"] - neutral
        # Use the existing CHGCAR checkpoint electron-count tolerance.
        density.update(paw_neutral_e=neutral, excess_e=residual, tolerance_e=1e-3)
        if abs(residual) > density["tolerance_e"]:
            raise ValueError("charge_parent_density_neutral_paw_mismatch")

    kpoints = reference / "KPOINTS"
    shared_files = {"KPOINTS": kpoints.read_bytes()} if kpoints.is_file() else {}
    if not shared_files and "KSPACING" not in incar:
        raise ValueError("charge_reference_requires_kpoints_or_kspacing")

    bundles = {}
    atom_count = sum(parent_counts)
    for role, fragment in plan["fragments"].items():
        species_slots = [parent_order.index(symbol) for symbol in fragment["species_order"]]
        settings = incar.copy()
        settings.update(plan["incar_overrides"])
        for tag in ("LDAUL", "LDAUU", "LDAUJ", "ROPT"):
            if tag in settings:
                values = settings[tag]
                if not isinstance(values, list) or len(values) != len(parent_order):
                    raise ValueError(f"charge_reference_species_count_mismatch:{tag}")
                settings[tag] = [values[slot] for slot in species_slots]
        if "MAGMOM" in settings:
            moments = settings["MAGMOM"]
            if not isinstance(moments, list) or len(moments) != atom_count:
                raise ValueError("charge_reference_magmom_count_mismatch")
            settings["MAGMOM"] = [moments[index] for index in fragment["source_atom_indices"]]
        fragment_potcar = Potcar()
        fragment_potcar.extend(potentials[slot] for slot in species_slots)
        bundles[role] = {
            **shared_files,
            "INCAR": str(settings).encode(),
            "POSCAR": fragment["poscar"].encode(),
            "POTCAR": str(fragment_potcar).encode(),
        }
    return bundles
