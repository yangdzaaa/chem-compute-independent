"""Local, source-bound VASP observations. No implicit cross-run alignment."""

import gzip
import hashlib
import json
import math
import zlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock, local
from typing import Any
from xml.etree.ElementTree import ParseError

from chem_compute_vasp.electronic_compatibility import (
    compare_methods,
    dipole_controls,
    dos_spin_control,
    method_evidence,
)
from chem_compute_vasp.electronic_sources import check_sources

FileStamp = tuple[int, int, int, int, int]
VerifiedFile = tuple[Path, FileStamp]


def file_stamp(path: Path) -> FileStamp:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def unchanged(stamps: Iterable[VerifiedFile]) -> None:
    for path, stamp in stamps:
        if file_stamp(path) != stamp:
            raise ValueError("source_changed_during_read")


def checked_path(root: Path, sample: Mapping[str, Any], limit: int = 128_000_000) -> Path:
    return verified_file(root, sample, limit)[0]


@lru_cache(maxsize=4096)
def digest_at(path: Path, stamp: FileStamp) -> str:
    with path.open("rb") as stream:
        result = hashlib.file_digest(stream, "sha256").hexdigest()
    unchanged([(path, stamp)])
    return result


_DIGEST_LOCKS = tuple(Lock() for _ in range(64))


def incremental_digest(path: Path, stamp: FileStamp) -> str:
    """Serialize cold hashes of the same file revision within one process."""
    with _DIGEST_LOCKS[hash((path, stamp)) % len(_DIGEST_LOCKS)]:
        return digest_at(path, stamp)


def ordered_map(func, items, workers, chunk_size=None):
    if workers == 1:
        yield from map(func, items)
    else:
        from concurrent.futures import ThreadPoolExecutor
        from itertools import batched

        with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
            for block in batched(items, chunk_size or workers):
                yield from pool.map(func, block)


def verified_file(
    root: Path, sample: Mapping[str, Any], limit: int = 128_000_000, *, incremental: bool = False,
) -> VerifiedFile:
    path = (root / sample["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("missing_or_oversized_local_file")
    stamp = file_stamp(path)
    if not 0 < stamp[2] <= limit:
        raise ValueError("missing_or_oversized_local_file")
    reader = incremental_digest if incremental else digest_at.__wrapped__
    if reader(path, stamp) != sample["source_sha256"].lower():
        raise ValueError("source_hash_mismatch")
    unchanged([(path, stamp)])
    return path, stamp


def moments(x, y, window, *, reference_ev=0.0):
    """Integrate the piecewise linear interpolant exactly through second order."""
    import numpy as np

    lo, hi = window
    if lo < x[0] or hi > x[-1]:
        # Subtracting E_F can put a nominal endpoint just outside the grid
        # (1.4 - 0.4 < 1). Account for the precision of both original
        # energies, the subtraction and the requested bound; never extrapolate.
        def resolution(edge: float, bound: float) -> float:
            return sum(math.ulp(v) for v in (reference_ev, edge + reference_ev, edge, bound))

        if x[0] - lo > resolution(x[0], lo) or hi - x[-1] > resolution(x[-1], hi):
            return None, None, None
        lo, hi = max(lo, x[0]), min(hi, x[-1])
        if lo >= hi:
            return None, None, None
    left = int(np.searchsorted(x, lo, side="right"))
    right = int(np.searchsorted(x, hi, side="left"))
    knots = np.r_[lo, x[left:right], hi]
    weights_at_knots = np.r_[np.interp(lo, x, y), y[left:right], np.interp(hi, x, y)]
    # Two-point Gauss quadrature integrates cubic polynomials exactly.
    fraction = (1 - 1 / math.sqrt(3)) / 2

    def quadrature():
        for start in range(0, len(knots) - 1, 2048):
            stop = min(start + 2048, len(knots) - 1)
            lower, upper = knots[start:stop], knots[start + 1 : stop + 1]
            y_lower, y_upper = weights_at_knots[start:stop], weights_at_knots[start + 1 : stop + 1]
            width = upper - lower
            for ratio in (fraction, 1 - fraction):
                nodes = lower + ratio * width
                weights = (y_lower + ratio * (y_upper - y_lower)) * width / 2
                yield nodes, weights

    area = first = 0.0
    for nodes, weights in quadrature():
        area += float(weights.sum())
        first += float(weights @ (nodes - lo))
    if area <= 0:
        return area, None, None
    center = lo + first / area
    variance = sum(float(weights @ ((nodes - center) ** 2)) for nodes, weights in quadrature()) / area
    return area, center, math.sqrt(variance) if variance >= 0 else None


def selected_atom_indices(symbols, selection):
    element = selection.get("element")
    ids = selection.get("atoms")
    if ids is None:
        ids = [i for i, s in enumerate(symbols, 1) if not element or s == element]
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(i < 1 or i > len(symbols) or (element and symbols[i - 1] != element) for i in ids)
    ):
        raise ValueError("site_selection_mismatch")
    return ids


def projected(run, selection, spin):
    import numpy as np

    from chem_compute_vasp.electronic_native import orbital_label

    symbols = run.atomic_symbols
    ids = selected_atom_indices(symbols, selection)
    orbital = orbital_label(selection["orbital"])
    if orbital == "total":
        if selection.get("element") or "atoms" in selection:
            raise ValueError("total_is_cell_only")
        return [], np.asarray(run.tdos.densities[spin], float)
    if getattr(run, "projection_ion_order_mismatch", False):
        raise ValueError("projection_ion_order_mismatch")
    if any(i in getattr(run, "invalid_projection_orbitals", ()) for i in ids):
        raise ValueError("projection_orbital_conflict")
    if not run.pdos or len(run.pdos) != len(symbols):
        raise ValueError("projection_missing")
    values = []
    for i in ids:
        if i in getattr(run, "invalid_projection_spins", ()):
            raise ValueError("invalid_projection_spin")
        if i in getattr(run, "duplicate_projection_spins", ()):
            raise ValueError("duplicate_projection_spin")
        if (i, "spin 1" if int(spin) == 1 else "spin 2") in getattr(run, "bad_projection_axes", ()):
            raise ValueError("projection_energy_grid_mismatch")
        channels = [
            v
            for k, v in run.pdos[i - 1].items()
            if orbital == "ldos"
            or orbital_label(k.name) == orbital
            or getattr(getattr(k, "orbital_type", None), "name", None) == orbital
        ]
        if not channels or any(spin not in v for v in channels):
            raise ValueError("orbital_or_spin_missing")
        if (
            orbital in ("p", "d", "f")
            and len(channels) != {"p": 3, "d": 5, "f": 7}[orbital]
            and not any(k.name == orbital for k in run.pdos[i - 1])
        ):
            raise ValueError("incomplete_shell")
        values.extend(v[spin] for v in channels)
    return ids, np.sum(values, axis=0, dtype=float)


def site_dos_curves(root, sample, options, *, verified=None):
    import numpy as np

    from chem_compute_vasp.electronic_bands import read_site_dos

    path, stamp = verified or verified_file(root, sample)
    if not path.name.lower().removesuffix(".gz").endswith(".xml"):
        raise ValueError("vasprun_xml_required")
    try:
        run = read_site_dos(path, sample, options["selections"])
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError("compressed_xml_corrupt_or_truncated") from exc
    unchanged([(path, stamp)])
    params = run.parameters
    if params.get("LSORBIT") or params.get("LNONCOLLINEAR"):
        raise ValueError("noncollinear_not_supported")
    if getattr(run, "duplicate_total_spin", False):
        raise ValueError("duplicate_total_spin")
    if getattr(run, "invalid_total_spin", False):
        raise ValueError("invalid_total_spin")
    if getattr(run, "total_grid_conflict", False):
        raise ValueError("spin_energy_grid_mismatch")
    if getattr(run, "dos_has_errors", False):
        raise ValueError("invalid_dos")
    if getattr(run, "tdos", None) is None:
        raise ValueError("total_dos_missing")
    spins = sorted(run.tdos.densities, key=int, reverse=True)
    if list(map(int, spins)) != ([1, -1] if params.get("ISPIN") == 2 else [1]):
        raise ValueError("spin_mismatch")
    x = np.asarray(run.tdos.energies, float) - float(run.efermi)
    if not 2 <= len(x) <= 10000 or not np.isfinite(x).all() or not (np.diff(x) > 0).all():
        raise ValueError("invalid_grid")
    info = {
        **sample,
        "fermi_ev": float(run.efermi),
        "task_id_verified": False,
        "spin_channels": ["up", "down", "sum"] if len(spins) == 2 else ["unpolarized"],
        "version": getattr(run, "vasp_version", None),
        "electronic_converged": getattr(run, "converged_electronic", None),
        "ionic_converged": getattr(run, "converged_ionic", None),
        "output_parameters": {
            **{key: params.get(key) for key in ("NSW", "ICHARG", "LAECHG", "LVHAR", "LVTOT", "LELF")},
            **dipole_controls(run),
        },
        **method_evidence(run),
        "symbols": run.atomic_symbols,
        "atom_valence_e": getattr(run, "atom_valence_e", None),
        "atom_valence_issue": getattr(run, "atom_valence_issue", None),
        "fractional": run.final_structure.frac_coords.tolist(),
        "lattice_angstrom": run.final_structure.lattice.matrix.tolist(),
        "grid_ev": [float(x[0]), float(x[-1]), len(x)],
        "energy_ev": x.tolist(),
    }

    # Keep finalpos for the run-level energy context. Bind site checks separately
    # to the positions in the calculation that actually contains this spectrum.
    if hasattr(run, "dos_calculation"):
        frame = info["dos_frame"] = {"calculation_1based": run.dos_calculation}
        if run.dos_structure is not None:
            from copy import copy

            # Convergence of a later calculation does not describe this spectrum.
            spectrum = copy(run)
            spectrum.ionic_steps = run.ionic_steps[:run.dos_calculation]
            frame.update(
                electronic_converged=bool(spectrum.converged_electronic),
                is_last_calculation=run.dos_calculation == len(run.ionic_steps),
                fractional=run.dos_structure.frac_coords.tolist(),
                lattice_angstrom=run.dos_structure.lattice.matrix.tolist(),
            )

    if spin_control := dos_spin_control(run):
        info["nupdown"] = spin_control
    if options.get("energy"):
        from chem_compute_vasp.electronic_adsorption import dos_energy_alignment, energy_fields

        info.update(energy_fields(run))
        info["dos_energy_alignment"] = dos_energy_alignment(run, info.get("dos_frame", {}), info["total_ev"])
    rows = []
    for selection in options["selections"]:
        base = {"id": sample["id"], "source_sha256": sample["source_sha256"], **selection}
        try:
            if selection.get("mapped"):
                mapped = sample.get("site_atoms", {}).get(selection["site"])
                if not mapped:
                    raise ValueError("site_map_missing")
                selection = {**selection, "atoms": mapped}
        except ValueError as exc:
            spin_errors = {None: str(exc)}
            curves = {}
        else:
            curves = {}
            spin_errors = {}
            for spin in spins:
                name = ("up" if int(spin) == 1 else "down") if len(spins) == 2 else "unpolarized"
                try:
                    ids, y = projected(run, selection, spin)
                    if y.shape != x.shape or not np.isfinite(y).all():
                        raise ValueError("invalid_density")
                except ValueError as exc:
                    spin_errors[name] = str(exc)
                else:
                    curves[name] = y
            if not curves:
                spin_errors = {None: next(iter(spin_errors.values()))}
            elif len(spins) == 2:
                if spin_errors:
                    spin_errors["sum"] = "incomplete_spin_projection"
                else:
                    curves["sum"] = curves["up"] + curves["down"]
        for name, error in spin_errors.items():
            rows.append(
                {
                    **base,
                    "spin": name,
                    "projection_error": error,
                    "missing": [error],
                    "states": None,
                    "center_ev": None,
                    "width_ev": None,
                    "near_fermi_states": None,
                }
            )
        for name, y in curves.items():
            rows.append({
                **base,
                "atoms": ids,
                "species": [run.atomic_symbols[i - 1] for i in ids],
                "spin": name,
                "density_states_per_ev": y.tolist(),
            })
    return info, rows


def summarize_dos(info, rows, options):
    import numpy as np

    info = dict(info)
    axis = info.pop("energy_ev")
    x = np.asarray(axis)
    integrate = partial(moments, reference_ev=info["fermi_ev"])
    radius = options["near_fermi_ev"]
    include_curves = options.get("curves") or options.get("survey")
    grid_check = options.get("grid_check")
    if grid_check:
        idx = np.unique(np.r_[np.arange(0, len(x), 2), len(x) - 1])
    for row in rows:
        if "density_states_per_ev" not in row:
            continue
        density = row.pop("density_states_per_ev")
        y = np.asarray(density)
        area, center, width = integrate(x, y, options["window_ev"])
        near = integrate(x, y, [-radius, radius])[0]
        missing = []
        if center is None:
            missing.append("window_outside_grid" if area is None else "nonpositive_weight")
        elif width is None:
            missing.append("negative_variance")
        if near is None:
            missing.append("near_fermi_outside_grid")
        row.update(
            states=area, center_ev=center, width_ev=width, near_fermi_states=near,
            negative_density_points=int((y < 0).sum()), missing=missing,
        )
        if grid_check:
            coarse = integrate(x[idx], y[idx], options["window_ev"])
            row["grid_check"] = dict(
                points=len(x), coarse_points=len(idx), independent_convergence_verified=False,
                delta=[
                    float(a - b) if a is not None and b is not None and len(idx) < len(x) else None
                    for a, b in zip((area, center, width), coarse, strict=True)
                ],
                metrics=["states", "center_ev", "width_ev"],
            )
        if options.get("occupied"):
            lo, hi = options["window_ev"]
            row["occupied_states"] = integrate(x, y, [lo, 0])[0] if lo < 0 <= hi else None
        if include_curves:
            info["energy_ev"] = axis
            row["density_states_per_ev"] = density
    return info, rows


def sample_rows(root, sample, options, *, verified=None):
    info, rows = site_dos_curves(root, sample, options, verified=verified)
    return summarize_dos(info, rows, options)


def compare_doscar_xml(root, request, structure, table, options, *, cache):
    """Compare corresponding collinear observations on their native energy grids."""
    from pymatgen.io.vasp.inputs import Poscar

    from chem_compute_vasp.electronic_sources import structure_check

    reference = request["source"]
    projection = options.get("projection")
    if projection and projection["spin_mode"] == "noncollinear":
        raise ValueError("doscar_xml_comparison_requires_collinear")
    if projection and structure is None:
        raise ValueError("doscar_xml_projection_comparison_requires_structure")
    selectors = (
        [{"site": "comparison", "orbital": orbital, "atoms": table["atoms_1based"]}
         for orbital in projection["orbitals"]]
        if projection else [{"site": "comparison", "orbital": "total"}]
    )
    verified = verified_file(root, reference, incremental=cache is not None)

    def compute():
        try:
            info, rows = site_dos_curves(root, reference, {"selections": selectors}, verified=verified)
        except ParseError as exc:
            raise ValueError("doscar_comparison_xml_invalid") from exc
        return json.dumps([info, rows], allow_nan=False)

    key = ["doscar_xml.v6", reference, selectors]
    info, rows = json.loads(cache.get(key, compute) if cache else compute())
    unchanged([verified])
    if len(info["symbols"]) != table["ion_count"]:
        raise ValueError("doscar_xml_atom_count_mismatch")
    if structure is not None:
        check = structure_check(Poscar(structure).get_str().encode(), info, [])
        if check["status"] != "matched":
            raise ValueError("doscar_xml_structure_mismatch")
    if abs(info["fermi_ev"] - table["fermi_ev"]) > 1e-3:
        raise ValueError("doscar_xml_fermi_mismatch")
    channels = ["up", "down", "sum"] if "up" in table["density_states_per_ev"] else ["unpolarized"]
    if channels != info["spin_channels"]:
        raise ValueError("doscar_xml_spin_mismatch")
    return info, rows


def doscar_observation(root, options, *, cache=None):
    import numpy as np

    from chem_compute_vasp.electronic_native import doscar_table

    source = options["source"]
    try:
        lo, hi = options["window_ev"]
        radius = options.get("near_fermi_ev")
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
            raise ValueError("invalid_energy_windows")
        if radius is not None and (not math.isfinite(radius) or radius <= 0):
            raise ValueError("invalid_energy_windows")
        path, stamp = verified_file(root, source, incremental=cache is not None)
        stamps = [(path, stamp)]
        structure_ref = options.get("structure")
        structure = None
        if structure_ref is not None:
            from pymatgen.io.vasp.inputs import Poscar

            structure_path, structure_stamp = verified_file(root, structure_ref, 4_000_000)
            stamps.append((structure_path, structure_stamp))
            poscar = Poscar.from_file(structure_path, check_for_potcar=False, read_velocities=False)
            if not poscar.true_names:
                raise ValueError("doscar_ordered_species_required")
            structure = poscar.structure

        def read():
            table = doscar_table(path, options, structure)
            unchanged(stamps)
            return json.dumps(table, allow_nan=False)

        key = [
            "doscar.v5", path.name, source["source_sha256"].lower(), options.get("projection"),
            structure_ref, bool(options.get("normalization_check")),
        ]
        table = json.loads(cache.get(key, read) if cache else read())
        check = None
        if "compare_xml" in options:
            comparison = options["compare_xml"]
            check_info, check_rows = compare_doscar_xml(root, comparison, structure, table, options, cache=cache)
            xml_axis = np.asarray(check_info["energy_ev"])
            check = {
                "source": comparison["source"], "fermi_ev": check_info["fermi_ev"],
                "method_issues": check_info["method_issues"], "channels": {},
            }
        unchanged(stamps)
        axis = np.asarray(table.pop("energy_ev"))
        curves = table.pop("density_states_per_ev")
        cell = table.pop("_cell_dos", None)
        cumulative = table.pop("_cell_integrated_dos", None)
        integrate = partial(moments, reference_ev=table["fermi_ev"])
        normalization = {}
        result = {}
        for spin, curve in curves.items():
            density = np.asarray(curve)
            area, center, width = integrate(axis, density, [lo, hi])
            magnetic = spin in {"mx", "my", "mz"}
            result[spin] = {
                "states": area, "center_ev": None if magnetic else center,
                "width_ev": None if magnetic else width,
                "near_fermi_states": None if radius is None else integrate(
                    axis, density, [-radius, radius],
                )[0],
                "reason": "window_outside_grid" if area is None else (
                    "signed_spin_component" if magnetic else
                    "nonpositive_weight" if center is None else
                    "negative_variance" if width is None else None
                ),
            }
            if options.get("occupied"):
                result[spin]["below_fermi_window_states"] = (
                    integrate(axis, density, [lo, min(hi, 0)])[0] if lo < 0 else 0.0
                ) if not magnetic and area is not None else None
            if cumulative is not None and not magnetic:
                channel = "scalar" if spin == "charge" else spin
                total_states = integrate(axis, np.asarray(cell[channel]), [lo, hi])[0] if cell else area
                tabulated = None
                if total_states is not None:
                    lower, upper = np.interp([lo, hi], axis, cumulative[channel])
                    tabulated = float(upper - lower)
                normalization[spin] = {
                    "selected_states": area,
                    "total_states": total_states,
                    "tabulated_total_delta_states": tabulated,
                    "dos_minus_tabulated_states": total_states - tabulated if tabulated is not None else None,
                    "selected_fraction_of_total": area / total_states if area is not None and total_states and total_states > 0 else None,
                    "reason": "window_outside_grid" if total_states is None else None,
                }
            if check is not None:
                xml_spin = "unpolarized" if spin == "scalar" else spin
                matches = [row for row in check_rows if row["spin"] == xml_spin and "density_states_per_ev" in row]
                needed = len(options.get("projection", {}).get("orbitals", ["total"]))
                if len(matches) != needed:
                    check["channels"][spin] = {"status": "unavailable", "reason": "xml_projection_unavailable"}
                    continue
                xml_density = np.sum([row["density_states_per_ev"] for row in matches], axis=0)
                xml_states = moments(xml_axis, xml_density, [lo, hi], reference_ev=check["fermi_ev"])[0]
                check["channels"][spin] = {
                    "status": "compared" if area is not None and xml_states is not None else "unavailable",
                    "reason": None if area is not None and xml_states is not None else "common_window_uncovered",
                    "xml_states": xml_states, "doscar_states": area,
                    "doscar_minus_xml_states": area - xml_states if area is not None and xml_states is not None else None,
                }
    except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        return {"status": "blocked", "reason": str(exc)[:180], "source": source}
    output = {
        "status": "partial" if any(channel["states"] is None for channel in result.values()) else "ok",
        "source": source, "structure": structure_ref, "same_run_verified": False,
        "reference": "E-E_F (DOSCAR header)", "window_ev": [lo, hi], "near_fermi_ev": radius,
        "unit": "states/eV", "channels": result, "disk_hits": cache.hits if cache else 0,
        "projection": options.get("projection"), "scientifically_qualified": False, **table,
    }
    if options.get("curves"):
        output.update(energy_ev=axis.tolist(), density_states_per_ev=curves)
    if cumulative is not None:
        output["normalization_check"] = {
            "unit": "states", "channels": normalization,
            "scope": "selected_projection" if options.get("projection") else "cell",
            "signed_components_have_no_total_dos_denominator": any(spin in curves for spin in ("mx", "my", "mz")),
        }
    if check is not None:
        output["xml_comparison"] = check
        if any(channel["status"] == "unavailable" for channel in check["channels"].values()):
            output["status"] = "partial"
    return output


def procar_xml_comparison(root, options, native, *, cache=None):
    import numpy as np

    from chem_compute_vasp.electronic_bands import read_band_run, scf_reference, spinor_axis

    reference = options["compare_xml"]["source"]
    include_cartesian = options["compare_xml"].get("include_cartesian_magnetization", False)
    if include_cartesian and not options.get("noncollinear"):
        raise ValueError("cartesian_magnetization_requires_noncollinear")
    path, stamp = verified_file(root, reference, incremental=cache is not None)
    parent = options["compare_xml"].get("scf")
    stamps = [(path, stamp)]
    if parent:
        parent_path, parent_stamp = verified_file(root, parent, incremental=cache is not None)
        stamps.append((parent_path, parent_stamp))
    if not path.name.lower().removesuffix(".gz").endswith(".xml"):
        raise ValueError("vasprun_xml_required")
    selection = {
        "atom": options["atom"], "orbital": options["orbital"],
        "kpoints_1based": native["kpoints_1based"], "bands_1based": native["bands_1based"],
    }

    def read():
        request = {**selection, **{k: set(selection[k]) for k in ("kpoints_1based", "bands_1based")}}
        try:
            run = read_band_run(path, request, fermi_only=True)
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise ValueError("compressed_xml_corrupt_or_truncated") from exc
        except ParseError as exc:
            raise ValueError("procar_comparison_xml_invalid") from exc
        params = run.parameters
        nk, nb, ni = len(run.actual_kpoints), params.get("NBANDS"), len(run.atomic_symbols)
        if native["dimensions"] != {"kpoints": nk, "bands": nb, "ions": ni}:
            raise ValueError("procar_xml_dimension_mismatch")
        spinor = bool(params.get("LSORBIT") or params.get("LNONCOLLINEAR"))
        if spinor != bool(options.get("noncollinear")):
            raise ValueError("procar_xml_spin_mismatch")
        if not spinor and params.get("ISPIN") not in (1, 2):
            raise ValueError("procar_xml_spin_unavailable")
        spin_ids = [1, -1] if not spinor and params.get("ISPIN") == 2 else [1]
        values = sorted((run.eigenvalues or {}).items(), key=lambda item: -int(item[0]))
        if [int(spin) for spin, _ in values] != spin_ids:
            raise ValueError("procar_xml_eigenvalues_unavailable")
        labels = ["up", "down"] if len(spin_ids) == 2 else ["noncollinear" if spinor else "unpolarized"]
        kp, bp = selection["kpoints_1based"], selection["bands_1based"]
        k = np.asarray(kp) - 1
        b = np.asarray(bp) - 1
        channels = {}
        for s, (label, (_, table)) in enumerate(zip(labels, values, strict=True), 1):
            if table.shape != (nk, nb, 2):
                raise ValueError("procar_xml_eigenvalues_unavailable")
            states = table[np.ix_(k, b)]
            if not np.isfinite(states).all():
                raise ValueError("procar_xml_eigenvalues_unavailable")
            evidence = {"energy_ev": states[:, :, 0].tolist(), "occupation": states[:, :, 1].tolist()}
            if not run.projection_error:
                axes = ("weight", "mx", "my", "mz") if spinor else ("weight",)
                for projection, axis in enumerate(axes, s):
                    part = [[run.weights.get((projection, ki, bi)) for bi in bp] for ki in kp]
                    if all(v is not None for row in part for v in row):
                        evidence[axis] = part
            channels[label] = evidence
        try:
            saxis = spinor_axis(run) if spinor else None
        except ValueError as exc:
            raise ValueError(f"procar_xml_{exc}") from exc
        fermi = scf_reference(run, dict(parent, path=str(parent_path))) if parent else run.efermi
        unchanged(stamps)
        return json.dumps({
            "channels": channels, "kpoints": np.asarray(run.actual_kpoints)[k].tolist(),
            "k_weights": np.asarray(run.actual_kpoints_weights)[k].tolist(),
            "fermi_ev": fermi, "xml_fermi_ev": run.efermi, "projection_error": run.projection_error,
            "saxis": saxis, "fixed_density": params.get("ICHARG", 0) >= 10,
        }, allow_nan=False)

    key = [
        "procar_xml.v5", reference["source_sha256"].lower(), selection, native["dimensions"],
        options.get("noncollinear", False), parent["source_sha256"].lower() if parent else None,
    ]
    xml = json.loads(cache.get(key, read) if cache else read())
    unchanged(stamps)
    if xml["fermi_ev"] is None or abs(xml["fermi_ev"] - options["fermi_ev"]) > 1e-3:
        raise ValueError("procar_xml_fermi_mismatch")
    delta = np.asarray(native["kpoints_fractional"]) - np.asarray(xml["kpoints"])
    if not np.allclose(delta, np.rint(delta), atol=1e-6, rtol=0):
        raise ValueError("procar_xml_kpoint_mismatch")
    if not np.allclose(native["k_weights"], xml["k_weights"], atol=1e-6, rtol=0):
        raise ValueError("procar_xml_kpoint_weight_mismatch")
    if native["channels"].keys() != xml["channels"].keys():
        raise ValueError("procar_xml_spin_mismatch")
    comparisons = {}
    # VASP writes eigenvalue rows to four decimals in vasprun.xml and
    # eight in PROCAR. Bound the two independent rounding errors.
    xml_rounding = 0.5e-4
    procar_rounding = 0.5e-8 + 1e-12
    for spin in (options["spin"],) if "spin" in options else native["channels"]:
        # Only a scalar ISPIN=1 state represents two spins. XML stores a
        # filling per spin, PROCAR reports their sum. Keep raw channels intact.
        factor = 2 if spin == "unpolarized" else 1
        observed = dict(native["channels"][spin])
        observed.update(observed.pop("projected_magnetization", {}))
        rows = xml["channels"][spin]
        comparisons[spin] = {}
        for name, values in observed.items():
            scale = factor if name == "occupation" else 1
            error = None
            if name in rows:
                reference_values = np.asarray(rows[name])
                if scale != 1:
                    reference_values = reference_values * scale
                error = float(np.max(np.abs(np.asarray(values) - reference_values)))
            limit = xml_rounding * scale + procar_rounding if name in ("energy_ev", "occupation") else 5.1e-4
            comparisons[spin][name] = {
                "status": "unavailable" if error is None else "matched" if error <= limit else "mismatch",
                "maximum_absolute_difference": error, "tolerance": limit,
                **({"xml_to_procar_factor": scale} if name == "occupation" else {}),
                **({"reason": xml["projection_error"] or "xml_projection_unavailable"} if error is None else {}),
            }
    result = {
        "source": reference, "channels": comparisons, "fermi_ev": xml["fermi_ev"],
        "xml_fermi_ev": xml["xml_fermi_ev"],
        "fermi_reference_status": (
            "matched_static_scf" if parent else "fixed_density_fermi_unverified" if xml["fixed_density"]
            else "matched_reported_xml"
        ),
        **({"scf_source": parent} if parent else {}),
        "saxis_xml": xml["saxis"], "fixed_density": xml["fixed_density"],
        "same_run_verified": False,
    }
    if include_cartesian:
        from scipy.spatial.transform import Rotation

        channel = xml["channels"]["noncollinear"]
        axes = ("mx", "my", "mz")
        if xml["saxis"] is None:
            result["cartesian_magnetization"] = {"status": "unavailable", "reason": "xml_saxis_missing"}
        elif not all(name in channel for name in axes):
            result["cartesian_magnetization"] = {"status": "unavailable", "reason": "xml_spinor_components_missing"}
        else:
            scale = max(map(abs, xml["saxis"]))
            sx, sy, sz = (value / scale for value in xml["saxis"])
            xy = math.hypot(sx, sy)
            alpha = math.atan2(sy, sx) if xy else 0
            beta = math.atan2(xy, sz)
            rotation = Rotation.from_euler("ZY", [alpha, beta])
            def rotate(components):
                vectors = np.stack([components[name] for name in axes], axis=-1)
                return rotation.apply(vectors.reshape(-1, 3)).reshape(vectors.shape)

            converted = rotate(channel)
            result["cartesian_magnetization"] = {
                "status": "converted", "source": "vasprun.xml",
                "axis_order": ["kpoint", "band", "cartesian_component"], "values": converted.tolist(),
            }
            if all(value["status"] == "matched" for value in comparisons["noncollinear"].values()):
                native_components = native["channels"]["noncollinear"]["projected_magnetization"]
                mapped = rotate(native_components)
                result["native_cartesian_magnetization"] = {
                    "status": "mapped_against_xml_selection",
                    "values": mapped.tolist(),
                    "axis_order": ["kpoint", "band", "cartesian_component"],
                    "max_vector_difference": float(np.linalg.norm(mapped - converted, axis=-1).max()),
                }
            else:
                result["native_cartesian_magnetization"] = {
                    "status": "unavailable", "reason": "native_xml_selection_mismatch",
                }
    return result


def projected_bands(path, options, *, stamp, cache=None, root=None):
    from chem_compute_vasp.electronic_native import procar_table

    fermi = options["fermi_ev"]
    if not math.isfinite(fermi):
        raise ValueError("procar_fermi_required")

    def read():
        data = procar_table(path, options)
        unchanged([(path, stamp)])
        return json.dumps(data, allow_nan=False)

    selection = {
        name: options[name] for name in ("atom", "orbital", "kpoints_1based", "bands_1based", "noncollinear")
        if name in options
    }
    key = ["procar.v2", path.name, options["source"]["source_sha256"], selection]
    data = json.loads(cache.get(key, read) if cache else read())
    channels = data["channels"]
    if "spin" in options:
        if options.get("noncollinear"):
            raise ValueError("procar_noncollinear_spin_filter_unavailable")
        spin = options["spin"]
        if spin not in channels:
            raise ValueError("procar_spin_unavailable")
    if "compare_xml" in options:
        comparison = procar_xml_comparison(root, options, data, cache=cache)
        data["xml_comparison"] = comparison
        if comparison["fermi_reference_status"] == "fixed_density_fermi_unverified" or (
            comparison.get("cartesian_magnetization", {}).get("status") == "unavailable"
        ) or any(
            value["status"] != "matched" for channel in comparison["channels"].values() for value in channel.values()
        ):
            data["status"] = "partial"
    if "spin" in options:
        data["channels"] = channels = {spin: channels[spin]}
    for channel in channels.values():
        channel["energy_ev"] = [[energy - fermi for energy in row] for row in channel["energy_ev"]]
    data.update(reference="E minus supplied Fermi level", axes=["kpoint", "band"])
    if cache:
        data["disk_hits"] = cache.hits
    return data


def field_observation(path, options, *, stamp=None, cache=None):
    import numpy as np

    from chem_compute_vasp.electronic_field import grid_sections, open_grid, read_grid_header

    if path.name == "DDEC6_even_tempered_net_atomic_charges.xyz":
        if "components" in options:
            raise ValueError("components_require_volumetric_grid")
        lines = path.read_text().splitlines()
        n = int(lines[0])
        atoms = []
        for i, line in enumerate(lines[2 : 2 + n], 1):
            symbol, x, y, z, q = line.split()
            position = list(map(float, (x, y, z)))
            charge = float(q)
            if not all(map(math.isfinite, [*position, charge])):
                raise ValueError("nonfinite_ddec_atom")
            atoms.append(
                {
                    "index": i,
                    "symbol": symbol,
                    "xyz_angstrom": position,
                    "net_charge_e": charge,
                }
            )
        if n < 1 or len(atoms) != n:
            raise ValueError("incomplete_ddec")
        return {"atoms": atoms, "total_net_charge_e": math.fsum(a["net_charge_e"] for a in atoms)}
    name = path.name.removesuffix(".gz")
    charge = name in {"CHGCAR", "CHGDIFF", "AECCAR0", "AECCAR2"}
    if not charge and name not in {"LOCPOT", "ELFCAR"}:
        raise ValueError("unsupported_field")
    component = options.get("component", "total")
    multi = "components" in options
    if multi and ({"component", "vacuum_fraction", "fermi_ev"} & options.keys()):
        raise ValueError("choose_single_field_or_components")
    requested = sorted(options["components"]) if multi else [component]
    axis_name = options.get("axis", "c")
    axis = "abc".index(axis_name)
    slice_index = options.get("slice_index_0based")
    def reduce():
        with open_grid(path) as stream:
            structure, shape = read_grid_header(stream)
            sections, count = grid_sections(
                stream, shape, axis, slice_index, requested,
                field="charge" if charge else "elf" if name == "ELFCAR" else "potential",
            )
        if stamp is not None:
            unchanged([(path, stamp)])
        return {
            "shape": list(shape), "sections": sections, "count": count,
            "lattice": structure.lattice.matrix.tolist(), "volume": structure.volume,
        }

    if cache is None:
        reduced = reduce()
    else:
        key = ["field_sections.v2", name, options["source"]["source_sha256"].lower(), axis, slice_index, requested]
        reduced = json.loads(cache.get(key, lambda: json.dumps(reduce(), allow_nan=False)))
    shape = reduced["shape"]
    count = reduced["count"]
    frac = np.arange(shape[axis]) / shape[axis]
    lattice = np.asarray(reduced["lattice"])
    axes = [i for i in range(3) if i != axis]
    normal = np.cross(*lattice[axes])
    normal /= np.linalg.norm(normal)
    if normal @ lattice[axis] < 0:
        normal = -normal
    result = {
        "shape": list(shape),
        "axis": axis_name,
        "fractional_axis": frac.tolist(),
        "normal_cartesian": normal.tolist(),
        "period_normal_angstrom": float(normal @ lattice[axis]),
        "lattice_angstrom": lattice.tolist(),
        "component_count": count,
        "unit": "dimensionless",
    }
    if axis_name == "c":
        result["fractional_c"] = result["fractional_axis"]
    def selected_section(section, component_name):
        profile = np.asarray(section["profile"])
        plane = section["plane"]
        details = {"unit": "dimensionless"}
        if charge:
            if component_name == "total":
                details.update(integral_e=float(profile.mean()), unit="e/angstrom^3")
            else:
                details.update(integral_mu_b=float(profile.mean()), unit="mu_B/angstrom^3")
            profile = profile / reduced["volume"]
            if plane is not None:
                plane = (np.asarray(plane) / reduced["volume"]).tolist()
        if name == "LOCPOT":
            details["unit"] = "eV"
        details["planar_average"] = profile.tolist()
        if plane is not None:
            details["slice"] = {
                "index_0based": slice_index, "fractional_axis": float(frac[slice_index]),
                "axes": ["abc"[i] for i in axes], "values": plane,
            }
        return details

    sections = reduced["sections"]
    if multi:
        result["component_results"] = {
            name: selected_section(sections[name], name) if name in sections else {"reason": "component_unavailable"}
            for name in options["components"]
        }
        if not sections:
            raise ValueError("component_unavailable")
        if len(sections) != len(requested):
            result["status"] = "partial"
        if cache is not None:
            result["disk_hits"] = cache.hits
        if name == "CHGDIFF":
            result["derivation_verified"] = False
        result.pop("unit")
        return result
    if component not in sections:
        raise ValueError("component_unavailable")
    result["component"] = component
    result.update(selected_section(sections[component], component))
    if charge:
        if name == "CHGDIFF":
            result["derivation_verified"] = False
        if component != "total":
            # Keep the existing scalar alias. The signed magnetization integral is in mu_B.
            result["integral_e"] = result["integral_mu_b"]
    if name == "LOCPOT":
        result.update(unit="eV")
        if "vacuum_fraction" in options or "fermi_ev" in options:
            if "vacuum_fraction" not in options or "fermi_ev" not in options or axis_name != "c":
                raise ValueError("work_function_requires_c_axis_window_and_fermi")
            lo, hi = options["vacuum_fraction"]
            points = np.asarray(result["planar_average"])[(frac >= lo) & (frac < hi)]
            if not 0 <= lo < hi <= 1 or len(points) < 2 or count != 1:
                raise ValueError("scalar_vacuum_window_requires_two_planes")
            vacuum = float(points.mean())
            result.update(
                vacuum_ev=vacuum,
                window_range_ev=float(np.ptp(points)),
                work_function_ev=vacuum - options["fermi_ev"],
                plateau_verified=False,
            )
    if cache is not None:
        result["disk_hits"] = cache.hits
    return result


def observation(root, options, *, bands, cache=None):
    import json

    sample = options["source"]
    try:
        path, stamp = verified_file(
            root, sample, 512_000_000 if not bands else 128_000_000, incremental=cache is not None,
        )
        result = (
            projected_bands(path, options, stamp=stamp, cache=cache, root=root)
            if bands else field_observation(path, options, stamp=stamp, cache=cache)
        )
        unchanged([(path, stamp)])
        json.dumps(result, allow_nan=False)
    except Exception as exc:
        return {"status": "blocked", "source": sample, "reason": str(exc)[:300]}
    return {"status": "ok", "scientifically_qualified": False, **options, **result}


def feature_matrix(samples, rows, selections, sources, errors, combined):
    """Keep missing samples and spin channels aligned without imputation."""
    metrics = ("states", "center_ev", "width_ev", "near_fermi_states")
    lookup = {(r["id"], r["site"], r["orbital"], r["spin"]): r for r in rows}
    spins = [
        s
        for s in ("unpolarized", "up", "down", "sum")
        if any(s in src["spin_channels"] for src in sources)
    ]
    verified = {src["id"]: src for src in sources}
    resolved = {}
    channel = {}
    for src in sources:
        key = src["id"]
        channel[key] = src["spin_channels"][-1]
        resolved[key] = list({
            (r["site"], r["orbital"]): {
                "site": r["site"],
                "orbital": r["orbital"],
                "atoms": r["atoms"],
                "species": r["species"],
            }
            for r in rows
            if r["id"] == key and r["spin"] and not r.get("projection_error")
        }.values())
    if combined:
        spins = ["combined"]
        for r in rows:
            if r["spin"] == channel[r["id"]]:
                lookup[r["id"], r["site"], r["orbital"], "combined"] = r
    failures = {err["id"]: err["reason"] for err in errors}

    def reason(key, a, b, c, d):
        if key in failures:
            return failures[key]
        if not combined and c not in verified[key]["spin_channels"]:
            return "spin_not_applicable"
        row = lookup.get((key, a, b, c))
        if row is None:
            return lookup[key, a, b, None]["missing"][0]
        if row.get("projection_error"):
            return row["projection_error"]
        if row[d] is not None:
            return None
        return "near_fermi_outside_grid" if d == "near_fermi_states" else row["missing"][0]

    columns = [
        (sel["site"], sel["orbital"], s, m) for sel in selections for s in spins for m in metrics
    ]
    return {
        "samples": [item["id"] for item in samples],
        "columns": [
            dict(site=a, orbital=b, spin=c, metric=d, unit="eV" if d.endswith("_ev") else "states")
            for a, b, c, d in columns
        ],
        "provenance": [
            {
                **item,
                "resolved_sites": resolved.get(item["id"], []),
                "matrix_channel": channel.get(item["id"]) if combined else "resolved",
                "task_id_verified": False,
                **{
                    k: verified.get(item["id"], {}).get(k)
                    for k in ("version", "method", "electronic_converged", "ionic_converged")
                },
                "fermi_ev": verified.get(item["id"], {}).get("fermi_ev"),
                "source_verified": item["id"] in verified,
                "source_error": failures.get(item["id"]),
            }
            for item in samples
        ],
        "missing_reasons": [[reason(item["id"], *col) for col in columns] for item in samples],
        "values": [
            [lookup.get((item["id"], a, b, c), {}).get(d) for a, b, c, d in columns]
            for item in samples
        ],
        "imputed": False,
        "method_compatibility_verified": False,
    }


def ml_export(matrix):
    """A feature-only CSV for joining labels by sample ID, never a training manifest."""
    import csv
    import io
    import json
    from urllib.parse import quote

    metadata = ["sample_id", "task_id", "source_sha256"]
    reasons = []
    if not matrix["method_compatibility_verified"]:
        reasons.append("method_" + matrix["compatibility"]["status"])
    if any(v is None or not math.isfinite(v) for row in matrix["values"] for v in row):
        reasons.append("incomplete_features")
    for src in matrix["provenance"]:
        for field in ("electronic_converged", "ionic_converged"):
            if src.get(field) is not True:
                reasons.append(f"{src['id']}:{field}_unconfirmed")
        if any(not s.strip() or s.strip() != s for s in (src["id"], src.get("task_id", ""))):
            reasons.append(f"{src['id']}:invalid_identity")
    names = []
    units = {}
    recipe = {
        k: matrix[k]
        for k in (
            "reference",
            "normalization",
            "window_ev",
            "near_fermi_ev",
            "width",
            "selections",
            "columns",
        )
    }
    digest = hashlib.sha256(
        json.dumps(recipe, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    for col in matrix["columns"]:
        name = "dos." + ".".join(
            quote(col[k], safe="").replace(".", "%2E")
            for k in ("site", "orbital", "spin", "metric")
        )
        names.append(name)
        units[name] = col["unit"]
    content = None
    if not reasons:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(metadata + names)
        for src, row in zip(matrix["provenance"], matrix["values"], strict=True):
            writer.writerow([src["id"], src["task_id"], src["source_sha256"], *row])
        content = stream.getvalue()
    return {
        "status": "blocked" if reasons else "features_only",
        "training_ready": False,
        "blockers": reasons,
        "feature_columns": names,
        "feature_units": units,
        "excluded_columns": metadata,
        "recipe_sha256": digest,
        "csv": content,
        "sha256": hashlib.sha256(content.encode()).hexdigest() if content else None,
        "required_before_training": [
            "task_identity_check",
            "target_column_and_units",
            "group_columns",
            "split_column",
            "leakage_review",
        ],
    }


cache_activity = local()


@lru_cache(maxsize=32)
def cached_rows(root, sample_json, recipe_json, verified):
    cache_activity.dos_hit = False
    return json.dumps(
        sample_rows(root, json.loads(sample_json), json.loads(recipe_json), verified=verified),
        allow_nan=False,
    )


def dos_batch(root: Path, options: dict, *, reuse=None, cache=None) -> dict[str, Any]:
    lo, hi = options["window_ev"]
    radius = options["near_fermi_ev"]
    attachments = {s["id"]: s["evidence"] for s in options["samples"] if "evidence" in s}
    samples = [{k: v for k, v in s.items() if k != "evidence"} for s in options["samples"]]
    if any(sel.get("mapped") and "atoms" in sel for sel in options["selections"]):
        raise ValueError("ambiguous_atom_mapping")
    if not all(map(math.isfinite, (lo, hi, radius))) or lo >= hi or radius <= 0:
        raise ValueError("invalid_energy_windows")
    for items, key in ((samples, "id"), (options["selections"], "site")):
        keys = [(item[key], item.get("orbital")) for item in items]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("duplicate_or_empty_selection")
    rows, sources, errors = [], [], []
    points = 0

    def load_one(sample):
        try:
            if not cache and (reuse is None or options.get("curves")):
                info, records = sample_rows(root, sample, options)
            else:
                verified = verified_file(
                    root, sample, incremental=cache is not None or options.get("incremental", False)
                )
                recipe = {k: options[k] for k in ("window_ev", "near_fermi_ev", "selections")}
                recipe["occupied"] = options.get("occupied", False)
                for flag in ("survey", "curves"):
                    if options.get(flag):
                        recipe[flag] = True
                if options.get("grid_check"):
                    recipe["grid_check"] = True
                if options.get("energy"):
                    recipe["energy"] = True
                cache_activity.dos_hit = True
                physical = {
                    "id": "", "path": verified[0].name,
                    "source_sha256": sample["source_sha256"].lower(),
                    **({"site_atoms": sample["site_atoms"]} if "site_atoms" in sample else {}),
                }
                format_name = "xml.gz" if physical["path"].lower().endswith(".xml.gz") else verified[0].suffix.lower()
                physical_key = [format_name, physical["source_sha256"], physical.get("site_atoms")]

                def compute():
                    if cache:
                        context = {"energy": bool(recipe.get("energy"))}

                        def read_missing(selections):
                            cache_activity.dos_hit = False
                            source, records = site_dos_curves(
                                root, physical, dict(context, selections=selections), verified=verified
                            )
                            by_selection = defaultdict(list)
                            for record in records:
                                by_selection[record["site"], record["orbital"]].append(record)
                            return source, by_selection

                        source, records = cache.selections(
                            ["dos_curves.v12", physical_key, context], recipe["selections"], read_missing
                        )
                        return json.dumps(summarize_dos(source, records, recipe), allow_nan=False)
                    return cached_rows(
                        root,
                        json.dumps(sample, sort_keys=True),
                        json.dumps(recipe, sort_keys=True),
                        verified,
                    )

                info, records = json.loads(
                    cache.get(["dos.v20", physical_key, recipe], compute) if cache else compute()
                )
                unchanged([verified])
                if cache:
                    info.update(sample)
                    for record in records:
                        record.update(id=sample["id"], source_sha256=sample["source_sha256"])
                if reuse is not None and cache_activity.dos_hit:
                    reuse.append(sample["id"])
            return info, records, None
        except Exception as exc:
            return None, None, {**sample, "reason": str(exc)[:300], "type": type(exc).__name__}

    for info, records, error in ordered_map(
        load_one, samples, options.get("workers", 1), options.get("chunk_size")
    ):
        if error:
            errors.append(error)
            continue
        points += sum(len(r.get("density_states_per_ev", ())) for r in records)
        if points > 100000 and options.get("curves"):
            raise ValueError("curve_limit_reduce_batch_or_disable_curves")
        sources.append(info)
        rows.extend(records)
    partial = errors or any(r["missing"] for r in rows)
    result = {
        "schema_version": "vasp.dos.descriptors.v1",
        "status": "blocked" if not any(r["spin"] for r in rows) else "partial" if partial else "ok",
        "reference": "E-E_F per sample",
        "normalization": "cell or sum of selected atoms",
        "width": "weighted standard deviation",
        "window_ev": [lo, hi],
        "near_fermi_ev": [-radius, radius],
        "sources": sources,
        "rows": rows,
        "errors": errors,
        "scientifically_qualified": False,
    }
    result["compatibility"] = compare_methods(samples, sources, errors, rows)
    if attachments:
        by_id = {s["id"]: s for s in sources}
        checks = {
            key: check_sources(
                root,
                by_id.get(key),
                [r for r in rows if r["id"] == key],
                ref,
                incremental=options.get("incremental", False),
            )
            for key, ref in attachments.items()
        }
        result["source_checks"] = checks
        if any(c["status"] != "matched" for c in checks.values()) and result["status"] == "ok":
            result["status"] = "partial"
    combined = options.get("matrix_spin") == "combined"
    if options.get("feature_matrix"):
        result["feature_matrix"] = _matrix(
            result,
            samples,
            rows,
            options["selections"],
            sources,
            errors,
            combined,
            result["compatibility"],
        )
    if options.get("comparable_subsets"):
        result["comparable_subsets"] = _subsets(result, samples, options["selections"], combined)
    return result


def _matrix(result, samples, rows, selections, sources, errors, combined, compatibility):
    matrix = feature_matrix(
        samples,
        rows,
        selections,
        sources,
        errors,
        combined,
    )
    matrix.update(
        {
            k: result[k]
            for k in ("reference", "normalization", "width", "window_ev", "near_fermi_ev")
        }
    )
    matrix["selections"] = selections
    matrix["compatibility"] = compatibility
    matrix["method_compatibility_verified"] = compatibility["status"] == "compatible"
    matrix["training_ready"] = False
    matrix["ml_export"] = ml_export(matrix)
    if any(
        c["status"] != "matched"
        for key, c in result.get("source_checks", {}).items()
        if key in matrix["samples"]
    ):
        export = matrix["ml_export"]
        export.update(status="blocked", csv=None, sha256=None)
        export["blockers"].append("source_check_failed")
    return matrix


def _subsets(result, samples, selections, combined):
    """Partition before export. Never erase batch-wide task or source conflicts."""
    groups = []
    sources = {s["id"]: s for s in result["sources"]}
    for sample in sorted(samples, key=lambda s: s["id"]):
        key = sample["id"]
        if key not in sources:
            continue  # retained in top-level errors
        src = sources[key]
        rows = [r for r in result["rows"] if r["id"] == key]
        missing = [
            {k: r[k] for k in ("id", "site", "orbital", "spin", "missing")}
            for r in rows
            if r["missing"]
        ]
        usable = [
            s
            for s in selections
            if not any(r["site"] == s["site"] and r["orbital"] == s["orbital"] for r in missing)
        ]
        if not usable:
            usable = selections
        keep = [
            r
            for r in rows
            if any(r["site"] == s["site"] and r["orbital"] == s["orbital"] for s in usable)
        ]
        issues = [
            v
            for v in result["compatibility"]["issues"].get(key, [])
            if v != "projection_unavailable"
        ]
        if result.get("source_checks", {}).get(key, {}).get("status", "matched") != "matched":
            issues.append("source_check_failed")
        if not (src["electronic_converged"] and src["ionic_converged"]):
            issues.append("convergence_unconfirmed")
        for group in groups:
            if issues or group["issues"] or usable != group["selections"]:
                continue
            check = compare_methods(
                group["samples"] + [sample], group["sources"] + [src], [], group["rows"] + keep
            )
            if check["status"] == "compatible":
                break
        else:
            group = dict(
                samples=[], sources=[], rows=[], excluded=[], issues=issues, selections=usable
            )
            groups.append(group)
        group["samples"].append(sample)
        group["sources"].append(src)
        group["rows"].extend(keep)
        group["excluded"].extend(missing)
    output = []
    for g in groups:
        check = compare_methods(g["samples"], g["sources"], [], g["rows"])
        matrix = _matrix(
            result, g["samples"], g["rows"], g["selections"], g["sources"], [], combined, check
        )
        binding = dict(
            provenance=matrix["provenance"],
            potentials=[s["potential_titles"] for s in g["sources"]],
            recipe=matrix["ml_export"]["recipe_sha256"],
            csv=matrix["ml_export"]["sha256"],
        )
        digest = hashlib.sha256(
            json.dumps(binding, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        output.append(
            dict(
                binding_sha256=digest,
                feature_matrix=matrix,
                excluded=g["excluded"],
                issues=g["issues"],
            )
        )
    return output
