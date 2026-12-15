"""Local, source-bound VASP observations. No implicit cross-run alignment."""

import hashlib
import math
from pathlib import Path
from typing import Any

from chem_compute_vasp import dos


def checked_path(root: Path, sample: dict, limit: int = 128_000_000) -> Path:
    path = (root / sample["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("missing_or_oversized_local_file")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sample["source_sha256"].lower():
            raise ValueError("source_hash_mismatch")
    return path


def moments(x, y, window):
    """Integrate the piecewise linear interpolant exactly through second order."""
    import numpy as np

    lo, hi = window
    if lo < x[0] or hi > x[-1]:
        return None, None, None
    knots = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    # Two-point Gauss quadrature integrates cubic polynomials exactly.
    half = np.diff(knots) / 2
    mid = knots[:-1] + half
    nodes = np.concatenate([mid - half / math.sqrt(3), mid + half / math.sqrt(3)])
    weights = np.tile(half, 2) * np.interp(nodes, x, y)
    area = float(weights.sum())
    if area <= 0:
        return area, None, None
    center = float(weights @ nodes / area)
    variance = float(weights @ ((nodes - center) ** 2) / area)
    return area, center, math.sqrt(variance) if variance >= 0 else None


def projected(run, selection, spin):
    import numpy as np

    symbols = run.atomic_symbols
    element = selection.get("element")
    ids = selection.get(
        "atoms", [i for i, s in enumerate(symbols, 1) if not element or s == element]
    )
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(i < 1 or i > len(symbols) or (element and symbols[i - 1] != element) for i in ids)
    ):
        raise ValueError("site_selection_mismatch")
    orbital = selection["orbital"]
    if orbital == "total":
        if element or "atoms" in selection:
            raise ValueError("total_is_cell_only")
        return [], np.asarray(run.tdos.densities[spin], float)
    if not run.pdos or len(run.pdos) != len(symbols):
        raise ValueError("projection_missing")
    values = []
    for i in ids:
        channels = [
            v
            for k, v in run.pdos[i - 1].items()
            if k.name == orbital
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


def sample_rows(root, sample, options):
    import numpy as np

    path = checked_path(root, sample)
    if path.suffix.lower() != ".xml":
        raise ValueError("vasprun_xml_required")
    run = dos._load_vasprun(path)
    checked_path(root, sample)
    params = run.parameters
    if params.get("LSORBIT") or params.get("LNONCOLLINEAR"):
        raise ValueError("noncollinear_not_supported")
    if getattr(run, "dos_has_errors", False) or run.tdos is None:
        raise ValueError("invalid_dos")
    spins = sorted(run.tdos.densities, key=int, reverse=True)
    if list(map(int, spins)) != ([1, -1] if params.get("ISPIN") == 2 else [1]):
        raise ValueError("spin_mismatch")
    x = np.asarray(run.tdos.energies, float) - float(run.efermi)
    if not 2 <= len(x) <= 10000 or not np.isfinite(x).all() or not (np.diff(x) > 0).all():
        raise ValueError("invalid_grid")
    info = {
        **sample,
        "fermi_ev": float(run.efermi),
        "version": getattr(run, "vasp_version", None),
        "electronic_converged": getattr(run, "converged_electronic", None),
        "ionic_converged": getattr(run, "converged_ionic", None),
        "method": {
            k: params.get(k)
            for k in (
                "ISPIN",
                "LORBIT",
                "ISMEAR",
                "SIGMA",
                "ENCUT",
                "GGA",
                "METAGGA",
                "LDAU",
                "LHFCALC",
            )
        },
        "symbols": run.atomic_symbols,
        "fractional": run.final_structure.frac_coords.tolist(),
        "lattice_angstrom": run.final_structure.lattice.matrix.tolist(),
        "grid_ev": [float(x[0]), float(x[-1]), len(x)],
    }
    rows = []
    radius = options["near_fermi_ev"]
    for selection in options["selections"]:
        base = {"id": sample["id"], "source_sha256": sample["source_sha256"], **selection}
        try:
            curves = {}
            for spin in spins:
                ids, y = projected(run, selection, spin)
                if y.shape != x.shape or not np.isfinite(y).all():
                    raise ValueError("invalid_density")
                if len(spins) == 2:
                    curves["up" if int(spin) == 1 else "down"] = y
                else:
                    curves["unpolarized"] = y
            if len(spins) == 2:
                curves["sum"] = curves["up"] + curves["down"]
        except ValueError as exc:
            rows.append(
                {
                    **base,
                    "spin": None,
                    "missing": [str(exc)],
                    "states": None,
                    "center_ev": None,
                    "width_ev": None,
                    "near_fermi_states": None,
                }
            )
            continue
        for name, y in curves.items():
            area, center, width = moments(x, y, options["window_ev"])
            near = moments(x, y, [-radius, radius])[0]
            missing = []
            if center is None:
                missing.append("window_outside_grid" if area is None else "nonpositive_weight")
            elif width is None:
                missing.append("negative_variance")
            if near is None:
                missing.append("near_fermi_outside_grid")
            row = {
                **base,
                "atoms": ids,
                "spin": name,
                "states": area,
                "negative_density_points": int((y < 0).sum()),
                "center_ev": center,
                "width_ev": width,
                "near_fermi_states": near,
                "missing": missing,
            }
            if options.get("curves"):
                info["energy_ev"] = x.tolist()
                row["density_states_per_ev"] = y.tolist()
            rows.append(row)
    return info, rows


def dos_batch(root: Path, options: dict) -> dict[str, Any]:
    lo, hi = options["window_ev"]
    radius = options["near_fermi_ev"]
    samples = options["samples"]
    if not all(map(math.isfinite, (lo, hi, radius))) or lo >= hi or radius <= 0:
        raise ValueError("invalid_energy_windows")
    for items, key in ((samples, "id"), (options["selections"], "site")):
        keys = [(item[key], item.get("orbital")) for item in items]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("duplicate_or_empty_selection")
    rows, sources, errors = [], [], []
    points = 0
    for sample in samples:
        try:
            info, records = sample_rows(root, sample, options)
        except Exception as exc:
            errors.append({**sample, "reason": str(exc)[:300], "type": type(exc).__name__})
            continue
        points += sum(len(r.get("density_states_per_ev", ())) for r in records)
        if points > 100000:
            raise ValueError("curve_limit_reduce_batch_or_disable_curves")
        sources.append(info)
        rows.extend(records)
    partial = errors or any(r["missing"] for r in rows)
    return {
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
