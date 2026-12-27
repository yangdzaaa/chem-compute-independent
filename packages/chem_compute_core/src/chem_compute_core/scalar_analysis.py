"""Affine-grid sampling, arithmetic, integration and meshes for portable hosts.

Corresponds to Ester Studio 2.2.3 grid-processing operations. Calculations use
the complete selected scalar grid; display downsampling is never integrated.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from chem_compute_core.molecular_analysis import identity

VERSION = "chem.compute.scalar-analysis.v2"


def _periodic_axes(grid):
    axes = grid.get("grid_pbc", [False] * 3)
    if not isinstance(axes, (list, tuple)) or len(axes) != 3 or any(type(v) is not bool for v in axes):
        raise ValueError("grid_pbc_requires_three_boolean_axes")
    return list(axes)


def _sampled(grid):
    return bool(grid.get("downsample", {}).get("applied") or
                list(grid.get("source_dimensions", grid["dimensions"])) != list(grid["dimensions"]))


def _source(grid):
    return {"source_sha256": grid.get("source_sha256"), "grid_pbc": _periodic_axes(grid),
            "dimensions": grid["dimensions"], "source_dimensions": grid.get("source_dimensions", grid["dimensions"]),
            "display_only": _sampled(grid), "analysis_version": VERSION,
            **{k: grid[k] for k in ("component", "derivation", "unit_declaration") if k in grid}}


def _has_unit(grid):
    return isinstance(grid.get("unit"), str) and grid["unit"].strip().lower() not in {"", "not provided", "unknown"}


def _operand(grid, values, origin, steps):
    # A single file may contain multiple channels. Bind the selected data
    # and affine geometry as well as the original file, even for inline grids.
    data = np.ascontiguousarray(values, dtype="<f8")
    return {**_source(grid), "unit": grid["unit"], "origin": origin.tolist(),
            "step_vectors": steps.tolist(), "float64_le_sha256": hashlib.sha256(data).hexdigest()}


def checked_grid(grid: dict[str, Any], *, quantitative: bool = False):
    if grid.get("length_unit", "angstrom") != "angstrom":
        raise ValueError("scalar_coordinates_require_angstrom")
    _periodic_axes(grid)
    dimensions = grid["dimensions"]
    if len(dimensions) != 3 or any(type(n) is not int or n < 1 for n in dimensions):
        raise ValueError("invalid_scalar_dimensions")
    if quantitative and _sampled(grid):
        raise ValueError("quantitative_analysis_requires_full_grid")
    values = np.asarray(grid["values"], dtype=float).reshape(dimensions)
    origin = np.asarray(grid["origin"], dtype=float)
    steps = np.asarray(grid["step_vectors"], dtype=float)
    if (origin.shape != (3,) or steps.shape != (3, 3) or not np.isfinite(values).all()
        or not np.isfinite(origin).all() or not np.isfinite(steps).all() or abs(np.linalg.det(steps)) < 1e-16):
        raise ValueError("invalid_affine_scalar_grid")
    return values, origin, steps


def sample(grid: dict[str, Any], positions: Any) -> list[float | None]:
    values, origin, steps = checked_grid(grid)
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("finite_cartesian_sampling_positions_required")
    indices = (positions - origin) @ np.linalg.inv(steps)
    maximum = np.asarray(values.shape) - 1
    # scipy.ndimage grid-wrap has period N, unlike wrap (N-1). Keep
    # nonperiodic axes in-domain for interpolation, then mask outside samples.
    inside = np.ones(len(indices), dtype=bool)
    for i, periodic in enumerate(_periodic_axes(grid)):
        if not periodic:
            coord = indices[:, i]
            inside &= (coord >= -1e-10) & (coord <= maximum[i] + 1e-10)
            np.clip(coord, 0, maximum[i], out=coord)
    result = map_coordinates(values, indices.T, order=1, mode="grid-wrap", prefilter=False)
    return [float(v) if valid else None for v, valid in zip(result, inside, strict=True)]


def profile(grid: dict[str, Any], *, start: list[float], end: list[float], samples: int = 101) -> dict[str, Any]:
    if type(samples) is not int or not 2 <= samples <= 100001:
        raise ValueError("profile_samples_out_of_range")
    if np.shape(start) != (3,) or np.shape(end) != (3,):
        raise ValueError("profile_requires_two_cartesian_positions")
    positions = np.linspace(start, end, samples)
    distances = np.linalg.norm(positions - positions[0], axis=1)
    return {"points": [{"x": float(x), "y": y, "position": p.tolist()}
        for x, y, p in zip(distances, sample(grid, positions), positions, strict=True)],
        "x_unit": "angstrom", "y_unit": grid["unit"], "interpolation": "trilinear",
        **_source(grid)}


def slice_grid(grid: dict[str, Any], *, origin: list[float], u: list[float], v: list[float],
    shape: list[int], contours: list[float] | None = None) -> dict[str, Any]:
    if len(shape) != 2 or any(type(n) is not int or not 2 <= n <= 1000 for n in shape):
        raise ValueError("slice_shape_requires_two_sizes_between_2_and_1000")
    origin, u, v = (np.asarray(a, dtype=float) for a in (origin, u, v))
    if any(a.shape != (3,) or not np.isfinite(a).all() for a in (origin, u, v)) or np.linalg.norm(np.cross(u, v)) < 1e-12:
        raise ValueError("slice_requires_independent_finite_cartesian_vectors")
    a, b = np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1])
    positions = origin + a[:, None, None] * u + b[None, :, None] * v
    sampled = sample(grid, positions.reshape(-1, 3))
    values = np.asarray([np.nan if value is None else value for value in sampled]).reshape(shape)
    lines = []
    levels = sorted(set(contours or []))
    if levels:
        from skimage.measure import find_contours

        for level in levels:
            if not np.isfinite(level):
                raise ValueError("finite_contour_level_required")
            for line in find_contours(values, level=level, mask=np.isfinite(values)):
                cartesian = origin + line[:, :1] / (shape[0] - 1) * u + line[:, 1:] / (shape[1] - 1) * v
                lines.append({"level": level, "positions": cartesian.tolist()})
    return {"shape": shape, "values": [[float(x) if np.isfinite(x) else None for x in row] for row in values],
        "origin": origin.tolist(), "u": u.tolist(), "v": v.tolist(), "unit": grid["unit"],
        "levels": levels, "contours": lines, "length_unit": "angstrom", **_source(grid)}


def combine(grids: list[dict[str, Any]], *, coefficients: list[float], operation: str = "linear") -> dict[str, Any]:
    if (not grids or len(grids) != len(coefficients)
        or any(type(c) not in (int, float) or not np.isfinite(c) for c in coefficients)):
        raise ValueError("one_finite_coefficient_per_scalar_grid_required")
    if operation not in {"linear", "product"}:
        raise ValueError("unsupported_grid_arithmetic")
    values, origin, steps = checked_grid(grids[0], quantitative=True)
    if not all(_has_unit(grid) for grid in grids):
        raise ValueError("explicit_scalar_unit_required_for_arithmetic")
    sources = [_operand(grids[0], values, origin, steps)]
    result = values * coefficients[0]
    for grid, factor in zip(grids[1:], coefficients[1:], strict=True):
        other, other_origin, other_steps = checked_grid(grid, quantitative=True)
        if (other.shape != values.shape or not np.allclose(origin, other_origin, rtol=0, atol=1e-10)
            or not np.allclose(steps, other_steps, rtol=0, atol=1e-10) or grid["unit"] != grids[0]["unit"]
            or _periodic_axes(grid) != _periodic_axes(grids[0])):
            raise ValueError("scalar_grid_alignment_or_unit_mismatch")
        sources.append(_operand(grid, other, other_origin, other_steps))
        if operation == "linear":
            result += factor * other
        else:
            result *= factor * other
    if not np.isfinite(result).all():
        raise ValueError("nonfinite_scalar_grid_result")
    geometry = {key: grids[0][key] for key in (
        "dimensions", "origin", "step_vectors", "cell", "structure", "length_unit", "grid_pbc"
    ) if key in grids[0]}
    return {**geometry, "values": result.ravel().tolist(), "component": "derived",
        "value_range": [float(result.min()), float(result.max())],
        "unit": grids[0]["unit"] if operation == "linear" else f"({grids[0]['unit']})^{len(grids)}",
        "source_sha256": None, "derivation": {"version": VERSION, "operation": operation,
            "coefficients": coefficients, "sources": sources, "source_identities": [identity(s) for s in sources]}}


def integrate(grid: dict[str, Any], *, axis: int | None = None, bounds: list[list[float]] | None = None) -> dict[str, Any]:
    values, origin, steps = checked_grid(grid, quantitative=True)
    if not _has_unit(grid):
        raise ValueError("explicit_scalar_unit_required_for_integration")
    voxel = abs(float(np.linalg.det(steps)))
    mask = True
    count = values.size
    roundoff = None
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any():
            raise ValueError("region_requires_increasing_cartesian_bounds")
        # Form one Cartesian component at a time, broadcasting only along
        # axes with a nonzero contribution. Avoid a dense (nx,ny,nz,3) tensor.
        indices = np.indices(values.shape, sparse=True, dtype=float)
        # A closed endpoint such as 0.3 Å must contain the node 3 * 0.1.
        # Bound floating-point error in three products plus additions using
        # the componentwise magnitude before cancellation in oblique cells.
        scale = np.abs(origin) + (np.asarray(values.shape) - 1) @ np.abs(steps)
        roundoff = 8 * np.finfo(float).eps * scale
        for i in range(3):
            coord = sum(idx * step for idx, step in zip(indices, steps[:, i], strict=True) if step)
            coord += origin[i]
            mask = mask & (coord >= bounds[0, i] - roundoff[i]) & (coord <= bounds[1, i] + roundoff[i])
        count = int(np.count_nonzero(mask))
    result = {"integral": float(values.sum(where=mask) * voxel), "unit": f"({grid['unit']})*angstrom^3",
        "voxel_volume_angstrom3": voxel, "method": "rectangular_grid_node_sum.v1",
        "selected_points": count, "bounds_angstrom": bounds.tolist() if bounds is not None else None,
        **_source(grid)}
    # The CUBE reader converts coordinates with ASE, leaving scalar values
    # unchanged. Preserve the original integral and its compound unit.
    if grid["unit"] in {"e/bohr^3", "bohr^-3/2"}:
        from ase.units import Bohr

        if grid["unit"] == "e/bohr^3":
            result["integral_e"] = result["integral"] / Bohr**3
        else:
            result["squared_norm"] = float(np.square(values).sum(where=mask) * voxel / Bohr**3)
    elif grid["unit"] == "e/angstrom^3":
        result["integral_e"] = result["integral"]
    if roundoff is not None:
        result["bounds_roundoff_angstrom"] = roundoff.tolist()
    if axis is not None:
        if type(axis) is not int or not 0 <= axis < 3:
            raise ValueError("grid_axis_must_be_0_1_or_2")
        weights = values.sum(axis=tuple(i for i in range(3) if i != axis), where=mask) * voxel
        # Cumulative charge is an integral per fractional grid layer, valid for oblique grids too.
        result["charge_displacement"] = {"axis": axis, "layer_integrals": weights.tolist(),
            "cumulative_integrals": np.cumsum(weights).tolist(),
            "layer_origins": (origin + np.arange(len(weights))[:, None] * steps[axis]).tolist(),
            "plane_normal": (np.linalg.inv(steps)[:, axis] / np.linalg.norm(np.linalg.inv(steps)[:, axis])).tolist()}
    return result


def isosurface(grid: dict[str, Any], *, level: float, mapping: dict[str, Any] | None = None) -> dict[str, Any]:
    from skimage.measure import marching_cubes

    values, origin, steps = checked_grid(grid)
    if not np.isfinite(level) or not values.min() < level < values.max():
        raise ValueError("isosurface_level_must_cross_scalar_range")
    vertices, faces, _normals, _values = marching_cubes(values, level=level, allow_degenerate=False)
    positions = origin + vertices @ steps
    triangles = positions[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    return {"schema_version": "chem.compute.scalar-mesh.v1", "vertices": positions.tolist(),
        "faces": faces.tolist(), "level": level, "field_unit": grid["unit"], "length_unit": "angstrom",
        "surface_area_angstrom2": float(areas.sum()), **_source(grid),
        "display_only": _sampled(grid) or (mapping is not None and _sampled(mapping)),
        "mapping_source": _source(mapping) if mapping is not None else None,
        "mapping_values": sample(mapping, positions) if mapping is not None else None,
        "mapping_unit": mapping["unit"] if mapping is not None else None,
        "mapping_source_sha256": mapping.get("source_sha256") if mapping is not None else None}


def render_slice(document: dict[str, Any], *, format: str = "png", dpi: int = 600) -> bytes:
    import io

    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator, LinearLocator

    from chem_compute_core.scientific_plot import PlotStyle

    if format not in {"png", "pdf", "svg"} or not 72 <= dpi <= 1200:
        raise ValueError("unsupported_slice_export")
    style = PlotStyle.model_validate(document.get("style", {}))
    page = style.page
    values = np.asarray(document["values"], dtype=float)
    u, v = np.asarray(document["u"], dtype=float), np.asarray(document["v"], dtype=float)
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).any() or np.isinf(values).any():
        raise ValueError("slice_matrix_required")
    if document.get("length_unit", "angstrom") != "angstrom":
        raise ValueError("scalar_coordinates_require_angstrom")
    if any(a.shape != (3,) or not np.isfinite(a).all() for a in (u, v)) or np.linalg.norm(np.cross(u, v)) < 1e-12:
        raise ValueError("slice_requires_independent_finite_cartesian_vectors")
    # Plot the physical oblique plane, retaining the angle between basis vectors.
    width = np.linalg.norm(u)
    vx = float(v @ u / width)
    vy = float(np.linalg.norm(v - vx * u / width))
    a, b = np.linspace(0, 1, values.shape[0]), np.linspace(0, 1, values.shape[1])
    x, y = a[:, None] * width + b[None, :] * vx, np.broadcast_to(b[None, :] * vy, values.shape)
    with rc_context({"font.family": style.axis_font.family, "font.size": style.tick_font.size_pt,
        "pdf.fonttype": 42, "savefig.bbox": None, "savefig.transparent": False,
        "svg.fonttype": "none", "svg.hashsalt": identity(document) if format == "svg" else None}):
        figure = Figure(figsize=(page.width_mm / 25.4, page.height_mm / 25.4), facecolor=page.background)
        FigureCanvasAgg(figure)
        axes = figure.add_axes([page.left_mm / page.width_mm, page.bottom_mm / page.height_mm,
            (page.width_mm - page.left_mm - page.right_mm) / page.width_mm,
            (page.height_mm - page.bottom_mm - page.top_mm) / page.height_mm])
        image = axes.pcolormesh(x, y, np.ma.masked_invalid(values), shading="gouraud", cmap=document.get("colormap", "coolwarm"), rasterized=False)
        if document.get("levels"):
            contour = axes.contour(x, y, values, levels=document["levels"], colors="black", linewidths=style.axis_width_pt)
            axes.clabel(contour, fontsize=style.annotation_font.size_pt)
        axes.set_aspect("equal")
        axes.apply_aspect()
        axes.set_xlabel("Plane x (Å)", fontsize=style.axis_font.size_pt)
        axes.set_ylabel("Plane y (Å)", fontsize=style.axis_font.size_pt)
        axes.set_title(document.get("title", "Scalar field slice"), fontsize=style.title_font.size_pt)
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_locator(LinearLocator(5))
            axis.set_minor_locator(AutoMinorLocator(2))
        axes.tick_params(which="major", direction="out", length=style.major_tick_length_pt, width=style.axis_width_pt)
        axes.tick_params(which="minor", direction="out", length=style.minor_tick_length_pt, width=style.axis_width_pt)
        for spine in axes.spines.values():
            spine.set_linewidth(style.axis_width_pt)
        # Measure the bar labels inside the fixed page instead of cropping the
        # export. Keep enough height for all five ticks on shallow slices.
        plane = axes.get_position()
        min_height = 6 * style.tick_font.size_pt * 25.4 / 72 / page.height_mm
        height = max(min_height, .8 * plane.height)
        bar_axes = figure.add_axes([plane.x1 + 5 / page.width_mm, (plane.y0 + plane.y1 - height) / 2,
                                    4 / page.width_mm, height])
        bar = figure.colorbar(image, cax=bar_axes)
        bar.locator = LinearLocator(5)
        bar.update_ticks()
        if bar.solids is not None:
            # Matplotlib otherwise rasterizes long colour scales by default.
            bar.solids.set_rasterized(False)
            bar.solids.set_edgecolor("face")
            bar.solids.set_linewidth(.2)
        bar.set_label(document["unit"], fontsize=style.axis_font.size_pt)
        bar_box = bar_axes.get_tightbbox(figure.canvas.get_renderer()).transformed(figure.transFigure.inverted())
        overflow = bar_box.x1 + 3 / page.width_mm - 1
        if overflow > 0:
            if plane.width <= overflow:
                raise ValueError("slice_page_too_narrow_for_colorbar")
            axes.set_position([plane.x0, plane.y0, plane.width - overflow, plane.height])
            bar_axes.set_position(bar_axes.get_position().translated(-overflow, 0))
        output = io.BytesIO()
        try:
            metadata = {"CreationDate": None, "ModDate": None} if format == "pdf" else {"Date": None} if format == "svg" else {}
            figure.savefig(output, format=format, dpi=dpi, facecolor=page.background, metadata=metadata)
            return output.getvalue()
        finally:
            figure.clear()
