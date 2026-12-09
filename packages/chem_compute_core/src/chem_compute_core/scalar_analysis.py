"""Affine-grid sampling, arithmetic, integration and meshes for portable hosts.

Corresponds to Ester Studio 2.2.3 grid-processing operations. Calculations use
the complete selected scalar grid; display downsampling is never integrated.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from chem_compute_core.molecular_analysis import identity

VERSION = "chem.compute.scalar-analysis.v1"


def checked_grid(grid: dict[str, Any], *, quantitative: bool = False):
    dimensions = grid["dimensions"]
    if len(dimensions) != 3 or any(type(n) is not int or n < 1 for n in dimensions):
        raise ValueError("invalid_scalar_dimensions")
    values = np.asarray(grid["values"], dtype=float).reshape(dimensions)
    origin = np.asarray(grid["origin"], dtype=float)
    steps = np.asarray(grid["step_vectors"], dtype=float)
    if (origin.shape != (3,) or steps.shape != (3, 3) or not np.isfinite(values).all()
        or not np.isfinite(origin).all() or not np.isfinite(steps).all() or abs(np.linalg.det(steps)) < 1e-16):
        raise ValueError("invalid_affine_scalar_grid")
    if quantitative and (grid.get("downsample", {}).get("applied") or (grid.get("sample_indices") and
        grid.get("source_dimensions", dimensions) != dimensions)):
        raise ValueError("quantitative_analysis_requires_full_grid")
    return values, origin, steps


def sample(grid: dict[str, Any], positions: Any) -> list[float | None]:
    values, origin, steps = checked_grid(grid)
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("finite_cartesian_sampling_positions_required")
    indices = (positions - origin) @ np.linalg.inv(steps)
    maximum = np.asarray(values.shape) - 1
    inside = ((indices >= -1e-10) & (indices <= maximum + 1e-10)).all(axis=1)
    result = map_coordinates(values, np.clip(indices, 0, maximum).T, order=1, mode="nearest", prefilter=False)
    return [float(v) if valid else None for v, valid in zip(result, inside, strict=True)]


def profile(grid: dict[str, Any], *, start: list[float], end: list[float], samples: int = 101) -> dict[str, Any]:
    if type(samples) is not int or not 2 <= samples <= 100001:
        raise ValueError("profile_samples_out_of_range")
    positions = np.linspace(start, end, samples)
    distances = np.linalg.norm(positions - positions[0], axis=1)
    return {"points": [{"x": float(x), "y": y, "position": p.tolist()}
        for x, y, p in zip(distances, sample(grid, positions), positions, strict=True)],
        "x_unit": "angstrom", "y_unit": grid["unit"], "interpolation": "trilinear",
        "source_sha256": grid.get("source_sha256")}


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
    if contours:
        from skimage.measure import find_contours

        for level in contours:
            if not np.isfinite(level):
                raise ValueError("finite_contour_level_required")
            for line in find_contours(values, level=level, mask=np.isfinite(values)):
                cartesian = origin + line[:, :1] / (shape[0] - 1) * u + line[:, 1:] / (shape[1] - 1) * v
                lines.append({"level": level, "positions": cartesian.tolist()})
    return {"shape": shape, "values": [[float(x) if np.isfinite(x) else None for x in row] for row in values],
        "origin": origin.tolist(), "u": u.tolist(), "v": v.tolist(), "unit": grid["unit"],
        "contours": lines, "length_unit": "angstrom", "source_sha256": grid.get("source_sha256")}


def combine(grids: list[dict[str, Any]], *, coefficients: list[float], operation: str = "linear") -> dict[str, Any]:
    if not grids or len(grids) != len(coefficients) or not np.isfinite(coefficients).all():
        raise ValueError("one_finite_coefficient_per_scalar_grid_required")
    if operation not in {"linear", "product"}:
        raise ValueError("unsupported_grid_arithmetic")
    values, origin, steps = checked_grid(grids[0], quantitative=True)
    result = values * coefficients[0]
    for grid, factor in zip(grids[1:], coefficients[1:], strict=True):
        other, other_origin, other_steps = checked_grid(grid, quantitative=True)
        if (other.shape != values.shape or not np.allclose(origin, other_origin, rtol=0, atol=1e-10)
            or not np.allclose(steps, other_steps, rtol=0, atol=1e-10) or grid["unit"] != grids[0]["unit"]):
            raise ValueError("scalar_grid_alignment_or_unit_mismatch")
        if operation == "linear":
            result += factor * other
        elif operation == "product":
            result *= factor * other
        else:
            raise ValueError("unsupported_grid_arithmetic")
    return {**grids[0], "values": result.ravel().tolist(),
        "unit": grids[0]["unit"] if operation == "linear" else f"({grids[0]['unit']})^{len(grids)}",
        "source_sha256": None, "derivation": {"version": VERSION, "operation": operation,
            "coefficients": coefficients, "source_identities": [g.get("source_sha256") or identity(g) for g in grids]}}


def integrate(grid: dict[str, Any], *, axis: int | None = None, bounds: list[list[float]] | None = None) -> dict[str, Any]:
    values, origin, steps = checked_grid(grid, quantitative=True)
    if grid.get("unit") in {None, "Not provided", "unknown"}:
        raise ValueError("explicit_scalar_unit_required_for_integration")
    voxel = abs(float(np.linalg.det(steps)))
    mask = np.ones(values.shape, dtype=bool)
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] >= bounds[1]).any():
            raise ValueError("region_requires_increasing_cartesian_bounds")
        positions = origin + np.moveaxis(np.indices(values.shape), 0, -1) @ steps
        mask = ((positions >= bounds[0]) & (positions <= bounds[1])).all(axis=-1)
    selected = np.where(mask, values, 0)
    result = {"integral": float(selected.sum() * voxel), "unit": f"({grid['unit']})*angstrom^3",
        "voxel_volume_angstrom3": voxel, "method": "rectangular_grid_node_sum.v1",
        "selected_points": int(mask.sum()), "source_sha256": grid.get("source_sha256")}
    if axis is not None:
        if type(axis) is not int or not 0 <= axis < 3:
            raise ValueError("grid_axis_must_be_0_1_or_2")
        weights = selected.sum(axis=tuple(i for i in range(3) if i != axis)) * voxel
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
        "surface_area_angstrom2": float(areas.sum()), "source_sha256": grid.get("source_sha256"),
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
    values = np.asarray([[np.nan if v is None else v for v in row] for row in document["values"]])
    u, v = np.asarray(document["u"]), np.asarray(document["v"])
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError("slice_matrix_required")
    # Plot the physical oblique plane, retaining the angle between basis vectors.
    width = np.linalg.norm(u)
    vx = float(v @ u / width)
    vy = float(np.linalg.norm(v - vx * u / width))
    a, b = np.linspace(0, 1, values.shape[0]), np.linspace(0, 1, values.shape[1])
    x, y = a[:, None] * width + b[None, :] * vx, np.broadcast_to(b[None, :] * vy, values.shape)
    with rc_context({"font.family": style.axis_font.family, "font.size": style.tick_font.size_pt,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": identity(document)}):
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
        axes.set_xlabel("Plane x [Å]", fontsize=style.axis_font.size_pt)
        axes.set_ylabel("Plane y [Å]", fontsize=style.axis_font.size_pt)
        axes.set_title(document.get("title", "Scalar field slice"), fontsize=style.title_font.size_pt)
        for axis in (axes.xaxis, axes.yaxis):
            axis.set_major_locator(LinearLocator(5))
            axis.set_minor_locator(AutoMinorLocator(2))
        axes.tick_params(which="major", direction="out", length=style.major_tick_length_pt, width=style.axis_width_pt)
        axes.tick_params(which="minor", direction="out", length=style.minor_tick_length_pt, width=style.axis_width_pt)
        for spine in axes.spines.values():
            spine.set_linewidth(style.axis_width_pt)
        # Reserve a physical gutter for the last x tick and scalar legend.
        # Explicit cax avoids automatic shrinking of the data axes.
        bar_axes = figure.add_axes([1 - page.right_mm / page.width_mm + 8 / page.width_mm,
            page.bottom_mm / page.height_mm + .12,
            4 / page.width_mm, max(.1, (page.height_mm - page.top_mm - page.bottom_mm) / page.height_mm - .24)])
        bar = figure.colorbar(image, cax=bar_axes)
        bar.set_label(document["unit"], fontsize=style.axis_font.size_pt)
        output = io.BytesIO()
        try:
            metadata = {"CreationDate": None, "ModDate": None} if format == "pdf" else {"Date": None} if format == "svg" else {}
            figure.savefig(output, format=format, dpi=dpi, facecolor=page.background, metadata=metadata)
            return output.getvalue()
        finally:
            figure.clear()
