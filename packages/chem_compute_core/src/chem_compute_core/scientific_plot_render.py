"""Headless scientific rendering of the shared, serializable figure model."""
from __future__ import annotations

import io
import math
from itertools import pairwise
from typing import Literal

from chem_compute_core.scientific_plot import PlotFont, ScientificPlot

SERIES_PALETTE = ("#515151", "#F14040", "#1A6FDF", "#37AD6B", "#B177DE", "#CC9900",
                  "#00CBCC", "#7D4E4E", "#8E8E00", "#FB6501", "#6699CC", "#6FB802")
_DASH = {"solid": "-", "dash": "--", "dot": ":", "dash-dot": "-."}
_MARKER = {"none": "", "circle": "o", "square": "s", "triangle": "^", "diamond": "D", "cross": "x"}


def _axis_label(label: str, unit: str | None) -> str:
    """Only a complete unit suffix counts. 's' in 'Stress' is not seconds."""
    if not unit or label == unit:
        return label
    label = label.rstrip()
    display_unit = unit.replace("cm^-1", "cm⁻¹").replace("angstrom^3", "Å³").replace("angstrom", "Å")
    for suffix in (f"({unit})", f"[{unit}]", f"({display_unit})", f"[{display_unit}]"):
        if label.endswith(suffix):
            label = label[:-len(suffix)].rstrip()
            break
    return f"{label} ({display_unit})".lstrip()


def build_figure(plot: ScientificPlot):
    """Keep physical fonts, strokes and margins independent of canvas size."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.ticker import AutoMinorLocator, LinearLocator, LogLocator, MultipleLocator

    available = {item.name for item in fontManager.ttflist}

    def font(value: PlotFont):
        family = [value.family, *[name for name in ("Arial Unicode MS", "Noto Sans CJK SC", "PingFang SC", "Heiti SC")
                                 if name != value.family and name in available]]
        return FontProperties(family=family, size=value.size_pt,
            weight="bold" if value.bold else "normal", style="italic" if value.italic else "normal")

    style, page = plot.style, plot.style.page
    figure = Figure(figsize=(page.width_mm / 25.4, page.height_mm / 25.4), facecolor=page.background)
    FigureCanvasAgg(figure)
    axes = figure.add_axes([page.left_mm / page.width_mm, page.bottom_mm / page.height_mm,
        (page.width_mm - page.left_mm - page.right_mm) / page.width_mm,
        (page.height_mm - page.bottom_mm - page.top_mm) / page.height_mm], facecolor=page.background)
    axes.set_title(plot.title, fontproperties=font(style.title_font))
    for dimension, spec, label_font in (
        ("x", plot.x_axis, style.axis_font), ("y", plot.y_axis, style.y_axis_font or style.axis_font)):
        getattr(axes, "set_" + dimension + "scale")(spec.scale)
        label = _axis_label(spec.label, spec.unit)
        getattr(axes, "set_" + dimension + "label")(label, fontproperties=font(label_font))
        axis = getattr(axes, dimension + "axis")
        if spec.major_step is not None:
            axis.set_major_locator(MultipleLocator(spec.major_step))
        else:
            axis.set_major_locator(LogLocator(numticks=spec.major_ticks) if spec.scale == "log" else LinearLocator(spec.major_ticks))
        if spec.minor_ticks and spec.scale == "linear":
            axis.set_minor_locator(AutoMinorLocator(spec.minor_ticks + 1))
    visible = [dataset for dataset in plot.datasets if dataset.style.visible]
    handles = []
    bar_offsets = {}
    if plot.kind == "bar" and visible:
        centers = sorted({p.x * d.style.x_scale + d.style.x_offset for d in visible for p in d.points})
        spacing = min((b - a for a, b in pairwise(centers)), default=1)
        bar_width = spacing * .7 / len(visible)
        bar_offsets = {d.dataset_id: (i - (len(visible) - 1) / 2) * bar_width for i, d in enumerate(visible)}
    children = [(spec, axes.inset_axes(spec.box)) for spec in plot.insets]
    stick_axes = None
    stick_axis_unit = None
    for index, dataset in enumerate(visible):
        appearance = dataset.style
        color = appearance.color or (
            SERIES_PALETTE[index % len(SERIES_PALETTE)] if len(visible) > 1 else "#111111")
        offset = appearance.x_offset + bar_offsets.get(dataset.dataset_id, 0)
        x = [point.x * appearance.x_scale + offset for point in dataset.points]
        y = [point.y * appearance.y_scale + appearance.y_offset if point.y is not None else math.nan for point in dataset.points]
        options = {"color": color, "alpha": appearance.opacity, "label": dataset.label,
            "linewidth": appearance.width_pt, "linestyle": _DASH[appearance.dash],
            "marker": _MARKER[appearance.marker], "markersize": appearance.marker_size_pt,
            "markerfacecolor": "none" if appearance.marker_hollow else color,
            "markeredgecolor": color, "markeredgewidth": appearance.marker_edge_width_pt}
        if plot.kind == "scatter":
            options["linestyle"] = "None"
            options["marker"] = _MARKER[appearance.marker] or "o"
        elif plot.kind != "bar" and appearance.marker == "none":
            isolated = [i for i, value in enumerate(y) if math.isfinite(value)
                        and (i == 0 or math.isnan(y[i - 1]))
                        and (i == len(y) - 1 or math.isnan(y[i + 1]))]
            if isolated:
                options.update(marker="o", markevery=isolated)
        targets = [axes, *(child for spec, child in children
                           if not spec.dataset_ids or dataset.dataset_id in spec.dataset_ids)]
        for target in targets:
            if plot.kind == "bar":
                handle = target.bar(x, y, width=bar_width, color=color, alpha=appearance.opacity,
                                    label=dataset.label, edgecolor=color, linewidth=appearance.width_pt)
            elif appearance.display != "sticks":
                handle, = target.plot(x, y, **options)
            else:
                continue
            if target is axes:
                handles.append(handle)
        if appearance.display in {"sticks", "curve_and_sticks"}:
            sticks = dataset.sticks or dataset.points
            if dataset.stick_unit and dataset.stick_unit != dataset.y_unit:
                if not dataset.sticks:
                    raise ValueError("distinct_stick_unit_requires_stick_data")
                if stick_axes is None:
                    stick_axes = axes.twinx()
                    stick_axis_unit = dataset.stick_unit
                    stick_axes.set_ylabel(_axis_label("Stick intensity", dataset.stick_unit),
                                          fontproperties=font(style.y_axis_font or style.axis_font))
                    stick_axes.yaxis.set_major_locator(LinearLocator(plot.y_axis.major_ticks))
                    if plot.y_axis.minor_ticks:
                        stick_axes.yaxis.set_minor_locator(AutoMinorLocator(plot.y_axis.minor_ticks + 1))
                    # The physical preset gives the secondary y axis its own
                    # 0.9 pt strokes. Only one spine may draw the right edge.
                    width = .9 if style.profile == "chem.compute.scientific-plot.physical.v1" else style.axis_width_pt
                    for name, spine in stick_axes.spines.items():
                        spine.set_visible(name == "right")
                        spine.set_linewidth(width)
                        spine.set_color(style.axis_color)
                    stick_axes.tick_params(axis="y", which="major", direction=style.tick_direction, width=width,
                                           colors=style.axis_color, length=style.major_tick_length_pt)
                    stick_axes.tick_params(axis="y", which="minor", direction=style.tick_direction, width=width,
                                           colors=style.axis_color, length=style.minor_tick_length_pt)
                if stick_axis_unit != dataset.stick_unit:
                    raise ValueError("overlaid_sticks_require_same_intensity_unit")
                # Insets have the primary y scale only.
                targets = [stick_axes]
            for target in targets:
                handle = target.vlines([point.x * appearance.x_scale + offset for point in sticks if point.y is not None],
                    appearance.y_offset, [point.y * appearance.y_scale + appearance.y_offset for point in sticks if point.y is not None],
                    colors=color, linewidth=appearance.width_pt, alpha=appearance.opacity,
                    label=dataset.label if appearance.display == "sticks" else None)
                if target is targets[0] and appearance.display == "sticks" and plot.kind != "bar":
                    handles.append(handle)
            if appearance.display == "sticks":
                continue
        if any(point.error is not None or point.error_low is not None or point.error_high is not None for point in dataset.points):
            errors = [
                [abs(appearance.y_scale) * (point.error_low if point.error_low is not None else point.error or 0) for point in dataset.points],
                [abs(appearance.y_scale) * (point.error_high if point.error_high is not None else point.error or 0) for point in dataset.points]]
            if appearance.y_scale < 0:
                errors.reverse()
            axes.errorbar(x, y, yerr=errors,
                fmt="none", ecolor=color, elinewidth=appearance.width_pt, alpha=appearance.opacity)
        if appearance.fill == "solid":
            axes.fill_between(x, y, 0, color=color, alpha=appearance.opacity * 0.2)
        elif appearance.fill == "gradient":
            import numpy as np
            from matplotlib.colors import to_rgba
            from matplotlib.path import Path

            valid = [value for value in y if math.isfinite(value)]
            if appearance.opacity and valid and max(x) > min(x) and any(valid):
                clip = axes.fill_between(x, y, 0, facecolor="none", edgecolor="none")
                rgba = np.tile(to_rgba(page.background), (2, 2, 1))
                # Preblend on the opaque page. A varying-alpha PDF soft mask
                # can bypass the clip and translucent triangles show seams.
                tint = np.asarray(to_rgba(color))
                rgba[1, :, :3] += appearance.opacity * tint[3] * .35 * (tint[:3] - rgba[0, :, :3])
                rgba[:, :, 3] = 1
                # A compound clip preserves all disconnected runs. Clear
                # mesh edge constraints so markers still have space at ends.
                levels = [min(0, min(valid)), max(0, max(valid))]
                mesh = axes.pcolormesh([min(x), max(x)], levels, rgba, shading="gouraud",
                                       rasterized=False, antialiased=False, zorder=0)
                mesh.sticky_edges.x.clear()
                mesh.sticky_edges.y.clear()
                mesh.set_clip_path(Path.make_compound_path(*clip.get_paths()), transform=axes.transData)
    for guide in plot.guides:
        options = {"color": guide.stroke.color, "linewidth": guide.stroke.width_pt,
                   "linestyle": _DASH[guide.stroke.dash]}
        (axes.axvline if guide.axis == "x" else axes.axhline)(guide.value, **options)
        if guide.label:
            transform = axes.get_xaxis_transform() if guide.axis == "x" else axes.get_yaxis_transform()
            axes.text(guide.value if guide.axis == "x" else 1, 1 if guide.axis == "x" else guide.value,
                      guide.label, transform=transform, fontproperties=font(style.annotation_font))
    for annotation in plot.annotations:
        x, y = annotation.x, annotation.y
        if annotation.dataset_id and annotation.point_id:
            dataset = next(item for item in plot.datasets if item.dataset_id == annotation.dataset_id)
            point = next(item for item in dataset.points if item.point_id == annotation.point_id)
            if point.y is None:
                raise ValueError("plot_annotation_targets_missing_value")
            x, y = point.x, point.y
            x = x * dataset.style.x_scale + dataset.style.x_offset + bar_offsets.get(dataset.dataset_id, 0)
            y = y * dataset.style.y_scale + dataset.style.y_offset
        axes.text(x, y, annotation.text,
            transform=axes.transAxes if annotation.coordinates == "paper" else axes.transData,
            fontproperties=font(annotation.font or style.annotation_font))
    for inset, child in children:
        child.set_xscale(plot.x_axis.scale)
        child.set_yscale(plot.y_axis.scale)
        child.set_xlim(*inset.x_bounds)
        child.set_ylim(*inset.y_bounds)
        if plot.x_axis.reverse:
            child.invert_xaxis()
        if plot.y_axis.reverse:
            child.invert_yaxis()
        # Preserve physical type size in a zoom panel. Thin the tick locations
        # when adjacent labels (especially four-digit wavenumbers) would touch.
        renderer = figure.canvas.get_renderer()
        for axis, spec in ((child.xaxis, plot.x_axis), (child.yaxis, plot.y_axis)):
            if spec.scale == "linear" and spec.minor_ticks:
                axis.set_minor_locator(AutoMinorLocator(spec.minor_ticks + 1))
            for count in range(spec.major_ticks, 1, -1):
                if spec.scale == "linear":
                    axis.set_major_locator(LinearLocator(count))
                labels = axis.get_ticklabels()
                for label in labels:
                    label.set_fontproperties(font(style.tick_font))
                if spec.scale != "linear":
                    break
                boxes = [label.get_window_extent(renderer).expanded(1.15, 1.15) for label in labels]
                if not any(a.overlaps(b) for a, b in pairwise(boxes)):
                    break
    for dimension, spec in (("x", plot.x_axis), ("y", plot.y_axis)):
        if spec.tick_labels:
            getattr(axes, "set_" + dimension + "ticks")(list(spec.tick_labels), list(spec.tick_labels.values()))
        if spec.bounds:
            getattr(axes, "set_" + dimension + "lim")(*spec.bounds)
        if spec.reverse:
            getattr(axes, "invert_" + dimension + "axis")()
    for panel in (axes, *axes.child_axes):
        for name, spine in panel.spines.items():
            spine.set_visible(style.frame == "full" or name in {"left", "bottom"})
            spine.set_color(style.axis_color)
            spine.set_linewidth(style.axis_width_pt)
        panel.tick_params(which="major", direction=style.tick_direction, width=style.axis_width_pt,
                          length=style.major_tick_length_pt, colors=style.axis_color, top=False, right=False)
        panel.tick_params(which="minor", direction=style.tick_direction, width=style.axis_width_pt,
                          length=style.minor_tick_length_pt, colors=style.axis_color, top=False, right=False)
    for label in (*axes.get_xticklabels(), *axes.get_yticklabels()):
        label.set_fontproperties(font(style.tick_font))
    if stick_axes is not None:
        axes.spines["right"].set_visible(False)
        for label in stick_axes.get_yticklabels():
            label.set_fontproperties(font(style.tick_font))
    axes.grid(style.grid)
    if style.show_legend and visible:
        axes.legend(handles, [d.label for d in visible], loc=style.legend_position,
                    prop=font(style.legend_font), frameon=False)
    return figure


def render_plot(plot: ScientificPlot, *, format: Literal["png", "pdf", "svg"] = "png", dpi: int = 600) -> bytes:
    """Return opaque exports at the document's exact physical page size."""
    from matplotlib import rc_context

    if format not in {"png", "pdf", "svg"} or not 72 <= dpi <= 1200:
        raise ValueError("unsupported_scientific_plot_export")
    with rc_context({"pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None,
                     "svg.hashsalt": plot.identity() if format == "svg" else None}):
        figure = build_figure(plot)
        try:
            stream = io.BytesIO()
            metadata = {"CreationDate": None, "ModDate": None} if format == "pdf" else {"Date": None} if format == "svg" else {}
            figure.savefig(stream, format=format, dpi=dpi, facecolor=plot.style.page.background,
                           transparent=False, metadata=metadata)
            return stream.getvalue()
        finally:
            figure.clear()
