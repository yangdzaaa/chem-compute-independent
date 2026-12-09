"""Headless scientific rendering of the shared, serializable figure model."""
from __future__ import annotations

import io
import math
from typing import Literal

from chem_compute_core.scientific_plot import PlotFont, ScientificPlot

SERIES_PALETTE = ("#515151", "#F14040", "#1A6FDF", "#37AD6B", "#B177DE", "#CC9900",
                  "#00CBCC", "#7D4E4E", "#8E8E00", "#FB6501", "#6699CC", "#6FB802")
_DASH = {"solid": "-", "dash": "--", "dot": ":", "dash-dot": "-."}
_MARKER = {"none": "", "circle": "o", "square": "s", "triangle": "^", "diamond": "D", "cross": "x"}


def build_figure(plot: ScientificPlot):
    """Keep physical fonts, strokes and margins independent of canvas size."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.ticker import AutoMinorLocator, LinearLocator, LogLocator, MultipleLocator

    def font(value: PlotFont):
        available = {item.name for item in fontManager.ttflist}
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
        label = spec.label + (" [" + spec.unit + "]" if spec.unit and spec.unit not in spec.label else "")
        getattr(axes, "set_" + dimension + "label")(label, fontproperties=font(label_font))
        axis = getattr(axes, dimension + "axis")
        if spec.major_step is not None:
            axis.set_major_locator(MultipleLocator(spec.major_step))
        else:
            axis.set_major_locator(LogLocator(numticks=spec.major_ticks) if spec.scale == "log" else LinearLocator(spec.major_ticks))
        if spec.minor_ticks and spec.scale == "linear":
            axis.set_minor_locator(AutoMinorLocator(spec.minor_ticks + 1))
    visible = [dataset for dataset in plot.datasets if dataset.style.visible]
    stick_axes = None
    stick_axis_unit = None
    for index, dataset in enumerate(visible):
        appearance = dataset.style
        color = appearance.color or (
            SERIES_PALETTE[index % len(SERIES_PALETTE)] if len(visible) > 1 else "#111111")
        x = [point.x * appearance.x_scale + appearance.x_offset for point in dataset.points]
        y = [point.y * appearance.y_scale + appearance.y_offset if point.y is not None else math.nan for point in dataset.points]
        options = {"color": color, "alpha": appearance.opacity, "label": dataset.label,
            "linewidth": appearance.width_pt, "linestyle": _DASH[appearance.dash],
            "marker": _MARKER[appearance.marker], "markersize": appearance.marker_size_pt,
            "markerfacecolor": "none" if appearance.marker_hollow else color,
            "markeredgecolor": color, "markeredgewidth": appearance.marker_edge_width_pt}
        if plot.kind == "scatter":
            options["linestyle"] = "None"
            options["marker"] = _MARKER[appearance.marker] or "o"
        if plot.kind == "bar":
            axes.bar(x, y, color=color, alpha=appearance.opacity, label=dataset.label,
                     edgecolor=color, linewidth=appearance.width_pt)
        elif appearance.display != "sticks":
            axes.plot(x, y, **options)
        if appearance.display in {"sticks", "curve_and_sticks"}:
            sticks = dataset.sticks or dataset.points
            target_axes = axes
            if dataset.stick_unit and dataset.stick_unit != dataset.y_unit:
                if stick_axes is None:
                    stick_axes = axes.twinx()
                    stick_axis_unit = dataset.stick_unit
                    stick_axes.set_ylabel("Stick intensity [" + dataset.stick_unit + "]", fontproperties=font(style.y_axis_font or style.axis_font))
                    stick_axes.tick_params(direction=style.tick_direction, width=style.axis_width_pt, length=style.major_tick_length_pt)
                if stick_axis_unit != dataset.stick_unit:
                    raise ValueError("overlaid_sticks_require_same_intensity_unit")
                target_axes = stick_axes
            target_axes.vlines([point.x * appearance.x_scale + appearance.x_offset for point in sticks if point.y is not None],
                appearance.y_offset, [point.y * appearance.y_scale + appearance.y_offset for point in sticks if point.y is not None],
                colors=color, linewidth=appearance.width_pt, alpha=appearance.opacity, label=dataset.label if appearance.display == "sticks" else None)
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

            valid = [value for value in y if math.isfinite(value)]
            if valid and max(x) > min(x) and max(valid) != min(0, min(valid)):
                limits = axes.get_xlim(), axes.get_ylim()
                clip = axes.fill_between(x, y, 0, facecolor="none", edgecolor="none")
                rgba = np.tile(to_rgba(color), (256, 1)).reshape(256, 1, 4)
                rgba[:, 0, 3] = np.linspace(0, appearance.opacity * 0.35, 256)
                image = axes.imshow(rgba, extent=(min(x), max(x), min(0, min(valid)), max(valid)),
                                    origin="lower", aspect="auto", interpolation="bicubic")
                image.set_clip_path(clip.get_paths()[0], transform=axes.transData)
                axes.set_xlim(*limits[0])
                axes.set_ylim(*limits[1])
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
            x = x * dataset.style.x_scale + dataset.style.x_offset
            y = y * dataset.style.y_scale + dataset.style.y_offset
        axes.text(x, y, annotation.text,
            transform=axes.transAxes if annotation.coordinates == "paper" else axes.transData,
            fontproperties=font(annotation.font or style.annotation_font))
    for inset in plot.insets:
        child = axes.inset_axes(inset.box)
        for dataset in visible:
            if inset.dataset_ids and dataset.dataset_id not in inset.dataset_ids:
                continue
            appearance = dataset.style
            child.plot([point.x * appearance.x_scale + appearance.x_offset for point in dataset.points],
                [point.y * appearance.y_scale + appearance.y_offset if point.y is not None else math.nan for point in dataset.points],
                color=appearance.color or "#111111", linewidth=appearance.width_pt, linestyle=_DASH[appearance.dash])
        child.set_xlim(*inset.x_bounds)
        child.set_ylim(*inset.y_bounds)
        for label in (*child.get_xticklabels(), *child.get_yticklabels()):
            label.set_fontproperties(font(style.tick_font))
        child.tick_params(direction=style.tick_direction, width=style.axis_width_pt, length=style.major_tick_length_pt)
    for dimension, spec in (("x", plot.x_axis), ("y", plot.y_axis)):
        if spec.tick_labels:
            getattr(axes, "set_" + dimension + "ticks")(list(spec.tick_labels), list(spec.tick_labels.values()))
        if spec.bounds:
            getattr(axes, "set_" + dimension + "lim")(*spec.bounds)
        if spec.reverse:
            getattr(axes, "invert_" + dimension + "axis")()
    for name, spine in axes.spines.items():
        spine.set_visible(style.frame == "full" or name in {"left", "bottom"})
        spine.set_color(style.axis_color)
        spine.set_linewidth(style.axis_width_pt)
    axes.tick_params(which="major", direction=style.tick_direction, width=style.axis_width_pt,
                     length=style.major_tick_length_pt, colors=style.axis_color, top=False, right=False)
    axes.tick_params(which="minor", direction=style.tick_direction, width=style.axis_width_pt,
                     length=style.minor_tick_length_pt, colors=style.axis_color, top=False, right=False)
    for label in (*axes.get_xticklabels(), *axes.get_yticklabels()):
        label.set_fontproperties(font(style.tick_font))
    if stick_axes is not None:
        for label in stick_axes.get_yticklabels():
            label.set_fontproperties(font(style.tick_font))
    axes.grid(style.grid)
    if style.show_legend and visible:
        axes.legend(loc=style.legend_position, prop=font(style.legend_font), frameon=False)
    return figure


def render_plot(plot: ScientificPlot, *, format: Literal["png", "pdf", "svg"] = "png", dpi: int = 600) -> bytes:
    """Return opaque exports at the document's exact physical page size."""
    from matplotlib import rc_context

    if format not in {"png", "pdf", "svg"} or not 72 <= dpi <= 1200:
        raise ValueError("unsupported_scientific_plot_export")
    with rc_context({"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": plot.identity()}):
        figure = build_figure(plot)
        try:
            stream = io.BytesIO()
            metadata = {"CreationDate": None, "ModDate": None} if format == "pdf" else {"Date": None} if format == "svg" else {}
            figure.savefig(stream, format=format, dpi=dpi, facecolor=plot.style.page.background,
                           transparent=False, metadata=metadata)
            return stream.getvalue()
        finally:
            figure.clear()
