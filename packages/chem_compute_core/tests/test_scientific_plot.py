from __future__ import annotations

import io

import pytest
from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum
from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotPage,
    PlotPoint,
    PlotStick,
    ScientificPlot,
    SpectrumProcessing,
    ester_line_style,
    process_ir,
)
from chem_compute_core.scientific_plot_render import build_figure, render_plot
from PIL import Image
from pydantic import ValidationError


def example():
    return ScientificPlot(figure_id="energy", title="Energy", x_axis=PlotAxis(label="Step"),
        y_axis=PlotAxis(label="Energy (eV)", unit="eV"), datasets=[
            PlotDataset(dataset_id="energy", label="Energy", y_unit="eV", points=[
                PlotPoint(x=0, y=-2), PlotPoint(x=1, y=None), PlotPoint(x=2, y=-3, error=0.1)])])


def test_processing_reuses_existing_ester_kernel_and_preserves_zero_intensity():
    sticks = [PlotStick(mode_index=1, frequency_cm1=-10, intensity_km_mol=0),
              PlotStick(mode_index=2, frequency_cm1=1000, intensity_km_mol=20)]
    points, identity = process_ir(sticks, SpectrumProcessing())
    existing = build_infrared_spectrum({"vibfreqs": [-10, 1000], "vibirs": [0, 20]}, source_sha256="source", segment_index=0)
    assert [{"x": point.x, "y": point.y} for point in points] == existing["points"]
    normalized, changed = process_ir(sticks, SpectrumProcessing(normalize=True, frequency_scale=0.98))
    assert identity != changed and max(point.y for point in normalized) == 1
    assert sticks[0].frequency_cm1 == -10 and sticks[0].intensity_km_mol == 0


def test_portable_roundtrip_and_incompatible_overlay():
    plot = example()
    assert ScientificPlot.model_validate_json(plot.model_dump_json()).identity() == plot.identity()
    raw = plot.model_dump()
    raw["datasets"].append({**raw["datasets"][0], "dataset_id": "other", "y_unit": "Hartree"})
    with pytest.raises(ValidationError, match="matching_units"):
        ScientificPlot.model_validate(raw)


def test_renderer_keeps_gaps_and_physical_dimensions_without_cropping():
    plot = example()
    figure = build_figure(plot)
    axes = figure.axes[0]
    assert axes.lines[0].get_ydata()[1] != axes.lines[0].get_ydata()[1]
    assert axes.get_xlabel() == "Step" and axes.spines["top"].get_visible()
    assert axes.xaxis.label.get_fontsize() == 22
    width, height = plot.style.page.width_mm / 25.4, plot.style.page.height_mm / 25.4
    png = render_plot(plot)
    image = Image.open(io.BytesIO(png))
    assert image.size == (int(width * 600), int(height * 600))
    assert image.getpixel((0, 0))[:3] == (255, 255, 255)
    assert render_plot(plot, format="pdf").startswith(b"%PDF-")
    assert render_plot(plot, format="svg") == render_plot(plot, format="svg")


def test_ester_style_is_explicit_font_and_stroke_preset():
    page = PlotPage(width_mm=120, height_mm=100, left_mm=25, right_mm=10, top_mm=12, bottom_mm=20)
    style, series = ester_line_style(page=page)
    assert style.page == page and style.axis_font.size_pt == 12
    assert style.y_axis_font.size_pt == 11.5 and series.width_pt == 1.5
