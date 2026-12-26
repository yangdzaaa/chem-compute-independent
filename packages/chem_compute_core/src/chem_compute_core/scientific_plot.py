"""Portable scientific figures: source data, processing, appearance and edits.

Appearance concepts are adapted from Ester Studio 2.2.3
src/results/scientific-plot-editing.ts and scientific-line-presets.ts.
Copyright (c) 2026 Zixuan Zhang. Unofficial Chem Compute adaptation;
see ester_studio_LICENSE.txt. No window, browser or UI framework is required.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum

Finite = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class PlotModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class PlotFont(PlotModel):
    family: str = "Arial"
    size_pt: Positive
    bold: bool = False
    italic: bool = False


class PlotStroke(PlotModel):
    color: str = "#111111"
    width_pt: Nonnegative = 3
    dash: Literal["solid", "dash", "dot", "dash-dot"] = "solid"


class PlotSeriesStyle(PlotStroke):
    color: str | None = None
    visible: bool = True
    marker: Literal["none", "circle", "square", "triangle", "diamond", "cross"] = "none"
    marker_size_pt: Positive = 9
    marker_hollow: bool = True
    marker_edge_width_pt: Nonnegative = 1.5
    opacity: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 1
    fill: Literal["none", "solid", "gradient"] = "none"
    display: Literal["curve", "sticks", "curve_and_sticks"] = "curve"
    x_scale: Finite = 1
    x_offset: Finite = 0
    y_scale: Finite = 1
    y_offset: Finite = 0


class PlotPage(PlotModel):
    width_mm: Positive = 272.29
    height_mm: Positive = 208.41
    left_mm: Nonnegative = 48.726
    right_mm: Nonnegative = 37.844
    top_mm: Nonnegative = 24.172
    bottom_mm: Nonnegative = 34.628
    background: str = "#FFFFFF"

    @model_validator(mode="after")
    def available_area(self) -> PlotPage:
        if (
            self.left_mm + self.right_mm >= self.width_mm
            or self.top_mm + self.bottom_mm >= self.height_mm
        ):
            raise ValueError("plot_page_has_no_drawing_area")
        return self


class PlotAxis(PlotModel):
    label: str
    unit: str | None = None
    bounds: tuple[Finite, Finite] | None = None
    major_ticks: int = Field(default=5, ge=2)
    major_step: Positive | None = None
    minor_ticks: int = Field(default=1, ge=0)
    reverse: bool = False
    scale: Literal["linear", "log"] = "linear"
    tick_labels: dict[float, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def ordered_bounds(self) -> PlotAxis:
        if self.bounds is not None and self.bounds[0] >= self.bounds[1]:
            raise ValueError("plot_axis_bounds_must_increase_use_reverse_to_invert")
        if self.scale == "log" and self.bounds is not None and self.bounds[0] <= 0:
            raise ValueError("plot_log_axis_requires_positive_bounds")
        return self


class PlotStyle(PlotModel):
    profile: str = "chem.compute.scientific-plot.physical.v1"
    page: PlotPage = Field(default_factory=PlotPage)
    axis_color: str = "#000000"
    axis_width_pt: Positive = 1.5
    frame: Literal["full", "axes"] = "full"
    tick_direction: Literal["in", "out", "both"] = "out"
    major_tick_length_pt: Positive = 8
    minor_tick_length_pt: Positive = 4
    grid: bool = False
    show_legend: bool = True
    legend_position: str = "best"
    title_font: PlotFont = Field(default_factory=lambda: PlotFont(size_pt=16))
    axis_font: PlotFont = Field(default_factory=lambda: PlotFont(size_pt=22))
    y_axis_font: PlotFont | None = None
    tick_font: PlotFont = Field(default_factory=lambda: PlotFont(size_pt=18))
    legend_font: PlotFont = Field(default_factory=lambda: PlotFont(size_pt=22))
    annotation_font: PlotFont = Field(default_factory=lambda: PlotFont(size_pt=16))


class PlotSource(PlotModel):
    engine: str | None = None
    task_id: str | None = None
    task_analysis_id: str | None = Field(default=None, exclude_if=lambda v: v is None)
    task_ids: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    point_sources: dict[str, dict[str, Any]] = Field(default_factory=dict, exclude_if=lambda v: not v)
    data_note: str | None = Field(default=None, exclude_if=lambda v: v is None)
    data_status: str | None = Field(default=None, exclude_if=lambda v: v is None)
    output_origin: str | None = Field(default=None, exclude_if=lambda v: v is None)
    analysis_input_identity: dict[str, dict[str, Any]] = Field(default_factory=dict, exclude_if=lambda v: not v)
    source_ref: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    source_sha256: str | None = Field(default=None, exclude_if=lambda v: v is None)
    sample_index: int | None = Field(default=None, exclude_if=lambda v: v is None)
    spectrum_parameters: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)
    field_parameters: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)
    calculation_id: str | None = None
    analysis_id: str | None = None
    input_identity: dict[str, dict[str, Any]] = Field(default_factory=dict)
    output_identity: dict[str, dict[str, Any]] = Field(default_factory=dict)
    parser_contract: str | None = None
    segment_index: int | None = None


class PlotPoint(PlotModel):
    x: Finite
    y: Finite | None
    point_id: str | None = None
    error: Nonnegative | None = None
    error_low: Nonnegative | None = None
    error_high: Nonnegative | None = None


class PlotStick(PlotModel):
    mode_index: int
    frequency_cm1: Finite
    intensity_km_mol: Nonnegative


class SpectrumProcessing(PlotModel):
    version: Literal["chem.compute.ir-processing.v1"] = "chem.compute.ir-processing.v1"
    peak_shape: Literal["lorentzian"] = "lorentzian"
    fwhm_cm1: Positive = 16
    frequency_scale: Positive = 1
    normalize: bool = False
    samples: int = Field(default=1001, ge=2, le=100001)
    padding_fwhm: Positive = 5


class PlotDataset(PlotModel):
    dataset_id: str = Field(min_length=1)
    label: str
    x_unit: str | None = None
    y_unit: str | None = None
    points: list[PlotPoint]
    style: PlotSeriesStyle = Field(default_factory=PlotSeriesStyle)
    source: PlotSource = Field(default_factory=PlotSource)
    raw_sticks: list[PlotStick] = Field(default_factory=list)
    processing: SpectrumProcessing | None = None
    processing_id: str | None = None
    sticks: list[PlotPoint] = Field(default_factory=list)
    stick_unit: str | None = None


class PlotInset(PlotModel):
    inset_id: str
    box: tuple[Finite, Finite, Positive, Positive]
    x_bounds: tuple[Finite, Finite]
    y_bounds: tuple[Finite, Finite]
    dataset_ids: list[str] = Field(default_factory=list)


class PlotAnnotation(PlotModel):
    annotation_id: str = Field(min_length=1)
    text: str
    x: Finite
    y: Finite
    coordinates: Literal["data", "paper"] = "data"
    dataset_id: str | None = None
    point_id: str | None = None
    font: PlotFont | None = None


class PlotGuide(PlotModel):
    guide_id: str = Field(min_length=1)
    axis: Literal["x", "y"]
    value: Finite
    label: str | None = None
    stroke: PlotStroke = Field(default_factory=lambda: PlotStroke(color="#7A7A7A", width_pt=1.5))


class ScientificPlot(PlotModel):
    schema_version: Literal["chem.compute.scientific-plot.v1"] = "chem.compute.scientific-plot.v1"
    figure_id: str = Field(min_length=1)
    title: str
    kind: Literal["line", "spectrum", "scatter", "bar"] = "line"
    x_axis: PlotAxis
    y_axis: PlotAxis
    datasets: list[PlotDataset]
    style: PlotStyle = Field(default_factory=PlotStyle)
    annotations: list[PlotAnnotation] = Field(default_factory=list)
    guides: list[PlotGuide] = Field(default_factory=list)
    insets: list[PlotInset] = Field(default_factory=list)

    @model_validator(mode="after")
    def compatible_datasets(self) -> ScientificPlot:
        identifiers = [dataset.dataset_id for dataset in self.datasets]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("plot_dataset_ids_must_be_unique")
        for dataset in self.datasets:
            if (dataset.x_unit, dataset.y_unit) != (self.x_axis.unit, self.y_axis.unit):
                raise ValueError("plot_overlay_requires_matching_units_or_explicit_data_conversion")
            point_ids = [p.point_id for p in dataset.points if p.point_id is not None]
            if len(set(point_ids)) != len(point_ids):
                raise ValueError("plot_point_ids_must_be_unique_within_dataset")
            if dataset.source.point_sources.keys() - set(point_ids):
                raise ValueError("plot_point_source_target_missing")
        for annotation in self.annotations:
            if annotation.point_id is not None and (not annotation.dataset_id or annotation.coordinates != "data"):
                raise ValueError("plot_point_annotation_requires_dataset_and_data_coordinates")
            if annotation.dataset_id is not None:
                dataset = next((item for item in self.datasets if item.dataset_id == annotation.dataset_id), None)
                if dataset is None or (annotation.point_id is not None and not any(
                    point.point_id == annotation.point_id for point in dataset.points)):
                    raise ValueError("plot_annotation_target_missing")
        for inset in self.insets:
            x, y, width, height = inset.box
            if (x < 0 or y < 0 or x + width > 1 or y + height > 1
                or inset.x_bounds[0] >= inset.x_bounds[1] or inset.y_bounds[0] >= inset.y_bounds[1]
                or set(inset.dataset_ids) - set(identifiers)):
                raise ValueError("invalid_plot_inset")
        return self

    def identity(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True,
                                        separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def process_ir(
    sticks: list[PlotStick], processing: SpectrumProcessing
) -> tuple[list[PlotPoint], str]:
    """Project the single shared Ester IR implementation into plot points."""
    identity = hashlib.sha256(
        json.dumps(
            {
                "sticks": [stick.model_dump() for stick in sticks],
                "processing": processing.model_dump(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    spectrum = build_infrared_spectrum({
        "vibfreqs": [stick.frequency_cm1 for stick in sticks],
        "vibirs": [stick.intensity_km_mol for stick in sticks]},
        source_sha256="", segment_index=0, processing={
            "fwhm_cm1": processing.fwhm_cm1, "frequency_scale_factor": processing.frequency_scale,
            "normalized": processing.normalize, "samples": processing.samples,
            "range_padding_fwhm": processing.padding_fwhm})
    return [PlotPoint(**point) for point in spectrum["points"]], identity


def ester_line_style(*, page: PlotPage, hollow: bool = True) -> tuple[PlotStyle, PlotSeriesStyle]:
    """Ester font/stroke preset; the caller explicitly selects page and margins."""
    # Ported physical stroke/font values; page margins stay explicit in mm.
    style = PlotStyle(
        profile="ester-studio.scientific-line.v2.2.3",
        page=page,
        axis_color="#283238",
        axis_width_pt=0.75,
        tick_direction="in",
        title_font=PlotFont(size_pt=12),
        axis_font=PlotFont(size_pt=12),
        y_axis_font=PlotFont(size_pt=11.5),
        tick_font=PlotFont(size_pt=9),
        annotation_font=PlotFont(size_pt=9),
        legend_font=PlotFont(size_pt=10),
    )
    series = PlotSeriesStyle(
        color="#249972",
        width_pt=1.5,
        marker="circle",
        marker_size_pt=5,
        marker_edge_width_pt=0.8,
        marker_hollow=hollow,
    )
    return style, series
