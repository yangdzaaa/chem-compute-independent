"""Physical and provenance checks at the field-to-figure boundary."""

from __future__ import annotations

import io
import re
from itertools import pairwise

import numpy as np
import pytest
from chem_compute_core.project_field import (
    ProjectFieldError,
    field_grid_payload,
    field_sampling,
    read_scalar_block,
)
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import SERIES_PALETTE, build_figure, render_plot

from chem_compute_core import scalar_analysis as scalar


def grid():
    return dict(dimensions=[3, 2, 1], values=[1, 5, 2, 6, 4, 8], origin=[1, -2, 3],
                step_vectors=[[1, .5, 0], [.5, 1, 0], [0, 0, 1]], unit="eV",
                component="spin_up", source_sha256="a" * 64, grid_pbc=[True, False, True])


def test_oblique_mixed_boundaries_and_nonperiodic_cube():
    g = grid()
    indices = [[2.5, .5, -3], [-.5, .5, 1], [3, 0, 0], [1, 1.1, 0], [1, 0, 0]]
    coords = np.array(indices) @ g["step_vectors"] + g["origin"]
    assert scalar.sample(g, coords) == [4.5, 4.5, 1, None, 2]
    plane = scalar.slice_grid(g, origin=g["origin"], u=[3, 1.5, 0], v=[.5, 1, 0], shape=[7, 2])
    assert plane["values"][0] == [1, 5]
    assert plane["values"][-1] == pytest.approx([1, 5], abs=1e-12)
    assert plane["component"] == "spin_up" and plane["grid_pbc"] == g["grid_pbc"]
    del g["grid_pbc"]
    g["structure"] = {"pbc": [True] * 3}
    assert scalar.sample(g, coords) == [None, None, None, None, 2]
    with pytest.raises(ValueError, match="grid_pbc"):
        scalar.sample(dict(g, grid_pbc=["False", True, True]), coords)


def test_reader_boundary_is_independent_of_the_later_structure_overlay():
    shared = {"pbc": [True, False, False]}
    args = dict(sampling=field_sampling([2, 1, 1]), values=np.array([1, 3]).reshape(2, 1, 1),
                origin=[0, 0, 0], cell=np.diag([2, 1, 1]), structure=shared,
                component="potential", available_components=["potential"], unit="eV")
    field = field_grid_payload(**args)
    isolated = field_grid_payload(**args, grid_pbc=[False] * 3)
    shared["pbc"][0] = False
    assert scalar.sample(field, [[1.5, 0, 0]]) == [2]
    assert scalar.sample(isolated, [[1.5, 0, 0]]) == [None]


def test_quantitative_metadata_and_region():
    g = grid()
    with pytest.raises(ValueError, match="full_grid"):
        scalar.integrate(dict(g, source_dimensions=[6, 2, 1]))
    with pytest.raises(ValueError, match="angstrom"):
        scalar.integrate(dict(g, length_unit="bohr"))
    with pytest.raises(ValueError, match="unit"):
        scalar.integrate(dict(g, unit=" "))
    args = dict(start=g["origin"], end=[4, -.5, 3], samples=4)
    profile = scalar.profile(dict(g, source_dimensions=[6, 2, 1]), **args)
    assert profile["display_only"] is True
    assert profile["source_dimensions"] == [6, 2, 1]
    result = scalar.integrate(g, axis=1, bounds=[[1, -2, 2], [2, -.9, 4]])
    assert result["selected_points"] == 3 and result["integral"] == pytest.approx(6)
    assert result["charge_displacement"]["layer_integrals"] == pytest.approx([2.25, 3.75])
    assert result["component"] == "spin_up"


def test_closed_decimal_bounds_include_the_endpoint_but_not_a_nearby_node():
    field = dict(grid(), dimensions=[4, 1, 1], values=[1, 1, 1, 1], origin=[0, 0, 0],
                 step_vectors=np.diag([.1, 1, 1]).tolist())
    full = scalar.integrate(field, axis=0, bounds=[[0, 0, 0], [.3, 1, 1]])
    assert full["selected_points"] == 4 and full["integral"] == pytest.approx(.4)
    assert 0 < full["bounds_roundoff_angstrom"][0] < 1e-14
    assert full["charge_displacement"]["layer_integrals"] == pytest.approx([.1]*4)
    cut = scalar.integrate(field, bounds=[[0, 0, 0], [.3-1e-10, 1, 1]])
    assert cut["selected_points"] == 3 and cut["integral"] == pytest.approx(.3)


def test_derived_field_cannot_inherit_the_first_component_identity():
    first = dict(grid(), value_range=[1, 8], path="LOCPOT", component_semantics={"role": "up"})
    second = dict(grid(), component="spin_down")
    delta = scalar.combine([first, second], coefficients=[1, -1])
    assert delta["source_sha256"] is None and delta["value_range"] == [0, 0]
    assert delta["component"] == "derived" and "component_semantics" not in delta
    assert "path" not in delta and len(set(delta["derivation"]["source_identities"])) == 2
    assert scalar.integrate(delta)["derivation"] == delta["derivation"]
    with pytest.raises(ValueError, match="alignment"):
        scalar.combine([first, dict(second, grid_pbc=[False]*3)], coefficients=[1, -1])


def test_mesh_inherits_display_limit_of_sampled_mapping():
    g = dict(grid(), dimensions=[2, 2, 2], values=list(range(8)))
    mapping = dict(g, source_dimensions=[4, 4, 4], component="spin_down")
    mesh = scalar.isosurface(g, level=3.5, mapping=mapping)
    assert mesh["display_only"] and mesh["mapping_source"]["display_only"]
    assert mesh["mapping_source"]["component"] == "spin_down"
    assert mesh["component"] == "spin_up" and mesh["mapping_unit"] == "eV"


def test_sparse_sampling_still_validates_skipped_voxels():
    sampling = field_sampling([2, 2, 2], max_points=1)
    raw = b"1D0 0 0 0\n0 0 nan 0\n"
    with pytest.raises(ProjectFieldError, match="nonfinite"):
        read_scalar_block(io.BytesIO(raw), [2, 2, 2], sampling=sampling)
    with pytest.raises(ProjectFieldError, match="sampling"):
        read_scalar_block(io.BytesIO(raw), [1, 2, 4], sampling=sampling)
    with pytest.raises(ProjectFieldError, match="axes"):
        read_scalar_block(io.BytesIO(raw), [2, 2, 2], sampling=sampling, file_axes=[0, 0, 2])


def plot(kind="line", **kwargs):
    return ScientificPlot(
        figure_id="test", kind=kind, title="Signals", x_axis=dict(label="Distance", unit="m"),
        y_axis=dict(label="Stress [Pa]", unit="Pa"),
        datasets=[dict(dataset_id=label, label=label, x_unit="m", y_unit="Pa",
                       points=[dict(x=i, y=y) for i, y in enumerate([1, None, 0, 1])])
                  for label in ["_A", "B"]], **kwargs)


def test_line_gaps_still_show_isolated_values_and_legend():
    document = plot()
    figure = build_figure(document)
    ax = figure.axes[0]
    assert ax.get_xlabel() == "Distance (m)" and ax.get_ylabel() == "Stress (Pa)"
    assert [text.get_text() for text in ax.legend_.texts] == ["_A", "B"]
    assert ax.lines[0].get_marker() == "o" and ax.lines[0].get_markevery() == [0]
    assert np.isnan(ax.lines[0].get_ydata()[1])


def test_legend_for_secondary_sticks_and_scatter_inset():
    document = plot("scatter", insets=[dict(inset_id="zoom", box=(.3, .3, .3, .3),
                                           x_bounds=(.5, 3), y_bounds=(0, 2), dataset_ids=["B"])])
    first = document.datasets[0]
    first.style.display = "sticks"
    first.stick_unit = "N"
    first.sticks = first.points
    figure = build_figure(document)
    ax, twin = figure.axes
    assert [text.get_text() for text in ax.legend_.texts] == ["_A", "B"]
    assert twin.get_ylabel() == "Stick intensity (N)"
    assert not ax.spines["right"].get_visible() and twin.spines["right"].get_linewidth() == .9
    assert twin.yaxis.get_major_ticks()[0].tick2line.get_markeredgewidth() == .9
    line, = ax.child_axes[0].lines
    assert line.get_color() == SERIES_PALETTE[1] and line.get_linestyle() == "None"
    assert line.get_marker() == "o" and line.get_markersize() == 9


def test_inset_wavenumber_labels_fit_without_shrinking_type():
    document = plot(insets=[dict(inset_id="peak", box=(.37, .44, .35, .35),
                                 x_bounds=(4300, 4400), y_bounds=(0, .8))])
    document.x_axis.reverse = True
    figure = build_figure(document)
    figure.canvas.draw()
    inset = figure.axes[0].child_axes[0]
    labels = inset.get_xticklabels()
    assert inset.xaxis_inverted() and 2 <= len(labels) <= 5
    assert all(label.get_fontsize() == 18 for label in labels)
    bounds = [label.get_window_extent() for label in labels]
    assert all(left.x0 > right.x1 for left, right in pairwise(bounds))


def test_bar_series_do_not_obscure_each_other_or_replace_missing_by_zero():
    document = plot("bar")
    a, b = build_figure(document).axes[0].containers
    assert a[0].get_x() + a[0].get_width() <= b[0].get_x() + 1e-12
    assert a[1].get_height() != a[1].get_height() and b[2].get_height() == 0


def test_host_tight_bbox_cannot_change_page_or_transparency():
    from matplotlib import rc_context
    from PIL import Image

    document = plot()
    with rc_context({"savefig.bbox": "tight", "savefig.transparent": True}):
        image = Image.open(io.BytesIO(render_plot(document, dpi=100)))
    assert image.size == (int(272.29 * 100 / 25.4), int(208.41 * 100 / 25.4))
    assert image.getpixel((0, 0)) == (255, 255, 255, 255)


def test_gradient_does_not_hide_later_series_or_fill_across_gaps():
    document = plot()
    document.datasets[0].style.fill = "gradient"
    document.datasets[1].style.y_offset = 15
    document.datasets[1].style.x_offset = 8
    ax = build_figure(document).axes[0]
    assert ax.get_ylim()[1] >= 16 and ax.get_xlim()[1] >= 11
    assert b"/Subtype /Image" not in render_plot(document, format="pdf")
    assert b"<image" not in render_plot(document, format="svg")
    path = ax.collections[-1].get_clip_path().get_fully_transformed_path()
    assert list(path.codes).count(path.MOVETO) == 2
    document.datasets[1].style.visible = False
    solo = build_figure(document).axes[0]
    assert solo.get_xlim()[0] < 0 and solo.get_xlim()[1] > 3 and solo.get_ylim()[1] > 1
    assert np.all(solo.collections[-1].get_array()[:, :, 3] == 1)


def test_slice_colorbar_stays_vector_with_missing_cells():
    plane = dict(values=[[0, 1, 2], [1, 2, 3], [2, 3, None]], u=[2, 0, 0], v=[.3, 1, 0], unit="eV")
    assert b"/Subtype /Image" not in scalar.render_slice(plane, format="pdf")
    assert b"<image" not in scalar.render_slice(plane, format="svg")


@pytest.mark.parametrize("width, height", [(272.29, 208.41), (522.31, 208.41), (522.31, 416.82)])
def test_page_layout_does_not_scale_type_strokes_or_markers(width, height):
    doc = plot("scatter", style={"page": {"width_mm": width, "height_mm": height}})
    figure = build_figure(doc)
    ax = figure.axes[0]
    rect = ax.get_position()
    margins = [rect.x0 * width, (1-rect.x1) * width, (1-rect.y1) * height, rect.y0 * height]
    assert margins == pytest.approx([48.726, 37.844, 24.172, 34.628])
    assert [ax.title.get_fontsize(), ax.xaxis.label.get_fontsize(), ax.get_xticklabels()[0].get_fontsize(),
            ax.legend_.texts[0].get_fontsize()] == [16, 22, 18, 22]
    assert ax.spines["left"].get_linewidth() == 1.5
    assert ax.lines[0].get_linewidth() == 3 and ax.lines[0].get_markersize() == 9
    assert len(ax.get_xticks()) == 5 and len(ax.get_xticks(minor=True)) == 4
    pdf = render_plot(doc, format="pdf")
    page = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", pdf)
    assert [float(v)*25.4/72 for v in page.groups()] == pytest.approx([width, height])


def test_grid_arithmetic_tracks_actual_content_and_rejects_unitless_products():
    a = grid()
    b = dict(a, values=np.zeros((3, 2, 1)))
    delta = scalar.combine([a, b], coefficients=[1, -1])
    assert len(set(delta["derivation"]["source_identities"])) == 2
    with pytest.raises(ValueError, match="unit"):
        scalar.combine([dict(a, unit="Not provided")] * 2, coefficients=[1, 1], operation="product")
    with pytest.raises(ValueError, match="coefficient"):
        scalar.combine([a, b], coefficients=[[1], [1]])


def test_oblique_integral_matches_direct_node_selection():
    rng = np.random.default_rng(19)
    dims = [9, 8, 7]
    steps = np.array([[.8, .3, -.25], [.1, -.7, .2], [-.3, .1, 1.3]])
    values = rng.normal(size=dims)
    g = dict(grid(), dimensions=dims, values=values, step_vectors=steps)
    low, high = np.array([[1.25, -4.2, .86], [4.85, -1.08, 7.31]])
    positions = g["origin"] + np.moveaxis(np.indices(dims), 0, -1) @ steps
    mask = ((positions >= low) & (positions <= high)).all(axis=-1)
    volume = abs(np.dot(np.cross(*steps[:2]), steps[2]))
    for axis in range(3):
        result = scalar.integrate(g, axis=axis, bounds=[low, high])
        assert result["selected_points"] == mask.sum()
        assert result["integral"] == pytest.approx(values[mask].sum() * volume)
        expected = np.where(mask, values, 0).sum(axis=tuple(i for i in range(3) if i != axis))
        assert result["charge_displacement"]["layer_integrals"] == pytest.approx(expected * volume)
