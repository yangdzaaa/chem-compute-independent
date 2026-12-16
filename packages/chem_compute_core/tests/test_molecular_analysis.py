from __future__ import annotations

import copy
import importlib
import io
from pathlib import Path

import numpy as np
import pytest
from chem_compute_core.molecular_scene import MolecularScene, render_animation, render_scene
from PIL import Image

from chem_compute_core import molecular_analysis as molecular
from chem_compute_core import scalar_analysis as scalar


@pytest.fixture
def document():
    return molecular.result_document({
        "atomnos": [1, 1], "atommasses": [1, 1], "atomcoords": [[[0, 0, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 1.1]]],
        "scfenergies": [-10, -11], "moenergies": [[-10, -5, 2], [-9, 1, 3]], "homos": [1, 0],
        "etenergies": [20000, 25000, 30000], "etoscs": [0, .5],
        "vibfreqs": [-10, 1000], "vibramans": [5, 20], "vibirs": [0, 10],
        "vibdisps": [[[0, 0, 1], [0, 0, -1]], [[0, 0, -1], [0, 0, 1]]],
        "temperature": 298.15, "pressure": 1, "entropy": .001, "freeenergy": -1,
    }, engine="orca", source={"sha256": "a" * 64, "segment_index": 0})


@pytest.mark.parametrize("shape", ["gaussian", "lorentzian"])
def test_dense_spectrum_preserves_unit_area_kernel_and_reference_values(shape):
    import math

    from chem_compute_core.molecular_analysis import spectrum

    frequencies = list(range(100, 600, 2))
    strengths = [i % 7 for i in range(len(frequencies))]
    doc = {"analysis_id": "dense-analytic", "data": {"vibfreqs": frequencies, "vibirs": strengths}}
    fwhm = 15
    result = spectrum(doc, kind="ir", fwhm=fwhm, peak_shape=shape, samples=4097)
    for point in result["points"][::311]:
        delta = [(point["x"] - center) / fwhm for center in frequencies]
        if shape == "gaussian":
            kernel = [math.sqrt(4 * math.log(2) / math.pi) / fwhm * math.exp(-4 * math.log(2) * d * d) for d in delta]
        else:
            kernel = [2 / (math.pi * fwhm) / (1 + 4 * d * d) for d in delta]
        assert point["y"] == pytest.approx(math.fsum(w * k for w, k in zip(strengths, kernel, strict=True)))


def test_uv_vis_missing_oscillator_dark_state_and_energy_wavelength_view(document):
    ev = molecular.spectrum(document, kind="uv_vis", fwhm=.1, bounds=[.1, 10], samples=100001)
    integral = np.trapezoid([p["y"] for p in ev["points"]], [p["x"] for p in ev["points"]])
    assert integral == pytest.approx(.5, rel=1e-5)
    assert ev["sticks"][0]["weight"] == 0
    assert len(ev["omitted"]) == 1
    nm = molecular.spectrum(document, kind="uv_vis", fwhm=.1, axis="nm", samples=501)
    assert nm["y_unit"] == "f/eV"
    assert nm["sticks"][1]["x"] == pytest.approx(400)
    assert nm["processing_id"] != ev["processing_id"]
    density = molecular.spectrum(
        document, kind="uv_vis", fwhm=.1, axis="nm", wavelength_density=True,
        bounds=[300, 600], samples=10001,
    )
    assert density["y_unit"] == "f/nm" and density["fwhm_unit"] == "eV"
    assert density["processing_id"] != nm["processing_id"]
    assert density["sticks"] == nm["sticks"]
    area = np.trapezoid([p["y"] for p in density["points"]], [p["x"] for p in density["points"]])
    assert area == pytest.approx(integral, rel=1e-6)
    with pytest.raises(ValueError, match="wavelength_density_requires_uv_vis_nm"):
        molecular.spectrum(document, kind="ir", fwhm=10, wavelength_density=True)


def test_spin_channels_and_raw_raman_frequency_are_preserved(document):
    channels = molecular.frontier_orbitals(document)["channels"]
    assert [row["gap"] for row in channels] == [7, 10]
    assert channels[0]["spin"] == "alpha" and channels[1]["spin"] == "beta"
    restricted = {**document, "data": {**document["data"], "moenergies": [[-10, -5, 2]], "homos": [1, 0], "mult": 2}}
    assert [row["occupation"] for row in molecular.frontier_orbitals(restricted)["channels"][0]["orbitals"]] == [2, 1, 0]
    raman = molecular.spectrum(document, kind="raman", fwhm=10,
        laser_wavelength_nm=532, temperature_k=298.15, scale_factor=.95, activity_convention="static")
    assert raman["sticks"][0]["x"] == 950
    assert raman["sticks"][0]["frequency_cm1"] == 1000
    assert len(raman["omitted"]) == 1
    assert molecular.tables(document)["thermochemistry"]["entropy"] == .001
    with pytest.raises(ValueError, match="raman_requires"):
        molecular.spectrum(document, kind="raman", fwhm=10)


def test_vibration_amplitude_frame_identity_and_trajectory_alignment(document):
    previous = copy.deepcopy(document)
    animation = molecular.vibration_frames(document, mode_index=1, amplitude_angstrom=.3, frame_count=4)
    assert animation["frames"][1][1][2] == pytest.approx(1.4)
    assert document == previous
    trace = molecular.trajectory(document, coordinate=[0, 1])
    assert trace["frames"][1]["coordinate"] == pytest.approx(1.1)
    assert trace["frames"][1]["relative_energy_ev"] == -1
    document["data"]["scfenergies"].append(-12)
    assert all(row["energy_ev"] is None for row in molecular.trajectory(document)["frames"])


@pytest.fixture
def grid():
    steps = np.array([[.5, 0, 0], [.1, .5, 0], [0, 0, .5]])
    positions = np.moveaxis(np.indices((7, 7, 7)), 0, -1) @ steps
    values = positions.sum(axis=-1)
    return {"dimensions": [7, 7, 7], "values": values.ravel().tolist(), "origin": [0, 0, 0],
        "step_vectors": steps.tolist(), "unit": "e/angstrom^3", "source_sha256": "b" * 64}


def test_oblique_grid_sampling_contour_integrals_and_arithmetic(grid):
    assert scalar.sample(grid, [[.6, .5, .5], [-1, 0, 0]]) == [pytest.approx(1.6), None]
    profile = scalar.profile(grid, start=[0, 0, 0], end=[1, 1, 1], samples=3)
    assert profile["points"][-1]["y"] == pytest.approx(3)
    plane = scalar.slice_grid(grid, origin=[0, 0, 0], u=[2, 0, 0], v=[.4, 2, 0], shape=[20, 20], contours=[2])
    assert plane["contours"]
    total = scalar.integrate(grid, axis=1)
    expected = sum(grid["values"]) * .125
    assert total["integral"] == pytest.approx(expected)
    assert total["charge_displacement"]["cumulative_integrals"][-1] == pytest.approx(expected)
    difference = scalar.combine([grid, grid], coefficients=[1, -1])
    assert max(abs(v) for v in difference["values"]) == 0
    shifted = {**grid, "origin": [.01, 0, 0]}
    with pytest.raises(ValueError, match="alignment"):
        scalar.combine([grid, shifted], coefficients=[1, -1])
    with pytest.raises(ValueError, match="full_grid"):
        scalar.integrate({**grid, "downsample": {"applied": True}})


def test_isosurface_mapping_geometry_and_headless_scene_export(grid):
    mesh = scalar.isosurface(grid, level=3, mapping=grid)
    assert mesh["surface_area_angstrom2"] > 0
    assert all(value == pytest.approx(3, abs=1e-6) for value in mesh["mapping_values"] if value is not None)
    scene = MolecularScene(scene_id="sample", atomnos=[1, 1],
        frames=[[[0, 0, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, 1.2]]],
        measurements=[[0, 1]])
    before = scene.model_dump()
    for format, signature in (("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<?xml")):
        assert render_scene(scene, format=format).startswith(signature)
    gif = render_animation(scene, dpi=72)
    with Image.open(io.BytesIO(gif)) as image:
        assert image.n_frames == 2
    assert scene.model_dump() == before
    with pytest.raises(ValueError, match="cancelled"):
        render_animation(scene, cancelled=lambda: True)


def test_fixed_ester_backend_modules_import_without_desktop_or_executable(monkeypatch):
    from chem_compute_core.multiwfn_backend import capabilities

    root = Path(__file__).parents[1] / "src/chem_compute_core/_ester"
    for path in root.glob("*.py"):
        importlib.import_module("chem_compute_core._ester." + path.stem)
    monkeypatch.delenv("CHEM_COMPUTE_MULTIWFN_EXECUTABLE", raising=False)
    assert capabilities()["configured"] is False
    assert {"interaction", "surface", "hirshfeld", "excitation", "reactivity"} <= set(capabilities()["families"])


def test_plot_sticks_transforms_insets_and_svg_preserve_raw_values():
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotInset,
        PlotPoint,
        PlotSeriesStyle,
        ScientificPlot,
    )
    from chem_compute_core.scientific_plot_render import render_plot

    plot = ScientificPlot(figure_id="spectrum", title="Spectrum", x_axis=PlotAxis(label="eV"),
        y_axis=PlotAxis(label="Intensity"), datasets=[PlotDataset(dataset_id="a", label="A",
            points=[PlotPoint(x=1, y=.2), PlotPoint(x=2, y=1)], sticks=[PlotPoint(x=2, y=1)],
            style=PlotSeriesStyle(display="curve_and_sticks", y_offset=.5))],
        insets=[PlotInset(inset_id="zoom", box=(.6, .6, .3, .3), x_bounds=(1.5, 2.5), y_bounds=(.5, 2))])
    before = plot.model_dump()
    assert render_plot(plot, format="svg").startswith(b"<?xml")
    assert plot.model_dump() == before


def test_affine_slice_vector_export_matches_physical_plane(grid):
    plane = scalar.slice_grid(grid, origin=[0, 0, 0], u=[2, 0, 0], v=[.4, 2, 0], shape=[10, 10])
    assert scalar.render_slice(plane, format="svg", dpi=72).startswith(b"<?xml")


@pytest.mark.parametrize("scale", [2, -2])
def test_plot_display_transform_preserves_asymmetric_uncertainty(scale):
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSeriesStyle,
        ScientificPlot,
    )
    from chem_compute_core.scientific_plot_render import build_figure

    plot = ScientificPlot(figure_id="uncertainty", title="", x_axis=PlotAxis(label="x"),
        y_axis=PlotAxis(label="y"), datasets=[PlotDataset(dataset_id="a", label="A",
            points=[PlotPoint(x=1, y=4, error_low=1, error_high=3)],
            style=PlotSeriesStyle(y_scale=scale, y_offset=5))])
    before = plot.model_dump()
    figure = build_figure(plot)
    try:
        segment = figure.axes[0].collections[0].get_segments()[0]
        assert sorted(segment[:, 1]) == pytest.approx(sorted([3 * scale + 5, 7 * scale + 5]))
        assert plot.model_dump() == before
    finally:
        figure.clear()
