"""Regression must follow the source declarations and the selected raw lag samples."""

import math

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from chem_compute_md.local_output import parse_md_artifacts
from chem_compute_md.msd_fit import fit_msd
from chem_compute_md.msd_profile import GromacsMsdParameters
from packages.chem_compute_md.tests.test_md_time_origin import make
from packages.chem_compute_md.tests.test_msd_fit import params
from packages.chem_compute_md.tests.test_msd_profile import settings
from packages.chem_compute_md.tests.test_xvg_plot import bundle

ROWS = "0 0\n1 0.006\n2 0.012\n3 0.018\n"
LABELS = '@ xaxis label "Time (ps)"\n@ yaxis label "MSD (nm^2)"\n'


def parse(tmp_path, text, *, index=None, **changes):
    source = bundle(tmp_path, text)
    f = parse_md_artifacts(
        source,
        include_plot_data=True,
        include_sampling_diagnostics=True,
        msd_fit_parameters=params(fit_start=0, fit_end=3, **changes),
        msd_series_index=index,
    ).data["files"][0]
    fit = f["msd_fit_diagnostics"]
    assert fit["qualification"] == "not_evaluated"
    assert fit["source_sha256"] == f["plot_data"]["source_sha256"] == source.artifacts[0].sha256
    return fit, f


@pytest.mark.parametrize(
    "x,y,time_unit,msd_unit,candidate",
    [
        ("Time (ps)", r"MSD (nm\S2\N)", "ps", "nm^2", 1e-5),
        ("tau [ns]", "Mean square displacement [nm²]", "ns", "nm^2", 1e-8),
        ("Time / fs", "MSD / A^2", "fs", "angstrom^2", 1e-4),
        ("Lag time (femtoseconds)", "MSD (Å²)", "fs", "angstrom^2", 1e-4),
        (r"\xt\f{} (ps)", "MSD (nm2)", "ps", "nm^2", 1e-5),
        (r"\xD\f{}t (ps)", "MSD (nm2)", "ps", "nm^2", 1e-5),
        ("τ (s)", "MSD (m²)", "s", "m^2", 10),
        ("ps", "nm²", "ps", "nm^2", 1e-5),
    ],
)
def test_explicit_conversions(tmp_path, x, y, time_unit, msd_unit, candidate):
    text = f'@ xaxis label "{x}"\n@ yaxis label "{y}"\n'
    fit, f = parse(tmp_path, text + ROWS, time_unit=time_unit, msd_unit=msd_unit)
    assert fit["candidate_diffusion_cm2_s"] == pytest.approx(candidate)
    assert fit["header_evidence"]["unit_source"] == dict(
        time="header_and_caller", msd="header_and_caller"
    )
    assert f["plot_data"]["y_axis_label"] == y


@pytest.mark.parametrize(
    "header,reason",
    [
        ('@ xaxis label "Time (ns)"', "unit"),
        ('@ xaxis label "Time (fs)"\n@ yaxis label "MSD (A^2)"', "unit"),
        ('@ yaxis label "MSD (Å²)"', "unit"),
        ('@ yaxis label "MSD (nm)"', "unit"),
        ('@ yaxis label "RMSD (nm)"', "observable"),
        ('@ yaxis label "Energy (nm²)"', "observable"),
        ('@ xaxis label "Step (ps)"', "time_axis"),
        ('@ xaxis label "Simulation time (ps)"', "time_axis"),
        ('@ xaxis label "Time (ps) / ns"', "unit"),
        ('@ xaxis label "Time (ps"', "unit"),
        ('@ xaxis label "-ps"', "unit"),
        ('@ s0 legend "Water (Å²)"', "unit"),
        ('@ s0 legend "MSD_xy (nm²)"', "dimension"),
        ('@ s0 legend "x"', "dimension"),
        ('@ title "Root mean squared displacement"', "observable"),
        ('@ title "MSD (nm²) vs time (fs)"', "unit"),
        ('@ s0 legend "RMSD_solvent"', "observable"),
        ('@ s0 legend "MSD standard error"', "observable"),
        ('@ yaxis label "MSD (nm²)"\n@ s0 legend "RMSD"', "observable"),
        ('@ yaxis label "MSD (nm²)"\n@ s0 legend "MSD (Å²)"', "unit"),
        ('@ yaxis label "MSD (nm²)"\n@ s0 legend "MSD (nm)"', "unit"),
        ('@ yaxis label "MSD (xy) (nm²)"', "dimension"),
        ('@ title "Lateral mean square displacement"', "dimension"),
        ('@ s0 legend "MSD (1D)"', "dimension"),
    ],
)
def test_inconsistent_source_blocks_only_estimate(tmp_path, header, reason):
    fit, f = parse(tmp_path, header + "\n" + ROWS)
    assert fit["status"] == "unavailable" and fit["reason"] == f"xvg_msd_{reason}_conflict"
    assert "candidate_diffusion_cm2_s" not in fit
    assert f["plot_data"]["series"][0]["points"] == [[0, 0], [1, 0.006], [2, 0.012], [3, 0.018]]


def test_no_units_means_explicit_user_units_only(tmp_path):
    for header in (
        "",
        '@ s0 legend "Protein (A)"\n',
        '@ xaxis label "Time"\n@ yaxis label "MSD"\n',
    ):
        fit, f = parse(tmp_path, header + ROWS, msd_unit="angstrom^2", time_unit="fs")
        assert "units_not_declared" in f["plot_data"]["warnings"]
        assert fit["header_evidence"]["unit_source"] == dict(time="caller", msd="caller")
        assert fit["candidate_diffusion_cm2_s"] == pytest.approx(1e-4)


def test_repeated_labels_are_checked_across_the_entire_source(tmp_path):
    first = LABELS + "0 0\n1 .006\n"
    last = '@ yaxis label "MSD (nm\\S2\\N)"\n2 .012\n3 .018\n'
    middle = '@ title "MSD (nm²) vs time (ps)"\n@ xaxis label "Time [ps]"\n'
    fit, _ = parse(tmp_path, first + middle + last)
    assert fit["fit_count"] == 4
    for bad in ['@ XAXIS label "Time (ns)"', '@ xaxis label "Time (ps)" junk']:
        fit, f = parse(tmp_path, first + bad + "\n" + LABELS + last)
        assert fit["reason"] == f["sampling_diagnostics"]["reason"] == "xvg_metadata_conflict"
        assert "xaxis" in f["header_conflicts"]
        assert "xvg_metadata_conflict" in f["plot_data"]["warnings"]
        assert f["plot_data"]["row_count"] == 4
    fit, f = parse(tmp_path, first + LABELS + ROWS)
    assert fit["reason"] == "time_not_strictly_increasing"
    assert f["plot_data"]["row_count"] == 6


def test_series_identity_and_component_count(tmp_path):
    text = LABELS + '@ s0 legend "MSD (x)"\n@ s1 legend "MSD (xy)"\n'
    text += "0 0 0\n1 .002 .004\n2 .004 .008\n3 .006 .012\n"
    assert parse(tmp_path, text)[0]["reason"] == "expected_single_static_atom_group"
    assert parse(tmp_path, text, index=2)[0]["reason"] == "xvg_msd_series_not_found"
    assert parse(tmp_path, text, index=0)[0]["reason"] == "xvg_msd_dimension_conflict"
    assert parse(tmp_path, LABELS + '@ s1 legend "MSD"\n' + ROWS)[0]["reason"] == (
        "xvg_msd_series_mismatch"
    )
    for index in (0, 1):
        fit, f = parse(tmp_path, text, index=index, dimensions=index + 1)
        assert fit["header_evidence"]["series_index"] == index
        assert fit["candidate_diffusion_cm2_s"] == pytest.approx(1e-5)
        assert len(f["plot_data"]["series"]) == 2
    conflict = text + '@ s0 legend "Other"\n'
    assert parse(tmp_path, conflict, index=0, dimensions=1)[0]["reason"] == "xvg_metadata_conflict"
    assert parse(tmp_path, conflict, index=1, dimensions=2)[0]["status"] == "estimated"


def test_inclusive_endpoints_without_widening_to_neighbor():
    y = [0, 0.006, 0.012, 0.018]
    time = [0.0, 0.1, 0.2, 0.1 * 3]
    fit = fit_msd(time, y, params(fit_start=0, fit_end=0.3))
    assert fit["fit_count"] == 4 and fit["actual_fit_window"][-1] == time[-1]
    time[-1] = math.nextafter(0.3, 0)
    assert fit_msd(time, y, params(fit_start=0, fit_end=0.3))["fit_count"] == 4
    assert fit_msd(time, y, params(fit_start=0, fit_end=0.300001))["reason"] == (
        "fit_window_outside_data"
    )
    assert fit_msd(time, y, params(fit_start=0, fit_end=0.299999))["fit_count"] == 3


def test_origin_and_time_resolution():
    y = [0, 0.006, 0.012, 0.018]
    for start in (0.0, 1e12, 1e15):
        t = [start + i for i in range(4)]
        fit = fit_msd(t, y, params(fit_start=t[0], fit_end=t[-1]))
        assert fit["slope"] == pytest.approx(0.006)
        assert fit["r_squared"] == pytest.approx(1)
    t = [2.0**52 + i for i in range(4)]
    fit = fit_msd(t, y, params(fit_start=t[0], fit_end=t[-1]))
    assert fit["reason"] == "insufficient_lag_precision"
    assert fit_msd([0, 1, 2, 10**400], y, params())["reason"] == "invalid_msd_values"


def test_gromacs_duration_is_the_emitted_decimal_span():
    values = settings(
        analysis_start_ps=0.1,
        analysis_end_ps=0.3,
        msd_restart_ps=0.1,
        msd_max_lag_ps=0.2,
        msd_fit_start_ps=0.0,
        msd_fit_end_ps=0.2,
    )
    assert GromacsMsdParameters(**values).observation()["msd_fit_end_ps"] == 0.2
    with pytest.raises(ValueError, match="must_fit_analysis_window"):
        GromacsMsdParameters(**dict(values, analysis_end_ps=0.299999999))


def test_lags_are_not_energy_samples_and_legend_scope_is_local(tmp_path):
    text = LABELS + "".join(f"{i} {i * 0.006}\n" for i in range(64))
    fit, f = parse(tmp_path, text)
    assert fit["fit_count"] == 4
    assert f["sampling_diagnostics"]["reason"] == "msd_lags_not_stationary_samples"
    bare = text.removeprefix(LABELS)
    assert parse(tmp_path, bare)[1]["sampling_diagnostics"]["reason"] == (
        "msd_lags_not_stationary_samples"
    )
    assert (
        parse_md_artifacts(bundle(tmp_path, text), include_sampling_diagnostics=True).data["files"][
            0
        ]["sampling_diagnostics"]["reason"]
        == "msd_lags_not_stationary_samples"
    )
    rows = np.random.default_rng(129).normal(size=64)
    mixed = '@ s0 legend "RMSD"\n@ s1 legend "Potential"\n'
    mixed += "".join(f"{i} {i} {v}\n" for i, v in enumerate(rows))
    mixed += '@ s0 legend "Other"\n'
    result = parse_md_artifacts(
        bundle(tmp_path, mixed), include_sampling_diagnostics=True, energy_column="Potential"
    ).data["files"][0]
    assert result["energy_table"]["mean"] == pytest.approx(rows.mean())
    s = result["sampling_diagnostics"]
    assert s["status"] == "partial" and s["series"][1]["status"] == "estimated"
    assert s["series"][0]["reason"] == "xvg_metadata_conflict"
    with pytest.raises(ValueError, match="energy_table_column_missing"):
        parse_md_artifacts(
            bundle(tmp_path, mixed), include_sampling_diagnostics=True, energy_column="RMSD"
        )
    with pytest.raises(ValueError, match="xvg_plot_type_unsupported"):
        parse(tmp_path, "@ TYPE xydy # error bar\n" + ROWS)
    conflict = '@ xaxis label "Time (ps)"\n' + mixed + '@ xaxis label "Time (ns)"\n'
    summary = parse_md_artifacts(
        bundle(tmp_path, conflict), include_sampling_diagnostics=True, energy_column="Potential"
    ).data["files"][0]
    assert summary["energy_table"]["time_window"] is None
    assert summary["energy_table"]["mean"] == pytest.approx(rows.mean())
    assert summary["sampling_diagnostics"]["reason"] == "xvg_metadata_conflict"


def test_distinct_labels_over_stream_boundary_are_not_silently_replaced(tmp_path):
    text = LABELS + ROWS + ("# header padding\n" * 62_500) + '@ xaxis label "Time (ns)"\n'
    fit, f = parse(tmp_path, text)
    assert fit["reason"] == "xvg_metadata_conflict"
    assert f["header_conflicts"]["xaxis"] == ["Time (ps)", "Time (ns)"]


@pytest.mark.parametrize("chunk,interval", [(1, {}), (1, {"step_interval": 1}), (7, {}), (32, {})])
def test_verified_lags_select_same_points_in_curve_region_and_stream(tmp_path, chunk, interval):
    steps = np.arange(32)
    base = make(tmp_path, steps * 0.1, steps) | dict(
        step_clock=dict(first_step=0, dt_ps=0.1, origin_ps=0, max_step_gap=1),
        block_frames=8,
        **interval,
    )
    window = [0.100000001, 0.499999999]
    full = analyze_segments(**base, transport_fit_ps=window)
    req = dict(
        **base,
        detail="density",
        growing=True,
        chunk_frames=chunk,
        msd_directional=dict(fit_ps=window),
        msd_block_max_lag_frames=5,
    )
    streamed = analyze_segments(**req)
    saved = analyze_segments(**req, resume_state=streamed["resume_state"])
    assert saved["new_frames"] == 0 and saved["block_msd"] == streamed["block_msd"]
    msd = streamed["block_msd"]
    assert msd["directional"]["fit_lag_ps"] == [0.2, 0.3, 0.4]
    assert full["transport"]["fit_ps"] == [0.2, 0.4]
    fit = msd["directional"]["lab"]["parallel"]
    direct = fit_msd(
        msd["lag_ps"], fit["msd_nm2"], params(fit_start=window[0], fit_end=window[1], dimensions=2)
    )
    assert direct["fit_count"] == 3
    assert direct["candidate_diffusion_cm2_s"] == pytest.approx(
        fit["fit"]["candidate_diffusion_cm2_s"]
    )
