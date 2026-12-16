"""Analytic checks of AIMD velocity evidence and finite-block spectra."""

from math import cos, pi, sin

import numpy as np
import pytest
from ase import units
from chem_compute_md.aimd_trajectory import get_aimd_frame, ingest_aimd_trajectory
from chem_compute_md.aimd_vibrations import analyze_aimd_vibrations


def test_irregular_triclinic_cell_velocity_removes_affine_motion_and_respects_gaps(tmp_path):
    coordinates = tmp_path / "motion.xyz"
    cells = tmp_path / "motion.cell"
    with coordinates.open("w") as xyz, cells.open("w") as lattice:
        lattice.write("# Step Time [fs] Ax [angstrom] Ay Az Bx By Bz Cx Cy Cz Volume\n")
        for step, time in [(0, 0), (1, 0.5), (2, 2), (4, 3), (5, 4), (6, 6)]:
            length = 10 + 0.1 * time
            fractional_x = (0.96 + 0.05 * time) % 1
            xyz.write(f"2\ni={step}, time={time}\nH {fractional_x * length} 0 0\nO 0 0 0\n")
            lattice.write(f"{step} {time} {length} 0 0 2 8 0 0 0 7 {length * 56}\n")
    store = tmp_path / "irregular.db"
    assert (
        ingest_aimd_trajectory(
            store,
            [
                dict(format="cp2k_xyz", path=coordinates, cell_path=cells),
            ],
        )["status"]
        == "ok"
    )
    options = dict(
        velocity_source="coordinate_difference",
        coordinate_frame="remove_cell_affine",
        displacement_bound_angstrom=2,
        frozen_atoms=[1],
        mass_overrides_amu={0: 2},
        kinetic_degrees_of_freedom=1,
        sample_limit=8,
        sampling_interval_fs=1,
    )
    report = analyze_aimd_vibrations(store, options)
    assert report["atom_indices"] == [0]
    assert [item["step"] for item in report["samples"]] == [1, 5]
    for sample, steps in zip(report["samples"], ([0, 1, 2], [4, 5, 6]), strict=True):
        assert [source["step"] for source in sample["source_frames"]] == steps
        expected = 0.05 * (10 + 0.1 * sample["time_fs"])
        assert sample["velocities_angstrom_per_fs"][0] == pytest.approx([expected, 0, 0])
    assert report["spectrum"]["status"] == "insufficient_uniform_blocks"
    assert report["kinetic_temperature_k"] == pytest.approx(
        (0.5025**2 + 0.52**2) / (units.kB * units.fs**2)
    )
    unsafe = analyze_aimd_vibrations(store, dict(options, displacement_bound_angstrom=6))
    assert unsafe["velocity_sample_count"] == 0
    assert unsafe["excluded"] == {"displacement_bound_does_not_guarantee_unique_image": 4}
    cartesian = analyze_aimd_vibrations(store, dict(options, coordinate_frame="cartesian"))
    assert cartesian["excluded"] == {"variable_cell_requires_affine_correction": 4}
    reported = analyze_aimd_vibrations(store, dict(velocity_source="reported"))
    assert reported["excluded"] == {"missing_reported_velocity": 6}


def test_vasp_reported_and_coordinate_spectra_match_oscillator_without_crossing_gap(tmp_path):
    coords = tmp_path / "XDATCAR"
    velocities = tmp_path / "vel.xyz"
    with coords.open("w") as pos, velocities.open("w") as vel:
        pos.write("oscillator\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\n")
        for step in (*range(68), *range(70, 138)):
            phase = 2 * pi * step / 16
            pos.write(f"Direct configuration= {step}\n{0.5 + 0.01 * sin(phase)} 0 0\n")
            vel.write(f"1\ni={step}, time={step}\nH {100 * 2 * pi / 16 * cos(phase)} 0 0\n")
    store = tmp_path / "oscillator.db"
    assert (
        ingest_aimd_trajectory(
            store,
            [
                dict(
                    format="vasp_xdatcar",
                    path=coords,
                    velocity_path=velocities,
                    velocity_unit="angstrom/ps",
                    timestep_fs=1,
                ),
            ],
        )["status"]
        == "ok"
    )
    options = dict(sampling_interval_fs=1, block_frames=64, window="boxcar", mass_weighted=False)
    reports = [
        analyze_aimd_vibrations(store, dict(options, velocity_source="reported")),
        analyze_aimd_vibrations(
            store,
            dict(
                options, velocity_source="coordinate_difference", displacement_bound_angstrom=0.05
            ),
        ),
    ]
    for report, expected_count, unused in zip(reports, (136, 132), (8, 4), strict=True):
        assert report["velocity_sample_count"] == expected_count
        spectrum = report["spectrum"]
        assert spectrum["complete_blocks"] == 2
        assert spectrum["discarded_velocity_samples"] == unused
        assert spectrum["continuity_or_cadence_breaks"] == 1
        assert spectrum["nyquist_thz"] == 500
        assert spectrum["frequencies_thz"][np.argmax(spectrum["density_per_thz"])] == 62.5
        assert sum(spectrum["density_per_thz"]) * spectrum[
            "frequency_bin_width_thz"
        ] == pytest.approx(1)
        assert spectrum["normalized_vacf"][16] == pytest.approx(1)
        assert spectrum["normalized_vacf"][8] == pytest.approx(-1)
    assert reports[1]["spectrum"]["unnormalized_power_integral"] / reports[0]["spectrum"][
        "unnormalized_power_integral"
    ] == pytest.approx((sin(2 * pi / 16) / (2 * pi / 16)) ** 2)


def test_native_vasp_contcar_supplies_only_its_aligned_raw_velocity(tmp_path):
    coords, snapshot, store = [tmp_path / name for name in ("XDATCAR", "CONTCAR", "native.db")]
    prefix = "VASP AIMD\n1\n10 0 0\n0 10 0\n0 0 10\nH O\n1 1\n"
    coords.write_text(
        prefix + "Direct configuration= 0\n0.5 0 0\n0 0 0\n"
        "Direct configuration= 1\n0.6 0 0\n0 0 0\n"
    )
    snapshot.write_text(
        prefix + "Selective dynamics\nDirect\n0.6 0 0 F F F\n0 0 0 T T T\n\n0.125 0 0\n0 0.5 0\n"
    )
    spec = dict(
        format="vasp_xdatcar",
        path=coords,
        timestep_fs=1,
        velocity_contcar_path=snapshot,
        velocity_contcar_native_step=1,
        velocity_contcar_time_fs=1,
    )
    bad = ingest_aimd_trajectory(store, [dict(spec, velocity_contcar_native_step=0)])
    assert bad["error"]["message"] == "VASP velocity snapshot coordinates disagree"
    bad_time = ingest_aimd_trajectory(store, [dict(spec, velocity_contcar_time_fs=0.75)])
    assert "companion time differs" in bad_time["error"]["message"]
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    frame = get_aimd_frame(store, 1)
    assert frame["velocity_source"] == "vasp_contcar"
    assert frame["velocities_angstrom_per_fs"] == [[0.125, 0, 0], [0, 0.5, 0]]
    assert "velocities_angstrom_per_fs" not in get_aimd_frame(store, 0)
    report = analyze_aimd_vibrations(store, dict(velocity_source="reported", frozen_atoms=[0]))
    assert report["velocity_sample_count"] == 1
    assert report["excluded"] == {"missing_reported_velocity": 1}
