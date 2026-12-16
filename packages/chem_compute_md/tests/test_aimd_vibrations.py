"""Analytic checks of AIMD velocity evidence and finite-block spectra."""

from math import cos, pi, sin

import numpy as np
import pytest
from ase import units
from chem_compute_md.aimd_displacement import analyze_aimd_displacement
from chem_compute_md.aimd_models import VibrationOptions
from chem_compute_md.aimd_sampling import analyze_aimd_trajectory
from chem_compute_md.aimd_trajectory import get_aimd_frame, ingest_aimd_trajectory
from chem_compute_md.aimd_vibrations import _SpectralBlocks, analyze_aimd_vibrations


def test_spectral_standard_error_matches_independent_residuals_and_bin_page():
    options = VibrationOptions(
        velocity_source="reported",
        sampling_interval_fs=1,
        block_frames=16,
        window="boxcar",
        spectral_uncertainty=True,
    )
    spectral = _SpectralBlocks(options, 1, [])
    time = np.arange(16)
    powers = []
    for block, (a, b) in enumerate(((1, 2), (3, 1), (2, 4), (1, 1))):
        samples = a * np.cos(2 * np.pi * time / 16) + b * np.cos(4 * np.pi * time / 16)
        powers.append(np.array([a**2, b**2]) / 2)
        for index, value in enumerate(samples):
            spectral.add(block * 16 + index, block, np.array([[value, 0, 0]]), None)
    powers = np.asarray(powers)
    totals = powers.sum(axis=1)
    density = powers.mean(axis=0) / totals.mean()
    residuals = powers - totals[:, None] * density
    expected = residuals.std(axis=0, ddof=1) / (2 * totals.mean() * (1000 / 16))
    report = spectral.result((1, 2))
    assert report["complete_blocks"] == 4
    assert report["uncertainty"]["density_standard_error_per_thz"]["items"] == pytest.approx(
        expected
    )


def test_spectral_grid_rejects_small_absolute_jitter_and_loss_of_timestamp_resolution():
    request = VibrationOptions(
        velocity_source="reported", sampling_interval_fs=0.001, block_frames=8
    )
    assembler = _SpectralBlocks(request, 1, [])
    vector = np.ones((1, 3))
    for index in range(16):
        time = index * 0.001 + (5e-8 if index >= 5 else 0)
        assembler.add(time, 0, vector, None)
    metrics = assembler.result()
    assert metrics["continuity_or_cadence_breaks"] == 1
    assert metrics["complete_blocks"] == 1
    with pytest.raises(ValueError, match="absolute time resolution"):
        assembler.add(1e15, 1, vector, None)


def test_restart_cadence_change_excludes_boundary_derivative_and_keeps_comparable_blocks(tmp_path):
    sources = []
    for name, offset, time_offset, dt, size in (
        ("fast", 0, 0, 1, 10),
        ("slow", 9, 9, 2, 10),
        ("slow-restart", 18, 27, 2, 10),
    ):
        path = tmp_path / f"{name}.xyz"
        with path.open("w") as output:
            for step in range(size):
                time = time_offset + step * dt
                output.write(f"1\ni={step}, time={step * dt}\nH {1 + time**2 * 0.001} 0 0\n")
        sources.append(
            dict(
                format="cp2k_xyz",
                path=path,
                trajectory_id="three-segment",
                step_offset=offset,
                time_offset_fs=time_offset,
                first_native_step=0,
                expected_last_step=size - 1,
                fixed_cell_angstrom=[[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            )
        )
    store = tmp_path / "series.db"
    receipt = ingest_aimd_trajectory(store, sources)
    assert receipt["frame_count"] == 28, receipt
    request = dict(
        velocity_source="coordinate_difference",
        displacement_bound_angstrom=0.3,
        block_frames=8,
        spectral_block_limit=2,
        sample_limit=32,
    )
    fast = analyze_aimd_vibrations(store, request | {"sampling_interval_fs": 1})
    slow = analyze_aimd_vibrations(store, request | {"sampling_interval_fs": 2})
    assert fast["excluded"]["restart_cadence_boundary_derivatives"] == 1
    assert fast["spectrum"]["complete_blocks"] == 1
    first = fast["spectrum"]["block_page"]["items"][0]
    assert (first["first_step"], first["last_step"]) == (1, 8)
    assert slow["spectrum"]["complete_blocks"] == 2
    second = slow["spectrum"]["block_page"]["items"][1]
    assert (second["first_segment"], second["last_segment"]) == (1, 2)
    assert {item["step"] for item in slow["samples"]}.isdisjoint({0, 9, 27})
    same_grid = next(item for item in slow["samples"] if item["step"] == 18)
    assert [row["segment"] for row in same_grid["source_frames"]] == [1, 1, 2]
    for sample in slow["samples"]:
        assert sample["velocities_angstrom_per_fs"][0][0] == pytest.approx(
            0.002 * sample["time_fs"]
        )


def test_reported_velocity_origin_changes_break_blocks_without_differencing(tmp_path):
    head = "AIMD\n1\n20 0 0\n0 20 0\n0 0 20\nH\n1\n"
    first, second, snapshot, vectors = (
        tmp_path / name for name in ("XDATCAR.a", "XDATCAR.b", "CONTCAR", "vectors.xyz")
    )
    first.write_text(head + "".join(f"Direct configuration= {i}\n0.5 0 0\n" for i in range(7)))
    second.write_text(head + "Direct configuration= 0\n0.5 0 0\n")
    snapshot.write_text(head + "Direct\n0.5 0 0\n\n0.2 0 0\n")
    vectors.write_text("".join(f"1\ni={i}, time={i}\nH 0.1 0 0\n" for i in range(7)))
    thermo_before, thermo_after = tmp_path / "OSZICAR.a", tmp_path / "OSZICAR.b"
    thermo_before.write_text("".join(f"{i} T= 300 F= -5\n" for i in range(7)))
    thermo_after.write_text("0 T= 300 F= -5\n")
    store = tmp_path / "origins.db"
    shared = dict(format="vasp_xdatcar", timestep_fs=1, trajectory_id="reported")
    result = ingest_aimd_trajectory(
        store,
        [
            dict(
                shared,
                path=first,
                velocity_path=vectors,
                velocity_unit="angstrom/fs",
                thermo_path=thermo_before,
            ),
            dict(
                shared,
                path=second,
                step_offset=7,
                time_offset_fs=7,
                velocity_contcar_path=snapshot,
                velocity_contcar_native_step=0,
                velocity_contcar_time_fs=0,
                thermo_path=thermo_after,
            ),
        ],
    )
    assert result["frame_count"] == 8
    report = analyze_aimd_vibrations(
        store, dict(velocity_source="reported", sampling_interval_fs=1, block_frames=8)
    )
    assert report["velocity_sample_origins"] == {"indexed_xyz": 7, "vasp_contcar": 1}
    assert report["excluded"]["reported_origin_boundaries"] == 1
    assert report["spectrum"]["complete_blocks"] == 0
    assert report["spectrum"]["discarded_velocity_samples"] == 8
    health = analyze_aimd_trajectory(
        store,
        dict(ensemble="NVE", nve_kinetic_source="velocities", max_abs_drift_ev_per_atom_ps=0.01),
    )["ensemble_health"]
    assert health["fitted_drift_blocks"] == 1
    assert health["worst_block_drift_ev_per_atom_ps"] == pytest.approx(0)
    assert health["drift_within_limit"] is None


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


def test_affine_displacement_and_velocity_across_changed_save_cadence(tmp_path):
    segments = []
    for name, step_offset, time_offset, cadence in (
        ("before", 0, 0, 1),
        ("after", 5, 5, 0.5),
    ):
        positions, cells = tmp_path / f"{name}.xyz", tmp_path / f"{name}.cell"
        with positions.open("w") as pos, cells.open("w") as cell:
            cell.write("# Step Time [fs] Ax [angstrom] Ay Az Bx By Bz Cx Cy Cz Volume\n")
            for native in range(6):
                local = cadence * native
                time = local + time_offset
                length = 8 + 0.2 * time
                fraction = (0.97 + 0.02 * time) % 1
                pos.write(f"1\ni={native}, time={local}\nH {fraction * length:.16g} 0 0\n")
                cell.write(f"{native} {local} {length} 0 0 2 7 0 0 0 6 {length * 42}\n")
        segments.append(
            dict(
                format="cp2k_xyz",
                path=positions,
                cell_path=cells,
                expected_last_step=5,
                step_offset=step_offset,
                time_offset_fs=time_offset,
                trajectory_id="affine-cadence",
            )
        )
    store = tmp_path / "affine.db"
    assert ingest_aimd_trajectory(store, segments)["frame_count"] == 11
    options = dict(max_displacement_angstrom=0.3, max_interval_fs=1.1)
    displacement = analyze_aimd_displacement(
        store, options | {"coordinate_frame": "remove_cell_affine"}
    )
    assert displacement["contiguous_intervals"] == 10
    assert displacement["block_count"] == 1
    block = displacement["blocks"][0]
    expected_motion = 0.02 * (8 * 7.5 + 0.1 * 7.5**2)
    assert block["elements"]["H"]["mean_squared_angstrom2"] == pytest.approx(expected_motion**2)
    preview = analyze_aimd_vibrations(
        store,
        dict(
            velocity_source="coordinate_difference",
            coordinate_frame="remove_cell_affine",
            displacement_bound_angstrom=0.3,
            sample_limit=16,
            sampling_interval_fs=0.5,
            block_frames=8,
        ),
    )
    assert preview["excluded"]["restart_cadence_boundary_derivatives"] == 1
    assert [row["step"] for row in preview["samples"]] == [1, 2, 3, 4, 6, 7, 8, 9]
    for row in preview["samples"]:
        assert row["velocities_angstrom_per_fs"][0] == pytest.approx(
            [0.02 * (8 + 0.2 * row["time_fs"]), 0, 0]
        )
    assert preview["spectrum"]["complete_blocks"] == 0
    assert analyze_aimd_displacement(store, options)["contiguous_intervals"] == 0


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


@pytest.mark.parametrize("grouping", ["element", "molecule", "interface_layer"])
def test_group_spectra_partition_power_with_moving_atoms_and_frozen_surface(tmp_path, grouping):
    xyz, vel = tmp_path / "groups.xyz", tmp_path / "groups-vel.xyz"
    steps = [*range(16), *range(17, 33)]
    with xyz.open("w") as coordinates, vel.open("w") as velocities:
        for step in steps:
            x = 1 if step < 8 else 4
            coordinates.write(f"3\ni={step}, time={step}\nPt 0 0 0\nH {x} 0 0\nO 1.5 0 0\n")
            h = cos(2 * pi * step / 8)
            o = 0.5 * cos(2 * pi * step / 4)
            velocities.write(f"3\ni={step}, time={step}\nPt 1000 0 0\nH {h} 0 0\nO {o} 0 0\n")
    store = tmp_path / "groups.db"
    receipt = ingest_aimd_trajectory(
        store,
        [
            dict(
                format="cp2k_xyz",
                path=xyz,
                velocity_path=vel,
                velocity_unit="angstrom/fs",
                fixed_cell_angstrom=[[12, 0, 0], [1, 10, 0], [0, 0, 10]],
            )
        ],
    )
    assert receipt["status"] == "ok"
    extras = {
        "element": {},
        "molecule": dict(molecule_groups={"molecule-h": [0, 1], "molecule-o": [2]}),
        "interface_layer": dict(interface_surface_atoms=[0], interface_layer_cutoff_angstrom=2),
    }
    request = dict(
        velocity_source="reported",
        sampling_interval_fs=1,
        window="boxcar",
        block_frames=16,
        mass_weighted=False,
        frozen_atoms=[0],
        grouping=grouping,
        **extras[grouping],
    )
    result = analyze_aimd_vibrations(store, request)
    spectrum = result["spectrum"]
    assert spectrum["complete_blocks"] == 2 and spectrum["continuity_or_cadence_breaks"] == 1
    expected = []
    for block in (np.arange(16), np.arange(17, 33)):
        signal = np.column_stack((np.cos(2 * pi * block / 8), 0.5 * np.cos(2 * pi * block / 4)))
        expected.append(np.square(np.abs(np.fft.rfft(signal, axis=0))).sum(axis=1))
    expected = np.sum(expected, axis=0)
    expected[1:-1] *= 2
    np.testing.assert_allclose(
        spectrum["density_per_thz"], expected / (expected.sum() * 62.5), atol=1e-14
    )
    groups = {item["label"]: item for item in spectrum["groups"]}
    assert sum(group["fraction_of_total_power"] for group in groups.values()) == pytest.approx(1)
    np.testing.assert_allclose(
        np.sum([group["density_per_thz"] for group in groups.values()], axis=0),
        spectrum["density_per_thz"],
        atol=1e-14,
    )
    if grouping == "interface_layer":
        assert {k: v["atom_blocks"] for k, v in groups.items()} == {
            "interface": 2,
            "outside": 1,
            "crossing": 1,
        }
        assert groups["crossing"]["fraction_of_total_power"] == pytest.approx(0.4)
    else:
        assert [g["fraction_of_total_power"] for g in groups.values()] == pytest.approx([0.8, 0.2])
