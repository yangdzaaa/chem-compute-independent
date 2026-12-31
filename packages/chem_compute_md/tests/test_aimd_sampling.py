import hashlib
import json
import sqlite3
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from ase import units
from ase.io import read
from chem_compute_md.aimd_sampling import _Correlation, analyze_aimd_trajectory
from chem_compute_md.aimd_sampling_events import event_at, time_in_window
from chem_compute_md.aimd_sampling_export import (
    aimd_dft_label_from_store,
    bind_aimd_dft_labels,
    export_aimd_frames,
)
from chem_compute_md.aimd_trajectory import ingest_aimd_trajectory

CELL = [[5, 0, 0], [2.4, 3, 0], [0.1, 0.3, 9]]


def _store(tmp_path, geometries, *, energies=None, steps=None, trajectory_id=None):
    source = tmp_path / "run-pos-1.xyz"
    log = tmp_path / "run-1.ener"
    count = len(geometries)
    energies = energies if energies is not None else np.full(count, -2.0)
    steps = steps if steps is not None else range(count)
    with source.open("w") as xyz, log.open("w") as thermo:
        thermo.write(
            "# Step Nr. Time[fs] Kin.[a.u.] Temp[K] Pot.[a.u.] Cons Qty[a.u.] UsedTime[s]\n"
        )
        for step, geometry, energy in zip(steps, geometries, energies, strict=True):
            xyz.write(f"{len(geometry)}\n i = {step}, time = {step}, E = {energy}\n")
            for symbol, point in geometry:
                xyz.write(f"{symbol} {' '.join(map(str, point))}\n")
            kinetic = 0.1 + 0.0001 * step
            thermo.write(f"{step} {step} {kinetic} 300 {energy} {energy + kinetic} 0.1\n")
    store = tmp_path / "source.db"
    spec = dict(
        format="cp2k_xyz",
        path=str(source),
        thermo_path=str(log),
        fixed_cell_angstrom=CELL,
        source_kind="synthetic",
        task_ref="task.aimd-1",
        method_ref="method.aimd-1",
        trajectory_id=trajectory_id,
    )
    receipt = ingest_aimd_trajectory(store, [spec])
    assert receipt["frame_count"] == count, receipt
    return store


def test_select_page_cache_rolls_back_when_source_changes_during_materialization(
    tmp_path, monkeypatch
):
    from chem_compute_md import aimd_sampling_export

    store = _store(tmp_path, [[("H", [x, 0, 0])] for x in range(4)])
    options = {"minimum_spacing_fs": 1, "per_stratum": 4}
    source = tmp_path / "run-pos-1.xyz"
    contents = source.read_bytes()
    select = aimd_sampling_export._selection

    def change_source(*args, **kwargs):
        selected = select(*args, **kwargs)
        source.write_bytes(contents + b"\n")
        return selected

    with monkeypatch.context() as patch:
        patch.setattr(aimd_sampling_export, "_selection", change_source)
        with pytest.raises(ValueError, match="source changed while reading"):
            export_aimd_frames(
                store, options, frame_page=(0, 1), cache_selection=True, check_source=Path
            )
    with sqlite3.connect(store) as database:
        assert (
            database.execute(
                "SELECT name FROM sqlite_schema WHERE name='aimd_selection_cache'"
            ).fetchone()
            is None
        )
    source.write_bytes(contents)
    first = export_aimd_frames(
        store, options, frame_page=(0, 1), cache_selection=True, check_source=Path
    )
    for seed in range(1, 5):
        export_aimd_frames(store, options | {"seed": seed}, frame_page=(0, 1), cache_selection=True)
    with sqlite3.connect(store) as database:
        assert (
            database.execute(
                "SELECT COUNT(*) FROM aimd_selection_cache WHERE ordinal=-1"
            ).fetchone()[0]
            == 4
        )
    outside_retention = export_aimd_frames(
        store,
        options,
        frame_page=(0, 1),
        expected_evidence_sha256=first["evidence_sha256"],
    )
    assert outside_retention["selection_cache"] == "uncached"
    assert outside_retention["frames"] == first["frames"]


def test_feedback_excludes_accepted_environments_and_reports_missing_retry(tmp_path):
    def geometry(distance):
        return [("O", [0, 0, 0]), ("H", [0, 0, distance])]

    distances = {0: 0.8, 1: 1.1, 2: 0.81, 3: 1.4, 4: 1.8}
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    old = _store(
        old_dir,
        [geometry(distances[i]) for i in (0, 1)],
        steps=[0, 1],
        trajectory_id="mother",
    )
    new = _store(
        new_dir,
        [geometry(distances[i]) for i in (0, 2, 3, 4)],
        steps=[0, 2, 3, 4],
        trajectory_id="mother",
    )
    first = export_aimd_frames(old, {"minimum_spacing_fs": 1, "per_stratum": 2})
    digest = first["proposal_geometry_by_step"]["0"]
    training = dict(
        feedback_trajectory_id="mother",
        feedback_split="train",
        mlp_lineage=dict(
            trajectory_splits={"mother": "train"},
            trajectory_steps={"mother": [0]},
            geometry_splits={digest: "train"},
        ),
    )
    result = export_aimd_frames(
        new,
        dict(
            minimum_spacing_fs=1,
            per_stratum=2,
            max_frames=2,
            local_environment=dict(centers=[0], neighbors=[1], cutoff_angstrom=2),
            minimum_environment_distance_angstrom=0.2,
        ),
        feedback=(first, training, "train", [1]),
    )
    assert result["feedback"]["unavailable_steps"] == [1]
    assert result["omitted"]["feedback_environment_similarity"] == 1
    assert [frame["step"] for frame in result["frames"]] == [3, 4]
    assert set(result["proposal_geometry_by_step"]) == {"0", "1", "3", "4"}


def test_periodic_pair_neighborhoods_match_cp2k_and_vasp_and_stop_at_gaps(tmp_path):
    distances = [2.4, 4.8, 4.7, 2.4, 4.8]
    geometries = [[("O", [0, 0, 0]), ("H", [x, 0, 0])] for x in distances]
    cp2k = _store(tmp_path, geometries, steps=[0, 1, 2, 3, 5], trajectory_id="cp2k-mother")
    xdatcar, energy = tmp_path / "XDATCAR", tmp_path / "OSZICAR"
    with xdatcar.open("w") as coords, energy.open("w") as thermo:
        coords.write("AIMD\n1\n5 0 0\n2.4 3 0\n0.1 0.3 9\nO H\n1 1\n")
        for step, x in zip([0, 1, 2, 3, 5], distances, strict=True):
            coords.write(f"Direct configuration= {step}\n0 0 0\n{x / 5} 0 0\n")
            thermo.write(f"{step} T=300 E=-54 F=-54 EK=0\n")
    vasp = tmp_path / "vasp.db"
    receipt = ingest_aimd_trajectory(
        vasp,
        [
            dict(
                format="vasp_xdatcar",
                path=str(xdatcar),
                thermo_path=str(energy),
                timestep_fs=1,
                trajectory_id="vasp-mother",
            )
        ],
    )
    assert receipt["status"] == "ok"
    options = dict(
        minimum_spacing_fs=1,
        per_stratum=8,
        pair_event=dict(
            atoms=[0, 1], enter_angstrom=0.5, leave_angstrom=1.0, before_fs=1, after_fs=1
        ),
    )
    results = [export_aimd_frames(store, options) for store in (cp2k, vasp)]
    for result in results:
        assert result["pair_event_count"] == 2
        assert [frame["step"] for frame in result["frames"]] == [0, 1, 2, 3]
        first_event = result["frames"][1]["pair_event"]
        assert first_event["direction"] == "enter"
        assert first_event["previous_step"] == 0
        assert first_event["second_atom_image_shift"] == [-1, 0, 0]
        assert first_event["distance_angstrom"] == pytest.approx(0.2)
    assert results[0]["trajectory_id"] != results[1]["trajectory_id"]


@pytest.mark.parametrize("kind", ["coadsorption", "hydrogen_bond", "proton_transfer"])
def test_interface_event_persistence_debounce_and_source_brackets(tmp_path, kind):
    # One-frame approach at 1, first persistent approach at 3-4, and a return
    # inside the refractory interval. The last restart has an unresolved gap.
    active = [False, True, False, True, True, False, False, True, True, False, True, True]
    steps = [*range(9), 11, 13, 14]
    geometries = []
    for inside in active:
        if kind == "proton_transfer":
            points = [
                ("Pt", [0, 1, 0]),
                ("O", [0, 0, 0]),
                ("O", [2.6, 0, 0]),
                ("H", [1.65 if inside else 0.95, 0, 0]),
            ]
        else:
            # H remains on the donor side, while the second adsorbate crosses PBC.
            near = inside if kind == "coadsorption" else not inside
            points = [("O", [0.3, 0, 0]), ("H", [4.4, 0, 0]), ("O", [2.4 if near else 3.0, 0, 0])]
        geometries.append(points)
    store = _store(tmp_path, geometries, steps=steps, trajectory_id="water")
    config = dict(
        kind=kind, before_fs=3, after_fs=1, persistence_frames=2, minimum_event_separation_fs=7
    )
    if kind != "proton_transfer":
        config.update(atoms=[0, 1, 2], enter_angstrom=2.31, leave_angstrom=2.5)
    if kind == "coadsorption":
        config.update(enter_angstrom=2.15, leave_angstrom=2.25)
    options = dict(minimum_spacing_fs=1, per_stratum=20, interface_event=config)
    if kind == "proton_transfer":
        options["interface"] = dict(
            surface_atoms=[0],
            oxygen_atoms=[1, 2],
            hydrogen_atoms=[3],
            coordination_cutoff_angstrom=2.0,
        )
    result = export_aimd_frames(store, options)
    xdatcar, oszicar = tmp_path / "XDATCAR", tmp_path / "OSZICAR"
    symbols = [symbol for symbol, _ in geometries[0]]
    with xdatcar.open("w") as positions, oszicar.open("w") as energies:
        positions.write("interface\n1\n")
        positions.writelines(" ".join(map(str, vector)) + "\n" for vector in CELL)
        positions.write(" ".join(symbols) + "\n" + " ".join(["1"] * len(symbols)) + "\n")
        for step, geometry in zip(steps, geometries, strict=True):
            positions.write(f"Direct configuration= {step}\n")
            fractions = np.linalg.solve(np.asarray(CELL).T, np.array([p for _, p in geometry]).T)
            positions.writelines(" ".join(map(str, coords)) + "\n" for coords in fractions.T)
            energies.write(f"{step} T=300 E=-54 F=-54 EK=0\n")
    replay_store = tmp_path / "interface-vasp.db"
    ingested = ingest_aimd_trajectory(
        replay_store,
        [
            dict(format="vasp_xdatcar", path=xdatcar, thermo_path=oszicar, timestep_fs=1),
        ],
    )
    assert ingested["status"] == "ok", ingested
    replay = export_aimd_frames(replay_store, options)
    assert replay["interface_event_count"] == result["interface_event_count"]
    for expected, observed in zip(result["frames"], replay["frames"], strict=True):
        for field in (
            "atom_indices",
            "images",
            "entry_source",
            "before_source",
            "confirmation_source",
        ):
            assert expected["interface_event"][field] == observed["interface_event"][field]
    if kind == "proton_transfer":
        # The first two observations do not establish a persistent donor.
        assert result["interface_event_count"] == 1
        event = next(frame["interface_event"] for frame in result["frames"])
        assert event["atom_indices"] == [2, 3, 1]
        assert event["before_source"]["step"] == 4
        assert event["confirmation_source"]["step"] == 6
    else:
        assert result["interface_event_count"] == 1
        event = next(frame["interface_event"] for frame in result["frames"])
        assert event["before_source"]["step"] == 2
        assert event["entry_source"]["step"] == 3
        assert event["confirmation_source"]["step"] == 4
        assert event["images"][0] == ([-1, 0, 0] if kind == "coadsorption" else [1, 0, 0])
    assert all(frame["step"] < 11 for frame in result["frames"])


def test_proton_transfer_across_verified_restart_and_absent_frame(tmp_path):
    log = tmp_path / "scf.out"
    log.write_text(
        "".join(
            " *** SCF run converged ***\n ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
            f" MD| Step number {step}\n MD| Time [fs] {step}\n MD| Potential energy [hartree] -2\n"
            for step in (0, 1, 2, 3)
        )
    )
    segments = {}
    for label, steps in (("parent", (0, 1)), ("child", (2, 3)), ("gapped", (3,))):
        source = tmp_path / f"{label}.xyz"
        source.write_text(
            "".join(
                f"4\ni={step}, time={step}, E=-2\nPt 0 1 0\nO 0 0 0\nO 2.6 0 0\n"
                f"H {0.95 if step < 2 else 1.65} 0 0\n"
                for step in steps
            )
        )
        segments[label] = dict(
            format="cp2k_xyz",
            path=source,
            log_path=log,
            fixed_cell_angstrom=CELL,
            expected_last_step=steps[-1],
            timestep_fs=1,
            trajectory_id="proton-restart",
            source_kind="synthetic",
        )
    options = dict(
        minimum_spacing_fs=1,
        per_stratum=4,
        converged_only=True,
        interface=dict(
            surface_atoms=[0],
            oxygen_atoms=[1, 2],
            hydrogen_atoms=[3],
            coordination_cutoff_angstrom=2.0,
        ),
        interface_event=dict(
            kind="proton_transfer",
            before_fs=2,
            after_fs=0,
            persistence_frames=2,
            minimum_event_separation_fs=1,
        ),
    )
    for right in ("child", "gapped"):
        store = tmp_path / f"{right}.db"
        receipt = ingest_aimd_trajectory(store, [segments["parent"], segments[right]])
        assert receipt["status"] == "ok", receipt
        chosen = export_aimd_frames(store, options)
        assert chosen["interface_event_count"] == (1 if right == "child" else 0)
        if right == "child":
            event = next(row["interface_event"] for row in chosen["frames"])
            assert event["before_source"]["segment"] != event["entry_source"]["segment"]
            assert event["atom_indices"] == [1, 3, 2]
            assert [
                event[key]["step"]
                for key in ("before_source", "entry_source", "confirmation_source")
            ] == [1, 2, 3]


def test_event_context_preserves_float_endpoints_and_rejects_other_blocks():
    events = [dict(step=2, time_fs=0.3, block=2), dict(step=4, time_fs=0.5, block=3)]
    times = [event["time_fs"] for event in events]
    for time in (0.1, 0.1 + 0.2 + 0.2):
        assert time_in_window(time, 0.3, 0.2, 0.2)
        assert event_at(events, times, time, 2, 0.2, 0.2) == events[0]
    assert event_at(events, times, 0.5000000001, 2, 0.2, 0.2) is None
    assert event_at(events, times, 0.5, 4, 0.2, 0.2) is None


def test_dense_event_context_matches_window_scan_with_duplicate_times():
    events = [
        dict(step=step, time_fs=step * 0.125, block=step // 50, atom=atom)
        for step in range(300)
        for atom in range(2)
    ]
    times = [event["time_fs"] for event in events]
    for index in range(1, 1200, 7):
        time = index / 32
        for block in (int(time * 8) // 50, 1):
            for before, after in ((2, 0.125), (0.03125, 12), (40, 40)):
                expected = min(
                    (
                        event
                        for event in events
                        if event["block"] == block and -before <= time - event["time_fs"] <= after
                    ),
                    key=lambda event: (abs(time - event["time_fs"]), event["step"]),
                    default=None,
                )
                assert event_at(events, times, time, block, before, after) == expected


def test_clip_manifest_deduplicates_overlapping_events_and_omits_unbracketed_gap(tmp_path):
    steps = [0, 1, 2, 3, 4, 5, 6, 8, 9]
    separations = [2.4, 0.2, 0.2, 2.4, 2.4, 2.4, 0.2, 0.2, 2.4]
    geometry = [[("O", [0, 0, 0]), ("H", [x, 0, 0])] for x in separations]
    source = _store(tmp_path, geometry, steps=steps)
    target = tmp_path / "clips"
    manifest = export_aimd_frames(
        source,
        dict(
            minimum_spacing_fs=1,
            per_stratum=16,
            event_clip_max_frames=16,
            pair_event=dict(
                atoms=[0, 1], enter_angstrom=0.5, leave_angstrom=1, before_fs=2, after_fs=2
            ),
        ),
        target,
    )
    assert [clip["event_step"] for clip in manifest["event_clips"]] == [1]
    assert manifest["omitted_event_clips"] == [
        dict(event_step=3, reason="overlap_with_exported_clip"),
        dict(event_step=6, reason="event_not_bracketed_by_trusted_frames"),
        dict(event_step=9, reason="event_not_bracketed_by_trusted_frames"),
    ]
    assert sorted(
        frame.info["aimd_step"] for frame in read(target / "event-1.extxyz", index=":")
    ) == [0, 1, 2, 3]
    assert "event-1.extxyz" not in {frame["filename"] for frame in manifest["frames"]}


def test_physical_drift_uses_velocity_kinetic_energy_and_scf_breaks_blocks(tmp_path):
    xyz, trajectory, velocities = (tmp_path / name for name in ("vasprun.xml", "outcar", "vel.xyz"))
    chunks = []
    for step in range(1, 7):
        energy = -4.0 + 0.001 * step
        chunks.append(f"""
<calculation><scstep><energy><i name="e_fr_energy">{energy}</i></energy></scstep>
<energy><i name="e_fr_energy">{energy}</i></energy>
<structure><crystal><varray name="basis"><v>8 0 0</v><v>0 8 0</v><v>0 0 8</v></varray></crystal>
<varray name="positions"><v>0 0 0</v></varray></structure></calculation>""")
    xyz.write_text(
        '<modeling><atominfo><array name="atoms"><set><rc><c>H</c></rc></set></array></atominfo>'
        + "".join(chunks)
        + "</modeling>"
    )
    trajectory.write_text(
        "".join(
            f"Iteration {step}(1)\naborting loop because EDIFF is reached\nfree energy TOTEN = {-4.0 + 0.001 * step}\n"
            for step in range(1, 7)
            if step != 4
        )
    )
    velocities.write_text("".join(f"1\ni={step}, time={step}\nH 10 0 0\n" for step in range(1, 7)))
    store = tmp_path / "nve.db"
    ingest = ingest_aimd_trajectory(
        store,
        [
            dict(
                format="vasprun_xml",
                path=str(xyz),
                log_path=str(trajectory),
                velocity_path=str(velocities),
                velocity_unit="angstrom/ps",
                timestep_fs=1,
                expected_last_step=6,
            )
        ],
    )
    assert ingest["status"] == "ok", ingest
    settings = dict(
        ensemble="NVE",
        kinetic_degrees_of_freedom=2,
        nve_kinetic_source="velocities",
        max_abs_drift_ev_per_atom_ps=1.1,
        mass_overrides_amu={0: 2},
    )
    all_frames = analyze_aimd_trajectory(store, settings)
    assert all_frames["ensemble_health"]["worst_block_drift_ev_per_atom_ps"] == pytest.approx(1)
    assert all_frames["ensemble_health"]["drift_within_limit"] is True
    assert all_frames["observables"]["velocity_temperature_k"]["mean"] == pytest.approx(
        (0.01 / units.fs) ** 2 / units.kB
    )
    strict = analyze_aimd_trajectory(store, dict(settings, scf_policy="converged_only"))
    assert strict["excluded_scf_frames"] == 1
    assert strict["ensemble_health"]["fitted_drift_blocks"] == 1
    assert strict["ensemble_health"]["drift_within_limit"] is None
    thermostat = analyze_aimd_trajectory(store, dict(ensemble="NVT"))
    assert thermostat["ensemble_health"]["drift_energy"] is None


def test_ensemble_specific_drift_and_temperature_limits(tmp_path):
    store = _store(tmp_path, [[("O", [0, 0, 0]), ("H", [0, 0, 1])]] * 24)
    result = analyze_aimd_trajectory(
        store,
        dict(
            ensemble="NVE",
            first_step=2,
            observable="temperature_k",
            max_abs_drift_ev_per_atom_ps=1,
        ),
    )
    health = result["ensemble_health"]
    assert result["frames"] == 22
    assert health["worst_block_drift_ev_per_atom_ps"] == pytest.approx(units.Hartree * 0.05)
    assert health["drift_within_limit"] is False
    assert result["sampling"]["status"] == "unknown"
    assert result["scf_status_counts"] == {"unknown": 22}
    health = analyze_aimd_trajectory(
        store,
        dict(
            ensemble="NVT",
            target_temperature_k=302,
            temperature_tolerance_k=1,
            max_abs_drift_ev_per_atom_ps=2,
        ),
    )["ensemble_health"]
    assert health["temperature_within_limit"] is False
    assert health["worst_block_drift_ev_per_atom_ps"] is None
    health = analyze_aimd_trajectory(
        store,
        dict(
            ensemble="NPT",
            extended_energy_applicable=True,
            max_abs_drift_ev_per_atom_ps=2,
        ),
    )["ensemble_health"]
    assert health["drift_within_limit"] is True
    json.dumps(result, allow_nan=False)


def test_bounded_correlations_match_independent_batch_pearson():
    rng = np.random.default_rng(7)
    data = rng.normal(size=4930)
    for i in range(1, len(data)):
        data[i] += 0.7 * data[i - 1]
    blocks = np.split(data + 120000, [2500])
    correlator = _Correlation(128)
    for block in blocks:
        for value in block:
            correlator.add(value)
        correlator.end_block()
    output = correlator.result(0.5)
    coefficients = []
    for lag in range(1, 129):
        x = np.concatenate([block[:-lag] for block in blocks])
        y = np.concatenate([block[lag:] for block in blocks])
        coefficients.append(np.corrcoef(x, y)[0, 1])
        if lag % 2 == 0 and sum(coefficients[-2:]) <= 0:
            break
    assert output["tested_lags"] == len(coefficients)
    assert output["statistical_inefficiency"] == pytest.approx(1 + 2 * sum(coefficients[:-2]))
    assert output["contributing_blocks"] == 2


def test_interface_minimum_image_residence_and_proton_confirmation(tmp_path):
    deltas = [
        [2.35, 2.95, 0.4],
        [2.35, 2.95, 0.4],
        [0, 0, 2.9],
        [2.35, 2.95, 0.4],
        [2.35, 2.95, 0.4],
    ]
    geometries = []
    for i, delta in enumerate(deltas):
        hydrogen = [delta[0], delta[1], delta[2] + 0.9] if i < 2 else [0, 0, 4.9 if i == 2 else 5.9]
        geometries.append([("Pt", [0, 0, 0]), ("O", delta), ("O", [0, 0, 5]), ("H", hydrogen)])
    store = _store(tmp_path, geometries)
    options = dict(
        surface_atoms=[0], oxygen_atoms=[1, 2], hydrogen_atoms=[3], coordination_cutoff_angstrom=0.6
    )
    lattice = np.asarray(CELL)
    independent_mic = min(
        np.linalg.norm(np.asarray(deltas[0]) - np.asarray(n) @ lattice)
        for n in product(range(-2, 3), repeat=3)
    )
    assert independent_mic < 0.6
    result = analyze_aimd_trajectory(store, {"interface": options})
    assert result["observables"]["interface_oxygen_count"]["mean"] == pytest.approx(4 / 5)
    assert result["interface"]["residences"] == [
        dict(
            oxygen_atom=1,
            first_inside_step=0,
            last_inside_step=1,
            observed_span_fs=1,
            left_censored=True,
            right_censored=False,
        ),
        dict(
            oxygen_atom=1,
            first_inside_step=3,
            last_inside_step=4,
            observed_span_fs=1,
            left_censored=False,
            right_censored=True,
        ),
    ]
    assert result["interface"]["transfer_candidates"] == [
        dict(
            hydrogen_atom=3,
            donor_oxygen_atom=1,
            acceptor_oxygen_atom=2,
            last_donor_step=1,
            first_acceptor_step=2,
            confirmed_step=3,
        ),
    ]


def test_stratified_selection_reproducibility_and_geometry_bound_label_export(tmp_path):
    geometry = [("O", [0, 0, 0]), ("H", [0, 0, 1]), ("H", [1, 0, 0])]
    store = _store(tmp_path, [geometry] * 40, energies=np.linspace(-4, -2, 40))
    options = dict(edges=[-110, -80, -50], minimum_spacing_fs=4, seed=17, per_stratum=2)
    preview = export_aimd_frames(store, options)
    assert preview == export_aimd_frames(store, options)
    assert [row["selected"] for row in preview["strata"]] == [2, 2]
    assert min(np.diff([frame["time_fs"] for frame in preview["frames"]])) >= 4
    destination = tmp_path / "relabel"
    manifest = export_aimd_frames(store, options, destination)
    assert len(manifest["file_sha256"]) == 4
    original = manifest["frames"][0]
    with (destination / original["filename"]).open("rb") as handle:
        assert (
            hashlib.file_digest(handle, "sha256").hexdigest()
            == manifest["file_sha256"][original["filename"]]
        )
    with pytest.raises(FileExistsError):
        export_aimd_frames(store, options, destination)
    assert export_aimd_frames(store, {})["status"] == "blocked"
    label = dict(
        frame_id=original["frame_id"],
        method_ref="pbe.1",
        task_ref="task.single-point.1",
        scf_status="converged",
        source_kind="synthetic",
        artifact_sha256="2" * 64,
        symbols=["H", "O", "H"],
        pbc=[True, True, True],
        cell_angstrom=CELL,
        positions_angstrom=[[6, 0, 0], [0, 0, 0], [0, 0, 1]],
        forces_ev_per_angstrom=[[1, 0, 0], [2, 0, 0], [3, 0, 0]],
        energy_ev=-124,
        energy_kind="electronic_energy",
        source_to_label_atom_index=[1, 2, 0],
    )
    rejected = bind_aimd_dft_labels(
        manifest,
        [dict(label, scf_status="unknown")],
        method_ref="pbe.1",
        energy_kind="electronic_energy",
    )
    assert rejected["rejected"][0]["reason"] == "label SCF convergence required"
    rejection = bind_aimd_dft_labels(
        manifest,
        [dict(label, source_to_label_atom_index=[1, 0, 2])],
        method_ref="pbe.1",
        energy_kind="electronic_energy",
    )
    assert "changed geometry" in rejection["rejected"][0]["reason"]
    training = tmp_path / "training"
    result = bind_aimd_dft_labels(
        manifest,
        [label],
        method_ref="pbe.1",
        energy_kind="electronic_energy",
        destination=training,
    )
    assert result["status"] == "partial"
    atoms = read(training / original["filename"])
    assert atoms.get_potential_energy() == -124
    assert atoms.get_forces()[:, 0].tolist() == [2, 3, 1]
    with pytest.raises(ValueError, match="digest disagrees"):
        original["geometry"]["positions_angstrom"][0][0] = 0.5
        bind_aimd_dft_labels(manifest, [label], method_ref="pbe.1", energy_kind="electronic_energy")


def test_cp2k_selection_to_vasp_single_point_output_and_training(tmp_path):
    position = [("H", [2.5, 0, 0])]
    store = _store(tmp_path, [position])
    selection = export_aimd_frames(store, {"minimum_spacing_fs": 1})
    frame_id = selection["frames"][0]["frame_id"]
    xml, outcar = tmp_path / "vasprun.xml", tmp_path / "OUTCAR"
    bases = "".join(f"<v>{' '.join(map(str, vector))}</v>" for vector in CELL)
    xml.write_text(f"""<modeling>
<atominfo><array name="atoms"><set><rc><c>H</c></rc></set></array></atominfo>
<incar><i name="IBRION">-1</i></incar>
<calculation>
<energy><i name="e_fr_energy">-2</i></energy>
<scstep><energy><i name="e_fr_energy">-2</i></energy></scstep>
<structure><crystal><varray name="basis">{bases}</varray></crystal>
<varray name="positions"><v>0.5 0 0</v></varray></structure>
<varray name="forces"><v>0.1 -0.2 0.3</v></varray>
</calculation>
</modeling>""")
    outcar.write_text(
        "Iteration 1(1)\naborting loop because EDIFF is reached\nfree energy TOTEN = -2\n"
    )
    label_store = tmp_path / "dft.db"
    result = ingest_aimd_trajectory(
        label_store,
        [
            dict(
                path=str(xml),
                log_path=str(outcar),
                format="vasprun_xml",
                source_kind="synthetic",
                method_ref="dft.static.pbe",
                task_ref="task.relabel.1",
            )
        ],
    )
    assert result["status"] == "ok", result
    label = aimd_dft_label_from_store(
        label_store,
        1,
        frame_id,
        energy_kind="electronic_free_energy_ev",
        source_to_label_atom_index=[0],
    )
    assert label["scf_status"] == "converged"
    assert label["artifact_refs"]["log_path"]["path"] == str(outcar)
    report = bind_aimd_dft_labels(
        selection,
        [label],
        method_ref="dft.static.pbe",
        energy_kind="electronic_free_energy_ev",
        destination=tmp_path / "cross-engine-training",
    )
    assert report["status"] == "ok"
    assert report["accepted_by_source_kind"] == {"synthetic": 1}
    assert report["accepted"][0]["mapped_forces_ev_per_angstrom"] == [[0.1, -0.2, 0.3]]


@pytest.mark.parametrize("offset", [0.0, -1.0, 12345.0, 1_000_000.0])
def test_physical_lag_bins_match_decimal_grid_without_bridging_gaps(offset):
    from chem_compute_md.aimd_lag import LagCorrelation

    correlation = LagCorrelation([0.1, 0.2, 0.3, 0.4])
    # Two blocks: n-1 adjacent pairs, n-2 second neighbours, n-3 third neighbours.
    for block in (range(6), range(6, 11)):
        for step in block:
            correlation.add(offset + step / 10, step % 2)
        correlation.end_block()
    bins = correlation.report()["bins"]
    assert [row["pairs"] for row in bins] == [9, 7, 5]
    assert [row["pearson"] for row in bins] == pytest.approx([-1, 1, -1])


def test_physical_lag_bins_preserve_observable_off_grid_times():
    from chem_compute_md.aimd_lag import LagCorrelation

    correlation = LagCorrelation([0.1, 0.2, 0.3, 0.4])
    for lag in [0.1 - 1e-9, 0.2 - 1e-9, 0.2, 0.2 + 1e-9, 0.4 - 1e-9, 0.4]:
        correlation.add(12345.0, 0)
        correlation.add(12345.0 + lag, 1)
        correlation.end_block()
    bins = correlation.report()["bins"]
    assert [row["pairs"] for row in bins] == [1, 2, 1]
    assert all(row["pearson"] is None for row in bins)


@pytest.mark.parametrize("pbc", [(True, True, False), (False, True, False)])
def test_open_axes_contribute_no_images_even_for_oblique_cells(pbc):
    from chem_compute_md.aimd_sampling_events import pair_geometry

    cell = [[6, 0, 0], [0, 6, 0], [0, 30, 8]]
    for z in (2.0, 7.9):
        structure = dict(
            cell_angstrom=cell, positions_angstrom=[[0, 0, 0], [0, 6.1, z]],
        )
        distance, shift = pair_geometry(structure, [0, 1], pbc)
        assert distance == pytest.approx(np.hypot(0.1, z))
        assert shift == [0, -1, 0]
