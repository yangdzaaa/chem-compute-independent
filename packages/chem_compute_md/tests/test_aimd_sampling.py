import hashlib
import json
from itertools import product

import numpy as np
import pytest
from ase import units
from ase.io import read
from chem_compute_md.aimd_sampling import _Correlation, analyze_aimd_trajectory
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
