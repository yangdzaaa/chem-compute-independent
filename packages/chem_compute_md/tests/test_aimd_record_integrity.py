"""Check indexed frame identity before reusing a trajectory as a label source."""

import pytest
from ase import units
from chem_compute_md.aimd_sampling_export import bind_aimd_dft_labels, export_aimd_frames
from chem_compute_md.aimd_trajectory import get_aimd_frame, ingest_aimd_trajectory
from packages.chem_compute_md.tests.test_aimd_sampling import CELL, _store
from packages.chem_compute_md.tests.test_aimd_trajectory import _cp2k


@pytest.mark.parametrize(
    ("header", "coords", "reason"),
    [
        ("0\n", "", "atom count"),
        ("1\ntime=0, E=-2\n", "H 1 2 3", "missing CP2K"),
        ("1\ni=0, time=0\n", "H 1 2", "Cartesian"),
        ("1\ni=0, time=0\n", "H 1 nan 3", "nonfinite"),
        ("1\ni=0, time=0\n", "H 1 bad 3", "convert"),
        ("1\ni=3, i=0, time=0\n", "H 1 2 3", "duplicate"),
        ("1\ni=0, time=3, TIME=0\n", "H 1 2 3", "duplicate"),
        ("1\ni=0, E=-3, e=-2, time=0\n", "H 1 2 3", "duplicate"),
    ],
)
def test_cp2k_bad_title_or_atom_cannot_supply_a_label(tmp_path, header, coords, reason):
    path = tmp_path / "input.xyz"
    db = tmp_path / "store.db"
    path.write_text(header + coords + "\n")
    spec = _cp2k(path, last=0)
    rejected = ingest_aimd_trajectory(db, [spec])
    assert rejected["status"] == "failed" and rejected["frame_count"] == 0
    assert reason in rejected["error"]["message"]
    path.write_text("1\ni=0, time=0, E=-2.0D+00\nH 1.0d+00 2 3\n")
    assert ingest_aimd_trajectory(db, [spec])["status"] == "ok"
    assert get_aimd_frame(db, 0)["thermo"]["potential_ev"] == pytest.approx(-2 * units.Hartree)


@pytest.mark.parametrize("suffix", ["1", "1\ni = 0, time = 0, E=-2\nH 0 0 0\n1"])
def test_incomplete_count_never_commits_a_partial_frame(tmp_path, suffix):
    path = tmp_path / "input.xyz"
    db = tmp_path / "store.db"
    path.write_text(suffix)
    spec = _cp2k(path, allow_partial_tail=True)
    count = suffix.count("time")
    partial = ingest_aimd_trajectory(db, [spec])
    assert partial["frame_count"] == count and partial["pending_tail"]
    path.write_text(suffix + f"\ni={count}, time={count}, E=-2\nH 0 1 0\n")
    assert (
        ingest_aimd_trajectory(db, [spec | dict(allow_partial_tail=False)])["frame_count"]
        == count + 1
    )


XML = """<?xml version="1.0" encoding="UTF-8"?>
<modeling>
<incar><i name="POTIM">0.5</i><i name="IBRION">0</i>
<i name="NELM">2</i><i name="EDIFF">0.0001</i></incar>
<atominfo><array name="atoms"><set><rc><c>H</c></rc></set></array></atominfo>
<calculation>
<scstep><energy><i name="e_fr_energy">-3</i></energy></scstep>
<scstep><energy><i name="e_fr_energy">-4</i></energy></scstep>
<energy><i name="kinetic">0.1</i></energy>
<structure><crystal><varray name="basis"><v>4 0 0</v><v>0 4 0</v><v>0 0 4</v>
</varray></crystal><varray name="positions"><v>0.5 0 0</v></varray></structure>
<varray name="stress"><v>1 0 0</v><v>0 2 0</v><v>0 0 3</v></varray>
</calculation></modeling>
"""


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ("<modeling>", "<!DOCTYPE modeling><modeling>", "document type"),
        ('name="atoms"', 'name="other"', "atominfo"),
        ("structure>", "other>", "no structure"),
        ('name="basis"', 'name="other"', "missing matrix"),
        ("<v>0 4 0</v>", "", "3 x 3"),
        ("<v>0 2 0</v>", "<v>1 2 0</v>", "not symmetric"),
        (">0.1<", ">-0.1<", "negative"),
        ('POTIM">0.5', 'POTIM">1.0', "timestep"),
    ],
)
def test_recover_xml_without_promoting_last_iteration(tmp_path, before, after, reason):
    path = tmp_path / "vasprun.xml"
    store = tmp_path / "store.db"
    spec = dict(format="vasprun_xml", path=str(path), timestep_fs=0.5)
    path.write_text(XML.replace(before, after))
    result = ingest_aimd_trajectory(store, [spec])
    assert result["status"] == "failed" and reason in result["error"]["message"]
    path.write_text(XML)
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    frame = get_aimd_frame(store, 1)
    assert frame["scf"] == "limit_reached"
    assert frame["time_fs"] == 0.5 and frame["positions_angstrom"] == [[2, 0, 0]]
    assert frame["stress_ev_per_angstrom3"][:3] == pytest.approx(
        [-0.1 * units.GPa, -0.2 * units.GPa, -0.3 * units.GPa]
    )


@pytest.mark.parametrize("bad", ["t,time_ps\n1,.5\n", "step,time_fs\n1,.5,2\n"])
def test_indexed_times_require_the_source_step_and_declared_units(tmp_path, bad):
    path = tmp_path / "vasprun.xml"
    store = tmp_path / "store.db"
    time = tmp_path / "times.csv"
    spec = dict(format="vasprun_xml", path=str(path), time_path=str(time))
    path.write_text(XML)
    time.write_text(bad)
    rejected = ingest_aimd_trajectory(store, [spec])
    assert rejected["frame_count"] == 0 and "indexed CSV" in rejected["error"]["message"]
    time.write_text("step,time_fs\n1,.5\n")
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    assert get_aimd_frame(store, 1)["time_fs"] == 0.5


@pytest.mark.parametrize("partial", [True, False])
def test_sealing_xml_does_not_change_the_document_boundary(tmp_path, partial):
    path = tmp_path / "vasprun.xml"
    path.write_text(XML.replace("<modeling>", "<!DOCTYPE modeling><modeling>"))
    result = ingest_aimd_trajectory(
        tmp_path / "trajectory.db",
        [dict(format="vasprun_xml", path=str(path), allow_partial_tail=partial)],
    )
    assert result["frame_count"] == 0
    assert "document type" in result["error"]["message"]


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        ("H O\n", "1 1\n", "explicit element"),
        ("H O\n", "O H\n", "identity or cell"),
        ("10 0 0\n", "12 0 0\n", "identity or cell"),
        ("Cartesian", "Direct", "Cartesian velocity block"),
        ("0 0.5 0\n", "", "truncated"),
        ("0 0.5 0\n", "0 NaN 0\n", "finite velocities"),
    ],
)
def test_contcar_recovery_keeps_the_periodic_image_and_velocity_unit(
    tmp_path, before, after, reason
):
    source = tmp_path / "XDATCAR"
    sidecar = tmp_path / "CONTCAR"
    store = tmp_path / "restart.db"
    atoms = "AIMD\n1\n10 0 0\n0 10 0\n0 0 10\nH O\n1 1\n"
    source.write_text(atoms + "Direct configuration= 1\n0.6 0 0\n0 0 0\n")
    # An equivalent wrapped position need not use the same fractional image.
    valid = atoms + "Direct\n-0.4 0 0\n0 0 0\nCartesian\n0.125 0 0\n0 0.5 0\n"
    sidecar.write_text(valid.replace(before, after))
    spec = dict(
        format="vasp_xdatcar",
        path=source,
        timestep_fs=1,
        velocity_contcar_path=sidecar,
        velocity_contcar_native_step=1,
        velocity_contcar_time_fs=1,
    )
    result = ingest_aimd_trajectory(store, [spec])
    assert result["frame_count"] == 0 and reason in result["error"]["message"]
    sidecar.write_text(valid)
    absent = ingest_aimd_trajectory(store, [spec | dict(velocity_contcar_native_step=2)])
    assert absent["frame_count"] == 0 and "step is absent" in absent["error"]["message"]
    assert ingest_aimd_trajectory(store, [spec])["status"] == "ok"
    frame = get_aimd_frame(store, 1)
    assert frame["velocities_angstrom_per_fs"][1] == pytest.approx([0, 0.5, 0])
    assert frame["positions_angstrom"][0] == pytest.approx([6, 0, 0])


@pytest.fixture
def selection(tmp_path):
    store = _store(tmp_path, [[("O", [0, 0, 0]), ("H", [1, 0, 0])]], trajectory_id="mother")
    manifest = export_aimd_frames(store, {"minimum_spacing_fs": 1, "per_stratum": 1})
    label = dict(
        frame_id=manifest["frames"][0]["frame_id"],
        method_ref="pbe",
        task_ref="single",
        artifact_sha256="b" * 64,
        scf_status="converged",
        source_kind="synthetic",
        symbols=["H", "O"],
        pbc=[True] * 3,
        positions_angstrom=[[6, 0, 0], [0, 0, 0]],
        cell_angstrom=CELL,
        forces_ev_per_angstrom=[[1, 0, 0], [2, 0, 0]],
        energy_ev=-10,
        energy_kind="electronic_energy",
        source_to_label_atom_index=[1, 0],
    )
    return store, manifest, label


def bind(manifest, *labels):
    return bind_aimd_dft_labels(
        manifest, list(labels), method_ref="pbe", energy_kind="electronic_energy"
    )


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"frame_id": "0" * 64}, "absent"),
        ({"source_to_label_atom_index": [1, 1]}, "permutation"),
        ({"source_to_label_atom_index": [0, 1]}, "ordered elements"),
        ({"forces_ev_per_angstrom": [[1, 2, 3]]}, "shape"),
        ({"pbc": [False, True, True]}, "periodic boundary"),
        ({"cell_angstrom": [[5, 0, 0], [2.4, 3, 0], [0.1, 0.3, 9.01]]}, "changed cell"),
        ({"energy_kind": "free_energy"}, "convention"),
    ],
)
def test_reject_mismatched_label_without_poisoning_retry(selection, changes, reason):
    _, manifest, label = selection
    assert reason in bind(manifest, label | changes)["rejected"][0]["reason"]
    assert not bind(manifest, label)["rejected"]


def test_selection_cannot_alias_file_or_poison_retry(selection):
    _, manifest, label = selection
    with pytest.raises(ValueError, match="selection manifest"):
        bind({}, label)
    with pytest.raises(ValueError, match="duplicate frame IDs"):
        bind(manifest | dict(frames=manifest["frames"] * 2), label)
    with pytest.raises(ValueError, match="filename"):
        bind(manifest | dict(frames=[manifest["frames"][0] | dict(filename="../bad")]), label)
    with pytest.raises(ValueError, match="duplicate DFT labels"):
        bind(manifest, label, label)
    with pytest.raises(ValueError, match=r"source_to_label_atom_index|permutation"):
        bind(manifest, label | dict(source_to_label_atom_index=[True, False]))


def test_feedback_needs_the_original_source_split_and_available_proposal(selection):
    store, manifest, label = selection
    lineage = dict(trajectory_splits={"mother": "train"}, trajectory_steps={}, geometry_splits={})
    training = dict(feedback_trajectory_id="mother", feedback_split="train", mlp_lineage=lineage)
    options = dict(minimum_spacing_fs=1, per_stratum=1, retry_only=True)

    def retry(previous=manifest, results=training, steps=(0,)):
        return export_aimd_frames(store, options, feedback=(previous, results, "train", steps))

    with pytest.raises(ValueError, match="mother trajectory ID"):
        retry(previous=manifest | dict(trajectory_id="another"))
    with pytest.raises(ValueError, match="at least one explicit"):
        retry(steps=())
    for steps in ((0, 0), (1,)):
        with pytest.raises(ValueError, match="unique previous proposals"):
            retry(steps=steps)
    for overrides, reason in [
        (dict(trajectory_task_splits={"task.aimd-1": "test"}), "feedback split"),
        (dict(trajectory_steps={"mother": [0]}), "without accepted"),
    ]:
        with pytest.raises(ValueError, match=reason):
            retry(results=training | dict(mlp_lineage=lineage | overrides))
    with pytest.raises(ValueError, match="source changed"):
        retry(previous=manifest | dict(proposal_source_by_step={"0": "c" * 64}))
    with pytest.raises(ValueError, match="frame geometry"):
        retry(previous=manifest | dict(proposal_geometry_by_step={"0": "c" * 64}))
    accepted = training | dict(mlp_lineage=lineage | dict(trajectory_steps={"mother": [0]}))
    with pytest.raises(ValueError, match="geometry or split"):
        retry(results=accepted, steps=())
    frame_id = label["frame_id"]
    for update, status in [
        (dict(missing_frame_ids=[frame_id]), "missing_label"),
        (
            dict(mlp_lineage=lineage | dict(retracted_label_tasks={frame_id: ["prior"]})),
            "retracted",
        ),
        (dict(rejected=[dict(frame_id=frame_id, reason="bad force")]), "rejected"),
        ({}, "unknown"),
    ]:
        result = retry(results=training | update)
        assert result["feedback"]["retry_evidence"][0]["status"] == status
        assert [row["frame_id"] for row in result["frames"]] == [frame_id]


def test_qe_free_energy_binding_never_picks_a_smearing_width_by_order(tmp_path):
    from ase.io import read
    from chem_compute_ml.mlp_fitting_data import labeled_frames_from_extxyz

    store = _store(tmp_path, [[("Cu", [x, 0, 0])] for x in (0, 1)], trajectory_id="cu-replay")
    selection = export_aimd_frames(store, {"static_steps": [0, 1], "static_geometry_format": "qe"}, tmp_path / "selected")
    first, second = selection["frames"]
    energy = "electronic_free_energy_ev"

    def label(frame, width):
        return dict(
            frame_id=frame["frame_id"], method_ref="pbe", task_ref=f"cu-{frame['step']}",
            artifact_sha256="b" * 64, scf_status="converged", source_kind="synthetic",
            symbols=["Cu"], pbc=[True] * 3, cell_angstrom=CELL,
            positions_angstrom=frame["geometry"]["positions_angstrom"],
            forces_ev_per_angstrom=[[0, 0, 0]], force_source="qe_pwscf", energy_ev=-10,
            energy_kind=energy, source_to_label_atom_index=[0],
            qe_smearing=dict(
                input_kind="gaussian", input_degauss_ry=width,
                check="compatible_at_printed_precision" if width else "unverified",
                stdout=dict(kind="gaussian", width_ry=f"{width or .02:.4f}"),
            ),
        )

    def training(*labels, **kwargs):
        return bind_aimd_dft_labels(selection, list(labels), method_ref="pbe", energy_kind=energy, **kwargs)

    initial = label(first, .02)
    for width in (.04, .02004):
        for batch in ([initial, label(second, width)], [label(second, width), initial]):
            result = training(*batch)
            assert not result["accepted"] and len(result["rejected"]) == 2
            assert all("split the batch" in item["reason"] for item in result["rejected"])
    partial = training(initial, label(second, None))
    assert [item["frame_id"] for item in partial["accepted"]] == [first["frame_id"]]
    assert partial["rejected"][0]["qe_smearing"]["check"] == "unverified"

    options = dict(mlp_split="train", mlp_energy_reference="pbe-ref")
    root = tmp_path / "training"
    report = training(initial, destination=root, **options)
    lineage = report["mlp_lineage"]
    assert lineage["qe_smearing_contract"] == dict(kind="gaussian", degauss_ry=.02)
    name = first["filename"]
    atoms = read(root / name)
    assert atoms.info["qe_degauss_ry"] == .02
    assert atoms.calc.results["free_energy"] == -10 and "energy" not in atoms.calc.results
    [row] = labeled_frames_from_extxyz(
        (root / name).read_text(), report["file_sha256"][name], [report["mlp_bindings"][name]],
    )
    assert row["source"]["energy_kind"] == "free_energy" and row["energy"] == -10
    assert training(label(second, .02), previous_mlp_lineage=lineage, **options)["accepted"]
    assert not training(label(second, .04), previous_mlp_lineage=lineage, **options)["accepted"]
    # Pre-contract lineage is not evidence for any particular width.
    legacy = {key: value for key, value in lineage.items() if key != "qe_smearing_contract"}
    assert not training(label(second, .02), previous_mlp_lineage=legacy, **options)["accepted"]


def test_qe_slab_exchange_pins_model_and_preserves_open_axis(tmp_path):
    """Mock the parsed receipt, including independent deck and output fingerprints."""
    from ase.io import read
    from chem_compute_md.aimd_sampling_export import EXPORT_SCHEMA, selection_frame_identity

    geometry = dict(symbols=["H"], pbc=[True, True, False], cell_angstrom=CELL)
    frames = []
    labels = []
    for step in range(2):
        frame = selection_frame_identity(dict(
            **geometry, positions_angstrom=[[0, 0, step]], segment=0, native_step=step,
            source_frame=step, scf="converged", forces_ev_per_angstrom=None,
            artifacts={"path": {"sha256": "a" * 64}},
            source=dict(task_ref="mother", method_ref="md", trajectory_id="slab", source_kind="synthetic"),
        ))
        frames.append(frame | dict(step=step))
        labels.append(dict(
            **frame["geometry"], frame_id=frame["frame_id"], task_ref=f"scf-{step}",
            scf_status="converged", method_ref="pbe", force_source="qe_pwscf", source_kind="native_output",
            energy_ev=-1, energy_kind="potential_ev", forces_ev_per_angstrom=[[0, 0, .1]],
            source_to_label_atom_index=[0], artifact_sha256="b" * 64,
            artifact_refs={k: dict(sha256=h * 64) for k, h in
                           [("input_path", "c"), ("path", "b"), ("qe_upf:H.upf", "d")]},
            qe_input_cutoffs_ry=dict(ecutwfc=45, ecutrho=200),
            qe_upf_review=dict(check="matched", declared={"H": "H.upf"}),
            qe_kpoint_review=dict(check="on_grid", declared=dict(card="automatic", mesh=[4, 2, 1], offsets=[0]*3)),
        ))

    def bind(*rows, **kw):
        return bind_aimd_dft_labels(
            dict(schema_version=EXPORT_SCHEMA, frames=frames), list(rows), method_ref="pbe",
            energy_kind="potential_ev", mlp_split="train", mlp_energy_reference="same", **kw,
        )

    first, second = labels
    dst = tmp_path / "training"
    result = bind(first, destination=dst)
    atoms = read(dst / frames[0]["filename"])
    assert atoms.pbc.tolist() == first["pbc"]
    assert atoms.get_potential_energy() == -1 and atoms.get_forces()[0, 2] == .1
    lineage = result["mlp_lineage"]
    surface = lineage["qe_surface_contract"]
    assert surface["upf_sha256"] == {"H.upf": "d" * 64}
    assert surface["input_cutoffs_ry"] == first["qe_input_cutoffs_ry"]
    assert surface["kpoints"] == first["qe_kpoint_review"]["declared"]
    assert bind(second, previous_mlp_lineage=lineage)["accepted"]
    for edit in [
        dict(qe_input_cutoffs_ry=dict(ecutwfc=40, ecutrho=200)),
        dict(qe_kpoint_review=dict(check="on_grid", declared=surface["kpoints"] | dict(mesh=[3, 2, 1]))),
        dict(artifact_refs=second["artifact_refs"] | {"qe_upf:H.upf": dict(sha256="e"*64)}),
    ]:
        changed = second | edit
        assert not bind(changed, previous_mlp_lineage=lineage)["accepted"]
        assert len(bind(changed, first)["rejected"]) == 2
    for edit in [
        dict(qe_input_cutoffs_ry=None), dict(qe_upf_review=None), dict(source_kind="synthetic"),
        dict(qe_kpoint_review=dict(check="unverified")), dict(pbc=[True]*3),
        dict(qe_kpoint_review=dict(check="on_grid", declared=surface["kpoints"] | dict(offsets=[0,0,1]))),
        dict(positions_angstrom=[[0, 0, CELL[2][2]]]),
    ]:
        assert not bind(first | edit)["accepted"]
