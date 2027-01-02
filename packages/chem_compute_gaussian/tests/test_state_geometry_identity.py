"""Molecular reference and candidate identity through the engine-domain comparator."""

import hashlib
from pathlib import Path

import pytest
from packages.chem_compute_gaussian.tests.test_state_comparison import hydrogen, orca, setup


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers import gaussian_state_tools

    return gaussian_state_tools


def put(path, comment="", rows="H 0 0 0\nH 0 0 .74"):
    path.write_text(f"2\n{comment}\n{rows}\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("comment", [
    'pbc="F F F" pbc="T T T"', 'PBC="T T F" pbc="F F F"',
    'pbc="F F F"pbc="T T T"', 'pbc="F F F" pbc',
    'pbc="F F F" PBC = "F F F"', '"pbc"="T F F"',
    'pbc="F F F" pbc = ', 'pbc="F F F" pbc="F F',
    'Lattice="1 2" pbc="F F F"', 'Lattice="1 0 0 0 1 0 0 0 1"',
    'Properties=species:S:1:pos:R:3 Properties=species:S:1:frac:R:3',
    'properties=species:S:1:forces:R:3 Properties=species:S:1:pos:R:3',
    'note="Properties=species:S:1:pos:R:3 " Properties=species:S:1:frac:R:3',
    'note="Properties=species:S:1:pos:R:3 " Properties=',
    'Properties=species:S:1:pos:R:3 charge=0 Charge=1',
    'units=Bohr', 'coordinate_mode=fractional', 'coordinates=direct',
    'position_units=nm', 'distance_unit=bohr', 'coords=fractional', 'coord_mode=direct',
    'pbc="F F F" Lattice="1 0 0 0 Inf 0 0 0 1"', 'pbc=true',
    'pbc="F F F" "PBC"="T T T"', 'pbc="F F F" periodic=true',
    'pbc', 'pbc T T T', 'pbc=F F T', 'pbc=F T', 'pbc="0 1 0"', 'pbc="F F F" T T T',
    'pbc=F pbc=T', 'pbc=F periodic=F', 'pbc=F,', 'pbc="F F"', 'pbc="F F F F"',
])
def test_ambiguous_source_cannot_issue_energy_differences(tmp_path, adapter, comment):
    args = setup(tmp_path, hydrogen)
    put(tmp_path / "h2.xyz", comment)
    result = adapter.compare_states(args)
    assert result["status"] == "BLOCK" and result["blockers"]
    assert "pairs" not in result


@pytest.mark.parametrize("comment", [
    "", "molecule's original xyz", "H2 translated and rotated", "arbitrary comment about pbc",
    'Properties="species:S:1:pos:R:3" pbc="F F F"',
    "pbc='False False False' Properties = species:S:1:pos:R:3",
    'Lattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 pbc="F F F"',
    'pbc={F F F} units=angstrom', 'pbc=[F,F,F] unit=Å coordinates=Cartesian',
    'periodic=F position_unit=A coord_type=cart', 'units=A', 'coordinate_units=ångströms',
    'pbc=F', 'pbc=False', 'pbc="0 0 0"', 'pbc=0 Properties=species:S:1:pos:R:3',
    'note="computed with pbc=T on slab" pbc="F F F"',
    'description="Properties=species:S:1:forces:R:3" Properties=species:S:1:pos:R:3',
])
def test_single_cartesian_frame_keeps_unambiguous_evidence(tmp_path, adapter, comment):
    args = setup(tmp_path, orca)
    args["geometry_sha256"] = put(tmp_path / "h2.xyz", comment)
    result = adapter.compare_states(args)
    assert result["status"] == "ok" and result["geometry_sha256"] == args["geometry_sha256"]
    assert result["pairs"][0]["delta_e_hartree"] == pytest.approx(0.3)
    assert result["geometry_evidence"]["unit"] == "angstrom"


@pytest.mark.parametrize(("comment", "reason"), [
    ('pbc="F F F" pbc="T T T"', "duplicate_xyz_pbc"),
    ('Properties=species:S:1:pos:R:3 Properties=species:S:1:frac:R:3', "duplicate_xyz_properties"),
    ('charge=-1 multiplicity=1', "candidate_charge_mismatch"),
    ('charge=0 multiplicity=3', "candidate_multiplicity_mismatch"),
    ('units=nm', "xyz_length_unit_not_angstrom"),
])
@pytest.mark.parametrize("engine", [hydrogen, orca])
def test_bad_candidate_does_not_discard_its_siblings(tmp_path, adapter, comment, reason, engine):
    args = setup(tmp_path, engine)
    original = args["candidates"][0]
    bad = tmp_path / "bad.extxyz"
    args["candidates"].insert(0, dict(original, id="bad", geometry_path=bad.name, geometry_sha256=put(bad, comment)))
    result = adapter.compare_states(args)
    assert result["comparable_pairs"] == 1
    assert result["candidates"][0]["blockers"] == [reason]
    assert all("delta_e_hartree" not in pair for pair in result["pairs"][:2])
    assert result["pairs"][2]["delta_e_hartree"] == pytest.approx(0.3)
    assert result["distinct_segments_read"] == 2


@pytest.mark.parametrize("rows", [
    "H 0 0 0\n\nH 0 0 0.74", "H 0 0 0\nH 0 0 0.7_4", "H 0 0 0\nH 0 0 7.4e-1\n2\n",
    "H 0 0 0\nH 0 0 nan", "H 0 0 0\nH 0 0 0.74\nVEC1 1 0 0", "H 0 0 0\nH 0 0 0.74 0",
])
def test_xyz_cannot_silently_repair_broken_rows(tmp_path, adapter, rows):
    args = setup(tmp_path, hydrogen)
    put(tmp_path / "h2.xyz", "", rows)
    assert adapter.compare_states(args)["status"] == "BLOCK"


@pytest.mark.parametrize("engine", [hydrogen, orca])
def test_multi_job_index_created_once_even_when_last_segment_selected_first(tmp_path, adapter, engine):
    args = setup(tmp_path, engine)
    sep = "--Link1--\n" if engine is hydrogen else "INPUT FILE\n"
    full = tmp_path / "bundle.log"
    full.write_text(engine() + sep + engine(3, energy="-0.8"))
    first, second = args["candidates"]
    first["source"].update(path=full.name, segment_index=0)
    second["source"].update(path=full.name)
    args["candidates"] = [second, first, dict(first, id="copy", geometry_path="h2.xyz")]
    z = adapter.compare_states(args)
    assert z["distinct_logs_indexed"] == 1 and z["distinct_segments_read"] == 2
    assert z["distinct_geometries_read"] == 1
    assert z["comparable_pairs"] == 2
    assert z["pairs"][0]["delta_e_hartree"] == pytest.approx(-0.3)
    assert z["pairs"][2]["reason"] == "same_result_reused"
    assert z["candidates"][0]["source"]["segment"]["segment_index"] == 1
    assert z["candidates"][1]["source"]["segment"]["segment_index"] == 0


def test_repeated_proof_is_scoped_to_one_request_and_each_claim(tmp_path, adapter, monkeypatch):
    from packages.chem_compute_gaussian.tests.test_checkpoint_state_binding import files, pins

    from chem_compute_gaussian import checkpoint_binding

    args = setup(tmp_path, hydrogen)
    paths = files(tmp_path)
    evidence = pins(paths)
    receipt = dict(chk_path="job.chk", fchk_path="job.fchk", chk_sha256=evidence["chk_sha256"],
                   fchk_sha256=evidence["fchk_sha256"], energy_tolerance_hartree=1e-7)
    first = args["candidates"][0]
    first["source"].update(path="job.log", sha256=evidence["log_sha256"], checkpoint_evidence=receipt)
    args["candidates"].append(dict(first, id="copy"))
    calls = []
    original = checkpoint_binding.checkpoint_geometry

    def count(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(checkpoint_binding, "checkpoint_geometry", count)
    z = adapter.compare_states(args)
    assert len(calls) == 1
    assert z["comparable_pairs"] == 2 and z["pairs"][1]["reason"] == "same_result_reused"
    bad = dict(receipt, chk_sha256="f" * 64)
    args["candidates"][2]["source"] = dict(first["source"], checkpoint_evidence=bad)
    z = adapter.compare_states(args)
    assert "chk_sha256_mismatch" in z["candidates"][2]["blockers"]
    assert z["comparable_pairs"] == 1
    paths[0].write_bytes(b"X" * paths[0].stat().st_size)
    z = adapter.compare_states(args)
    assert z["comparable_pairs"] == 0
    assert "chk_sha256_mismatch" in z["candidates"][0]["blockers"]


def test_repeated_damaged_fchk_is_checked_once_without_hiding_recovery(tmp_path, adapter, monkeypatch):
    from packages.chem_compute_gaussian.tests.test_checkpoint_state_binding import files, pins

    from chem_compute_gaussian import checkpoint_binding

    args = setup(tmp_path, hydrogen)
    paths = files(tmp_path)
    parent = args["candidates"][0]
    args["candidates"].extend(dict(parent, id=f"copy{i}") for i in range(6))
    original = checkpoint_binding.checkpoint_geometry
    reads = []

    def counted(*args, **kwargs):
        reads.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(checkpoint_binding, "checkpoint_geometry", counted)
    pristine = paths[1].read_text()
    for n, raw in enumerate((pristine.replace("1 0 0 1", "0 0 0 0", 1), pristine), 1):
        paths[1].write_text(raw)
        keys = pins(paths)
        parent["source"].update(path="job.log", sha256=keys["log_sha256"], checkpoint_evidence={
            "chk_path": "job.chk", "fchk_path": "job.fchk", "chk_sha256": keys["chk_sha256"],
            "fchk_sha256": keys["fchk_sha256"], "energy_tolerance_hartree": 1e-7,
        })
        result = adapter.compare_states(args)
        assert reads == [paths[1]] * n
        assert result["comparable_pairs"] == (0 if n == 1 else 7)
        assert result["candidates"][1]["status"] == "verified"
        assert ("fchk_zero_mo_vector" in result["candidates"][-1]["blockers"]) == (n == 1)


def test_global_charge_is_source_metadata_and_not_a_candidate_override(tmp_path, adapter):
    args = setup(tmp_path, hydrogen)
    put(tmp_path / "h2.xyz", "charge=0 multiplicity=1")
    result = adapter.compare_states(args)
    assert result["comparable_pairs"] == 1
    assert result["geometry_evidence"]["multiplicity"] == 1
    args["candidates"][1]["geometry_path"] = "h2.xyz"
    assert adapter.compare_states(args)["candidates"][1]["blockers"] == ["candidate_multiplicity_mismatch"]


@pytest.mark.parametrize(("parent", "child", "status"), [
    ("/calc/Gau-123.chk", "/calc/Gau-123.chk", "verified"),
    ("/calc/Gau-123.chk", "/other/Gau-123.chk", "restart_parent_filename_mismatch"),
    ("", "/calc/Gau-123.chk", "restart_parent_filename_unconfirmed"),
])
def test_internal_frequency_uses_only_consistent_optimizer_echoes(tmp_path, adapter, parent, child, status):
    from packages.chem_compute_gaussian.tests.test_state_comparison import internal_frequency

    args = setup(tmp_path, hydrogen)
    first = args["candidates"][0]
    first["source"]["role"] = "frequency"
    opt, freq = internal_frequency().split(" Link1:")
    if parent:
        opt = opt.replace(" Optimization completed.", f' Initial guess from the checkpoint file: "{parent}"\n'
                          " Optimization completed.")
    freq = freq.replace("Charge =", f' Structure from the checkpoint file: "{child}"\nCharge =')
    (tmp_path / "state0.log").write_text(opt + " Link1:" + freq)
    row = adapter.compare_states(args)["candidates"][0]
    if status == "verified":
        assert row["status"] == "verified" and row["restart_filename_matches"]
        assert row["restart_filename_evidence"] == "internal_optimization_echo"
        assert "checkpoint" not in row["parent"]
    else:
        assert status in row["blockers"]


@pytest.mark.parametrize("engine", [hydrogen, orca])
def test_intermediate_geometry_cannot_bridge_nonmatching_candidate_pair(tmp_path, adapter, engine):
    args = setup(tmp_path, engine)
    for i, dist in enumerate((0.73985, 0.74015)):
        path = tmp_path / f"m{i}.xyz"
        put(path, "", f"H 0 0 0\nH 0 0 {dist}")
        args["candidates"][i]["geometry_path"] = path.name
    z = adapter.compare_states(args)
    assert all(row["status"] == "verified" for row in z["candidates"])
    assert z["pairs"][0]["reason"] == "candidate_pair_geometry_mismatch"
    assert not z["comparable_pairs"]


@pytest.mark.parametrize(("props", "rows"), [
    ("Z:I:1:pos:R:3", "1 0 0 0\n1 0 0 .74"),
    ("species:S:1:pos:R:3:forces:R:3", "H 0 0 0 1 2 3\nH .74 0 0 4 5 6"),
    ("atom_id:I:1:pos:R:3:species:S:1", "8 0 0 0 H\n4 .74 0 0 H"),
])
def test_extended_properties_preserve_cartesian_column_identity(tmp_path, adapter, props, rows):
    args = setup(tmp_path, orca)
    put(tmp_path / "h2.xyz", f'Properties="{props}" pbc="F F F"', rows)
    z = adapter.compare_states(args)
    assert z["geometry_evidence"]["properties"] == props and z["comparable_pairs"] == 1


def test_swapped_ordered_atom_ids_and_fractional_columns(tmp_path, adapter):
    args = setup(tmp_path, hydrogen)
    fields = "Properties=species:S:1:pos:R:3:atom_id:I:1"
    put(tmp_path / "h2.xyz", fields, "H 0 0 0 5\nH .74 0 0 6")
    put(tmp_path / "shift.extxyz", fields, "H 0 0 0 6\nH .74 0 0 5")
    args["candidates"][0]["geometry_path"] = "shift.extxyz"
    z = adapter.compare_states(args)
    assert z["candidates"][0]["blockers"] == ["ordered_atom_id_mismatch"]
    assert z["candidates"][1]["status"] == "verified"
    put(tmp_path / "h2.xyz", "Properties=species:S:1:frac:R:3")
    assert adapter.compare_states(args)["status"] == "BLOCK"


def final_orientation(engine, mult, evaluated, final):
    sample = engine(mult, length=final)
    start, end = (" Standard orientation", " SCF Done:") if engine is hydrogen else (
        "CARTESIAN COORDINATES", "*** SCF CONVERGED"
    )
    frame = sample[sample.index(start):sample.index(end)]
    marker = " Normal" if engine is hydrogen else "****ORCA"
    return engine(mult, length=evaluated).replace(marker, frame + marker)


@pytest.mark.parametrize("engine", [hydrogen, orca])
def test_pair_compares_the_actual_scf_frames_even_when_end_frames_match(tmp_path, adapter, engine):
    args = setup(tmp_path, engine)
    for i, dist in enumerate((0.73985, 0.74015)):
        (tmp_path / f"state{i}.log").write_text(final_orientation(engine, i * 2 + 1, dist, 0.74))
    z = adapter.compare_states(args)
    assert all(row["status"] == "verified" for row in z["candidates"])
    assert z["pairs"][0]["reason"] == "pair_geometry_mismatch"
    assert z["comparable_pairs"] == 0
    args["candidates"][0]["geometry_path"] = "specific.xyz"
    put(tmp_path / "specific.xyz", rows="H 0 0 0\nH 0 0 .74015")
    z = adapter.compare_states(args)
    assert "candidate_geometry_mismatch" in z["candidates"][0]["blockers"]


def test_signed_checkpoint_cannot_bridge_different_geometries(tmp_path, adapter):
    from ase.units import Bohr
    from chem_compute_gaussian.checkpoint_binding import inspect_binding
    from packages.chem_compute_gaussian.tests.test_checkpoint_state_binding import files, pins

    args = setup(tmp_path, hydrogen)
    paths = files(tmp_path)
    _, fchk, log = paths
    log.write_text("%chk=job.chk\n" + final_orientation(hydrogen, 1, 0.73985, 0.74015))
    expected = dict(pins(paths), max_rmsd_angstrom=0.0001)
    outcome, _ = inspect_binding(*paths, expected=expected, segment_index=None)
    assert not outcome["verified"] and "checkpoint_geometry_mismatch" in outcome["blockers"]
    log.write_text("%chk=job.chk\n" + hydrogen(length=0.74015))
    fchk.write_text(fchk.read_text().replace("1.39839733", str(0.74030 / Bohr)))
    evidence = pins(paths)
    proof = dict(chk_path="job.chk", fchk_path="job.fchk", chk_sha256=evidence["chk_sha256"],
                 fchk_sha256=evidence["fchk_sha256"], energy_tolerance_hartree=1e-7)
    args["candidates"][0]["source"].update(path="job.log", sha256=evidence["log_sha256"], checkpoint_evidence=proof)
    z = adapter.compare_states(args)
    assert "checkpoint_geometry_mismatch" in z["candidates"][0]["blockers"]
    assert z["comparable_pairs"] == 0


def test_changed_snapshot_cannot_satisfy_new_claim(tmp_path, adapter):
    path = tmp_path / "state.log"
    path.write_text(hydrogen())
    sources = adapter._Sources(str(tmp_path))
    _, pin = sources.read(path.name, None)
    path.write_text(hydrogen(3))
    with pytest.raises(ValueError, match="state_input_changed_during_read"):
        sources.read(path.name, pin)


def test_extended_xyz_validates_the_printed_columns_before_library_conversion(tmp_path, adapter):
    args = setup(tmp_path, orca)
    prop = "Properties=Z:I:1:pos:R:3"
    put(tmp_path / "h2.xyz", prop, "1 0 0 0\n1 0 0 0.7_4")
    assert adapter.compare_states(args)["status"] == "BLOCK"
    put(tmp_path / "h2.xyz", prop + " charge=0.0 multiplicity=1.00", "1 0 0 0\n1 0 0 0.74")
    assert adapter.compare_states(args)["geometry_evidence"]["multiplicity"] == 1


def test_bad_sibling_symlink_does_not_abort_other_readers(tmp_path, adapter):
    args = setup(tmp_path, hydrogen)
    loop = tmp_path / "loop.xyz"
    loop.symlink_to(loop)
    args["candidates"].append(dict(args["candidates"][0], id="loop", geometry_path=loop.name))
    z = adapter.compare_states(args)
    assert z["comparable_pairs"] == 1
    assert z["candidates"][-1]["blockers"] == ["state_source_unreadable"]


@pytest.mark.parametrize("child", ["working.chk", "elsewhere/working.chk"])
def test_internal_frequency_does_not_inherit_the_optimizers_oldchk(child):
    from chem_compute_gaussian.electronic_state import read_state
    from packages.chem_compute_gaussian.tests.test_state_comparison import internal_frequency

    opt, freq = internal_frequency().split(" Link1:")
    opt = "%oldchk=seed.chk\n%chk=working.chk\n" + opt
    freq = freq.replace("Charge =", f' Structure from the checkpoint file: "{child}"\nCharge =')
    state = read_state(opt + " Link1:" + freq, None)
    assert state["checkpoint"] == "working.chk"
    assert state["restart_file"] == state["geometry_checkpoint"] == child
    if child == "working.chk":
        assert not state["blockers"]
    else:
        assert "restart_parent_filename_mismatch" in state["blockers"]


@pytest.mark.parametrize("engine", [hydrogen, orca])
def test_other_state_must_match_candidate_geometry_even_if_only_one_declared(tmp_path, adapter, engine):
    args = setup(tmp_path, engine)
    put(tmp_path / "specific.xyz", rows="H 0 0 0\nH 0 0 .73985")
    args["candidates"][0]["geometry_path"] = "specific.xyz"
    (tmp_path / "state1.log").write_text(engine(3, length=0.74015))
    z = adapter.compare_states(args)
    assert z["pairs"][0]["reason"] == "candidate_pair_geometry_mismatch"
    assert all(row["status"] == "verified" for row in z["candidates"])


@pytest.mark.parametrize("engine", [hydrogen, orca])
def test_incomplete_tail_is_not_repaired_with_earlier_scf_by_cached_segment(tmp_path, adapter, engine):
    args = setup(tmp_path, engine)
    sample = tmp_path / "bundle.log"
    sep = "--Link1--\n" if engine is hydrogen else "INPUT FILE\n"
    sample.write_text(engine() + sep + engine(3, energy="-0.8") + sep + engine().rsplit("\n", 2)[0])
    a, b = args["candidates"]
    for index, item in enumerate([a, b]):
        item["source"].update(path=sample.name, segment_index=index)
    args["candidates"].insert(0, dict(a, id="latest", source=dict(path=sample.name,
                                    engine=a["source"]["engine"], role="single_point")))
    z = adapter.compare_states(args)
    assert z["comparable_pairs"] == 1 and z["distinct_logs_indexed"] == 1
    latest = z["candidates"][0]
    assert latest["status"] == "unknown" and latest["source"]["segment"]["segment_index"] == 2
    assert latest["blockers"] and z["pairs"][-1]["delta_e_hartree"] == pytest.approx(0.3)
    assert "_frames" not in str(z)


@pytest.mark.parametrize("engine", [hydrogen, orca])
@pytest.mark.parametrize(("intermediate", "reason"), [
    ("./parent", "restart_parent_checkpoint_reused"),
    ("", "restart_intervening_output_unknown"),
    ("separate", None),
])
def test_intervening_job_may_replace_the_same_checkpoint(tmp_path, adapter, engine, intermediate, reason):
    args = setup(tmp_path, engine)
    first = args["candidates"][0]
    shared = tmp_path / "bundle.log"
    first["parent"] = dict(first["source"], path=shared.name, segment_index=0)
    first["source"] = dict(first["parent"], segment_index=2)
    if engine is hydrogen:
        parent = "%chk=parent.chk\n" + engine()
        middle = f"%chk={intermediate}.chk\n" + engine(3)
        child = "%oldchk=parent.chk\n%chk=new.chk\n" + engine(route="SP Geom=AllCheck Guess=Read")
        separator = "--Link1--\n"
    else:
        parent = '%base "parent"\n' + engine()
        middle = f'%base "{intermediate}"\n' + engine(3)
        child = '%moinp "parent.gbw"\n' + engine(route="SP MOREAD")
        separator = "INPUT FILE\n"
    shared.write_text(separator.join((parent, middle if intermediate else engine(3), child)))
    result = adapter.compare_states(args)
    item = result["candidates"][0]
    assert item["parent"]["segment"]["segment_index"] == 0
    assert item["source"]["segment"]["segment_index"] == 2
    assert result["candidates"][1]["status"] == "verified"
    if reason:
        assert reason in item["blockers"]
        assert result["comparable_pairs"] == 0 and item["status"] != "verified"
    else:
        assert item["status"] == "verified" and item["restart_filename_matches"]
        assert result["comparable_pairs"] == 1


def test_exported_source_rows_and_masses_are_not_isotope_or_atom_id_proof(tmp_path, adapter):
    args = setup(tmp_path, orca)
    header = "Properties=species:S:1:pos:R:3:source_index:I:1"
    xyz = tmp_path / "h2.xyz"
    plain = adapter.compare_states(args)
    put(xyz, header, "H 0 0 0 0\nH .74 0 0 1")
    indexed = adapter.compare_states(args)
    assert indexed["geometry_evidence"]["source_indices"] == [0, 1]
    assert "atom_ids_sha256" not in indexed["geometry_evidence"]
    assert indexed["pairs"] == plain["pairs"]
    put(xyz, header + ":masses:R:1", "H 0 0 0 0 1.007825\nH .74 0 0 1 2.01410")
    labelled = adapter.compare_states(args)
    proof = labelled["geometry_evidence"]
    assert proof["mass_record"]["printed_masses"] == ["1.007825", "2.01410"]
    assert proof["mass_record"]["source_masses_dalton"] == [1.007825, 2.01410]
    assert not proof["isotope_identity_verified"]
    assert "electronic_geometry_only_isotope_identity_unverified" in labelled["warnings"]
    assert labelled["pairs"] == plain["pairs"]
    # Permuting otherwise identical H atoms can leave the best-fit RMSD zero.
    for rows in ("H 0 0 0 1 2\nH .74 0 0 0 1", "H 0 0 0 0 1\nH .74 0 0 0 2",
                 "H 0 0 0 0 1\nH .74 0 0 2 2", "H 0 0 0 0 1\nH .74 0 0 1.0 2",
                 "H 0 0 0 0 1\nH .74 0 0 1 0", "H 0 0 0 0 1\nH .74 0 0 1 NaN",
                 "H 0 0 0 0 1\nH .74 0 0 1", "H 0 0 0 0 1\nH .74 0 0 1 2 9"):
        put(xyz, header + ":masses:R:1", rows)
        assert adapter.compare_states(args)["status"] == "BLOCK", rows
    put(xyz, header + ":masses:S:1", "H 0 0 0 0 1\nH .74 0 0 1 2")
    assert adapter.compare_states(args)["status"] == "BLOCK"
