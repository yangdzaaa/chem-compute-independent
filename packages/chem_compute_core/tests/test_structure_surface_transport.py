"""Exercise normal spacing, constraints, and safe local snapshot handoffs."""

import importlib.util
import shutil

import numpy as np
import pytest
from _mcp_test_helpers import import_structure_server
from ase.io import read
from test_modeling_offline_handoffs import _example, _router


def _faces(root, *, a=4, c="12 1 0", mask="T F F"):
    # The substrate crosses the periodic x boundary. The surface spans y and z.
    substrate = root / "POSCAR.sub"
    film = root / "POSCAR.film"
    substrate.write_text("sub\n1\n0 4 0\n0 0 4\n12 1 0\nCu\n2\nCartesian\n11 0 0\n1 0 0\n")
    film.write_text(
        f"film\n1\n0 {a} 0\n0 0 4\n{c}\nNi\n2\nSelective dynamics\nCartesian\n"
        f"3 0 0 F F F\n4 0 0 {mask}\n"
    )
    return dict(
        film_path=str(film),
        substrate_path=str(substrate),
        gap=2.0,
        output_path=str(root / "POSCAR.stack"),
    )


def test_interface_uses_normal_and_preserves_film_constraints(tmp_path):
    _faces(tmp_path)
    args = _example("structure_build_interface", "matched_stack", tmp_path)
    with _router(tmp_path) as run:
        result = run("structure_build_interface", args)
        assert result["status"] == "ok"
        model = read(args["output_path"], format="vasp")
        assert model.get_chemical_symbols() == ["Cu", "Cu", "Ni", "Ni"]
        assert np.diff(model.positions[:, 0]) == pytest.approx([2, 2, 1])
        constraints = {type(c).__name__: c for c in model.constraints}
        assert constraints["FixAtoms"].get_indices().tolist() == [2]
        assert constraints["FixScaled"].get_indices().tolist() == [3]
        assert constraints["FixScaled"].mask.tolist() == [False, True, True]
        preflight = run(
            "structure_scientific_preflight_by_task_family",
            dict(
                task_family="interface", structure_path=args["output_path"], min_vacuum_thickness=9
            ),
        )
        assert preflight["preflight"]["vacuum_thickness"] == pytest.approx(7)
        assert preflight["status"] == "invalid"


@pytest.mark.parametrize(
    ("replace", "reason"),
    [
        ({"a": 5}, "interface_in_plane_cell_mismatch"),
        ({"c": "12 0 0", "mask": "F F T"}, "interface_constraint_basis_mismatch"),
    ],
)
def test_interface_cannot_silently_change_period_or_allowed_motion(tmp_path, replace, reason):
    args = _faces(tmp_path, **replace)
    with pytest.raises(ValueError, match=reason):
        import_structure_server().structure_build_interface(args)
    assert not (tmp_path / "POSCAR.stack").exists()


def test_explicit_zero_clearance_and_constraint_groups_survive_family_routing(tmp_path):
    path = tmp_path / "POSCAR"
    path.write_text(
        "top\n1\n4 0 0\n0 4 0\n0 0 14\nCu C\n1 1\nSelective dynamics\nCartesian\n"
        "0 0 1 F F F\n0 0 3 T T T\n"
    )
    args = dict(
        structure_path=str(path), adsorbate_indices=[1], slab_indices=[0], adsorbate_bond_pairs=[]
    )
    with _router(tmp_path) as run:
        direct = run("structure_adsorption_preflight", args)
        assert direct["problems"] == ["adsorbate_periodic_image_too_close"]
        args.update(min_lateral_image_distance=0)
        direct = run("structure_adsorption_preflight", args)
        assert direct["status"] == "ok", direct["problems"]
        assert direct["min_lateral_image_distance"] == pytest.approx(4)
        example = _example("structure_scientific_preflight_by_task_family", "dense_layer", tmp_path)
        family = run("structure_scientific_preflight_by_task_family", example)
        assert family["status"] == "ok"
        checked = family["preflight"]
        assert checked["constraint_policy_audit"]["status"] == "PASS"
        assert checked["adsorbate_indices"] == [1] and checked["slab_indices"] == [0]
        assert checked["thresholds_angstrom"]["min_lateral_image_distance"] == 0
        assert checked["thresholds_angstrom"]["min_vacuum_thickness"] == 10
        assert direct["thresholds_angstrom"]["min_vacuum_thickness"] == 12


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("min_lateral_image_distance", -1),
        ("min_adsorbate_slab_distance", -0.1),
        ("min_vacuum_thickness", float("nan")),
        ("min_adsorbate_height", float("-inf")),
    ],
)
def test_invalid_geometric_threshold_cannot_suppress_a_check(tmp_path, key, value):
    args = _faces(tmp_path)
    result = import_structure_server().structure_adsorption_preflight(
        dict(
            structure_path=args["film_path"],
            adsorbate_indices=[1],
            slab_indices=[0],
            **{key: value},
        )
    )
    assert result["status"] == "invalid" and f"invalid_{key}" in result["problems"]


def test_none_thresholds_forwarded_by_vasp_audit_keep_geometry_defaults(tmp_path):
    args = _faces(tmp_path)
    thresholds = dict(
        min_adsorbate_height=0.8,
        min_adsorbate_slab_distance=0.8,
        min_lateral_image_distance=6.0,
        min_vacuum_thickness=12.0,
    )
    result = import_structure_server().structure_adsorption_preflight(
        dict(
            structure_path=args["film_path"],
            adsorbate_indices=[1],
            slab_indices=[0],
            **dict.fromkeys(thresholds),
        )
    )
    assert result["thresholds_angstrom"] == thresholds


def test_mixed_batch_keeps_invalid_entries_and_valid_counts(tmp_path):
    args = _faces(tmp_path)
    structure = import_structure_server()
    result = structure.structure_adsorption_batch_preflight(
        dict(
            structure_paths=[args["film_path"], str(tmp_path / "absent")],
            adsorbate_indices=[1],
            slab_indices=[0],
        )
    )
    assert result["status"] == "invalid" and len(result["results"]) == 2
    assert result["consistency_summary"]["atom_counts"] == [2]
    assert not result["consistency_summary"]["consistent_atom_count"]


def test_local_snapshot_needs_no_remote_and_does_not_follow_links(tmp_path, monkeypatch):
    monkeypatch.delenv("CHEM_REMOTE_SSH_TARGET", raising=False)
    folder = tmp_path / "snapshot"
    folder.mkdir()
    _faces(folder)
    other = tmp_path / "other"
    other.mkdir()
    (other / "POSCAR.sub").symlink_to(folder / "POSCAR.sub")
    with _router(tmp_path) as run:
        args = _example("structure_remote_adsorption_batch_preflight", "local_snapshot", tmp_path)
        result = run(
            "structure_remote_adsorption_batch_preflight",
            dict(args, workdirs=[str(folder), str(other)]),
        )
        assert result["status"] == "invalid"
        valid, missing = result["results"]
        assert valid["atom_count"] == 2 and valid["execution"]["status"] == "fixture"
        assert "structure_file_missing" in missing["problems"]


@pytest.mark.parametrize("name", ["../POSCAR", "/example/POSCAR", "folder/POSCAR"])
def test_invalid_snapshot_basename_never_falls_back(tmp_path, name):
    with pytest.raises(ValueError, match="invalid_structure_filename"):
        import_structure_server().structure_remote_adsorption_batch_preflight(
            dict(
                workdirs=[str(tmp_path)],
                structure_filename=name,
                remote_fixture_mode="local_snapshot",
                target="fixture",
            )
        )


@pytest.mark.skipif(
    not (importlib.util.find_spec("packmol") or shutil.which("packmol")), reason="Packmol missing"
)
def test_packmol_consumes_inline_input_and_returns_two_intact_molecules(tmp_path):
    (tmp_path / "CO.xyz").write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n")
    with _router(tmp_path) as run:
        result = run(
            "structure_run_packmol", _example("structure_run_packmol", "pack_co", tmp_path)
        )
    assert result["status"] == "completed", result.get("failure_class")
    atoms = read(tmp_path / "packed.xyz")
    assert atoms.get_chemical_symbols() == ["C", "O"] * 2
    assert atoms.get_distances(0, [1])[0] == pytest.approx(1.14, abs=0.001)
    assert atoms.get_all_distances()[:2, 2:].min() >= 1.99


@pytest.mark.parametrize("state", ["old", "missing", "empty"])
def test_packmol_zero_exit_needs_new_nonempty_output(tmp_path, state):
    output = tmp_path / "packed.xyz"
    args = _example("structure_run_packmol", "pack_co", tmp_path)
    run = import_structure_server().implementation_structure_run_packmol

    def executor(**kwargs):
        if state == "old":
            pytest.fail("should not start with occupied destination")
        if state == "empty":
            output.touch()
        return {"status": "completed", "exit_code": 0}

    if state == "old":
        output.write_text("preserve")
        with pytest.raises(FileExistsError):
            run(args, process_executor=executor)
        assert output.read_text() == "preserve"
    else:
        result = run(args, process_executor=executor)
        assert result["status"] == "failed" and result["exit_code"] == 0
        assert result["failure_class"] == "packmol_expected_output_missing_or_empty"


def test_snapshot_keeps_policy_derived_adsorbate_and_support(tmp_path):
    poscar = tmp_path / "POSCAR"
    poscar.write_text(
        "Cu CO\n1\n8 0 0\n0 8 0\n2 0 20\nCu C O\n1 1 1\nSelective dynamics\nCartesian\n4 4 5 F F F\n4 4 6.8 T T T\n4 4 7.94 T T T\n"
    )
    policy = {
        "groups": [
            dict(name="Cu", role="support", indices=[0], constraint="fixed"),
            dict(name="CO", role="adsorbate", indices=[1, 2], constraint="mobile"),
        ]
    }
    args = dict(
        workdirs=[str(tmp_path)],
        remote_fixture_mode="local_snapshot",
        model_type="adsorption",
        selective_dynamics_policy=policy,
        adsorbate_bond_pairs=[[1, 2]],
    )
    with _router(tmp_path) as run:
        result = run("structure_remote_adsorption_batch_preflight", args)
        [row] = result["results"]
        assert row["status"] == "ok", row.get("problems")
        assert row["adsorbate_indices"] == [1, 2] and row["slab_indices"] == [0]
        assert result["consistency_summary"]["adsorbate_index_sets"] == [[1, 2]]
        assert row["constraint_policy_audit"]["status"] == "PASS"


def test_failed_snapshot_cannot_adopt_partial_file(tmp_path, monkeypatch):
    server = import_structure_server()

    def interrupted(**kwargs):
        folder = kwargs["destination"]
        folder.mkdir()
        _faces(folder)
        return {"status": "failed", "failure_class": "interrupted"}

    monkeypatch.setattr(
        "servers.structure_adsorption_checks.snapshot_structure_remote_workdir", interrupted
    )
    result = server.structure_remote_adsorption_batch_preflight(
        dict(
            workdirs=[str(tmp_path)],
            remote_fixture_mode="local_snapshot",
            model_type="parent",
            structure_filename="POSCAR.sub",
        )
    )
    assert result["status"] == "invalid"
    assert result["results"][0]["problems"] == ["structure_snapshot_failed"]


@pytest.mark.parametrize(
    "changes",
    [
        {"vacancy_indices": [0, 0]},
        {"vacancy_indices": []},
        {"vacancy_indices": [0, 1]},
        {"interstitial_frac": [0.5]},
        {"interstitial_frac": [1, 2, float("nan")]},
        {"interstitial_symbol": "Qq"},
    ],
)
def test_invalid_defects_publish_neither_member_of_pair(tmp_path, changes):
    args = _faces(tmp_path)
    with pytest.raises(ValueError):
        import_structure_server().structure_build_vacancy_interstitial(
            dict(structure_path=args["film_path"], output_dir=str(tmp_path), **changes)
        )
    assert not (tmp_path / "POSCAR.vacancy").exists()
    assert not (tmp_path / "POSCAR.interstitial").exists()


def test_occupied_second_destination_is_checked_before_first_write(tmp_path):
    args = _faces(tmp_path)
    second = tmp_path / "POSCAR.interstitial"
    second.write_text("prior")
    with pytest.raises(FileExistsError):
        import_structure_server().structure_build_vacancy_interstitial(
            dict(structure_path=args["film_path"], output_dir=str(tmp_path))
        )
    assert not (tmp_path / "POSCAR.vacancy").exists() and second.read_text() == "prior"


def test_dopant_receipt_follows_exported_order_and_preserves_direct_flags(tmp_path):
    _faces(tmp_path)
    with _router(tmp_path) as run:
        args = _example("structure_build_dopant", "first_row", tmp_path)
        result = run("structure_build_dopant", args)
    atoms = read(args["output_path"], format="vasp")
    assert result["symbols"] == result["fingerprint"]["symbols"] == atoms.get_chemical_symbols()
    assert atoms.get_chemical_symbols() == ["Cu", "Ni"]
    assert atoms.constraints[0].mask.tolist() == [False, True, True]
    assert atoms.constraints[0].get_indices().tolist() == [1]
    assert atoms.constraints[1].get_indices().tolist() == [0]


def test_defect_exports_identify_reordered_and_new_rows(tmp_path):
    atoms = tmp_path / "POSCAR"
    atoms.write_text("Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n3\nDirect\n0 0 0\n0.5 0.5 0\n0.5 0 0.5\n")
    structure = import_structure_server()
    for defect, opts, expected in [
        ("substitution", {"site_index": 1, "dopant_symbol": "Ag"}, [0, 2, 1]),
        ("interstitial", {}, [0, 1, 2, None]),
        ("vacancy", {}, [1, 2]),
    ]:
        destination = tmp_path / ("POSCAR." + defect)
        result = structure.structure_build_defect(
            dict(
                structure_path=str(atoms), output_path=str(destination), defect_type=defect, **opts
            )
        )
        assert result["output_to_parent_indices"] == expected
        exported = read(destination, format="vasp")
        for index, source in enumerate(expected):
            if source is None:
                assert exported[index].symbol == "H" and exported[index].position == pytest.approx(
                    [2, 2, 2]
                )
            else:
                assert exported[index].position == pytest.approx(
                    read(atoms, format="vasp")[source].position
                )
