"""A timestamp cannot establish that a POSCAR belongs to an input CIF."""

import os

import pytest
from _mcp_test_helpers import import_structure_server
from ase.build import bulk
from ase.io import read, write
from test_modeling_offline_handoffs import _example, _router


@pytest.mark.parametrize("condition", ["newer", "older", "link"])
def test_mutated_canonical_files_are_neither_trusted_nor_overwritten(tmp_path, condition):
    source = tmp_path / "bulk.cif"
    output = tmp_path / "bulk.canonical.vasp"
    write(source, bulk("Si", "diamond", a=5.43))
    other = tmp_path / "original"
    write(other, bulk("Cu", "fcc", a=3.6), format="vasp")
    original = other.read_bytes()
    if condition == "link":
        output.symlink_to(other)
    else:
        output.write_bytes(original)
    stamp = source.stat().st_mtime + (-10 if condition == "older" else 10)
    os.utime(output, (stamp, stamp))
    with pytest.raises(FileExistsError):
        import_structure_server().structure_prepare_canonical_package(
            dict(source_record={}, structure_path=str(source), task_family="bulk")
        )
    assert output.read_bytes() == other.read_bytes() == original


def test_cif_repeat_and_handoff_to_ase(tmp_path):
    source = tmp_path / "bulk.cif"
    write(source, bulk("Si", "diamond", a=5.43))
    with _router(tmp_path) as run:
        args = _example("structure_prepare_canonical_package", "single_cif", tmp_path)
        result = run("structure_prepare_canonical_package", args)
        canonical = result["structure_package"]["canonical_object"]
        same = run("structure_prepare_canonical_package", args)
        assert same["structure_package"]["canonical_object"] == canonical
        assert canonical["elements"] == ["Si"]
        converted = run(
            "structure_convert_with_ase",
            dict(
                input_path=canonical["canonical_structure_path"],
                input_format="vasp",
                output_path=str(tmp_path / "converted.traj"),
                output_format="traj",
            ),
        )
        assert converted["status"] == "completed"
        assert read(tmp_path / "converted.traj").get_volume() == pytest.approx(5.43**3 / 4)


def test_multi_block_cif_needs_an_explicit_structure(tmp_path):
    source = tmp_path / "bulk.cif"
    write(source, bulk("Si", "diamond", a=5.43))
    write(tmp_path / "other.cif", bulk("Cu", "fcc", a=3.6))
    source.write_text(
        source.read_text()
        + (tmp_path / "other.cif").read_text().replace("data_image0", "data_second")
    )
    with pytest.raises(ValueError, match="cif_multiple_structures"):
        import_structure_server().structure_prepare_canonical_package(
            dict(source_record={}, structure_path=str(source), task_family="bulk")
        )
    assert not (tmp_path / "bulk.canonical.vasp").exists()


def test_unbound_local_file_must_not_replace_a_different_source_hash(tmp_path):
    source = tmp_path / "bulk.cif"
    write(source, bulk("Si", "diamond", a=5.43))
    with pytest.raises(ValueError, match="source_artifact_snapshot_hash_mismatch"):
        import_structure_server().structure_prepare_canonical_package(
            dict(
                source_record={"raw_hash": "sha256:" + "a" * 64},
                structure_path=str(source),
                task_family="bulk",
            )
        )
    assert not (tmp_path / "bulk.canonical.vasp").exists()
