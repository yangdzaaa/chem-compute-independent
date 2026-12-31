"""Select a CIF before symmetry expansion, never ASE's implicit last image."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from ase.io import read
from chem_compute_core.project_cif_io import CIF_ORDER_BLOCKER
from test_vasp_defect_handoff import call

_CELL = """data_duplicate
_cell_length_a 4.1
_cell_length_b 5.2
_cell_length_c 6.3
_cell_angle_alpha 91
_cell_angle_beta 105
_cell_angle_gamma 119
_symmetry_space_group_name_H-M 'P -1'
loop_
_symmetry_equiv_pos_as_xyz
'x,y,z'
'-x,-y,-z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
"""


def test_choose_duplicate_named_cif_without_skipping_invalid_sites(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PYTHON_MAIN", sys.executable)
    source = tmp_path / "all.cif"
    output = tmp_path / "POSCAR"
    source.write_text(
        "data_reference\n_chemical_name_common 'synthetic'\n"
        + _CELL + "Cu1 Cu .11 .24 .31 1\n"
        + "data_incomplete\n_atom_site_label O1\n"
        + _CELL + "Ni1 Ni .11 .24 .31 1\n"
        + _CELL + "Ag1 Ag .11 .24 .31 .6\n"
    )
    args = dict(input_path=str(source), output_path=str(output), miller_index=[0, 0, 1],
                layers=2, vacuum=6)
    tool = "structure_build_slab"
    choose = call(tool, **args)
    assert "multiple_structure_frames_require_explicit_frame_selection" in choose["blockers"]
    inventory = choose["cif_selection"]
    assert inventory["source_sha256"] == sha256(source.read_bytes()).hexdigest()
    assert [(i["frame_index"], i["block_index"], i["block_name"], i["has_structure"])
            for i in inventory["frames"]] == [
        (0, 1, "duplicate", True), (1, 2, "incomplete", False),
        (2, 3, "duplicate", True), (3, 4, "duplicate", True),
    ]
    args["expected_source_sha256"] = inventory["source_sha256"]
    assert "cif_selected_structure_invalid" in call(tool, **args, frame=1)["blockers"]
    assert CIF_ORDER_BLOCKER in call(tool, **args, frame=-1)["blockers"]
    assert not output.exists()
    result = call(tool, **args, frame=2)
    assert result["status"] == "completed"
    selection = result["cif_selection"]
    assert selection["frame_index"] == 2 and selection["expanded_atom_count"] == 2
    assert selection["asymmetric_row_by_expanded_atom_0based"] == [0, 0]
    assert selection["output_order"] == "expanded_cell_repeated_in_order"
    atoms = read(output, format="vasp")
    assert atoms.get_chemical_symbols() == ["Ni"] * 4
    assert atoms.cell.cellpar()[5] == pytest.approx(119)
    assert atoms.cell[2, 2] - np.ptp(atoms.positions[:, 2]) == pytest.approx(12)
    bulk = call("structure_batch_generate_candidates", structure_path=str(source),
                task_family="slab", output_dir=str(tmp_path / "batch"), frame=0,
                expected_source_sha256=inventory["source_sha256"])
    [candidate] = json.loads(Path(bulk["manifest_path"]).read_text())["candidates"]
    assert candidate["cif_selection"]["block_index"] == 1
    assert read(candidate["path"], format="vasp").get_chemical_symbols() == ["Cu"] * 6
    source.write_text(source.read_text().replace("Ni", "Pt"))
    args["output_path"] = str(tmp_path / "new.vasp")
    assert "cif_source_changed" in call(tool, **args, frame=2)["blockers"]
    assert not Path(args["output_path"]).exists()


def test_cif_symmetry_cannot_silently_remove_an_element(tmp_path, monkeypatch):
    from chem_compute_core.project_cif_io import CIF_SYMMETRY_CONFLICT

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PYTHON_MAIN", sys.executable)
    source = tmp_path / "conflict.cif"
    output = tmp_path / "POSCAR"
    args = dict(input_path=str(source), output_path=str(output))
    full = _CELL + "Cu1 Cu .11 .24 .31 1\nNi1 Ni .89 .76 .69 1\n"
    source.write_text(full)
    convert = dict(**args, input_format="cif", output_format="vasp")
    for result in (
        call("structure_build_slab", **args),
        call("structure_convert_with_ase", **convert),
    ):
        assert CIF_SYMMETRY_CONFLICT in result["blockers"]
        assert result["cif_selection"]["conflicting_rows_0based"] == [1]
        assert not output.exists() and source.read_text() == full

    mixture = _CELL + "Cu1 Cu .11 .24 .31 .65\nNi1 Ni .11 .24 .31 .35\n"
    source.write_text(mixture)
    blocked = call("structure_convert_with_ase", **convert)
    assert CIF_ORDER_BLOCKER in blocked["blockers"]
    assert blocked["cif_selection"]["nonunit_sites"] == [
        {"row_index": 0, "element": "Cu", "occupancy": "0.65"},
        {"row_index": 1, "element": "Ni", "occupancy": "0.35"},
    ]
    assert source.read_text() == mixture and not output.exists()
    # Redundant representations of the same Cu orbit are not two new atoms.
    source.write_text(full.replace("Ni1 Ni", "Cu2 Cu"))
    saved = call("structure_convert_with_ase", **convert)
    assert saved["geometry_round_trip"] == "verified"
    assert saved["cif_selection"]["mapping_scope"] == "symmetry_representatives_only"
    assert read(output, format="vasp").get_chemical_symbols() == ["Cu", "Cu"]
