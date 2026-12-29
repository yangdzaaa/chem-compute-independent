"""Use original frame bytes to validate declarations before reader coercion."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from chem_compute_core.project_structure_io import (
    read_xyz_record,
    read_xyz_structure,
    sd_atoms,
)
from test_modeling_offline_handoffs import _example, _router
from test_structure_direct_records import _sdf

CHECK = "structure_check_connectivity"
CONVERT = "structure_convert_with_ase"
PROP = "Properties=species:S:1:pos:R:3"


def _h2(header):
    return f"2\n{header}\nH 0 0 0\nH 0 0 .74\n".encode()


@pytest.mark.parametrize(
    "text,error",
    [
        ("charge=0 charge=2 multiplicity=1", "duplicate_extxyz_key:charge"),
        ("charge=0 Charge=0", "duplicate_extxyz_key:charge"),
        ("multiplicity=1 MULTIPLICITY=3", "duplicate_extxyz_key:multiplicity"),
        ("spin_multiplicity=1 multiplicity=3", "duplicate_extxyz_key:multiplicity"),
        ("pbc=F PBC=T", "duplicate_extxyz_key:pbc"),
        ("pbc=F periodic=T", "duplicate_extxyz_key:pbc"),
        ("coordinate_mode=fractional", "cartesian_xyz_required"),
        ("coordinates=direct", "cartesian_xyz_required"),
        ("coords=fractional", "cartesian_xyz_required"),
        ("coordinates=cart coord_type=direct", "duplicate_extxyz_key:coordinates"),
        ("Units=Bohr units=angstrom", "duplicate_extxyz_key:units"),
        ("units=Bohr", "unsupported_coordinate_unit"),
        ("length_unit=nm", "unsupported_coordinate_unit"),
        ("charge=0 multiplicity=2", "invalid_electronic_state"),
        ("charge=0 multiplicity=5", "invalid_electronic_state"),
        ("charge=3", "invalid_electronic_state"),
        ("charge=0.5", "invalid_declared_charge"),
        ("charge=0 multiplicity=0", "invalid_declared_multiplicity"),
        (PROP, "duplicate_extxyz_key:Properties"),
        ('charge="0 multiplicity=1', "invalid_extxyz_header"),
    ],
)
def test_conflict_is_local_to_the_selected_frame(text, error):
    raw = _h2(f"{PROP} {text}") + _h2("Charge=1 Multiplicity=2")
    with pytest.raises(ValueError, match=error):
        read_xyz_record(raw, 0)
    atoms, info = read_xyz_record(raw, -1)
    assert atoms.info["charge"] == 1 and info["spin_multiplicity"]["value"] == 2
    assert info["frame_index"] == 1 and info["frame_count"] == 2


@pytest.mark.parametrize(
    "comment",
    [
        "the charge and multiplicity of H2 are unknown",
        "H2's charge and multiplicity",
        'remark="charge=12 charge=4" title="quoted \\"multiplicity=5\\""',
        "note={charge=0 charge=2} other=[multiplicity=1 multiplicity=2]",
    ],
)
def test_comments_are_not_declarations(comment):
    _, info = read_xyz_record(_h2(comment), None)
    assert "charge" not in info and "spin_multiplicity" not in info


def test_case_and_quotes_preserve_known_state_but_periodic_parity_not_inferred():
    header = 'properties="species:S:1:pos:R:3" CHARGE = "0" Multiplicity = 1 units=Å'
    _, info = read_xyz_record(_h2(header), None)
    assert info["charge"]["value"] == 0
    assert info["spin_multiplicity"]["value"] == 1
    cell = 'lattice="5 0 0 0 0 0 0 0 0" PBC="T F F"'
    atoms, info = read_xyz_record(_h2(f"{cell} charge=0 multiplicity=2"), None)
    assert atoms.pbc.tolist() == [True, False, False]
    assert info["spin_multiplicity"]["value"] == 2
    _, info = read_xyz_record(_h2("multiplicity=2"), None)
    assert "charge" not in info
    _, info = read_xyz_record(_h2("charge=0, multiplicity='1' spin=2"), None)
    assert info["spin_multiplicity"]["value"] == 1
    with pytest.raises(ValueError, match="conflicting_native_multiplicity"):
        read_xyz_record(
            _h2("charge=0 spin=2 multiplicity=1 native_ensemble_sha256=sha256:abc"), None
        )
    with pytest.raises(ValueError, match="duplicate_extxyz_key:energy"):
        read_xyz_record(_h2(f"energy=1 energy=2 {PROP}"), None)


@pytest.mark.parametrize(
    "prop,first,second",
    [
        ("atom_id:I:1:Atom_ID:I:1", "0 2", "1 3"),
        ("atom_id:S:1", "a", "a"),
        ("source_index:I:1", "7", "7"),
        ("source_index:I:1", "-1", "9"),
        ("move_mask:L:3", "T F X", "F F T"),
        ("move_mask:I:1", "1", "9"),
        ("cc_source_index:R:1", "0.0", "1.0"),
    ],
)
def test_column_semantics_before_ase_coercion(prop, first, second):
    raw = f"2\n{PROP}:{prop}\nH 0 0 0 {first}\nH 0 0 .74 {second}\n".encode()
    with pytest.raises(ValueError):
        read_xyz_record(raw, None)
    with pytest.raises(ValueError):
        read_xyz_structure("ml", "h.extxyz", raw)


def test_duplicate_sd_state_and_implicit_h_counts():
    good = _sdf("N", Charge="0", Multiplicity="1")
    bad = _sdf("N", charge="0", Charge="1")
    with pytest.raises(ValueError, match="duplicate_sd_field:charge"):
        sd_atoms((bad + good).encode(), 0)
    _, info = sd_atoms((bad + good).encode(), 1)
    assert info["spin_multiplicity"]["value"] == 1
    with pytest.raises(ValueError, match="invalid_electronic_state"):
        sd_atoms(_sdf("N", multiplicity="2").encode(), None)


def test_vec_rows_cannot_hide_ids_or_axis_flags():
    raw = (
        b"1\nproperties=species:S:1:pos:R:3:ID:S:1:Move_Mask:L:3 Charge=0 Multiplicity=1\n"
        b"H 0 0 0 left t FALSE 1\nVEC1 3 2 1\n"
    )
    atoms, info = read_xyz_record(raw, None)
    assert info["charge"]["value"] == 0 and info["atom_properties"] == [{"id": "left"}]
    assert atoms.pbc.tolist() == [True, False, False]
    assert atoms.cell[0].tolist() == [3, 2, 1]
    assert atoms.constraints[0].mask.tolist() == [False, True, False]
    with pytest.raises(ValueError, match="invalid_xyz_vectors"):
        read_xyz_record(raw.replace(b"Charge", b"pbc=F Charge"), None)


def test_scan_and_qst_validate_before_publishing(tmp_path):
    scan = "structure_extract_scan_endpoint"
    qst = "structure_align_qst_endpoints"
    good = _h2('Charge="1" Multiplicity=2').replace(b".74", b".84")
    (tmp_path / "scan.xyz").write_bytes(_h2(f"{PROP} charge=0 charge=2 multiplicity=1") + good)
    product = tmp_path / "product.xyz"
    reactant = tmp_path / "reactant.xyz"
    args = _example(scan, "selected_state", tmp_path)
    align = _example(qst, "declared_endpoints", tmp_path)
    with _router(tmp_path) as run:
        run(scan, dict(args, frame_index=0), reject="duplicate_extxyz_key")
        assert not product.exists()
        info = run(CHECK, _example(CHECK, "state_frame", tmp_path))["identity_record"]
        assert info["frame_index"] == 1 and info["charge"]["value"] == 1
        result = run(scan, args)
        assert result["declared_state"] == {"charge": 1, "multiplicity": 2}
        assert product.read_bytes() == good
        reactant.write_bytes(_h2("charge=0 multiplicity=1"))
        run(qst, align, reject="qst_declared_state_mismatch")
        reactant.write_bytes(_h2("charge=1 multiplicity=2"))
        run(qst, dict(align, product_atom_mapping=[0, 0]), reject="mapping")
        assert not list((tmp_path / "aligned").glob("*.xyz"))
        result = run(qst, align)
        assert result["status"] == "ok" and len(result["outputs"]) == 2
        for output in result["outputs"]:
            assert output["output_refs"] == [output["output_path"]]
            written = Path(output["output_path"]).read_bytes()
            atoms, details = read_xyz_record(written, None)
            assert details["charge"]["value"] == 1 and details["spin_multiplicity"]["value"] == 2
        assert atoms.positions[0, 2] == pytest.approx(0.84)
        run(qst, align, reject="local_output_exists")


def test_sd_carrier_origin_and_geometry_are_checked_together(tmp_path):
    from test_structure_molecular_handoff import _oh

    original = _oh()
    (tmp_path / "ligand.sdf").write_text(original + _oh(2.0))
    carrier = tmp_path / "ligand.extxyz"
    restored = tmp_path / "restored.sdf"
    restore = _example(CONVERT, "graph_restore", tmp_path)
    with _router(tmp_path) as run:
        report = run(CONVERT, _example(CONVERT, "graph_carrier", tmp_path))
        assert report["sd_origin_check"] == "consistent"
        raw = carrier.read_text()
        for old, new, reason in [
            ("cc_sd_frame=0", "cc_sd_frame=1", "bound_sd_record_origin_changed"),
            ("cc_sd_count=2", "cc_sd_count=3", "bound_sd_record_origin_changed"),
            ("cc_source_index:I:1", "cc_source_index:R:1", "invalid_extxyz_properties"),
            (" pbc=", " Charge=1 pbc=", "bound_sd_record_state_changed"),
        ]:
            assert old in raw
            carrier.write_text(raw.replace(old, new))
            failure = run(CONVERT, restore)
            assert failure["status"] == "failed" and reason in failure["blockers"]
            assert not restored.exists()
        legacy = re.sub(r" cc_sd_binding=\S+", "", raw)
        assert read_xyz_record(legacy.encode(), None)[1]["sd_origin_check"] == "legacy_unverified"
        carrier.write_text(raw)
        receipt = run(CONVERT, restore)
        assert receipt["sd_origin_check"] == "consistent"
        assert receipt["output_sha256"] == report["sd_record_sha256"]
        assert restored.read_bytes() == original.encode()


def test_cartesian_masks_and_row_labels_survive_trajectory_and_sort(tmp_path):
    from ase.io import read, write

    raw = (
        '3\nLattice="5 0 0 0 5 0 0 0 6" '
        f"{PROP}:atom_id:I:1:id:S:1:source_index:I:1:move_mask:L:3 charge=1 multiplicity=1\n"
        "C 0 1 2 7 alpha 0 F F F\nO 0 1 3 1 beta 2 T F T\nC 0 1 4 5 gamma 1 T T T\n"
    )
    p = tmp_path / "a.extxyz"
    p.write_text(raw)
    other = tmp_path / "other.extxyz"
    traj = tmp_path / "snapshot.traj"
    poscar = tmp_path / "POSCAR"
    with _router(tmp_path) as run:
        args = dict(input_path=str(p), output_path=str(traj), output_format="traj")
        for text, reason in [
            (raw.replace("alpha 0", "alpha 2"), "trajectory_atoms_or_periodicity_changed"),
            (raw.replace("charge=1", "charge=0"), "trajectory_declared_state_changed"),
        ]:
            other.write_text(text)
            result = run(CONVERT, dict(args, append_input_paths=[str(other)]))
            assert reason in result["blockers"] and not traj.exists()
        result = run(CONVERT, args)
        assert result["identity_round_trip"] == result["constraint_round_trip"] == "verified"
        export = dict(
            input_path=str(traj),
            output_path=str(poscar),
            output_format="vasp",
            group_by_element=True,
        )
        result = run(CONVERT, export)
        assert result["constraint_round_trip"] == "verified"
        mapping = result["atom_mapping"]
        assert mapping["output_source_indices"] == [0, 1, 2]
        assert mapping["output_atom_ids"] == [7, 5, 1]
        assert mapping["output_ids"] == ["alpha", "gamma", "beta"]
        assert mapping["potcar_order"] == ["C", "O"]
        assert [line.split()[-3:] for line in poscar.read_text().splitlines()[-3:]] == [
            list("FFF"),
            list("TTT"),
            list("TFT"),
        ]
        stale = tmp_path / "stale.traj"
        write(stale, read(traj)[[2, 1, 0]])
        invalid = tmp_path / "bad.extxyz"
        result = run(
            CONVERT, dict(input_path=str(stale), output_path=str(invalid), output_format="extxyz")
        )
        assert result["blockers"] == ["trajectory_particle_mapping_changed"]
        assert not invalid.exists()
        back = tmp_path / "back.extxyz"
        result = run(
            CONVERT, dict(input_path=str(traj), output_path=str(back), output_format="extxyz")
        )
        assert result["identity_round_trip"] == "verified"
        atoms, metadata = read_xyz_record(back.read_bytes(), None)
        assert [s["parent_source_index"] for s in metadata["atom_properties"]] == [0, 2, 1]
        np.testing.assert_allclose(atoms.positions[:, 2], [2, 3, 4])


def test_workbench_validates_site_identity_before_poscar_export():
    from chem_compute_core.project_structure_candidates import geometry_from_source
    from chem_compute_core.project_structure_conversion import serialize_structure_candidate

    raw = (
        b'2\nLattice="5 0 0 0 5 0 0 0 6" Properties=species:S:1:pos:R:3:atom_id:I:1:source_index:I:1\n'
        b"H 0 0 0 7 4\nH 0 0 1 2 8\n"
    )
    source = read_xyz_structure("ml", "pair.extxyz", raw)
    g = geometry_from_source(source)
    g["site_properties"]["atom_id"] = [7, 7]
    with pytest.raises(ValueError, match="invalid_or_duplicate_atom_id"):
        serialize_structure_candidate(source, g, "vasp", require_ack=False)
    g["site_properties"]["atom_id"] = [2, 7]
    with pytest.raises(ValueError, match="candidate_particle_mapping_changed"):
        serialize_structure_candidate(source, g, "vasp", require_ack=False)
    for key in ("site_ids", "positions", "symbols"):
        g[key].reverse()
    g["site_properties"]["source_index"].reverse()
    result = serialize_structure_candidate(source, g, "vasp", require_ack=False)
    mapping = result["structure"]["metadata"]["atom_mapping"]
    assert mapping["output_atom_ids"] == [2, 7] and mapping["output_source_indices"] == [8, 4]


def test_bound_sd_cannot_be_stripped_by_workbench():
    from io import StringIO

    from ase.io import write
    from chem_compute_core.project_structure_candidates import geometry_from_source
    from chem_compute_core.project_structure_conversion import serialize_structure_candidate
    from test_structure_molecular_handoff import _oh

    carrier = StringIO()
    write(carrier, sd_atoms(_oh().encode(), None)[0], format="extxyz")
    source = read_xyz_structure("ml", "radical.extxyz", carrier.getvalue().encode())
    with pytest.raises(ValueError, match="bound_sd_record_requires_graph_aware_export"):
        serialize_structure_candidate(
            source, geometry_from_source(source), "xyz", require_ack=False
        )


def test_extended_scan_to_molecular_and_surface_endpoints(tmp_path):
    from test_structure_endpoint_mapping import _inputs

    args = _inputs(tmp_path)
    src = tmp_path / "frames.extxyz"
    frame = (
        f"2\n{PROP}:atom_id:I:1:id:S:1:source_index:I:1 Charge=0 MULTIPLICITY=2\n"
        "O 2 6 9 22 siteA 17\nH 2 6 10 77 siteB 23\n"
    ).encode()
    src.write_bytes(_h2("charge=0 multiplicity=2") + frame)
    selected = tmp_path / "radical.extxyz"
    plain = tmp_path / "radical.xyz"
    with _router(tmp_path) as run:
        scan = run(
            "structure_extract_scan_endpoint",
            dict(trajectory_path=str(src), frame_index=-1, output_path=str(selected)),
        )
        assert scan["resolved_frame_index"] == 1 and selected.read_bytes() == frame
        result = run(
            CONVERT, dict(input_path=str(selected), output_path=str(plain), output_format="xyz")
        )
        assert result["state_round_trip"] == "verified"
        assert result["source_particle_columns"]["source_index"] == [17, 23]
        info = run(CHECK, dict(structure_path=str(plain)))["identity_record"]
        assert info["spin_multiplicity"]["value"] == 2 and info["charge"]["value"] == 0
        built = run("structure_build_adsorption_sites", dict(args, adsorbate_path=str(selected)))
        [candidate] = built["candidates"]
        check = run(
            "structure_adsorption_preflight",
            dict(structure_path=candidate["path"], candidate_manifest_path=built["manifest_path"]),
        )
        mapped = check["mapped_adsorbate"]
        assert mapped["parent_source_indices"] == [17, 23]
        assert mapped["source_atom_ids"] == [22, 77] and mapped["source_ids"] == ["siteA", "siteB"]
        assert mapped["source_to_target"] == [3, 4]


def test_trajectory_with_unknown_state_never_inherits_another_frames_charge(tmp_path):
    a = tmp_path / "a.xyz"
    b = tmp_path / "b.xyz"
    a.write_bytes(_h2("unknown") + _h2("charge=0 multiplicity=1"))
    b.write_bytes(_h2("charge=1 multiplicity=2"))
    dest = tmp_path / "frames.extxyz"
    args = dict(
        input_path=str(a),
        append_input_paths=[str(b)],
        output_path=str(dest),
        output_format="extxyz",
    )
    with _router(tmp_path) as run:
        assert run(CONVERT, args)["blockers"] == ["trajectory_declared_state_changed"]
        assert not dest.exists()
        b.write_bytes(_h2("charge=0"))
        assert run(CONVERT, args)["identity_round_trip"] == "verified"
        assert "charge" not in read_xyz_record(dest.read_bytes(), 0)[1]
        assert read_xyz_record(dest.read_bytes(), 1)[1]["spin_multiplicity"]["value"] == 1
        assert "spin_multiplicity" not in read_xyz_record(dest.read_bytes(), 2)[1]


def test_native_trajectory_cannot_bypass_state_or_unit_checks(tmp_path):
    from ase import Atoms
    from ase.io import write

    src = tmp_path / "native.traj"
    dest = tmp_path / "molecule.xyz"
    args = dict(input_path=str(src), output_path=str(dest), output_format="xyz")
    with _router(tmp_path) as run:
        for fields, reason in [
            (dict(charge=0, Charge=2), "duplicate_trajectory_key"),
            (dict(Charge=0, spin_multiplicity=2), "invalid_electronic_state"),
            (dict(length_unit="nm"), "unsupported_coordinate_unit"),
            (dict(Charge=1, Multiplicity=2), None),
        ]:
            write(src, Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], info=fields))
            result = run(CONVERT, args)
            if reason:
                assert result["blockers"] == [reason] and not dest.exists()
            else:
                assert result["state_round_trip"] == "verified"
                assert read_xyz_record(dest.read_bytes(), None)[1]["charge"]["value"] == 1


def test_public_plain_reader_rejects_bad_state_and_respects_quoted_comment(tmp_path):
    from _mcp_test_helpers import import_structure_server

    path = tmp_path / "scan.xyz"
    plain = import_structure_server().read_xyz_frames
    first = _h2('note="Properties=example charge=1"')
    path.write_bytes(first + _h2("charge=0 charge=2 multiplicity=1"))
    with pytest.raises(ValueError, match="duplicate_extxyz_key"):
        plain(path)
    path.write_bytes(first + _h2("charge=0 multiplicity=1"))
    assert len(plain(path)) == 2
