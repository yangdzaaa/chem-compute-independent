"""Declared total charge, native parent and independent site columns across formats."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.io import write
from chem_compute_core.project_structure_conversion import (
    geometry_from_source,
    serialize_structure_candidate,
)
from chem_compute_core.project_structure_io import (
    declared_state,
    read_xyz_record,
    read_xyz_structure,
    write_xyz_structure,
)
from test_modeling_offline_handoffs import _example, _router

PROP = "Properties=species:S:1:pos:R:3"
CONVERT = "structure_convert_with_ase"
CHECK = "structure_check_connectivity"
DIGEST = "a" * 64
NATIVE = f"native_ensemble_sha256=sha256:{DIGEST} native_frame_index=5"


def h2(header):
    return f"2\n{header}\nH 0 0 0\nH 0 0 .74\n".encode()


@pytest.mark.parametrize(
    "header, reason",
    [
        ("charge=0 total_charge=1 multiplicity=1", "conflicting_declared_charge"),
        ("charge=0 net_charge=-1", "conflicting_declared_charge"),
        ("net_charge=2 total_charge=-2", "conflicting_declared_charge"),
        ("total_charge=0 Total_Charge=0", "duplicate_extxyz_key"),
        ("net_charge=1e-999", "invalid_declared_charge"),
        ("total_charge=1 multiplicity=1", "invalid_electronic_state"),
        ("spin=2 native_ensemble_sha256=bad", "invalid_native_frame_identity"),
        (f"native_ensemble_sha256=sha256:{DIGEST}", "invalid_native_frame_identity"),
        ("native_frame_index=0", "invalid_native_frame_identity"),
        (NATIVE.replace("index=5", "index=-1"), "invalid_native_frame_identity"),
        (NATIVE + " spin=1.00000000000000001", "invalid_declared_multiplicity"),
        (NATIVE + " spin=2 multiplicity=1", "conflicting_native_multiplicity"),
    ],
)
def test_state_errors_stay_in_selected_frame(header, reason):
    raw = h2(header) + b"\n" + h2('Net_Charge="+1" TOTAL_CHARGE=1.0 Spin_Multiplicity=2')
    with pytest.raises(ValueError, match=reason):
        read_xyz_record(raw, 0)
    atoms, info = read_xyz_record(raw, -1)
    assert declared_state(atoms) == {"charge": 1, "multiplicity": 2}
    assert info["charge"]["value"] == 1 and info["frame_count"] == 2


@pytest.mark.parametrize("header", [
    "charge=0 total_charge=1 multiplicity=1", "charge=0 net_charge=-1",
    "net_charge=2 total_charge=-2", "Net_Charge=0 net_charge=0", "total_charge=1e-999",
])
def test_state_comparison_rejects_the_same_conflicting_xyz_headers(header):
    from servers.gaussian_state_tools import _geometry

    with pytest.raises(ValueError, match="charge"):
        _geometry(h2(header))


@pytest.mark.parametrize("header", [
    "net_charge=-1 multiplicity=2", "Total_Charge=-1 net_charge=-1 charge=-1 spin_multiplicity=2",
    'net_charge="-1.0" multiplicity=2 title="charge=0"',
])
def test_state_comparison_reuses_declared_frame_charge(header):
    from servers.gaussian_state_tools import _geometry

    _, _, evidence = _geometry(h2(header))
    assert evidence["charge"] == -1 and evidence["multiplicity"] == 2
    assert "charge" not in _geometry(h2('title="charge=0" partial_charge=1'))[2]


def test_only_explicit_state_is_inherited():
    plain, info = read_xyz_record(h2('spin=2 partial_charge=1 title="charge=0 net_charge=2"'), None)
    assert not declared_state(plain)
    assert "charge" not in info and "spin_multiplicity" not in info
    assert declared_state(read_xyz_record(h2("net_charge=0 spin=2 multiplicity=1"), None)[0]) == {
        "charge": 0,
        "multiplicity": 1,
    }
    native, _ = read_xyz_record(h2(NATIVE + " spin=2 total_charge=1"), None)
    assert declared_state(native) == {"charge": 1, "multiplicity": 2}
    assert native.info["native_frame_index"] == 5
    lattice = 'Lattice="5 0 0 0 5 0 0 0 6" pbc="T T F"'
    slab, info = read_xyz_record(h2(lattice + " total_charge=0 multiplicity=2"), None)
    assert slab.pbc.tolist() == [True, True, False]
    assert info["charge"]["value"] == 0
    with pytest.raises(ValueError, match="conflicting_declared_charge"):
        read_xyz_record(h2(lattice + " net_charge=1 charge=0"), None)


def test_local_charge_columns_cannot_override_total_or_each_other():
    raw = f"2\n{PROP}:charge:R:1\nH 0 0 0 .23\nH 0 0 .74 -.25\n"
    atoms, info = read_xyz_record(raw.encode(), None)
    assert "charge" not in info
    assert atoms.get_charges().tolist() == pytest.approx([0.23, -0.25])
    both = raw.replace(":charge:R:1", ":charge:R:1 total_charge=1")
    atoms, info = read_xyz_record(both.encode(), None)
    assert info["charge"]["value"] == 1
    assert atoms.get_charges().tolist() == pytest.approx([0.23, -0.25])
    duplicated = f"2\n{PROP}:charge:R:1:charges:R:1\nH 0 0 0 .2 .1\nH 0 0 .74 -.2 -.1\n"
    with pytest.raises(ValueError, match="invalid_extxyz_properties"):
        read_xyz_record(duplicated.encode(), None)


@pytest.mark.parametrize("fmt", ["xyz", "extxyz"])
def test_site_retaining_edit_and_candidate_preserve_charge(fmt):
    raw = h2(PROP + " net_charge=1 multiplicity=2")
    source = read_xyz_structure("ml", "h.extxyz", raw)
    geom = geometry_from_source(source)
    assert write_xyz_structure("ml", "h.extxyz", raw, geom) == raw
    geom["positions"][1][2] = 0.78
    edit = write_xyz_structure("ml", "h.extxyz", raw, geom)
    result = serialize_structure_candidate(source, geom, fmt)
    assert result["conversion_losses"] == []
    for content in (edit, result["content"]):
        atoms, _ = read_xyz_record(content, None)
        assert declared_state(atoms) == {"charge": 1, "multiplicity": 2}
        assert atoms.positions[1, 2] == pytest.approx(0.78)
    geom["symbols"][0] = "He"
    changed = serialize_structure_candidate(source, geom, fmt, require_ack=False)
    assert "stoichiometry_charge_spin" in changed["requires_regeneration"]
    assert "source_non_geometric_header_properties_removed" in changed["conversion_losses"]
    assert not declared_state(read_xyz_record(changed["content"], None)[0])


def test_raw_ase_state_is_typed_and_does_not_mutate_the_frame():
    for fields, expected in [
        (dict(Charge=0, Net_Charge=1), "conflicting_declared_charge"),
        (dict(total_charge=True), "invalid_declared_charge"),
        (dict(total_charge=0, Charge=False), "invalid_declared_charge"),
        (dict(net_charge=[0]), "invalid_declared_charge"),
        (
            dict(native_ensemble_sha256=DIGEST, native_frame_index=True),
            "invalid_native_frame_identity",
        ),
    ]:
        with pytest.raises(ValueError, match=expected):
            declared_state(Atoms("H2", info=fields))
    fields = dict(TOTAL_CHARGE=1, net_charge=1.0, Spin_Multiplicity=2, spin=0)
    atoms = Atoms("H2", info=fields)
    assert declared_state(atoms) == {"charge": 1, "multiplicity": 2}
    assert atoms.info == fields


def test_fixed_site_edits_and_reordered_candidate_do_not_rebind_ids():
    raw = (
        f"2\n{PROP}:atom_id:I:1:move_mask:L:3 net_charge=0\nH 0 0 0 11 T T T\nH 0 0 .74 22 T F T\n"
    ).encode()
    dto = read_xyz_structure("ml", "h.extxyz", raw)
    changed = geometry_from_source(dto)
    changed["site_ids"].reverse()
    with pytest.raises(ValueError, match="site_mapping_change"):
        write_xyz_structure("ml", "h.extxyz", raw, changed)
    geom = geometry_from_source(dto)
    geom["site_properties"]["atom_id"].reverse()
    with pytest.raises(ValueError, match="xyz_site_properties_changed"):
        write_xyz_structure("ml", "h.extxyz", raw, geom)
    geom["site_properties"]["atom_id"].reverse()
    geom["positions"][0][0] = 0.03
    edit = write_xyz_structure("ml", "h.extxyz", raw, geom)
    after, meta = read_xyz_record(edit, None)
    assert meta["charge"]["value"] == 0
    assert after.arrays["atom_id"].tolist() == [11, 22]
    assert after.positions[0, 0] == pytest.approx(0.03)
    for key in ("site_ids", "positions", "symbols"):
        geom[key].reverse()
    with pytest.raises(ValueError, match="candidate_particle_mapping_changed"):
        serialize_structure_candidate(dto, geom, "extxyz")
    geom["site_properties"]["atom_id"].reverse()
    out = serialize_structure_candidate(dto, geom, "extxyz")
    after, meta = read_xyz_record(out["content"], None)
    assert meta["charge"]["value"] == 0
    assert after.arrays["atom_id"].tolist() == [22, 11]
    assert after.constraints[0].index.tolist() == [0]
    assert after.constraints[0].mask.tolist() == [False, True, False]


def test_native_spin_is_resolved_once_when_handing_off_to_molecule_inputs():
    from chem_compute_core.molecular_candidates import candidates

    headers = [
        "spin=0 net_charge=0",
        "spin=2 multiplicity=1",
        "net_charge=-1",
        "net_charge=0 charge=1",
        NATIVE + " spin=3",
        NATIVE + " spin=1",
    ]
    raw = "".join(f"3\n{h}\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n" for h in headers)
    rows = list(
        candidates(
            raw.encode(),
            dict(smiles="O", charge=0, multiplicity=1, rmsd_angstrom=0.1, skip_invalid_frames=True),
        )
    )
    assert rows[0]["multiplicity"] == 1 and rows[0]["charge"] == 0
    assert rows[1]["duplicate_of"] == rows[5]["duplicate_of"] == rows[0]["candidate_id"]
    assert rows[2]["reason"] == rows[4]["reason"] == "candidate_electronic_state_mismatch"
    assert rows[3]["reason"] == "conflicting_declared_charge"
    assert rows[5]["declared_native_frame"] == dict(ensemble_sha256=DIGEST, frame_index=5)


def test_mcp_typed_trajectory_supports_recovery_and_preserves_local_charges(tmp_path):
    from ase.io import read

    frame = (
        f"2\n{PROP}:partial_charge:R:1:charge:R:1:initial_charges:R:1:atom_id:I:1 "
        f"{NATIVE} total_charge=1 spin=2\nH 0 0 0 .31 .28 .17 7\nH 0 0 .74 .62 .56 .82 8\n"
    ).encode()
    path = tmp_path / "ions.extxyz"
    path.write_bytes(h2("charge=0 net_charge=1") + frame)
    traj = tmp_path / "selected.traj"
    out = tmp_path / "selected.extxyz"
    args = _example(CONVERT, "indexed_charge", tmp_path)
    with _router(tmp_path) as run:
        failure = run(CONVERT, dict(args, frame=0))
        assert failure["blockers"] == ["conflicting_declared_charge"] and not traj.exists()
        run(CHECK, dict(structure_path=str(path), frame=0), reject="conflicting_declared_charge")
        c = run(CONVERT, args)
        assert c["frame_index"] == 1 and c["source_declared_state"] == dict(
            charge=1, multiplicity=2
        )
        back = run(
            CONVERT, dict(input_path=str(traj), output_path=str(out), output_format="extxyz")
        )
        for report in (c, back):
            assert (
                report["native_frame_round_trip"] == report["local_charge_transfer"] == "verified"
            )
            assert report["local_charge_columns"] == [
                "charges",
                "initial_charges",
                "partial_charge",
            ]
        a, info = read_xyz_record(out.read_bytes(), None)
        assert info["declared_native_frame"] == dict(ensemble_sha256=DIGEST, frame_index=5)
        assert a.arrays["atom_id"].tolist() == [7, 8]
        assert a.arrays["partial_charge"].tolist() == pytest.approx([0.31, 0.62])
        assert a.get_charges().tolist() == pytest.approx([0.28, 0.56])
        assert a.get_initial_charges().tolist() == pytest.approx([0.17, 0.82])
        plain = tmp_path / "h2.xyz"
        single = run(
            CONVERT, dict(input_path=str(out), output_path=str(plain), output_format="xyz")
        )
        assert single["state_round_trip"] == single["native_frame_round_trip"] == "verified"
        assert single["local_charge_transfer"] == "source_only"
        assert single["source_particle_columns"]["atom_id"] == [7, 8]
        checked = run(CHECK, dict(structure_path=str(plain)))["identity_record"]
        assert checked["charge"]["value"] == 1 and checked["spin_multiplicity"]["value"] == 2
        dirty = read(traj)
        dirty.info["cc_particle_mapping"]["columns"]["partial_charge"][0] = 0
        changed = tmp_path / "changed.traj"
        write(changed, dirty)
        dest = tmp_path / "bad.extxyz"
        err = run(
            CONVERT, dict(input_path=str(changed), output_path=str(dest), output_format="extxyz")
        )
        assert err["blockers"] == ["trajectory_particle_mapping_changed"] and not dest.exists()


def test_alias_state_changes_block_append_and_recovery_keeps_unknown(tmp_path):
    from ase.io import read

    src, other, dest = [tmp_path / name for name in ("source.xyz", "other.traj", "out.extxyz")]
    src.write_bytes(h2("unknown") + h2("net_charge=0"))
    opts = dict(
        input_path=str(src),
        append_input_paths=[str(other)],
        output_path=str(dest),
        output_format="extxyz",
    )
    with _router(tmp_path) as run:
        for fields, reason in [
            (dict(total_charge=-1), "trajectory_declared_state_changed"),
            (dict(charge=0, total_charge=1), "conflicting_declared_charge"),
            (dict(total_charge=0, TOTAL_CHARGE=0), "duplicate_trajectory_key"),
            (dict(total_charge=0), ""),
        ]:
            write(other, Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], info=fields))
            r = run(CONVERT, opts)
            if reason:
                assert r["blockers"] == [reason] and not dest.exists()
            else:
                assert r["identity_round_trip"] == "verified"
                frames = read(dest, index=":")
                assert [declared_state(a) for a in frames] == [{}, {"charge": 0}, {"charge": 0}]


def test_bound_sd_carrier_never_imports_second_parent():
    from io import StringIO

    from chem_compute_core.project_structure_io import sd_atoms
    from test_structure_molecular_handoff import _oh

    stream = StringIO()
    write(stream, sd_atoms(_oh().encode(), None)[0], format="extxyz")

    def bound(header):
        text = stream.getvalue().splitlines()
        text[1] += " " + header
        return read_xyz_record(("\n".join(text) + "\n").encode(), None)[1]

    ok = bound("total_charge=0 net_charge=0 vendor_id=other")
    assert ok["sd_origin_check"] == "consistent" and ok["charge"]["value"] == 0
    with pytest.raises(ValueError, match="bound_sd_record_state_changed"):
        bound("net_charge=-1")
    with pytest.raises(ValueError, match="bound_sd_record_parent_redeclared"):
        bound(NATIVE + " spin=2")


def test_retained_charges_follow_site_permutation():
    raw = (
        f"3\n{PROP}:atom_id:I:1:partial_charge:R:1 net_charge=0\n"
        "O 0 0 0 5 -.74\nH 0 0 .97 7 .37\nH .94 0 -.25 1 .37\n"
    ).encode()
    source = read_xyz_structure("ml", "water.extxyz", raw)
    geometry = geometry_from_source(source)
    geometry["site_properties"].pop("partial_charge")
    with pytest.raises(ValueError, match="candidate_local_charge_mapping_changed"):
        serialize_structure_candidate(source, geometry, "extxyz")
    geometry = geometry_from_source(source)
    for key in ("positions", "symbols", "site_ids"):
        geometry[key].reverse()
    geometry["site_properties"]["atom_id"].reverse()
    with pytest.raises(ValueError, match="candidate_local_charge_mapping_changed"):
        serialize_structure_candidate(source, geometry, "extxyz")
    geometry["site_properties"]["partial_charge"].reverse()
    result = serialize_structure_candidate(source, geometry, "extxyz")["structure"]
    assert result["symbols"] == ["H", "H", "O"]
    assert result["metadata"]["site_properties"]["partial_charge"] == [0.37, 0.37, -0.74]


def test_mcp_generic_spin_is_an_annotation_and_append_cannot_erase_local_columns(tmp_path):
    source, other, plain, traj = [
        tmp_path / x for x in ("a.extxyz", "b.xyz", "plain.xyz", "spin.traj")
    ]
    other.write_bytes(h2(""))
    options = dict(input_path=str(source), output_path=str(plain), output_format="xyz")
    with _router(tmp_path) as run:
        for data in [
            b"2\nProperties=species:S:1:pos:R:3:partial_charge:R:1\nH 0 0 0 .1\nH 0 0 .74 -.1\n",
            h2("spin=0"),
        ]:
            source.write_bytes(data)
            fail = run(CONVERT, dict(options, append_input_paths=[str(other)]))
            assert fail["blockers"] == ["trajectory_identity_requires_extxyz_or_traj"]
            assert not plain.exists()
        source.write_bytes(h2("spin=nan"))
        assert run(CONVERT, options)["blockers"] == ["invalid_spin_annotation"]
        assert not plain.exists()
        source.write_bytes(h2("spin=0"))
        for target, kind, state in [(plain, "xyz", "source_only"), (traj, "traj", "verified")]:
            receipt = run(CONVERT, dict(options, output_path=str(target), output_format=kind))
            assert receipt["spin_annotation_transfer"] == state
            assert receipt["source_spin_annotation"] == 0
            assert not receipt.get("source_declared_state")


def test_integer_id_syntax_cannot_coerce_string_labels_or_merge_distinct_sites():
    def frame(schema, first="0_1", second="2"):
        return f"2\n{PROP}:{schema}\nH 0 0 0 {first}\nH 0 0 .74 {second}\n".encode()

    for field in ("id", "atom_id", "source_index", "cc_source_index"):
        with pytest.raises(ValueError, match="invalid_extxyz_properties"):
            read_xyz_record(frame(field + ":I:1"), None)
    with pytest.raises(ValueError, match="invalid_or_duplicate_id"):
        read_xyz_record(frame("id:I:1", "01", "1"), None)
    atoms, _ = read_xyz_record(frame("id:S:1", "0_1", "1"), None)
    assert atoms.arrays["id"].tolist() == ["0_1", "1"]
    atoms, _ = read_xyz_record(frame("id:I:1", "+01", "-2"), None)
    assert atoms.arrays["id"].tolist() == [1, -2]


def test_plain_native_parent_without_spin_keeps_site_identity_during_edit():
    raw = h2(NATIVE)
    geometry = geometry_from_source(read_xyz_structure("ml", "h.xyz", raw))
    geometry["positions"][1][2] = 0.76
    changed = write_xyz_structure("ml", "h.xyz", raw, geometry)
    assert changed.splitlines()[1] == raw.splitlines()[1]
    assert not declared_state(read_xyz_record(changed, None)[0])
    geometry["symbols"][1] = "He"
    with pytest.raises(ValueError, match="element_change_requires_explicit_input_mapping"):
        write_xyz_structure("ml", "h.xyz", raw, geometry)
    text = h2("ordinary comment")
    other = geometry_from_source(read_xyz_structure("ml", "h.xyz", text))
    other["symbols"][1] = "He"
    assert b"He" in write_xyz_structure("ml", "h.xyz", text, other)


def test_saved_workbench_record_also_validates_aliases_before_export():
    # Older versions persisted total_charge without applying it to the state.
    source = read_xyz_structure("ml", "h.xyz", h2("charge=1 multiplicity=2"))
    geometry = geometry_from_source(source)
    fields = source["metadata"]["info"]
    fields["total_charge"] = fields.pop("charge")
    result = serialize_structure_candidate(source, geometry, "xyz")
    assert result["conversion_losses"] == []
    assert declared_state(read_xyz_record(result["content"], None)[0]) == {
        "charge": 1,
        "multiplicity": 2,
    }
    fields["charge"] = 0
    with pytest.raises(ValueError, match="conflicting_declared_charge"):
        serialize_structure_candidate(source, geometry, "xyz", require_ack=False)


def test_mcp_trajectory_retains_custom_columns_without_reinterpreting_their_case(tmp_path):
    src, traj, out = [tmp_path / n for n in ("a.extxyz", "b.traj", "c.extxyz")]
    labels = {
        "CHARGE": [0.25, -0.25],
        "Partial_Charge": [0.33, -0.33],
        "Initial_Charges": [0.13, -0.13],
        "net_charge": [-0.1, 0.15],
        "total_charge": [-0.11, 0.21],
        "formal_charge": [1, 0],
    }
    columns = "".join(f":{key}:R:1" for key in labels)
    rows = [" ".join(map(str, values)) for values in zip(*labels.values(), strict=True)]
    src.write_text(
        f"2\n{PROP}{columns} net_charge=1 multiplicity=2\nH 0 0 0 {rows[0]}\nH 0 0 .74 {rows[1]}\n"
    )
    with _router(tmp_path) as run:
        for start, target in [(src, traj), (traj, out)]:
            report = run(CONVERT, dict(input_path=str(start), output_path=str(target)))
            assert report["local_charge_columns"] == sorted(labels)
            assert report["local_charge_transfer"] == "verified"
    a, _ = read_xyz_record(out.read_bytes(), None)
    assert declared_state(a) == {"charge": 1, "multiplicity": 2}
    assert a.calc is None and not a.has("initial_charges")
    for name, vector in labels.items():
        assert a.arrays[name].tolist() == pytest.approx(vector)


def test_frame_offsets_check_the_tail_without_parsing_other_frames():
    rows = [h2("charge=0"), h2("net_charge=1 multiplicity=2"), h2("charge=1 total_charge=-1")]
    raw = b"\n".join(rows * 100)
    for frame, expected in [(0, 0), (-300, 0), (-2, 298), (298, 298)]:
        atoms, info = read_xyz_record(raw, frame)
        assert (info["frame_index"], info["frame_count"]) == (expected, 300)
        assert atoms.info["charge"] == expected % 3
    for frame in (-301, 300, True, -(10**100)):
        with pytest.raises(ValueError, match="structure_frame_out_of_range"):
            read_xyz_record(raw, frame)
    with pytest.raises(ValueError, match="truncated XYZ frame"):
        read_xyz_record(raw + b"2\nother\nH 0 0 0\n", 0)
    with pytest.raises(ValueError, match="invalid XYZ atom count"):
        read_xyz_record(b"0_2\n" + raw[2:], -2)
