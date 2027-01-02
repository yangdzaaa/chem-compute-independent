"""Offline 353-site Cu(111)+H handoff. The PAW headers below contain no potential data."""

from hashlib import sha256

import numpy as np
from ase.build import add_adsorbate, fcc111
from ase.io import read
from test_modeling_offline_handoffs import _router


def test_split_and_grouped_surface_keep_particle_identity_and_potential_blocks(tmp_path):
    slab = fcc111("Cu", (11, 8, 4), a=3.615, vacuum=12, orthogonal=True)
    add_adsorbate(slab, "H", 1.6, "fcc")
    # Deliberately put H between the frozen and mobile metal layers.
    ids = [*range(176), 352, *range(176, 352)]
    lattice = " ".join(map(str, slab.cell.array.flatten()))

    def frame(dz):
        lines = ["353", f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:atom_id:I:1:'
                         'source_index:I:1:move_mask:L:3 pbc="T T F"']
        for i in ids:
            x, y, z = slab.positions[i]
            flags = "F F F" if i < 176 else ("F F T" if i == 352 else "T T T")
            lines.append(f"{slab[i].symbol} {x} {y} {z + (dz if i == 352 else 0)} {1001+i} {i} {flags}")
        return "\n".join(lines) + "\n"

    source = tmp_path / "initial.extxyz"
    raw = frame(0) + frame(0.13)
    source.write_text(raw)
    convert = "structure_convert_with_ase"
    params = dict(input_path=str(source), input_format="extxyz", output_format="vasp")

    def header(element, label):
        return f"TITEL = PAW_PBE {label} 2005\nVRHFIN = {element}: s1\nEnd of Dataset\n"

    cu, h = header("Cu", "Cu_pv"), header("H", "H")
    with _router(tmp_path) as run:
        output = tmp_path / "POSCAR"
        no_frame = run(convert, dict(params, output_path=str(output)))
        assert "select a single XYZ frame with frame" in no_frame["blockers"]
        assert not output.exists()
        for grouped in (False, True):
            output = tmp_path / ("POSCAR.grouped" if grouped else "POSCAR.split")
            request = dict(params, frame=1, group_by_element=grouped, output_path=str(output))
            result = run(convert, request)
            assert result["constraint_round_trip"] == "verified" and result["frame_index"] == 1
            mapping = result["atom_mapping"]
            original = sorted(ids) if grouped else ids
            order = [ids.index(i) for i in original]
            assert mapping["output_to_source"] == order
            assert mapping["source_to_output"] == np.argsort(order).tolist()
            assert mapping["output_source_indices"] == original
            assert mapping["output_atom_ids"] == [1001+i for i in original]
            assert mapping["potcar_order"] == (["Cu", "H"] if grouped else ["Cu", "H", "Cu"])
            assert mapping["counts"] == ([352, 1] if grouped else [176, 1, 176])
            assert mapping["source_pbc"] == [True, True, False]
            written = read(output, format="vasp")
            expected = slab[original]
            expected.positions[original.index(352), 2] += 0.13
            assert len(written) == 353
            assert written.get_chemical_symbols() == expected.get_chemical_symbols()
            np.testing.assert_allclose(written.positions, expected.positions, atol=1e-8)
            np.testing.assert_allclose(written.cell, expected.cell)
            flags = [row.split()[-3:] for row in output.read_text().splitlines()[-353:]]
            assert flags == [list("FFF" if i < 176 else "FFT" if i == 352 else "TTT") for i in original]
            assert "local_output_exists" in run(convert, dict(request, frame=0))["blockers"]
            assert sha256(output.read_bytes()).hexdigest() == result["output_sha256"]
            pot = tmp_path / ("grouped.meta" if grouped else "split.meta")
            pair = dict(poscar_path=str(output), potcar_path=str(pot))
            verify = "vasp_potcar_verify_order"
            declared = dict(pair, potential_mapping={"Cu": "Cu_pv", "H": "H"}, require_complete=True)
            pot.write_text(cu + h if grouped else cu + h + cu)
            assert run(verify, declared)["status"] == "ok"
            if grouped:
                pot.write_text(cu + h + cu)
                assert "potcar_entry_count_mismatch" in run(verify, declared)["problems"]
                continue
            pot.write_text(cu + h + header("Cu", "Ni"))
            conflict = run(verify, pair)
            assert conflict["problems"] == ["potcar_title_element_conflict"]
            assert conflict["conflicting_blocks_1based"] == [3]
            preview = run("vasp_input_bundle_compile", dict(
                pair, workdir=str(tmp_path / "preview"), task_family="relax",
                periodic_boundary_flags=[True, True, False], kpoints=[3, 3, 1], write=False,
            ))
            assert preview["status"] == "BLOCK" and preview["files_written"] is False
            assert "potcar_title_element_conflict" in preview["blockers"]
            old = tmp_path / "legacy"
            old.mkdir()
            (old / "POSCAR").write_bytes(output.read_bytes())
            (old / "POTCAR").write_bytes(pot.read_bytes())
            (old / "INCAR").write_text("ENCUT=400\n")
            (old / "KPOINTS").write_text("Gamma\n0\nGamma\n3 3 1\n0 0 0\n")
            checked = run("vasp_validate_input_set", dict(workdir=str(old)))
            assert "potcar_title_element_conflict" in checked["problems"]
            assert checked["input_settings"]["potcar"]["conflicting_blocks_1based"] == [3]
            pot.write_text(cu + h + "VRHFIN = Cu: s1\nEnd of Dataset\n")
            assert run(verify, declared)["problems"] == ["potential_mapping_unverified"]
            pot.write_text(cu + h + header("Cu", "Unknown"))
            assert "potcar_title_element_conflict" not in run(verify, pair)["problems"]
        assert source.read_text() == raw
