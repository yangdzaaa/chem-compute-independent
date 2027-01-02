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

    def frame(dz, labelled=False):
        lines = ["353", f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:atom_id:I:1:'
                         'source_index:I:1:move_mask:L:3 pbc="T T F"']
        if labelled:
            lines[1] = lines[1].replace("move_mask:L:3", "move_mask:L:3:potcar_label:S:1")
        for i in ids:
            x, y, z = slab.positions[i]
            flags = "F F F" if i < 176 else ("F F T" if i == 352 else "T T T")
            lines.append(f"{slab[i].symbol} {x} {y} {z + (dz if i == 352 else 0)} {1001+i} {i} {flags}")
            if labelled:
                lines[-1] += " Cu_pv" if i < 176 else (" H" if i == 352 else " Cu")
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
        labelled = tmp_path / "tagged.extxyz"
        labelled.write_text(frame(0, True) + frame(0.13, True))
        tagged = tmp_path / "POSCAR.labelled"
        result = run(convert, dict(params, input_path=str(labelled), output_path=str(tagged), frame=1))
        assert result["constraint_round_trip"] == "verified"
        assert tagged.read_bytes() == (tmp_path / "POSCAR.split").read_bytes()
        mapped = result["atom_mapping"]
        assert mapped["output_source_indices"] == ids
        assert mapped["potcar_labels"] == ["Cu_pv", "H", "Cu"]
        assert mapped["output_potcar_labels"] == ["Cu_pv"] * 176 + ["H"] + ["Cu"] * 176
        assert mapped["requires_per_block_potential_assignment"]
        assert not mapped["element_only_potential_mapping_compatible"]

        # Only synthetic metadata; no file hash or element-only defaults supplied.
        labels = mapped["potcar_labels"]
        normal = header("Cu", "Cu")
        pot = tmp_path / "tagged.meta"
        pair = dict(poscar_path=str(tagged), potcar_path=str(pot), potcar_labels=labels)
        dest = tmp_path / "compiled"
        compiler = "vasp_input_bundle_compile"
        bundle = dict(pair, workdir=str(dest), task_family="relax", kpoints=[3, 3, 1],
                      periodic_boundary_flags=[True, True, False], write=True)
        pot.write_text(cu + h + normal)
        plan = run(compiler, dict(bundle, write=False))
        bundle["parameter_reasons"] = {
            tag: f"保持 {tag} 与合成基线相同, 仅测试按块分配势标签。"
            for tag in plan["missing_incar_parameter_reasons"]
        }
        for text, overrides, reason in (
            (normal + h + cu, {}, "potcar_labels_mismatch"),
            (cu + h + normal, {"potcar_labels": labels[:2]}, "potcar_label_count_mismatch"),
            (cu + h + normal, {"potential_mapping": {"Cu": "Cu", "H": "H"}},
             "potcar_labels_mapping_conflict"),
            (cu + h + "VRHFIN = Cu: s1\nEnd of Dataset\n", {}, "potcar_labels_unverified"),
            # Same flattened list of titles but the third belongs to the wrong block.
            (cu + h.replace("End of Dataset", "TITEL = PAW_PBE Cu 2005\nEnd of Dataset")
             + "VRHFIN = Cu: s1\nEnd of Dataset\n", {}, "potcar_labels_unverified"),
        ):
            pot.write_text(text)
            assert reason in run(verify, {**pair, **overrides})["problems"]
            blocked = run(compiler, {**bundle, **overrides})
            assert reason in blocked["blockers"] and blocked["files_written"] is False
            assert not dest.exists()
        deferred = {k: v for k, v in bundle.items() if k != "potcar_path"}
        assert "potcar_labels_unverified" in run(compiler, dict(deferred, defer_potcar=True))["blockers"]
        assert not dest.exists()
        pot.write_text(cu + h + normal)
        checked = run(verify, pair)
        assert checked["status"] == "ok"
        assert checked["expected_potcar_labels"] == labels
        blocks = checked["potcar_blocks"]
        assert [b["label"] for b in blocks] == labels
        assert [b["sha256"] for b in blocks] == [
            "sha256:" + sha256(s.strip().encode()).hexdigest() for s in (cu, h, normal)
        ]
        for write in (False, True):
            compiled = run(compiler, dict(bundle, write=write))
            assert compiled["status"] == ("compiled" if write else "preview")
            assert compiled["potcar_order"]["potcar_blocks"] == blocks
        assert (dest / "POSCAR").read_bytes() == tagged.read_bytes()
        assert (dest / "POTCAR").read_bytes() == pot.read_bytes()


def test_explicit_site_potential_labels_survive_or_block_before_publication(tmp_path):
    def frame(name, last="C_h"):
        return (
            f'3\nLattice="6 0 0 0 6 0 0 0 9" Properties=species:S:1:pos:R:3:{name}:S:1:atom_id:I:1\n'
            f"C 0 0 0 C 7\nO 1 0 0 O 5\nC 2 0 0 {last} 3\n"
        )

    with _router(tmp_path) as run:
        def convert(src, dest, **options):
            return run("structure_convert_with_ase", dict(
                input_path=str(src), output_path=str(dest),
                output_format="traj" if dest.suffix == ".traj" else "vasp", **options,
            ))

        for name in ("potcar_label", "potential_label", "potcar", "potential"):
            src = tmp_path / (name + ".extxyz")
            src.write_text(frame(name, "C") + frame(name))
            out = tmp_path / (name + ".vasp")
            mapping = convert(src, out, frame=1)["atom_mapping"]
            assert mapping["output_atom_ids"] == [7, 5, 3]
            assert mapping["potcar_labels"] == ["C", "O", "C_h"]
            assert out.read_text().splitlines()[5].split() == ["C", "O", "C"]
        same = convert(src, tmp_path / "same.vasp", frame=0)["atom_mapping"]
        assert same["output_atom_ids"] == [7, 3, 5]
        assert same["potcar_labels"] == ["C", "O"]
        assert same["output_potcar_labels"] == ["C", "C", "O"]
        assert same["element_only_potential_mapping_compatible"]
        via = tmp_path / "saved.traj"
        assert convert(src, via, frame=-1)["identity_round_trip"] == "verified"
        assert convert(via, tmp_path / "via.vasp")["atom_mapping"] == mapping
        rejected = tmp_path / "reject.vasp"
        blocked = convert(via, rejected, group_by_element=True)
        assert "element_grouping_would_merge_distinct_potentials" in blocked["blockers"]
        assert not rejected.exists()
        sample = frame("potcar_label")
        for text, reason in (
            (sample.replace("O 1 0 0 O", "C 1 0 0 C"), "distinct_potentials_in_one_poscar_block"),
            (sample.replace("C_h", "Cu"), "site_potential_element_mismatch"),
            (sample.replace(":atom_id", ":potential_label:S:1:atom_id")
             .replace("C 7", "C C 7").replace("O 5", "O O 5").replace("C_h 3", "C_h C 3"),
             "conflicting_site_potential_label_columns"),
        ):
            invalid = tmp_path / "invalid.extxyz"
            invalid.write_text(text)
            assert reason in convert(invalid, rejected)["blockers"]
            assert not rejected.exists()
        adjacent = tmp_path / "adjacent.extxyz"
        adjacent.write_text(frame("potential").replace("O 1 0 0 O 5\nC 2 0 0 C_h 3", "C 2 0 0 C_h 3\nO 1 0 0 O 5"))
        assert "distinct_potentials_in_one_poscar_block" in convert(
            adjacent, rejected, group_by_element=False
        )["blockers"]
        assert not rejected.exists()
        numeric = tmp_path / "numeric.extxyz"
        numeric.write_text(frame("potential", "-1.2").replace("potential:S", "potential:R")
                           .replace("C 7", "2.1 7").replace("O 5", "0.1 5"))
        plain = convert(numeric, tmp_path / "numeric.vasp")["atom_mapping"]
        assert plain["potcar_order"] == ["C", "O"] and "potcar_labels" not in plain


def test_candidate_export_cannot_drop_labels_or_attach_them_to_other_sites():
    import pytest
    from chem_compute_core.project_structure_candidates import geometry_from_source
    from chem_compute_core.project_structure_conversion import serialize_structure_candidate
    from chem_compute_core.project_structure_io import read_xyz_structure

    raw = (
        b'3\nLattice="6 0 0 0 6 0 0 0 9" Properties=species:S:1:pos:R:3:potcar:S:1\n'
        b"C 0 0 0 C\nO 1 0 0 O\nC 2 0 0 C_h\n"
    )
    source = read_xyz_structure("ml", "sites.extxyz", raw)
    geometry = geometry_from_source(source)
    result = serialize_structure_candidate(source, geometry, "vasp", require_ack=False)
    assert result["structure"]["metadata"]["atom_mapping"]["potcar_labels"] == ["C", "O", "C_h"]
    for properties in ({}, {"potcar": ["C_h", "O", "C"]}):
        with pytest.raises(ValueError, match="candidate_site_potential_mapping_changed"):
            serialize_structure_candidate(source, dict(geometry, site_properties=properties), "vasp", require_ack=False)
