"""Geometric site checks count periodic top-layer neighbours independently."""

import numpy as np
import pytest
from _mcp_test_helpers import import_structure_server
from ase.build import fcc100, fcc111
from ase.io import read, write
from ase.neighborlist import neighbor_list
from test_modeling_offline_handoffs import _example, _router


@pytest.mark.parametrize("facet,coordination", [(fcc111, 3), (fcc100, 4)])
@pytest.mark.parametrize("repeat,tilt", [(1, False), (4, False), (3, True)])
def test_local_bridge_and_hollow_keep_nearest_shell_on_reordered_cells(
    tmp_path, facet, coordination, repeat, tilt
):
    slab = facet("Cu", size=(repeat, repeat, 3), a=3.6, vacuum=8)
    slab = slab[np.random.default_rng(4).permutation(len(slab))]
    if tilt:
        slab.rotate(73, "y", rotate_cell=True)
        slab.cell[1] += 3 * slab.cell[0]
    write(tmp_path / "POSCAR.slab", slab, format="vasp")
    (tmp_path / "CO.xyz").write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n")
    args = _example("structure_build_adsorption_sites", "auto_sites", tmp_path)
    if tilt:
        n = np.cross(slab.cell[0], slab.cell[1])
        vector = n / np.linalg.norm(n) * 1.14
        (tmp_path / "CO.xyz").write_text("2\nCO\nC 0 0 0\nO " + " ".join(map(str, vector)) + "\n")
    if repeat == 4 and facet is fcc111:
        with _router(tmp_path) as run:
            response = run("structure_build_adsorption_sites", args)
    else:
        response = import_structure_server().structure_build_adsorption_sites(args)
    assert response["status"] == "ok"
    for c, count in zip(response["candidates"], [1, 2, coordination], strict=True):
        a = read(c["path"], format="vasp")
        idx = len(slab)
        # Count neighbour images, including a one-atom primitive surface cell.
        i, j, d = neighbor_list("ijd", a, 3.6)
        shell = d[(i == idx) & (j < idx)]
        assert np.isclose(shell, shell.min(), atol=1e-7).sum() == count, c["site_type"]
        assert c["automatic_placement"]["site_identity_requires_review"]
    assert c["automatic_placement"]["version"] == "chem.structure.automatic_placement.v3"


def test_horizontal_automatic_top_retains_full_sheared_c_image_shift(tmp_path):
    slab = tmp_path / "POSCAR.slab"
    slab.write_text("Cu\n1\n10 0 0\n0 10 0\n3 0 20\nCu\n2\nCartesian\n1 2 18\n3 2 0.1\n")
    (tmp_path / "CO.xyz").write_text("2\nCO\nC 0 0 0\nO 0 0 1.14\n")
    args = _example("structure_build_adsorption_sites", "auto_sites", tmp_path)
    response = import_structure_server().structure_build_adsorption_sites(
        {**args, "site_types": ["top"]}
    )
    candidate = response["candidates"][0]
    atoms = read(candidate["path"], format="vasp")
    assert atoms.positions[2] == pytest.approx([6, 2, 21.9])
    assert atoms.get_distance(1, 2, mic=True) == pytest.approx(1.8)
    assert (
        candidate["builder_receipt"]["operation_parameters"]["automatic_placement"]
        == candidate["automatic_placement"]
    )


def test_cu111_oh_grouping_uses_checked_original_not_centered_preview(tmp_path):
    from copy import deepcopy
    from hashlib import sha256

    from ase.build import add_adsorbate

    server = import_structure_server()
    from servers.structure_adsorption_checks import _batch_equivalence

    slab = fcc111("Cu", size=(3, 3, 3), a=3.61, vacuum=10)
    add_adsorbate(slab, "O", 1.9, "ontop")
    add_adsorbate(slab, "H", 2.87, "ontop")
    paths = []
    for label in ("top", "wrapped", "flipped", "shifted"):
        pose = slab.copy()
        if label == "wrapped":
            pose.positions[-1] += pose.cell[0]
        elif label == "flipped":
            pose.positions[-2:] = pose.positions[[-1, -2]]
        elif label == "shifted":
            pose.positions[-2:, 0] += 0.4
        path = tmp_path / f"POSCAR.{label}"
        write(path, pose, format="vasp", direct=True)
        paths.append(str(path))
    source = tmp_path / "POSCAR.wrapped"
    raw = source.read_bytes()
    policy = _example("structure_adsorption_batch_preflight", "oh_endpoints", tmp_path)["adsorption"]
    policy["symprec_A"] = 1e-5
    result = server.structure_adsorption_batch_preflight(dict(
        structure_paths=paths, adsorption=policy, adsorbate_indices=[27, 28],
        slab_indices=list(range(27)), adsorbate_bond_pairs=[[27, 28]],
    ))
    assert result["equivalence"]["groups"] == [[0, 1], [2], [3]]
    row = result["results"][1]
    preview = row["adsorption_centering"]["files"]["POSCAR"]
    assert preview["source_sha256"] == sha256(raw).hexdigest() != preview["sha256"]
    assert row["source_poscar_sha256"] == preview["sha256"]
    assert source.read_bytes() == raw
    tampered = deepcopy(row)
    tampered["adsorption_centering"]["files"]["POSCAR"]["content"] += "\n"
    assert _batch_equivalence([tampered], policy)["skipped"] == [
        {"index": 0, "reason": "adsorption_preview_changed_since_preflight"}
    ]
    source.write_bytes(raw + b"\n")
    assert _batch_equivalence([row], policy)["skipped"] == [
        {"index": 0, "reason": "adsorption_geometry_changed_since_preflight"}
    ]


def test_reviewed_periodic_copy_is_global_exclusive_and_source_bound(tmp_path):
    from hashlib import sha256

    source = tmp_path / "POSCAR"
    source.write_text(
        "split\n1\n10 0 0\n0 10 0\n0 0 20\nPt O\n2 2\nSelective dynamics\nDirect\n"
        ".1 .1 .3 F F F\n.3 .1 .4 T F T\n.98 .5 .6 T T T\n.02 .52 .6 T T T\n"
    )
    before = source.read_bytes()
    destination = tmp_path / "POSCAR.shifted"
    check = dict(adsorbate_indices=[2, 3], slab_indices=[0, 1], xy_centering_policy="off")
    name = "structure_convert_with_ase"
    with _router(tmp_path) as run:
        def inspect(path):
            return run("structure_adsorption_preflight", dict(check, structure_path=str(path)))

        original = inspect(source)
        review = original["periodic_representation"]["transform_review"]
        request = dict(
            input_path=str(source), output_path=str(destination), input_format="vasp", output_format="vasp",
            adsorption_periodic_review=dict(adsorbate_indices=[2, 3], transform_review=review),
        )
        out = run(name, request)
        assert out["status"] == "completed", out
        assert source.read_bytes() == before
        assert out["output_sha256"] == sha256(destination.read_bytes()).hexdigest()
        final = inspect(destination)
        assert final["periodic_representation"]["transform_review"]["source_geometry_sha256"] == review["preview_geometry_sha256"]
        assert final["selective_dynamics"]["frozen_direct_axes"] == {"0": [0, 1, 2], "1": [1]}
        assert read(destination, format="vasp").get_scaled_positions()[:, 0] == pytest.approx([.6, .8, .48, .52])
        assert run(name, request)["status"] != "completed"
        assert out["output_sha256"] == sha256(destination.read_bytes()).hexdigest()
        new = tmp_path / "POSCAR.new"
        source.write_bytes(before.replace(b".98", b".97"))
        run(name, dict(request, output_path=str(new)), reject="adsorption_periodic_review_mismatch")
        assert not new.exists()


def test_only_a_checked_whole_slab_copy_can_rebase_a_split_seed(tmp_path):
    server = import_structure_server()
    from servers.structure_adsorption_checks import _batch_equivalence

    def make(name, slab_x, oxygen_x, flags="F F F"):
        path = tmp_path / f"POSCAR.{name}"
        path.write_text(
            "split\n1\n10 0 0\n0 10 0\n0 0 20\nPt O\n2 2\nSelective dynamics\nDirect\n"
            f"{slab_x} .1 .3 {flags}\n{slab_x + .2} .1 .4 T F T\n"
            f"{oxygen_x} .5 .6 T T T\n{oxygen_x + .04} .52 .6 T T T\n"
        )
        return str(path)

    split = make("split", .1, .98)
    shifted = make("copy", .6, .48)
    moved = make("moved", .6, .49)
    mask = make("unfrozen", .6, .48, "T F F")
    policy = dict(symprec_A=1e-5, ranges={"O-O": [.5, 1.3], "O-Pt": [.5, 1.3], "Pt-Pt": [.5, 1.3]})
    result = server.structure_adsorption_batch_preflight(dict(
        structure_paths=[moved, shifted, mask, split], adsorption=policy, xy_centering_policy="off",
        slab_indices=[0, 1], adsorbate_indices=[2, 3], adsorbate_bond_pairs=[[2, 3]],
    ))
    groups = result["equivalence"]
    assert groups["groups"] == [[0], [1, 3], [2]]
    link, = groups["periodic_copies"]
    assert (link["source_index"], link["copy_index"]) == (3, 1)
    assert link["added_angstrom"] == pytest.approx([5, 0, 0])
    assert "adsorbate_xy_coordinates_cross_periodic_boundary" in result["results"][3]["review_reasons"]
    # The changed copy can no longer serve as evidence for a translation.
    from pathlib import Path
    Path(shifted).write_bytes(Path(moved).read_bytes())
    stale = _batch_equivalence(result["results"], policy)
    assert stale["groups"] == [[0], [2], [3]]
    assert stale["skipped"] == [{"index": 1, "reason": "adsorption_geometry_changed_since_preflight"}]
    assert "periodic_copies" not in stale
