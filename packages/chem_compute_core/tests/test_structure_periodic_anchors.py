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
