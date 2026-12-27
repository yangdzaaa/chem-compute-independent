"""Resolve force components independently of ASE's fractional constraint implementation."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from chem_compute_ml.adsorption import describe, force_metrics


@pytest.mark.parametrize("angle", [0, 35, 121])
@pytest.mark.parametrize("mask", [(False, True, True), (True, False, False)])
def test_rotated_slab_force_balance_and_projected_virtual_work(angle, mask):
    slab = Atoms(
        "Cu2NO", cell=[[6, 0, 1], [2, 6, 0], [0, 0, 15]], pbc=[True, True, False],
        positions=[[0, 0, 0], [2, 0, 0], [0, 0, 2], [1.2, 0, 2]],
    )
    # Put the two adsorbate atoms on opposite sides of a cell boundary.
    slab.positions[3] += slab.cell[1]
    slab.set_constraint([FixAtoms(indices=[0]), FixScaled([2, 3], mask=mask)])
    slab.rotate(angle, [1, 2, 3], rotate_cell=True)
    free = slab.cell[~np.array(mask)]
    q, _ = np.linalg.qr(free.T)
    forces = np.array([[1., 2., 3.], [2., -3., 1.], [2., 5., -2.], [-2., -5., 2.]])
    expected = forces.copy()
    expected[0] = 0
    expected[2:] = (forces[2:] @ q) @ q.T
    policy = dict(adsorbate_indices=[2, 3], layers=[[0], [1]], fragments=[[2], [3]])
    report = force_metrics(slab, policy, forces)
    assert report["force_unit"] == "eV/A"
    np.testing.assert_allclose(report["raw"]["forces"], forces)
    np.testing.assert_allclose(report["active"]["forces"], expected, atol=1e-12)
    normal = np.cross(*slab.cell[:2])
    np.testing.assert_allclose(report["normal"], normal / np.linalg.norm(normal))
    for basis, values in (("raw", forces), ("active", expected)):
        pair = slab.positions[3] - slab.positions[2] - slab.cell[1]
        part = report[basis]
        np.testing.assert_allclose(part["net"], 0, atol=1e-12)
        np.testing.assert_allclose(part["torque_eV"], np.cross(pair, values[3]), atol=1e-12)
        for i, fragment in enumerate(report["fragments"]):
            np.testing.assert_allclose(fragment[basis]["net"], values[2 + i], atol=1e-12)
        assert part["reconstruction_max"] < 1e-12
    np.testing.assert_allclose((forces[2:] - expected[2:]) @ free.T, 0, atol=1e-12)
    assert describe(slab, policy)["free_dof"] == 3 + 2 * len(free)


@pytest.mark.parametrize("overlap", ["full", "partial", "parallel", "cartesian"])
def test_redundant_axis_constraints_do_not_remove_extra_adsorption_dof(overlap):
    slab = Atoms(
        "CuO", cell=[[5, 0, 0], [2, 6, 0], [0, 0, 14]], pbc=True,
        positions=[[0, 0, 0], [0, 0, 2]],
    )
    fixed = FixAtoms(indices=[0])
    lock = FixCartesian if overlap == "cartesian" else FixScaled
    direct = lock(1, [False, False, True])
    repeated = {
        "full": FixScaled(0, [True, False, False]),
        "partial": FixScaled(1, [False, False, True]),
        "parallel": FixCartesian(1, [False, False, True]),
        "cartesian": FixCartesian(1, [False, False, True]),
    }[overlap]
    slab.set_constraint([fixed, direct, repeated])
    policy = {"adsorbate_indices": [1]}
    report = force_metrics(slab, policy, np.ones((2, 3)))
    np.testing.assert_allclose(report["active"]["forces"], [[0, 0, 0], [1, 1, 0]], atol=1e-12)
    assert describe(slab, policy)["free_dof"] == 2
    assert slab.constraints == [fixed, direct, repeated]
