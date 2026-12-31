"""Cell permutations must not change which adsorption endpoint owns an energy."""

import hashlib
from itertools import count, product

import numpy as np
import pytest
from chem_compute_vasp.calculation_analysis import align_endpoint, compare_geometry_text
from chem_compute_vasp.endpoint_identity import endpoint_images
from chem_compute_vasp.project_engine import VaspProjectEngine
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
)

from .test_endpoint_identity import _poscar, _prepare, _profile, _rows


def _write(root, rows, axis):
    root.mkdir(parents=True)
    _prepare(root, rows)
    for name in ("POSCAR", "CONTCAR"):
        path = root / name
        lines = path.read_text().splitlines(keepends=True)
        # Cyclic permutations preserve the orientation and all Cartesian positions.
        cell = lines[2:5]
        lines[2:5] = cell[2 - axis :] + cell[: 2 - axis]
        path.write_text("".join(lines))
    return {path.name: path.read_bytes() for path in root.iterdir()}


def test_project_assess_adsorption_energy_identity_survives_vacuum_axis_change(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    ids = count(2)
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        for axis in (2, 0, 1):
            for tag, rows, expected in (
                ("neighbor", [*_rows()[:2], (1, 10, 2), (1, 10, 3)], "intact"),
                ("hop", _rows(x=4), "coordination_migration"),
                ("lost", _rows(z=16, hydrogen=(0, 0, 15)), "desorbed"),
                ("fragment", _rows(hydrogen=(0, 0, 21)), "dissociation"),
            ):
                task = f"{tag}-{axis}"
                directory = project / "03_计算" / task
                files = _write(directory, rows, axis)
                flags = [i != axis for i in range(3)]
                spec = dict(
                    _profile(),
                    periodic_boundary_flags=flags,
                    endpoint_alignment=dict(
                        candidate_poscar=files["POSCAR"].decode(),
                        candidate_indices_in_dft_order_1based=[1, 2, 3, 4],
                        adsorbate_indices_1based=[3, 4],
                        stable_substrate_1based=[1, 2],
                        surface_normal=[0, 0, 1],
                        max_stable_residual_ang=0.001,
                    ),
                )
                result = call_mcp_tool(
                    server,
                    "chem_compute_project_vasp_assess",
                    dict(
                        project_root=str(project),
                        task_id=task,
                        source_dir=str(directory),
                        stage="relax",
                        scientific_spec=spec,
                    ),
                    next(ids),
                )
                accepted = expected == "intact"
                assert result["status"] == ("accepted" if accepted else "blocked"), result.get(
                    "blockers"
                )
                assert result["endpoint_identity"]["classification"] == expected
                assert result["geometry"]["surface_contact"]["pbc"] == flags
                assert result["original_species_energy_ev"] == (-10.5 if accepted else None)
                assert result["retain_original_label"] is accepted
                assert result["electronic"]["energy_sigma0_ev"] == -10.5
                assert result["endpoint_structure"]["reusable_as_new_structure"]
                assert (
                    result["endpoint_identity"]["reference_sha256"]
                    == hashlib.sha256(files["POSCAR"]).hexdigest()
                )
                assert (
                    result["endpoint_structure"]["sha256"]
                    == hashlib.sha256(files["CONTCAR"]).hexdigest()
                )
                assert all((directory / k).read_bytes() == v for k, v in files.items())
                alignment = result["endpoint_alignment"]
                assert alignment["periodic_boundary_flags"] == flags
                if tag == "neighbor":
                    assert alignment["rmsd_ang"]["adsorbate"] == pytest.approx(0)
                elif tag == "fragment":
                    assert alignment["bonds"][0]["dft_ang"] == pytest.approx(19)
                    assert result["geometry"]["hydrogen_assignments"][0]["state"] == "detached"

        _check_lower_face_shear(server, ids, project)

    # The collected-bytes path must not silently drop the declaration either.
    snapshot = _write(project / "captured", _rows(z=16, hydrogen=(0, 0, 15)), 0)
    parsed = VaspProjectEngine(None).parse(
        project / "captured",
        {
            "task_id": "captured",
            "task_family": "relax",
            "scientific_spec": dict(_profile(), periodic_boundary_flags=[False, True, True]),
            "_analysis_bytes": snapshot,
            "_project_preparation_plan": {"check": {"incar_tags": {"IBRION": 2, "EDIFFG": -0.05}}},
        },
    )
    assert parsed["analysis_result"]["endpoint_identity"]["classification"] == "desorbed"
    assert not parsed["analysis_result"]["original_species_metric_eligible"]


@pytest.mark.parametrize(
    "flags", [None, [True, False], [True, True, True], [False, False, True], [True, True, 0]]
)
def test_contact_requires_two_explicit_boolean_periodic_axes(flags):
    before = _poscar(_rows())
    with pytest.raises(ValueError, match="periodic"):
        compare_geometry_text(before, before, dict(_profile(), periodic_boundary_flags=flags))


def _check_lower_face_shear(server, ids, project):
    def rows(x, y):
        return [(0, 0, 5), (0, 4, 5), (x, y, 3), (x, y, 2)]

    for tilt in (0, 18):  # c -> c + 6a; the physical slab and 3D lattice are unchanged.
        for y, classification in ((8, "intact"), (4, "coordination_migration")):
            task = f"shear-{tilt}-{y}"
            directory = project / "03_计算" / task
            directory.mkdir()
            final = rows(3.75, y)
            _prepare(directory, final)
            for name, coords in (("POSCAR", rows(0, 0)), ("CONTCAR", final)):
                (directory / name).write_text(_poscar(coords).replace(
                    "10 0 0\n1 10 0\n0 0 18", f"3 0 0\n0 8 0\n{tilt} 0 15"
                ))
            result = call_mcp_tool(server, "chem_compute_project_vasp_assess", dict(
                project_root=str(project), task_id=task, source_dir=str(directory), stage="relax",
                scientific_spec=dict(_profile(), periodic_boundary_flags=[True, True, False]),
            ), next(ids))
            # Same sqrt(.75**2 + 2**2) distance; the second endpoint changes Cu row.
            assert result["endpoint_identity"]["classification"] == classification
            contact = result["geometry"]["surface_contact"]
            assert contact["final_min_distance_angstrom"] == pytest.approx(np.hypot(.75, 2))
            assert contact["initial_pairs_1based"] == [[3, 1]]
            assert contact["final_pairs_1based"] == [[3, 1 if y == 8 else 2]]
            assert result["original_species_energy_ev"] == (-10.5 if y == 8 else None)
            assert result["electronic"]["energy_sigma0_ev"] == -10.5


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_tilted_slab_contacts_and_alignment_match_cartesian_enumeration(axis):
    from ase.cell import Cell

    basis = np.array([[3., 0, 0], [.25, 8, 0], [18, 0, 15]])
    flags = [k != axis for k in range(3)]
    cell = Cell(np.roll(basis, axis - 2, axis=0))
    v = np.array([-.75, 0, 2])
    vectors = np.array([v, -v, v + 2*basis[0] - basis[1], basis[2]])
    offsets, lengths = endpoint_images(vectors, cell, pbc=flags)
    images = vectors[:, None] + np.asarray(list(product(range(-8, 9), repeat=2))) @ basis[:2]
    expected = np.linalg.norm(images, axis=2).min(axis=1)
    np.testing.assert_allclose(lengths, expected)
    np.testing.assert_allclose(offsets[:3], [v, -v, v], atol=1e-12)
    assert lengths[3] == pytest.approx(15)  # never repeat through the vacuum

    def structure(points):
        lattice = "\n".join(" ".join(map(str, row)) for row in cell)
        return _poscar(points).replace("10 0 0\n1 10 0\n0 0 18", lattice)

    rows = np.asarray(_rows(), dtype=float)
    candidate = rows + np.array([1.5, 2., -.5])
    candidate[1] -= basis[0]
    candidate[2:] += v
    spec = dict(_profile(), periodic_boundary_flags=flags, endpoint_alignment={
        "candidate_poscar": structure(candidate), "candidate_indices_in_dft_order_1based": [1, 2, 3, 4],
        "stable_substrate_1based": [1, 2], "adsorbate_indices_1based": [3, 4],
        "surface_normal": [0, 0, 1], "max_stable_residual_ang": 1e-6,
    })
    result = align_endpoint(structure(rows), spec)
    assert result["height_error_ang"] == pytest.approx(2.)
    assert result["lateral_displacement_ang"] == pytest.approx(.75)
    assert result["rmsd_ang"]["adsorbate"] == pytest.approx(np.linalg.norm(v))


def test_rigid_translation_does_not_cross_inclusive_contact_or_species_thresholds():
    def structure(z, oxygen, hydrogen):
        return _poscar([(0, 0, z), (4, 0, z), (0, 0, oxygen), (0, 0, hydrogen)]).replace(" F F F", " T T T")

    spec = dict(_profile(), periodic_boundary_flags=[True, True, False])
    spec["bonds"][0]["min_ang"] = 1.2
    before = structure(0, 2.3, 3.5)
    same = compare_geometry_text(before, structure(8, 10.3, 11.5), spec)
    assert not same["blockers"]
    assert same["bonds"][0]["state"] == same["hydrogen_assignments"][0]["state"] == "retained"
    contact = same["surface_contact"]
    assert contact["state"] == "retained"
    assert contact["initial_min_distance_angstrom"] == 2.3
    assert contact["final_min_distance_angstrom"] == 10.3 - 8
    assert contact["cutoff_roundoff_angstrom"] < 1e-13

    lifted = compare_geometry_text(before, structure(8, 10.3000001, 11.5000001), spec)
    assert lifted["blockers"] == ["surface_contact_desorbed"]
    stretched = compare_geometry_text(before, structure(8, 10.3, 11.5000001), spec)
    assert stretched["surface_contact"]["state"] == "retained"
    assert stretched["bonds"][0]["state"] == "broken"
    assert stretched["hydrogen_assignments"][0]["state"] == "detached"
