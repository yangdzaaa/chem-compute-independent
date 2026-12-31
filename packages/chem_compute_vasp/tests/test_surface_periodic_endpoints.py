"""Cell permutations must not change which adsorption endpoint owns an energy."""

import hashlib
from itertools import count

import pytest
from chem_compute_vasp.calculation_analysis import compare_geometry_text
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
