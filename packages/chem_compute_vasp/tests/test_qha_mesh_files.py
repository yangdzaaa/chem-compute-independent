"""Check a phonopy-native weighted mesh through the documented VASP QHA tool."""

import hashlib
from copy import deepcopy
from itertools import count

import numpy as np
import pytest
import yaml
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)


def _mesh(path, volume, temperatures):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    # A translation-invariant toy Hessian, sampled away from Gamma on an even mesh.
    unit = PhonopyAtoms(
        symbols=["Si"], cell=np.eye(3) * volume ** (1 / 3), scaled_positions=[[0, 0, 0]]
    )
    ph = Phonopy(unit, np.eye(3, dtype=int) * 2, primitive_matrix=np.eye(3), calculator="vasp")
    springs = (np.eye(8) - np.ones((8, 8)) / 8) * (20 / volume) ** 2
    ph.force_constants = springs[:, :, None, None] * np.eye(3)
    ph.run_mesh([2, 2, 2])
    ph.mesh.write_yaml(str(path))
    ph.run_thermal_properties(temperatures=temperatures)
    return ph.get_thermal_properties_dict()


def test_native_mesh_qha_and_rejected_points(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    pytest.importorskip("phonopy")
    from phonopy.physical_units import get_physical_units

    request = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="qha_mesh_files"
    )
    arguments = request["arguments"]
    arguments["workdir"] = str(tmp_path)
    spec = arguments["qha"]
    heights = spec["temperatures_k"]
    native = deepcopy(spec)
    ids = count(2)
    with start_mcp_server("compute") as server:
        initialize_mcp(server)

        def parse(options):
            envelope = call_mcp_tool(
                server, "chem_compute_call_tool", {**request, "arguments": options}, next(ids)
            )
            assert envelope["call_status"] == "ok", envelope.get("error")
            return envelope["result"]

        for point, legacy in zip(spec["volume_points"], native["volume_points"], strict=True):
            path = tmp_path / legacy.pop("mesh_file")
            legacy.pop("mesh_source_sha256")
            path.parent.mkdir()
            direct = _mesh(path, point["volume_angstrom3"], heights)
            review = parse(
                dict(workdir=str(path.parent), mesh_temperatures_k=heights, pressure_gpa=1)
            )["mesh_review"]
            point["mesh_source_sha256"] = review["source_sha256"]
            legacy.update(
                free_energy_kj_mol=direct["free_energy"].tolist(),
                entropy_j_mol_k=direct["entropy"].tolist(),
                heat_capacity_j_mol_k=direct["heat_capacity"].tolist(),
                imaginary_mode_count=0,
            )
            assert (
                review["thermal_rows"][0]["helmholtz_plus_pv_ev"] > review["zero_point_energy_ev"]
            )

        actual = parse(arguments)
        expected = parse({**arguments, "qha": native})
        assert actual["status"] == expected["status"] == "review"
        assert actual["mesh_input"]["static_energy_identity"] == "caller_declared"
        assert [row["mesh_source_sha256"] for row in actual["volume_point_sources"]] == [
            p["mesh_source_sha256"] for p in spec["volume_points"]
        ]
        np.testing.assert_allclose(
            actual["helmholtz_volume_ev_per_cell"],
            expected["helmholtz_volume_ev_per_cell"],
            rtol=0,
            atol=1e-10,
        )
        for key in (
            "gibbs_free_energy_ev_per_cell",
            "equilibrium_volume_angstrom3",
            "heat_capacity_p_j_mol_k",
        ):
            np.testing.assert_allclose(actual[key], expected[key], rtol=5e-5, atol=1e-6)
        np.testing.assert_allclose(
            actual["pressure_volume_ev_per_cell"],
            np.asarray(actual["volume_angstrom3"]) / get_physical_units().EVAngstromToGPa,
        )
        assert actual["equilibrium_conditions"][-1] == {
            "temperature_k": 750,
            "status": "outside_temperature_grid",
        }

        def reject(reason, **changes):
            bad = deepcopy(arguments)
            bad["qha"]["volume_points"][2].update(changes)
            result = parse(bad)
            assert result["status"] == "blocked" and "gibbs_free_energy_ev_per_cell" not in result
            assert any(
                item == {"source_ref": "vol-20", "reason": reason}
                for item in result["retry_points"]
            )

        supercell = deepcopy(arguments)
        for point in supercell["qha"]["volume_points"]:
            point["unit_cell_atoms"] = 8
        rejected = parse(supercell)
        assert rejected["status"] == "blocked" and len(rejected["retry_points"]) == 5
        assert {r["reason"] for r in rejected["retry_points"]} == {
            "phonon_qha_volume_or_cell_count_mismatch"
        }
        reject("phonon_qha_volume_or_cell_count_mismatch", volume_angstrom3=20.1)
        reject(
            "phonon_qha_expected_mesh_digest_and_static_energy_without_manual_arrays",
            entropy_j_mol_k=[0] * 5,
        )
        reject("phonon_qha_mesh_must_be_local_without_symlinks", mesh_file="../mesh.yaml")
        assert (
            parse({**arguments, "qha": {**spec, "t_max": 900}})["reason"]
            == "phonon_qha_t_max_outside_temperature_grid"
        )
        assert (
            parse({**arguments, "qha": {**spec, "mesh_soft_mode_threshold_thz": 100}})["status"]
            == "blocked"
        )
        path = tmp_path / "vol-20" / "mesh.yaml"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        reject("phonopy_mesh_source_digest_mismatch")
        for key, reason in (
            ("mass", "phonon_qha_mesh_species_masses_or_sampling_mismatch"),
            ("grid", "phonon_qha_mesh_species_masses_or_sampling_mismatch"),
            ("frequency", "imaginary_modes_on_mesh"),
            ("frequency_unit", "mesh_requires_thz"),
        ):
            mesh = yaml.safe_load(original)
            if key == "mass":
                mesh["points"][0]["mass"] += 1
            elif key == "grid":
                mesh["phonon"][0]["q-position"] = [0.0, 0.0, 0.0]
            elif key == "frequency":
                mesh["phonon"][0]["band"][0]["frequency"] = -1.0
            else:
                mesh[key] = "cm-1"
            path.write_text(yaml.safe_dump(mesh))
            reject(reason, mesh_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
