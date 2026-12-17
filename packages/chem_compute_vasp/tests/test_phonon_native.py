"""Run native finite-displacement solvers and artifact readback over source MCP."""

import hashlib
import shutil
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from ase.io.vasp import read_vasp


def _xml(atoms, forces):
    def vectors(name, rows):
        return f'<varray name="{name}">' + "".join(
            "<v>" + " ".join(map(str, row)) + "</v>" for row in rows
        ) + "</varray>"

    def structure(name):
        return (f'<structure name="{name}"><crystal>' + vectors("basis", atoms.cell)
                + "</crystal>" + vectors("positions", atoms.get_scaled_positions()) + "</structure>")

    species = atoms.get_chemical_symbols()
    types = "".join(f"<rc><c>1</c><c>{s}</c><c>1</c><c>1</c><c>PAW_PBE {s}</c></rc>" for s in species)
    symbols = "".join(f"<rc><c>{s}</c><c>{i}</c></rc>" for i, s in enumerate(species, 1))
    energy = "<energy>" + "".join(
        f'<i name="{name}">-10</i>' for name in ("e_0_energy", "e_fr_energy", "e_wo_entrp")
    ) + "</energy>"
    return (
        '<modeling><generator><i name="version" type="string">6.test</i></generator><incar/>'
        '<kpoints><generation param="Gamma"><v name="divisions" type="int">1 1 1</v>'
        '<v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray>'
        '<varray name="weights"><v>1</v></varray></kpoints>'
        '<parameters><i name="NSW" type="int">0</i><i name="IBRION" type="int">-1</i>'
        '<i name="ENCUT">400</i><i name="NELM" type="int">60</i></parameters>'
        f'<atominfo><array name="atoms"><set>{symbols}</set></array>'
        f'<array name="atomtypes"><set>{types}</set></array></atominfo>'
        + structure("initialpos") + "<calculation><scstep>" + energy + "</scstep>" + energy
        + structure("") + vectors("forces", forces) + vectors("stress", np.zeros((3, 3)))
        + "</calculation>" + structure("finalpos") + "</modeling>"
    )


def _write_point(root, point, forces_sign=1):
    directory = root / point["id"]
    directory.mkdir(exist_ok=True)
    for name in ("POSCAR", "CONTCAR"):
        (directory / name).write_text(point["poscar"])
    atoms = read_vasp(StringIO(point["poscar"]))
    coordinates = atoms.get_scaled_positions()
    delta = coordinates - [[0, 0, 0], [.5, .5, .5]]
    displacement = (delta - np.rint(delta)) @ atoms.cell
    difference = displacement[0] - displacement[1]
    forces = forces_sign * np.array([-difference, difference])
    (directory / "INCAR").write_text("NSW=0;IBRION=-1;ENCUT=400\n")
    (directory / "KPOINTS").write_text("Gamma\n0\nGamma\n1 1 1\n")
    (directory / "POTCAR").write_text("fixture potentials\n")
    (directory / "OUTCAR").write_text("vasp.6.test\nGeneral timing and accounting informations\n")
    (directory / "vasprun.xml").write_text(_xml(atoms, forces))


@pytest.mark.parametrize("transport", [False, True])
def test_native_force_series_stdio(tmp_path, monkeypatch, transport):
    if transport:
        pytest.importorskip("phono3py")
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(repo / "packages/chem_compute_core/tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    example = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon", case="phonon_native_force_series")
    example["arguments"]["workdir"] = str(tmp_path)
    spec = example["arguments"]["native_force_series"]
    if not transport:
        spec.pop("rta")
    spec["masses_amu"] = [20, 40]
    (tmp_path / "POSCAR").write_text("CsCl geometry\n1\n4 0 0\n0 4 0\n0 0 4\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
        "OMP_NUM_THREADS": "1",
    })
    try:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {})["servers"]
        definition = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "vasp", "tool": "vasp_parse_phonon", "detail": "full",
        })
        assert "rta" in definition["tools"][0]["inputSchema"]["properties"]["native_force_series"]["properties"]

        def run(arguments=example["arguments"]):
            response = call_mcp_tool(process, "chem_compute_call_tool", {**example, "arguments": arguments})
            assert response["call_status"] == "ok", response
            return response["result"]

        plan = run()
        assert plan["status"] == "planned", plan
        spec.update(operation="solve", plan_sha256=plan["plan_sha256"])
        spec["reuse_observations"] = True
        for point in plan["points"]:
            _write_point(tmp_path, point)
        last = tmp_path / plan["points"][-1]["id"] / "vasprun.xml"
        raw_last = last.read_bytes()
        last.unlink()
        assert list(run()["retry_points"]) == [last.parent.name]
        first = tmp_path / plan["points"][0]["id"] / "vasprun.xml"
        original_first = first.read_bytes()
        last.write_bytes(original_first)
        assert run()["retry_points"][last.parent.name]["reason"] == "specialized_output_prescribed_geometry_mismatch"
        last.write_bytes(raw_last)
        solved = run()
        assert solved["status"] == "review", solved
        repeated = run()
        assert repeated["force_replay"]["cache_enabled"]
        assert repeated["force_replay"]["reused_points"] == [point["id"] for point in plan["points"]]
        process.kill()
        process.wait()
        process = start_mcp_server("compute", env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence), "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_AUTHORITY_DB": str(evidence / "authority.sqlite3"),
            "OMP_NUM_THREADS": "1",
        })
        initialize_mcp(process)
        restarted = run()
        assert restarted["force_replay"]["reused_points"] == [point["id"] for point in plan["points"]]
        harmonic = solved["harmonic"]
        assert harmonic["gamma_three_lowest_abs_thz"] == pytest.approx([0, 0, 0], abs=1e-6)
        assert harmonic["fc2_max_acoustic_sum_residual_ev_per_angstrom2"] < 1e-10
        optical = 15.633302 * np.sqrt(1 / 20 + 1 / 40)
        assert harmonic["frequencies_thz"][0][-3:] == pytest.approx([optical] * 3, rel=1e-5)
        dos = harmonic["dos"]
        assert np.trapezoid(dos["states_per_thz_per_primitive_cell"], dos["frequency_thz"]) == pytest.approx(6)
        assert harmonic["heat_capacity_j_mol_k"][0] == 0
        assert harmonic["heat_capacity_j_mol_k"][1] > 0
        if not transport:
            cli = tmp_path / "cli"
            cli.mkdir()
            shutil.copy(tmp_path / "POSCAR", cli / "POSCAR")
            subprocess.run(
                ["/Users/yangz/Python/environments/main-py312/bin/phonopy", "-d",
                 "--dim", "1", "1", "1", "--amplitude", "0.01"],
                cwd=cli, check=True, capture_output=True, text=True,
            )
            cli_poscars = sorted(cli.glob("POSCAR-*"))
            # The CLI confirms the same symmetry-reduced displacement geometry.
            assert cli_poscars
            import yaml

            cli_receipt = yaml.safe_load((cli / "phonopy_disp.yaml").read_text())
            assert cli_receipt["supercell_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            assert cli_receipt["phonopy"]["configuration"]["displacement_distance"] == "0.01"
            assert solved["harmonic"]["fc2_shape"] == [2, 2, 3, 3]
        if transport:
            rta = solved["rta"]
            assert solved["fc3_shape"] == [2, 2, 2, 3, 3, 3]
            assert rta["native_solver"] == "phono3py_rta"
            assert rta["temperature_k"] == [300, 600]
            readback = run({"workdir": str(evidence), "phono3py": rta["readback_arguments"]})["phono3py"]
            assert readback["directional_kappa_w_m_k"] == rta["directional_kappa_w_m_k"]
            assert run()["rta"]["source_sha256"] == rta["source_sha256"]
        born = tmp_path / "BORN"
        born.write_text("default\n2 0 0 0 2 0 0 0 2\n1 0 0 0 1 0 0 0 1\n-1 0 0 0 -1 0 0 0 -1\n")
        spec.update(born_file="BORN", born_sha256="0" * 64)
        assert run()["reason"] == "phonon_born_source_digest_mismatch"
        spec["born_sha256"] = hashlib.sha256(born.read_bytes()).hexdigest()
        if not transport:
            assert run()["nac"]["status"] == "applied"
            spec.pop("born_file")
            spec.pop("born_sha256")
            for point in plan["points"]:
                _write_point(tmp_path, point, forces_sign=-1)
            unstable = run()
            assert unstable["status"] == "blocked"
            assert unstable["harmonic"]["imaginary_sampled_modes"] > 0
            assert "heat_capacity_j_mol_k" not in unstable["harmonic"]
    finally:
        process.kill()
        process.wait()
