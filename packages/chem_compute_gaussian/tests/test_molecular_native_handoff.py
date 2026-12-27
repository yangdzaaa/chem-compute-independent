"""Conformer preparation must preserve the reviewed input and its wavefunction."""

import subprocess
from pathlib import Path

import pytest
from ase.io import write

from chem_compute_gaussian import conformers

pytest_plugins = ("packages.chem_compute_gaussian.tests.test_conformers",)


@pytest.mark.parametrize(
    "route",
    [
        "# HF/STO-3G Geom=AllCheck Guess=Read",
        "# HF/STO-3G Opt\n\nAnother title\n\n0 1",
        "# HF/STO-3G Guess=(Read,Only)",
        "    ",
    ],
)
def test_incompatible_candidate_route_never_starts_native_work(native_installation, route):
    args, _ = native_installation
    for preview in (True, False):
        result = conformers.prepare_conformers({**args, "dry_run": preview, "gaussian_route": route})
        assert "conformer_single_cartesian_route_required" in result["blockers"]
        assert not result.get("process_started")
        assert not Path(args["workdir"]).exists()


def test_one_thread_preview_matches_both_stages(native_installation, monkeypatch):
    args, atoms = native_installation
    args["threads"] = 1
    preview = conformers.prepare_conformers(args)
    assert preview["resource_limits"]["cpu_threads"] == 1
    observed = []

    def execute(command, *, cwd, env, **kwargs):
        observed.append(command)
        assert env["OMP_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "1"
        if "--opt" in command:
            assert command[command.index("--parallel") + 1] == "1"
            write(cwd / "xtbopt.xyz", atoms)
            text = "GEOMETRY OPTIMIZATION CONVERGED"
        else:
            assert command[command.index("-T") + 1] == "1"
            write(cwd / "crest_conformers.xyz", [atoms])
            text = "CREST terminated normally."
        return subprocess.CompletedProcess(command, 0, text, "")

    monkeypatch.setattr(conformers, "run_local_process", execute)
    result = conformers.prepare_conformers({**args, "dry_run": False})
    assert observed == preview["commands"]
    assert result["status"] == "ok" and result["retained_count"] == 1


def test_xtb_candidate_in_bohr_reopens_as_original_angstrom(native_installation, monkeypatch):
    import numpy as np
    from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter

    args, atoms = native_installation
    args.update(search=False, gaussian_route="# HF/STO-3G Opt Units=(AU,Deg)")

    def run(command, *, cwd, **kwargs):
        write(cwd / "xtbopt.xyz", atoms)
        return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    actual = conformers.prepare_conformers({**args, "dry_run": False})
    deck = Path(actual["gaussian_inputs"][0]["path"])
    geometry = GaussianWorkbenchAdapter().read_structure(deck.name, deck.read_bytes())
    np.testing.assert_allclose(geometry["positions"], atoms.positions, atol=1e-10, rtol=0)


def test_detect_optimized_geometry_replaced_while_inspecting_wavefunction(
    native_installation, monkeypatch,
):
    from ase.units import Bohr

    from chem_compute_core import multiwfn_backend

    args, atoms = native_installation

    def run(command, *, cwd, **kwargs):
        write(cwd / "xtbopt.xyz", atoms)
        (cwd / "molden.input").write_text("fixture")
        return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")

    def inspect(wave):
        moved = atoms.copy()
        moved.positions[0, 1] = 0.5
        write(wave.with_name("xtbopt.xyz"), moved)
        return {
            "atoms": [{"atomicNumber": atom.number, "positionBohr": atom.position / Bohr}
                      for atom in atoms],
            "orbitals": [{"occupation": 2}] * 4,
        }

    monkeypatch.setattr(conformers, "run_local_process", run)
    monkeypatch.setattr(multiwfn_backend, "inspect_wavefunction", inspect)
    result = conformers.prepare_conformers(
        {**args, "dry_run": False, "search": False, "export_molden": True}
    )
    assert result["status"] == "failed"
    assert result["blockers"] == ["xtb_geometry_changed_during_read"]
    assert result["stages"][0]["exit_code"] == 0 and not result["publication_ready"]
    assert not (Path(args["workdir"]) / "candidates.extxyz").exists()
