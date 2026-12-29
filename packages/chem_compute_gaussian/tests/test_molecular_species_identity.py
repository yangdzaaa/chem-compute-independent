"""Geometry screens for molecules. All native output in this module is simulated."""

import subprocess
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import read, write
from packages.chem_compute_gaussian.tests.test_conformers import (
    native_installation as native_installation,
)

from chem_compute_gaussian import conformers


def hydroxylamine():
    return Atoms("NOHHH", positions=[[0, 0, 0], [1.45, 0, 0], [-.5, .88, 0], [-.5, -.88, 0], [1.95, .8, 0]])


def changed(frame, kind):
    other = frame.copy()
    if kind == "loss":
        del other[3]
    else:
        other.positions[[1, 4]] += [3., 0, 0]
        if kind == "water":
            other.positions[2] = [4, -.85, 0]
    return other


def mock_stages(monkeypatch, best, frames=()):
    def run(command, *, cwd, **kwargs):
        if "--opt" in command:
            write(cwd / "xtbopt.xyz", best)
            text = "GEOMETRY OPTIMIZATION CONVERGED"
        else:
            assert frames, "A changed initial structure must not start CREST"
            write(cwd / "crest_conformers.xyz", list(frames))
            text = "CREST terminated normally."
        return subprocess.CompletedProcess(command, 0, text, "")
    monkeypatch.setattr(conformers, "run_local_process", run)


@pytest.mark.parametrize(("kind", "status"), [
    ("loss", "composition_changed"), ("dissociation", "dissociated"), ("water", "water_formed"),
])
def test_molecule_changed_during_optimization_is_not_the_original_species(native_installation, monkeypatch, kind, status):
    request, _ = native_installation
    molecule = hydroxylamine()
    write(request["structure"], molecule)
    mock_stages(monkeypatch, changed(molecule, kind))
    result = conformers.prepare_conformers({**request, "dry_run": False, "gaussian_route": "#p HF/3-21G Opt"})
    assert result["status"] == "failed"
    report = result["excluded_species"][0]
    assert report["status"] == status and report["excluded_from_target"]
    assert Path(report["path"]).is_file() and len(report["sha256"]) == 64
    assert not result.get("gaussian_inputs") and not result.get("retained_count")
    assert not (Path(request["workdir"]) / "candidates.extxyz").exists()
    assert read(request["structure"]).numbers.tolist() == molecule.numbers.tolist()
    if kind == "loss":
        assert report["missing_atoms"] == {"H": 1} and not report["balanced"]
    else:
        assert [0, 1] in report["broken_bonds"] and report["balanced"]
        assert report["new_water_atoms"] == ([[1, 2, 4]] if kind == "water" else [])


def test_separated_frames_do_not_displace_the_intact_species_or_get_inputs(native_installation, monkeypatch):
    request, _ = native_installation
    molecule = hydroxylamine()
    write(request["structure"], molecule)
    mock_stages(monkeypatch, molecule, [changed(molecule, "dissociation"), molecule, changed(molecule, "water")])
    result = conformers.prepare_conformers({**request, "dry_run": False, "top_k": 1, "gaussian_route": "#p HF/3-21G Opt"})
    assert result["status"] == "ok" and result["generated_count"] == 3
    assert len(result["gaussian_inputs"]) == result["retained_count"] == 1
    assert result["excluded_species_count"] == 2 and result["unassigned_after_limit"] == 0
    assert [x["native_frame_index"] for x in result["excluded_species"]] == [0, 2]
    assert result["clusters"][0]["native_frame_index"] == 1
    assert read(result["output"]).get_distance(0, 1) == pytest.approx(1.45)
    assert len(read(result["ensemble_source"]["path"], index=":")) == 3


def test_change_of_attachment_does_not_imply_dissociation(native_installation, monkeypatch):
    request, _ = native_installation
    molecule = Atoms("CuNO", positions=[[-1.85, 0, 0], [0, 0, 0], [1.2, 0, 0]])
    write(request["structure"], molecule)
    moved = molecule.copy()
    moved.positions[0] = [3.05, 0, 0]
    mock_stages(monkeypatch, moved)
    result = conformers.prepare_conformers({**request, "dry_run": False, "search": False})
    report = result["excluded_species"][0]
    assert report["status"] == "attachment_changed" and not report["dissociated"]
    assert report["broken_bonds"] == [[0, 1]] and report["formed_bonds"] == [[0, 2]]
    assert report["balanced"] and report["excluded_from_target"]


def test_preparation_does_not_silently_drop_constraints(native_installation):
    from ase.constraints import FixAtoms

    request, atoms = native_installation
    atoms.set_constraint(FixAtoms(indices=[0]))
    write(request["structure"], atoms)
    result = conformers.prepare_conformers(request)
    assert result["blockers"] == ["conformer_constraints_not_supported"]
    assert not Path(request["workdir"]).exists()


def test_declared_spin_mismatch_blocks_before_local_execution(native_installation):
    request, atoms = native_installation
    atoms.info["multiplicity"] = 3
    write(request["structure"], atoms)
    result = conformers.prepare_conformers(request)
    assert result["blockers"] == ["conformer_multiplicity_mismatch"]
    assert not Path(request["workdir"]).exists()


def test_legacy_xtb_header_and_state_are_read_as_native_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.gaussian_state_tools import compare_states

    path = tmp_path / "legacy.extxyz"
    header = ('Properties=species:S:1:pos:R:3 energy:=T -5.07054=T xtb:=T 6.8.0=T (conda-forge)=T '
              'charge=0 spin=1 native_ensemble_sha256=sha256:' + 'f' * 64 + ' native_frame_index=0 pbc="F F F"')
    path.write_text(f"2\n{header}\nH 0 0 0\nH 0 0 .74\n")
    args = dict(project_root=str(tmp_path), geometry_path=path.name, max_rmsd_angstrom=0.001,
                model=dict(method="UHF", basis="STO-3G", environment="gas"),
                candidates=[dict(id=str(m), charge=0, multiplicity=m, geometry_path=path.name) for m in (1, 3)])
    result = compare_states(args)
    assert result["status"] == "review"
    assert result["geometry_evidence"]["declared_native_frame"]["frame_index"] == 0
    assert result["candidates"][0]["blockers"] == ["output_missing"]
    assert result["candidates"][1]["blockers"] == ["candidate_multiplicity_mismatch"]
    path.write_text(path.read_text().replace("spin=1", "spin=1 multiplicity=3"))
    assert compare_states(args)["blockers"] == ["conflicting_native_multiplicity"]
