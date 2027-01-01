from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import write
from chem_compute_core.stage_response import stage_response_from_payload

from chem_compute_gaussian import conformers


@pytest.fixture
def native_installation(tmp_path, monkeypatch):
    executable = tmp_path / "native"
    executable.write_bytes(b"fixture executable")
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps({"native_tools": [
        {"name": name, "launcher": str(executable), "binary_path": str(executable),
         "binary_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(), "version": "fixture"}
        for name in ("xtb", "crest")
    ]}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"handoff_path": str(handoff)}))
    monkeypatch.setenv("CHEM_LOCAL_MODELS_CONFIG", str(config))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    source = tmp_path / "input.xyz"
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.8, 0, 0.6], [-0.8, 0, 0.6]])
    write(source, atoms)
    return {"structure": str(source), "project_root": str(tmp_path),
            "workdir": str(tmp_path / "prepared"), "charge": 0, "multiplicity": 1}, atoms


@pytest.mark.parametrize("mutation", ["net charge 1", "unpaired electrons 2", "# electrons 10",
                                      "unpaired electrons 0.1", "short_molden", "valid"])
def test_xtb_state_checked_against_request_and_molden(native_installation, monkeypatch, mutation):
    from ase.units import Bohr

    from chem_compute_core import multiwfn_backend

    request, atoms = native_installation
    rows = [":  # electrons   8 :", ": net charge    0 :", ": unpaired electrons   0 :"]
    if mutation not in {"short_molden", "valid"}:
        rows.append(f":  {mutation} :")
    log = "\n".join([*rows, "GEOMETRY OPTIMIZATION CONVERGED"])

    def run(command, **kwargs):
        write(kwargs["cwd"] / "xtbopt.xyz", atoms)
        (kwargs["cwd"] / "molden.input").write_text("fixture")
        return subprocess.CompletedProcess(command, 0, log, "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    meta = {
        "atoms": [{"atomicNumber": a.number, "positionBohr": a.position / Bohr} for a in atoms],
        "orbitals": [{"occupation": 2.0}] * (3 if mutation == "short_molden" else 4),
    }
    monkeypatch.setattr(multiwfn_backend, "inspect_wavefunction", lambda _: meta)
    result = conformers.prepare_conformers(dict(request, dry_run=False, search=False, export_molden=True))
    assert result["stages"][0]["exit_code"] == 0
    stage = stage_response_from_payload(result)
    if mutation == "valid":
        assert result["status"] == "ok" and result["wavefunction"]["occupation_sum"] == 8
        assert result["xtb_state"]["represented_electron_count"] == 8
        data = Path(result["output"]).read_bytes()
        assert result["output_size_bytes"] == len(data) > 0
        assert stage["output_hash"] == result["output_sha256"] == hashlib.sha256(data).hexdigest()
        assert stage["execution_completed"] and stage["output_collected"] and stage["output_parsed"]
        assert stage["integrity_passed"] and not stage["blockers"]
        assert stage["qualification_ceiling"] == "engineering_validation"
        assert not stage["scientific_qualification_passed"] and not stage["claim_release_allowed"]
    else:
        assert not stage["output_collected"] and not stage["output_parsed"]
        assert result["status"] == "failed" and result["blockers"][0].startswith("xtb_")
        assert "gaussian_inputs" not in result and "wavefunction" not in result


def test_molden_rejects_wrong_order(native_installation, monkeypatch):
    from chem_compute_core import multiwfn_backend

    request, atoms = native_installation

    def run(command, **kwargs):
        assert "--molden" in command
        write(kwargs["cwd"] / "xtbopt.xyz", atoms)
        (kwargs["cwd"] / "molden.input").write_text("fixture")
        return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    monkeypatch.setattr(multiwfn_backend, "inspect_wavefunction",
                        lambda _: {"atoms": [{"atomicNumber": n} for n in (1, 8, 1)]})
    result = conformers.prepare_conformers({**request, "dry_run": False, "export_molden": True})
    assert result["blockers"] == ["xtb_molden_atom_order_mismatch"]


def test_native_search_deduplicates_rotations_and_preserves_gaussian_state(native_installation, monkeypatch):
    request, atoms = native_installation
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        directory = kwargs["cwd"]
        if "--opt" in command:
            write(directory / "xtbopt.xyz", atoms)
            stdout = "GEOMETRY OPTIMIZATION CONVERGED"
        else:
            translated = atoms.copy()
            translated.translate([1.2, 0.1, 0.8])
            write(directory / "crest_conformers.xyz", [atoms, translated])
            stdout = "CREST terminated normally."
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    result = conformers.prepare_conformers({**request, "dry_run": False, "gaussian_route": "#p HF/3-21G Opt"})
    assert result["status"] == "ok"
    assert result["generated_count"] == 2 and result["retained_count"] == 1
    assert result["clusters"] == [{"candidate_index": 0, "native_frame_index": 0, "observed_members": 2}]
    assert result["unassigned_after_limit"] == 0 and result["ensemble_source"]["engine"] == "crest"
    assert len(result["stages"]) == 2
    assert "\n0 1\n" in Path(result["gaussian_inputs"][0]["path"]).read_text()
    assert "--uhf" in calls[0] and calls[0][calls[0].index("--uhf") + 1] == "0"
    assert conformers.prepare_conformers(request)["status"] == "failed"
    assert len(calls) == 2


def test_conformer_cap_still_validates_later_frames(native_installation, monkeypatch):
    request, atoms = native_installation

    def run(command, *, cwd, **kwargs):
        if "--opt" in command:
            write(cwd / "xtbopt.xyz", atoms)
            stdout = "GEOMETRY OPTIMIZATION CONVERGED"
        else:
            write(cwd / "crest_conformers.xyz", [atoms, atoms[[1, 0, 2]]])
            stdout = "CREST terminated normally."
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    result = conformers.prepare_conformers({**request, "dry_run": False, "top_k": 1})
    assert result["status"] == "failed"
    assert result["blockers"] == ["native_conformer_changed_atom_order_or_composition"]


def test_xtb_only_does_not_require_a_crest_installation(native_installation, monkeypatch):
    request, atoms = native_installation
    _, _, facts = conformers.read_local_installation()
    facts["native_tools"] = facts["native_tools"][:1]
    monkeypatch.setattr(conformers, "read_local_installation", lambda: (None, {}, facts))

    def run(command, *, cwd, **kwargs):
        assert "--opt" in command
        write(cwd / "xtbopt.xyz", atoms)
        return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    args = {**request, "search": False}
    preview = conformers.prepare_conformers(args)
    assert preview["status"] == "preview"
    assert not stage_response_from_payload(preview)["output_collected"]
    assert len(preview["commands"]) == 1
    result = conformers.prepare_conformers({**args, "dry_run": False})
    assert result["status"] == "ok" and result["retained_count"] == 1
    assert [stage["tool"] for stage in result["stages"]] == ["xtb"]


def test_bad_intermediate_atom_order_blocks_crest(native_installation, monkeypatch):
    request, atoms = native_installation

    def run(command, *, cwd, **kwargs):
        assert "--opt" in command
        write(cwd / "xtbopt.xyz", atoms[[1, 0, 2]])
        return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    result = conformers.prepare_conformers({**request, "dry_run": False})
    assert result["blockers"] == ["native_conformer_changed_atom_order_or_composition"]
    assert [stage["tool"] for stage in result["stages"]] == ["xtb"]


def test_source_replacement_during_read_blocks_conformer_preview(native_installation, monkeypatch):
    import ase.io

    request, atoms = native_installation
    original = ase.io.read
    source = Path(request["structure"])
    revised = source.with_name("replacement.xyz")
    moved = atoms.copy()
    moved.translate([1, 0, 0])
    write(revised, moved)

    def replace_after_read(path, **kwargs):
        parsed = original(path, **kwargs)
        revised.replace(source)
        return parsed

    monkeypatch.setattr(ase.io, "read", replace_after_read)
    result = conformers.prepare_conformers(request)
    assert result["blockers"] == ["conformer_source_changed_during_read"]
    assert not Path(request["workdir"]).exists()


@pytest.mark.parametrize(("symbols", "count"), [("CH4", 1), ("CHBrClF", 2)])
def test_conformer_search_combines_rotations_but_preserves_fixed_order_mirror(
    native_installation, monkeypatch, symbols, count,
):
    request, _ = native_installation
    atoms = Atoms(symbols, positions=[[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    write(request["structure"], atoms)
    rotated = atoms.copy()
    rotated.rotate(43, [1, 2, 3])
    rotated.translate([1.2, 0.1, 0.8])
    candidates = [atoms, rotated]
    if symbols != "CH4":
        reflected = atoms.copy()
        reflected.positions[:, 0] *= -1
        candidates.append(reflected)

    def run(command, *, cwd, **kwargs):
        if "--opt" in command:
            write(cwd / "xtbopt.xyz", atoms)
            stdout = "GEOMETRY OPTIMIZATION CONVERGED"
        else:
            write(cwd / "crest_conformers.xyz", candidates)
            stdout = "CREST terminated normally."
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    result = conformers.prepare_conformers({**request, "dry_run": False, "rmsd_angstrom": 0.05})
    assert result["status"] == "ok"
    assert result["retained_count"] == count


def test_native_zero_exit_without_convergence_is_failed(native_installation, monkeypatch):
    request, atoms = native_installation

    def run(command, **kwargs):
        write(kwargs["cwd"] / "xtbopt.xyz", atoms)
        return subprocess.CompletedProcess(command, 0, "optimization reached step limit", "")

    monkeypatch.setattr(conformers, "run_local_process", run)
    result = conformers.prepare_conformers({**request, "dry_run": False})
    assert result["status"] == "failed"
    assert result["blockers"] == ["xtb_optimization_not_converged"]
    assert result["stages"][0]["exit_code"] == 0
    assert result["process_started"]


def test_crest_timeout_preserves_completed_xtb_stage(native_installation, monkeypatch):
    request, atoms = native_installation

    def run(command, *, cwd, timeout, **kwargs):
        if "--opt" in command:
            write(cwd / "xtbopt.xyz", atoms)
            return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")
        raise subprocess.TimeoutExpired(command, timeout, output=b"CREST partial output")

    monkeypatch.setattr(conformers, "run_local_process", run)
    result = conformers.prepare_conformers({**request, "dry_run": False})
    assert result["blockers"] == ["crest_timeout"]
    xtb, crest = result["stages"]
    assert xtb["exit_code"] == 0
    assert crest["exit_code"] is None and crest["timed_out"]
    assert "CREST partial output" in Path(crest["log"]).read_text()
    assert not (Path(result["workdir"]) / "candidates.extxyz").exists()


def test_empty_candidates_are_not_collected(native_installation, monkeypatch):
    request, atoms = native_installation

    def run(command, *, cwd, **kwargs):
        write(cwd / "xtbopt.xyz", atoms)
        return subprocess.CompletedProcess(command, 0, "GEOMETRY OPTIMIZATION CONVERGED", "")

    def empty_candidates(path, *args, **kwargs):
        if path.name == "candidates.extxyz":
            path.touch()
        else:
            write(path, *args, **kwargs)

    monkeypatch.setattr(conformers, "run_local_process", run)
    monkeypatch.setattr("ase.io.write", empty_candidates)
    result = conformers.prepare_conformers(dict(request, dry_run=False, search=False))
    assert result["status"] == "failed" and result["blockers"] == ["empty_output"]
    stage = stage_response_from_payload(result)
    assert not stage["output_collected"] and not stage["output_parsed"] and not stage["integrity_passed"]
