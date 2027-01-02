"""Exercise the MD Skill's read-only evidence checks, with no solver or saved job."""

import json
import runpy
from pathlib import Path

import pytest

skill = runpy.run_path(str(Path(__file__).resolve().parents[3] /
    ".codex/skills/chem-md-real-compute-runbook/scripts/check_frozen_water_cp.py"))


def test_cp_explicit_regular_files_only(tmp_path):
    read = skill["read_file"]
    log = tmp_path / "file"
    log.write_bytes(b"log")
    assert read(log) == b"log"
    (tmp_path / "link").symlink_to(log)
    (tmp_path / "sub").symlink_to(tmp_path, target_is_directory=True)
    for bad in (tmp_path / "link", tmp_path / "sub/file", tmp_path / "../file", tmp_path):
        with pytest.raises((OSError, ValueError)):
            read(bad)


def test_water_cp_checks_ghost_basis_and_frame(tmp_path):
    ids = [55, 57, 58, 12, 13, 14]
    origin = dict(source="sample", step=17, time_ps=1.2, particle_ids=ids)
    roles = dict(dimer=origin, water=dict(particle_ids=ids[3:]))
    atoms = dict(zip(ids, [[s, [i, 0, 0]] for i, s in enumerate("OHHOHH")], strict=True))
    tagged = [[("ghost-" if i < 3 else "") + s, xyz] for i, (s, xyz) in enumerate(atoms.values())]
    model = dict(method="RKS", xc="pbe", basis="test")
    charges = [0, 0, 0, 8, 1, 1]
    req = dict(**origin, read_sha256="original", real_ids=ids[3:], ghost_ids=ids[:3],
               charges=charges, role="water", model=model,
               geometry=dict(atom=tagged, charge=0, spin=0, unit="Angstrom"))
    files = [tmp_path / s for s in ("input", "run", "scf")]
    shared = "grids dens level: 3\nSCF conv_tol = 1e-10\nnuclear repulsion = 9.0\n"
    sizes = "number of NR cGTOs = "
    logs = dict(dimer=sizes+"14", water=shared+sizes+"7")
    text = shared + sizes + """14
basis = test
method = RKS
XC functionals = pbe
[INPUT] num. electrons = 10
[INPUT] num. atoms = 6
[INPUT] charge = 0
[INPUT] spin (= nelec alpha-beta = 2S) = 0
[INPUT] Mole.unit = Angstrom
""" + "".join(f"[INPUT] {i+1} {s} {i} 0 0 AA\n" for i, (s, _) in enumerate(tagged))
    text += "converged SCF energy = -75.3\n"
    args = json.dumps(req)
    digest = skill["digest"]
    files[0].write_text(json.dumps(dict(args=[args], code="raise RuntimeError")))
    files[2].write_text(text)

    def verify(raw_hash="original", **patch):
        obs = dict(input_sha256=digest(args.encode()), sha256=digest(text.encode()), converged=True,
                   atom_charges=charges, nelectron=10, spin=0, ao_per_site=[5, 1, 1]*2, energy_ha=-75.3)
        stdout = json.dumps(obs | patch)
        result = dict(status="completed", stdout=stdout, stdout_sha256=digest(stdout.encode()), exit_code=0)
        files[1].write_text(json.dumps(dict(canonical_tool="local_run_python_env", status="ok", result=result)))
        return skill["ghost"](files, "water", raw_hash, roles, atoms, model, logs)

    assert verify()["energy_ha"] == -75.3
    for bad in (dict(raw_hash="other"), dict(nelectron=20), dict(atom_charges=[8, 1, 1]*2),
                dict(ao_per_site=[0, 0, 0, 5, 1, 1]), dict(energy_ha=-73), dict(converged=False)):
        with pytest.raises(ValueError):
            verify(**bad)
    files[2].write_text(text.replace("ghost-O", "O"))
    with pytest.raises(ValueError):
        verify()
