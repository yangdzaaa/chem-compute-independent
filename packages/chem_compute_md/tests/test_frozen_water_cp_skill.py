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


def test_cp_contrasts_never_fill_missing_frames_from_other_basis():
    compare = skill["_compare_rows"]

    def row(frame, basis, raw, cp):
        return dict(source="a"*64 + f":seed=7:segment=1:frame={frame}:topology=" + "b"*64,
                    model=dict(method="RKS", xc="pbe", basis=basis), joined_frame=frame,
                    center_ids=[6, 7, 8], water_ids=[9, 10, 11], grid_level="3", scf_tol="1e-10",
                    ordered_sites=[[i, s] for i, s in enumerate("OHHOHH", 6)],
                    step=4*frame, time_ps=0.5*frame, dimer_sha256=str(frame),
                    raw_kj_mol=raw, cp_status="observed", counterpoise_kj_mol=cp)

    a, b = row(2, "small", -8, -2), row(5, "small", -6, -4)
    c, d = row(2, "larger", -4, -3), row(5, "larger", -8, -6)
    out = compare([d, b, a, c])
    assert out["same_raw_frames_except_basis"]
    values = out["later_minus_earlier"]
    assert values["small"]["raw_delta_kj_mol"] == 2
    assert values["small"]["cp_delta_kj_mol"] == -2
    assert values["larger"]["raw_delta_kj_mol"] == -4
    assert values["larger"]["cp_delta_kj_mol"] == -3
    mixed = compare([a, d])
    assert not mixed["same_raw_frames_except_basis"]
    assert all("unavailable" in r for r in mixed["later_minus_earlier"].values())
    assert compare([a, b, d])["later_minus_earlier"]["small"] == values["small"]
    assert not compare([a, b, c, dict(d, dimer_sha256="other")])["same_raw_frames_except_basis"]
    partial = compare([c, dict(d, cp_status="unavailable")])["later_minus_earlier"]["larger"]
    assert "cp_delta_kj_mol" not in partial and partial["raw_delta_kj_mol"] == -4
    for bad in (a, dict(b, grid_level="5"), dict(b, model=dict(b["model"], xc="other")),
                dict(b, water_ids=[3, 4, 5]), dict(b, time_ps=a["time_ps"]),
                dict(b, source=b["source"].replace("seed=7", "seed=8"))):
        assert "unavailable" in compare([a, bad])["later_minus_earlier"]["small"]
