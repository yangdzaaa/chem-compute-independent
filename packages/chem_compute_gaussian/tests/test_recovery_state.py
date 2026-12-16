from pathlib import Path

import pytest
from chem_compute_gaussian.project_engine import GaussianProjectEngine
from chem_compute_gaussian.toolkit import render_gaussian_input


def test_checkpoint_continuation_stages_previous_chk_and_protects_destination(tmp_path):
    engine = GaussianProjectEngine(None)
    arguments = {
        "project_root": str(tmp_path),
        "input_path": "freq.gjf",
        "remote_workdir": "/scratch/test/freq",
        "resources": {"nodes": 1, "ntasks": 2, "mem": "1GB", "partition": "test", "walltime": "00:05:00"},
    }
    rendered = render_gaussian_input("checkpoint_freq", {
        "old_checkpoint": "opt.chk", "checkpoint": "freq.chk", "memory": "1GB",
        "nprocshared": 2, "method": "PBE0", "basis": "def2-SVP",
    })
    assert rendered.text.endswith("Freq Geom=AllCheck Guess=Read\n\n")
    assert rendered.text.startswith("%oldchk=opt.chk\n%chk=freq.chk\n")
    (tmp_path / "freq.gjf").write_text(rendered.text)
    (tmp_path / "opt.chk").write_bytes(b"synthetic-checkpoint")
    files = engine.sources(arguments)
    assert set(files) == {"freq.gjf", "opt.chk"}
    staged = {key: path.read_bytes() for key, path in files.items()}
    audit = engine.check(staged, arguments)
    assert audit["can_submit"], audit
    assert audit["slurm_script_sha256"]
    assert audit["input_audit"]["checkpoint_state_evidence"] == "requires_output_verification"
    preview = engine.check(staged, {key: value for key, value in arguments.items() if key != "remote_workdir"})
    assert preview["blockers"] == [] and preview["slurm_script_sha256"] is None
    assert not engine.check({**staged, "freq.chk": b"collision"}, arguments)["can_submit"]
    assert not engine.check({"freq.gjf": staged["freq.gjf"], "opt.chk": b""}, arguments)["can_submit"]


def test_geom_check_preserves_explicit_state_and_allcheck_rejects_override():
    args = {"old_checkpoint": "old.chk", "checkpoint": "new.chk", "charge": 1, "multiplicity": 2}
    with pytest.raises(ValueError, match="geom_allcheck_inherits_charge_and_multiplicity"):
        render_gaussian_input("checkpoint_restart", args)
    rendered = render_gaussian_input("checkpoint_restart", dict(args, route="#p UB3LYP/ChkBasis Geom=Check Guess=Read Opt"))
    assert rendered.text.endswith("\n1 2\n\n")


@pytest.mark.parametrize(("state", "field"), [("1 2", "charge"), ("0 3", "multiplicity")])
def test_collected_h2_singlet_cannot_restart_different_state(state, field):
    path = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
    )
    inp = f"#p hf/sto-3g sp\n\nH2\n\n{state}\nH 0 0 0\nH 0 0 0.8\n\n".encode()
    with pytest.raises(ValueError, match=f"gaussian_final_geometry_{field}_mismatch"):
        GaussianProjectEngine(None).final_geometry_inputs(
            {"h2.gjf": inp}, path, {"input_file": "h2.gjf"}
        )
