from pathlib import Path

import pytest
from chem_compute_gaussian.project_engine import GaussianProjectEngine
from chem_compute_gaussian.recovery_geometry import RecoveryGeometry
from chem_compute_gaussian.toolkit import render_gaussian_input


def test_preview_without_queue_information_preserves_declared_state_and_input_errors():
    raw = (b"%nprocshared=1\n%mem=1GB\n#p UHF/STO-3G SP SCRF=(SMD,Solvent=Water)\n\n"
           b"H\n\n0 2\nH 0.0 0 0\n\n")
    result = GaussianProjectEngine(None).check({"h.gjf": raw}, {
        "resources": {"nodes": 1, "ntasks": 1, "mem": "1GB"},
    })
    assert "explicit_partition_required" in result["configuration_blockers"]
    assert "gaussian_cartesian_trailing_coordinate_requires_float" in result["blockers"]
    audit = result["input_audit"]
    assert (audit["charge"], audit["multiplicity"]) == (0, 2)
    assert audit["route_metadata"]["method"] == "UHF"
    assert audit["route_metadata"]["basis"] == "STO-3G"
    assert "SCRF=(SMD,Solvent=Water)" in audit["route_metadata"]["job_keywords"]
    assert not result["can_submit"]


@pytest.mark.parametrize(("state", "atom", "blocker"), [
    ("0 1", "H 0.0 0 0", "charge_multiplicity_electron_parity_mismatch"),
    ("0 4", "H 0.0 0 0", "charge_multiplicity_electron_parity_mismatch"),
    ("0 2", "Xx 0.0 0 0", "gaussian_unknown_element"),
    ("0 2", "H 1e400 0 0", "gaussian_nonfinite_coordinate"),
    ("0 2", "H 0.0 0.0 0.0", None),
    ("-1 1", "H 0.0 0.0 0.0", None),
    ("+1 2", "2 0.0 0.0 0.0", None),
    ("+1 1", "2 0.0 0 0", "charge_multiplicity_electron_parity_mismatch"),
    ("+1 1", "999 0.0 0 0", "gaussian_unknown_element"),
])
def test_single_job_checks_cartesian_charge_parity_and_finiteness(state, atom, blocker):
    text = f"%nprocshared=1\n%mem=1GB\n#p HF/STO-3G SP\n\natom\n\n{state}\n{atom}\n\n"
    result = GaussianProjectEngine(None).check({"atom.gjf": text.encode()}, {
        "resources": {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test",
                      "walltime": "00:05:00"},
    })
    if blocker:
        assert blocker in result["blockers"]
        assert blocker in result["input_audit"]["blockers"]
        assert result["input_audit"]["status"] == "BLOCK"
    assert result["can_submit"] is (blocker is None)


def test_numeric_title_is_not_the_cartesian_charge_and_atomic_numbers_keep_their_identity():
    from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter

    text = b"%nprocshared=1\n%mem=1GB\n#p UHF/STO-3G SP\n\n0 1\n\n+1 3\n8 0.0 0.0 0.0\n1 0.0 0.0 1.0\n\n"
    geometry = GaussianWorkbenchAdapter().read_structure("ion.gjf", text)
    assert geometry["symbols"] == ["O", "H"]
    assert geometry["metadata"]["charge"] == 1
    result = GaussianProjectEngine(None).check({"ion.gjf": text}, {
        "resources": {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test",
                      "walltime": "00:05:00"},
    })
    assert result["can_submit"], result["blockers"]


def test_single_job_tracks_custom_checkpoint_for_collection_and_protection():
    engine = GaussianProjectEngine(None)
    text = b"%chk=result.chk\n%nprocshared=1\n%mem=1GB\n#p UHF/STO-3G SP\n\nH\n\n0 2\nH 0.0 0.0 0.0\n\n"
    args = {"resources": {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test",
                          "walltime": "00:05:00"}}
    result = engine.check({"h.gjf": text}, args)
    assert result["can_submit"]
    names = engine.output_names({"input_file": "h.gjf", "_project_preparation_plan": {"check": result}})
    assert "result.chk" in names and "h.log" in names
    conflict = engine.check({"h.gjf": text, "result.chk": b"prior"}, args)
    assert "gaussian_new_checkpoint_conflicts_with_staged_file" in conflict["blockers"]


def test_remote_logs_follow_the_script_and_only_the_bound_slurm_job():
    engine = GaussianProjectEngine(None)
    args = {"input_file": "ion.gjf", "backend": "remote", "job_ids": ["34567"]}
    assert engine.log_names(args) == ["ion.log", "ion.34567.out", "ion.34567.err"]
    assert set(engine.log_names(args)) <= set(engine.output_names(args))
    assert "ion.34568.err" not in engine.output_names(args)
    assert engine.log_names({**args, "backend": "local"}) == ["ion.log", "stdout", "stderr"]
    assert engine.log_names({**args, "job_ids": ["../unknown"]}) == ["ion.log", "stdout", "stderr"]


def test_malformed_resources_return_structured_configuration_errors():
    text = b"# HF/STO-3G\n\nHydrogen\n\n0 2\nH 0.0 0 0\n\n"
    result = GaussianProjectEngine(None).check({"h.gjf": text}, {"resources": ["invalid"]})
    assert not result["can_submit"] and "resources_object_required" in result["configuration_blockers"]


def test_kilobyte_memory_never_turns_into_zero_or_matches_a_different_request():
    engine = GaussianProjectEngine(None)
    args = {"input_file": "h.gjf", "remote_workdir": "/test/h",
            "resources": {"nodes": 1, "ntasks": 1, "partition": "test", "walltime": "00:01:00",
                          "mem": "512KB"}}
    assert "#SBATCH --mem=512K\n" in engine.script(args)
    args["resources"]["mem"] = "1048577K"
    text = b"%mem=1GB\n%nprocshared=1\n# HF/STO-3G\n\nHydrogen\n\n0 2\nH 0.0 0 0\n\n"
    assert "link0_memory_mismatch" in engine.check({"h.gjf": text}, args)["blockers"]


@pytest.mark.parametrize("exclusive", [True, False])
def test_gaussian_single_job_preserves_scheduler_options(exclusive):
    resources = {"nodes": 1, "ntasks": 2, "mem": "1GB", "partition": "test",
                 "walltime": "1-01:00:00", "exclusive": exclusive}
    script = GaussianProjectEngine(None).script({
        "input_file": "oh.gjf", "resources": resources, "remote_workdir": "/scratch/oh",
        "job_name": "oh_freq",
    })
    assert script.count("#SBATCH --exclusive\n") == int(exclusive)
    assert "#SBATCH --time=1-01:00:00\n" in script
    assert "#SBATCH --job-name=oh_freq\n" in script
    assert "#SBATCH --cpus-per-task=2\n" in script
    assert "oh.log" in script


def test_link1_steps_own_their_resources_and_share_only_the_generated_checkpoint():
    from chem_compute_gaussian.toolkit import audit_input_text

    header = "%chk=oh.chk\n%mem=1GB\n%nprocshared=1\n"
    first = header + "#p UHF/STO-3G Opt\n\nOH\n\n0 2\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97"
    second = header + "#p UHF/STO-3G Freq\n Geom=AllCheck Guess=Read"
    rendered = render_gaussian_input("link1", {"sections": [first, second]})
    assert rendered.text == first + "\n\n--Link1--\n" + second + "\n\n"
    assert rendered.route == ""
    engine = GaussianProjectEngine(None)

    def check(text, **extra):
        return engine.check(
            {"oh.gjf": text.encode(), **extra},
            {"resources": {"nodes": 1, "ntasks": 1, "mem": "1GB", "partition": "test",
                           "walltime": "00:05:00"}},
        )

    text = rendered.text
    assert check(text)["can_submit"]
    assert check(text.replace("\n", "\r\n"))["can_submit"]
    assert not check(text, **{"oh.chk": b"unrelated"})["can_submit"]
    assert not check(text.replace("oh.chk", "../other.chk"))["can_submit"]
    for original, replacement, reason in (
        ("oh.chk", "wrong.chk", "gaussian_link1_checkpoint_not_produced_by_previous_step"),
        ("1GB", "2GB", "link0_memory_mismatch"),
        ("shared=1", "shared=2", "link0_cpu_mismatch"),
        ("%mem", "%mem=1GB\n%mem", "invalid_or_duplicate_link0"),
        ("Freq", "Freq External=other", "project_external_or_restart_input_requires_specialized_path"),
    ):
        assert reason in check(text.replace(second, second.replace(original, replacement)))["blockers"]
    assert "gaussian_link1_step_missing_blank_line" in audit_input_text({"text": text[:-1]})["blockers"]
    assert "route_missing" in audit_input_text({"text": text + "--Link1--\n"})["blockers"]


def test_generic_geometry_from_checkpoint_requires_only_the_correct_state_fields():
    from chem_compute_gaussian.toolkit import audit_charge_multiplicity

    route = "#p UHF/STO-3G Geom=Checkpoint"
    args = dict(route=route, charge=0, multiplicity=2, title="OH")
    assert render_gaussian_input("freq", args).text.endswith("\n\nOH\n\n0 2\n\n")
    with pytest.raises(ValueError, match="explicit_charge"):
        render_gaussian_input("freq", {"route": route})
    with pytest.raises(ValueError, match="conflicts_with_coordinates"):
        render_gaussian_input("freq", dict(args, coordinates="O 0.0 0.0 0.0"))
    route = "#p UHF/STO-3G Freq Geom=AllCheck"
    assert render_gaussian_input("freq", {"route": route}).text == route + "\n\n"
    assert "invalid_multiplicity" in audit_charge_multiplicity({"multiplicity": 0})["blockers"]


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


@pytest.mark.parametrize(("distance", "append", "reason"), [
    ("0.8", False, "gaussian_initial_coordinates_input_mismatch"),
    ("0.74", True, "gaussian_final_geometry_multiple_jobs"),
])
def test_recovery_checks_first_geometry_and_invocation(tmp_path, distance, append, reason):
    source = (Path(__file__).resolve().parents[2]
              / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log")
    output = tmp_path / "h2.log"
    output.write_bytes(source.read_bytes() * (2 if append else 1))
    inp = f"#p HF/STO-3G Opt Freq\n\nH2\n\n0 1\nH 0 0 0\nH 0 0 {distance}\n\n".encode()
    with pytest.raises(ValueError, match=reason):
        GaussianProjectEngine(None).final_geometry_inputs(
            {"h2.gjf": inp}, output, {"input_file": "h2.gjf"}
        )


def test_internal_frequency_step_must_start_at_optimized_geometry(tmp_path):
    source = (Path(__file__).resolve().parents[2]
              / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log")
    step, marker, freq = source.read_text().rpartition("Link1:  Proceeding")
    assert marker and freq.count("0.726118\n") == 1
    output = tmp_path / "h2.log"
    output.write_text(step + marker + freq.replace("0.726118\n", "0.826118\n"))
    inp = b"#p HF/STO-3G Opt Freq\n\nH2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n"
    with pytest.raises(ValueError, match="gaussian_recovery_checkpoint_geometry_mismatch"):
        GaussianProjectEngine(None).final_geometry_inputs(
            {"h2.gjf": inp}, output, {"input_file": "h2.gjf"}
        )


def test_standard_orientation_allows_rotation_but_not_mirror_or_damaged_frame():
    original = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    rotated = [[1, 1, 1], [1, 2, 1], [0, 1, 1], [1, 1, 2]]
    header = "Standard orientation:\n-----\nCenter Atomic Coordinates (Angstroms)\nNumber Type X Y Z\n-----\n"
    rows = "1 6 0 1 1 1\n2 1 0 1 2 1\n3 9 0 0 1 1\n4 17 0 1 1 2\n"

    def scan(body):
        binding = RecoveryGeometry({"symbols": ["C", "H", "F", "Cl"], "positions": original})
        for line in (header + body).splitlines():
            binding.consume(line, boundary=False)
        return binding

    valid = scan(rows + "-----")
    valid.verify(rotated)
    with pytest.raises(ValueError, match="readback_mismatch"):
        valid.verify([*rotated[:3], [1, 1, 0]])
    with pytest.raises(ValueError, match="initial_coordinates_input_mismatch"):
        scan(rows.replace("1 1 2", "1 1 0") + "-----").verify(rotated)
    for bad in (rows, rows + "-----\n" + header, rows.split("4 17")[0] + "-----",
                rows.replace("4 17", "3 17"), rows.replace("1 1 2", "1 1 nan")):
        with pytest.raises(ValueError, match="gaussian_recovery_orientation"):
            scan(bad).verify(rotated)
    for table, reason in ((header, "multiple_jobs"),
                          (header.replace("Angstroms", "Bohr"), "orientation_invalid")):
        binding = scan(rows + "-----")
        binding.consume("Link1: Proceeding to internal job step number 2.", boundary=True)
        for line in (table + rows + "-----").splitlines():
            binding.consume(line, boundary=False)
        with pytest.raises(ValueError, match=reason):
            binding.verify(rotated)


def test_recovery_excludes_appended_geometry_after_termination(tmp_path):
    source = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
    )
    output = tmp_path / "h2.log"
    output.write_text(source.read_text() + "\n Standard orientation:\n")
    inp = b"#p hf/sto-3g sp\n\nH2\n\n0 1\nH 0 0 0\nH 0 0 0.8\n\n"
    with pytest.raises(ValueError, match="ambiguous_restart_after_termination"):
        GaussianProjectEngine(None).final_geometry_inputs(
            {"h2.gjf": inp}, output, {"input_file": "h2.gjf"}
        )
