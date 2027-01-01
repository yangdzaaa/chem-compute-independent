"""Force, energy and spin evidence must come from the requested run and channel."""

import hashlib
from pathlib import Path

import pytest
from chem_compute_vasp.calculation_analysis import assess_directory
from chem_compute_vasp.diagnostic_trends import bounded_progress_trends
from chem_compute_vasp.electronic_native import parse_eigenval
from chem_compute_vasp.live_log import _cursor, observe_log
from chem_compute_vasp.monitor_convergence import _read_convergence, assess_monitor_convergence
from chem_compute_vasp.run_inspection import _live_metrics, _structure, inspect_job
from chem_compute_vasp.text_output import stream_outcar_summary

from chem_compute_vasp import calculation_analysis, checkpoint_probe

from .test_calculation_analysis import directory, outcar, spec
from .test_electronic_restart import wave
from .test_monitor_convergence import OUTCAR, POSCAR, write_run


def test_static_assessment_checks_only_the_collected_electronic_log(tmp_path):
    directory(tmp_path)
    (tmp_path / "INCAR").write_text("NSW=0\nIBRION=-1\nEDIFF=1e-6\nSIGMA=0.05\nISMEAR=0\n")
    path = tmp_path / "OSZICAR"
    log = "DAV: 1 -11 2e-7 -1e-7\n1 F= -11 E0= -10.5\n"
    xml = tmp_path / "vasprun.xml"
    frame = (
        '<modeling><parameters><i name="SIGMA">0.05</i><i name="ISMEAR">0</i></parameters>'
        '<calculation><scstep/><energy><i name="e_fr_energy">-11</i></energy></calculation></modeling>'
    )
    xml.write_text(frame)

    def assess():
        return assess_directory(tmp_path, spec(), stage="static", verify_oszicar=True)

    for changed, issue in (
        (log.replace("-11 E0", "-12 E0"), "oszicar_outcar_energy_mismatch"),
        (log + log, "static_oszicar_cycle_unverified"),
        (log.rstrip(), "oszicar_trailing_record_incomplete"),
        (log.replace("-1e-7", "1e-6"), "static_oszicar_ediff_not_satisfied"),
        (log.replace("DAV: 1", "DAV: 2"), "static_oszicar_electronic_step_mismatch"),
        (log + "DAV: 1 -11 0 0\n", "oszicar_newer_electronic_cycle_pending"),
    ):
        path.write_text(changed)
        assert issue in assess()["blockers"]
        assert assess_directory(tmp_path, spec(), stage="static")["status"] == "accepted"
    path.write_text(log)
    result = assess()
    assert result["status"] == "accepted", result["blockers"]
    assert result["electronic"]["oszicar_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    xml.write_text(frame.replace("<scstep/>", "<scstep/><scstep/>"))
    assert "static_vasprun_electronic_step_mismatch" in assess()["blockers"]
    xml.write_text(frame.replace("0.05", "0.10"))
    assert "static_vasprun_setting_mismatch:SIGMA" in assess()["blockers"]


def test_static_execution_checks_sampling_in_original_input_directory(tmp_path):
    root = directory(tmp_path)
    inputs = root / "inputs"
    inputs.mkdir()
    (root / "POSCAR").rename(inputs / "POSCAR")
    (inputs / "INCAR").write_text("NSW=0\nIBRION=-1\n")
    grid = "mesh\n0\nGamma\n3 3 3\n0 0 0\n"
    (root / "KPOINTS").write_text(grid)
    (root / "OUTCAR").write_text(
        " generate k-points for: 3 3 3\n k-points in reciprocal lattice and weights: Gamma\n"
        "0 0 0 0.5\n0.33333333 0 0 0.5\n\n" + outcar()
    )
    for requested in (grid.replace("3 3 3", "1 1 1"), grid.replace("0 0 0", "0.5 0 0"), grid):
        (inputs / "KPOINTS").write_text(requested)
        result = assess_directory(root, spec(), stage="static", input_directory=inputs)
        if requested != grid:
            assert "outcar_kpoints_mismatch" in result["blockers"]
        else:
            assert result["status"] == "accepted", result["blockers"]
            assert result["summary"]["static_kpoints"]["reciprocal_points_checked"] == 2


def test_static_execution_requires_the_same_mode_and_geometry_even_at_identical_energy(tmp_path):
    directory(tmp_path)
    (tmp_path / "INCAR").write_text("IBRION=-1\nNSW=0\nENCUT=350\n")
    header = "NSW = 0 number of steps for IOM\nIBRION = -1 ionic relax\nENCUT = 350 eV\n"
    log = tmp_path / "OUTCAR"
    log.write_text(header + outcar())
    xml = tmp_path / "vasprun.xml"
    settings = '<parameters><i name="NSW">0</i><i name="IBRION">-1</i><i name="ENCUT">350</i></parameters>'
    frame = (
        '<calculation><scstep/><energy><i name="e_fr_energy">-11</i></energy>'
        '<structure><crystal><varray name="basis"><v>10 0 0</v><v>0 10 0</v><v>0 0 10</v></varray>'
        '</crystal><varray name="positions"><v>0 0 0</v><v>1.1 0 0</v></varray></structure></calculation>'
    )
    xml.write_text(f"<modeling>{settings}{frame}</modeling>")

    def assess():
        return assess_directory(tmp_path, spec(), stage="static")

    good = assess()
    assert good["status"] == "accepted", good["blockers"]
    assert good["geometry"]["static_outcar_max_position_delta_ang"] == pytest.approx(0)
    assert "final_ionic_step" not in good["summary"]
    log.write_text(header.replace("= 0", "= 8").replace("-1", "2") + outcar())
    assert "static_outcar_setting_mismatch:NSW" in assess()["blockers"]
    log.write_text(header.replace("350", "380") + outcar())
    assert "static_outcar_setting_mismatch:ENCUT" in assess()["blockers"]
    log.write_text(header + outcar().replace("1 0 0 .04", "1.1 0 0 .04"))
    assert "static_final_force_geometry_mismatch" in assess()["blockers"]
    log.write_text(header + outcar())
    for changed, issue in (
        (settings + frame * 2, "static_vasprun_step_count_mismatch"),
        (settings.replace("-1", "2") + frame, "static_vasprun_setting_mismatch:IBRION"),
        (settings.replace("350", "300") + frame, "static_vasprun_setting_mismatch:ENCUT"),
        (settings.replace("ENCUT", "ENMAX").replace("350", "300") + frame, "static_vasprun_setting_mismatch:ENCUT"),
        (settings + frame.replace("1.1", "1.11"), "static_vasprun_geometry_mismatch"),
        (settings + frame.replace("10 0 0", "11 0 0"), "static_vasprun_cell_mismatch"),
    ):
        xml.write_text(f"<modeling>{changed}</modeling>")
        assert issue in assess()["blockers"]
    xml.write_text(f"<modeling>{settings}{frame}</modeling>")
    assert assess()["status"] == "accepted"


@pytest.mark.parametrize(("dy", "expected"), [(0, 0), (1, 0), (-1, 0), (0.01, 0.01 * 25.01**0.5)])
def test_skew_periodic_image_does_not_create_a_frozen_displacement(dy, expected):
    reference = "Si\n1\n10 0 0\n4.9 1 0\n0 0 15\nSi\n1\nSelective dynamics\nDirect\n0 0 0 T F F\n"
    current = reference.replace("0 0 0 T", f"0.49 {dy} 0 T")
    report = calculation_analysis.compare_geometry_text(reference, current, {})
    assert report["frozen_max_displacement_ang"] == pytest.approx(expected)
    assert report["blockers"] == (["frozen_parent_coordinates_changed"] if expected else [])


def test_static_monitor_checks_even_free_atoms_and_accepts_periodic_images(tmp_path):
    write_run(tmp_path)
    (tmp_path / "INCAR").write_text("IBRION=-1\nNSW=0\nEDIFF=1e-6\n")
    for x, status in ((.05, "changed"), (10, "intact")):
        (tmp_path / "CONTCAR").write_text(POSCAR.replace("0 0 1 T", f"{x} 0 1 T"))
        evidence = _read_convergence(str(tmp_path), [])
        structure = _structure(evidence["input_texts"], True, {})
        assert structure["status"] == status
        assessment = assess_monitor_convergence(evidence)
        if status == "changed":
            assert "static_input_geometry_mismatch" in assessment["blockers"]
        else:
            assert assessment["status"] == "converged"


def test_short_progress_cannot_reuse_pre_restart_force_and_iteration():
    previous = "vasp.6.2.1\n" + OUTCAR + "FORCES: max atom, RMS = 0.01 0.005\n"
    item = {
        "outcar_tail": previous + "vasp.6.2.1\n",
        "recent_outcar_forces": "FORCES: max atom, RMS = 0.01 0.005\n" * 4,
        "latest_outcar_iteration": "Iteration 10( 60)",
    }
    report = bounded_progress_trends(item)
    assert "max_force_ev_per_ang" not in report
    assert "outcar_ionic_step" not in report
    assert "force_trend" not in report


def test_restart_window_excludes_stale_summary_from_previous_segment(tmp_path):
    write_run(tmp_path)
    path = str(tmp_path)
    (tmp_path / "OUTCAR").write_text(OUTCAR + "vasp.6.2.1\n")
    native = _read_convergence(path, [], live=True)
    summary = {
        "job_id": "123", "workdir": path, "status": "running", "identity": "matched",
        "progress": {
            "raw_max_force_ev_per_ang": 3, "recent_max_forces_ev_per_ang": [3, 3],
            "outcar_ionic_step": 12, "scf_cap_reached": True, "outcar_electronic_step": 60,
            "force_trend": {"label": "flat"}, "force_source": "outcar_optimizer_summary",
        },
    }
    task = {
        "path_status": "observed", "resolved_workdir": path,
        "files": {"OUTCAR": {
            "path_status": "observed", "resolved_path": path + "/OUTCAR",
            "mtime_epoch_seconds": int(native["outcar_mtime"]), "size": native["outcar_size"],
        }},
    }
    row = inspect_job(summary, task, {"StartTime": "2023-11-14T22:13:19"}, native)
    assert row["evidence_level"] == "detailed"
    assert row["ionic"]["raw_fmax_ev_per_angstrom"] is None
    assert row["ionic"]["recent_fmax_ev_per_angstrom"] == []
    assert row["ionic"]["ionic_step"] is None
    assert row["scf"]["last_electronic_step"] is None
    assert row["classification"]["state"] == "running"


def test_outcar_replacement_while_reading_xml_is_not_accepted(tmp_path, monkeypatch):
    directory(tmp_path)
    (tmp_path / "vasprun.xml").write_text(
        '<modeling><calculation><energy><i name="e_fr_energy">-11.0</i></energy></calculation></modeling>'
    )
    scan = calculation_analysis.stream_vasprun_summary

    def during_scan(path):
        (tmp_path / "OUTCAR").write_text("vasp.6.2.1\n")
        return scan(path)

    monkeypatch.setattr(calculation_analysis, "stream_vasprun_summary", during_scan)
    result = assess_directory(tmp_path, spec())
    assert "scientific_output_changed_during_assessment" in result["blockers"]


def test_relaxation_monitor_recognizes_permitted_cell_changes_only(tmp_path):
    write_run(tmp_path)
    initial = POSCAR.replace("T T T", "T F F")
    (tmp_path / "POSCAR").write_text(initial)
    (tmp_path / "CONTCAR").write_text(initial.replace("10 0 0", "11 1 0"))
    fixed = _read_convergence(str(tmp_path), [])
    assert "structure_cell_changed" in assess_monitor_convergence(fixed)["blockers"]
    (tmp_path / "INCAR").write_text(fixed["input_texts"]["INCAR"].replace("ISIF=2", "ISIF=3"))
    incomplete = _read_convergence(str(tmp_path), [])
    assert incomplete["forces"]["active_max_force_ev_per_ang"] is None
    lattice = "direct lattice vectors  reciprocal lattice vectors\n11 1 0\n0 10 0\n0 0 10\n"
    (tmp_path / "OUTCAR").write_text(lattice + OUTCAR)
    observed = _read_convergence(str(tmp_path), [])
    assert _structure(observed["input_texts"], True, {})["status"] == "intact"
    assert assess_monitor_convergence(observed)["status"] == "converged"


def test_wavecar_requires_stable_single_run_dimensions(tmp_path):
    wave(tmp_path / "WAVECAR")
    path = tmp_path / "OUTCAR"
    path.write_text("vasp.6.2.1\nNKPTS=1 NBANDS=1\nvasp.6.2.1\n")
    with pytest.raises(ValueError, match="wavecar_outcar_multiple_runs"):
        checkpoint_probe.inspect_directory(str(tmp_path), ["WAVECAR"])
    path.rename(tmp_path / "archive")
    path.symlink_to("archive")
    with pytest.raises(ValueError, match="wavecar_outcar_missing_or_symlink"):
        checkpoint_probe.inspect_directory(str(tmp_path), ["WAVECAR"])


def test_empty_or_short_wavecar_reports_the_checkpoint_problem(tmp_path):
    path = tmp_path / "WAVECAR"
    path.touch()
    with pytest.raises(ValueError, match="checkpoint_empty"):
        checkpoint_probe.inspect_file(str(path), path.name)
    path.write_bytes(b"short")
    with pytest.raises(ValueError, match="wavecar_truncated"):
        checkpoint_probe.inspect_file(str(path), path.name)


def test_charge_probe_does_not_require_the_wavefunction_log(tmp_path):
    (tmp_path / "CHGCAR").write_text(POSCAR + "\n1 1 1\n2.0\n")
    assert checkpoint_probe.inspect_directory(str(tmp_path), ["CHGCAR"])["CHGCAR"]["grid"] == [1, 1, 1]


def test_assessment_observes_one_outcar_stream(tmp_path, monkeypatch):
    directory(tmp_path)
    path = tmp_path / "OUTCAR"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    reads = []
    original = Path.open

    def tracked(file, *args, **kwargs):
        if file == path:
            reads.append(file)
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked)
    result = assess_directory(tmp_path, spec())
    assert result["status"] == "accepted"
    assert result["summary"]["source_sha256"] == result["electronic"]["source"]["source_sha256"] == digest
    assert reads == [path]


@pytest.mark.parametrize("stage", ["static", "relax"])
def test_complete_restart_must_be_separated_before_qualification(tmp_path, stage):
    directory(tmp_path)
    log = "vasp.6.2.1\n" + outcar()
    (tmp_path / "OUTCAR").write_text(log + log)
    result = assess_directory(tmp_path, spec(), stage=stage)
    assert "outcar_multiple_run_headers" in result["blockers"]
    assert result["summary"]["complete_force_blocks"] == 1


@pytest.mark.parametrize("suffix", [
    "Iteration 2( 1)\naborting loop because EDIFF is reached\n",
    "free energy TOTEN = -999 eV\n",
])
def test_static_sigma_energy_cannot_survive_later_incomplete_result(tmp_path, suffix):
    directory(tmp_path)
    (tmp_path / "OUTCAR").write_text(outcar().replace("General timing", suffix + "General timing"))
    result = assess_directory(tmp_path, spec(), stage="static")
    assert result["electronic"]["energy_sigma0_ev"] is None
    assert "final_static_energy_missing_or_nonfinite" in result["blockers"]


def test_static_xml_free_energy_must_agree_with_outcar_toten(tmp_path):
    directory(tmp_path)
    xml = tmp_path / "vasprun.xml"
    template = '<modeling><calculation><energy><i name="e_fr_energy">{}</i></energy></calculation></modeling>'
    xml.write_text(template.format("-10.50"))
    result = assess_directory(tmp_path, spec(), stage="static")
    assert "static_final_vasprun_energy_mismatch" in result["blockers"]
    xml.write_text(template.format("-11.00000001"))
    assert assess_directory(tmp_path, spec(), stage="static")["status"] == "accepted"


def test_monitor_does_not_promote_an_appended_restart_header(tmp_path):
    write_run(tmp_path)
    (tmp_path / "OUTCAR").write_text("vasp.6.2.1\n" + OUTCAR + "vasp.6.2.1\n")
    result = assess_monitor_convergence(_read_convergence(str(tmp_path), []))
    assert result["status"] != "converged"
    assert "multiple_outcar_runs" in result["blockers"]


def test_partial_force_table_is_not_closed_by_accuracy_marker(tmp_path):
    write_run(tmp_path)
    path = tmp_path / "OUTCAR"
    path.write_text(OUTCAR.replace("0.01 0 0\n" + "-" * 62 + "\n", "0.01 0 0\n"))
    assert not stream_outcar_summary(path)["latest_force_block_complete"]
    result = assess_monitor_convergence(_read_convergence(str(tmp_path), []))
    assert "final_ionic_force_table_missing" in result["blockers"]


def test_variable_cell_suffix_requires_basis_for_projecting_mixed_flags():
    texts = {"POSCAR": POSCAR.replace("T T T", "T F F"), "INCAR": "ISIF=3\n"}
    first = _live_metrics(texts, OUTCAR)
    assert first["active_max_force_ev_per_ang"] is None
    assert first["max_force_ev_per_ang"] == 3
    basis = "direct lattice vectors  reciprocal lattice vectors\n0 10 0\n-10 0 0\n0 0 10\n"
    assert _live_metrics(texts, basis + OUTCAR)["active_max_force_ev_per_ang"] == 0
    assert _live_metrics({**texts, "INCAR": "ISIF=2"}, OUTCAR)["active_max_force_ev_per_ang"] == 0.01


def test_cached_mixed_projection_depends_on_input_cell_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    write_run(tmp_path)
    path = tmp_path / "OUTCAR"
    (tmp_path / "POSCAR").write_text(POSCAR.replace("T T T", "T F F"))
    assert observe_log(path, "OUTCAR", persistent_cursor=True)["active_max_force_ev_per_ang"] == 0.01
    _cursor.cache_clear()
    assert observe_log(path, "OUTCAR", persistent_cursor=True)["cursor_restored"]
    _cursor.cache_clear()
    (tmp_path / "INCAR").write_text("NSW=4; ISIF=3 ! variable cell\n")
    result = observe_log(path, "OUTCAR", persistent_cursor=True)
    assert not result["cursor_restored"]
    assert result["active_max_force_ev_per_ang"] is None
    assert stream_outcar_summary(path)["active_max_force_ev_per_ang"] is None
    assert observe_log(path, "OUTCAR", persistent_cursor=True)["bytes_read"] == 0


def test_no_same_spin_edge_pair_is_not_a_same_spin_gap(tmp_path):
    path = tmp_path / "EIGENVAL"
    path.write_text("1 1 1 2\n" + "header\n" * 4 + "1 1 1\n0 0 0 1\n1 -1 2 1 0\n")
    result = parse_eigenval(path)
    assert result["band_table_complete"]
    assert result["spin_band_gaps"] == {}
    assert result["fundamental_band_gap"] == 3
    assert result["band_gap"] is None


def test_variable_cell_projection_cannot_reuse_basis_from_cached_table(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    (tmp_path / "POSCAR").write_text(POSCAR.replace("T T T", "T F F"))
    (tmp_path / "INCAR").write_text("ISIF=3\n")
    path = tmp_path / "OUTCAR"
    basis = "direct lattice vectors  reciprocal lattice vectors\n0 10 0\n-10 0 0\n0 0 10\n"
    path.write_text(basis + OUTCAR.partition("reached required accuracy")[0])
    assert observe_log(path, "OUTCAR", persistent_cursor=True)["active_max_force_ev_per_ang"] == 0
    _cursor.cache_clear()
    with path.open("a") as out:
        out.write(OUTCAR.replace("Iteration 1", "Iteration 2"))
    result = observe_log(path, "OUTCAR", persistent_cursor=True)
    assert result["cursor_restored"]
    assert result["active_max_force_ev_per_ang"] is None
    assert result["max_force_ev_per_ang"] == stream_outcar_summary(path)["max_force_ev_per_ang"] == 3


def test_native_spacing_keeps_observations_separate_from_present_day_inputs(tmp_path):
    root = directory(tmp_path)
    (root / "INCAR").write_text("NSW=0\nIBRION=-1\nKSPACING=0.3\n")
    header = (
        " vasp.6.3.2\n INCAR:\n  KSPACING = 0.3\n\n Grid dimensions derived from KSPACING:\n"
        " generate k-points for: 3 3 3\n k-points NKPTS = 2\n"
        " k-points in reciprocal lattice and weights: read from INCAR\n0 0 0 0.5\n"
    )
    path = root / "OUTCAR"
    path.write_text(header + "0.33333333 0 0 0.5\n\n" + outcar())
    result = assess_directory(root, spec(), stage="static")
    measured = result["summary"]["static_kpoints"]
    assert measured["observed_source"] == "INCAR.KSPACING"
    assert measured["status"] == "consistent" and measured["reciprocal_points_checked"] == 2
    assert measured["input_prediction"]["mesh"] == measured["observed_mesh"] == [3, 3, 3]
    # Adding a matching explicit grid must not rewrite historical provenance.
    (root / "KPOINTS").write_text("mesh\n0\nGamma\n3 3 3\n0 0 0\n")
    changed = assess_directory(root, spec(), stage="static")
    assert "outcar_kpoints_mismatch" in changed["blockers"]
    assert changed["summary"]["static_kpoints"]["source_conflict"]
    assert changed["summary"]["static_kpoints"]["coordinates_match"]
    (root / "KPOINTS").rename(root / "archived")
    (root / "INCAR").write_text("NSW=0\nIBRION=-1\nKSPACING=0.24\n")
    adjusted = assess_directory(root, spec(), stage="static")["summary"]["static_kpoints"]
    assert adjusted["input_mesh"] == adjusted["observed_mesh"]
    assert adjusted["spacing_echo_conflict"] and adjusted["status"] == "mismatch"
    (root / "INCAR").write_text("KSPACING=0.3\n")

    def grid():
        return stream_outcar_summary(path, health_options={}, buffer_bytes=128)["trajectory_health"]["kpoints"]

    path.write_text(header)
    partial = grid()
    assert partial["status"] == "insufficient_evidence" and partial["reciprocal_points_read"] == 1
    assert partial["outcar_nkpts"] == 2 and not partial["coordinate_table_complete"]
    (root / "INCAR").rename(root / "input-not-retained")
    assert grid()["observed_mesh"] == [3] * 3 and grid()["input_source"] is None
    path.write_text(header + " vasp.6.3.2\n")
    assert grid()["observed_mesh"] is None and grid()["observed_source"] is None


def test_xml_generation_does_not_infer_sampling_source_from_default_parameters(tmp_path):
    from chem_compute_vasp.text_output import stream_vasprun_summary

    xml = tmp_path / "vasprun.xml"
    generation = ('<generation param="Gamma"><v name="divisions">4 4 1</v>'
                  '<v name="usershift">0.5 0 0</v></generation>')
    start = '<modeling><parameters><i name="KSPACING">0.5</i></parameters><kpoints>'
    end = '</kpoints></modeling>'
    xml.write_text(start + generation + end)
    grid = stream_vasprun_summary(xml, buffer_bytes=128)["kpoints_generation"]
    assert grid["observed_mesh"] == [4, 4, 1] and grid["usershift"] == [0.5, 0, 0]
    assert "observed_source" not in grid
    xml.write_text(start + generation * 2 + end)
    assert stream_vasprun_summary(xml)["kpoints_generation"]["status"] == "insufficient_evidence"
    xml.write_text(start + generation)
    assert "kpoints_generation" not in stream_vasprun_summary(xml)


def test_project_grid_comparison_uses_sealed_plan_not_siblings(tmp_path):
    from chem_compute_vasp.project_engine import VaspProjectEngine

    root = directory(tmp_path)
    (root / "INCAR").write_text("NSW=0\nIBRION=-1\nKSPACING=.3\n")
    header = (
        "Grid dimensions derived from KSPACING:\ngenerate k-points for: 3 3 3\n"
        "NKPTS = 1\nk-points in reciprocal lattice and weights: read from INCAR\n0 0 0 1\n\n"
    )
    (root / "OUTCAR").write_text(header + outcar())
    snapshot = {p.name: p.read_bytes() for p in root.iterdir()}
    prediction = dict(mesh=[3, 3, 3], centering="Gamma", shift=[0, 0, 0], kspacing_inv_angstrom=.3)
    check = {"incar_tags": {"NSW": 0, "KSPACING": .3}, "require_kspacing": True,
             "task_family_check": {"details": {"sampling_review": prediction}}}
    args = {"task_family": "static", "task_id": "sample", "_analysis_bytes": snapshot,
            "_project_preparation_plan": {"check": check}}
    (root / "KPOINTS").write_text("post-run\n0\nGamma\n4 4 4\n")
    engine = VaspProjectEngine(None)
    actual = engine.parse(root, args)["analysis_result"]["kpoints"]
    assert actual["comparison_basis"] == "prepared_plan" and actual["status"] == "consistent"
    prediction["mesh"] = [4, 4, 4]
    mismatch = engine.parse(root, args)["analysis_result"]
    assert "outcar_kpoints_mismatch" in mismatch["scientific_warnings"]
    assert mismatch["kpoints"]["observed_mesh"] == [3, 3, 3]
