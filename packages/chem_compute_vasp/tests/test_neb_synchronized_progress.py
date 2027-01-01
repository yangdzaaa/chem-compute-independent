"""NEB monitoring must never splice different frames or scheduler attempts."""

import pytest
from chem_compute_vasp.neb_band import diagnose_band
from chem_compute_vasp.neb_band_reader import read_band
from chem_compute_vasp.neb_barrier_qualification import qualify_vasp_neb_barrier
from chem_compute_vasp.neb_progress import advancement, image_progress, summarize_band

from .test_neb_band import band as band
from .test_neb_barrier_qualification import _request

PERP = " NEB: forces: par spring, perp REAL, dneb   0.11 0.22 0.33\n"
OSZ = " 1 F= -2.0 E0= -2.0\n 2 F= -1.0 E0= -1.0\n"


def frame(step, energy, perp=PERP):
    return (
        f"Iteration {step}( 10)\n POSITION TOTAL-FORCE\n ---\n 0 0 0 1 0 0\n ---\n"
        f"free energy TOTEN = {energy} eV\n energy(sigma->0) = {energy}\n"
        f" NEB: Tangent\n{perp} FORCES: max atom, RMS 0.07 0.01\n"
    )


def read(out, osz=OSZ):
    return image_progress("01", {"OSZICAR": osz, "OUTCAR": out}, False)


@pytest.mark.parametrize("last", ["", PERP + PERP, PERP.replace("0.22", "-0.22"),
                                   PERP.replace("0.22", "0.25E+"), PERP.split("0.33")[0] + "\n"])
def test_perpendicular_is_local_to_the_completed_step(last):
    out = frame(1, -2) + frame(2, -1, last)
    row = read(out)
    assert row["perpendicular_force_ev_per_ang"] is None
    assert row["neb_optimizer_max_force_ev_per_ang"] == .07
    assert row["energy_ev"] == -1
    assert read(frame(2, -1))["perpendicular_force_ev_per_ang"] == .22


@pytest.mark.parametrize("tail", [
    frame(1, -1), frame(2, -3), frame(2, -1).replace("TOTEN", "other"),
    frame(2, -1).replace("Iteration 2( 10)", ""), frame(2, -1) + frame(2, -1),
    frame(2, -1).replace("sigma->0) = -1", "sigma->0) = -9"),
])
def test_both_forces_require_one_matching_step(tail):
    row = read(tail)
    assert row["perpendicular_force_ev_per_ang"] is None
    assert row["neb_optimizer_max_force_ev_per_ang"] is None


def test_torn_or_restarted_footer_cannot_supply_the_previous_energy():
    for osz in (OSZ.rstrip(), OSZ + " 3 F= -0.5 E0= -0.", OSZ + " 3 F= ****\n"):
        row = read(frame(2, -1), osz)
        assert row["energy_ev"] is row["completed_ionic_steps"] is None
        assert row["perpendicular_force_ev_per_ang"] is None
    row = read(frame(2, -1) + "vasp.6.4.3\n Iteration 1( 2)\n")
    assert row["ionic_step"] == 1 and row["electronic_step"] == 2
    assert row["energy_ev"] is None


def sample(count, scf, stamp=1):
    return dict(job_id="17", allocation_epoch="a", observed_at_ns=stamp, image_sequence_verified=True,
                intermediate_count=count, images=[
                    image_progress(f"{i:02d}", {"OSZICAR": f"DAV: {scf} -10 0 0\n"}, False)
                    for i in range(1, count+1)
                ])


@pytest.mark.parametrize("count", [1, 8, 16, 32])
def test_scf_advance_requires_comparable_observations(count):
    old = sample(count, 2)
    new = sample(count, 4, 2)
    assert advancement(old, new)["all_advanced"]
    for changes in (dict(job_id="18"), dict(allocation_epoch="b"), dict(observed_at_ns=1),
                    dict(observed_at_ns=0), dict(intermediate_count=count + 1),
                    dict(images=new["images"] * 2), dict(images=list(reversed(new["images"]))) if count > 1
                    else dict(image_sequence_verified=False)):
        assert not advancement(old, {**new, **changes})["all_advanced"]
    old["images"][0]["errors"] = ["incomplete"]
    assert not advancement(old, new)["all_advanced"]


def test_unknown_image_or_malformed_counters_cannot_prove_advancement():
    old = sample(1, 2)
    new = sample(1, 4, 2)
    assert not advancement(old, {**new, "intermediate_count": True})["all_advanced"]
    for change in (dict(started=None), dict(started=1), dict(ionic_step=True)):
        changed = {**new, "images": [{**new["images"][0], **change}]}
        assert not advancement(old, changed)["all_advanced"]


def test_mixed_incomplete_and_duplicate_images_do_not_supply_band_summary():
    one = read(frame(2, -1))
    two = {**one, "image_id": "02"}
    assert summarize_band([one, two])["max_optimizer_force_ev_per_ang"] == .07
    for other in (one, {**two, "errors": ["incomplete"]}, {**two, "image_id": "03"},
                  {**two, "completed_ionic_steps": 1}):
        result = summarize_band([one, other])
        assert "max_optimizer_force_ev_per_ang" not in result
        assert "highest_internal_images" not in result


def test_duplicate_or_torn_force_table_invalidates_only_its_step(band):
    path = band / "01/OUTCAR"
    text = path.read_text().partition(" Iteration 3")[0]
    path.write_text(text + " POSITION TOTAL-FORCE\n")
    result = diagnose_band(read_band(str(band)))
    assert result["force_ratio"] is None
    assert result["images"][0]["energy_ev"] == -2
    assert result["images"][1]["optimizer_max_ev_per_ang"] == .05


def test_unconverged_path_has_no_barriers():
    result = qualify_vasp_neb_barrier(_request(path_gate_force=.2))
    assert result.gate.blockers
    assert result.forward_barrier_ev is result.reverse_barrier_ev is result.transition_image_id is None
    assert len(result.absolute_energies_ev) == 3
    good = qualify_vasp_neb_barrier(_request())
    assert good.forward_barrier_ev == pytest.approx(.8)
    assert good.reverse_barrier_ev == pytest.approx(.6)


@pytest.mark.parametrize("error", ["pending", "wrong_position", "energy", "restarted"])
def test_restart_uses_current_terminal_coordinates_only(band, error):
    from chem_compute_vasp.neb_band import restart_path

    folder = band / "01"
    path = folder / "OUTCAR"
    end = frame(2, -2).replace("0 0 0 1 0 0\n ---", "2.10000 0 0 0 0 0\n8 8 8 0 0 0\n ---\n total drift: 0 0 0")
    text = end + "General timing and accounting informations\n"
    path.write_text(text)
    restart_path(read_band(band, restart=True), 2)
    if error == "pending":
        with (folder / "OSZICAR").open("a") as f:
            f.write("DAV: 1 -2\n")
    elif error == "wrong_position":
        path.write_text(text.replace("2.10000", "2.10002"))
    elif error == "energy":
        path.write_text(text.replace("TOTEN = -2", "TOTEN = -1"))
    else:
        path.write_text(text + "vasp.6.4.3\nIteration 1( 1)\n")
    with pytest.raises(ValueError, match="neb_restart"):
        restart_path(read_band(band, restart=True), 2)


@pytest.mark.parametrize("case", ["high", "mixed", "missing", "duplicate", "tangent"])
def test_project_gate_checks_observed_optimizer_and_tangent(tmp_path, case):
    from . import test_neb_project_qualification as fixture

    root = fixture._write_project(tmp_path)
    out = root / "01/OUTCAR"
    text = out.read_text().replace(" POSITION", " Iteration 7( 1)\n POSITION")
    projection = " NEB: projections on to tangent (spring, REAL) 0.01 0.02\n"
    summary = " FORCES: max atom, RMS 0.015 0.01\n"
    if case == "high":
        summary = summary.replace("0.015", "0.33")
    if case == "missing":
        summary = ""
    if case == "tangent":
        projection = projection.replace("0.02", "0.04")
    if case == "mixed":
        text = text.replace("Iteration 7", "Iteration 8")
    if case == "duplicate":
        text += text[text.index(" POSITION"):]
    out.write_text(text + projection + summary)
    context = fixture._context(root)
    result = fixture.VaspNebProjectQualificationService(
        project_root=tmp_path, authority=fixture._Authority(context, fixture._path_evidence()),
        analyzer=fixture._Analyzer(),
    ).qualify(fixture._TASK_REF)
    assert result.status != "internal_review_candidate"
    if result.qualification:
        assert result.qualification.forward_barrier_ev is None
        assert result.qualification.reverse_barrier_ev is None


@pytest.mark.parametrize("case", ["extra", "duplicate_tag", "skew"])
def test_continuation_preview_requires_exact_image_set_and_consistent_logs(tmp_path, case):
    from . import test_neb_continuation_staging as staging

    root = staging._continuation_root(tmp_path)
    if case == "extra":
        (root / "04").mkdir()
    elif case == "duplicate_tag":
        with (root / "INCAR").open("a") as f:
            f.write("IMAGES=2\n")
    else:
        for i in (1, 2):
            (root / f"{i:02d}/OSZICAR").write_text(f"{i} F= -1 E0= -1\n")
    with pytest.raises(staging.VaspNebContinuationStagingError, match="continuation_"):
        staging.VaspNebContinuationStagingService().plan(staging._request(root, tmp_path))


@pytest.mark.parametrize("ids", [("00", "01", "1"), ("00", "02", "03"), ("00", "02", "01")])
def test_even_consistently_reissued_evidence_cannot_qualify_a_wrong_image_sequence(monkeypatch, ids):
    from . import test_neb_barrier_qualification as fixture

    path = fixture._path_evidence().model_dump(mode="python", exclude={"content_sha256", "evidence_id"})
    monkeypatch.setattr(fixture, "IMAGE_IDS", ids)
    path["image_ids"] = ids
    for metric, image_id in zip(path["image_metrics"], ids, strict=True):
        metric["image_id"] = image_id
    for j, step in enumerate(path["adjacent_steps"]):
        step.update(from_image_id=ids[j], to_image_id=ids[j+1])
    evidence = fixture.VaspNebPathEvidence.issue(**path)
    result = qualify_vasp_neb_barrier(_request(path_evidence=evidence))
    assert "observation_image_sequence_invalid" in result.gate.blockers
    assert result.forward_barrier_ev is result.reverse_barrier_ev is result.transition_image_id is None


def test_newer_complete_outcar_cannot_be_hidden_by_a_stale_oszicar(band):
    row = read(frame(2, -1) + frame(3, -1))
    assert row["neb_optimizer_max_force_ev_per_ang"] is row["perpendicular_force_ev_per_ang"] is None
    assert "oszicar_outcar_step_mismatch" in row["errors"]
    assert row["energy_ev"] == -1
    assert read(frame(2, -1) + " Iteration 3( 1)\n")["neb_optimizer_max_force_ev_per_ang"] == .07
    for index in ("01", "02"):
        path = band / index / "OUTCAR"
        path.write_text(path.read_text().partition(" Iteration 3")[0] + frame(3, -2))
    diag = diagnose_band(read_band(band))
    assert diag["max_optimizer_force_ev_per_ang"] is None
    assert all(row["energy_ev"] == -2 for row in diag["images"])


def test_advancement_rejects_inconsistent_nested_identity_or_malformed_snapshots():
    old = sample(2, 1)
    new = sample(2, 2, 2)
    old["images"][0]["job_id"] = "17"
    new["images"][0]["job_id"] = "19"
    assert not advancement(old, new)["all_advanced"]
    for rows in (None, [None], "01"):
        assert not advancement(old, {**new, "images": rows})["all_advanced"]


@pytest.mark.parametrize("fault", ["short", "long", "symlink", "incar"])
def test_image_alias_or_conflicting_declaration_cannot_yield_a_sampled_peak(tmp_path, fault):
    from chem_compute_vasp.neb_image_review import image_sequence
    from chem_compute_vasp.neb_profile import sampled_neb_profile

    for name in ("00", "01", "02"):
        (tmp_path / name).mkdir()
    (tmp_path / "neb.dat").write_text("0 0\n1 0.8\n2 0.2\n")
    (tmp_path / "INCAR").write_text("IMAGES=1\n")
    _, normal = sampled_neb_profile(tmp_path, require_incar=True)
    assert normal["barrier"] == .8 and normal["reverse_barrier"] == pytest.approx(.6)
    if fault == "incar":
        (tmp_path / "INCAR").write_text("IMAGES=2; IMAGES=1\n")
    else:
        if fault == "symlink":
            (tmp_path / "01").rename(tmp_path / "old")
            (tmp_path / "01").symlink_to(tmp_path / "old")
        else:
            (tmp_path / ("1" if fault == "short" else "0001")).mkdir()
        assert image_sequence(tmp_path, "1")[2]
    dirs, damaged = sampled_neb_profile(tmp_path, require_incar=True)
    assert not any(d.is_symlink() for d in dirs)
    assert damaged["parser_blockers"] and damaged["barrier"] is damaged["reverse_barrier"] is None
    assert len(damaged["neb_dat"]["points"]) == 3


def test_eight_image_recovery_preserves_thirteen_identities_and_never_reads_a_potential(tmp_path):
    from hashlib import sha256

    from chem_compute_vasp.calculation_analysis import incar_values
    from chem_compute_vasp.neb_runtime import retry_inputs

    from . import test_neb_candidate_path as fixture

    request = fixture._request().model_copy(update={"intermediate_image_count": 8})
    band = fixture.build_neb_candidate_path(request, fixture.interpolate_neb_candidates(request))
    images = fixture.review_neb_candidate_path(band)["images"]
    files = {image["image_id"] + "/POSCAR": image["poscar_content"].encode() for image in images}
    files["POSCAR"] = files["00/POSCAR"]
    files["INCAR"] = b"IMAGES = 8\nENCUT = 450\nEDIFF=1E-6\nEDIFFG=-0.02\n"
    files["KPOINTS"] = b"Gamma\n0\nGamma\n1 1 1\n0 0 0\n"
    for name, raw in files.items():
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(raw)
    identity = {name: {"sha256": sha256(raw).hexdigest()} for name, raw in files.items()}
    identity["POTCAR"] = {"sha256": "b"*64}
    record = {"input_identity": identity, "context": {"neb_path": band.model_dump(mode="json")}}
    contents, changes, count = retry_inputs(tmp_path, record, "combined")
    assert changes == {"LSCALAPACK": ".FALSE.", "stack_limit": "unlimited"} and count == 8
    assert incar_values(contents["INCAR"].decode()) == {
        **incar_values(files["INCAR"].decode()), "LSCALAPACK": ".FALSE.",
    }
    assert not (tmp_path / "POTCAR").exists()
    actual = {name: {"sha256": sha256(raw).hexdigest()} for name, raw in contents.items() if name != "INCAR"}
    assert len(actual) == 12 and "POTCAR" not in contents
    assert {**actual, "POTCAR": identity["POTCAR"]} == {k: v for k, v in identity.items() if k != "INCAR"}
    (tmp_path / "08/POSCAR").write_bytes(files["09/POSCAR"])
    with pytest.raises(ValueError, match="neb_parent_input_changed"):
        retry_inputs(tmp_path, record, "combined")


def test_partial_footer_or_new_cga_cycle_does_not_validate_the_prior_frame(band):
    from chem_compute_vasp.neb_observation import _parse_latest_oszicar

    assert _parse_latest_oszicar(OSZ + "CGA: 1 -2\n")[3]
    for suffix in (" 3 F", " 3 F "):
        assert read(frame(2, -1), OSZ + suffix)["energy_ev"] is None
    osz = band / "02/OSZICAR"
    osz.write_text(osz.read_text() + " 3 F")
    with pytest.raises(ValueError, match="neb_ionic_summary_missing"):
        read_band(band, restart=True)


@pytest.mark.parametrize("tail", [
    " Iteration 3( 1)\n", " POSITION TOTAL-FORCE\n", PERP, " FORCES: max atom, RMS 0.07 0.01\n",
])
def test_force_trace_does_not_promote_the_last_good_pair(tail):
    from chem_compute_vasp.neb_review import BandTrace

    trace = BandTrace()
    for line in (frame(1, -2) + frame(2, -1) + tail).splitlines(keepends=True):
        trace.consume(line)
    report = trace.summary()
    assert report["latest_perpendicular_and_optimizer_ev_per_ang"] == [None, None]
    assert report["recent_perpendicular_and_optimizer_ev_per_ang"] == [[.22, .07]] * (
        2 if "Iteration" in tail else 1
    )
    assert report["recent_force_ionic_steps"] == ([1, 2] if "Iteration" in tail else [1])
    for line in (" vasp.6.2.1\n" + frame(1, -1, "")).splitlines(keepends=True):
        trace.consume(line)
    restart = trace.summary()
    assert restart["recent_perpendicular_and_optimizer_ev_per_ang"] == []
    assert restart["latest_perpendicular_and_optimizer_ev_per_ang"] == [None, .07]
    assert restart["latest_ionic_step"] == 1


def test_all_fatal_markers_survive_bounded_scanning(tmp_path):
    from chem_compute_vasp.neb_observation import _fatal_markers, scan_local_outcar

    file = tmp_path / "OUTCAR"
    cases = ("ZBRENT: fatal error", "ERROR EDDDAV", "ERROR EDDRMM", "VERY BAD NEWS!",
             "BRMIX: very serious problems", "call to ZHEGV failed", "internal error in subroutine",
             "segmentation fault", "SIGSEGV", "wall time limit exceeded", "walltime exceeded",
             "out of memory", "OOM", "cannot allocate memory", "MPI_ABORT", "mpirun noticed", "forrtl: severe")
    for case in cases:
        markers = _fatal_markers(case.swapcase())
        assert len(markers) == 1
        file.write_text(case.swapcase() + "\n" + " 1 2 3\n" * 80)
        _, scan = scan_local_outcar(file, file.stat().st_size, 128)
        assert scan and scan.fatal_markers == markers
    file.write_text(" " * 122 + "ERROR\nEDDDAV\n" + " 0\n" * 60)
    _, scan = scan_local_outcar(file, file.stat().st_size, 128)
    assert scan and scan.fatal_markers == ("edddav_error",)


@pytest.mark.parametrize("case", ["missing", "tangent", "sign", "header"])
def test_independent_evidence_survives_missing_or_damaged_outputs(band, case):
    image = band / "01"
    out = image / "OUTCAR"
    if case == "missing":
        out.unlink()
    elif case == "tangent":
        out.write_text(out.read_text().replace(" 1 0 0\n 0 0 0", " ***** 0 0\n 0 0 0"))
    elif case == "sign":
        # Keep spring - real identical while falsifying the real tangent component.
        out.write_text(out.read_text().replace("0.03  0.3", "0.63  0.9"))
    else:
        out.write_text(out.read_text().partition(" Iteration 3")[0] + "Iteration 1( 3)\n")
    result = diagnose_band(read_band(band))
    row = result["images"][0]
    assert row["energy_ev"] == -2
    assert not row["atoms"]
    if case in {"missing", "header"}:
        assert result["force_ratio"] is None
    else:
        assert result["max_optimizer_force_ev_per_ang"] == .05


def test_explicit_temporal_identity_must_be_ordered():
    a = sample(2, 3, 10)
    b = sample(2, 4, 11)
    a["observed_at"] = "2026-12-23T10:26:00+08:00"
    b["observed_at"] = "2026-12-23T02:26:00Z"
    assert not advancement(a, b)["all_advanced"]
    b["observed_at"] = "2026-12-23T02:26:01Z"
    assert advancement(a, b)["all_advanced"]
    assert not advancement(b, a)["all_advanced"]
    b.pop("observed_at")
    assert not advancement(a, b)["all_advanced"]


def test_new_iteration_after_restart_must_not_reuse_old_run():
    restarted = frame(1, -2) + frame(2, -1) + "Iteration 1( 3)\n"
    row = read(restarted)
    assert row["energy_ev"] is None and row["perpendicular_force_ev_per_ang"] is None
    assert row["electronic_step"] == 3


@pytest.mark.parametrize("case", ["complete", "wrong_frame", "fatal", "torn", "appended", "earlier", "no_neb", "no_tangent"])
def test_bound_project_reuses_the_verified_local_bytes(tmp_path, case):
    from . import test_neb_project_qualification as fixture

    root = fixture._write_project(tmp_path)
    out = root / "01/OUTCAR"
    text = out.read_text().replace(" POSITION", " executed on Linux\n" + " padding\n" * 30000 +
                                   " Iteration 7( 3)\n POSITION")
    if case != "no_neb":
        text += " NEB: projections on to tangent (spring, REAL) 0.01 0.02\n FORCES: max atom, RMS 0.015 0.01\n"
    text += " General timing and accounting informations\n Voluntary context switches: 17\n"
    if case == "fatal":
        text = text.replace(" padding", " SIGSEGV", 1)
    if case == "torn":
        text = text.replace(" padding\n" * 30000, "")[:-4]
    if case == "appended":
        text = "vasp.6.0\n" + text
    if case == "earlier":
        text = text.replace("reached required accuracy", "not reached required accuracy")
    if case == "no_tangent":
        text = text.replace("projections on to tangent (spring, REAL) 0.01 0.02", "Tangent")
    if case == "wrong_frame":
        contcar = root / "01/CONTCAR"
        contcar.write_text(contcar.read_text().replace("0.25 0.25 0.25", "0.50 0.25 0.25"))
    out.write_text(text)
    result = fixture.VaspNebProjectQualificationService(
        project_root=tmp_path, authority=fixture._Authority(fixture._context(root), fixture._path_evidence()),
        analyzer=fixture._Analyzer(),
    ).qualify(fixture._TASK_REF)
    assert (result.status == "internal_review_candidate") == (case == "complete"), result.blockers
    if case == "wrong_frame":
        assert "image:01:contcar_force_frame_mismatch" in result.blockers
    if result.qualification and case != "complete":
        assert result.qualification.forward_barrier_ev is result.qualification.reverse_barrier_ev is None


@pytest.mark.parametrize("suffix", ["", "\n free energy TOTEN = -9 eV\n"])
def test_ambiguous_or_unterminated_optimizer_row_is_not_a_maximum(band, suffix):
    path = band / "01/OUTCAR"
    text = path.read_text().partition(" Iteration 3")[0].rstrip() + suffix
    path.write_text(text)
    assert read(text, OSZ.replace("-1.0", "-2.0"))["neb_optimizer_max_force_ev_per_ang"] is None
    report = diagnose_band(read_band(band))
    assert report["max_optimizer_force_ev_per_ang"] is None and report["images"][0]["energy_ev"] == -2


def test_restart_native_log_must_not_hide_a_missing_terminal_block(band):
    (band / "01/OUTCAR").write_text("vasp.6.2.1\n executed on Linux\n" + frame(2, -2))
    with pytest.raises(ValueError, match="neb_restart_terminal"):
        read_band(band, restart=True)


@pytest.mark.parametrize("count", [8, 16, 32])
def test_continuation_readback_validates_the_whole_band(tmp_path, count):
    from dataclasses import replace
    from hashlib import sha256

    from . import test_neb_continuation_staging as staging

    root = staging._continuation_root(tmp_path)
    incar = root / "INCAR"
    incar.write_text(incar.read_text().replace("IMAGES = 2", f"IMAGES = {count}"))
    (root / "03").rename(root / f"{count+1:02d}")
    for i in range(1, count+1):
        path = root / f"{i:02d}"
        staging._write_poscar(path / "CONTCAR")
        (path / "OSZICAR").write_text("3 F= -2 E0= -2\n")
    service = staging.VaspNebContinuationStagingService()
    request = replace(staging._request(root, tmp_path), neb_images=count)
    plan = service.plan(request)
    assert plan.lineage_manifest["checkpoint_step"] == 3
    assert [item.image_id for item in plan.image_lineage] == [f"{i:02d}" for i in range(count+2)]
    for i in range(1, count+1):
        (root / f"{i:02d}/OSZICAR").write_text("4 F= -2 E0= -2\n")
    with pytest.raises(staging.VaspNebContinuationStagingError, match="continuation_checkpoint_changed"):
        service.materialize(plan)
    plan = service.plan(request)
    target = service.materialize(plan).staged_locator
    assert len(plan.input_manifest.files) == count+8
    assert all(sha256((target / f.label).read_bytes()).hexdigest() == f.sha256 for f in plan.input_manifest.files)
    assert service.materialize(plan).already_materialized
    end = target / f"{count+1:02d}/POSCAR"
    raw = end.read_bytes()
    end.write_bytes(raw+b" ")
    with pytest.raises(staging.VaspNebContinuationStagingError, match="staged_manifest_hash_mismatch"):
        service.materialize(plan)
    end.unlink()
    with pytest.raises(staging.VaspNebContinuationStagingError, match="continuation_required_file_missing"):
        service.materialize(plan)
    end.write_bytes(raw)
    with pytest.raises(staging.VaspNebContinuationStagingError, match="continuation_neb_images_invalid"):
        service.plan(replace(request, neb_images=33))
    (target / "001").mkdir()
    with pytest.raises(staging.VaspNebContinuationStagingError, match="image_sequence_invalid"):
        service.materialize(plan)


def test_partial_outputs_cannot_fall_back_to_geometry_only_staging(tmp_path):
    from . import test_neb_continuation_staging as staging

    root = staging._continuation_root(tmp_path)
    (root / "01/OUTCAR").write_text(frame(1, -2))
    with pytest.raises(staging.VaspNebContinuationStagingError, match="continuation_checkpoint"):
        staging.VaspNebContinuationStagingService().plan(staging._request(root, tmp_path))


@pytest.mark.parametrize("failure", ["prior", "earlier_scf", "matched", "newer", "unconfirmed"])
def test_monitor_only_vetoes_energy_peak_on_matched_scf_failure(failure):
    def marker(label):
        if label == failure:
            return " aborting loop because EDIFF was not reached\n"
        return "" if failure == "unconfirmed" else " aborting loop because EDIFF is reached\n"

    text = (
        frame(1, -2) + marker("prior")
        + " Iteration 2( 9)\n" + marker("earlier_scf")
        + frame(2, -1).replace(" POSITION", marker("matched") + " POSITION")
        + " Iteration 3( 1)\n" + marker("newer")
    )
    first = read(text)
    second = image_progress("02", {"OUTCAR": frame(2, -3), "OSZICAR": " 2 F= -3 E0= -3\n"}, False)
    summary = summarize_band([first, second])
    assert first["energy_ev"] == -1 and summary["max_optimizer_force_ev_per_ang"] == .07
    if failure == "matched":
        assert "highest_internal_images" not in summary
        assert summary["electronic_failure_images"] == ["01"]
    else:
        assert summary["highest_internal_images"] == ["01"]
        assert not summary["electronic_failure_images"]
    assert summary["electronic_unconfirmed_images"] == (["01", "02"] if failure == "unconfirmed" else ["02"])
