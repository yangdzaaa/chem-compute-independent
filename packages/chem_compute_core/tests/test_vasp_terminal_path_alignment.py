"""Bound terminal energies must also apply to image review and local parsing."""

from _mcp_router_helpers import load_mcp_module


def _images(root):
    (root / "INCAR").write_text("IMAGES=2\nIBRION=3\n")
    (root / "neb.dat").write_text("0 0\n1 .8\n2 .5\n3 .2\n")
    poscar = "test\n1\n6 0 0\n0 6 0\n0 0 6\nSi\n1\nDirect\n0 0 0\n"
    for i, free in enumerate([-10, -9.2, -9.5, -9.8]):
        image = root / f"{i:02d}"
        image.mkdir()
        for name in ("POSCAR", "CONTCAR"):
            (image / name).write_text(poscar)
        (image / "OSZICAR").write_text(f" 1 F= {free} E0= {free + .02}\n")
        (image / "OUTCAR").write_text(
            "vasp.6.4\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            "POSITION TOTAL-FORCE (eV/Angst)\n--------\n0 0 0 0.01 0 0\n--------\n total drift: 0 0 0\n"
            f"free energy TOTEN = {free} eV\nenergy(sigma->0) = {free + .02}\n"
            "reached required accuracy\nGeneral timing and accounting informations\n"
        )


def test_local_neb_parsers_invalidate_only_the_changed_image(tmp_path, monkeypatch):
    parse = load_mcp_module("servers.vasp_output_routes").parse_neb_result
    review = load_mcp_module("servers.vasp_family_checks").check_neb
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    _images(tmp_path)

    def family():
        return review(tmp_path, {"IMAGES": "2"}, {}, {}, "acceptance", options={"reuse_observations": True})

    assert parse(tmp_path)["status"] == "ok"
    assert family()["blockers"] == []
    assert family()["details"]["image_observations"]["01"]["reused"]
    path = tmp_path / "01/OSZICAR"
    original = path.read_text()
    path.write_text(" 1 F= -9.2 E0= -99\n")
    detail = family()["details"]
    assert detail["retry_internal_images"] == ["01"]
    assert detail["image_observations"]["02"]["reused"]
    assert not detail["image_observations"]["01"]["reused"]
    assert "01/OSZICAR" in detail["review_artifacts_by_image"]["01"]
    broken = parse(tmp_path)
    assert broken["status"] == "partial"
    assert "oszicar_outcar_sigma0_mismatch" in broken["image_break_reasons"]["01"]
    path.write_text(original)
    assert family()["blockers"] == []
    assert parse(tmp_path)["status"] == "ok"
    xml = tmp_path / "01" / "vasprun.xml"
    xml.write_text('<modeling><calculation><energy><i name="e_0_energy">-99</i></energy></calculation></modeling>')
    changed = family()["details"]
    assert changed["retry_internal_images"] == ["01"]
    assert "01/vasprun.xml" in changed["review_artifacts_by_image"]["01"]
    assert changed["image_observations"]["02"]["reused"]
    assert "neb_final_vasprun_sigma0_mismatch" in parse(tmp_path)["image_break_reasons"]["01"]
    xml.write_text("<modeling>")
    evidence = family()["details"]["image_observations"]["01"]
    assert evidence["status"] == "ok"
    assert evidence["terminal_energy_review"]["warnings"] == ["optional_vasprun_xml_incomplete"]
    xml.write_text('<modeling><calculation><energy><i name="e_0_energy">-9.18</i></energy></calculation></modeling>')
    assert family()["blockers"] == [] and parse(tmp_path)["status"] == "ok"


def test_gate_and_band_reader_agree_on_intermediate_image_count(tmp_path):
    gate = load_mcp_module("servers.vasp_neb_preparation").vasp_neb_input_consistency_gate
    _images(tmp_path)
    args = dict(initial_poscar=str(tmp_path / "00/POSCAR"), final_poscar=str(tmp_path / "03/POSCAR"))
    for n in (1, 8, 16, 32):
        assert gate(dict(args, incar={"images": f"{n:02}"}, neb_images=n))["gate_status"] == "PASS"
    for n in (0, -1, 2.5, "x", 33, True):
        assert "neb_images_invalid" in gate(dict(args, incar={"IMAGES": n}))["blockers"]
        assert "neb_images_invalid" in gate(dict(args, neb_images=n))["blockers"]
    assert "neb_images_invalid" in gate(dict(args, incar={"IMAGES": 8, " images ": 16}))["blockers"]
    assert "neb_images_incar_mismatch" in gate(dict(args, incar={"IMAGES": 16}, neb_images=8))["blockers"]


def test_individually_finished_images_cannot_prove_a_common_band_step(tmp_path):
    parse = load_mcp_module("servers.vasp_output_routes").parse_neb_result
    review = load_mcp_module("servers.vasp_family_checks").check_neb
    _images(tmp_path)
    for name in ("OSZICAR", "OUTCAR"):
        p = tmp_path / "01" / name
        p.write_text(p.read_text().replace(" 1 F=", " 2 F=").replace("Iteration 1", "Iteration 2"))
    assert "neb_internal_ionic_step_mismatch" in parse(tmp_path)["parser_blockers"]
    result = review(tmp_path, {"IMAGES": "2"}, {}, {}, "acceptance")
    assert "neb_internal_ionic_step_mismatch" in result["blockers"]
    assert result["details"]["internal_ionic_steps"] == {"01": 2, "02": 1}


def test_monitor_snapshot_binds_sigma_zero_before_releasing_optimizer_force(tmp_path):
    import subprocess

    monitor = load_mcp_module("servers.remote_monitor_snapshot")
    root = tmp_path.resolve()
    path = root / "band"
    path.mkdir()
    _images(path)
    with (path / "INCAR").open("a") as handle:
        handle.write("EDIFFG=-0.02\n")
    for name in ("01", "02"):
        with (path / name / "OUTCAR").open("a") as handle:
            handle.write(" NEB: Tangent\n FORCES: max atom, RMS 0.01 0.001\n")
    token = monitor._MONITOR_ROOT.set(str(root))
    try:
        script = monitor.build_remote_vasp_monitor_snapshot_script(
            [], [str(path)], 32, include_shared_sources=False, include_convergence_evidence=True,
        )
    finally:
        monitor._MONITOR_ROOT.reset(token)

    def summary():
        run = subprocess.run(["bash", "-c", script], capture_output=True, check=True, timeout=20)
        frames = monitor.parse_remote_vasp_monitor_frames(run.stdout.decode())
        return monitor._band_progress(frames)[str(path)]

    log = path / "01" / "OSZICAR"
    original = log.read_text()
    assert summary()["force_ratio"] == 0.5
    log.write_text(" 1 F= -9.2 E0= -99\n")
    failed = summary()
    assert "force_ratio" not in failed
    assert failed["images"][0]["neb_optimizer_max_force_ev_per_ang"] is None
    log.write_text(original)
    assert summary()["force_ratio"] == 0.5


def _soc_pair(parent):
    from _mcp_test_helpers import write_minimal_vasp_input_set

    for label, axis, free in (("z", "0 0 1", -10), ("x", "1 0 0", -9.998)):
        path = parent / label
        write_minimal_vasp_input_set(path)
        (path / "INCAR").write_text(f"LSORBIT=T\nSAXIS={axis}\nNSW=0\nMAGMOM=0 0 1\n")
        (path / "OUTCAR").write_text(
            f"LSORBIT = T\nSAXIS = {axis}\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
            f"free energy TOTEN = {free} eV\nGeneral timing and accounting informations\n"
        )
        (path / "vasprun.xml").write_text(
            f'<modeling><calculation><energy><i name="e_fr_energy">{free}</i></energy></calculation></modeling>'
        )


def test_soc_axis_pair_invalidates_energy_and_keeps_readback(tmp_path):
    compare = load_mcp_module("servers.vasp_charge_post")._compare_soc
    family = load_mcp_module("servers.vasp_family_checks").vasp_family_result
    _soc_pair(tmp_path)
    path = tmp_path / "x" / "vasprun.xml"
    original = path.read_text()
    assert round(compare(tmp_path, ["z", "x"])["axis_spread_mev_per_cell"], 6) == 2
    path.write_text(original.replace("-9.998", "-99"))
    result = compare(tmp_path, ["z", "x"])
    assert result["axis_spread_mev_per_cell"] is None
    assert result["retry_labels"] == ["x"]
    assert result["rows"][1]["blocker"] == "static_final_vasprun_energy_mismatch"
    result = family(tmp_path / "x", "soc_magnetism", "acceptance")
    assert "static_final_vasprun_energy_mismatch" in result["blockers"]
    assert result["details"]["terminal_energy_review"]["records"]["OUTCAR"]["free_energy_ev"] == -9.998
    path.write_text(original)
    assert not compare(tmp_path, ["z", "x"])["retry_labels"]


def test_earlier_nelm_warning_does_not_replace_final_force_evidence(tmp_path):
    from chem_compute_vasp.calculation_analysis import assess_directory

    diagnose = load_mcp_module("servers.vasp_convergence").vasp_diagnose_convergence
    poscar = "two\n1\n6 0 0\n0 6 0\n0 0 6\nSi\n2\nCartesian\n0 0 0\n1 0 0\n"
    for name in ("POSCAR", "CONTCAR"):
        (tmp_path / name).write_text(poscar)
    (tmp_path / "INCAR").write_text("IBRION=2\nNSW=8\nNELM=2\nEDIFFG=-0.05\n")
    step = (
        "Iteration {i}( 1)\nIteration {i}( 2)\naborting loop because {event}\n"
        "POSITION TOTAL-FORCE (eV/Angst)\n--------\n0 0 0 0.01 0 0\n1 0 0 -0.01 0 0\n--------\n"
        "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = -10 eV\nenergy(sigma->0) = -9.9\n"
    )
    history = "NELM = 2\nEDIFFG = -0.05\n" + step.format(i=1, event="NELM reached")
    profile = {"method_profile": "test", "method_version": "1", "force_threshold_ev_per_ang": .05}
    for event, success in (("EDIFF is reached", True), ("NELM reached", False),
                           ("EDIFF is reached\nWARNING: NELM reached before convergence", False)):
        (tmp_path / "OUTCAR").write_text(
            history + step.format(i=2, event=event) + "reached required accuracy\nGeneral timing and accounting informations\n"
        )
        result = diagnose({"workdir": str(tmp_path), "task_type": "relax"})
        assert result["convergence"]["status"] == ("converged" if success else "not_converged")
        assert result["trajectory_health"]["segments"][0]["nonconverged_steps"] == (1 if success else 2)
        assert result["failure_class"] == ("earlier_electronic_nonconvergence" if success else "electronic_nonconvergence")
        assessed = assess_directory(tmp_path, profile)
        assert assessed["status"] == ("accepted" if success else "blocked"), assessed["blockers"]
        assert assessed["numerical_convergence"]["electronic"] is success
