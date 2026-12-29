"""Bounded band diagnostics and CONTCAR import, independent of scheduler state."""
import pytest
from chem_compute_vasp.neb_band import diagnose_band, restart_path
from chem_compute_vasp.neb_band_reader import read_band


@pytest.fixture
def band(tmp_path):
    (tmp_path / "INCAR").write_text("IMAGES=2; EDIFFG=-0.02\n")
    for i in range(4):
        folder = tmp_path / f"{i:02}"
        folder.mkdir()
        structure = ("test\n1\n10 0 0\n0 10 0\n0 0 10\nH O\n1 1\nSelective dynamics\n"
                     f"Direct\n0.{i+1} 0 0 T T T\n0.8 0.8 0.8 F F F\n")
        (folder / "POSCAR").write_text(structure)
        if i not in (1, 2):
            continue
        (folder / "CONTCAR").write_text(structure.replace(f"0.{i+1} ", f"0.{i+1}1 "))
        (folder / "OSZICAR").write_text(f" 1 F= -1 E0= -1 mag= 0\n 2 F= -2 E0= -2 mag= {i}\n")
        frame = """ Iteration 2( 1)

 POSITION      TOTAL-FORCE (eV/Angst)
 -----
 2 0 0 0.3 0.04 0
 8 8 8 5 0 0
 -----
 free  energy   TOTEN  = -2.00000000 eV
 NEB: Tangent
 -----
 1 0 0
 0 0 0
 -----
 NEB: projections on to tangent (spring, REAL)     0.03  0.3
 FORCES: max atom, RMS     0.050000    0.01
"""
        (folder / "OUTCAR").write_text(frame + " Iteration 3( 1)\n" + " DAV\n"*20000 + " POSITION TOTAL-FORCE\n")
    return tmp_path


def test_complete_before_partial_and_magnetic_change(band):
    result = diagnose_band(read_band(str(band)), top_atoms=1)
    assert result["status"] == "ok"
    assert result["unverified_atom_projections"] == {}
    assert result["force_ratio"] == pytest.approx(2.5)
    assert result["magnetization_range_mu_b"] == [1, 2]
    assert result["band_history"][-1]["max_neighbor_delta_mu_b"] == 1
    assert result["band_history"][-1]["neighbor_images"] == ["01", "02"]
    assert result["images"][1]["magnetization_change_mu_b"] == 2
    row = result["images"][0]
    assert row["step"] == 2 and row["raw_max_ev_per_ang"] == 5
    assert row["atoms"][0]["atom_1based"] == 1
    assert row["atoms"][0]["projected_ev_per_ang"] == pytest.approx(0.05)
    assert result["local_moments"]["missing_images"] == ["01", "02"]


def test_site_moments_use_only_aligned_complete_tables(band):
    table = """ magnetization (x)

 # of ion       s       p       d       tot
 -------------------------------------------
 1              0       0       0.1     0.1
 2              0       0       {m}     {m}
 -------------------------------------------
 tot            0       0       {t}     {t}
"""
    for i, value in enumerate((-1, 2), 1):
        path = band / f"{i:02}/OUTCAR"
        frame = path.read_text().partition(" Iteration 3")[0]
        first = frame.replace("Iteration 2", "Iteration 1").replace("-2.0", "-1.0")
        second = frame.replace(" POSITION", table.format(m=value, t=value+.1)+" POSITION")
        path.write_text(first + table.format(m=.5, t=.6) + second + " Iteration 3( 1)\n" + table.format(m=8, t=8.1))
    result = diagnose_band(read_band(band), moment_atoms_1based=[2])
    atom, = result["images"][0]["local_moments"]["atoms"]
    assert atom["element"] == "O" and atom["history_mu_b"] == [.5, -1]
    assert atom["delta_mu_b"] == -1.5
    assert atom["neighbor_delta_mu_b"] is None
    assert result["images"][1]["local_moments"]["atoms"][0]["neighbor_delta_mu_b"] == 3
    assert diagnose_band(read_band(band), top_atoms=1)["images"][0]["local_moments"]["atoms"][0]["atom_1based"] == 2
    with pytest.raises(ValueError, match="moment_atom_out_of_range"):
        diagnose_band(read_band(band), moment_atoms_1based=[3])
    assert result["local_moments"]["largest_neighbor_change"]["delta_mu_b"] == 3
    assert result["local_moments"]["largest_step_change"]["atom_1based"] == 2
    for bad in ("*****", "NaN"):
        text = path.read_text()
        path.write_text(text.replace("2     2\n", "2     "+bad+"\n"))
        result = diagnose_band(read_band(band), moment_atoms_1based=[2])
        assert result["status"] == "ok"
        assert result["local_moments"]["missing_images"] == ["02"]
        assert result["local_moments"]["largest_neighbor_change"] is None
        assert result["images"][1]["local_moments"]["atoms"][0]["history_mu_b"] == [.5, None]
        path.write_text(text)
    (band / "INCAR").write_text("IMAGES=2; LNONCOLLINEAR=.TRUE.\n")
    assert diagnose_band(read_band(band))["local_moments"]["observed_images"] == []


@pytest.mark.parametrize("duplicate", ["0", "bad", "2", "", "2.1"])
def test_restart_rejects_ambiguous_image_declarations(band, duplicate):
    (band / "INCAR").write_text(f"IMAGES=2; images={duplicate} ! ignored\n")
    with pytest.raises(ValueError, match="neb_images_invalid"):
        read_band(band, restart=True)
    (band / "INCAR").write_text("ENCUT=400; images=02 ! IMAGES=3\n# IMAGES=7\n")
    assert list(read_band(band)["images"]) == ["00", "01", "02", "03"]


def test_incomplete_diagnosis_does_not_erase_a_reusable_optimizer_record(band):
    snapshot = read_band(str(band))
    image = snapshot["images"]["01"]
    frame = image.pop("frame")
    assert diagnose_band(snapshot)["force_ratio"] is None
    image["frame"] = frame
    assert diagnose_band(snapshot)["force_ratio"] == pytest.approx(2.5)


def test_misalignment_and_projection_mismatch(band):
    path = band / "01/OUTCAR"
    path.write_text(path.read_text().replace("0.050000", "0.070000"))
    result = diagnose_band(read_band(str(band)))
    assert result["images"][0]["atoms"] == []
    assert result["images"][0]["projection_status"] == "optimizer_mismatch"
    assert result["unverified_atom_projections"] == {"01": "optimizer_mismatch"}
    assert result["force_ratio"] == pytest.approx(3.5)
    (band / "02/OSZICAR").write_text(" 3 F= -3 E0= -3\n")
    result = diagnose_band(read_band(str(band)))
    assert result["status"] == "partial" and result["max_optimizer_force_ev_per_ang"] is None
    assert result["magnetization_range_mu_b"] is None
    with pytest.raises(ValueError):
        restart_path(read_band(str(band), restart=True), expected_step=2)


def test_do_not_join_adjacent_iterations_or_fake_climbing_force(band):
    path = band / "01/OUTCAR"
    text = path.read_text()
    path.write_text(text.replace(" NEB: Tangent", " Iteration 3( 1)\n NEB: Tangent"))
    result = diagnose_band(read_band(str(band)))
    assert result["status"] == "partial" and result["force_ratio"] is None
    assert "max_optimizer_force_ev_per_ang" not in result["band_history"][-1]
    path.write_text(text)
    (band / "INCAR").write_text("IMAGES=2; LCLIMB=.TRUE.; EDIFFG=0.00002\n")
    result = diagnose_band(read_band(str(band)))
    assert result["force_ratio"] is None and result["max_optimizer_force_ev_per_ang"] == 0.05
    assert all(row["projection_status"] == "unsupported_neb_variant" for row in result["images"])


@pytest.mark.parametrize("bad", ["3 F= **** E0= -2\n", "3 F= -2 E0= -2E+\n", "3 F= -2 E0=", "3 F= -2 E0= NaN\n"])
def test_torn_ionic_footer_never_restarts_from_previous_frame(band, bad):
    from chem_compute_vasp.neb_progress import image_progress

    path = band / "01/OSZICAR"
    original = path.read_text()
    path.write_text(original + bad)
    logs = {"OSZICAR": path.read_text(), "OUTCAR": (band / "01/OUTCAR").read_text()}
    progress = image_progress("01", logs, False)
    assert "oszicar_last_ionic_step_invalid" in progress["errors"]
    assert progress["completed_ionic_steps"] is None and progress["energy_ev"] is None
    assert progress["neb_optimizer_max_force_ev_per_ang"] is None
    result = diagnose_band(read_band(str(band)))
    assert result["status"] == "partial" and result["force_ratio"] is None
    assert result["images"][1]["optimizer_max_ev_per_ang"] == 0.05
    with pytest.raises(ValueError, match="neb_restart_source_invalid"):
        read_band(str(band), restart=True)
    path.write_text(original)
    assert diagnose_band(read_band(str(band)))["status"] == "ok"


@pytest.mark.parametrize("before,after", [
    ("-2.00000000 eV", "-2.00000000 eV/atom"),
    ("NEB: Tangent", "NEB: Tangent\n FORCES: max atom, RMS 0.01 0.004"),
    ("0.050000    0.01", "0.050000    1e999"),
    ("0.050000    0.01", "0.050000    -0.01"),
    ("0.050000    0.01", "0.050000    0.01\n FORCES: max atom, RMS *****"),
])
def test_monitor_and_band_reject_contradictory_summary(band, before, after):
    from chem_compute_vasp.neb_progress import image_progress

    path = band / "01/OUTCAR"
    damaged = path.read_text().partition(" Iteration 3")[0].replace(before, after)
    path.write_text(damaged)
    progress = image_progress("01", {"OSZICAR": (band/"01/OSZICAR").read_text(), "OUTCAR": damaged}, False)
    assert progress["neb_optimizer_max_force_ev_per_ang"] is None
    result = diagnose_band(read_band(str(band)))
    assert result["status"] == "partial" and result["force_ratio"] is None
    assert "max_optimizer_force_ev_per_ang" not in result["band_history"][-1]


@pytest.mark.parametrize("header", ["vasp.6.4.3\n", ""])
def test_reused_ionic_step_never_inherits_previous_runs_force(band, header):
    from chem_compute_vasp.neb_progress import image_progress

    path = band / "01/OUTCAR"
    frame = path.read_text().partition(" Iteration 3")[0]
    prefix = frame + header
    # A restarted image can repeat both the ionic step number and the energy.
    path.write_text(prefix + frame.partition(" FORCES:")[0])
    result = diagnose_band(read_band(str(band)))
    assert result["status"] == "partial" and result["force_ratio"] is None
    assert "max_optimizer_force_ev_per_ang" not in result["band_history"][-1]
    logs = {"OSZICAR": (band / "01/OSZICAR").read_text(), "OUTCAR": prefix + " Iteration 2( 1)\n"}
    assert image_progress("01", logs, False)["neb_optimizer_max_force_ev_per_ang"] is None
    if header:
        path.write_text(prefix + frame.replace("0.050000", "0.060000"))
        assert diagnose_band(read_band(str(band)))["max_optimizer_force_ev_per_ang"] == .06


def test_restart_no_interpolation_or_silent_constraint_loss(band):
    path = restart_path(read_band(str(band), restart=True), expected_step=2)
    assert path.operation == "neb_contcar_restart"
    assert path.candidates[0].structure.fractional_coordinates[0][0] == pytest.approx(0.21)
    assert path.candidates[1].structure.constraints == ((1,),)
    pos = band / "02/CONTCAR"
    pos.write_text(pos.read_text().replace("F F F", "T T T"))
    with pytest.raises(ValueError, match="constraint"):
        restart_path(read_band(str(band), restart=True), expected_step=2)
    pos.unlink()
    pos.symlink_to(band / "01/CONTCAR")
    with pytest.raises((OSError, ValueError)):
        read_band(str(band), restart=True)
