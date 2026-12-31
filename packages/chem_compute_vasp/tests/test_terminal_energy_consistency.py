"""Terminal channels must agree without erasing the diagnostically useful records."""

import pytest
from chem_compute_vasp.calculation_analysis import assess_directory
from chem_compute_vasp.diagnostic_trends import summarize_output_trends
from chem_compute_vasp.neb_band import diagnose_band
from chem_compute_vasp.neb_band_reader import read_band
from chem_compute_vasp.neb_barrier_qualification import qualify_vasp_neb_barrier
from chem_compute_vasp.neb_progress import image_progress
from chem_compute_vasp.terminal_energy import oszicar_matches
from chem_compute_vasp.text_output import stream_outcar_summary

from .test_calculation_analysis import directory, outcar, spec, structure
from .test_ionic_health import frame
from .test_neb_band import band as band
from .test_neb_barrier_qualification import _observation, _request


def _source(root, stage):
    directory(root)
    if stage == "static":
        (root / "INCAR").write_text("NSW=0\nIBRION=-1\n")
    (root / "OUTCAR").write_text(outcar().replace(
        "energy(sigma", "energy  without entropy= -10.1 energy(sigma"
    ))
    (root / "OSZICAR").write_text("DAV: 1 -11 1e-8 1e-8\n 1 F= -.11000000E+02 E0= -.10500000E+02\n")
    (root / "vasprun.xml").write_text(
        '<modeling><generator><i name="version">5.4.4</i></generator><calculation>'
        '<scstep><energy><i name="e_0_energy">-101</i></energy></scstep>'
        '<energy><i name="e_fr_energy">-11</i><i name="e_wo_entrp">-10.1</i>'
        '<i name="e_0_energy">-10.5</i></energy></calculation></modeling>'
    )


@pytest.mark.parametrize("stage", ["relax", "static"])
@pytest.mark.parametrize(("file", "before", "after", "issue"), [
    ("OUTCAR", "-10.5", "-99.123456", "oszicar_outcar_sigma0_mismatch"),
    ("OSZICAR", "-.10500000E+02", "-99.123456", "oszicar_outcar_sigma0_mismatch"),
    ("OSZICAR", "-.11000000E+02", "-99.123456", "oszicar_outcar_energy_mismatch"),
    ("OSZICAR", "-.10500000E+02", "-1E+", "oszicar_final_energy_incomplete"),
    ("OSZICAR", "-.10500000E+02", "-21 E0= -10.5", "oszicar_final_energy_ambiguous"),
    ("vasprun.xml", "-10.1", "-10.5", "final_vasprun_without_entropy_mismatch"),
    ("vasprun.xml", "-10.5", "-11", "final_vasprun_sigma0_mismatch"),
    ("vasprun.xml", "-10.5", "*****", "invalid_energy_sigma0_ev"),
    ("vasprun.xml", "-10.5", '-99</i><i name="e_0_energy">-10.5', "duplicate_energy_sigma0_ev"),
])
def test_conflicting_ionic_footer_is_readable_but_cannot_be_reused(tmp_path, stage, file, before, after, issue):
    _source(tmp_path, stage)
    path = tmp_path / file
    original = path.read_text()

    def assess():
        return assess_directory(tmp_path, spec(), stage=stage, input_directory=tmp_path)

    assert assess()["status"] == "accepted"
    path.write_text(original.replace(before, after))
    result = assess()
    assert any(b.endswith(issue) for b in result["blockers"])
    assert result["status"] == "blocked" and result["result_readable"]
    assert result["original_species_energy_ev"] is None
    assert not result["original_species_metric_eligible"]
    path.write_text(original)
    assert assess()["status"] == "accepted"


def test_precision_depends_on_oszicar_magnitude():
    assert oszicar_matches(-10.22512145, -10.225121)
    assert oszicar_matches(-12345.67849, -12345.678)
    assert not oszicar_matches(-12345.67890, -12345.678)
    assert not oszicar_matches(0, 1e-6)


@pytest.mark.parametrize("replacement", [
    "",
    "free energy TOTEN = -99 eV\nfree energy TOTEN = -11 eV\nenergy(sigma->0) = -10.5\n",
    "free energy TOTEN = -11 eV\nenergy(sigma->0) = -99\nenergy(sigma->0) = -10.5\n",
    "free energy TOTEN = -11 eV\nenergy without entropy= ***** energy(sigma->0) = -10.5\n",
])
def test_explicit_ionic_header_cannot_reuse_or_hide_ambiguous_scf_energy(tmp_path, replacement):
    _source(tmp_path, "static")
    path = tmp_path / "OUTCAR"
    original = path.read_text()
    head, tail = original.split("free energy TOTEN")
    scf = "free energy TOTEN = -11 eV\nenergy(sigma->0) = -10.5\nTOTAL-FORCE"
    path.write_text(head.replace("TOTAL-FORCE", scf) + replacement + "reached required accuracy" +
                    tail.split("reached required accuracy")[1])
    review = assess_directory(tmp_path, spec(), stage="static", input_directory=tmp_path)
    assert review["status"] == "blocked"
    assert review["terminal_energy_review"]["blockers"]
    from chem_compute_vasp.parse import _parse_outcar_text
    from chem_compute_vasp.terminal_energy import outcar_footer_conflicts

    parsed = _parse_outcar_text(path.read_text())
    assert outcar_footer_conflicts(parsed) == review["terminal_energy_review"]["blockers"]
    assert review["original_species_energy_ev"] is None
    if not replacement:
        assert review["electronic"]["energy_sigma0_ev"] is None
        assert parsed["total_energy_ev"] is None
    path.write_text(original)
    assert assess_directory(tmp_path, spec(), stage="static", input_directory=tmp_path)["status"] == "accepted"


def test_recovered_relaxation_keeps_last_step_and_history_separate(tmp_path):
    directory(tmp_path)
    (tmp_path / "INCAR").write_text("IBRION=2\nEDIFFG=-0.05\n")
    first = outcar(unconverged=True).partition("reached required accuracy")[0]
    (tmp_path / "OUTCAR").write_text("EDIFFG=-0.05\n" + first.replace(
        "TOTAL-FORCE", "EDIFF was not reached\nTOTAL-FORCE") + outcar().replace("Iteration 1", "Iteration 2"))
    result = assess_directory(tmp_path, spec())
    assert result["electronic"]["all_cycles_converged"] is False
    assert result["electronic"]["last_cycle_converged"] is True
    assert result["numerical_convergence"]["electronic"] is True
    assert "unconverged_electronic_steps_in_relaxation" in result["warnings"]
    assert result["status"] == "accepted"


def test_complete_partition_counts_contact_vs_unconverged_and_local_spin(tmp_path):
    (tmp_path / "POSCAR").write_text(structure().replace("F F F", "T F F"))
    path = tmp_path / "OUTCAR"
    path.write_text("NELM = 2\nEDIFFG = -0.03\n" + "".join(
        frame(i, (.01 if i <= 4 else .05), converged=i > 3).replace(
            "0 0 0 9 0 0", f"0 0 0 {0.02 if i > 2 else 0.06} 3 0"
        ).replace(" POSITION", " number of electron 2 magnetization 0\n magnetization (x)\n 1 1.4\n 2 -1.4\n POSITION")
        for i in range(1, 6)
    ) + "Iteration 6( 1)\nTOTAL-FORCE\n---\n0 0 0 1 2 3\n")
    health = stream_outcar_summary(path, health_options={"adsorbate_indices_1based": [2]})["trajectory_health"]
    segment = health["segments"][-1]
    assert health["complete_steps"] == 5 and not health["latest_frame_confirmed"]
    assert segment["nonconverged_steps"] == 3 and segment["nelm_contact_steps"] == 5
    assert segment["steps_below_negative_ediffg"]["adsorbate_active_max_ev_per_ang"] == 4
    assert segment["steps_below_negative_ediffg"]["substrate_active_max_ev_per_ang"] == 3
    assert segment["scf_converged_steps_below_negative_ediffg"]["adsorbate_active_max_ev_per_ang"] == 1
    assert segment["first_windows"]["10"] is None
    last = segment["frames"][-1]
    assert last["cell_magnetization_mu_b"] == 0 and last["adsorbate_projected_moment_mu_b"] == -1.4
    assert last["max_force_ev_per_ang"] >= 3 and last["active_max_force_ev_per_ang"] == .05


def test_unstable_force_ratios_and_spikes_are_not_predictions():
    def trend(values):
        rows = [{"step": i, "max_force_ev_per_ang": f} for i, f in enumerate(values, start=1)]
        return summarize_output_trends({"force_history": rows}, None)["force_trend"]

    short = trend([1e-14, .01])
    assert short["label"] == "unknown" and short["relative_theil_sen_slope"] is None
    assert short["relative_half_window_change"] is None
    assert short["absolute_change_ev_per_ang"] == pytest.approx(.01)
    assert not trend([.4, .3, .5, .2, .1])["alternating_last_five"]
    assert trend([.1, .3, .1, .3, .1])["alternating_last_five"]


@pytest.mark.parametrize("changed", ["new_cycle", "x_duplicate", "vector"])
def test_spin_and_ediff_cannot_be_inherited_from_another_electronic_step(tmp_path, changed):
    directory(tmp_path)
    path = tmp_path / "OUTCAR"
    moments = "number of electron 2 magnetization 0\nmagnetization (x)\n 1 1.4\n 2 -1.4\n"
    suffix = {"new_cycle": "Iteration 1( 2)\n", "x_duplicate": " 2 1.4\n",
              "vector": "magnetization (y)\n 1 0.5\n 2 -0.5\n"}[changed]
    path.write_text(outcar().replace("TOTAL-FORCE", moments + suffix + "TOTAL-FORCE"))
    result = assess_directory(tmp_path, {**spec(), "adsorbate_indices_1based": [2]})
    health = result["summary"]["trajectory_health"]
    final = health["segments"][-1]["frames"][-1]
    assert final.get("adsorbate_projected_moment_mu_b") is None
    if changed == "new_cycle":
        assert not result["electronic"]["last_cycle_converged"]
        assert "final_electronic_cycle_not_converged" in result["blockers"]
        assert final["scf_converged"] is None and final["cell_magnetization_mu_b"] is None
    if changed == "vector":
        assert final["adsorbate_projected_x_mu_b"] == -1.4


def test_unknown_ionic_energy_never_inherits_a_previous_oszicar_step(tmp_path):
    _source(tmp_path, "static")
    log = tmp_path / "OSZICAR"
    clean = log.read_bytes()
    for tail in (b"DAV: 1 -9 1 1\n", b"2 F= -11 E0= ", b"1 F= -11 E0= -10.5\n"):
        log.write_bytes(clean + tail)
        result = assess_directory(tmp_path, spec(), stage="static", input_directory=tmp_path)
        assert result["status"] == "blocked" and result["result_readable"]
        assert result["terminal_energy_review"]["blockers"]


def test_neb_force_cannot_inherit_mismatched_sigma_zero(band):
    path = band / "01/OUTCAR"
    text = path.read_text().partition(" Iteration 3")[0].replace(
        " NEB: Tangent", " energy(sigma->0) = -2.2\n NEB: Tangent"
    )
    path.write_text(text)
    logs = {"OUTCAR": text, "OSZICAR": (band / "01/OSZICAR").read_text()}
    result = image_progress("01", logs, False)
    assert "oszicar_outcar_sigma0_mismatch" in result["errors"]
    assert result["neb_optimizer_max_force_ev_per_ang"] is None
    assert diagnose_band(read_band(str(band)))["status"] == "partial"
    path.write_text(text.replace("-2.2", "-2.0"))
    assert diagnose_band(read_band(str(band)))["status"] == "ok"


def test_barrier_requires_integral_internal_step():
    obs = _observation()
    images = list(obs.images)
    images[1] = images[1].model_copy(update={"ionic_step": 2.5})
    result = qualify_vasp_neb_barrier(_request(observation=obs.model_copy(update={"images": tuple(images)})))
    assert "image:01:invalid_internal_ionic_step" in result.gate.blockers
    assert result.forward_barrier_ev is None


@pytest.mark.parametrize("conflict", [
    "oszicar_outcar_sigma0_mismatch", "oszicar_outcar_step_mismatch", "oszicar_newer_electronic_cycle_pending",
])
def test_barrier_with_conflicting_log_keeps_only_readbacks(conflict):
    obs = _observation()
    images = list(obs.images)
    images[1] = images[1].model_copy(update={"parser_blockers": (conflict,)})
    result = qualify_vasp_neb_barrier(_request(observation=obs.model_copy(update={"images": tuple(images)})))
    assert f"image:01:parser:{conflict}" in result.gate.blockers
    assert len(result.absolute_energies_ev) == 3
    assert result.forward_barrier_ev is None and result.reverse_barrier_ev is None
    assert result.transition_image_id is None


def test_shorter_analysis_must_not_bind_tangents_or_mix_steps():
    obs = _observation()
    start, mid, end = obs.images
    images = (start, mid, mid.model_copy(update={"image_id": "02", "ionic_step": 5}),
              mid.model_copy(update={"image_id": "03"}), end.model_copy(update={"image_id": "04"}))
    request = _request().model_copy(update={"observation": obs.model_copy(update={"images": images})})
    result = qualify_vasp_neb_barrier(request)
    assert {"analysis_image_order_mismatch", "internal_ionic_step_mismatch"} <= set(result.gate.blockers)
    assert result.maximum_tangent_force_ev_per_ang is None
    assert result.forward_barrier_ev is None and result.transition_image_id is None
    assert len(result.absolute_energies_ev) == len(images)


def test_frequency_child_requires_consistent_retained_channels_only(tmp_path):
    from chem_compute_vasp.project_engine import VaspProjectEngine

    from .test_endpoint_identity import _prepare, _profile, _rows

    _prepare(tmp_path, _rows())
    xml = tmp_path / "vasprun.xml"
    xml.write_text('<modeling><calculation><energy><i name="e_0_energy">-10.5</i></energy></calculation></modeling>')
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    tags = {"IBRION": 2, "EDIFFG": -0.05}
    args = {"task_id": "endpoint", "task_family": "relax", "scientific_spec": _profile(),
            "_analysis_bytes": snapshot, "_project_preparation_plan": {"check": {"incar_tags": tags}}}

    def check():
        return VaspProjectEngine(None).parse(tmp_path, args)["analysis_result"]["specialized_observation"]

    (tmp_path / "OSZICAR").write_text(" 1 F= -11 E0= -99\n")
    assert "frequency_child_source" in check()
    snapshot["OSZICAR"] = (tmp_path / "OSZICAR").read_bytes()
    assert "frequency_child_source" not in check()
    assert "oszicar_outcar_sigma0_mismatch" in check()["blockers"]
    snapshot["OSZICAR"] = b" 1 F= -11 E0= -10.5\n"
    snapshot["vasprun.xml"] = xml.read_bytes().replace(b"-10.5", b"-15.5")
    assert "frequency_child_source" not in check()
    snapshot["vasprun.xml"] = xml.read_bytes()
    assert "frequency_child_source" in check()


def _pair(tmp_path):
    roots = [tmp_path / s for s in ("up", "down")]
    for sign, root in zip((1, -1), roots, strict=True):
        root.mkdir()
        _source(root, "static")
        (root / "INCAR").write_text(f"NSW=0\nIBRION=-1\nISPIN=2\nMAGMOM={sign} {-sign}\n")
        (root / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
        (root / "POTCAR").write_text("synthetic identity placeholder")
        (root / "OSZICAR").write_text(" 1 F= -11 E0= -10.5\n")
        (root / "OUTCAR").write_text(" ISPIN = 2\n" + outcar().replace(
            "TOTAL-FORCE", f"number of electron 2 magnetization 0\nmagnetization (x)\n 1 {sign}\n 2 {-sign}\nTOTAL-FORCE"))
    return roots


@pytest.mark.parametrize(("name", "before", "after"), [
    ("OSZICAR", "E0= -10.5", "E0= -99"),
    ("vasprun.xml", "-10.5", "-99"),
    ("OUTCAR", "ISPIN = 2", "ISPIN = 1"),
    ("OUTCAR", "energy(sigma->0) = -10.5", "energy(sigma->0) = -99"),
])
def test_magnetism_preserves_conflicting_record_without_ranking(tmp_path, name, before, after):
    from chem_compute_vasp.magnetic_seeds import compare_spin_seeds

    roots = _pair(tmp_path)
    result = compare_spin_seeds(roots, [2], .002)
    assert result["status"] == "compared"
    assert [r["fragment_moment_mu_b"] for r in result["runs"]] == [-1, 1]
    assert all(r["near_degenerate"] for r in result["runs"])
    path = roots[1] / name
    original = path.read_text()
    assert before in original
    path.write_text(original.replace(before, after))
    result = compare_spin_seeds(roots, [2], .002)
    assert result["status"] == "not_evaluated" and len(result["runs"]) == 2
    assert result["runs"][1]["energy_sigma0_ev"] is not None
    assert all(r["delta_energy_ev"] is None for r in result["runs"])
    path.write_text(original)
    assert compare_spin_seeds(roots, [2], .002)["status"] == "compared"


def test_collected_relaxation_rejects_conflicting_terminal_electronic_label(tmp_path):
    _source(tmp_path, "relax")
    log = tmp_path / "OSZICAR"
    log.write_text(log.read_text().replace("DAV: 1", "DAV: 2"))
    result = assess_directory(tmp_path, spec(), stage="relax", input_directory=tmp_path)
    assert result["status"] == "blocked" and result["result_readable"]
    assert "relaxation_oszicar_electronic_step_mismatch" in result["blockers"]
