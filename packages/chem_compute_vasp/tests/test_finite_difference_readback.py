"""A VASP finite-difference IOM budget is distinct from the INCAR echo."""

import pytest
from chem_compute_vasp.calculation_analysis import compare_outcar_method


@pytest.mark.parametrize("mode,internal", [(5, 73), (6, 61)])
def test_displacement_schedule_retains_requested_and_internal_steps(mode, internal):
    lines = [
        "vasp.6.2.1", " INCAR:", f" IBRION = {mode}", " NSW = 1",
        f" NSW = {internal} number of steps for IOM", f" IBRION = {mode} ionic relax",
    ]

    def check(records, requested=1, ibrion=mode):
        result = {"details": {}, "warnings": [], "blockers": []}
        compare_outcar_method(iter(records), {"IBRION": str(ibrion), "NSW": str(requested)}, result)
        return result

    result = check(lines)
    assert not result["blockers"]
    assert result["details"]["effective_settings"]["NSW"] == str(internal)
    assert result["details"]["finite_difference_steps"] == {"requested_nsw": 1, "internal_nsw": internal}
    for mismatch in (
        check(lines, requested=2),
        check(lines, requested=0),
        check(lines[:3] + lines[4:]),
        check([*lines[:4], "vasp.6.2.1", *lines[4:]]),
        check([*lines[:4], f" NSW = {internal}", lines[-1]]),
        check([*lines[:-1], " IBRION = 2 ionic relax"], ibrion=2),
        check(lines, ibrion=2),
    ):
        assert "effective_setting_mismatch:NSW" in mismatch["blockers"]


def test_native_central_pairs_use_printed_coordinates_not_iteration_order(tmp_path):
    from chem_compute_vasp.calculation_analysis import read_outcar_spectrum
    from chem_compute_vasp.force_metrics import observed_displacements

    poscar = tmp_path / "POSCAR"
    poscar.write_text(
        "pair\n1\n4 0 0\n0 4 0\n0 0 4\nH\n2\nSelective dynamics\nDirect\n"
        "0 0 0 F F F\n.25 .25 .25 T F F\n"
    )
    header = (
        "IBRION=5; NFREE=2\nNIONS=2\ndirect lattice vectors reciprocal lattice vectors\n"
        "4 0 0\n0 4 0\n0 0 4\nposition of ions in fractional coordinates\n0 0 0\n.25 .25 .25\n"
    )
    footer = "1 f = 3 THz 100 cm-1 12.4 meV\nGeneral timing and accounting informations\n"

    def frame(i, x, force, y=1):
        return (
            f"Iteration {i}( 1)\naborting loop because EDIFF is reached\n"
            f"POSITION TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0 0 0\n{x} {y} 1 {force} 0 0\n---\n"
        )

    base = header + frame(1, 1, .01)
    negative = frame(2, 4.985, .04)
    positive = frame(3, 1.015, -.02)
    path = tmp_path / "OUTCAR"
    path.write_text(base + negative + positive + footer)
    summary = {}
    read_outcar_spectrum(path, summary_out=summary)
    review = observed_displacements(poscar, summary)["central_difference_review"]
    assert review["status"] == "paired" and review["aligned_pairs"] == 1
    pair, = review["pairs"]
    assert (pair["atom_1based"], pair["axis"]) == (2, "x")
    assert pair["plus"]["ionic_iteration"] == 3 and pair["minus"]["ionic_iteration"] == 2
    assert pair["diagonal_ev_per_ang2"] == pytest.approx(2)
    assert pair["mean_force_minus_reference_ev_per_ang"] == pytest.approx(0)

    for records, reason in (
        (negative + frame(3, 1, -.02, 1.015), "fixed_component_displaced"),
        (negative + frame(3, .985, .04), "duplicate_displacement"),
        (negative + frame(3, 1.02, -.02), "unequal_opposite_displacements"),
        (negative + positive.replace("EDIFF is reached", "EDIFF was not reached"), "scf_failed"),
        (negative + positive.replace("EDIFF is reached", ""), "scf_unknown"),
        (negative + positive.rsplit("---", 1)[0], "incomplete_force_series"),
    ):
        path.write_text(base + records + footer)
        summary = {}
        with pytest.raises(ValueError):
            read_outcar_spectrum(path, summary_out=summary)
        review = observed_displacements(poscar, summary)
        assert "frequency_" + reason in review["blockers"]
        assert summary["frequency_mode_count"] == 1
        assert "diagonal_ev_per_ang2" not in review["central_difference_review"]["pairs"][0]

    for other in (base.replace("NFREE=2", "NFREE=4"), base.replace("IBRION=5", "IBRION=6")):
        path.write_text(other + negative + positive + footer)
        summary = {}
        read_outcar_spectrum(path, summary_out=summary)
        assert "central_difference_review" not in summary
