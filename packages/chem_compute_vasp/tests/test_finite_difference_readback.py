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
