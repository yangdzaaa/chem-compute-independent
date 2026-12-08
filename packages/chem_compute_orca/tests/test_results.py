from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

from chem_compute_orca.results import assess_output, parse_output

# Synthetic format witnesses, not real software execution evidence.
OUTPUT = """Program Version 6.1.0
FINAL SINGLE POINT ENERGY -75.123456
THE OPTIMIZATION HAS CONVERGED
VIBRATIONAL FREQUENCIES
-----------------------

Scaling factor for frequencies = 1.000000000

 0: 0.00 cm**-1
 1: 0.00 cm**-1
 2: 0.00 cm**-1
 3: 0.00 cm**-1
 4: 0.00 cm**-1
 5: 0.00 cm**-1
 6: 1000.00 cm**-1
 7: 2000.00 cm**-1
 8: 3000.00 cm**-1
NORMAL MODES
IR SPECTRUM
-----------

Mode   freq       eps      Int      T**2         TX        TY        TZ
      cm**-1   L/(mol*cm) km/mol    a.u.
---------------------------------------------------------------------
 6: 1000.00 0.0001 42.0 0.1 ( 0.0 0.0 0.0 )
 7: 2000.00 0.0000 0.0 0.0 ( 0.0 0.0 0.0 )
 8: 3000.00 0.0002 84.0 0.2 ( 0.0 0.0 0.0 )

****ORCA TERMINATED NORMALLY****
"""


def parse(tmp_path, text):
    path = tmp_path / "water.out"
    path.write_text(text)
    return parse_output(path, use_cclib=False)


def test_printed_ir_mode_identity_units_and_explicit_zero(tmp_path):
    parsed = parse(tmp_path, OUTPUT)
    assert parsed["vibrations"]["vibirs"] == [42.0, 0.0, 84.0]
    assert parsed["last_scf_energy_hartree"] == -75.123456
    assert len(parsed["ir_spectrum"]["points"]) == 1001
    assert [stick["mode_index"] for stick in parsed["ir_spectrum"]["sticks"]] == [6, 7, 8]
    assert (
        assess_output(parsed, {"optimization_requested": True, "frequency_requested": True})[
            "status"
        ]
        == "pass"
    )


def test_missing_ir_rows_do_not_become_zero_or_a_complete_spectrum(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace(" 7: 2000.00 0.0000 0.0 0.0 ( 0.0 0.0 0.0 )\n", ""))
    assert "vibirs" not in parsed["vibrations"]
    assert parsed["ir_spectrum"]["status"] == "unavailable"
    assert (
        "orca_paired_ir_intensities_missing"
        in assess_output(parsed, {"frequency_requested": True})["blockers"]
    )


def test_transition_dipole_square_is_not_km_per_mole(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace("Int", "T2").replace("km/mol", "a.u."))
    assert parsed["ir_spectrum"]["status"] == "unavailable"


def test_current_job_never_borrows_earlier_frequencies_or_termination(tmp_path):
    for marker in ("Program Version 6.1.0", "JOB NUMBER 2"):
        parsed = parse(tmp_path, OUTPUT + "\n" + marker + "\nFINAL SINGLE POINT ENERGY -75.0\n")
        assert parsed["current_segment"]["segment_index"] == 1
        assert not parsed["normal_termination"]
        assert not parsed["optimization_converged"]
        assert parsed["ir_spectrum"]["points"] == []


def test_output_integrity_and_minimum_checks_are_separate(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace("6: 1000.00", "6: -1000.00"))
    assert parsed["normal_termination"]
    quality = assess_output(parsed, {"frequency_requested": True})
    assert "orca_imaginary_frequencies_for_minimum" in quality["blockers"]
    assert not quality["scientifically_qualified"]


def test_cclib_elapsed_times_can_be_persisted_with_explicit_units(tmp_path, monkeypatch):
    import cclib.parser

    attributes = {
        "metadata": {
            "package_version": "5.0.1",
            "wall_time": [timedelta(seconds=3.5)],
            "cpu_time": [timedelta(seconds=7)],
        },
        "atomnos": [1, 1],
    }
    monkeypatch.setattr(
        cclib.parser,
        "ORCA",
        lambda *args, **kwargs: SimpleNamespace(
            parse=lambda: SimpleNamespace(getattributes=lambda **kwargs: attributes)
        ),
    )
    path = tmp_path / "h2.out"
    path.write_text(OUTPUT)
    parsed = parse_output(path)
    json.dumps(parsed, allow_nan=False)
    assert parsed["cclib"]["metadata"]["wall_time_seconds"] == [3.5]
    assert parsed["cclib"]["metadata"]["cpu_time_seconds"] == [7.0]
