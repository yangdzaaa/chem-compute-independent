import hashlib
import json
import math
from pathlib import Path

import pytest
from chem_compute_gaussian.toolkit import parse_gaussian_file, summarize_cclib_data

ARCHIVE = (
    Path(__file__).resolve().parents[2]
    / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
)


def test_compact_bridge_matches_explicit_full_cclib_projection():
    from chem_compute_gaussian.toolkit import parse_with_cclib_bridge

    full = parse_with_cclib_bridge(ARCHIVE, {"include_cclib_arrays": True})
    compact = parse_with_cclib_bridge(ARCHIVE)
    assert full["status"] == compact["status"] == "ok"
    json.dumps(full, allow_nan=False)
    assert compact["data"] == summarize_cclib_data(full["data"])


def test_compact_maxmem_is_normalized_only_for_cclib(tmp_path):
    from chem_compute_gaussian.scientific_reader import read_scientific

    # MaxMem has no separating blank in cclib-data Gaussian16/mp2_avdz_freq_tight.log.
    first = ARCHIVE.read_text().partition(" Normal termination of Gaussian")[0]
    raw = (first.replace("MaxMem=   134217728", "MaxMem=174483046400")
           + " Normal termination of Gaussian 16\n").encode()
    log = tmp_path / "large_memory.log"
    log.write_bytes(raw)
    imported = read_scientific(log.name, raw)["data"]
    parsed = parse_gaussian_file({"path": str(log), "use_cclib": True})["parsed"]
    assert parsed["cclib_status"]["status"] == "ok"
    assert parsed["cclib"]["last_scfenergy_ev"] == imported["scfenergies"][-1]
    assert parsed["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert log.read_bytes() == raw


def test_real_frequency_output_keeps_ir_inactive_mode_and_source():
    parsed = parse_gaussian_file({"path": str(ARCHIVE), "use_cclib": True})["parsed"]
    spectrum = parsed["ir_spectrum"]
    assert spectrum["source_sha256"] == hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert spectrum["segment_index"] == parsed["log_scope"]["segment_index"] == 1
    assert spectrum["sticks"] == [{"mode_index": 1, "x": 5481.1263, "y": 0.0}]
    assert len(spectrum["points"]) == 1001
    assert all(point["y"] == 0.0 for point in spectrum["points"])
    assert spectrum["profile"]["peak_shape"] == "lorentzian"
    assert spectrum["profile"]["fwhm_cm1"] == 16.0


def test_ir_broadening_preserves_printed_intensity_and_half_width():
    from chem_compute_gaussian.spectroscopy import build_infrared_spectrum

    result = build_infrared_spectrum(
        {"vibfreqs": [1000.0, -20.0, 1100.0], "vibirs": [42.0, 0.0, 0.0]},
        source_sha256="a" * 64,
        segment_index=0,
    )
    assert [stick["y"] for stick in result["sticks"]] == [42.0, 0.0, 0.0]
    assert result["stick_intensity_unit"] == "km/mol"
    assert result["y_axis_unit"] == "(km/mol)/(cm⁻¹)"
    # Independently evaluate the unit-area Lorentzian at the nearest samples.
    for point in result["points"]:
        assert point["y"] == pytest.approx(
            42.0 * (8.0 / math.pi) / ((point["x"] - 1000.0) ** 2 + 8.0**2)
        )


def test_frequency_summary_keeps_complete_ir_arrays_without_inventing_intensities():
    frequencies = list(range(1, 31))
    data = {"vibfreqs": frequencies, "vibirs": [0.0] * 30}
    summary = summarize_cclib_data(data)
    assert summary["vibrations"] == data
    missing = summarize_cclib_data({"vibfreqs": frequencies})
    assert missing["vibrations"] == {"vibfreqs": frequencies}
    from chem_compute_gaussian.spectroscopy import build_infrared_spectrum

    result = build_infrared_spectrum(missing["vibrations"], source_sha256="a" * 64, segment_index=0)
    assert result["status"] == "unavailable"
    assert result["sticks"] == result["points"] == []


def test_new_incomplete_job_does_not_reuse_previous_spectrum(tmp_path):
    path = tmp_path / "continued.log"
    path.write_text(
        ARCHIVE.read_text() + " Entering Gaussian System, Link 0=g16\n #p HF/STO-3G Freq\n-----\n"
    )
    parsed = parse_gaussian_file({"path": str(path), "use_cclib": True})["parsed"]
    assert parsed["ir_spectrum"]["status"] == "unavailable"
    assert parsed["ir_spectrum"]["points"] == []


def test_complete_reader_keeps_real_modes_thermal_units_and_explicit_segment():
    from chem_compute_gaussian.scientific_reader import read_scientific

    result = read_scientific(str(ARCHIVE), ARCHIVE.read_bytes())
    assert result["source"]["segment_index"] == 1
    assert result["data"]["vibfreqs"] == [5481.1263]
    assert len(result["data"]["vibdisps"][0]) == 2
    selected = read_scientific(str(ARCHIVE), ARCHIVE.read_bytes(), segment_index=1)
    assert selected["data"]["freeenergy"] == result["data"]["freeenergy"]
    assert result["data"]["temperature"] == 298.15
    with pytest.raises(ValueError, match="segment_index"):
        read_scientific(str(ARCHIVE), ARCHIVE.read_bytes(), segment_index=999)
