"""Signed, source-bound readback through the public phonon route, without assuming a temperature."""

import csv
import hashlib
from io import StringIO

import pytest

from .test_neb_endpoint_binding import _call

_HEAD = "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
_TAIL = "General timing and accounting informations\n"
_ROWS = (
    "  1 f/i= 2 THz 12.566 2PiTHz 66.7 cm-1 8.3 meV\n"
    "  2 f = 0.20 THz 1.257 2PiTHz 6.67 cm-1 0.83 meV\n"
    "  3 f = 3 THz 18.849 2PiTHz 100 cm-1 12.4 meV\n"
)


def _parse(root, **options):
    args = dict(workdir=str(root), include_mode_csv=True, **options)
    return _call(args, "vasp_parse_phonon")


def test_mode_csv_preserves_raw_units_and_separates_review_from_thermal_use(tmp_path, monkeypatch):
    from chem_compute_vasp import calculation_analysis, text_output

    out = tmp_path / "OUTCAR"
    out.write_text(_HEAD + _ROWS + _TAIL)
    (tmp_path / "band.yaml").write_text("frequency: 9.0\n")
    (tmp_path / "POSCAR").write_text(
        "H2\n1\n10 0 0\n0 10 0\n0 0 10\nH\n2\nSelective dynamics\nCartesian\n1 0 0 T T T\n5 5 5 F F F\n"
    )
    (tmp_path / "INCAR").write_text("IBRION=5\n")
    assert "outcar_mode_table" not in _call(dict(workdir=str(tmp_path)), "vasp_parse_phonon")
    scan = text_output.scan_text_log
    reads = []

    def counted(path, *args, **kwargs):
        reads.append(path)
        return scan(path, *args, **kwargs)

    monkeypatch.setattr(text_output, "scan_text_log", counted)
    monkeypatch.setattr(calculation_analysis, "scan_text_log", counted)
    result = _parse(tmp_path, soft_mode_threshold_thz=0.25)
    assert reads == [out]
    assert result["frequency_source"] == "band.yaml"
    assert result["outcar_frequency_summary"]["displacement_review"]["requested_components"] == 3
    table = result["outcar_mode_table"]
    assert table["row_count"] == 3 and table["thermal_status"] == "not_requested"
    assert table["outcar_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert table["csv_sha256"] == hashlib.sha256(table["csv"].encode()).hexdigest()
    imag, soft, high = csv.DictReader(StringIO(table["csv"]))
    assert (
        imag["marker"] == "f/i" and imag["printed_cm1"] == "66.7" and imag["signed_cm1"] == "-66.7"
    )
    assert imag["imaginary"] == "True" and imag["soft_positive"] == "False"
    assert soft["soft_positive"] == "True" and float(soft["printed_mev"]) == pytest.approx(0.83)
    assert float(high["printed_thz"]) == 3 and high["soft_positive"] == "False"
    result = _parse(tmp_path, expected_mode_count=3, transition_state=True, temperature_k=300)
    assert reads == [out, out]
    table = result["outcar_mode_table"]
    assert table["thermal_status"] == "computed"
    assert table["outcar_sha256"] == result["harmonic_thermochemistry"]["outcar_sha256"]
    assert [r["thermal_use"] for r in csv.DictReader(StringIO(table["csv"]))] == [
        "excluded_imaginary",
        "included",
        "included",
    ]


@pytest.mark.parametrize(
    "damage,indices,issue",
    [
        ("gap", [1, 3], "frequency_mode_index_gap"),
        ("duplicate", [1, 1, 3], "duplicate_frequency_mode_index"),
        ("thermal", [1, 2, 3], "frequency_wavenumber_and_mev_disagree"),
    ],
)
def test_mode_csv_preserves_observations_even_when_thermal_correction_fails(
    tmp_path, damage, indices, issue
):
    rows = {
        "gap": _ROWS.replace(_ROWS.splitlines()[1], ""),
        "duplicate": _ROWS.replace("2 f =", "1 f ="),
        "thermal": _ROWS.replace("12.4 meV", "24 meV"),
    }[damage]
    (tmp_path / "OUTCAR").write_text(_HEAD + rows + _TAIL)
    result = _parse(tmp_path, temperature_k=298, expected_mode_count=3, transition_state=True)
    assert result["status"] == "partial"
    table = result["outcar_mode_table"]
    assert table["thermal_reason"] == issue
    records = list(csv.DictReader(StringIO(table["csv"])))
    assert [int(r["mode_index"]) for r in records] == indices
    assert {r["thermal_use"] for r in records} == {"unavailable"}
    assert all(not r["soft_positive"] for r in records)


def test_only_selected_last_run_exported_not_phonopy_or_a_previous_run(tmp_path, monkeypatch):
    from chem_compute_vasp import text_output

    (tmp_path / "band.yaml").write_text("frequency: 9.0\n")
    assert _parse(tmp_path)["outcar_mode_table"]["reason"] == "frequency_outcar_missing"
    out = tmp_path / "OUTCAR"
    out.write_text(
        "vasp.6.4.3\n"
        + _HEAD
        + _ROWS
        + _TAIL
        + "vasp.6.4.3\n"
        + _HEAD
        + "1 f = 0 THz 0 cm-1 0 meV\n"
        + _TAIL
    )
    result = _parse(tmp_path, soft_mode_threshold_thz=0.3)
    table = result["outcar_mode_table"]
    assert not table["execution_verified"] and result["status"] == "partial"
    [zero] = csv.DictReader(StringIO(table["csv"]))
    assert zero["zero"] == "True" and zero["soft_positive"] == zero["imaginary"] == "False"
    monkeypatch.setattr(text_output, "_FREQUENCY_ROW_LIMIT", 2)
    out.write_text(_HEAD + _ROWS + _TAIL)
    result = _parse(tmp_path)
    table = result["outcar_mode_table"]
    assert table["truncated"] and table["row_count"] == 2
    assert (
        result["status"] == "partial"
        and result["outcar_frequency_summary"]["observed_mode_count"] == 3
    )
