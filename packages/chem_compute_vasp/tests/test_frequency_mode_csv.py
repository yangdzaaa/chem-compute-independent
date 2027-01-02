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


def test_missing_initial_mapping_does_not_turn_a_displaced_contcar_into_a_hessian_mask(tmp_path):
    def frame(i, x):
        return (
            f"Iteration {i}( 1)\naborting loop because EDIFF is reached\n"
            f"POSITION TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0 0 0\n{x} 1 1 {1 - x} 0 0\n---\n"
        )

    header = (
        "IBRION=5; NFREE=2\nNIONS=2\nVRHFIN =Cu:\nVRHFIN =H:\nions per type = 1 1\n"
        "direct lattice vectors reciprocal lattice vectors\n4 0 0\n0 4 0\n0 0 4\n"
        "position of ions in fractional coordinates\n0 0 0\n.25 .25 .25\n"
    )
    poscar = "CuH\n1\n4 0 0\n0 4 0\n0 0 4\nCu H\n1 1\nSelective dynamics\nCartesian\n0 0 0 F F F\n1 1 1 T F F\n"
    (tmp_path / "CONTCAR").write_text(poscar.replace("1 1 1 T F F", ".985 1 1 T T T"))
    footer = "1 f = 3 THz 100 cm-1 12.4 meV\n" + _TAIL
    start = header + frame(1, 1) + frame(2, 1.015)
    out = tmp_path / "OUTCAR"
    settings = dict(expected_mode_count=1, transition_state=False, temperature_k=300)
    for end in ("", frame(3, 1.015)):
        out.write_text(start + end + footer)
        parsed = _parse(tmp_path, **settings)
        assert parsed["frequency_count"] == 1
        assert parsed["harmonic_thermochemistry"]["status"] == "unavailable"
        assert "frequency_missing_opposite_displacements" in parsed["state_mode_review"]["blockers"]

    out.write_text(start + frame(3, .985) + footer)
    review = _parse(tmp_path)["outcar_frequency_summary"]
    assert review["status"] == "REVIEW"
    observed = review["displacement_review"]["central_difference_review"]
    assert observed["expected_pairs"] is None and observed["aligned_pairs"] == 1
    thermal = _parse(tmp_path, **settings)["harmonic_thermochemistry"]
    assert thermal["zero_point_energy_ev"] == pytest.approx(.0062)
    assert thermal["zero_point_scope"] == review["zero_point_scope"]
    assert not thermal["zero_point_scope"]["initial_order_verified"]
    assert thermal["zero_point_scope"]["active_cartesian_components"] is None

    (tmp_path / "POSCAR").write_text(poscar)
    mapped = _parse(tmp_path, **settings)["harmonic_thermochemistry"]["zero_point_scope"]
    assert mapped["basis"] == "active_subset"
    assert mapped["initial_order_verified"] and not mapped["full_hessian_verified"]
    assert mapped["active_cartesian_components"] == 1 and mapped["total_cartesian_components"] == 6
