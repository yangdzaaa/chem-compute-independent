"""HESS quantities must keep their units and remain usable for normal modes."""

import pytest
from chem_compute_orca.hess_reader import parse_hess
from chem_compute_orca.scientific_reader import read_scientific


def helium():
    return (
        "$atoms\n1\nHe 4.0026 0 0 0\n$actual_temperature\n298.15\n"
        "$vibrational_frequencies\n3\n0 0\n1 0\n2 0\n"
        "$ir_spectrum\n3\n" + "0 0 0 0 0 0\n" * 3 + "$end\n"
    )


@pytest.mark.parametrize(("before", "after"), [
    ("4.0026", "0"), ("4.0026", "-1"), ("298.15", "-100"),
    ("0 0 0 0 0 0", "0 0 0 0 NaN 0"), ("0 0 0 0 0 0", "0 0 0 0"),
])
def test_hess_never_promotes_nonphysical_or_unknown_spectral_columns(before, after):
    with pytest.raises(ValueError):
        parse_hess(helium().replace(before, after))


def test_hess_preserves_legacy_moment_and_qualified_raman():
    source = helium().replace("0 0 0 0 0 0", "0 3 1 1 1").replace(
        "$end", "$raman_spectrum\n# Wavenumber Activity Depolarization\n3\n"
        "0 1 0.5\n0 2 0.4\n0 3 0.3\n$end"
    )
    data = parse_hess(source)
    assert "vibirs" not in data
    assert data["ir_transition_dipole_squared"] == [3, 3, 3]
    assert data["vibramans"] == [1, 2, 3]
    assert data["raman_depolarization"] == [0.5, 0.4, 0.3]
    with pytest.raises(ValueError, match="depolarization"):
        parse_hess(source.replace("0 1 0.5", "0 1 -0.5"))


@pytest.mark.parametrize(("frequency", "expected"), [("-100", 1), ("100", 0), ("***", None)])
def test_summary_exposes_only_current_printed_imaginary_count(frequency, expected):
    blocks = [
        b"FINAL SINGLE POINT ENERGY -1.00\nVIBRATIONAL FREQUENCIES\n",
        f" 0: 0.00 cm**-1\n 1: {frequency} cm**-1\n".encode(),
        b"NORMAL MODES\n****ORCA TERMINATED NORMALLY****\n",
    ]
    for stream in (True, False):
        result = read_scientific(
            "modes.out", b"".join(blocks), summary_level="FINAL", summary_evidence=True,
            review_blocks=blocks if stream else None,
        )
        assert result["evidence"]["vibrations"].get("imaginary_count") == expected
        assert result["imaginary_count"] == expected
