"""Multiwfn OH (UHF/STO-3G): spin-resolved and mixed-density matrices differ."""

import pytest
from chem_compute_core._ester import wavefunction_analysis as wf


def block(channel, value, prefix=""):
    return (
        f" ****** {prefix}Bond order matrix{channel} ******\n"
        "             1             2\n"
        f"     1    {value}    {value}\n"
        f"     2    {value}    {value}\n"
    )


META = {"atoms": [{"atomicNumber": 8}, {"atomicNumber": 1}]}
ALPHA = block(" for alpha electrons", "0.47453593")
BETA = block(" for beta electrons", "0.49778572")
TOTAL = block(" for all electrons", "0.97232165")
MIXED = block(" from mixed density", "0.97416685")


def test_open_shell_mayer_uses_native_total_not_last_block(tmp_path):
    path = tmp_path / "bndmat.txt"
    for text in (ALPHA + BETA + TOTAL + MIXED, MIXED + TOTAL + BETA + ALPHA):
        path.write_text(text)
        result = wf.parse_bonds(tmp_path, META)
        assert result["unit"] == "dimensionless"
        assert result["matrixChannel"] == "all"
        assert len(result["bonds"]) == 1
        bond = result["bonds"][0]
        assert (bond["sourceIndex1"], bond["sourceIndex2"]) == (1, 2)
        assert bond["value"] == 0.97232165
        assert bond["alpha"] + bond["beta"] == pytest.approx(bond["value"])
        assert bond["mixedDensity"] == 0.97416685


def test_mulliken_no_mixed_channel_and_rounding(tmp_path):
    text = "".join(
        block(label, value, "Mulliken ")
        for label, value in [
            (" for alpha electrons", "0.21264460"),
            (" for beta electrons", "0.22129556"),
            (" all electrons", "0.43394017"),
        ]
    )
    (tmp_path / "bndmat.txt").write_text(text)
    bond = wf.parse_bonds(tmp_path, META)["bonds"][0]
    assert bond["value"] == 0.43394017 and "mixedDensity" not in bond


@pytest.mark.parametrize(
    "text",
    [
        ALPHA,
        BETA + TOTAL,
        ALPHA + BETA + MIXED,
        ALPHA + BETA + TOTAL + TOTAL,
        ALPHA + BETA + TOTAL + MIXED.rsplit("     2    ", 1)[0],
        ALPHA + BETA + TOTAL.replace("0.97232165", "0.97416685"),
        ALPHA.replace("0.47453593", "0.40000000", 2) + BETA + TOTAL,
        ALPHA + BETA + TOTAL.replace("all electrons", "unknown"),
        ALPHA + BETA + TOTAL.replace("0.97232165", "*****", 1),
        ALPHA + BETA + TOTAL.replace("Bond order", "Mulliken bond order"),
    ],
)
def test_malformed_or_mixed_spin_evidence_is_not_a_single_bond(tmp_path, text):
    (tmp_path / "bndmat.txt").write_text(text)
    with pytest.raises(wf.OrbitalError):
        wf.parse_bonds(tmp_path, META)


def test_paged_single_matrix_retains_zero_and_negative_order(tmp_path):
    text = " 1\n 1 -0.1\n 2 -0.1\n 3 0.0\n 2 3\n 1 -0.1 0.0\n 2 -0.1 0.0\n 3 0.0 0.0\n"
    (tmp_path / "bndmat.txt").write_text(text)
    result = wf.parse_bonds(tmp_path, dict(atoms=[{}] * 3))
    assert result["matrixChannel"] == "single"
    assert [b["value"] for b in result["bonds"]] == [-0.1, 0.0, 0.0]
