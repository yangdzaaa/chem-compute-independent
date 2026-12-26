"""Two normalized H 1s primitives and controlled excitation excerpts, not engine benchmarks."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from chem_compute_core._ester import excitation_analysis as td
from chem_compute_core._ester import orca_excitation as orca
from chem_compute_core._ester.orbitals import OrbitalError, inspect_wavefunction

MOLDEN = """[Molden Format]
[Title]
Synthetic H2 -- normalized pair of s primitives for parser and density tests
[Atoms] AU
H 1 1 0 0 -0.7
H 2 1 0 0 0.7
[GTO]
1 0
s 1 1.00
 1.000000 1.000000

2 0
s 1 1.00
 1.000000 1.000000

[MO]
 Sym= A
 Ene= -0.5
 Spin= Alpha
 Occup= 2.0
 1 0.6029544826689365
 2 0.6029544826689365
 Sym= B
 Ene= 0.3
 Spin= Alpha
 Occup= 0.0
 1 0.8946498783541257
 2 -0.8946498783541257
"""
GAUSSIAN = """ Entering Gaussian System, synthetic postprocessing fixture
 NBasis= 2
 1 alpha electrons 1 beta electrons
 SCF Done: E(RHF) = -1.00000000 A.U.
 Standard orientation:
 -------
 Center     Atomic     Atomic              Coordinates (Angstroms)
 Number     Number      Type              X           Y           Z
 -------
 1 1 0 0.000000 0.000000 -0.370424
 2 1 0 0.000000 0.000000  0.370424
 -------
 Excitation energies and oscillator strengths:
\x20
 Excited State   1:      Singlet-A    2.72114 eV  455.63 nm  f=0.0000
       1 ->  2        0.70710678

 Normal termination of Gaussian
"""
ORCA = """Synthetic ORCA postprocessor regression fixture
                         O   R   C   A
                         Program Version 6.0.0
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
 H   0.000000  0.000000 -0.370424
 H   0.000000  0.000000  0.370424

 Number of basis functions ... 2
 Number of Electrons NEL ... 2
 ORBITAL ENERGIES
 NO OCC E(Eh) E(eV)
 0 2.0000 -0.500000 -13.6057
 1 0.0000  0.300000   8.1634

 Tamm-Dancoff approximation ... operative
 TD-DFT/TDA EXCITED STATES (SINGLETS)
 STATE  1:  E=   0.100000 au      2.72114 eV
   0a -> 1a : 1.000000 (c= 1.000000)

 ****ORCA TERMINATED NORMALLY****
"""


@pytest.fixture()
def metadata(tmp_path):
    path = tmp_path / "pair.molden"
    path.write_text(MOLDEN)
    return inspect_wavefunction(path, excitation_evidence=True)


def test_link1_does_not_borrow_basis_geometry_or_electron_count(metadata):
    next_td = "\n --Link1--\n " + GAUSSIAN[GAUSSIAN.index("Excited State"):]
    output = GAUSSIAN + next_td
    blocks, final = td.parse_excitation_source(output, "gaussian")
    assert len(blocks) == 2 and len(final) == 1
    with pytest.raises(OrbitalError, match="basis"):
        td.validate_gaussian_wavefunction(output, final[0], metadata)
    _, first = td.parse_excitation_source(output, "gaussian", 0)
    prefix = td.gaussian_analysis_output(output.encode(), first)
    assert prefix.rstrip() == GAUSSIAN.encode().rstrip()
    assert td.validate_gaussian_wavefunction(output, first[0], metadata)["maxResidualAngstrom"] < 1e-6
    assert not td.parse_excitation_source(GAUSSIAN + "\n --Link1--\n SP", "gaussian")[1]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("NBasis= 2", "NBasis= 3"),
        ("1 alpha", "2 alpha"),
        ("0.370424", "0.380424"),
        ("2 1 0 0.", "2 2 0 0."),
        ("2 1 0 0.", "2 1 0 NaN "),
        ("2 1 0 0.000000 0.000000  0.370424", "2 1"),
    ],
)
def test_geometry_and_reference_must_belong_to_the_wavefunction(metadata, old, new):
    text = GAUSSIAN.replace(old, new)
    block, = td.parse_excitation_source(text, "gaussian")[1]
    with pytest.raises(OrbitalError):
        td.validate_gaussian_wavefunction(text, block, metadata)


def test_frame_job_and_print_precision_are_not_interchangeable(metadata):
    blocks, final = td.parse_excitation_source(GAUSSIAN, "gaussian")
    candidate = dict(index=1, frameIndex=0, sourceLine=15, energyEv=2.72114, multiplicity=1)
    context = dict(sourceFrameIndex=0, jobIndex=0)
    selected = td.select_state(blocks, final, candidate, context)
    assert selected["netSquared"] == pytest.approx(0.5)
    assert selected["terminated"]
    for patch in [{"frameIndex": 2}, {"multiplicity": 3}, {"energyEv": 2.72116},
                  {"index": True}, {"sourceLine": 1}, {"label": "Triplet-B"}]:
        with pytest.raises(OrbitalError):
            td.select_state(blocks, final, {**candidate, **patch}, context)
    with pytest.raises(OrbitalError):
        td.select_state(blocks, final, candidate, {**context, "jobIndex": 1})
    with pytest.raises(OrbitalError):
        td.validate_gaussian_wavefunction(
            GAUSSIAN, selected, {**metadata, "excitationEvidence": {"scfEnergyToken": "-1.10000000"}}
        )


@pytest.mark.parametrize(
    ("text", "engine"),
    [
        (GAUSSIAN.replace("1 ->  2", "1A ->  2B"), "gaussian"),
        (GAUSSIAN.replace("2.72114", "1.2D+400"), "gaussian"),
        (ORCA.replace("2.72114", "1.2E+400"), "orca"),
        (ORCA.replace("(c= 1.000000)", "(c= 1.0D+400)"), "orca"),
        (ORCA.replace("2.72114", "27.2114"), "orca"),
    ],
)
def test_ambiguous_spin_or_conflicting_energy_never_selectable(text, engine):
    with pytest.raises(OrbitalError):
        td.parse_excitation_source(text, engine)


def test_orca_compound_job_resets_spin_mode_and_reference(metadata):
    second = "\nJOB NUMBER 2\n" + ORCA[ORCA.index(" STATE"):]
    text = ORCA + second
    blocks, final = orca.parse_orca_output(text)
    assert len(blocks) == 2 and final[0]["jobIndex"] == 1
    assert "multiplicity" not in final[0]
    assert orca.excitation_mode(text) == "unknown"
    with pytest.raises(OrbitalError, match="basis"):
        orca.validate_orca_wavefunction(text, final[0], metadata)
    assert orca.excitation_mode(ORCA) == "tda"
    assert orca.excitation_mode(ORCA.replace("operative", "off")) == "rpa"


def test_orca_mo_identity_and_signed_tda(metadata):
    block, = orca.parse_orca_output(ORCA)[1]
    proof = orca.validate_orca_wavefunction(ORCA, block, metadata)
    assert proof["printedOrbitalsChecked"] == 2
    assert proof["electronCountEvidence"]["electronCount"] == 2
    assert block["netSquared"] == pytest.approx(0.5)
    for old, new in [("NEL ... 2", "NEL ... 4"), ("NEL ... 2", "NEL ... missing"),
                     ("Number of Electrons NEL ... 2", ""), ("-0.500000", "-0.600000"),
                     ("0.370424", "0.470424"), ("H   0.", "C   0.")]:
        with pytest.raises(OrbitalError):
            orca.validate_orca_wavefunction(ORCA.replace(old, new), block, metadata)
    unsigned, = orca.parse_orca_output(ORCA.replace("(c= 1.000000)", ""))[1]
    assert not unsigned["coefficients"] and unsigned["weights"]


def test_selected_signed_tda_is_not_reconstructed_from_weights(tmp_path):
    block, = orca.parse_orca_output(ORCA.replace("(c= 1.", "(c= -1."))[1]
    adapter, native = orca.write_tda_adapter(tmp_path, {**block, "index": 4})
    assert native["index"] == 1
    assert native["blockRevision"] == hashlib.sha256(adapter.read_bytes()).hexdigest()
    rows = adapter.read_text().splitlines()
    assert rows[0].startswith("Excited State 1 1 ")
    assert rows[1].startswith("1 -> 2 ")
    assert float(rows[1].split()[-1]) == pytest.approx(-1 / np.sqrt(2))
    assert native["netSquared"] == pytest.approx(0.5)
    with pytest.raises(OrbitalError):
        orca.write_tda_adapter(tmp_path, {**block, "coefficients": []})


def test_native_state_evidence_and_rpa_threshold(tmp_path):
    selected, = orca.parse_orca_output(ORCA)[1]
    proof = {"orbitalWindow": [0, 0, 1, 1]}
    path, block = orca.write_selected_adapter(tmp_path, selected, np.ones((1, 1)),
                                              np.zeros((1, 1)), proof, 1e-4)
    assert path.is_file() and proof["effectiveCoefficientCount"] == 1
    log = """State: 1 Exc. Energy: 2.72114 eV Multi.: 1 MO pairs: 1
Sum of square of excitation coefficients: 0.500000
"""
    result = td.parse_native_evidence(log, block, 0.5, "gaussian")
    assert result["nativeNetSquared"] == 0.5
    for old, new in [("2.72114", "2.71"), ("Multi.: 1", "Multi.: 3"),
                     ("pairs: 1", "pairs: 2"), ("0.500000", "0.600000")]:
        with pytest.raises(OrbitalError):
            td.parse_native_evidence(log.replace(old, new), block, 0.5, "gaussian")
    with pytest.raises(OrbitalError):
        orca.write_selected_adapter(tmp_path, selected, np.ones((1, 1)), np.zeros((1, 1)), proof, 1.0)
