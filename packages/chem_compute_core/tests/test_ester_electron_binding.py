"""Controlled valence, spin and native readback for generated Molden sources."""

import pytest
from chem_compute_core._ester.orbitals import OrbitalError
from chem_compute_core._ester.wavefunction_analysis import (
    trusted_source_expectation,
    verify_trusted_native_electrons,
)


def water():
    metadata = dict(
        format="molden",
        atoms=[{"atomicNumber": z} for z in (8, 1, 1)],
        orbitals=[dict(occupation=2, spin="restricted")] * 4,
        sourceSha256="d" * 64,
    )
    proof = dict(
        kind="generated-gfn2-sp", artifactId="water", sourceSha256=metadata["sourceSha256"],
        charge=0, requestedUhf=0, atomElements=["O", "H", "H"], representedElectronCount=8,
        physicalElectronCount=10, sourceSpinResolution="spin-summed", independentAlphaBeta=False,
    )
    return metadata, proof


def test_valence_only_electrons_do_not_become_all_electron_or_spin_evidence():
    meta, proof = water()
    trusted = trusted_source_expectation(proof, meta)
    assert not trusted["independentAlphaBeta"]
    verify_trusted_native_electrons("Total/Alpha/Beta electrons: 8.0 4.0 4.0", trusted)
    with pytest.raises(OrbitalError):
        verify_trusted_native_electrons("Total/Alpha/Beta electrons: 10.0 5.0 5.0", trusted)
    for delta in [
        {"sourceSha256": "b" * 64}, {"atomElements": ["H", "O", "H"]}, {"requestedUhf": 1},
        {"representedElectronCount": 10}, {"physicalElectronCount": 8}, {"charge": True},
        {"independentAlphaBeta": True}, {"artifactId": ""}, {"expectedCharge": 0},
    ]:
        with pytest.raises(OrbitalError):
            trusted_source_expectation({**proof, **delta}, meta)
    with pytest.raises(OrbitalError):
        trusted_source_expectation(proof, dict(meta, multiplicity=3))


def test_effective_nuclei_and_spin_require_consistent_native_total():
    meta, proof = water()
    meta["atoms"] = [dict(atomicNumber=8, effectiveNuclearCharge=6),
                     dict(atomicNumber=1, effectiveNuclearCharge=1)]
    meta["orbitals"] = ([dict(occupation=1, spin="alpha")] * 4
                        + [dict(occupation=1, spin="beta")] * 3)
    proof.update(
        kind="generated-gxtb-sp", artifactId="OH", requestedUhf=1,
        effectiveNuclearCharges=[6, 1], atomElements=["O", "H"], representedElectronCount=7,
        physicalElectronCount=9, sourceSpinResolution="alpha-beta", independentAlphaBeta=True,
    )
    trusted = trusted_source_expectation(proof, meta)
    with pytest.raises(OrbitalError):
        trusted_source_expectation(dict(proof, effectiveNuclearCharges=[8, 1]), meta)
    prefix = "Net charge: 0.0\nTotal/Alpha/Beta electrons: "
    verify_trusted_native_electrons(prefix + "7.0 4.0 3.0", trusted)
    for channels in ("7.0 3.0 4.0", "7.0", "7.0 5.0 4.0", "7.0 4.0 3.0E+"):
        with pytest.raises(OrbitalError):
            verify_trusted_native_electrons(prefix + channels, trusted)
    with pytest.raises(OrbitalError):
        verify_trusted_native_electrons(
            "Total/Alpha/Beta electrons: 7 4 3\n Atom 1(O) Net charge: 0", trusted
        )
