"""Controlled one-root RPA data, matching the versioned reader's binary layout."""

import copy
import json
import struct

import numpy as np
import pytest
from chem_compute_core._ester import orca_excitation as orca
from chem_compute_core._ester.orbitals import OrbitalError, inspect_wavefunction
from test_ester_excitation_identity import MOLDEN, ORCA

OUTPUT = ORCA.replace("operative", "off").replace("6.0.0", "6.1.0").replace(" (c= 1.000000)", "")
ROOT = {"IRoot": 1, "Energy": 0.1, "OrbWin": [0, 0, 1, 1], "X+Y": [[1.25]], "X-Y": [[0.8]]}
MOLECULE = {
    "CoordinateUnits": "Bohr", "HFTyp": "RHF", "Multiplicity": 1, "Charge": 0,
    "Atoms": [{"ElementNumber": 1, "NuclearCharge": 1, "Coords": [0, 0, z]} for z in [-0.7, 0.7]],
    "TD-DFT": [ROOT],
}
DOCUMENT = {"ORCA Header": {"Version": "6.1.0"}, "Molecule": MOLECULE}
CIS = struct.pack("<9i", 2, 0, 0, 1, 1, -1, -1, -1, -1) + b"".join(
    struct.pack("<6i3d", 1, 0, 1, 0, 0, 0, 0.1, 0, coefficient) for coefficient in [1.25, 0.8]
)


@pytest.fixture()
def inputs(tmp_path):
    path = tmp_path / "pair.molden"
    path.write_text(MOLDEN)
    metadata = inspect_wavefunction(path)
    _, blocks = orca.parse_orca_output(OUTPUT)

    def prepare(document=None, raw=None):
        files = [None, None]
        for i, (name, data) in enumerate([
            ("source.json", None if document is None else json.dumps(document).encode()),
            ("source.cis", raw),
        ]):
            if data is not None:
                path = tmp_path / name
                path.write_bytes(data)
                files[i] = orca.companion_snapshot({"path": path})
        return orca.prepare_rpa(*files, blocks, blocks[0], metadata, 1e-6)

    return prepare


def test_verified_json_and_binary_amplitudes_preserve_signs_and_norm(inputs):
    for document, binary in [(DOCUMENT, None), (None, CIS), (DOCUMENT, CIS)]:
        x, y, proof = inputs(document, binary)
        assert x[0, 0] == pytest.approx(1.025) and y[0, 0] == pytest.approx(0.225)
        np.testing.assert_allclose(x**2 - y**2, 1)
        assert proof["printedWeightsChecked"] == 1
        assert proof["rpaNorm"] == pytest.approx(1)
    with pytest.raises(OrbitalError):
        inputs()


def test_duplicated_json_minus_needs_matching_cis_and_known_exporter(inputs):
    document = copy.deepcopy(DOCUMENT)
    document["Molecule"]["TD-DFT"][0]["X-Y"] = [[1.25]]
    with pytest.raises(OrbitalError):
        inputs(document)
    _, y, proof = inputs(document, CIS)
    assert proof["route"] == "cis-verified-json-recovery"
    assert y[0, 0] == pytest.approx(0.225)
    document["ORCA Header"]["Version"] = "unknown"
    with pytest.raises(OrbitalError):
        inputs(document, CIS)


@pytest.mark.parametrize("update", [
    {"IRoot": 2}, {"Energy": 0.101}, {"OrbWin": [0, 0, 0, 0]}, {"X-Y": [[0.89]]},
    {"X-Y": [[True]], "X+Y": [[True]]}, {"X+Y": [[1.25], [1]]}, {"X+Y": [["1.25"]]},
])
def test_invalid_json_state_has_no_silent_numeric_coercion(inputs, update):
    with pytest.raises(OrbitalError):
        inputs({**DOCUMENT, "Molecule": {**MOLECULE, "TD-DFT": [{**ROOT, **update}]}})


@pytest.mark.parametrize("update", [
    {"Multiplicity": 3}, {"Charge": -1}, {"CoordinateUnits": "nm"}, {"CoordinateUnits": "Angs"},
    {"TD-DFT": [None]}, {"MolecularOrbitals": []}, {"Atoms": []},
])
def test_companion_reference_and_format_errors_are_actionable(inputs, update):
    with pytest.raises(OrbitalError):
        inputs({**DOCUMENT, "Molecule": {**MOLECULE, **update}})


@pytest.mark.parametrize("offset, value", [(0, 1), (36, 2), (44, 3), (52, 8)])
def test_cis_record_header_must_match_source_root(inputs, offset, value):
    modified = bytearray(CIS)
    struct.pack_into("<i", modified, offset, value)
    with pytest.raises(OrbitalError):
        inputs(None, modified)


def test_cis_incomplete_records_and_nonfinite_values_rejected(inputs):
    for data in [CIS[:4], CIS[:-1], CIS[:-8] + struct.pack("<d", float("nan")), CIS + b"\n"]:
        with pytest.raises(OrbitalError):
            inputs(None, data)
