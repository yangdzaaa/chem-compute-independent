"""Resource admission and the electron/reference evidence required by native analyses."""

import numpy as np
import pytest
from chem_compute_core._ester import bader_analysis as bader
from chem_compute_core._ester import hirshfeld_analysis as hs
from chem_compute_core._ester import interaction_analysis as interaction
from chem_compute_core._ester import orca_excitation as orca
from chem_compute_core._ester.hirshfeld_session import effective_settings, plan_analysis
from chem_compute_core._ester.orbitals import OrbitalError
from chem_compute_core._ester.surface_analysis import domain_node_mask
from chem_compute_core._ester.wavefunction_prerequisites import xtb_native_prerequisites
from test_ester_fchk_reference import FCHK, inspect


def test_bader_fchk_nuclear_references_and_memory_grant(tmp_path):
    metadata = inspect(tmp_path, FCHK)
    fields = "Nuclear charges R N= 2\n 1 1\nNumber of translation vectors I 0\n"
    ref = bader.source_reference(FCHK + fields, metadata)
    assert ref["referenceCharges"] == [1, 1] and ref["expectedElectronCount"] == 2
    for change in [fields.replace("1 1", "1 0"), fields.replace("I 0", "I 3"),
                   fields + "ECP-LenNCZ I 4\n", fields + "ECP-RNFroz R N= 2\n 0 1\n"]:
        with pytest.raises(OrbitalError):
            bader.source_reference(FCHK + change, metadata)
    plan = bader.grid_plan(metadata["atoms"], metadata["basisCount"], metadata["sourceBytes"],
                           {"paddingBohr": 3, "spacingBohr": 0.25})
    assert plan["dimensions"] == [25, 25, 31]
    bader.assert_budget(plan, plan["estimatedMemoryBytes"])
    with pytest.raises(OrbitalError):
        bader.assert_budget(plan, plan["estimatedMemoryBytes"] - 1)


def test_immutable_companion_and_peak_memory(tmp_path):
    metadata = inspect(tmp_path, FCHK)
    path = tmp_path / "data.json"
    path.write_text("{}")
    saved = orca.companion_snapshot({"path": path})
    orca.verify_companion(saved)
    required = orca.budget_companions(saved, None, metadata, 2**30)
    with pytest.raises(OrbitalError):
        orca.budget_companions(saved, None, metadata, required, retained_bytes=1)
    path.write_text("[]\n")
    with pytest.raises(OrbitalError):
        orca.verify_companion(saved)
    with pytest.raises(OrbitalError):
        orca.companion_snapshot({"path": path, "revision": saved["revision"]})


def finite_pair():
    return dict(kind="finite-cluster", coordinateUnit="angstrom", sourceId="pair", sourceRevision="fixed",
                completeFiniteCluster=True, targetAtomIndices=[1], environmentAtomIndices=[2],
                atoms=[dict(element="He", stableId=f"He{i}", sourceIndex=i, position=[0, 0, 3 * i])
                       for i in [1, 2]])


def test_hirshfeld_effective_grid_settings_and_radius_source():
    raw = b"\xef\xbb\xbfaug3D=4.D0\natomdenscut=1\nispecial=0\nvdwrfile=none // internal\n"
    assert effective_settings(raw) == {
        "aug3D": 4.0, "atomdenscut": 1.0, "ispecial": 0.0, "vdwRadii": "native built-in Bondi (vdwrfile=none)",
    }
    for invalid in (raw + b"aug3D=4\n", raw.replace(b"none", b"custom"), raw.replace(b"4.D0", b"0")):
        with pytest.raises(hs.HirshfeldError):
            effective_settings(invalid)


def test_hirshfeld_partition_is_complete_and_bound_by_memory():
    cluster = hs.validate_cluster(finite_pair())
    for update in [dict(environmentAtomIndices=[1]), dict(coordinateUnit="bohr"),
                   dict(targetAtomIndices=[True]), dict(completeFiniteCluster=False)]:
        with pytest.raises(hs.HirshfeldError):
            hs.validate_cluster({**cluster, **update})
    plan = plan_analysis(cluster, 0.5, {"aug3D": 3}, 2**30)
    with pytest.raises(hs.HirshfeldError):
        plan_analysis(cluster, 0.5, {"aug3D": 3}, plan["estimatedBytes"], retained_bytes=1)


def test_hirshfeld_parsing_honors_explicit_budget():
    required = hs.parsing_budget(["abc"], 100, 2, 2**30)
    with pytest.raises(hs.HirshfeldError):
        hs.parsing_budget(["abc"], 100, 2, required - 1)


def test_iri_rdg_boundary_and_fragment_source_membership():
    data = np.array([-0.01, -0.05, 0.0, 0.1])
    params = {"IRI_rhocut": 0.05, "RDG_maxrho": 0.05}
    iri = interaction.density_domain("iri", data, params)
    rdg = interaction.density_domain("rdg", data, params)
    np.testing.assert_array_equal(domain_node_mask(iri, 4), [0, 0, 0, 1])
    np.testing.assert_array_equal(domain_node_mask(rdg, 4), [1, 0, 0, 0])
    assert interaction.density_domain("iri", data, {"IRI_rhocut": 0})["kind"] == "full-grid"
    f1 = dict(id="a", label="First", atomIndices=[1])
    f2 = dict(id="b", label="Second", atomIndices=[2])
    assert interaction.validate_fragments("igmh", [f1, f2], 2) == [f1, f2]
    for other in [dict(atomIndices=[1]), dict(id="a"), dict(atomIndices=[0])]:
        with pytest.raises(interaction.InteractionError):
            interaction.validate_fragments("igmh", [f1, {**f2, **other}], 2)


def test_xtb_valence_occupancy_is_not_a_total_density():
    metadata = {"format": "molden", "atoms": [{"atomicNumber": 8}, {"atomicNumber": 1}, {"atomicNumber": 1}],
                "orbitals": [{"occupation": 2}] * 4}
    text = """This file is found to be generated by xtb! Special treatment is applied
Total/Alpha/Beta electrons: 8.0000 4.0000 4.0000
Net charge: 0.0000
"""
    valence = xtb_native_prerequisites(metadata, text, require_total_density=False)
    assert valence["nativeDensityRepresentation"] == "valence-only"
    assert not valence["independentAlphaBeta"]
    with pytest.raises(OrbitalError):
        xtb_native_prerequisites(metadata, text)
    full = text + """O (    1)      Core electrons:  2     EDF primitive GTFs: 19
The number of total inner-core electrons: 2
Loading EDF library finished!
"""
    complete = xtb_native_prerequisites(metadata, full)
    assert complete["nativePhysicalElectronCount"] == 10
    assert complete["nativeRepresentedElectronCount"] == 8
    assert complete["nativeDensityRepresentation"] == "edf-core-completed"
    for bad in [full.replace("8.0000", "6.0000"), full.replace("Core electrons:  2", "Core electrons:  1"),
                full.replace("O (    1)", "C (    1)"), full.replace("O (    1)", "O (    2)"),
                full.replace("GTFs: 19", "GTFs: 0"), full.replace("0.0000\nO", "1.0E400\nO")]:
        with pytest.raises(OrbitalError):
            xtb_native_prerequisites(metadata, bad)
