from __future__ import annotations

import copy

import numpy as np
import pytest
from chem_compute_core.project_scientific import ScientificEditError
from chem_compute_md.workbench_adapter import MdWorkbenchAdapter

GRO = (
    b"exact title\n    2\n"
    b"    7MOL      O   41   0.100   0.200   0.300  0.0123 -0.0045  0.0067\n"
    b"    7MOL      H   42   0.400   0.500   0.600  0.0001  0.0002  0.0003\n"
    b"   2.00000   3.00000   4.00000   0.10000   0.20000   0.30000   0.40000   0.50000   0.60000\n"
)


def _geometry(dto):
    return {
        key: copy.deepcopy(dto[key]) for key in ("symbols", "positions", "cell", "pbc", "site_ids")
    }


def test_gro_golden_nm_conversion_nonorthogonal_cell_and_lossless_atom_metadata():
    adapter = MdWorkbenchAdapter()
    dto = adapter.read_structure("conf.gro", GRO)
    assert dto["editable"] and dto["metadata"]["requires_tpr_recompile"]
    np.testing.assert_allclose(dto["positions"], [[1, 2, 3], [4, 5, 6]], atol=1e-12)
    np.testing.assert_allclose(dto["cell"], [[20, 1, 2], [3, 30, 4], [5, 6, 40]], atol=1e-12)
    assert adapter.write_structure("conf.gro", GRO, _geometry(dto)) == GRO
    edited = _geometry(dto)
    edited["positions"][0][2] += 0.1
    output = adapter.write_structure("conf.gro", GRO, edited)
    assert output.splitlines()[0] == GRO.splitlines()[0]
    for before, after in zip(GRO.splitlines()[2:4], output.splitlines()[2:4], strict=True):
        assert before[:20] == after[:20] and before[44:] == after[44:]
    np.testing.assert_allclose(
        adapter.read_structure("conf.gro", output)["positions"], edited["positions"], atol=1e-12
    )


def test_gro_ambiguous_elements_and_unrepresentable_precision_block():
    adapter = MdWorkbenchAdapter()
    ambiguous = GRO.replace(b"MOL      O", b"MOL     OW")
    dto = adapter.read_structure("conf.gro", ambiguous)
    assert dto["editable"] and dto["metadata"]["element_identity_trusted"] is False
    assert "topology_mapping" in dto["warnings"][0]
    edited = _geometry(adapter.read_structure("conf.gro", GRO))
    edited["positions"][0][0] += 0.0001
    with pytest.raises(ScientificEditError, match="precision"):
        adapter.write_structure("conf.gro", GRO, edited)


def test_mdp_updates_preserve_unknown_settings_comments_and_recompile_notice():
    adapter = MdWorkbenchAdapter()
    content = b"; original comment\r\nintegrator = md\r\ndt = 0.002 ; ps comment\r\ncustom-field = custom value\r\n"
    output = adapter.write_parameters("run.mdp", content, {"updates": {"dt": 0.001, "nsteps": 100}})
    assert b"custom-field = custom value\r\n" in output and b"; original comment\r\n" in output
    dto = adapter.read_parameters("run.mdp", output)
    values = {field["key"]: field["value"] for field in dto["fields"]}
    assert values["dt"] == "0.001" and values["nsteps"] == "100"
    assert dto["metadata"]["requires_tpr_recompile"]
    assert adapter.write_parameters("run.mdp", content, {"updates": {}}) == content


def test_mdp_updates_keep_each_line_ending_and_inline_comment():
    adapter = MdWorkbenchAdapter()
    assert adapter.supports_parameters("nvt.MDP", b"")
    before = b"dt = 0.002 ; ps\r\nnsteps = 500\nref-t = 300"
    request = {"updates": {"dt": 0.001, "nsteps": 1000, "ref-t": "301"}}
    expected = b"dt = 0.001 ; ps\r\nnsteps = 1000\nref-t = 301"
    assert adapter.write_parameters("nvt.mdp", before, request) == expected
    assert adapter.write_parameters("nvt.mdp", expected, request) == expected
    assert adapter.write_parameters("nvt.mdp", expected, {"updates": {"nstxout": 50}}) == (
        expected + b"\r\nnstxout = 50\r\n"
    )


@pytest.mark.parametrize(
    "request_body, error",
    [
        ({"raw_text": "dt = 1", "updates": {}}, "choose_raw_text"),
        ({"raw_text": 5}, "parameter_raw_text_invalid"),
        ({"raw_text": "dt 0.002"}, "mdp_parameters_parse_failed"),
        ({"updates": []}, "parameter_updates_required"),
        ({"updates": {"dt": "0.01\nnsteps = 1"}}, "mdp_parameter_invalid"),
        ({"updates": {"dt": 1}}, "duplicate_mdp_parameter"),
        ({"updates": {"nsteps": " 5 "}}, "mdp_parameter_round_trip_mismatch"),
    ],
)
def test_mdp_recovery_requires_unambiguous_updates(request_body, error):
    adapter = MdWorkbenchAdapter()
    source = b"dt = 0.02\nDT = 0.03\n"
    with pytest.raises(ScientificEditError, match=error):
        adapter.write_parameters("run.mdp", source, request_body)
    recovered = adapter.write_parameters("run.mdp", source, {"raw_text": "dt = 0.02\n"})
    assert recovered == b"dt = 0.02\n"


def test_gro_invalid_or_multiframe_input_and_unsafe_cell_edits():
    adapter = MdWorkbenchAdapter()
    for source in (GRO + GRO, GRO.replace(b"0.100", b"  nan", 1)):
        with pytest.raises(ScientificEditError, match="gro_structure_parse_failed"):
            adapter.read_structure("conf.gro", source)
    with pytest.raises(ScientificEditError, match="not_utf8"):
        adapter.read_structure("conf.gro", b"\xff")
    geometry = _geometry(adapter.read_structure("conf.gro", GRO))
    with pytest.raises(ScientificEditError, match="periodicity"):
        adapter.write_structure("conf.gro", GRO, dict(geometry, pbc=[True, False, True]))
    geometry["cell"][1] = geometry["cell"][0]
    with pytest.raises(ScientificEditError, match="singular"):
        adapter.write_structure("conf.gro", GRO, geometry)


def test_gro_candidate_conversion_preserves_no_false_topology_or_constraint_claim():
    from chem_compute_core.project_structure_candidates import (
        geometry_from_source,
        preview_structure_candidate,
        serialize_structure_candidate,
    )

    adapter = MdWorkbenchAdapter()
    dto = adapter.read_structure("source.gro", GRO)
    operations = dto["capabilities"]["operations"]
    assert operations["coordinates"]["precision"] == 0.01 and operations["coordinates"]["supported"]
    assert not any(
        operations[key]["supported"] for key in ("elements", "atom_count", "constraints")
    )
    result = serialize_structure_candidate(
        dto, geometry_from_source(dto), "extxyz", require_ack=False
    )
    assert "gro_residue_topology_and_velocity_container_removed" in result["conversion_losses"]
    assert "tpr_recompile" in result["requires_regeneration"]
    ambiguous = adapter.read_structure("source.gro", GRO.replace(b"MOL      O", b"MOL     OW"))
    assert all(not item["supported"] for item in ambiguous["candidate_operations"])
    with pytest.raises(ScientificEditError, match="topology_element_mapping"):
        preview_structure_candidate(
            ambiguous,
            None,
            "translate",
            {"site_ids": ambiguous["site_ids"], "vector": [1.0, 0.0, 0.0]},
        )
    with pytest.raises(ScientificEditError, match="topology_element_mapping"):
        serialize_structure_candidate(
            ambiguous, geometry_from_source(ambiguous), "extxyz", require_ack=False
        )


def test_standard_water_gro_native_coordinate_and_box_edits_preserve_names_residues_and_precision():
    from chem_compute_core.project_structure_candidates import (
        geometry_from_source,
        serialize_structure_candidate,
    )

    raw = (
        b"standard water\n    3\n"
        b"    1SOL     OW    1   0.100   0.200   0.300  0.0123 -0.0045  0.0067\n"
        b"    1SOL    HW1    2   0.196   0.200   0.300  0.0001  0.0002  0.0003\n"
        b"    1SOL    HW2    3   0.068   0.291   0.300  0.0002  0.0003  0.0004\n"
        b"   2.00000   2.00000   2.00000\n"
    )
    adapter = MdWorkbenchAdapter()
    source = adapter.read_structure("water.gro", raw)
    assert source["editable"] and not source["metadata"]["element_identity_trusted"]
    capabilities = source["capabilities"]["operations"]
    assert capabilities["coordinates"]["supported"] and capabilities["cell"]["supported"]
    assert capabilities["coordinates"]["precision"] == 0.01
    formats = {item["format"]: item for item in source["capabilities"]["save_formats"]}
    assert formats["gro"]["supported"] and not formats["extxyz"]["supported"]
    geometry = geometry_from_source(source)
    geometry["positions"][0][0] += 0.1
    geometry["cell"][0][0] += 1.0
    result = serialize_structure_candidate(
        source, geometry, "gro", source_content=raw, adapter=adapter
    )
    assert result["losses_acknowledged"] and result["conversion_losses"] == []
    assert "tpr_recompile" in result["requires_regeneration"]
    reread = result["structure"]
    assert reread["metadata"]["atomtypes"] == ["OW", "HW1", "HW2"]
    assert reread["metadata"]["residue_names"] == ["SOL"] * 3
    assert reread["metadata"]["residue_numbers"] == [1] * 3
    assert reread["metadata"]["requires_tpr_recompile"]
    np.testing.assert_allclose(reread["positions"], geometry["positions"], atol=1e-12)
    np.testing.assert_allclose(reread["cell"], geometry["cell"], atol=1e-12)
    for before, after in zip(
        raw.splitlines()[2:5], result["content"].splitlines()[2:5], strict=True
    ):
        assert before[:20] == after[:20] and before[44:] == after[44:]
    stale = copy.deepcopy(geometry)
    stale["positions"][0][0] += 0.0001
    with pytest.raises(ScientificEditError, match="precision"):
        adapter.write_structure("water.gro", raw, stale)
    geometry["symbols"][0] = "He"
    with pytest.raises(ScientificEditError, match="element_change"):
        serialize_structure_candidate(source, geometry, "gro", source_content=raw, adapter=adapter)
