"""Paired Cartesian strains from the source MCP router through a static series."""

from io import StringIO

import numpy as np
import pytest
from _mcp_router_helpers import load_chem_mcp_server
from _mcp_test_helpers import skill_example
from ase.io import read
from chem_compute_vasp.modeling.elastic import ElasticStrainRequest
from chem_compute_vasp.modeling.specialized import (
    SPECIALIZED_POLICY,
    build_specialized_series,
    specialized_analysis_calls,
)
from jsonschema import validate

GENERATOR = "vasp_modeling_elastic_strains"


def _args():
    return skill_example(
        "chem-vasp-real-compute-runbook", GENERATOR, case="paired_cartesian"
    )["arguments"]


def _call(tool, arguments):
    server = load_chem_mcp_server()
    request = {"server": "vasp", "tool": tool}
    [spec] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]
    validate(arguments, spec["inputSchema"])
    response = server.chem_compute_call_tool(
        {**request, "execution_mode": "assist", "arguments": arguments}
    )
    assert response["call_status"] == "ok", response.get("error")
    return response["result"]


def test_paired_strains_preserve_skew_poscars_and_recover_coupled_stiffness():
    request = _args()
    result = _call(GENERATOR, request)
    assert result["candidate_count"] == 24
    replay = _call(GENERATOR, result["expanded_modeling_request"])
    assert replay["candidates"] == result["candidates"]
    parameters = {"policy": SPECIALIZED_POLICY}
    series = build_specialized_series("elastic", request, parameters)
    assert series[0]["key"] == "host" and len(series) == 25
    # Synthetic coupled tensor, not physical data for the example material.
    stiffness = np.array([
        [130, 44, 31, 2, -3, 4], [44, 140, 34, -5, 6, 7],
        [31, 34, 150, 8, 9, 10], [2, -5, 8, 40, -2, 3],
        [-3, 6, 9, -2, 50, -4], [4, 7, 10, 3, -4, 60],
    ])
    host = np.array([[2, 1, 0], [1, 3, -1], [0, -1, 4]])
    observations = [{"metadata": series[0]["metadata"], "stress": host.tolist()}]
    base = np.asarray(request["source_structure"]["lattice_angstrom"])
    for n, (point, candidate, row) in enumerate(
        zip(series[1:], result["candidates"], result["strain_design"], strict=True)
    ):
        assert point["metadata"]["candidate"] == candidate
        assert row["candidate_id"] == candidate["candidate_id"]
        assert row["voigt_component"] == ["xx", "yy", "zz", "yz", "xz", "xy"][n // 2 % 6]
        signed = (0.005 if n < 12 else 0.01) * (-1 if n % 2 == 0 else 1)
        assert row["engineering_strain"] == pytest.approx(signed)
        # Infer F from independently read POSCARs; never drive stress with the design label.
        actual = read(StringIO(point["poscar"]), format="vasp")
        eps = np.linalg.solve(base, actual.cell.array).T - np.eye(3)
        np.testing.assert_allclose(eps, row["strain_tensor"], atol=1e-14)
        voigt = [*eps.diagonal(), 2 * eps[1, 2], 2 * eps[0, 2], 2 * eps[0, 1]]
        np.testing.assert_allclose(voigt, np.eye(6)[n // 2 % 6] * signed, atol=1e-14)
        x, y, z, yz, xz, xy = stiffness @ voigt
        stress = host + np.array([[x, xy, xz], [xy, y, yz], [xz, yz, z]])
        observations.append({"metadata": point["metadata"], "stress": stress.tolist()})
    [(tool, fit)] = specialized_analysis_calls("elastic", request, parameters, observations)
    assert fit["strain_matrices"] == [row["strain_tensor"] for row in result["strain_design"]]
    fitted = _call(tool, fit)
    np.testing.assert_allclose(fitted["voigt_stiffness_gpa"], stiffness, atol=1e-10)
    assert fitted["fit_rmse_gpa"] < 1e-12


@pytest.mark.parametrize("values", [[], [0], [True], [0.03], [-0.01], [0.01, 0.01], [1e-30]])
def test_invalid_paired_design(values):
    args = _args()
    args["strain_matrices"]["paired_cartesian_amplitudes"] = values
    with pytest.raises(ValueError):
        ElasticStrainRequest.model_validate(args)


def test_paired_design_never_changes_a_lattice_convention_implicitly():
    args = _args()
    del args["deformation_convention"]
    with pytest.raises(ValueError, match="require deformation_convention=cartesian"):
        ElasticStrainRequest.model_validate(args)
    args["strain_matrices"] = [np.eye(3).tolist()]
    assert ElasticStrainRequest.model_validate(args).deformation_convention == "lattice_left"
