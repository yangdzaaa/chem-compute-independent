import hashlib
import json
import lzma
from csv import DictReader
from io import StringIO

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


def _source(path):
    return {
        "id": path.stem,
        "path": path.name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _array(data, dtype="float64"):
    return {"BoltzTraP2_type": "Array", "array_type": f"NumPy/{dtype}", "data": data}


def _write_result(path, *, scattering="uniform_tau", malformed_kappa=False):
    from scipy.constants import physical_constants

    hartree = physical_constants["Hartree energy in eV"][0]
    data = {
        "BoltzTraP2_type": "DFTData",
        "nelect": 8,
        "atoms": {"BoltzTraP2_type": "Atoms", "cell": _array([[4, 0, 0], [0, 4, 0], [0, 0, 4]]),
                  "pbc": _array([True, True, True], "bool")},
    }
    sigma = [[2e14, 0, 0], [0, 3e14, 0], [0, 0, 4e14]]
    seebeck = [[.001, 0, 0], [0, .001, 0], [0, 0, .001]]
    kappa = [[5e13, 0, 0], [0, 6e13, 0], [0, 0, 7e13]]
    values = [
        data, 0, _array([300]), _array([0]), _array([0, 1/hartree]),
        _array([[-7.99, -8.01]]), None, None, _array([[sigma, sigma]]), _array([[seebeck, seebeck]]),
        _array([[kappa, kappa]]) if not malformed_kappa else _array([[]]),
        None, {"format_version": "0.3", "scattering_model": scattering},
    ]
    path.write_bytes(lzma.compress(json.dumps(values).encode()))
    return _source(path)


def test_boltztrap2_skill_stdio_scaled_unscaled_and_recovery(tmp_path):
    args = skill_example("chem-vasp-real-compute-runbook", "sumo_band_dos_render", case="boltztrap2_native")
    args["workdir"] = str(tmp_path)
    options = args["analysis_batch"]
    sample, = options["samples"]
    path = tmp_path / sample["path"]
    sample.update(_write_result(path))
    bad = tmp_path / "bad.btj"
    bad.write_bytes(b"truncated")
    malformed = tmp_path / "malformed.btj"
    options["samples"].extend([
        _source(bad) | {"kind": "boltztrap2"},
        _write_result(malformed, malformed_kappa=True) | {
            "kind": "boltztrap2", "relaxation_time_fs": 10,
            "transport_analysis": {"direction": [1, 0, 0]},
        },
    ])
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }

    def read(process):
        return call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        })["result"]

    first = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(first)
        schema = call_mcp_tool(first, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        })["tools"][0]["inputSchema"]
        item_schema = schema["properties"]["analysis_batch"]["properties"]["samples"]["items"]["properties"]
        assert "boltztrap2" in item_schema["kind"]["enum"]
        assert item_schema["relaxation_time_fs"]["exclusiveMinimum"] == 0
        result = read(first)
        valid, isolated = result["records"]
        assert result["status"] == "partial"
        assert result["errors"][0]["reason"] == "boltztrap2_btj_unreadable"
        assert valid["volume_angstrom3_as_reported"] == pytest.approx(64)
        parsed = list(DictReader(StringIO(valid["transport_analysis"]["csv"])))
        assert [float(row["chemical_potential_ev"]) for row in parsed] == [0, 1]
        assert float(parsed[0]["open_circuit_kappa_w_m_k"]) == pytest.approx(.5)
        assert float(parsed[0]["power_factor_w_m_k2"]) == pytest.approx(2e-6)
        assert [row["carrier_type"] for row in parsed] == ["hole", "electron"]
        assert float(parsed[0]["carrier_concentration_cm3"]) == pytest.approx(.01 / 64e-24)
        assert isolated["issues"]["open_circuit_kappa"] == "boltztrap2_tensor_shape_mismatch:open_circuit_kappa"
        assert isolated["transport_analysis"]["rows"][0]["power_factor_w_m_k2"] == pytest.approx(2e-6)
        dos = tmp_path / "dos.csv"
        dos.write_text("energy_ev,density_states_per_ev\n-2,1\n-1,1\n0,1\n1,1\n2,1\n")
        analysis = sample["transport_analysis"]
        original_analysis = dict(analysis)
        analysis.update({
            "coordinate_mode": "carrier_targets", "transport_mu_interpolation": "linear",
            "sort_by": "carrier_concentration", "encoding": "json", "limit": 2,
            "carrier_dos": {
                "source": _source(dos), "volume_angstrom3": 64, "fermi_ev": 0,
                "targets": [{
                    "temperature_k": 300, "carrier_type": "electron",
                    "concentration_scan": {"start_cm3": 1e19, "stop_cm3": 1e21, "count": 3, "spacing": "log"},
                }, {"temperature_k": 300, "carrier_type": "hole", "concentrations_cm3": [1e20, 1e30]}],
            },
        })
        scan = read(first)["records"][0]
        assert scan["issues"]["carrier_dos_targets"][0]["reason"] == "carrier_dos_target_outside_energy_grid"
        page = scan["transport_analysis"]
        assert page["matched_rows"] == 4 and page["next_offset"] == 2
        assert [row["carrier_concentration_cm3"] for row in page["rows"]] == pytest.approx([1e19, 1e20])
        assert page["rows"][0]["transport_match_method"] == "interpolated_mu"
        assert page["rows"][1]["transport_match_method"] == "chemical_potential_unmatched"
        assert page["rows"][1]["conductivity_s_m"] is None
        analysis["offset"] = page["next_offset"]
        assert [row["carrier_concentration_cm3"] for row in read(first)["records"][0]["transport_analysis"]["rows"]] == (
            pytest.approx([1e20, 1e21])
        )
        sample["transport_analysis"] = original_analysis
    finally:
        first.kill()
        first.wait()
    second = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(second)
        warm = read(second)
        assert warm["disk_hits"] == 2
        assert warm["records"] == result["records"]
        sample.pop("relaxation_time_fs")
        unscaled = read(second)["records"][0]
        assert unscaled["issues"]["relaxation_time"] == "boltztrap2_constant_relaxation_time_required_for_absolute_transport"
        assert unscaled["transport_per_relaxation_time"]["conductivity"]["unit"] == "S/m/s"
        assert unscaled["transport"]["seebeck"]["unit"] == "V/K"
        sample.update(_write_result(path, scattering="uniform_lambda"))
        assert read(second)["errors"][0]["reason"] == "boltztrap2_scattering_model_requires_uniform_tau"
    finally:
        second.kill()
        second.wait()
