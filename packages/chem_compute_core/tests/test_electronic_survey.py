import pytest
from _mcp_router_helpers import load_mcp_module
from test_electronic_sites import joined_inputs


def survey(root):
    args = joined_inputs(root)
    config = args["dataset"]
    for spec in config["files"].values():
        spec["context"] = dict(
            material_id=spec["energy"]["material_id"], facet="111", magnetic_state="unpolarized"
        )
    config["dos_windows"] = [
        dict(reference="fermi", window_ev=[-0.5, 0.5]),
        dict(reference="vacuum_upper", window_ev=[-5.5, -4.5]),
        dict(reference="vacuum_lower", window_ev=[-4.5, -3.5]),
    ]
    return args


def test_zero_and_recovery(tmp_path):
    args = survey(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    result = render(args)
    obs = result["survey"]["records"]["1"]
    local = [r for r in obs["moments"] if r["site"] == "metal"]
    assert [r["center_ev"] for r in local] == pytest.approx([0, -5, -4])
    assert [r["states"] for r in local] == pytest.approx([1] * 3)
    assert "density_states_per_ev" not in result["rows"][0]
    assert result["dataset"]["csv"]
    args["dataset"]["files"]["1"]["context"]["magnetic_state"] = "FM"
    (tmp_path / "2" / "LOCPOT").unlink()
    result = render(args)
    assert not result["dataset"]["csv"]
    assert "magnetic_state_conflict" in result["survey"]["records"]["1"]["issues"]
    assert "2/LOCPOT" in result["survey"]["records"]["2"]["missing_files"]
    assert result["survey"]["records"]["2"]["moments"][0]["states"] is not None
    assert result["survey"]["records"]["2"]["moments"][1]["reason"] == "vacuum_unverified"
